from pathlib import Path
from threading import Lock
from uuid import uuid4

import logging
import re
import shutil
import time

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.detection_fast import analyze_camera
from backend.media_tools import (
    reconstruct_incident,
    generate_report,
    video_duration
)

BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "models" / "best.pt"
JOBS = BASE / "outputs" / "jobs"

JOBS.mkdir(parents=True, exist_ok=True, mode=0o700)

router = APIRouter()

processing_lock = Lock()
model = None

logger = logging.getLogger("crashlens")


def load_model():

    global model

    if model is not None:
        return model

    if not MODEL_PATH.is_file():
        return None

    import torch
    from ultralytics import YOLO

    torch.set_num_threads(2)

    model = YOLO(str(MODEL_PATH))

    return model


def cleanup_old_results():

    for directory in JOBS.iterdir():

        if not directory.is_dir():
            continue

        if directory.is_symlink():
            continue

        if not re.fullmatch(r"[a-f0-9]{32}", directory.name):
            continue

        if time.time() - directory.stat().st_mtime > 86400:
            shutil.rmtree(directory, ignore_errors=True)


def parse_manual_timestamp(prompt):

    match = re.search(
        r"\bincident\s+at\s+(\d+(?:\.\d+)?)\s*(?:seconds?|s)\b",
        prompt,
        re.IGNORECASE
    )

    return float(match.group(1)) if match else None


def parse_offsets(prompt, count):

    match = re.search(
        r"\boffsets\s*:\s*([+-]?\d+(?:\.\d+)?"
        r"(?:\s*,\s*[+-]?\d+(?:\.\d+)?)*)",
        prompt,
        re.IGNORECASE
    )

    if not match:
        return [0.0] * count, "Same-start assumption"

    offsets = [
        float(value.strip())
        for value in match.group(1).split(",")
    ]

    if len(offsets) != count:
        raise HTTPException(
            status_code=400,
            detail="Provide one offset for each camera."
        )

    return offsets, "User-supplied recording offsets"


def run_analysis(sources, cameras, prompt):

    if not processing_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=503,
            detail="Another investigation is processing. Try again shortly."
        )

    try:
        cleanup_old_results()

        return process(sources, cameras, prompt)

    finally:
        processing_lock.release()


def process(sources, cameras, prompt):

    manual_time = parse_manual_timestamp(prompt)

    offsets, sync_method = parse_offsets(
        prompt,
        len(sources)
    )

    durations = [video_duration(source) for source in sources]

    shared_start = max(offsets)

    shared_end = min(
        offset + duration
        for offset, duration in zip(offsets, durations)
    )

    all_candidates = []
    observed_types = set()

    detection_performed = False
    model_error = False

    try:
        detector = load_model()

    except Exception:
        logger.exception("Could not load vehicle model")
        detector = None
        model_error = True

    if detector is not None:

        for index, source in enumerate(sources):

            try:
                analysis = analyze_camera(source, detector)

                cameras[index]["analysis"] = analysis

                if analysis["frames_analyzed"] > 0:
                    detection_performed = True

                observed_types.update(
                    analysis["vehicle_types_observed"]
                )

                for candidate in analysis["suspected_collisions"]:

                    candidate = dict(candidate)

                    candidate["camera"] = index + 1

                    candidate["aligned_timestamp_seconds"] = round(
                        candidate["timestamp_seconds"] + offsets[index],
                        2
                    )

                    all_candidates.append(candidate)

            except Exception:
                logger.exception("Camera analysis failed")

                cameras[index]["analysis"] = {
                    "status": "analysis_failed"
                }

    shared_candidates = [
        candidate
        for candidate in all_candidates
        if shared_start
        <= candidate["aligned_timestamp_seconds"]
        < shared_end
    ]

    shared_candidates.sort(
        key=lambda item: item["aligned_timestamp_seconds"]
    )

    selected = None

    if manual_time is not None:

        if not shared_start <= manual_time < shared_end:
            raise HTTPException(
                status_code=422,
                detail="Manual incident time is outside the shared footage."
            )

        incident_time = manual_time

        mode = "manual_timestamp"

        message = (
            "Incident footage selected using the timestamp "
            "provided by the user."
        )

    elif shared_candidates:

        selected = shared_candidates[0]

        incident_time = selected["aligned_timestamp_seconds"]

        mode = "suspected_collision"

        message = (
            "A suspected collision was identified using "
            "vehicle movement analysis. Human review is required."
        )

    else:

        incident_time = None
        mode = "no_candidate"

        if model_error:
            message = "Model loading failed. Automated analysis unavailable."

        elif detector is None:
            message = "Trained model is unavailable."

        elif not detection_performed:
            message = "Automated camera analysis could not be completed."

        elif all_candidates:
            message = (
                "Candidates were found, but not within "
                "the shared recording period."
            )

        else:
            message = (
                "No collision candidate was identified in the "
                "sampled footage. This does not rule out an accident."
            )

    job_id = uuid4().hex

    output_dir = JOBS / job_id
    output_dir.mkdir(mode=0o700)

    reconstruction = None
    video_url = None

    if incident_time is not None:

        try:
            reconstruction = reconstruct_incident(
                sources,
                incident_time,
                output_dir,
                before_seconds=15,
                after_seconds=10,
                offsets=offsets,
                preferred_camera=selected["camera"] if selected else None
            )

            reconstruction.pop("video", None)

            video_url = (
                f"/api/results/{job_id}/incident_video.mp4"
            )

        except Exception:
            logger.exception("Incident reconstruction failed")

            message += " Video reconstruction could not be completed."

    report = {
        "incident_id": job_id,
        "analysis_mode": mode,
        "summary": message,
        "camera_count": len(cameras),
        "incident_time_seconds": (
            incident_time if incident_time is not None else "Unknown"
        ),
        "timestamp_basis": "Relative recording timeline",
        "camera_synchronization": sync_method,
        "camera_offsets_seconds": offsets,
        "vehicles_observed": (
            ", ".join(sorted(observed_types)) or "Unknown"
        ),
        "suspected_involved_vehicle_types": (
            ", ".join(selected["vehicle_types"])
            if selected else "Unconfirmed"
        ),
        "license_plates": "Recognition not implemented",
        "model_analysis_performed": detection_performed,
        "collision_candidates": len(all_candidates),
        "reconstructed_video_available": video_url is not None
    }

    for camera in cameras:

        analysis = camera.get("analysis", {})

        report[f"camera_{camera['camera']}_frames_analyzed"] = (
            analysis.get("frames_analyzed", 0)
        )

        report[f"camera_{camera['camera']}_analyzed_until_seconds"] = (
            analysis.get("analyzed_until_seconds", "Unknown")
        )

    if reconstruction:
        report["reconstruction_type"] = reconstruction.get(
            "reconstruction_type", "Unknown"
        )
        report["source_window_duration_seconds"] = reconstruction.get(
            "source_window_duration_seconds", "Unknown"
        )
        report["reconstructed_duration_seconds"] = (
            reconstruction["duration_seconds"]
        )

    generate_report(
        report,
        output_dir / "incident_report.pdf"
    )

    return {
        "status": "completed",
        "stage": "incident_analysis",
        "camera_count": len(cameras),
        "cameras": cameras,
        "mode": mode,
        "incident_time_seconds": incident_time,
        "accident_detection_performed": detection_performed,
        "vehicle_types": sorted(observed_types),
        "candidates": all_candidates,
        "synchronization": sync_method,
        "license_plates": "Recognition not implemented",
        "reconstruction": reconstruction,
        "video_url": video_url,
        "report_url": f"/api/results/{job_id}/incident_report.pdf",
        "message": message
    }


@router.get("/api/results/{job_id}/{filename}")
def download_result(job_id: str, filename: str):

    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise HTTPException(status_code=404)

    allowed = {
        "incident_video.mp4": "video/mp4",
        "incident_report.pdf": "application/pdf"
    }

    if filename not in allowed:
        raise HTTPException(status_code=404)

    path = JOBS / job_id / filename

    if not path.is_file():
        raise HTTPException(status_code=404)

    return FileResponse(
        path,
        media_type=allowed[filename],
        headers={"Cache-Control": "private, no-store"}
    )
