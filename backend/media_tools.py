from pathlib import Path
from datetime import datetime, timezone
from xml.sax.saxutils import escape

import cv2
import math
import shutil
import subprocess
import imageio_ffmpeg

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(arguments):
    command = [
        FFMPEG,
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        *map(str, arguments)
    ]

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=120
    )

    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-2000:])


def video_duration(path):
    capture = cv2.VideoCapture(str(path))

    try:
        if not capture.isOpened():
            raise ValueError("Could not open video")

        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)

        if not math.isfinite(fps) or not math.isfinite(frames):
            raise ValueError("Invalid video metadata")

        if fps <= 0 or frames <= 0:
            raise ValueError("Invalid video duration")

        return frames / fps

    finally:
        capture.release()


def trim_video(source, destination, start, duration):

    run_ffmpeg([
        "-ss", f"{start:.3f}",
        "-i", source,
        "-t", f"{duration:.3f}",
        "-vf",
        "scale=640:360:force_original_aspect_ratio=decrease,"
        "pad=640:360:(ow-iw)/2:(oh-ih)/2,"
        "setsar=1,fps=15",
        "-an",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "24",
        "-pix_fmt", "yuv420p",
        "-threads", "2",
        "-movflags", "+faststart",
        destination
    ])

    return Path(destination)


def combine_cameras(clips, destination):

    if len(clips) == 1:
        shutil.copy2(clips[0], destination)
        return Path(destination)

    if not 2 <= len(clips) <= 4:
        raise ValueError("Select between one and four camera clips")

    arguments = []

    for clip in clips:
        arguments.extend(["-i", clip])

    layout = "|".join(
        ["0_0", "640_0", "0_360", "640_360"][:len(clips)]
    )

    inputs = "".join(
        f"[{i}:v]" for i in range(len(clips))
    )

    filter_graph = (
        f"{inputs}xstack=inputs={len(clips)}:"
        f"layout={layout}:fill=black:shortest=1[out]"
    )

    arguments.extend([
        "-filter_complex", filter_graph,
        "-map", "[out]",
        "-an",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "24",
        "-pix_fmt", "yuv420p",
        "-threads", "2",
        "-movflags", "+faststart",
        destination
    ])

    run_ffmpeg(arguments)

    return Path(destination)




def chain_cameras(clips, destination, incident_offset,
                  preferred_camera=None):

    arguments = []
    filters = []
    segments = []
    cursor = 0.0

    for index, clip in enumerate(clips):

        duration = video_duration(clip)

        arguments.extend(["-i", clip])

        filters.append(
            f"[{index}:v]setpts=PTS-STARTPTS[v{index}]"
        )

        segments.append({
            "camera": index + 1,
            "playback_start_seconds": round(cursor, 3),
            "playback_end_seconds": round(cursor + duration, 3),
            "source_incident_offset_seconds": incident_offset
        })

        cursor += duration

    inputs = "".join(
        f"[v{i}]" for i in range(len(clips))
    )

    filters.append(
        f"{inputs}concat=n={len(clips)}:v=1:a=0[out]"
    )

    arguments.extend([
        "-filter_complex", ";".join(filters),
        "-map", "[out]",
        "-an",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "24",
        "-pix_fmt", "yuv420p",
        "-threads", "2",
        "-movflags", "+faststart",
        destination
    ])

    run_ffmpeg(arguments)

    return segments


def reconstruct_incident(
    sources,
    incident_seconds,
    output_dir,
    before_seconds=15,
    after_seconds=10,
    offsets=None,
    preferred_camera=None
):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not 1 <= len(sources) <= 4:
        raise ValueError("Invalid camera count")

    offsets = (
        [0.0] * len(sources)
        if offsets is None
        else list(offsets)
    )

    if len(offsets) != len(sources):
        raise ValueError("Invalid camera offsets")

    if not all(math.isfinite(x) for x in offsets):
        raise ValueError("Camera offsets must be finite")

    if not math.isfinite(incident_seconds):
        raise ValueError("Invalid incident timestamp")

    durations = [video_duration(source) for source in sources]

    start = max(
        incident_seconds - before_seconds,
        *offsets
    )

    end = min(
        incident_seconds + after_seconds,
        *[
            offset + duration
            for offset, duration in zip(offsets, durations)
        ]
    )

    if not start <= incident_seconds < end:
        raise ValueError("Incident is outside the shared recording period")

    duration = end - start

    if duration < 0.2:
        raise ValueError("Insufficient shared footage")

    clips = []

    for index, source in enumerate(sources):

        destination = output_dir / f"camera_{index + 1}.mp4"

        trim_video(
            source,
            destination,
            start - offsets[index],
            duration
        )

        clips.append(destination)

    combined = output_dir / "incident_video.mp4"

    segments = chain_cameras(
        clips,
        combined,
        incident_seconds - start,
        preferred_camera
    )

    return {
        "incident_seconds": incident_seconds,
        "clip_start_seconds": round(start, 3),
        "clip_end_seconds": round(end, 3),
        "duration_seconds": round(video_duration(combined), 3),
        "source_window_duration_seconds": round(duration, 3),
        "camera_count": len(clips),
        "video": str(combined),
        "reconstruction_type": "multi_camera_replay",
        "camera_segments": segments,
        "camera_offsets_seconds": offsets
    }



def generate_report(data, destination):

    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Table, TableStyle

    navy = colors.HexColor("#14243e")
    muted = colors.HexColor("#56647a")
    pale = colors.HexColor("#eef3f9")

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportBody",
        fontName="Helvetica",
        fontSize=10,
        leading=15,
        textColor=navy,
        spaceAfter=8
    ))

    styles.add(ParagraphStyle(
        name="ReportHeading",
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=18,
        textColor=navy,
        spaceBefore=12,
        spaceAfter=8
    ))

    styles.add(ParagraphStyle(
        name="ReportWhite",
        fontName="Helvetica-Bold",
        fontSize=21,
        leading=27,
        textColor=colors.white
    ))

    doc = SimpleDocTemplate(
        str(destination),
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=36,
        bottomMargin=45
    )

    story = []

    def body(value):
        return Paragraph(
            escape(str(value)),
            styles["ReportBody"]
        )

    def section(title):
        story.append(Paragraph(
            escape(title),
            styles["ReportHeading"]
        ))

    def table(rows):

        cells = [
            [body(label), body(value)]
            for label, value in rows
        ]

        t = Table(cells, colWidths=[180, 331])

        t.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (0,-1), pale),
            ("VALIGN", (0,0), (-1,-1), "TOP"),
            ("LINEBELOW", (0,0), (-1,-1), 0.4,
             colors.HexColor("#dce4ef")),
            ("LEFTPADDING", (0,0), (-1,-1), 9),
            ("RIGHTPADDING", (0,0), (-1,-1), 9),
            ("TOPPADDING", (0,0), (-1,-1), 7),
            ("BOTTOMPADDING", (0,0), (-1,-1), 7)
        ]))

        story.append(t)

    banner = Table([[
        Paragraph("CrashLens AI", styles["ReportWhite"])
    ]], colWidths=[511])

    banner.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), navy),
        ("LEFTPADDING", (0,0), (-1,-1), 18),
        ("TOPPADDING", (0,0), (-1,-1), 18),
        ("BOTTOMPADDING", (0,0), (-1,-1), 18)
    ]))

    story.append(banner)
    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "TRAFFIC INCIDENT ANALYSIS REPORT",
        styles["ReportHeading"]
    ))

    story.append(body(
        "Report ID: " + str(data.get("incident_id", "Unknown"))
    ))

    story.append(body(
        "Generated (UTC): " +
        datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    ))

    mode = data.get("analysis_mode")

    status = {
        "suspected_collision": "Suspected collision",
        "manual_timestamp": "Manually selected incident",
        "no_candidate": "No collision candidate identified"
    }.get(mode, "Unknown")

    section("1. Executive Summary")

    story.append(body(data.get("summary", "")))

    table([
        ("Analysis result", status),
        ("Incident timestamp",
         data.get("incident_time_seconds", "Unknown")),
        ("Timestamp basis", "Relative recording timeline"),
        ("Camera recordings", data.get("camera_count", 0)),
        ("Automatic analysis performed",
         "Yes" if data.get("model_analysis_performed") else "No")
    ])

    section("2. Vehicle Observations")

    table([
        ("Observed vehicle categories",
         data.get("vehicles_observed", "Unknown")),
        ("Model-suggested incident vehicle categories",
         data.get("suspected_involved_vehicle_types",
                  "Unconfirmed")),
        ("Collision candidates",
         data.get("collision_candidates", 0)),
        ("License plate recognition",
         data.get("license_plates", "Not implemented"))
    ])

    story.append(Spacer(1, 8))

    story.append(body(
        "Vehicle classifications are preliminary model "
        "predictions and do not establish vehicle identities "
        "or confirm the vehicles involved."
    ))

    section("3. Camera Analysis")

    coverage = []

    for i in range(1, int(data.get("camera_count", 0)) + 1):

        coverage.append((
            f"Camera {i}",
            f"Sampled frames: "
            f"{data.get(f'camera_{i}_frames_analyzed', 0)}; "
            f"analyzed through: "
            f"{data.get(f'camera_{i}_analyzed_until_seconds', 'Unknown')} s"
        ))

    if coverage:
        table(coverage)

    section("4. Video Reconstruction")

    table([
        ("Synchronization",
         data.get("camera_synchronization", "Unknown")),
        ("Recording offsets",
         data.get("camera_offsets_seconds", "Unknown")),
        ("Reconstruction type",
         data.get("reconstruction_type", "Not available")),
        ("Extracted source window (seconds)",
         data.get("source_window_duration_seconds", "Unknown")),
        ("Output playback duration (seconds)",
         data.get("reconstructed_duration_seconds", "Unknown")),
        ("Video generated",
         "Yes" if data.get("reconstructed_video_available")
         else "No")
    ])

    if data.get("reconstruction_type") == "multi_camera_replay":
        story.append(body(
            "The output replays the extracted incident window "
            "from each camera consecutively. Repeated views "
            "do not represent separate incidents."
        ))

    section("5. Conclusions and Limitations")

    story.append(body(
        "CrashLens AI is an experimental computer vision "
        "application. Suspected collisions require human "
        "verification. Fault, injuries, vehicle identities "
        "and exact physical speeds cannot be established "
        "from these automated findings."
    ))

    story.append(body(
        "Camera synchronization is assumed unless known "
        "recording offsets have been supplied."
    ))

    def footer(canvas, document):

        canvas.setStrokeColor(colors.HexColor("#dce4ef"))
        canvas.line(42, 34, 553, 34)

        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(muted)

        canvas.drawString(
            42, 20, "CrashLens AI | Experimental analysis"
        )

        canvas.drawRightString(
            553, 20, f"Page {document.page}"
        )

    doc.build(
        story,
        onFirstPage=footer,
        onLaterPages=footer
    )

    return Path(destination)
