import math
import itertools
from collections import defaultdict

import cv2
import numpy as np


def center(box):
    return np.array([
        (box[0] + box[2]) / 2,
        (box[1] + box[3]) / 2
    ])


def overlap(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)

    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    union = area_a + area_b - intersection

    return float(intersection / union) if union > 0 else 0.0


def velocity(a, b):
    dt = max(0.001, b[0] - a[0])
    return (center(b[1]) - center(a[1])) / dt


def motion_disrupted(history):

    old = velocity(history[-3], history[-2])
    new = velocity(history[-2], history[-1])

    old_speed = np.linalg.norm(old)
    new_speed = np.linalg.norm(new)

    box = history[-2][1]

    scale = max(
        10,
        math.hypot(box[2]-box[0], box[3]-box[1])
    )

    if old_speed < 0.15 * scale:
        return False

    sudden_stop = new_speed < old_speed * 0.6

    cosine = np.dot(old, new) / max(
        0.001, old_speed * new_speed
    )

    direction_change = (
        new_speed > 0.1 * scale and cosine < 0.25
    )

    return bool(sudden_stop or direction_change)


def collision_signals(history_a, history_b):

    if len(history_a) < 3 or len(history_b) < 3:
        return None

    a = history_a[-3:]
    b = history_b[-3:]

    if any(abs(x[0]-y[0]) > 0.001 for x, y in zip(a, b)):
        return None

    prior_distance = np.linalg.norm(
        center(a[0][1]) - center(b[0][1])
    )

    near_distance = np.linalg.norm(
        center(a[1][1]) - center(b[1][1])
    )

    converging = near_distance < prior_distance * 0.85

    pair_overlap = max(
        overlap(a[1][1], b[1][1]),
        overlap(a[2][1], b[2][1])
    )

    disrupted = (
        motion_disrupted(a) or motion_disrupted(b)
    )

    if not (converging and pair_overlap > 0.08 and disrupted):
        return None

    event_time = (
        a[1][0]
        if overlap(a[1][1], b[1][1]) > 0.08
        else a[2][0]
    )

    return {
        "timestamp_seconds": round(float(event_time), 2),
        "status": "suspected_collision",
        "overlap": round(pair_overlap, 3),
        "vehicle_types": [a[-1][2], b[-1][2]],
        "signals": [
            "converging_positions",
            "bounding_box_overlap",
            "disrupted_vehicle_motion"
        ]
    }


def analyze_camera(path, model, max_samples=140):

    capture = cv2.VideoCapture(str(path))

    if not capture.isOpened():
        raise ValueError("Could not open video")

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if not math.isfinite(fps) or fps <= 0 or frame_count <= 0:
            raise ValueError("Invalid video metadata")

        scan_frames = min(frame_count, int(fps * 120))

        stride = max(
            1,
            math.ceil(fps / 4),
            math.ceil(scan_frames / max_samples)
        )

        interval = stride / fps

        histories = defaultdict(list)

        next_id = 1
        sampled = 0
        observed = set()
        events = []
        last_timestamp = 0.0

        for frame_index in range(scan_frames):

            if not capture.grab():
                break

            if frame_index % stride != 0:
                continue

            ok, frame = capture.retrieve()

            if not ok:
                continue

            timestamp = frame_index / fps

            result = model.predict(
                frame,
                device="cpu",
                imgsz=416,
                conf=0.20,
                max_det=60,
                verbose=False
            )[0]

            detections = []

            if result.boxes is not None:

                for box in result.boxes:

                    coords = box.xyxy[0].cpu().numpy()

                    cls = int(box.cls.item())

                    name = str(result.names[cls])

                    detections.append((coords, name))
                    observed.add(name)

            active = {
                track_id: history[-1]
                for track_id, history in histories.items()
                if timestamp-history[-1][0] <= interval*1.6
            }

            proposals = []

            for track_id, old in active.items():

                for index, (coords, name) in enumerate(detections):

                    old_box = old[1]

                    scale = max(
                        10,
                        math.hypot(
                            old_box[2]-old_box[0],
                            old_box[3]-old_box[1]
                        )
                    )

                    distance = np.linalg.norm(
                        center(old_box) - center(coords)
                    ) / scale

                    iou = overlap(old_box, coords)

                    if distance < 1.4 or iou > 0.05:
                        proposals.append(
                            (distance-iou, track_id, index)
                        )

            assigned_tracks = set()
            assigned_detections = set()
            visible = []

            for _, track_id, index in sorted(proposals):

                if (
                    track_id in assigned_tracks
                    or index in assigned_detections
                ):
                    continue

                coords, name = detections[index]

                histories[track_id].append(
                    (timestamp, coords, name)
                )

                histories[track_id] = histories[track_id][-5:]

                assigned_tracks.add(track_id)
                assigned_detections.add(index)
                visible.append(track_id)

            for index, (coords, name) in enumerate(detections):

                if index in assigned_detections:
                    continue

                histories[next_id].append(
                    (timestamp, coords, name)
                )

                visible.append(next_id)
                next_id += 1

            for a, b in itertools.combinations(visible, 2):

                candidate = collision_signals(
                    histories[a], histories[b]
                )

                if candidate:

                    candidate["track_ids"] = [a, b]

                    if not events or (
                        candidate["timestamp_seconds"]
                        - events[-1]["timestamp_seconds"] > 2
                    ):
                        events.append(candidate)

            sampled += 1
            last_timestamp = timestamp

        return {
            "frames_analyzed": sampled,
            "analyzed_until_seconds": round(last_timestamp, 2),
            "vehicle_types_observed": sorted(observed),
            "suspected_collisions": events
        }

    finally:
        capture.release()
