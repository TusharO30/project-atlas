"""Generate a fixture, verify geometry and reacquisition, and measure CPU latency."""
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from grounder import VisionGrounder
from runner import ManualGrounder, run
from segmenter_tracker import geometry, SegmenterTracker


ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 640, 480
PROMPT = "the red rotated rectangle"


def shape(cx, cy):
    return cv2.boxPoints(((cx, cy), (96, 44), 30)).round().astype(np.int32)


def geometry_test():
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillConvexPoly(mask, shape(320, 240), 1)
    measured = geometry(mask)
    assert np.linalg.norm(np.array(measured["centroid_px"]) - [320, 240]) < 0.5, measured
    assert abs(measured["area_px"] - 96 * 44) / (96 * 44) < 0.06, measured
    angle = measured["orientation_deg"]
    assert abs((angle - 30 + 90) % 180 - 90) < 1.0, measured


def fixture():
    folder = ROOT / "sample"
    folder.mkdir(exist_ok=True)
    video = folder / "moving_target.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (WIDTH, HEIGHT))
    assert writer.isOpened()
    keyframes = []
    try:
        for index in range(120):
            frame = np.full((HEIGHT, WIDTH, 3), (32, 47, 54), np.uint8)
            cv2.circle(frame, (570, 100), 35, (180, 140, 25), -1)
            bbox = None
            if index < 38 or index >= 62:
                cx = 135 + index * 2 if index < 38 else 370 + (index - 62) * 2
                polygon = shape(cx, 238)
                cv2.fillConvexPoly(frame, polygon, (20, 36, 212))
                lo = polygon.min(axis=0) - 1
                hi = polygon.max(axis=0) + 2
                bbox = [lo[0] / WIDTH, lo[1] / HEIGHT, hi[0] / WIDTH, hi[1] / HEIGHT]
            keyframes.append({"at_ms": index * 1000 / 30, "bbox": bbox})
            writer.write(frame)
    finally:
        writer.release()
    mock = folder / "grounding.json"
    mock.write_text(json.dumps(keyframes, indent=2), encoding="utf-8")
    return video, mock


def verify_tracks(rows):
    assert len(rows) == 120
    before = rows[12:38]
    assert all(row["status"] == "TRACKING" for row in before), before
    assert all(row["status"] == "LOST" and row["area_px"] == 0 for row in rows[38:62])
    transitions = [row["status"] for row in rows[62:80]]
    reacquired = transitions.index("REACQUIRING")
    assert "TRACKING" in transitions[reacquired + 1:], transitions
    for row in rows[80:]:
        expected_x = 370 + (row["frame_idx"] - 62) * 2
        assert math.dist(row["centroid_px"], [expected_x, 238]) < 3, row
        assert abs(row["area_px"] - 96 * 44) / (96 * 44) < 0.12, row
        assert abs(row["velocity_px_s"][0] - 60) < 12, row


def verify_nonblocking():
    from threading import Event

    entered, release = Event(), Event()

    class SlowGrounder:
        def locate(self, frame, description, timestamp):
            entered.set()
            release.wait(2)
            return None

    tracker = SegmenterTracker(SlowGrounder())
    try:
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        tracker.process_frame(frame, 0, PROMPT)
        assert entered.wait(1)
        start = time.perf_counter()
        result = tracker.process_frame(frame, 33, PROMPT)
        assert time.perf_counter() - start < 0.25
        assert result["status"] == "REACQUIRING"
    finally:
        release.set()
        tracker.close()


def verify_manual_tracking():
    grounder = ManualGrounder()
    grounder.selection = (0, [0.23, 0.29, 0.40, 0.46])
    tracker = grounder.tracker()
    try:
        for index in range(180):
            frame = np.full((HEIGHT, WIDTH, 3), (64, 64, 64), np.uint8)
            visible = index not in (60, 61) and not 90 <= index < 130
            cv2.rectangle(frame, (510, 300), (533, 320), (12, 215, 235), -1)
            if visible:
                x = 150 + index if index < 130 else 310 + index - 130
                cv2.rectangle(frame, (x, 142), (x + 100, 215), (12, 215, 235), -1)
            result = tracker.process_frame(frame, index * 1000 / 30, PROMPT)
            if index == 0:
                # Synchronize setup outside the per-frame path for a deterministic test.
                tracker.pending.result(timeout=5)
            else:
                assert (result["area_px"] > 0) == (visible and index != 130), (index, result["status"])
                if index == 131:
                    assert result["status"] == "REACQUIRING", result
        assert result["status"] == "TRACKING"
        assert tracker.last_request == 0
    finally:
        tracker.close()


def main():
    geometry_test()
    verify_nonblocking()
    verify_manual_tracking()
    video, mock = fixture()
    out = ROOT / "out"
    latencies = run(str(video), True, PROMPT, VisionGrounder(mock), out)
    rows = [json.loads(line) for line in (out / "tracks.jsonl").read_text().splitlines()]
    verify_tracks(rows)
    mean, p95 = float(np.mean(latencies)), float(np.percentile(latencies, 95))
    fps = 1000 / mean
    assert fps >= 15 and p95 <= 1000 / 15, (fps, p95)
    print(f"PASS: geometry, async grounding, 120-frame occlusion/reacquisition and motion checks")
    print(f"640x480 CPU | {fps:.1f} FPS processing capacity | mean {mean:.2f} ms | p95 {p95:.2f} ms")
    print("Includes mask processing, overlay, MP4 encode, and JSONL writes; excludes input decode and replay pacing.")


if __name__ == "__main__":
    main()
