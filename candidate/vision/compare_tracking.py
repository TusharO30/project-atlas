"""Compare spatial accuracy, false tracking, and recovery against the submitted tracker."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

from runner import annotate
from segmenter_tracker import SegmenterTracker

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT, FPS = 640, 480, 30
ABSENT_START, RETURN_FRAME, FRAME_COUNT = 54, 78, 126
PROMPT = "the moving red bar"


def shape(frame_index):
    if frame_index < ABSENT_START:
        return (102 + 8 * min(frame_index, 36), 215)
    if frame_index >= RETURN_FRAME:
        return (115 + 7 * (frame_index - RETURN_FRAME), 175)
    return None


def fixture(frame_index):
    frame = np.full((HEIGHT, WIDTH, 3), (32, 47, 54), np.uint8)
    truth = np.zeros(frame.shape[:2], np.uint8)
    center = shape(frame_index)
    if center is not None:
        polygon = cv2.boxPoints((center, (96, 34), 12)).round().astype(np.int32)
        cv2.fillConvexPoly(truth, polygon, 1)
        frame[truth > 0] = (20, 36, 212)
        # A contrasting mark inside the bar supplies additional optical-flow features.
        cv2.circle(frame, (center[0] - 18, center[1]), 5, (31, 49, 232), -1)
    if frame_index >= 37:
        distractor = cv2.boxPoints(((390, 263), (96, 34), 12)).round().astype(np.int32)
        cv2.fillConvexPoly(frame, distractor, (20, 36, 212))
    return frame, truth


class FixtureGrounder:
    def locate(self, frame, description, timestamp):
        center = shape(round(timestamp * FPS / 1000))
        if center is None:
            return None
        x, y = center
        return [(x - 52) / WIDTH, (y - 29) / HEIGHT,
                (x + 52) / WIDTH, (y + 29) / HEIGHT]


def previous_tracker(revision):
    source = subprocess.check_output(
        ["git", "show", f"{revision}:candidate/vision/segmenter_tracker.py"],
        cwd=ROOT, text=True)
    namespace = {"__name__": "comparison_baseline"}
    exec(compile(source, f"{revision}:segmenter_tracker.py", "exec"), namespace)
    return namespace["SegmenterTracker"]


def summarize(rows):
    visible = [row for row in rows[12:] if row["visible"]]
    absent = rows[ABSENT_START:RETURN_FRAME]
    recovered = next((row["frame"] for row in rows[RETURN_FRAME:]
                      if row["status"] == "TRACKING" and row["iou"] > 0.5), None)
    return {
        "mean_visible_mask_iou": round(float(np.mean([row["iou"] for row in visible])), 4),
        "false_positive_absence_frames": sum(row["area"] > 0 for row in absent),
        "reacquisition_ms": None if recovered is None else round((recovered - RETURN_FRAME) * 1000 / FPS, 1),
        "p95_processing_ms": round(float(np.percentile([row["ms"] for row in rows], 95)), 2),
    }


def compare(revision, output):
    cv2.setNumThreads(1)
    trackers = [previous_tracker(revision)(FixtureGrounder()), SegmenterTracker(FixtureGrounder())]
    rows = [[], []]
    output.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output / "tracking_comparison.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), FPS, (2 * WIDTH, HEIGHT))
    try:
        if not writer.isOpened():
            raise RuntimeError("Could not create comparison video")
        started = time.perf_counter()
        for index in range(FRAME_COUNT):
            delay = index / FPS - (time.perf_counter() - started)
            if delay > 0:
                time.sleep(delay)
            frame, truth = fixture(index)
            timestamp = index * 1000 / FPS
            panels = []
            for tracker, measurements, label in zip(trackers, rows, ("Pushed baseline", "Motion-guided")):
                result = tracker.process_frame(frame, timestamp, PROMPT)
                intersection = np.count_nonzero(truth & result["mask"])
                union = np.count_nonzero(truth | result["mask"])
                measurements.append(dict(frame=index, visible=bool(truth.any()),
                                         iou=intersection / union if union else 1.0,
                                         area=result["area_px"], status=result["status"],
                                         ms=result["processing_ms"]))
                panel = annotate(frame, result)
                cv2.putText(panel, label, (16, HEIGHT - 18), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2, cv2.LINE_AA)
                panels.append(panel)
            writer.write(np.hstack(panels))
    finally:
        writer.release()
        for tracker in trackers:
            tracker.close()
    before, after = [summarize(results) for results in rows]
    report = dict(against=revision, frames=FRAME_COUNT, before=before, after=after)
    (output / "tracking_comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    assert after["false_positive_absence_frames"] == 0, after
    assert after["mean_visible_mask_iou"] >= 0.85, after
    assert after["reacquisition_ms"] is not None and after["reacquisition_ms"] < 500, after
    assert after["p95_processing_ms"] < 1000 / 15, after


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--against", default="9a334c5")
    parser.add_argument("--out", type=Path, default=ROOT / "out")
    args = parser.parse_args()
    compare(args.against, args.out)
