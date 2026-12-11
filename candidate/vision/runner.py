"""Run the same frame processor on a video, camera, stream URL, or image directory."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from grounder import VisionGrounder
from segmenter_tracker import SegmenterTracker


def annotate(frame, result):
    output = frame.copy()
    mask = result["mask"]
    foreground = mask.astype(bool)
    output[foreground] = output[foreground] * 0.55 + np.array([65, 220, 70]) * 0.45
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, (45, 255, 75), 2)
    if result["centroid_px"] is not None:
        center = tuple(round(value) for value in result["centroid_px"])
        angle = np.radians(result["orientation_deg"])
        tip = center[0] + round(36 * np.cos(angle)), center[1] + round(36 * np.sin(angle))
        cv2.drawMarker(output, center, (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.arrowedLine(output, center, tip, (0, 230, 255), 2, tipLength=0.25)
    status = f'{result["status"]} | {result["fps_instant"]:.0f} FPS'
    cv2.rectangle(output, (8, 8), (280, 40), (25, 25, 25), -1)
    cv2.putText(output, status, (15, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def frames(source, file_mode, directory_fps):
    path = Path(source)
    if not file_mode and path.is_dir():
        images = sorted(p for p in path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for index, image in enumerate(images):
            frame = cv2.imread(str(image))
            if frame is None:
                raise ValueError(f"Could not decode {image}")
            yield frame, index * 1000 / directory_fps, directory_fps, True
        return
    capture = cv2.VideoCapture(int(source) if not file_mode and source.isdecimal() else source)
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open input {source}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and fps > 0 else 30.0
    started = time.perf_counter()
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = index * 1000 / fps if file_mode else (time.perf_counter() - started) * 1000
            yield frame, timestamp, fps, file_mode
            index += 1
    finally:
        capture.release()


def run(source, file_mode, prompt, grounder, output_dir, preview=False, directory_fps=30):
    output_dir.mkdir(parents=True, exist_ok=True)
    tracker = SegmenterTracker(grounder)
    writer = None
    start = time.perf_counter()
    latencies = []
    cv2.setNumThreads(1)
    frame_source = frames(source, file_mode, directory_fps)
    try:
        with (output_dir / "tracks.jsonl").open("w", encoding="utf-8") as tracks:
            for frame, timestamp, fps, recorded in frame_source:
                # Replay recordings on their media clock so the background worker
                # has the same update opportunities as with a live source.
                if recorded:
                    remaining = timestamp / 1000 - (time.perf_counter() - start)
                    if remaining > 0:
                        time.sleep(remaining)
                frame_start = time.perf_counter()
                result = tracker.process_frame(frame, timestamp, prompt)
                overlay = annotate(frame, result)
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(output_dir / "annotated.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError("Could not create annotated MP4")
                writer.write(overlay)
                result.pop("mask")
                tracks.write(json.dumps(result, allow_nan=False) + "\n")
                latencies.append((time.perf_counter() - frame_start) * 1000)
                if preview:
                    cv2.imshow("ATLAS vision", overlay)
                    if cv2.waitKey(1) & 0xff in (27, ord("q")):
                        break
    finally:
        frame_source.close()
        tracker.close()
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()
    if not latencies:
        raise ValueError("Input yielded no frames")
    return latencies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video")
    source.add_argument("--live")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--mock", type=Path, help="Offline keyframe bounding boxes in JSON")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--directory-fps", type=float, default=30)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("out"))
    args = parser.parse_args()
    if not np.isfinite(args.directory_fps) or args.directory_fps <= 0:
        parser.error("--directory-fps must be positive")
    try:
        grounder = VisionGrounder(args.mock)
    except KeyError as exc:
        parser.error(f"Set {exc.args[0]} in the environment or .env, or pass --mock")
    latencies = run(args.video or args.live, args.video is not None, args.prompt,
                    grounder, args.out, args.preview, args.directory_fps)
    print(f"Frames: {len(latencies)}, mean processing: {np.mean(latencies):.2f} ms, "
          f"p95: {np.percentile(latencies, 95):.2f} ms (excludes capture and replay pacing)")


if __name__ == "__main__":
    main()
