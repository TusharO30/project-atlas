# Live prompt-driven segmentation

From this directory in PowerShell, install the CPU dependencies and run the offline verification.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_and_benchmark.py
```

The benchmark creates `sample/moving_target.mp4` and `sample/grounding.json`. It checks mask geometry against a 30-degree synthetic shape, verifies a blocked grounder leaves the frame loop responsive, and checks 120 frames for tracking, absence, reacquisition, and velocity. It reports mean and p95 CPU latency including overlay rendering, MP4 encoding, and JSONL output. Input decoding and media playback pacing are excluded from the processing-capacity figure.

Replay the fixture offline with its recorded boxes.

```powershell
.\.venv\Scripts\python.exe runner.py --video sample/moving_target.mp4 --prompt "the red rotated rectangle" --mock sample/grounding.json --out out
```

For the evaluator demo, copy `.env.example` to `.env` in this directory and populate `VISION_API_URL` with the full OpenAI-compatible Chat Completions endpoint, `VISION_API_KEY` with the evaluator's key, and `VISION_MODEL` with a vision-capable model name. Environment variables take precedence over `.env`. The adapter sends JPEG keyframes with an image input and requests a normalized bounding box or null. [OpenAI image inputs](https://platform.openai.com/docs/guides/images-vision)

```powershell
.\.venv\Scripts\python.exe runner.py --video C:/path/to/unseen.mp4 --prompt "the red coffee mug near the left edge" --preview
.\.venv\Scripts\python.exe runner.py --live 0 --prompt "the silver wrench" --preview
```

`--live` also accepts an OpenCV-supported stream URL or a directory of existing JPG/PNG frames in lexical order. Use `--directory-fps` when the directory's frame rate differs from 30. Press Esc or Q to stop preview. The callback API is `SegmenterTracker.process_frame(bgr_frame, timestamp_ms, description)`. Use increasing timestamps and a fixed frame resolution for a session.

Output defaults to `out/tracks.jsonl` and `out/annotated.mp4`. The callback result also includes the binary NumPy mask. Bounding boxes use `[x, y, width, height]`, principal axes use degrees in image coordinates modulo 180, and velocity is pixels per second for consecutive detections.

The single background worker grounds a keyframe and seeds a foreground palette with GrabCut. The frame loop segments within a window around the last accepted centroid, applies morphology, and rejects components with implausible displacement or area. The worker refreshes periodically and requests new grounding after a lost track. A low-contrast object, a similarly colored nearby distractor, or motion faster than the local search window can break tracking until semantic grounding recovers it. The fixture verifies the offline path. Live accuracy and latency depend on the supplied model and footage.


## Offline webcam demo

```powershell
.\.venv\Scripts\python.exe runner.py --live 0 --select-roi
```

Press S, drag a box around the target, and press Enter. Use a distinctive object such as a yellow box against a contrasting background. The tracker reports LOST when the object disappears and searches for a unique color, size, and shape match when it returns. Press S to select a different object or Q to finish. The recording and measurements are saved locally under out/webcam-demo/.