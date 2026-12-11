"""Asynchronous grounding, local mask tracking, and spatial measurements."""
from concurrent.futures import ThreadPoolExecutor
import logging
import math
import time

import cv2
import numpy as np


KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def geometry(mask):
    moments = cv2.moments(mask, binaryImage=True)
    area = int(moments["m00"])
    height, width = mask.shape
    if not area:
        return dict(centroid_px=None, centroid_norm=None, bbox=None,
                    orientation_deg=None, area_px=0, area_pct=0.0)
    cx, cy = moments["m10"] / area, moments["m01"] / area
    angle = 0.5 * math.degrees(math.atan2(2 * moments["mu11"], moments["mu20"] - moments["mu02"]))
    return dict(centroid_px=[cx, cy], centroid_norm=[cx / width, cy / height],
                bbox=list(cv2.boundingRect(mask)), orientation_deg=angle,
                area_px=area, area_pct=100 * area / mask.size)


def color_bins(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.int32) >> 4
    return (lab[:, :, 0] << 8) + (lab[:, :, 1] << 4) + lab[:, :, 2]


def clean(mask):
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, KERNEL)


def seed_appearance(grounder, frame, description, timestamp):
    box = grounder.locate(frame, description, timestamp)
    if box is None:
        return None
    if len(box) != 4 or any(not math.isfinite(v) for v in box):
        raise ValueError("Invalid grounding box")
    h, w = frame.shape[:2]
    left, top, right, bottom = np.clip(box, 0, 1) * [w, h, w, h]
    x, y = max(1, int(left) - 3), max(1, int(top) - 3)
    right, bottom = min(w - 1, math.ceil(right) + 3), min(h - 1, math.ceil(bottom) + 3)
    if right - x < 8 or bottom - y < 8:
        return None

    # Segment the grounded keyframe with GrabCut using surrounding pixels as background.
    padding = max(16, int(max(right - x, bottom - y) * 0.25))
    x0, y0 = max(0, x - padding), max(0, y - padding)
    crop = frame[y0:min(h, bottom + padding), x0:min(w, right + padding)]
    labels = np.zeros(crop.shape[:2], np.uint8)
    models = [np.zeros((1, 65), np.float64) for _ in range(2)]
    cv2.grabCut(crop, labels, (x - x0, y - y0, right - x, bottom - y),
                *models, 3, cv2.GC_INIT_WITH_RECT)
    mask = clean((labels & 1).astype(np.uint8))
    count, components, stats, centers = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    selected = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[selected, cv2.CC_STAT_AREA])
    if area < 32:
        return None
    foreground = components == selected
    bins = color_bins(crop)
    fg = np.bincount(bins[foreground], minlength=4096) / area
    bg = np.bincount(bins[~foreground], minlength=4096) / max(1, np.count_nonzero(~foreground))
    palette = (fg > 0.0008) & (fg > 2.5 * bg)
    if not np.any(palette):
        return None
    return palette, centers[selected] + [x0, y0], area


class SegmenterTracker:
    def __init__(self, grounder, refresh_ms=4000, retry_ms=250, max_seed_age_ms=6000):
        self.grounder = grounder
        self.refresh_ms = refresh_ms
        self.retry_ms = retry_ms
        self.max_seed_age_ms = max_seed_age_ms
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.description = None
        self.frame_idx = 0
        self._reset()

    def _reset(self):
        self.last_request = -math.inf
        self.last_sync = None
        self.appearance = None
        self.previous = None
        self.was_lost = False
        self.status = "REACQUIRING"

    def close(self):
        self.worker.shutdown(wait=False, cancel_futures=True)

    def _poll(self, timestamp, signature):
        if self.pending is None or not self.pending.done():
            return
        future, self.pending = self.pending, None
        try:
            seed = future.result()
        except Exception as exc:
            logging.warning("Grounding keyframe failed (%s)", type(exc).__name__)
            return
        if self.request_signature != signature or timestamp - self.request_time > self.max_seed_age_ms:
            return
        if seed is None:
            self.appearance = self.previous = None
            self.was_lost = True
            self.status = "LOST"
            return
        if self.previous is not None:
            last_center = self.previous[0]
            # A delayed periodic refresh should not snap a healthy track to a different instance.
            if np.linalg.norm(seed[1] - last_center) > max(32, math.sqrt(seed[2])):
                return
            seed = (seed[0], last_center, seed[2])
        else:
            self.status = "REACQUIRING"
        self.appearance = seed
        self.last_sync = self.request_time

    def _mask(self, frame):
        empty = np.zeros(frame.shape[:2], np.uint8)
        if self.appearance is None:
            return empty
        palette, center, expected_area = self.appearance
        radius = max(30, math.sqrt(expected_area) * 1.5)
        h, w = empty.shape
        x0, y0 = max(0, int(center[0] - radius)), max(0, int(center[1] - radius))
        x1, y1 = min(w, math.ceil(center[0] + radius)), min(h, math.ceil(center[1] + radius))
        crop = frame[y0:y1, x0:x1]
        mask = clean(palette[color_bins(crop)].astype(np.uint8))
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        best_label, best_score = 0, math.inf
        for label in range(1, count):
            area = stats[label, cv2.CC_STAT_AREA]
            ratio = area / expected_area
            distance = np.linalg.norm(centers[label] + [x0, y0] - center)
            if ratio < 0.30 or ratio > 2.4 or distance > radius * 0.65:
                continue
            # A component touching the search window edge may be a truncated background region.
            x, y, width, height = stats[label, :4]
            touches_search_edge = (
                (x == 0 and x0 > 0) or (y == 0 and y0 > 0)
                or (x + width == mask.shape[1] and x1 < w)
                or (y + height == mask.shape[0] and y1 < h)
            )
            if touches_search_edge:
                continue
            score = distance / radius + abs(math.log(ratio))
            if score < best_score:
                best_label, best_score = label, score
        if best_label:
            empty[y0:y1, x0:x1] = (labels == best_label).astype(np.uint8)
        return empty

    def process_frame(self, frame, timestamp, description):
        """Process a BGR frame. Timestamp and all reported time fields use milliseconds."""
        start = time.perf_counter()
        signature = description, frame.shape
        if signature != self.description:
            self._reset()
            self.description = signature
        self._poll(timestamp, signature)
        mask = self._mask(frame)
        result = geometry(mask)
        displacement = velocity = None
        center = result["centroid_px"]
        if center is not None:
            if self.previous is not None:
                previous_center, previous_time = self.previous
                displacement = (np.asarray(center) - previous_center).tolist()
                if timestamp > previous_time:
                    velocity = [value * 1000 / (timestamp - previous_time) for value in displacement]
            self.status = "REACQUIRING" if self.was_lost and self.previous is None else "TRACKING"
            if self.status == "TRACKING":
                self.was_lost = False
            self.previous = np.asarray(center), timestamp
            palette, _, area = self.appearance
            self.appearance = palette, np.asarray(center), 0.9 * area + 0.1 * result["area_px"]
        elif self.appearance is not None:
            self.status = "LOST"
            self.was_lost = True
            self.appearance = self.previous = None
        interval = self.refresh_ms if self.appearance is not None else self.retry_ms
        if self.pending is None and timestamp - self.last_request >= interval:
            self.last_request = self.request_time = timestamp
            self.request_signature = signature
            self.pending = self.worker.submit(seed_appearance, self.grounder, frame.copy(), description, timestamp)
        elapsed = max(time.perf_counter() - start, 1e-9)
        result.update(mask=mask, frame_idx=self.frame_idx, timestamp_ms=timestamp,
                      status=self.status, displacement_px=displacement, velocity_px_s=velocity,
                      fps_instant=1 / elapsed, processing_ms=elapsed * 1000,
                      vlm_sync_age_ms=None if self.last_sync is None else timestamp - self.last_sync)
        self.frame_idx += 1
        return result
