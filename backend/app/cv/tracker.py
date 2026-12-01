from dataclasses import dataclass
from typing import Any

from app.cv.detector import DetectionResult


def _iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


@dataclass
class TrackedObject:
    track_id: int
    label: str
    confidence: float
    damage_level: str
    bbox_px: list[float]
    frame_number: int
    timestamp_s: float
    model_name: str
    inference_mode: str


class IOUTracker:
    """
    Lightweight IoU-based multi-frame object tracker to assign persistent track IDs
    across UAV video frames and prevent duplicate object counts.
    """

    def __init__(self, iou_threshold: float = 0.35, max_missed: int = 5):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_id = 1
        self._active: dict[int, dict[str, Any]] = {}
        self.unique_tracks: dict[int, TrackedObject] = {}

    def update(
        self,
        detections: list[DetectionResult],
        frame_number: int,
        timestamp_s: float,
    ) -> list[TrackedObject]:
        matched_tracks: set[int] = set()
        frame_tracks: list[TrackedObject] = []

        for det in detections:
            best_tid = None
            best_iou = self.iou_threshold
            for tid, state in self._active.items():
                if tid in matched_tracks:
                    continue
                if state["label"] != det.label:
                    continue
                score = _iou(state["bbox_px"], det.bbox_px)
                if score >= best_iou:
                    best_iou = score
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_id
                self._next_id += 1

            matched_tracks.add(best_tid)
            self._active[best_tid] = {
                "label": det.label,
                "bbox_px": det.bbox_px,
                "missed": 0,
            }
            obj = TrackedObject(
                track_id=best_tid,
                label=det.label,
                confidence=det.confidence,
                damage_level=det.damage_level,
                bbox_px=det.bbox_px,
                frame_number=frame_number,
                timestamp_s=round(timestamp_s, 3),
                model_name=det.model_name,
                inference_mode=det.inference_mode,
            )
            frame_tracks.append(obj)

            # Keep highest-confidence observation per unique track_id
            prev = self.unique_tracks.get(best_tid)
            if prev is None or obj.confidence > prev.confidence:
                self.unique_tracks[best_tid] = obj

        # Age unmatched tracks
        stale = []
        for tid, state in self._active.items():
            if tid not in matched_tracks:
                state["missed"] += 1
                if state["missed"] > self.max_missed:
                    stale.append(tid)
        for tid in stale:
            del self._active[tid]

        return frame_tracks
