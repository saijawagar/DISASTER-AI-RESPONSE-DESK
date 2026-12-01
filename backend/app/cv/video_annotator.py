import shutil
import subprocess
from pathlib import Path
import cv2
import numpy as np

from app.cv.detector import DisasterObjectDetector
from app.cv.flood_segmenter import FloodSegmenter
from app.cv.tracker import IOUTracker, TrackedObject


class UAVVideoAnnotator:
    """Generates annotated UAV video with multi-frame object tracking, damage levels, and flood masks."""

    def __init__(self, detector: DisasterObjectDetector, segmenter: FloodSegmenter):
        self.detector = detector
        self.segmenter = segmenter

    def annotate_video(
        self,
        input_video: Path,
        output_video: Path,
        sample_stride: int = 3,
        max_frames: int = 120,
    ) -> dict[str, object]:
        cap = cv2.VideoCapture(str(input_video))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {input_video}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        output_video.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        raw_out = output_video.with_name(f".raw_{output_video.name}")
        writer = cv2.VideoWriter(str(raw_out), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not initialize VideoWriter for {output_video}")

        tracker = IOUTracker()
        frame_idx = 0
        last_tracks: list[TrackedObject] = []
        last_flood_ratio = 0.0

        try:
            while frame_idx < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_idx % sample_stride == 0:
                    dets = self.detector.detect_image(frame)
                    ts_s = frame_idx / float(fps)
                    last_tracks = tracker.update(dets, frame_number=frame_idx, timestamp_s=ts_s)
                    flood = self.segmenter.segment_image(frame)
                    last_flood_ratio = flood.coverage_ratio

                annotated = self._draw_overlay(frame, last_tracks, last_flood_ratio, frame_idx, len(tracker.unique_tracks))
                writer.write(annotated)
                frame_idx += 1
        finally:
            cap.release()
            writer.release()

        # Transcode to H.264 for HTML5 <video> browser compatibility when ffmpeg is available
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin and raw_out.exists():
            proc = subprocess.run(
                [
                    ffmpeg_bin, "-y", "-i", str(raw_out),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(output_video),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if proc.returncode == 0 and output_video.exists():
                raw_out.unlink(missing_ok=True)
            else:
                raw_out.replace(output_video)
        elif raw_out.exists():
            raw_out.replace(output_video)

        unique_list = list(tracker.unique_tracks.values())
        return {
            "frames_processed": frame_idx,
            "fps": float(fps),
            "unique_tracked_objects": len(unique_list),
            "tracked_detections": unique_list,
            "output_video_path": str(output_video),
        }

    @staticmethod
    def _draw_overlay(
        frame: np.ndarray,
        tracks: list[TrackedObject],
        flood_ratio: float,
        frame_idx: int,
        unique_total: int,
    ) -> np.ndarray:
        canvas = frame.copy()
        for tr in tracks:
            x1, y1, x2, y2 = [int(v) for v in tr.bbox_px]
            color = (0, 0, 255) if tr.damage_level in {"major", "destroyed"} else (0, 200, 120)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            text = f"ID#{tr.track_id} {tr.label} {tr.confidence:.2f} [{tr.damage_level}]"
            cv2.putText(canvas, text, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        hud = f"Frame {frame_idx} | Unique Tracks: {unique_total} | Flood: {flood_ratio * 100:.1f}%"
        cv2.rectangle(canvas, (8, 8), (470, 36), (16, 38, 29), -1)
        cv2.putText(canvas, hud, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        return canvas
