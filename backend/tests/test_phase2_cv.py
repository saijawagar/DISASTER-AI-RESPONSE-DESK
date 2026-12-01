from pathlib import Path
import cv2
import numpy as np

from app.cv.detector import DisasterObjectDetector
from app.cv.flood_segmenter import FloodSegmenter
from app.cv.video_annotator import UAVVideoAnnotator


def _make_synthetic_disaster_frame(width: int = 320, height: int = 240) -> np.ndarray:
    img = np.full((height, width, 3), (60, 80, 65), dtype=np.uint8)
    # Blue/cyan flooded region on the right half
    img[40:200, 160:300] = (200, 140, 40)  # BGR: high B & G, low R
    # Textured building-like rectangle on the left
    cv2.rectangle(img, (30, 50), (120, 150), (180, 180, 190), -1)
    cv2.line(img, (30, 50), (120, 150), (40, 40, 40), 3)
    cv2.line(img, (120, 50), (30, 150), (40, 40, 40), 3)
    return img


def test_damage_assessment_and_flood_segmentation():
    frame = _make_synthetic_disaster_frame()
    damage = DisasterObjectDetector.assess_damage_from_crop(frame[50:150, 30:120])
    assert damage in {"none", "minor", "major", "destroyed"}

    segmenter = FloodSegmenter()
    flood = segmenter.segment_image(frame)
    assert flood.flood_pixel_area > 5000
    assert len(flood.polygons_px) >= 1
    assert flood.coverage_ratio > 0.15


def test_uav_video_annotation(tmp_path: Path):
    in_vid = tmp_path / "sample_uav.mp4"
    out_vid = tmp_path / "annotated_uav.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(in_vid), fourcc, 10.0, (320, 240))
    frame = _make_synthetic_disaster_frame()
    for _ in range(6):
        writer.write(frame)
    writer.release()

    detector = DisasterObjectDetector(weights_path="nonexistent_local_weights.pt")
    segmenter = FloodSegmenter()
    annotator = UAVVideoAnnotator(detector=detector, segmenter=segmenter)
    summary = annotator.annotate_video(in_vid, out_vid, sample_stride=2, max_frames=10)

    assert summary["frames_processed"] == 6
    assert out_vid.exists() and out_vid.stat().st_size > 0
