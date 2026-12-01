from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@dataclass
class DetectionResult:
    label: str
    confidence: float
    damage_level: str
    bbox_px: list[float]  # [x1, y1, x2, y2]
    model_name: str
    inference_mode: str


class DisasterObjectDetector:
    """Runs YOLOv8 object detection + PyTorch/OpenCV structural damage assessment."""

    def __init__(self, weights_path: str = "yolov8n.pt"):
        self.weights_path = weights_path
        self._model = None
        self._load_error: str | None = None

    def _ensure_model(self) -> bool:
        if self._model is not None:
            return True
        if self._load_error is not None:
            return False
        try:
            from ultralytics import YOLO
            self._model = YOLO(self.weights_path)
            return True
        except Exception as exc:
            self._load_error = str(exc)
            return False

    @staticmethod
    def assess_damage_from_crop(crop_bgr: np.ndarray) -> str:
        """
        Evaluates structural damage cues (edge fragmentation + variance) using PyTorch tensors.
        Returns one of: none, minor, major, destroyed.
        """
        if crop_bgr.size == 0:
            return "none"
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 180)
        if torch is not None:
            tensor_edges = torch.from_numpy(edges.astype(np.float32) / 255.0)
            tensor_gray = torch.from_numpy(gray.astype(np.float32) / 255.0)
            edge_density = float(tensor_edges.mean().item())
            intensity_std = float(tensor_gray.std().item())
        else:
            edge_density = float((edges.astype(np.float32) / 255.0).mean())
            intensity_std = float((gray.astype(np.float32) / 255.0).std())

        score = 0.6 * edge_density + 0.4 * intensity_std
        if score >= 0.30:
            return "destroyed"
        if score >= 0.22:
            return "major"
        if score >= 0.14:
            return "minor"
        return "none"

    def detect_image(self, image_bgr: np.ndarray, conf_threshold: float = 0.25) -> list[DetectionResult]:
        if image_bgr is None or image_bgr.size == 0:
            return []

        results: list[DetectionResult] = []
        if self._ensure_model():
            preds = self._model.predict(source=image_bgr, conf=conf_threshold, verbose=False)
            for pred in preds:
                names = pred.names
                for box in pred.boxes:
                    xyxy = [float(v) for v in box.xyxy[0].tolist()]
                    conf = float(box.conf[0].item())
                    cls_id = int(box.cls[0].item())
                    label = str(names.get(cls_id, f"class_{cls_id}"))
                    x1, y1, x2, y2 = [max(0, int(v)) for v in xyxy]
                    crop = image_bgr[y1:y2, x1:x2]
                    damage = self.assess_damage_from_crop(crop)
                    results.append(
                        DetectionResult(
                            label=label,
                            confidence=round(conf, 4),
                            damage_level=damage,
                            bbox_px=[round(v, 2) for v in xyxy],
                            model_name=Path(self.weights_path).name,
                            inference_mode=(
                                "visdrone_finetuned_yolov8"
                                if "visdrone" in self.weights_path.lower()
                                else "pretrained_coco_plus_heuristic_fallback"
                            ),
                        )
                    )
        return results

    def detect_file(self, image_path: Path, conf_threshold: float = 0.25) -> dict[str, Any]:
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        detections = self.detect_image(img, conf_threshold=conf_threshold)
        return {
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
            "model_loaded": self._model is not None,
            "load_error": self._load_error,
            "detections": detections,
        }
