from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@dataclass
class FloodMaskResult:
    polygons_px: list[list[list[float]]]  # list of polygons, each [[x, y], ...]
    flood_pixel_area: float
    coverage_ratio: float
    severity: str
    inference_mode: str = "spectral_hsv_heuristic_fallback"


class FloodSegmenter:
    """
    Segments standing/flood water regions using HSV + blue/cyan water-index thresholding
    accelerated with PyTorch tensor masking and OpenCV morphological cleanup.
    """

    def segment_image(self, image_bgr: np.ndarray, min_area_px: int = 150) -> FloodMaskResult:
        if image_bgr is None or image_bgr.size == 0:
            return FloodMaskResult([], 0.0, 0.0, "low")

        h, w = image_bgr.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        if torch is not None:
            t_rgb = torch.from_numpy(rgb)
            r_ch, g_ch, b_ch = t_rgb[:, :, 0], t_rgb[:, :, 1], t_rgb[:, :, 2]
            water_cue = ((b_ch - r_ch > 0.05) & ((g_ch + b_ch) > 1.2 * r_ch)).numpy()
        else:
            r_ch, g_ch, b_ch = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
            water_cue = (b_ch - r_ch > 0.05) & ((g_ch + b_ch) > 1.2 * r_ch)

        hsv_mask = cv2.inRange(hsv, np.array([75, 25, 25]), np.array([135, 255, 230]))
        combined = (water_cue.astype(np.uint8) * 255) & hsv_mask

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polygons: list[list[list[float]]] = []
        total_area = 0.0

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area_px:
                continue
            epsilon = 0.01 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            pts = [[float(pt[0][0]), float(pt[0][1])] for pt in approx]
            if len(pts) >= 3:
                polygons.append(pts)
                total_area += area

        coverage = total_area / float(h * w) if (h * w) > 0 else 0.0
        if coverage >= 0.40:
            severity = "critical"
        elif coverage >= 0.20:
            severity = "high"
        elif coverage >= 0.05:
            severity = "moderate"
        else:
            severity = "low"

        return FloodMaskResult(
            polygons_px=polygons,
            flood_pixel_area=round(total_area, 2),
            coverage_ratio=round(coverage, 4),
            severity=severity,
        )

    def segment_file(self, image_path: Path) -> FloodMaskResult:
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        return self.segment_image(img)
