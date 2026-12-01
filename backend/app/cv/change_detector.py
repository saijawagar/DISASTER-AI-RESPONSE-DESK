from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class ChangeRegion:
    bbox_px: list[float]  # [x1, y1, x2, y2]
    area_px: float
    mean_diff: float
    severity: str


class BeforeAfterChangeDetector:
    """
    Aligns a post-disaster image to a pre-disaster reference image using ORB + RANSAC homography
    (with ECC affine fallback), then detects significant structural/surface change regions.
    """

    @staticmethod
    def align_images(before_bgr: np.ndarray, after_bgr: np.ndarray) -> tuple[np.ndarray, str, int]:
        h, w = before_bgr.shape[:2]
        gray_pre = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2GRAY)
        gray_post = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY)

        # 1. ORB feature matching + RANSAC Homography
        orb = cv2.ORB_create(1000)
        kp1, des1 = orb.detectAndCompute(gray_pre, None)
        kp2, des2 = orb.detectAndCompute(gray_post, None)

        if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = sorted(matcher.match(des1, des2), key=lambda m: m.distance)
            good = matches[: min(80, len(matches))]
            if len(good) >= 8:
                pts_pre = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                pts_post = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                homography, mask = cv2.findHomography(pts_post, pts_pre, cv2.RANSAC, 5.0)
                inliers = int(mask.sum()) if mask is not None else 0
                if homography is not None and inliers >= 6:
                    aligned = cv2.warpPerspective(after_bgr, homography, (w, h))
                    return aligned, "orb_ransac_homography", inliers

        # 2. ECC Affine fallback
        warp_matrix = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
        try:
            resized_post = cv2.resize(gray_post, (w, h))
            cv2.findTransformECC(gray_pre, resized_post, warp_matrix, cv2.MOTION_AFFINE, criteria)
            aligned = cv2.warpAffine(cv2.resize(after_bgr, (w, h)), warp_matrix, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
            return aligned, "ecc_affine_fallback", 0
        except cv2.error:
            return cv2.resize(after_bgr, (w, h)), "unaligned_resize_fallback", 0

    def detect_changes(
        self,
        before_bgr: np.ndarray,
        after_bgr: np.ndarray,
        diff_threshold: int = 38,
        min_area_px: int = 120,
    ) -> dict[str, Any]:
        if before_bgr is None or after_bgr is None or before_bgr.size == 0 or after_bgr.size == 0:
            raise ValueError("Both before and after images must be non-empty.")

        aligned_after, align_method, inliers = self.align_images(before_bgr, after_bgr)

        blur_pre = cv2.GaussianBlur(before_bgr, (5, 5), 0)
        blur_post = cv2.GaussianBlur(aligned_after, (5, 5), 0)
        diff = cv2.absdiff(blur_pre, blur_post)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

        # Ignore border artifacts introduced by warping
        mask_valid = np.any(aligned_after > 0, axis=2).astype(np.uint8)
        _, thresh = cv2.threshold(diff_gray, diff_threshold, 255, cv2.THRESH_BINARY)
        thresh = thresh & (mask_valid * 255)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = before_bgr.shape[:2]
        regions: list[ChangeRegion] = []
        total_changed_area = 0.0

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            mean_val = float(diff_gray[y : y + bh, x : x + bw].mean())
            severity = "destroyed" if mean_val >= 85 else "major" if mean_val >= 55 else "minor"
            regions.append(
                ChangeRegion(
                    bbox_px=[float(x), float(y), float(x + bw), float(y + bh)],
                    area_px=round(area, 2),
                    mean_diff=round(mean_val, 2),
                    severity=severity,
                )
            )
            total_changed_area += area

        return {
            "alignment_method": align_method,
            "alignment_inliers": inliers,
            "width": int(w),
            "height": int(h),
            "changed_area_ratio": round(total_changed_area / float(w * h), 4),
            "regions": regions,
            "inference_mode": "cv_orb_homography_diff",
        }

    def detect_files(self, before_path: Path, after_path: Path) -> dict[str, Any]:
        pre = cv2.imread(str(before_path))
        post = cv2.imread(str(after_path))
        if pre is None or post is None:
            raise ValueError("Could not read before or after image file.")
        return self.detect_changes(pre, post)
