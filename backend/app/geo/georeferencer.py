import math
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np


EARTH_RADIUS_M = 6371000.0
WGS84_A = 6378137.0
WGS84_E2 = 0.00669437999014


class RayMissesGroundError(ValueError):
    """Raised when a projected camera ray points at or above the horizon and cannot intersect ground."""


def haversine_meters(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Compute great-circle distance in metres between two WGS84 coordinates."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def enu_to_wgs84(
    east_m: float,
    north_m: float,
    ref_lon: float,
    ref_lat: float,
    ref_alt_m: float = 0.0,
) -> tuple[float, float]:
    """Convert local ENU offsets (East, North in metres) to WGS84 (lon, lat in degrees)."""
    phi = math.radians(ref_lat)
    sin_phi = math.sin(phi)
    cos_phi = max(1e-6, math.cos(phi))
    denom = math.sqrt(1.0 - WGS84_E2 * sin_phi * sin_phi)
    rn = WGS84_A / denom
    rm = WGS84_A * (1.0 - WGS84_E2) / (denom ** 3)

    d_lat = north_m / (rm + ref_alt_m)
    d_lon = east_m / ((rn + ref_alt_m) * cos_phi)
    return round(ref_lon + math.degrees(d_lon), 7), round(ref_lat + math.degrees(d_lat), 7)


@dataclass
class GroundControlPoint:
    pixel_x: float
    pixel_y: float
    lon: float
    lat: float
    label: str = ""


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    def camera_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def dist_coeffs(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3], dtype=np.float64)


def evaluate_checkpoints(
    projector: Callable[[float, float], tuple[float, float]],
    check_gcps: list[GroundControlPoint],
    target_mpe_m: float = 10.0,
    method_name: str = "unknown",
) -> dict[str, Any]:
    """
    Evaluate any georeferencer on independent checkpoints NOT used for fitting.
    Reports mean, median, max error, RMSE, sample count, and 10m MPE target pass/fail.
    """
    if not check_gcps:
        raise ValueError("At least 1 independent checkpoint is required.")

    errors_m: list[float] = []
    per_point: list[dict[str, Any]] = []
    rejected_count = 0

    for idx, gcp in enumerate(check_gcps):
        try:
            pred_lon, pred_lat = projector(gcp.pixel_x, gcp.pixel_y)
        except RayMissesGroundError as exc:
            rejected_count += 1
            per_point.append(
                {
                    "label": gcp.label or f"CP-{idx + 1}",
                    "predicted": None,
                    "actual": [gcp.lon, gcp.lat],
                    "error_m": None,
                    "rejected_reason": str(exc),
                }
            )
            continue

        err = haversine_meters(pred_lon, pred_lat, gcp.lon, gcp.lat)
        errors_m.append(err)
        per_point.append(
            {
                "label": gcp.label or f"CP-{idx + 1}",
                "predicted": [pred_lon, pred_lat],
                "actual": [gcp.lon, gcp.lat],
                "error_m": round(err, 3),
            }
        )

    if not errors_m:
        return {
            "georef_method": method_name,
            "sample_count": 0,
            "rejected_count": rejected_count,
            "mean_positional_error_m": None,
            "median_error_m": None,
            "max_error_m": None,
            "rmse_m": None,
            "target_mpe_m": target_mpe_m,
            "meets_10m_target": False,
            "points": per_point,
        }

    mean_err = float(np.mean(errors_m))
    median_err = float(np.median(errors_m))
    rmse = float(np.sqrt(np.mean(np.square(errors_m))))
    max_err = float(np.max(errors_m))

    return {
        "georef_method": method_name,
        "sample_count": len(errors_m),
        "gcp_count": len(errors_m),
        "rejected_count": rejected_count,
        "mean_positional_error_m": round(mean_err, 3),
        "median_error_m": round(median_err, 3),
        "max_error_m": round(max_err, 3),
        "rmse_m": round(rmse, 3),
        "target_mpe_m": target_mpe_m,
        "meets_10m_target": mean_err <= target_mpe_m,
        "points": per_point,
    }


class CameraRayGeoreferencer:
    """
    3D Pinhole + Distortion Camera Ray-Ground Georeferencer.

    Axis Conventions:
      - World ENU Frame: +X = East, +Y = North, +Z = Up (ground plane at Z = 0).
      - Camera Optical Frame: +x = Right, +y = Down, +z = Forward (optical axis).
      - Orientation (degrees):
          yaw_deg:   Clockwise from North (0 = North, 90 = East, 180 = South, 270 = West).
          pitch_deg: Elevation around camera +x (0 = horizontal, -90 = nadir straight down).
          roll_deg:  Clockwise rotation around camera optical axis +z.
    """

    method_name = "camera_ray_enu"

    def __init__(
        self,
        cam_lon: float,
        cam_lat: float,
        altitude_agl_m: float,
        yaw_deg: float,
        pitch_deg: float,
        roll_deg: float,
        intrinsics: CameraIntrinsics,
        dem_elevation_fn: Callable[[float, float], float] | None = None,
        constellation: str = "GNSS",
    ):
        if altitude_agl_m <= 0:
            raise ValueError("altitude_agl_m must be positive.")
        self.cam_lon = cam_lon
        self.cam_lat = cam_lat
        self.altitude_agl_m = altitude_agl_m
        self.yaw_deg = yaw_deg
        self.pitch_deg = pitch_deg
        self.roll_deg = roll_deg
        self.intrinsics = intrinsics
        self.dem_elevation_fn = dem_elevation_fn
        self.constellation = constellation
        self.method_name = "camera_ray_navic_enu" if "navic" in constellation.lower() else "camera_ray_enu"
        self._r_cam_to_enu = self._build_rotation_matrix(yaw_deg, pitch_deg, roll_deg)

    @staticmethod
    def _build_rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
        # Base alignment when yaw=0 (North), pitch=0 (horizontal), roll=0:
        # cam +x -> East [1,0,0], cam +y -> Down [0,0,-1], cam +z -> North [0,1,0]
        r_base = np.array(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
            dtype=np.float64,
        )
        psi = math.radians(yaw_deg)
        theta = math.radians(pitch_deg)
        phi = math.radians(roll_deg)

        # Roll around cam +z
        r_roll = np.array(
            [
                [math.cos(phi), -math.sin(phi), 0.0],
                [math.sin(phi), math.cos(phi), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        # Pitch around cam +x
        r_pitch = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(theta), -math.sin(theta)],
                [0.0, math.sin(theta), math.cos(theta)],
            ],
            dtype=np.float64,
        )
        # Yaw clockwise from North around ENU +Z
        r_yaw = np.array(
            [
                [math.cos(-psi), -math.sin(-psi), 0.0],
                [math.sin(-psi), math.cos(-psi), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return r_yaw @ r_base @ r_pitch @ r_roll

    def pixel_to_wgs84(self, px: float, py: float) -> tuple[float, float]:
        pts = np.array([[[float(px), float(py)]]], dtype=np.float64)
        undist = cv2.undistortPoints(
            pts,
            self.intrinsics.camera_matrix(),
            self.intrinsics.dist_coeffs(),
        )
        xn, yn = float(undist[0, 0, 0]), float(undist[0, 0, 1])
        ray_cam = np.array([xn, yn, 1.0], dtype=np.float64)
        ray_cam /= np.linalg.norm(ray_cam)

        ray_enu = self._r_cam_to_enu @ ray_cam
        d_east, d_north, d_up = float(ray_enu[0]), float(ray_enu[1]), float(ray_enu[2])

        if d_up >= -1e-6:
            raise RayMissesGroundError(
                f"Ray from pixel ({px}, {py}) points at or above horizon (d_up={d_up:.4f})."
            )

        # Flat-ground intersection at Z = 0
        t = -self.altitude_agl_m / d_up
        east_m = t * d_east
        north_m = t * d_north
        lon, lat = enu_to_wgs84(east_m, north_m, self.cam_lon, self.cam_lat)

        # Optional DEM elevation refinement (relative to camera ground datum)
        if self.dem_elevation_fn is not None:
            for _ in range(3):
                ground_z = float(self.dem_elevation_fn(lon, lat))
                if ground_z >= self.altitude_agl_m:
                    raise RayMissesGroundError("DEM terrain elevation exceeds camera altitude.")
                t = (ground_z - self.altitude_agl_m) / d_up
                east_m = t * d_east
                north_m = t * d_north
                lon, lat = enu_to_wgs84(east_m, north_m, self.cam_lon, self.cam_lat)

        return lon, lat

    def polygon_px_to_wgs84(self, polygon_px: list[list[float]]) -> list[list[float]]:
        coords: list[list[float]] = []
        for pt in polygon_px:
            try:
                lon, lat = self.pixel_to_wgs84(pt[0], pt[1])
                coords.append([lon, lat])
            except RayMissesGroundError:
                continue
        if len(coords) >= 3 and coords[0] != coords[-1]:
            coords.append(coords[0])
        return coords

    def evaluate_accuracy(
        self,
        check_gcps: list[GroundControlPoint],
        target_mpe_m: float = 10.0,
    ) -> dict[str, Any]:
        return evaluate_checkpoints(
            self.pixel_to_wgs84,
            check_gcps,
            target_mpe_m=target_mpe_m,
            method_name=self.method_name,
        )


class AffineGeoreferencer:
    """
    Fits an affine transform from pixel coordinates (px, py) to WGS84 (lon, lat):
      lon = a0 + a1*px + a2*py
      lat = b0 + b1*px + b2*py
    """

    def __init__(self, coeff_lon: np.ndarray, coeff_lat: np.ndarray, method_name: str = "affine_gcp"):
        self.coeff_lon = coeff_lon
        self.coeff_lat = coeff_lat
        self.method_name = method_name

    @classmethod
    def from_gcps(cls, gcps: list[GroundControlPoint]) -> "AffineGeoreferencer":
        if len(gcps) < 3:
            raise ValueError("At least 3 Ground Control Points (GCPs) are required for affine georeferencing.")
        design = np.array([[1.0, g.pixel_x, g.pixel_y] for g in gcps], dtype=np.float64)
        lons = np.array([g.lon for g in gcps], dtype=np.float64)
        lats = np.array([g.lat for g in gcps], dtype=np.float64)
        coeff_lon, _, _, _ = np.linalg.lstsq(design, lons, rcond=None)
        coeff_lat, _, _, _ = np.linalg.lstsq(design, lats, rcond=None)
        return cls(coeff_lon=coeff_lon, coeff_lat=coeff_lat, method_name="affine_gcp")

    @classmethod
    def from_telemetry(
        cls,
        center_lon: float,
        center_lat: float,
        width_px: int,
        height_px: int,
        gsd_meters: float = 0.25,
    ) -> "AffineGeoreferencer":
        """Fallback affine transform from UAV center coordinate and Ground Sample Distance (m/px)."""
        deg_per_m_lat = 1.0 / 111320.0
        deg_per_m_lon = 1.0 / (111320.0 * max(0.1, math.cos(math.radians(center_lat))))
        dlon = gsd_meters * deg_per_m_lon
        dlat = -gsd_meters * deg_per_m_lat
        coeff_lon = np.array([center_lon - (width_px / 2.0) * dlon, dlon, 0.0], dtype=np.float64)
        coeff_lat = np.array([center_lat - (height_px / 2.0) * dlat, 0.0, dlat], dtype=np.float64)
        return cls(coeff_lon=coeff_lon, coeff_lat=coeff_lat, method_name="telemetry_gsd_fallback")

    def pixel_to_wgs84(self, px: float, py: float) -> tuple[float, float]:
        vec = np.array([1.0, px, py], dtype=np.float64)
        lon = float(vec @ self.coeff_lon)
        lat = float(vec @ self.coeff_lat)
        return round(lon, 7), round(lat, 7)

    def polygon_px_to_wgs84(self, polygon_px: list[list[float]]) -> list[list[float]]:
        coords = [list(self.pixel_to_wgs84(pt[0], pt[1])) for pt in polygon_px]
        if coords and coords[0] != coords[-1]:
            coords.append(coords[0])
        return coords

    def evaluate_accuracy(
        self,
        check_gcps: list[GroundControlPoint],
        target_mpe_m: float = 10.0,
    ) -> dict[str, Any]:
        return evaluate_checkpoints(
            self.pixel_to_wgs84,
            check_gcps,
            target_mpe_m=target_mpe_m,
            method_name=self.method_name,
        )
