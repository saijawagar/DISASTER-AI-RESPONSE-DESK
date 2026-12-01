import csv
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.agents.orchestrator import run_disaster_agents
from app.api.routes import _read_bounded_upload
from app.core.config import settings
from app.cv.change_detector import BeforeAfterChangeDetector
from app.cv.detector import DisasterObjectDetector
from app.cv.flood_segmenter import FloodSegmenter
from app.cv.video_annotator import UAVVideoAnnotator
from app.db.database import get_db
from app.db.models import (
    AgentRun,
    Detection,
    Facility,
    FloodSegment,
    GeoreferenceEval,
    Incident,
    MediaAsset,
    Recommendation,
    ResourceAllocation,
    ResourceInventory,
    RoadSegment,
)
from app.geo.georeferencer import (
    AffineGeoreferencer,
    CameraIntrinsics,
    CameraRayGeoreferencer,
    GroundControlPoint,
    RayMissesGroundError,
)
from app.geo.road_analyzer import analyze_road_accessibility
from app.geo.telemetry import interpolate_telemetry, parse_telemetry_csv, parse_telemetry_nmea, parse_telemetry_srt

router = APIRouter()


class GCPInput(BaseModel):
    pixel_x: float = Field(..., allow_inf_nan=False)
    pixel_y: float = Field(..., allow_inf_nan=False)
    lon: float = Field(..., ge=-180, le=180, allow_inf_nan=False)
    lat: float = Field(..., ge=-90, le=90, allow_inf_nan=False)
    label: str = Field("", max_length=100)


class CameraIntrinsicsInput(BaseModel):
    fx: float = Field(..., gt=0, allow_inf_nan=False)
    fy: float = Field(..., gt=0, allow_inf_nan=False)
    cx: float = Field(..., allow_inf_nan=False)
    cy: float = Field(..., allow_inf_nan=False)
    k1: float = Field(0.0, allow_inf_nan=False)
    k2: float = Field(0.0, allow_inf_nan=False)
    p1: float = Field(0.0, allow_inf_nan=False)
    p2: float = Field(0.0, allow_inf_nan=False)
    k3: float = Field(0.0, allow_inf_nan=False)


class CameraPoseInput(BaseModel):
    lat: float = Field(..., ge=-90, le=90, allow_inf_nan=False)
    lon: float = Field(..., ge=-180, le=180, allow_inf_nan=False)
    altitude_agl_m: float = Field(..., gt=0, allow_inf_nan=False)
    yaw_deg: float = Field(0.0, allow_inf_nan=False)
    pitch_deg: float = Field(-90.0, allow_inf_nan=False)
    roll_deg: float = Field(0.0, allow_inf_nan=False)
    constellation: str = Field("NavIC", max_length=32)


class AnalyzeRequest(BaseModel):
    conf_threshold: float = Field(0.25, ge=0.05, le=0.95)
    sample_stride: int = Field(3, ge=1, le=30)
    timestamp_s: float | None = Field(None, allow_inf_nan=False)
    camera_pose: CameraPoseInput | None = None
    intrinsics: CameraIntrinsicsInput | None = None
    gcps: list[GCPInput] = Field(default_factory=list, max_length=1000)
    validation_gcps: list[GCPInput] = Field(default_factory=list, max_length=1000)


class RoadCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    road_type: str = Field("secondary", max_length=50)
    coordinates: list[list[float]] = Field(..., min_length=2, max_length=5000)  # [[lon, lat], ...]

    @field_validator("coordinates")
    @classmethod
    def _validate_coordinates(cls, value: list[list[float]]) -> list[list[float]]:
        for pair in value:
            if len(pair) != 2 or not all(math.isfinite(c) for c in pair):
                raise ValueError("each coordinate must be a finite [lon, lat] pair")
            if not (-180 <= pair[0] <= 180 and -90 <= pair[1] <= 90):
                raise ValueError("coordinates outside WGS84 bounds")
        return value


class VerifyRecommendationRequest(BaseModel):
    status: Literal["approved", "rejected"]
    verified_by: str = Field(..., min_length=2, max_length=100)
    verifier_notes: str = Field("", max_length=2000)


def _build_georeferencer(
    asset: MediaAsset,
    payload: AnalyzeRequest,
    width: int,
    height: int,
):
    meta = asset.metadata_json or {}

    # 1. Prefer 3D Camera Ray-Ground Projection when intrinsics + pose (or telemetry) are available
    intr_raw = payload.intrinsics.model_dump() if payload.intrinsics else meta.get("intrinsics")
    pose_raw = payload.camera_pose.model_dump() if payload.camera_pose else None

    if pose_raw is None and meta.get("telemetry_frames"):
        from app.geo.telemetry import TelemetryFrame
        frames = [TelemetryFrame(**f) for f in meta["telemetry_frames"]]
        ts = payload.timestamp_s if payload.timestamp_s is not None else float(meta.get("timestamp_s", frames[0].timestamp_s))
        interp = interpolate_telemetry(frames, ts)
        pose_raw = {
            "lat": interp.lat,
            "lon": interp.lon,
            "altitude_agl_m": interp.altitude_agl_m,
            "yaw_deg": interp.yaw_deg,
            "pitch_deg": interp.pitch_deg,
            "roll_deg": interp.roll_deg,
            "constellation": interp.constellation,
        }
    elif pose_raw is None and all(k in meta for k in ("lat", "lon", "altitude_agl_m")):
        pose_raw = {
            "lat": float(meta["lat"]),
            "lon": float(meta["lon"]),
            "altitude_agl_m": float(meta["altitude_agl_m"]),
            "yaw_deg": float(meta.get("yaw_deg", 0.0)),
            "pitch_deg": float(meta.get("pitch_deg", -90.0)),
            "roll_deg": float(meta.get("roll_deg", 0.0)),
            "constellation": str(meta.get("constellation", "NavIC")),
        }

    if intr_raw and pose_raw:
        intr = CameraIntrinsics(**intr_raw)
        georef = CameraRayGeoreferencer(
            cam_lon=float(pose_raw["lon"]),
            cam_lat=float(pose_raw["lat"]),
            altitude_agl_m=float(pose_raw["altitude_agl_m"]),
            yaw_deg=float(pose_raw.get("yaw_deg", 0.0)),
            pitch_deg=float(pose_raw.get("pitch_deg", -90.0)),
            roll_deg=float(pose_raw.get("roll_deg", 0.0)),
            intrinsics=intr,
            constellation=str(pose_raw.get("constellation", "NavIC")),
        )
        return georef, georef.method_name

    # 2. GCP Affine method
    raw_gcps = payload.gcps or [GCPInput(**g) for g in meta.get("gcps", []) if isinstance(g, dict)]
    if len(raw_gcps) >= 3:
        pts = [GroundControlPoint(g.pixel_x, g.pixel_y, g.lon, g.lat, g.label) for g in raw_gcps]
        georef = AffineGeoreferencer.from_gcps(pts)
        return georef, georef.method_name

    # 3. Telemetry GSD flat fallback
    center_lon = float(meta.get("lon", 80.2707))
    center_lat = float(meta.get("lat", 13.0827))
    gsd = float(meta.get("gsd_meters", 0.35))
    georef = AffineGeoreferencer.from_telemetry(center_lon, center_lat, width, height, gsd)
    return georef, georef.method_name


def _parse_wkt_coords(wkt: str | None) -> Any:
    if not wkt:
        return None
    if wkt.startswith("POINT("):
        parts = wkt[6:-1].strip().split()
        return [float(parts[0]), float(parts[1])]
    if wkt.startswith("LINESTRING("):
        inner = wkt[11:-1]
        return [[float(c) for c in pair.strip().split()] for pair in inner.split(",")]
    if wkt.startswith("POLYGON(("):
        inner = wkt[9:-2]
        return [[[float(c) for c in pair.strip().split()] for pair in inner.split(",")]]
    return None


@router.post("/incidents/{incident_id}/roads", tags=["Geospatial"])
def add_road_segment(incident_id: str, payload: RoadCreate, db: Session = Depends(get_db)) -> dict[str, Any]:
    if not db.get(Incident, incident_id):
        raise HTTPException(status_code=404, detail="Incident not found")
    if len(payload.coordinates) < 2:
        raise HTTPException(status_code=400, detail="Road requires at least 2 coordinate pairs")

    wkt = "LINESTRING(" + ", ".join(f"{pt[0]} {pt[1]}" for pt in payload.coordinates) + ")"
    road = RoadSegment(
        incident_id=incident_id,
        name=payload.name,
        road_type=payload.road_type,
        status="open",
        geom=wkt,
    )
    db.add(road)
    db.commit()
    db.refresh(road)
    return {"id": road.id, "name": road.name, "status": road.status, "coordinates": payload.coordinates}


class ChangeDetectRequest(BaseModel):
    before_asset_id: str
    after_asset_id: str


@router.post("/assets/change-detect", tags=["Analysis"])
def detect_before_after_changes(payload: ChangeDetectRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    before_asset = db.get(MediaAsset, payload.before_asset_id)
    after_asset = db.get(MediaAsset, payload.after_asset_id)
    if not before_asset or not after_asset:
        raise HTTPException(status_code=404, detail="Before or after asset not found")

    before_path = Path(before_asset.file_path)
    after_path = Path(after_asset.file_path)
    if not before_path.exists() or not after_path.exists():
        raise HTTPException(status_code=404, detail="Asset file missing on disk")

    detector = BeforeAfterChangeDetector()
    res = detector.detect_files(before_path, after_path)

    georef, georef_mode = _build_georeferencer(after_asset, AnalyzeRequest(), res["width"], res["height"])
    saved = 0
    for reg in res["regions"]:
        cx = (reg.bbox_px[0] + reg.bbox_px[2]) / 2.0
        cy = (reg.bbox_px[1] + reg.bbox_px[3]) / 2.0
        try:
            lon, lat = georef.pixel_to_wgs84(cx, cy)
        except RayMissesGroundError:
            continue
        db.add(
            Detection(
                asset_id=after_asset.id,
                label="structural_change",
                confidence=min(0.99, round(reg.mean_diff / 120.0, 4)),
                damage_level=reg.severity,
                bbox_px=reg.bbox_px,
                geom=f"POINT({lon} {lat})",
                model_name="orb_homography_diff",
                inference_mode=res["inference_mode"],
                georef_method=georef_mode,
            )
        )
        saved += 1

    db.commit()
    return {
        "before_asset_id": before_asset.id,
        "after_asset_id": after_asset.id,
        "alignment_method": res["alignment_method"],
        "alignment_inliers": res["alignment_inliers"],
        "changed_area_ratio": res["changed_area_ratio"],
        "changes_saved": saved,
        "georef_mode": georef_mode,
        "inference_mode": res["inference_mode"],
    }


@router.post("/assets/{asset_id}/analyze", tags=["Analysis"])
def analyze_asset(asset_id: str, payload: AnalyzeRequest = AnalyzeRequest(), db: Session = Depends(get_db)) -> dict[str, Any]:
    asset = db.get(MediaAsset, asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")

    file_path = Path(asset.file_path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Uploaded asset file not found on disk")

    # Re-analysis replaces derived results instead of appending duplicates.
    db.execute(delete(Detection).where(Detection.asset_id == asset_id))
    db.execute(delete(FloodSegment).where(FloodSegment.asset_id == asset_id))
    db.execute(delete(GeoreferenceEval).where(GeoreferenceEval.asset_id == asset_id))

    detector = DisasterObjectDetector(weights_path=settings.yolo_weights)
    segmenter = FloodSegmenter()

    if asset.asset_type == "drone_video":
        out_dir = settings.output_dir / asset.incident_id
        out_vid = out_dir / f"annotated_{asset.id}.mp4"
        annotator = UAVVideoAnnotator(detector=detector, segmenter=segmenter)
        vid_summary = annotator.annotate_video(file_path, out_vid, sample_stride=payload.sample_stride)

        cap_tmp = __import__("cv2").VideoCapture(str(file_path))
        vid_w = int(cap_tmp.get(__import__("cv2").CAP_PROP_FRAME_WIDTH) or 640)
        vid_h = int(cap_tmp.get(__import__("cv2").CAP_PROP_FRAME_HEIGHT) or 480)
        cap_tmp.release()

        saved_tracks = 0
        last_georef_mode = "telemetry_gsd_fallback"
        for tr in vid_summary.get("tracked_detections", []):
            frame_payload = payload.model_copy(update={"timestamp_s": tr.timestamp_s})
            georef, last_georef_mode = _build_georeferencer(asset, frame_payload, vid_w, vid_h)
            cx = (tr.bbox_px[0] + tr.bbox_px[2]) / 2.0
            cy = (tr.bbox_px[1] + tr.bbox_px[3]) / 2.0
            try:
                lon, lat = georef.pixel_to_wgs84(cx, cy)
            except RayMissesGroundError:
                continue
            db.add(
                Detection(
                    asset_id=asset.id,
                    label=tr.label,
                    confidence=tr.confidence,
                    damage_level=tr.damage_level,
                    bbox_px=tr.bbox_px,
                    track_id=tr.track_id,
                    frame_number=tr.frame_number,
                    video_timestamp_s=tr.timestamp_s,
                    geom=f"POINT({lon} {lat})",
                    model_name=tr.model_name,
                    inference_mode=tr.inference_mode,
                    georef_method=last_georef_mode,
                )
            )
            saved_tracks += 1

        asset.annotated_video_path = str(out_vid)
        asset.status = "analyzed"
        db.commit()
        return {
            "asset_id": asset.id,
            "asset_type": asset.asset_type,
            "georef_mode": last_georef_mode,
            "annotated_video_url": f"{settings.api_prefix}/assets/{asset.id}/annotated-video",
            "video_summary": {
                "frames_processed": vid_summary["frames_processed"],
                "fps": vid_summary["fps"],
                "unique_tracked_objects": vid_summary["unique_tracked_objects"],
                "detections_saved": saved_tracks,
            },
        }

    if asset.asset_type in {"drone_image", "satellite"}:
        det_out = detector.detect_file(file_path, conf_threshold=payload.conf_threshold)
        flood_out = segmenter.segment_file(file_path)
        georef, georef_mode = _build_georeferencer(asset, payload, det_out["width"], det_out["height"])

        saved_detections = 0
        rejected_rays = 0
        for d in det_out["detections"]:
            cx = (d.bbox_px[0] + d.bbox_px[2]) / 2.0
            cy = (d.bbox_px[1] + d.bbox_px[3]) / 2.0
            try:
                lon, lat = georef.pixel_to_wgs84(cx, cy)
            except RayMissesGroundError:
                rejected_rays += 1
                continue
            db.add(
                Detection(
                    asset_id=asset.id,
                    label=d.label,
                    confidence=d.confidence,
                    damage_level=d.damage_level,
                    bbox_px=d.bbox_px,
                    geom=f"POINT({lon} {lat})",
                    model_name=d.model_name,
                    inference_mode=d.inference_mode,
                    georef_method=georef_mode,
                )
            )
            saved_detections += 1

        saved_floods = 0
        for poly_px in flood_out.polygons_px:
            poly_wgs = georef.polygon_px_to_wgs84(poly_px)
            if len(poly_wgs) < 4:
                continue
            ring = ", ".join(f"{pt[0]} {pt[1]}" for pt in poly_wgs)
            gsd = float((asset.metadata_json or {}).get("gsd_meters", 0.35))
            approx_area_sqm = flood_out.flood_pixel_area * (gsd ** 2) / max(1, len(flood_out.polygons_px))
            db.add(
                FloodSegment(
                    asset_id=asset.id,
                    area_sqm=round(approx_area_sqm, 2),
                    severity=flood_out.severity,
                    georef_method=georef_mode,
                    geom=f"POLYGON(({ring}))",
                )
            )
            saved_floods += 1

        georef_report = None
        if payload.validation_gcps:
            val_pts = [GroundControlPoint(g.pixel_x, g.pixel_y, g.lon, g.lat, g.label) for g in payload.validation_gcps]
            georef_report = georef.evaluate_accuracy(val_pts, target_mpe_m=settings.georef_target_mpe_meters)
            db.add(
                GeoreferenceEval(
                    asset_id=asset.id,
                    gcp_count=georef_report["sample_count"],
                    georef_method=georef_mode,
                    mean_positional_error_m=georef_report["mean_positional_error_m"],
                    median_error_m=georef_report["median_error_m"],
                    max_error_m=georef_report["max_error_m"],
                    rmse_m=georef_report["rmse_m"],
                    meets_10m_target=georef_report["meets_10m_target"],
                    details_json=georef_report,
                )
            )

        asset.status = "analyzed"
        db.commit()
        return {
            "asset_id": asset.id,
            "model_loaded": det_out["model_loaded"],
            "model_load_error": det_out["load_error"],
            "georef_mode": georef_mode,
            "detections_saved": saved_detections,
            "rejected_rays": rejected_rays,
            "flood_segments_saved": saved_floods,
            "flood_severity": flood_out.severity,
            "georeference_eval": georef_report,
        }

    raise HTTPException(status_code=400, detail=f"Analysis not supported for asset_type '{asset.asset_type}'")


@router.get("/assets/{asset_id}/annotated-video", tags=["Analysis"])
def get_annotated_video(asset_id: str, db: Session = Depends(get_db)):
    asset = db.get(MediaAsset, asset_id)
    if not asset or not asset.annotated_video_path:
        raise HTTPException(status_code=404, detail="Annotated video not found")
    path = Path(asset.annotated_video_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Annotated video file missing on disk")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@router.post("/assets/{asset_id}/telemetry", tags=["Geospatial"])
async def upload_asset_telemetry(
    asset_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    asset = db.get(MediaAsset, asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")

    ext = Path(file.filename or "").suffix.lower()
    raw = (await _read_bounded_upload(file, settings.max_layer_mb * 1024 * 1024)).decode("utf-8", errors="replace")
    try:
        if ext == ".csv":
            frames = parse_telemetry_csv(raw)
        elif ext == ".srt":
            frames = parse_telemetry_srt(raw)
        elif ext in {".nmea", ".txt"}:
            frames = parse_telemetry_nmea(raw)
        else:
            raise ValueError("Telemetry file must be .csv, .srt, .nmea, or .txt")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    meta = dict(asset.metadata_json or {})
    meta["constellation"] = frames[0].constellation
    meta["telemetry_frames"] = [
        {
            "timestamp_s": f.timestamp_s,
            "lat": f.lat,
            "lon": f.lon,
            "altitude_agl_m": f.altitude_agl_m,
            "yaw_deg": f.yaw_deg,
            "pitch_deg": f.pitch_deg,
            "roll_deg": f.roll_deg,
            "constellation": f.constellation,
            "hdop": f.hdop,
            "satellites_used": f.satellites_used,
        }
        for f in frames
    ]
    asset.metadata_json = meta
    db.commit()
    return {
        "asset_id": asset.id,
        "frames_parsed": len(frames),
        "format": ext.lstrip("."),
        "constellation": frames[0].constellation,
    }


@router.post("/assets/{asset_id}/georef-eval", tags=["Geospatial"])
def evaluate_asset_georef(
    asset_id: str,
    gcps: list[GCPInput],
    validation_gcps: list[GCPInput],
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    asset = db.get(MediaAsset, asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")
    train_pts = [GroundControlPoint(g.pixel_x, g.pixel_y, g.lon, g.lat, g.label) for g in gcps]
    val_pts = [GroundControlPoint(g.pixel_x, g.pixel_y, g.lon, g.lat, g.label) for g in validation_gcps]
    georef = AffineGeoreferencer.from_gcps(train_pts)
    report = georef.evaluate_accuracy(val_pts, target_mpe_m=settings.georef_target_mpe_meters)
    db.add(
        GeoreferenceEval(
            asset_id=asset.id,
            gcp_count=report["sample_count"],
            georef_method=georef.method_name,
            mean_positional_error_m=report["mean_positional_error_m"],
            median_error_m=report["median_error_m"],
            max_error_m=report["max_error_m"],
            rmse_m=report["rmse_m"],
            meets_10m_target=report["meets_10m_target"],
            details_json=report,
        )
    )
    db.commit()
    return report


@router.post("/incidents/{incident_id}/roads/analyze", tags=["Geospatial"])
def analyze_incident_roads(incident_id: str, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    if not db.get(Incident, incident_id):
        raise HTTPException(status_code=404, detail="Incident not found")

    assets = list(db.scalars(select(MediaAsset).where(MediaAsset.incident_id == incident_id)))
    asset_ids = [a.id for a in assets]

    flood_polys: list[list[list[float]]] = []
    damaged_pts: list[dict[str, Any]] = []
    if asset_ids:
        for f in db.scalars(select(FloodSegment).where(FloodSegment.asset_id.in_(asset_ids))):
            coords = _parse_wkt_coords(f.geom)
            if coords:
                flood_polys.append(coords[0])
        for d in db.scalars(select(Detection).where(Detection.asset_id.in_(asset_ids))):
            pt = _parse_wkt_coords(d.geom)
            if pt:
                damaged_pts.append({"lon": pt[0], "lat": pt[1], "damage_level": d.damage_level})

    roads_db = list(db.scalars(select(RoadSegment).where(RoadSegment.incident_id == incident_id)))
    road_dicts = [
        {"id": r.id, "name": r.name, "road_type": r.road_type, "coordinates": _parse_wkt_coords(r.geom) or []}
        for r in roads_db
    ]
    assessed = analyze_road_accessibility(road_dicts, flood_polys, damaged_pts)
    status_by_id = {r["id"]: r["status"] for r in assessed}
    for r in roads_db:
        if r.id in status_by_id:
            r.status = status_by_id[r.id]
    db.commit()
    return assessed


def _execute_agent_run(
    incident: Incident,
    db: Session,
    reviewer_notes: str = "",
    rejected_rec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    assets = list(db.scalars(select(MediaAsset).where(MediaAsset.incident_id == incident.id)))
    asset_ids = [a.id for a in assets]

    detections_payload: list[dict[str, Any]] = []
    floods_payload: list[dict[str, Any]] = []
    if asset_ids:
        for d in db.scalars(select(Detection).where(Detection.asset_id.in_(asset_ids))):
            pt = _parse_wkt_coords(d.geom)
            detections_payload.append(
                {
                    "id": d.id,
                    "label": d.label,
                    "confidence": d.confidence,
                    "inference_mode": d.inference_mode,
                    "damage_level": d.damage_level,
                    "lon": pt[0] if pt else None,
                    "lat": pt[1] if pt else None,
                }
            )
        for f in db.scalars(select(FloodSegment).where(FloodSegment.asset_id.in_(asset_ids))):
            floods_payload.append({"id": f.id, "area_sqm": f.area_sqm, "severity": f.severity})

    roads_payload = [
        {"id": r.id, "name": r.name, "road_type": r.road_type, "status": r.status, "coordinates": _parse_wkt_coords(r.geom) or []}
        for r in db.scalars(select(RoadSegment).where(RoadSegment.incident_id == incident.id))
    ]
    facilities_payload = [
        {"id": f.id, "name": f.name, "facility_type": f.facility_type, "population_count": f.population_count, "status": f.status}
        for f in db.scalars(select(Facility).where(Facility.incident_id == incident.id))
    ]
    inventory_payload = [
        {
            "resource_type": i.resource_type,
            "quantity_available": i.quantity_available,
            "unit": i.unit,
            "depot_name": i.depot_name,
            "depot_lon": i.depot_lon,
            "depot_lat": i.depot_lat,
        }
        for i in db.scalars(select(ResourceInventory).where(ResourceInventory.incident_id == incident.id))
    ]

    agent_out = run_disaster_agents(
        {
            "incident_id": incident.id,
            "incident_name": incident.name,
            "disaster_type": incident.disaster_type,
            "detections": detections_payload,
            "flood_segments": floods_payload,
            "roads": roads_payload,
            "facilities": facilities_payload,
            "inventory": inventory_payload,
            "reviewer_notes": reviewer_notes,
            "rejected_recommendation": rejected_rec,
        }
    )

    run_rec = AgentRun(incident_id=incident.id, status="completed", structured_state=agent_out)
    db.add(run_rec)
    db.flush()

    saved_recs: list[dict[str, Any]] = []
    for rec in agent_out.get("recommendations", []):
        centroid = rec.get("centroid")
        geom_wkt = f"POINT({centroid[0]} {centroid[1]})" if centroid else None
        row = Recommendation(
            agent_run_id=run_rec.id,
            zone_name=rec["zone_name"],
            priority_score=rec["priority_score"],
            severity=rec["severity"],
            resources_json=rec["resources_json"],
            score_breakdown=rec.get("score_breakdown", {}),
            uncertainty=rec.get("uncertainty", {}),
            rationale_text=rec["rationale_text"],
            evidence_ids=rec["evidence_ids"],
            geom=geom_wkt,
            verification_status=rec.get("verification_status", "pending"),
        )
        db.add(row)
        db.flush()
        saved_recs.append(
            {
                "id": row.id,
                "zone_name": row.zone_name,
                "priority_score": row.priority_score,
                "severity": row.severity,
                "resources_json": row.resources_json,
                "score_breakdown": row.score_breakdown,
                "uncertainty": row.uncertainty,
                "rationale_text": row.rationale_text,
                "evidence_ids": row.evidence_ids,
                "verification_status": row.verification_status,
            }
        )

    db.commit()
    return {
        "agent_run_id": run_rec.id,
        "explainability_mode": agent_out.get("explainability_mode"),
        "requires_human_review": agent_out.get("requires_human_review", False),
        "unreachable_by_road": agent_out.get("unreachable_by_road", False),
        "transport_mode": agent_out.get("transport_mode", "road_convoy"),
        "image_interpretation": agent_out.get("image_interpretation"),
        "damage_summary": agent_out.get("damage_summary"),
        "spatial_summary": agent_out.get("spatial_summary"),
        "recommendations": saved_recs,
    }


@router.post("/incidents/{incident_id}/agents/run", tags=["Agents"])
def run_agents_for_incident(incident_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    incident = db.get(Incident, incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail="Incident not found")
    return _execute_agent_run(incident, db)


@router.get("/incidents/{incident_id}/recommendations", tags=["Agents"])
def list_recommendations(incident_id: str, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    if not db.get(Incident, incident_id):
        raise HTTPException(status_code=404, detail="Incident not found")
    runs = list(db.scalars(select(AgentRun).where(AgentRun.incident_id == incident_id)))
    run_ids = [r.id for r in runs]
    if not run_ids:
        return []
    recs = list(db.scalars(select(Recommendation).where(Recommendation.agent_run_id.in_(run_ids))))
    return [
        {
            "id": r.id,
            "zone_name": r.zone_name,
            "priority_score": r.priority_score,
            "severity": r.severity,
            "resources_json": r.resources_json,
            "score_breakdown": r.score_breakdown,
            "uncertainty": r.uncertainty,
            "rationale_text": r.rationale_text,
            "evidence_ids": r.evidence_ids,
            "verification_status": r.verification_status,
            "verified_by": r.verified_by,
            "verifier_notes": r.verifier_notes,
        }
        for r in recs
    ]


class ReplanRequest(BaseModel):
    reviewer_notes: str = Field("", max_length=2000)


@router.post("/recommendations/{rec_id}/replan", tags=["Agents"])
def replan_rejected_recommendation(
    rec_id: str,
    payload: ReplanRequest = ReplanRequest(),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    rec = db.get(Recommendation, rec_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Recommendation not found")
    run = db.get(AgentRun, rec.agent_run_id)
    incident = db.get(Incident, run.incident_id) if run else None
    if not incident:
        raise HTTPException(status_code=404, detail="Incident not found")

    notes = payload.reviewer_notes.strip() or (rec.verifier_notes or "Replan requested by reviewer")
    return _execute_agent_run(
        incident,
        db,
        reviewer_notes=notes,
        rejected_rec={"id": rec.id, "zone_name": rec.zone_name, "priority_score": rec.priority_score},
    )


@router.post("/recommendations/{rec_id}/verify", tags=["Agents"])
def verify_recommendation(rec_id: str, payload: VerifyRecommendationRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    rec = db.get(Recommendation, rec_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Recommendation not found")
    rec.verification_status = payload.status
    rec.verified_by = payload.verified_by
    rec.verified_at = datetime.now(timezone.utc)
    rec.verifier_notes = payload.verifier_notes
    db.commit()
    return {
        "id": rec.id,
        "verification_status": rec.verification_status,
        "verified_by": rec.verified_by,
        "verifier_notes": rec.verifier_notes,
    }


def _build_geojson(incident_id: str, db: Session) -> dict[str, Any]:
    features: list[dict[str, Any]] = []
    assets = list(db.scalars(select(MediaAsset).where(MediaAsset.incident_id == incident_id)))
    asset_ids = [a.id for a in assets]

    if asset_ids:
        for d in db.scalars(select(Detection).where(Detection.asset_id.in_(asset_ids))):
            coords = _parse_wkt_coords(d.geom)
            if coords:
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": coords},
                        "properties": {
                            "layer": "detection",
                            "id": d.id,
                            "object_class": d.label,
                            "label": d.label,
                            "bounding_box": d.bbox_px,
                            "latitude": coords[1],
                            "longitude": coords[0],
                            "timestamp": d.video_timestamp_s if d.video_timestamp_s is not None else d.created_at.isoformat(),
                            "video_timestamp_s": d.video_timestamp_s,
                            "confidence": d.confidence,
                            "frame_number": d.frame_number,
                            "track_id": d.track_id,
                            "source_asset": d.asset_id,
                            "damage_level": d.damage_level,
                            "inference_mode": d.inference_mode,
                            "georef_method": d.georef_method,
                        },
                    }
                )
        for f in db.scalars(select(FloodSegment).where(FloodSegment.asset_id.in_(asset_ids))):
            coords = _parse_wkt_coords(f.geom)
            if coords:
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {"type": "Polygon", "coordinates": coords},
                        "properties": {"layer": "flood_segment", "id": f.id, "area_sqm": f.area_sqm, "severity": f.severity, "georef_method": f.georef_method},
                    }
                )

    for r in db.scalars(select(RoadSegment).where(RoadSegment.incident_id == incident_id)):
        coords = _parse_wkt_coords(r.geom)
        if coords:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "LineString", "coordinates": coords},
                    "properties": {"layer": "road", "id": r.id, "name": r.name, "status": r.status},
                }
            )

    for fac in db.scalars(select(Facility).where(Facility.incident_id == incident_id)):
        coords = _parse_wkt_coords(fac.geom)
        if coords:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": coords},
                    "properties": {
                        "layer": "facility",
                        "id": fac.id,
                        "name": fac.name,
                        "facility_type": fac.facility_type,
                        "population_count": fac.population_count,
                        "status": fac.status,
                    },
                }
            )

    for alloc in db.scalars(select(ResourceAllocation).where(ResourceAllocation.incident_id == incident_id)):
        if alloc.route_coords and len(alloc.route_coords) >= 2:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "LineString", "coordinates": alloc.route_coords},
                    "properties": {
                        "layer": "allocation_route",
                        "id": alloc.id,
                        "resource_type": alloc.resource_type,
                        "allocated_qty": alloc.allocated_qty,
                        "source_name": alloc.source_name,
                        "dest_name": alloc.dest_name,
                        "travel_time_min": alloc.travel_time_min,
                    },
                }
            )

    return {"type": "FeatureCollection", "features": features}


@router.get("/incidents/{incident_id}/geojson", tags=["GIS & Export"])
def get_incident_geojson(incident_id: str, db: Session = Depends(get_db)) -> JSONResponse:
    if not db.get(Incident, incident_id):
        raise HTTPException(status_code=404, detail="Incident not found")
    return JSONResponse(content=_build_geojson(incident_id, db))


@router.get("/incidents/{incident_id}/export/geojson", tags=["GIS & Export"])
def export_incident_geojson(incident_id: str, db: Session = Depends(get_db)) -> StreamingResponse:
    if not db.get(Incident, incident_id):
        raise HTTPException(status_code=404, detail="Incident not found")
    data = json.dumps(_build_geojson(incident_id, db), indent=2)
    return StreamingResponse(
        io.BytesIO(data.encode("utf-8")),
        media_type="application/geo+json",
        headers={"Content-Disposition": f'attachment; filename="incident_{incident_id}.geojson"'},
    )


@router.get("/incidents/{incident_id}/export/csv", tags=["GIS & Export"])
def export_incident_csv(incident_id: str, db: Session = Depends(get_db)) -> StreamingResponse:
    if not db.get(Incident, incident_id):
        raise HTTPException(status_code=404, detail="Incident not found")
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "record_type", "id", "object_class", "bounding_box", "latitude", "longitude",
        "timestamp", "confidence", "frame_number", "source_asset", "georef_method",
        "severity_or_damage", "status", "details",
    ])

    assets = list(db.scalars(select(MediaAsset).where(MediaAsset.incident_id == incident_id)))
    asset_ids = [a.id for a in assets]
    if asset_ids:
        for d in db.scalars(select(Detection).where(Detection.asset_id.in_(asset_ids))):
            pt = _parse_wkt_coords(d.geom)
            lon = pt[0] if pt else ""
            lat = pt[1] if pt else ""
            ts = d.video_timestamp_s if d.video_timestamp_s is not None else d.created_at.isoformat()
            writer.writerow([
                "detection", d.id, d.label, json.dumps(d.bbox_px), lat, lon,
                ts, d.confidence, d.frame_number if d.frame_number is not None else "",
                d.asset_id, d.georef_method, d.damage_level, d.inference_mode, "",
            ])

    runs = list(db.scalars(select(AgentRun).where(AgentRun.incident_id == incident_id)))
    run_ids = [r.id for r in runs]
    if run_ids:
        for rec in db.scalars(select(Recommendation).where(Recommendation.agent_run_id.in_(run_ids))):
            writer.writerow([
                "recommendation", rec.id, rec.zone_name, "", "", "",
                "", rec.priority_score, "", "", "",
                rec.severity, rec.verification_status, rec.rationale_text,
            ])

    return StreamingResponse(
        io.BytesIO(buf.getvalue().encode("utf-8")),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="incident_{incident_id}.csv"'},
    )
