import json
import re
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from shapely import wkt as shapely_wkt
from shapely.errors import GEOSException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.database import check_db_health, get_db
from app.db.models import Incident, MediaAsset
from app.schemas.common import AssetOut, HealthResponse, IncidentCreate, IncidentOut

router = APIRouter()

ALLOWED_EXTENSIONS: dict[str, set[str]] = {
    "satellite": {".tif", ".tiff", ".png", ".jpg", ".jpeg"},
    "drone_image": {".png", ".jpg", ".jpeg", ".tif", ".tiff"},
    "drone_video": {".mp4", ".avi", ".mov", ".mkv"},
    "gis_layer": {".geojson", ".json"},
}


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)
    return cleaned or "upload.bin"


def _parse_metadata(raw: str) -> dict[str, Any]:
    """Parse bounded JSON metadata, rejecting non-standard NaN/Infinity values."""
    limit = settings.max_metadata_kb * 1024
    if len(raw.encode("utf-8")) > limit:
        raise HTTPException(status_code=413, detail=f"metadata_json exceeds {settings.max_metadata_kb} KB")

    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant '{value}' is not allowed")

    try:
        parsed = json.loads(raw, parse_constant=reject_constant)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid metadata_json: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="metadata_json must be a JSON object")
    return parsed


def _validated_wkt(value: str | None) -> str | None:
    """Reject malformed geometry before it reaches a PostGIS Geometry column."""
    if value is None or not value.strip():
        return None
    try:
        shapely_wkt.loads(value)
    except (GEOSException, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid region_bbox_wkt: {exc}") from exc
    return value


async def _read_bounded_upload(file: UploadFile, limit_bytes: int) -> bytes:
    """Read an upload in chunks so a hostile request cannot exhaust memory."""
    chunks: list[bytes] = []
    total = 0
    while chunk := await file.read(1024 * 1024):
        total += len(chunk)
        if total > limit_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds the {limit_bytes // (1024 * 1024)} MB limit",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    db_info = check_db_health()
    return HealthResponse(
        status="ok" if db_info["db_ok"] else "degraded",
        db_ok=bool(db_info["db_ok"]),
        dialect=str(db_info["dialect"]),
        postgis_ok=bool(db_info["postgis_ok"]),
    )


@router.post("/incidents", response_model=IncidentOut, status_code=status.HTTP_201_CREATED, tags=["Incidents"])
def create_incident(payload: IncidentCreate, db: Session = Depends(get_db)) -> Incident:
    incident = Incident(
        name=payload.name,
        disaster_type=payload.disaster_type,
        region_bbox=_validated_wkt(payload.region_bbox_wkt),
    )
    db.add(incident)
    db.commit()
    db.refresh(incident)
    return incident


@router.get("/incidents", response_model=list[IncidentOut], tags=["Incidents"])
def list_incidents(db: Session = Depends(get_db)) -> list[Incident]:
    return list(db.scalars(select(Incident).order_by(Incident.created_at.desc())))


@router.get("/incidents/{incident_id}", response_model=IncidentOut, tags=["Incidents"])
def get_incident(incident_id: str, db: Session = Depends(get_db)) -> Incident:
    incident = db.get(Incident, incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail="Incident not found")
    return incident


@router.post("/assets/upload", response_model=AssetOut, status_code=status.HTTP_201_CREATED, tags=["Assets"])
async def upload_asset(
    incident_id: str = Form(...),
    asset_type: Literal["satellite", "drone_image", "drone_video", "gis_layer"] = Form(...),
    metadata_json: str = Form("{}"),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> MediaAsset:
    incident = db.get(Incident, incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail="Incident not found")

    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS[asset_type]:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported extension '{ext}' for asset_type '{asset_type}'",
        )

    parsed_meta = _parse_metadata(metadata_json) if metadata_json.strip() else {}

    dest_dir = settings.upload_dir / incident_id / asset_type
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex}_{_safe_filename(file.filename or 'asset' + ext)}"
    dest_path = dest_dir / safe_name

    content = await _read_bounded_upload(file, settings.max_upload_mb * 1024 * 1024)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    dest_path.write_bytes(content)

    parsed_meta.setdefault("original_filename", file.filename)
    parsed_meta["size_bytes"] = len(content)

    asset = MediaAsset(
        incident_id=incident_id,
        asset_type=asset_type,
        file_path=str(dest_path),
        metadata_json=parsed_meta,
        status="uploaded",
    )
    db.add(asset)
    db.commit()
    db.refresh(asset)
    return asset


@router.get("/incidents/{incident_id}/assets", response_model=list[AssetOut], tags=["Assets"])
def list_incident_assets(incident_id: str, db: Session = Depends(get_db)) -> list[MediaAsset]:
    if not db.get(Incident, incident_id):
        raise HTTPException(status_code=404, detail="Incident not found")
    stmt = select(MediaAsset).where(MediaAsset.incident_id == incident_id).order_by(MediaAsset.created_at.desc())
    return list(db.scalars(stmt))
