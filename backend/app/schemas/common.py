from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    db_ok: bool
    dialect: str
    postgis_ok: bool


class IncidentCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=200)
    disaster_type: Literal["flood", "earthquake", "cyclone", "landslide", "fire", "multi_hazard"]
    region_bbox_wkt: str | None = None


class IncidentOut(BaseModel):
    id: str
    name: str
    disaster_type: str
    region_bbox: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


class AssetOut(BaseModel):
    id: str
    incident_id: str
    asset_type: str
    file_path: str
    metadata_json: dict[str, Any]
    annotated_video_path: str | None
    status: str
    created_at: datetime

    model_config = {"from_attributes": True}
