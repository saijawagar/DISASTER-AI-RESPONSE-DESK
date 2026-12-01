import uuid
from datetime import datetime, timezone
from typing import Any

from geoalchemy2 import Geometry
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from app.db.database import Base


class SpatialGeometry(TypeDecorator):
    """Uses PostGIS Geometry on PostgreSQL and WKT Text on SQLite for portable unit tests."""

    impl = Text
    cache_ok = True

    def __init__(self, geometry_type: str, srid: int = 4326):
        super().__init__()
        self.geometry_type = geometry_type
        self.srid = srid

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(Geometry(geometry_type=self.geometry_type, srid=self.srid))
        return dialect.type_descriptor(Text())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


class Incident(Base):
    __tablename__ = "incidents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    disaster_type: Mapped[str] = mapped_column(String(64), nullable=False)
    region_bbox: Mapped[str | None] = mapped_column(SpatialGeometry("POLYGON", 4326), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    assets: Mapped[list["MediaAsset"]] = relationship(back_populates="incident", cascade="all, delete-orphan")
    roads: Mapped[list["RoadSegment"]] = relationship(back_populates="incident", cascade="all, delete-orphan")
    facilities: Mapped[list["Facility"]] = relationship(back_populates="incident", cascade="all, delete-orphan")
    inventory: Mapped[list["ResourceInventory"]] = relationship(back_populates="incident", cascade="all, delete-orphan")
    agent_runs: Mapped[list["AgentRun"]] = relationship(back_populates="incident", cascade="all, delete-orphan")


class MediaAsset(Base):
    __tablename__ = "media_assets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    incident_id: Mapped[str] = mapped_column(ForeignKey("incidents.id", ondelete="CASCADE"), nullable=False)
    asset_type: Mapped[str] = mapped_column(String(32), nullable=False)  # satellite | drone_image | drone_video | gis_layer
    file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    annotated_video_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="uploaded")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    incident: Mapped["Incident"] = relationship(back_populates="assets")
    detections: Mapped[list["Detection"]] = relationship(back_populates="asset", cascade="all, delete-orphan")
    flood_segments: Mapped[list["FloodSegment"]] = relationship(back_populates="asset", cascade="all, delete-orphan")
    georef_evals: Mapped[list["GeoreferenceEval"]] = relationship(back_populates="asset", cascade="all, delete-orphan")


class Detection(Base):
    __tablename__ = "detections"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    asset_id: Mapped[str] = mapped_column(ForeignKey("media_assets.id", ondelete="CASCADE"), nullable=False)
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    damage_level: Mapped[str] = mapped_column(String(32), default="none")  # none | minor | major | destroyed
    bbox_px: Mapped[list[float]] = mapped_column(JSON, default=list)
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    frame_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    video_timestamp_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    geom: Mapped[str | None] = mapped_column(SpatialGeometry("POINT", 4326), nullable=True)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    inference_mode: Mapped[str] = mapped_column(String(64), default="real_inference")
    georef_method: Mapped[str] = mapped_column(String(64), default="unknown")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    asset: Mapped["MediaAsset"] = relationship(back_populates="detections")


class FloodSegment(Base):
    __tablename__ = "flood_segments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    asset_id: Mapped[str] = mapped_column(ForeignKey("media_assets.id", ondelete="CASCADE"), nullable=False)
    area_sqm: Mapped[float] = mapped_column(Float, nullable=False)
    severity: Mapped[str] = mapped_column(String(32), default="moderate")
    georef_method: Mapped[str] = mapped_column(String(64), default="unknown")
    geom: Mapped[str | None] = mapped_column(SpatialGeometry("MULTIPOLYGON", 4326), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    asset: Mapped["MediaAsset"] = relationship(back_populates="flood_segments")


class RoadSegment(Base):
    __tablename__ = "road_segments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    incident_id: Mapped[str] = mapped_column(ForeignKey("incidents.id", ondelete="CASCADE"), nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    road_type: Mapped[str] = mapped_column(String(64), default="secondary")
    status: Mapped[str] = mapped_column(String(32), default="open")  # open | partially_blocked | flooded | blocked
    geom: Mapped[str | None] = mapped_column(SpatialGeometry("LINESTRING", 4326), nullable=True)

    incident: Mapped["Incident"] = relationship(back_populates="roads")


class GeoreferenceEval(Base):
    __tablename__ = "georeference_evals"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    asset_id: Mapped[str] = mapped_column(ForeignKey("media_assets.id", ondelete="CASCADE"), nullable=False)
    gcp_count: Mapped[int] = mapped_column(Integer, nullable=False)
    georef_method: Mapped[str] = mapped_column(String(64), default="unknown")
    mean_positional_error_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    median_error_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_error_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    rmse_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    meets_10m_target: Mapped[bool] = mapped_column(Boolean, nullable=False)
    details_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    asset: Mapped["MediaAsset"] = relationship(back_populates="georef_evals")


class AgentRun(Base):
    __tablename__ = "agent_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    incident_id: Mapped[str] = mapped_column(ForeignKey("incidents.id", ondelete="CASCADE"), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="completed")
    structured_state: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    incident: Mapped["Incident"] = relationship(back_populates="agent_runs")
    recommendations: Mapped[list["Recommendation"]] = relationship(back_populates="agent_run", cascade="all, delete-orphan")


class Recommendation(Base):
    __tablename__ = "recommendations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    agent_run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False)
    zone_name: Mapped[str] = mapped_column(String(128), nullable=False)
    priority_score: Mapped[int] = mapped_column(Integer, nullable=False)
    severity: Mapped[str] = mapped_column(String(32), nullable=False)
    resources_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    score_breakdown: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    uncertainty: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    rationale_text: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    geom: Mapped[str | None] = mapped_column(SpatialGeometry("POINT", 4326), nullable=True)
    verification_status: Mapped[str] = mapped_column(String(32), default="pending")
    verified_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
    verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    verifier_notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    agent_run: Mapped["AgentRun"] = relationship(back_populates="recommendations")


class Facility(Base):
    __tablename__ = "facilities"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    incident_id: Mapped[str] = mapped_column(ForeignKey("incidents.id", ondelete="CASCADE"), nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    facility_type: Mapped[str] = mapped_column(String(64), nullable=False)  # hospital | shelter | critical_facility | population_zone | supply_depot
    population_count: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(32), default="normal")  # normal | affected | inundated | damaged
    geom: Mapped[str | None] = mapped_column(SpatialGeometry("POINT", 4326), nullable=True)

    incident: Mapped["Incident"] = relationship(back_populates="facilities")


class ResourceInventory(Base):
    __tablename__ = "resource_inventory"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    incident_id: Mapped[str] = mapped_column(ForeignKey("incidents.id", ondelete="CASCADE"), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    quantity_available: Mapped[int] = mapped_column(Integer, nullable=False)
    unit: Mapped[str] = mapped_column(String(32), default="units")
    depot_name: Mapped[str] = mapped_column(String(128), nullable=False)
    depot_lon: Mapped[float] = mapped_column(Float, nullable=False)
    depot_lat: Mapped[float] = mapped_column(Float, nullable=False)

    incident: Mapped["Incident"] = relationship(back_populates="inventory")


class ResourceAllocation(Base):
    __tablename__ = "resource_allocations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    incident_id: Mapped[str] = mapped_column(ForeignKey("incidents.id", ondelete="CASCADE"), nullable=False)
    recommendation_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    requested_qty: Mapped[int] = mapped_column(Integer, nullable=False)
    allocated_qty: Mapped[int] = mapped_column(Integer, nullable=False)
    shortfall_qty: Mapped[int] = mapped_column(Integer, nullable=False)
    source_name: Mapped[str] = mapped_column(String(128), nullable=False)
    source_lon: Mapped[float] = mapped_column(Float, nullable=False)
    source_lat: Mapped[float] = mapped_column(Float, nullable=False)
    dest_name: Mapped[str] = mapped_column(String(128), nullable=False)
    dest_lon: Mapped[float] = mapped_column(Float, nullable=False)
    dest_lat: Mapped[float] = mapped_column(Float, nullable=False)
    route_coords: Mapped[list[list[float]]] = mapped_column(JSON, default=list)
    distance_km: Mapped[float | None] = mapped_column(Float, nullable=True)
    travel_time_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="routed")  # routed | unreachable_road | shortfall
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
