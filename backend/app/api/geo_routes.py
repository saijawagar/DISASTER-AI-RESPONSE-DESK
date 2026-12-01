from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.api.analysis_routes import _parse_wkt_coords
from app.api.routes import _read_bounded_upload
from app.core.config import settings
from app.db.database import get_db
from app.db.models import (
    AgentRun,
    Detection,
    Facility,
    FloodSegment,
    Incident,
    MediaAsset,
    Recommendation,
    ResourceAllocation,
    ResourceInventory,
    RoadSegment,
)
from app.geo.allocator import allocate_resources_by_priority
from app.geo.impact_analyzer import assess_facilities_and_population
from app.geo.layer_importer import parse_facilities_file, parse_inventory_csv, parse_roads_geojson
from app.geo.road_analyzer import analyze_road_accessibility
from app.geo.router import compute_shortest_route

router = APIRouter()

MAX_LAYER_ROWS = 10_000


class RouteQuery(BaseModel):
    origin_lon: float
    origin_lat: float
    dest_lon: float
    dest_lat: float


@router.post("/incidents/{incident_id}/layers/import", tags=["Geospatial"])
async def import_geospatial_layer(
    incident_id: str,
    layer_type: Literal["roads", "hospitals", "shelters", "critical_facilities", "population", "inventory"] = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    if not db.get(Incident, incident_id):
        raise HTTPException(status_code=404, detail="Incident not found")

    ext = Path(file.filename or "").suffix.lower()
    raw = (await _read_bounded_upload(file, settings.max_layer_mb * 1024 * 1024)).decode("utf-8", errors="replace")
    if not raw.strip():
        raise HTTPException(status_code=400, detail="Uploaded layer file is empty")

    fmt = "geojson" if ext in {".geojson", ".json"} else "csv" if ext == ".csv" else None
    if not fmt:
        raise HTTPException(status_code=400, detail="Layer file must be .geojson, .json, or .csv")

    try:
        if layer_type == "roads":
            if fmt != "geojson":
                raise ValueError("Roads layer must be GeoJSON FeatureCollection of LineStrings.")
            roads = parse_roads_geojson(raw)
            if len(roads) > MAX_LAYER_ROWS:
                raise ValueError(f"Layer exceeds {MAX_LAYER_ROWS} features")
            for r in roads:
                wkt = "LINESTRING(" + ", ".join(f"{c[0]} {c[1]}" for c in r["coordinates"]) + ")"
                db.add(RoadSegment(incident_id=incident_id, name=r["name"], road_type=r["road_type"], status=r["status"], geom=wkt))
            db.commit()
            return {"layer_type": layer_type, "imported_count": len(roads)}

        if layer_type == "inventory":
            if fmt != "csv":
                raise ValueError("Inventory layer must be CSV.")
            items = parse_inventory_csv(raw)
            if len(items) > MAX_LAYER_ROWS:
                raise ValueError(f"Layer exceeds {MAX_LAYER_ROWS} rows")
            for it in items:
                db.add(ResourceInventory(incident_id=incident_id, **it))
            db.commit()
            return {"layer_type": layer_type, "imported_count": len(items)}

        default_map = {
            "hospitals": "hospital",
            "shelters": "shelter",
            "critical_facilities": "critical_facility",
            "population": "population_zone",
        }
        facs = parse_facilities_file(raw, fmt=fmt, default_type=default_map[layer_type])
        if len(facs) > MAX_LAYER_ROWS:
            raise ValueError(f"Layer exceeds {MAX_LAYER_ROWS} rows")
        for f in facs:
            db.add(
                Facility(
                    incident_id=incident_id,
                    name=f["name"],
                    facility_type=f["facility_type"],
                    population_count=f["population_count"],
                    status="normal",
                    geom=f"POINT({f['lon']} {f['lat']})",
                )
            )
        db.commit()
        return {"layer_type": layer_type, "imported_count": len(facs)}
    except (ValueError, KeyError, AttributeError, TypeError, IndexError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/incidents/{incident_id}/facilities", tags=["Geospatial"])
def list_facilities(incident_id: str, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    if not db.get(Incident, incident_id):
        raise HTTPException(status_code=404, detail="Incident not found")
    facs = list(db.scalars(select(Facility).where(Facility.incident_id == incident_id)))
    out = []
    for f in facs:
        pt = _parse_wkt_coords(f.geom)
        out.append(
            {
                "id": f.id,
                "name": f.name,
                "facility_type": f.facility_type,
                "population_count": f.population_count,
                "status": f.status,
                "lon": pt[0] if pt else None,
                "lat": pt[1] if pt else None,
            }
        )
    return out


@router.post("/incidents/{incident_id}/impact/analyze", tags=["Geospatial"])
def analyze_incident_impact(incident_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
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
    assessed_roads = analyze_road_accessibility(road_dicts, flood_polys, damaged_pts)
    status_by_id = {r["id"]: r["status"] for r in assessed_roads}
    for r in roads_db:
        if r.id in status_by_id:
            r.status = status_by_id[r.id]

    facs_db = list(db.scalars(select(Facility).where(Facility.incident_id == incident_id)))
    fac_dicts = []
    for f in facs_db:
        pt = _parse_wkt_coords(f.geom)
        if pt:
            fac_dicts.append(
                {
                    "id": f.id,
                    "name": f.name,
                    "facility_type": f.facility_type,
                    "population_count": f.population_count,
                    "lon": pt[0],
                    "lat": pt[1],
                }
            )
    impact = assess_facilities_and_population(fac_dicts, flood_polys, damaged_pts)
    fac_status_by_id = {f["id"]: f["status"] for f in impact["facilities"]}
    for f in facs_db:
        if f.id in fac_status_by_id:
            f.status = fac_status_by_id[f.id]

    db.commit()
    return {
        "roads_assessed": len(assessed_roads),
        "affected_facilities_count": impact["affected_count"],
        "impacted_population": impact["impacted_population"],
        "affected_facilities": impact["affected_facilities"],
    }


@router.post("/incidents/{incident_id}/routes/compute", tags=["Geospatial"])
def compute_route(incident_id: str, payload: RouteQuery, db: Session = Depends(get_db)) -> dict[str, Any]:
    if not db.get(Incident, incident_id):
        raise HTTPException(status_code=404, detail="Incident not found")
    roads_db = list(db.scalars(select(RoadSegment).where(RoadSegment.incident_id == incident_id)))
    roads = [
        {"id": r.id, "name": r.name, "road_type": r.road_type, "status": r.status, "coordinates": _parse_wkt_coords(r.geom) or []}
        for r in roads_db
    ]
    return compute_shortest_route(
        roads,
        origin=(payload.origin_lon, payload.origin_lat),
        destination=(payload.dest_lon, payload.dest_lat),
    )


@router.post("/incidents/{incident_id}/allocations/plan", tags=["Geospatial"])
def plan_resource_allocations(incident_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    if not db.get(Incident, incident_id):
        raise HTTPException(status_code=404, detail="Incident not found")

    roads_db = list(db.scalars(select(RoadSegment).where(RoadSegment.incident_id == incident_id)))
    roads = [
        {"id": r.id, "name": r.name, "road_type": r.road_type, "status": r.status, "coordinates": _parse_wkt_coords(r.geom) or []}
        for r in roads_db
    ]

    inv_db = list(db.scalars(select(ResourceInventory).where(ResourceInventory.incident_id == incident_id)))
    inventory = [
        {
            "resource_type": i.resource_type,
            "quantity_available": i.quantity_available,
            "unit": i.unit,
            "depot_name": i.depot_name,
            "depot_lon": i.depot_lon,
            "depot_lat": i.depot_lat,
        }
        for i in inv_db
    ]

    runs = list(db.scalars(select(AgentRun).where(AgentRun.incident_id == incident_id)))
    run_ids = [r.id for r in runs]
    recs = list(db.scalars(select(Recommendation).where(Recommendation.agent_run_id.in_(run_ids)))) if run_ids else []

    demands: list[dict[str, Any]] = []
    for rec in recs:
        pt = _parse_wkt_coords(rec.geom)
        if not pt:
            continue
        res_reqs = {k: int(v) for k, v in (rec.resources_json or {}).items() if isinstance(v, int) and v > 0}
        demands.append(
            {
                "recommendation_id": rec.id,
                "zone_name": rec.zone_name,
                "priority_score": rec.priority_score,
                "dest_lon": pt[0],
                "dest_lat": pt[1],
                "resources": res_reqs,
            }
        )

    plan = allocate_resources_by_priority(demands, inventory, roads)

    db.execute(delete(ResourceAllocation).where(ResourceAllocation.incident_id == incident_id))
    for alloc in plan["allocations"]:
        db.add(
            ResourceAllocation(
                incident_id=incident_id,
                recommendation_id=alloc["recommendation_id"],
                resource_type=alloc["resource_type"],
                requested_qty=alloc["requested_qty"],
                allocated_qty=alloc["allocated_qty"],
                shortfall_qty=alloc["shortfall_qty"],
                source_name=alloc["source_name"],
                source_lon=alloc["source_lon"],
                source_lat=alloc["source_lat"],
                dest_name=alloc["dest_name"],
                dest_lon=alloc["dest_lon"],
                dest_lat=alloc["dest_lat"],
                route_coords=alloc["route_coords"],
                distance_km=alloc["distance_km"],
                travel_time_min=alloc["travel_time_min"],
                status=alloc["status"],
            )
        )
    db.commit()
    return plan


@router.get("/incidents/{incident_id}/allocations", tags=["Geospatial"])
def list_allocations(incident_id: str, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    if not db.get(Incident, incident_id):
        raise HTTPException(status_code=404, detail="Incident not found")
    rows = list(db.scalars(select(ResourceAllocation).where(ResourceAllocation.incident_id == incident_id)))
    return [
        {
            "id": a.id,
            "resource_type": a.resource_type,
            "requested_qty": a.requested_qty,
            "allocated_qty": a.allocated_qty,
            "shortfall_qty": a.shortfall_qty,
            "source_name": a.source_name,
            "dest_name": a.dest_name,
            "route_coords": a.route_coords,
            "distance_km": a.distance_km,
            "travel_time_min": a.travel_time_min,
            "status": a.status,
        }
        for a in rows
    ]
