import csv
import io
import json
from typing import Any


def parse_roads_geojson(raw_text: str) -> list[dict[str, Any]]:
    data = json.loads(raw_text)
    if data.get("type") != "FeatureCollection":
        raise ValueError("Roads GeoJSON must be a FeatureCollection.")
    roads: list[dict[str, Any]] = []
    for idx, feat in enumerate(data.get("features", [])):
        geom = feat.get("geometry") or {}
        if geom.get("type") != "LineString":
            continue
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            continue
        props = feat.get("properties") or {}
        roads.append(
            {
                "name": str(props.get("name") or f"Road-{idx + 1}"),
                "road_type": str(props.get("road_type") or "secondary"),
                "status": str(props.get("status") or "open"),
                "coordinates": [[float(c[0]), float(c[1])] for c in coords],
            }
        )
    return roads


def parse_facilities_file(raw_text: str, fmt: str, default_type: str = "critical_facility") -> list[dict[str, Any]]:
    """Parse facilities/population from GeoJSON FeatureCollection or CSV."""
    items: list[dict[str, Any]] = []
    if fmt == "geojson":
        data = json.loads(raw_text)
        if data.get("type") != "FeatureCollection":
            raise ValueError("Facilities GeoJSON must be a FeatureCollection.")
        for idx, feat in enumerate(data.get("features", [])):
            geom = feat.get("geometry") or {}
            coords = geom.get("coordinates")
            if geom.get("type") == "Point" and isinstance(coords, list) and len(coords) >= 2:
                lon, lat = float(coords[0]), float(coords[1])
            elif geom.get("type") == "Polygon" and coords and coords[0]:
                ring = coords[0]
                lon = sum(float(p[0]) for p in ring) / len(ring)
                lat = sum(float(p[1]) for p in ring) / len(ring)
            else:
                continue
            props = feat.get("properties") or {}
            items.append(
                {
                    "name": str(props.get("name") or f"{default_type}-{idx + 1}"),
                    "facility_type": str(props.get("facility_type") or props.get("type") or default_type),
                    "population_count": int(props.get("population_count") or props.get("population") or 0),
                    "lon": lon,
                    "lat": lat,
                }
            )
        return items

    if fmt == "csv":
        reader = csv.DictReader(io.StringIO(raw_text.strip()))
        for idx, row in enumerate(reader):
            norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            lon = float(norm.get("lon") or norm.get("longitude") or norm.get("lng"))
            lat = float(norm.get("lat") or norm.get("latitude"))
            items.append(
                {
                    "name": norm.get("name") or f"{default_type}-{idx + 1}",
                    "facility_type": norm.get("facility_type") or norm.get("type") or default_type,
                    "population_count": int(norm.get("population_count") or norm.get("population") or 0),
                    "lon": lon,
                    "lat": lat,
                }
            )
        return items

    raise ValueError(f"Unsupported format: {fmt}")


def parse_inventory_csv(raw_text: str) -> list[dict[str, Any]]:
    """Parse available emergency teams, equipment, and supplies from CSV."""
    reader = csv.DictReader(io.StringIO(raw_text.strip()))
    items: list[dict[str, Any]] = []
    for row in reader:
        norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
        items.append(
            {
                "resource_type": norm["resource_type"],
                "quantity_available": int(norm["quantity_available"]),
                "unit": norm.get("unit") or "units",
                "depot_name": norm.get("depot_name") or "Central Depot",
                "depot_lon": float(norm.get("depot_lon") or norm.get("lon")),
                "depot_lat": float(norm.get("depot_lat") or norm.get("lat")),
            }
        )
    return items
