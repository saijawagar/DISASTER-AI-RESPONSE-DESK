from typing import Any
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union


def analyze_road_accessibility(
    roads: list[dict[str, Any]],
    flood_polygons_wgs84: list[list[list[float]]],
    damaged_points_wgs84: list[dict[str, Any]],
    debris_buffer_deg: float = 0.00025,  # ~25-28m buffer around destroyed structures
) -> list[dict[str, Any]]:
    """
    Evaluates road accessibility by intersecting road LineStrings with
    flood polygons and severe-damage buffers using Shapely.
    """
    flood_polys = [Polygon(coords) for coords in flood_polygons_wgs84 if len(coords) >= 4]
    flood_union = unary_union(flood_polys) if flood_polys else None

    damage_buffers = [
        Point(pt["lon"], pt["lat"]).buffer(debris_buffer_deg)
        for pt in damaged_points_wgs84
        if pt.get("damage_level") in {"major", "destroyed"}
    ]
    damage_union = unary_union(damage_buffers) if damage_buffers else None

    results: list[dict[str, Any]] = []
    for road in roads:
        coords = road.get("coordinates", [])
        if len(coords) < 2:
            continue
        line = LineString(coords)
        flood_hit = bool(flood_union is not None and not flood_union.is_empty and line.intersects(flood_union))
        debris_hit = bool(damage_union is not None and not damage_union.is_empty and line.intersects(damage_union))

        if flood_hit and debris_hit:
            status = "blocked"
            reason = "Inundated by floodwater and obstructed by structural debris"
        elif flood_hit:
            status = "flooded"
            reason = "Intersects segmented flood-affected polygon"
        elif debris_hit:
            status = "partially_blocked"
            reason = "Within 25m debris buffer of major/destroyed structure"
        else:
            status = "open"
            reason = "Clear of flood polygons and severe-damage debris buffers"

        results.append(
            {
                "id": road.get("id"),
                "name": road.get("name", "Unnamed Road"),
                "road_type": road.get("road_type", "secondary"),
                "status": status,
                "reason": reason,
                "coordinates": coords,
            }
        )
    return results
