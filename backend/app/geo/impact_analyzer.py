from typing import Any
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union


def assess_facilities_and_population(
    facilities: list[dict[str, Any]],
    flood_polygons_wgs84: list[list[list[float]]],
    damaged_points_wgs84: list[dict[str, Any]],
    impact_buffer_deg: float = 0.00045,  # ~50m radius around severe damage
) -> dict[str, Any]:
    """Identify affected hospitals, shelters, critical facilities, and impacted population."""
    flood_polys = [Polygon(coords) for coords in flood_polygons_wgs84 if len(coords) >= 4]
    flood_union = unary_union(flood_polys) if flood_polys else None

    dmg_buffers = [
        Point(pt["lon"], pt["lat"]).buffer(impact_buffer_deg)
        for pt in damaged_points_wgs84
        if pt.get("damage_level") in {"major", "destroyed"}
    ]
    dmg_union = unary_union(dmg_buffers) if dmg_buffers else None

    updated: list[dict[str, Any]] = []
    affected_facilities: list[dict[str, Any]] = []
    impacted_population = 0

    for fac in facilities:
        pt = Point(fac["lon"], fac["lat"])
        in_flood = bool(flood_union is not None and not flood_union.is_empty and pt.intersects(flood_union))
        near_dmg = bool(dmg_union is not None and not dmg_union.is_empty and pt.intersects(dmg_union))

        if in_flood and near_dmg:
            status = "damaged"
        elif in_flood:
            status = "inundated"
        elif near_dmg:
            status = "affected"
        else:
            status = "normal"

        rec = dict(fac, status=status)
        updated.append(rec)
        if status != "normal":
            affected_facilities.append(rec)
            impacted_population += int(fac.get("population_count") or 0)

    return {
        "facilities": updated,
        "affected_count": len(affected_facilities),
        "affected_facilities": affected_facilities,
        "impacted_population": impacted_population,
    }
