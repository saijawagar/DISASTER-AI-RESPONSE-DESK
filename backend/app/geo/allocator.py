from typing import Any
from app.geo.router import compute_shortest_route


def allocate_resources_by_priority(
    demands: list[dict[str, Any]],
    inventory: list[dict[str, Any]],
    roads: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Allocate emergency resources strictly in descending priority order without exceeding inventory.
    Returns per-item allocations, shortfalls, source depots, NetworkX routes, and unreachable zones.
    """
    # Deep copy mutable stock quantities
    stock = [dict(item) for item in inventory]
    sorted_demands = sorted(demands, key=lambda d: int(d.get("priority_score", 0)), reverse=True)

    allocations: list[dict[str, Any]] = []
    unreachable_zones: list[str] = []

    for demand in sorted_demands:
        dest_name = demand["zone_name"]
        dest_lon = float(demand["dest_lon"])
        dest_lat = float(demand["dest_lat"])
        rec_id = demand.get("recommendation_id")
        requested_map: dict[str, int] = demand.get("resources", {})

        for res_type, req_qty in requested_map.items():
            if not isinstance(req_qty, int) or req_qty <= 0:
                continue

            remaining_needed = req_qty
            matching_depots = [s for s in stock if s["resource_type"] == res_type and s["quantity_available"] > 0]

            for depot in matching_depots:
                if remaining_needed <= 0:
                    break
                take = min(remaining_needed, int(depot["quantity_available"]))
                if take <= 0:
                    continue

                route_res = compute_shortest_route(
                    roads,
                    origin=(float(depot["depot_lon"]), float(depot["depot_lat"])),
                    destination=(dest_lon, dest_lat),
                )
                depot["quantity_available"] -= take
                remaining_needed -= take

                status = "routed" if route_res["reachable"] else "unreachable_road"
                if not route_res["reachable"] and dest_name not in unreachable_zones:
                    unreachable_zones.append(dest_name)

                allocations.append(
                    {
                        "recommendation_id": rec_id,
                        "resource_type": res_type,
                        "requested_qty": req_qty,
                        "allocated_qty": take,
                        "shortfall_qty": 0,
                        "source_name": depot["depot_name"],
                        "source_lon": depot["depot_lon"],
                        "source_lat": depot["depot_lat"],
                        "dest_name": dest_name,
                        "dest_lon": dest_lon,
                        "dest_lat": dest_lat,
                        "route_coords": route_res["route_coords"],
                        "distance_km": route_res["distance_km"],
                        "travel_time_min": route_res["travel_time_min"],
                        "status": status,
                        "route_note": route_res.get("reason", ""),
                    }
                )

            if remaining_needed > 0:
                allocations.append(
                    {
                        "recommendation_id": rec_id,
                        "resource_type": res_type,
                        "requested_qty": req_qty,
                        "allocated_qty": req_qty - remaining_needed,
                        "shortfall_qty": remaining_needed,
                        "source_name": "INVENTORY_EXHAUSTED",
                        "source_lon": dest_lon,
                        "source_lat": dest_lat,
                        "dest_name": dest_name,
                        "dest_lon": dest_lon,
                        "dest_lat": dest_lat,
                        "route_coords": [],
                        "distance_km": None,
                        "travel_time_min": None,
                        "status": "shortfall",
                        "route_note": f"Shortfall of {remaining_needed} {res_type}",
                    }
                )

    return {
        "allocations": allocations,
        "unreachable_zones": unreachable_zones,
        "remaining_inventory": stock,
    }
