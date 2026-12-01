from typing import Any
import networkx as nx

from app.geo.georeferencer import haversine_meters


ROAD_BASE_SPEED_KMH = {
    "highway": 60.0,
    "primary": 45.0,
    "secondary": 35.0,
    "residential": 25.0,
}


def _snap(lon: float, lat: float) -> tuple[float, float]:
    return (round(float(lon), 5), round(float(lat), 5))


def build_road_graph(roads: list[dict[str, Any]], partial_penalty: float = 2.5) -> nx.Graph:
    """
    Build a NetworkX graph from road LineStrings.
    Excludes 'blocked' and 'flooded' segments; penalizes 'partially_blocked' segments.
    """
    g = nx.Graph()
    for road in roads:
        status = str(road.get("status") or "open")
        if status in {"blocked", "flooded"}:
            continue

        coords = road.get("coordinates") or []
        if len(coords) < 2:
            continue

        speed_kmh = ROAD_BASE_SPEED_KMH.get(str(road.get("road_type") or "secondary"), 35.0)
        penalty = partial_penalty if status == "partially_blocked" else 1.0

        for i in range(len(coords) - 1):
            u = _snap(coords[i][0], coords[i][1])
            v = _snap(coords[i + 1][0], coords[i + 1][1])
            if u == v:
                continue
            dist_km = haversine_meters(u[0], u[1], v[0], v[1]) / 1000.0
            travel_min = (dist_km / max(5.0, speed_kmh)) * 60.0 * penalty
            # Keep faster edge if parallel segments exist
            if g.has_edge(u, v) and g[u][v]["weight"] <= travel_min:
                continue
            g.add_edge(
                u,
                v,
                weight=travel_min,
                distance_km=dist_km,
                road_name=road.get("name", "Unnamed"),
                status=status,
            )
    return g


def _nearest_graph_node(g: nx.Graph, lon: float, lat: float, max_snap_m: float = 1500.0) -> tuple[float, float] | None:
    best_node = None
    best_dist = float("inf")
    for node in g.nodes:
        d = haversine_meters(lon, lat, node[0], node[1])
        if d < best_dist:
            best_dist = d
            best_node = node
    if best_node is not None and best_dist <= max_snap_m:
        return best_node
    return None


def compute_shortest_route(
    roads: list[dict[str, Any]],
    origin: tuple[float, float],
    destination: tuple[float, float],
    partial_penalty: float = 2.5,
) -> dict[str, Any]:
    """Compute shortest travel-time route on the NetworkX road graph, reporting unreachable destinations."""
    g = build_road_graph(roads, partial_penalty=partial_penalty)
    if g.number_of_edges() == 0:
        return {
            "reachable": False,
            "reason": "All road segments are blocked or flooded.",
            "route_coords": [],
            "distance_km": None,
            "travel_time_min": None,
        }

    src = _nearest_graph_node(g, origin[0], origin[1])
    dst = _nearest_graph_node(g, destination[0], destination[1])
    if src is None or dst is None:
        return {
            "reachable": False,
            "reason": "Origin or destination has no nearby passable road node.",
            "route_coords": [],
            "distance_km": None,
            "travel_time_min": None,
        }

    try:
        path = nx.shortest_path(g, source=src, target=dst, weight="weight")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return {
            "reachable": False,
            "reason": "No passable road path exists (cut off by blocked/flooded roads).",
            "route_coords": [],
            "distance_km": None,
            "travel_time_min": None,
        }

    total_dist_km = 0.0
    total_time_min = 0.0
    used_partial = False
    for i in range(len(path) - 1):
        edge = g[path[i]][path[i + 1]]
        total_dist_km += float(edge["distance_km"])
        total_time_min += float(edge["weight"])
        if edge["status"] == "partially_blocked":
            used_partial = True

    return {
        "reachable": True,
        "used_partially_blocked": used_partial,
        "route_coords": [[pt[0], pt[1]] for pt in path],
        "distance_km": round(total_dist_km, 3),
        "travel_time_min": round(total_time_min, 2),
    }
