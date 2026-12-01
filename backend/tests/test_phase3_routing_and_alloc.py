import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.db.database import Base, engine
from app.geo.allocator import allocate_resources_by_priority
from app.geo.router import compute_shortest_route
from app.main import create_app


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "output_dir", tmp_path / "outputs")
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


def test_networkx_routing_excludes_blocked_penalizes_partial_and_reports_unreachable():
    roads = [
        {"name": "Direct Blocked", "road_type": "primary", "status": "blocked", "coordinates": [[80.270, 13.080], [80.280, 13.080]]},
        {"name": "Partial Route", "road_type": "secondary", "status": "partially_blocked", "coordinates": [[80.270, 13.080], [80.275, 13.082], [80.280, 13.080]]},
        {"name": "Open Detour", "road_type": "primary", "status": "open", "coordinates": [[80.270, 13.080], [80.275, 13.077], [80.280, 13.080]]},
    ]
    res = compute_shortest_route(roads, origin=(80.270, 13.080), destination=(80.280, 13.080))
    assert res["reachable"] is True
    # Open primary detour is faster than 2.5x penalized partial route
    assert res["used_partially_blocked"] is False
    assert res["distance_km"] > 0

    # Cut off destination completely
    flooded_roads = [
        {"name": "Flooded", "road_type": "primary", "status": "flooded", "coordinates": [[80.270, 13.080], [80.280, 13.080]]},
    ]
    cut = compute_shortest_route(flooded_roads, origin=(80.270, 13.080), destination=(80.280, 13.080))
    assert cut["reachable"] is False


def test_priority_resource_allocation_respects_inventory_and_reports_shortfalls():
    roads = [
        {"name": "Supply Corridor", "road_type": "primary", "status": "open", "coordinates": [[80.270, 13.080], [80.275, 13.080]]},
    ]
    inventory = [
        {"resource_type": "rescue_boats", "quantity_available": 2, "unit": "boats", "depot_name": "North Depot", "depot_lon": 80.270, "depot_lat": 13.080},
    ]
    demands = [
        {"zone_name": "Low Priority Zone", "priority_score": 30, "dest_lon": 80.275, "dest_lat": 13.080, "resources": {"rescue_boats": 2}},
        {"zone_name": "Critical Zone", "priority_score": 90, "dest_lon": 80.275, "dest_lat": 13.080, "resources": {"rescue_boats": 2}},
    ]
    plan = allocate_resources_by_priority(demands, inventory, roads)
    by_zone = {a["dest_name"]: a for a in plan["allocations"]}
    assert by_zone["Critical Zone"]["allocated_qty"] == 2
    assert by_zone["Critical Zone"]["status"] == "routed"
    assert by_zone["Low Priority Zone"]["status"] == "shortfall"
    assert by_zone["Low Priority Zone"]["shortfall_qty"] == 2
    assert plan["remaining_inventory"][0]["quantity_available"] == 0


def test_api_layer_imports_impact_and_allocation(isolated_db):
    roads_geojson = json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [[80.270, 13.080], [80.275, 13.080]]},
            "properties": {"name": "Main Arterial", "road_type": "primary", "status": "open"},
        }],
    })
    hospitals_csv = "name,facility_type,population_count,lon,lat\nCity Hospital,hospital,500,80.275,13.080\n"
    inventory_csv = "resource_type,quantity_available,unit,depot_name,depot_lon,depot_lat\nmedical_kits,40,kits,Central Depot,80.270,13.080\n"

    with TestClient(create_app()) as client:
        inc = client.post("/api/v1/incidents", json={"name": "Routing Drill", "disaster_type": "flood"}).json()
        inc_id = inc["id"]

        r1 = client.post(f"/api/v1/incidents/{inc_id}/layers/import", data={"layer_type": "roads"}, files={"file": ("roads.geojson", io.BytesIO(roads_geojson.encode()), "application/geo+json")})
        assert r1.status_code == 200 and r1.json()["imported_count"] == 1

        r2 = client.post(f"/api/v1/incidents/{inc_id}/layers/import", data={"layer_type": "hospitals"}, files={"file": ("hospitals.csv", io.BytesIO(hospitals_csv.encode()), "text/csv")})
        assert r2.status_code == 200 and r2.json()["imported_count"] == 1

        r3 = client.post(f"/api/v1/incidents/{inc_id}/layers/import", data={"layer_type": "inventory"}, files={"file": ("inv.csv", io.BytesIO(inventory_csv.encode()), "text/csv")})
        assert r3.status_code == 200 and r3.json()["imported_count"] == 1

        impact = client.post(f"/api/v1/incidents/{inc_id}/impact/analyze")
        assert impact.status_code == 200
        assert impact.json()["roads_assessed"] == 1

        route_res = client.post(
            f"/api/v1/incidents/{inc_id}/routes/compute",
            json={"origin_lon": 80.270, "origin_lat": 13.080, "dest_lon": 80.275, "dest_lat": 13.080},
        )
        assert route_res.status_code == 200
        assert route_res.json()["reachable"] is True
