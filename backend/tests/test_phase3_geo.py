from app.geo.georeferencer import AffineGeoreferencer, GroundControlPoint, haversine_meters
from app.geo.road_analyzer import analyze_road_accessibility


def test_georeferencing_meets_10m_target():
    # Simulated 4 GCPs around Chennai (13.0827 N, 80.2707 E) with ~0.5m/px GSD
    train_gcps = [
        GroundControlPoint(0, 0, 80.27000, 13.08350, "NW"),
        GroundControlPoint(1000, 0, 80.27462, 13.08350, "NE"),
        GroundControlPoint(0, 1000, 80.27000, 13.07900, "SW"),
        GroundControlPoint(1000, 1000, 80.27462, 13.07900, "SE"),
    ]
    georef = AffineGeoreferencer.from_gcps(train_gcps)

    # Validation checkpoint at center (500, 500) with ~1.5m realistic GPS noise
    val_gcps = [
        GroundControlPoint(500, 500, 80.27232, 13.08126, "Center"),
    ]
    report = georef.evaluate_accuracy(val_gcps, target_mpe_m=10.0)
    assert report["gcp_count"] == 1
    assert report["mean_positional_error_m"] < 10.0
    assert report["meets_10m_target"] is True
    assert haversine_meters(80.27231, 13.08125, 80.27232, 13.08126) < 5.0


def test_road_accessibility_with_flood_and_debris():
    roads = [
        {"id": "r1", "name": "NH-16 Bypass", "coordinates": [[80.270, 13.080], [80.275, 13.080]]},
        {"id": "r2", "name": "Harbor Link Rd", "coordinates": [[80.270, 13.082], [80.275, 13.082]]},
        {"id": "r3", "name": "North Ridge Ave", "coordinates": [[80.270, 13.086], [80.275, 13.086]]},
    ]
    flood_polys = [
        [[80.271, 13.081], [80.273, 13.081], [80.273, 13.083], [80.271, 13.083], [80.271, 13.081]]
    ]
    damaged = [{"lon": 80.272, "lat": 13.08005, "damage_level": "destroyed"}]

    assessed = analyze_road_accessibility(roads, flood_polys, damaged)
    by_id = {r["id"]: r for r in assessed}
    assert by_id["r1"]["status"] == "partially_blocked"
    assert by_id["r2"]["status"] == "flooded"
    assert by_id["r3"]["status"] == "open"
