import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.db.database import Base, engine
from app.geo.georeferencer import (
    CameraIntrinsics,
    CameraRayGeoreferencer,
    GroundControlPoint,
    RayMissesGroundError,
    enu_to_wgs84,
    haversine_meters,
)
from app.geo.telemetry import interpolate_telemetry, parse_telemetry_csv, parse_telemetry_nmea, parse_telemetry_srt
from app.main import create_app


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "output_dir", tmp_path / "outputs")
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


def test_camera_ray_nadir_and_oblique_projection_and_dem():
    intr = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=500.0, cy=500.0, k1=-0.05)
    # Nadir camera at 100 m AGL: principal point (500, 500) must project directly under camera
    georef_nadir = CameraRayGeoreferencer(
        cam_lon=80.2707,
        cam_lat=13.0827,
        altitude_agl_m=100.0,
        yaw_deg=0.0,
        pitch_deg=-90.0,
        roll_deg=0.0,
        intrinsics=intr,
    )
    lon_c, lat_c = georef_nadir.pixel_to_wgs84(500.0, 500.0)
    assert haversine_meters(lon_c, lat_c, 80.2707, 13.0827) < 0.1

    # Oblique camera pitched -45 deg facing East (yaw=90): principal point hits ~100m East of camera
    georef_east = CameraRayGeoreferencer(
        cam_lon=80.2707,
        cam_lat=13.0827,
        altitude_agl_m=100.0,
        yaw_deg=90.0,
        pitch_deg=-45.0,
        roll_deg=0.0,
        intrinsics=intr,
    )
    lon_e, lat_e = georef_east.pixel_to_wgs84(500.0, 500.0)
    exp_lon, exp_lat = enu_to_wgs84(100.0, 0.0, 80.2707, 13.0827)
    assert haversine_meters(lon_e, lat_e, exp_lon, exp_lat) < 0.5

    # Optional DEM (20m higher ground -> hits at ~80m East instead of 100m)
    georef_dem = CameraRayGeoreferencer(
        cam_lon=80.2707,
        cam_lat=13.0827,
        altitude_agl_m=100.0,
        yaw_deg=90.0,
        pitch_deg=-45.0,
        roll_deg=0.0,
        intrinsics=intr,
        dem_elevation_fn=lambda _lon, _lat: 20.0,
    )
    lon_d, lat_d = georef_dem.pixel_to_wgs84(500.0, 500.0)
    exp_dem_lon, exp_dem_lat = enu_to_wgs84(80.0, 0.0, 80.2707, 13.0827)
    assert haversine_meters(lon_d, lat_d, exp_dem_lon, exp_dem_lat) < 0.5


def test_ray_misses_ground_is_rejected():
    intr = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=500.0, cy=500.0)
    # Camera pitched +15 deg (pointing above horizon)
    georef_sky = CameraRayGeoreferencer(
        cam_lon=80.2707,
        cam_lat=13.0827,
        altitude_agl_m=100.0,
        yaw_deg=0.0,
        pitch_deg=15.0,
        roll_deg=0.0,
        intrinsics=intr,
    )
    with pytest.raises(RayMissesGroundError):
        georef_sky.pixel_to_wgs84(500.0, 500.0)


def test_independent_checkpoint_eval_reports_mean_median_max_and_failure():
    intr = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=500.0, cy=500.0)
    georef = CameraRayGeoreferencer(
        cam_lon=80.2707,
        cam_lat=13.0827,
        altitude_agl_m=100.0,
        yaw_deg=0.0,
        pitch_deg=-90.0,
        roll_deg=0.0,
        intrinsics=intr,
    )
    # Deliberately large offset checkpoints (> 10m) to verify honest failure reporting
    bad_lon, bad_lat = enu_to_wgs84(25.0, 0.0, 80.2707, 13.0827)
    checkpoints = [
        GroundControlPoint(500.0, 500.0, bad_lon, bad_lat, "CP-1"),
        GroundControlPoint(500.0, 500.0, 80.2707, 13.0827, "CP-2"),
        GroundControlPoint(500.0, 500.0, bad_lon, bad_lat, "CP-3"),
    ]
    report = georef.evaluate_accuracy(checkpoints, target_mpe_m=10.0)
    assert report["sample_count"] == 3
    assert report["mean_positional_error_m"] > 10.0
    assert report["median_error_m"] > 10.0
    assert report["max_error_m"] >= report["median_error_m"]
    assert report["meets_10m_target"] is False


def test_csv_and_srt_telemetry_parsing_and_interpolation():
    csv_text = (
        "timestamp_s,lat,lon,altitude_agl_m,yaw_deg,pitch_deg,roll_deg\n"
        "0.0,13.0820,80.2700,100.0,350.0,-90.0,0.0\n"
        "2.0,13.0840,80.2720,120.0,10.0,-80.0,2.0\n"
    )
    csv_frames = parse_telemetry_csv(csv_text)
    assert len(csv_frames) == 2
    mid = interpolate_telemetry(csv_frames, 1.0)
    assert abs(mid.lat - 13.0830) < 1e-6
    assert abs(mid.altitude_agl_m - 110.0) < 1e-6
    # Shortest-arc yaw between 350 and 10 is 0 deg
    assert abs(mid.yaw_deg - 0.0) < 1e-6 or abs(mid.yaw_deg - 360.0) < 1e-6

    srt_text = (
        "1\n00:00:00,000 --> 00:00:01,000\n"
        "[latitude: 13.0820] [longitude: 80.2700] [rel_alt: 90.0] [gb_yaw: 45.0] [gb_pitch: -90.0] [gb_roll: 0.0]\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\n"
        "[latitude: 13.0830] [longitude: 80.2710] [rel_alt: 110.0] [gb_yaw: 55.0] [gb_pitch: -88.0] [gb_roll: 0.0]\n"
    )
    srt_frames = parse_telemetry_srt(srt_text)
    assert len(srt_frames) == 2
    srt_mid = interpolate_telemetry(srt_frames, 1.0)
    assert abs(srt_mid.altitude_agl_m - 100.0) < 1e-6
    assert abs(srt_mid.yaw_deg - 50.0) < 1e-6


def test_api_telemetry_upload_and_camera_ray_georef(isolated_db):
    img = np.full((240, 320, 3), (60, 80, 65), dtype=np.uint8)
    img[40:200, 160:300] = (200, 140, 40)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    with TestClient(create_app()) as client:
        inc = client.post("/api/v1/incidents", json={"name": "Ray Georef Test", "disaster_type": "flood"}).json()
        meta = {"intrinsics": {"fx": 800.0, "fy": 800.0, "cx": 160.0, "cy": 120.0, "k1": -0.02}}
        asset = client.post(
            "/api/v1/assets/upload",
            data={"incident_id": inc["id"], "asset_type": "drone_image", "metadata_json": json.dumps(meta)},
            files={"file": ("frame.png", io.BytesIO(buf.tobytes()), "image/png")},
        ).json()

        srt = (
            "1\n00:00:00,000 --> 00:00:01,000\n"
            "[latitude: 13.0827] [longitude: 80.2707] [rel_alt: 100.0] [gb_yaw: 0.0] [gb_pitch: -90.0] [gb_roll: 0.0]\n"
        )
        tel_res = client.post(
            f"/api/v1/assets/{asset['id']}/telemetry",
            files={"file": ("flight.srt", io.BytesIO(srt.encode("utf-8")), "text/plain")},
        )
        assert tel_res.status_code == 200
        assert tel_res.json()["frames_parsed"] == 1

        an_res = client.post(
            f"/api/v1/assets/{asset['id']}/analyze",
            json={
                "timestamp_s": 0.5,
                "validation_gcps": [
                    {"pixel_x": 160.0, "pixel_y": 120.0, "lon": 80.2707, "lat": 13.0827, "label": "Nadir"}
                ],
            },
        )
        assert an_res.status_code == 200
        body = an_res.json()
        assert body["georef_mode"] in {"camera_ray_enu", "camera_ray_navic_enu"}
        assert body["georeference_eval"]["median_error_m"] < 0.5
        assert body["georeference_eval"]["meets_10m_target"] is True

        gj = client.get(f"/api/v1/incidents/{inc['id']}/geojson").json()
        flood_feats = [f for f in gj["features"] if f["properties"]["layer"] == "flood_segment"]
        assert len(flood_feats) >= 1
        assert flood_feats[0]["properties"]["georef_method"] in {"camera_ray_enu", "camera_ray_navic_enu"}


def test_navic_nmea_parsing_and_api_georef(isolated_db):
    nmea = (
        "$GIGGA,060000.00,1304.9620,N,08016.2420,E,1,07,0.9,115.0,M,0.0,M,,*55\n"
        "$GIRMC,060002.00,A,1304.9680,N,08016.2480,E,12.5,045.0,011226,,,A*44\n"
    )
    frames = parse_telemetry_nmea(nmea)
    assert len(frames) == 2
    assert frames[0].constellation == "NavIC"
    assert frames[0].satellites_used == 7
    assert abs(frames[0].lat - 13.0827) < 1e-4
    assert abs(frames[0].lon - 80.2707) < 1e-4

    img = np.full((240, 320, 3), (60, 80, 65), dtype=np.uint8)
    img[40:200, 160:300] = (200, 140, 40)
    _, buf = cv2.imencode(".png", img)

    with TestClient(create_app()) as client:
        inc = client.post("/api/v1/incidents", json={"name": "NavIC Test", "disaster_type": "flood"}).json()
        meta = {"intrinsics": {"fx": 800.0, "fy": 800.0, "cx": 160.0, "cy": 120.0}}
        asset = client.post(
            "/api/v1/assets/upload",
            data={"incident_id": inc["id"], "asset_type": "drone_image", "metadata_json": json.dumps(meta)},
            files={"file": ("uav.png", io.BytesIO(buf.tobytes()), "image/png")},
        ).json()

        tel = client.post(
            f"/api/v1/assets/{asset['id']}/telemetry",
            files={"file": ("navic.nmea", io.BytesIO(nmea.encode("utf-8")), "text/plain")},
        )
        assert tel.status_code == 200
        assert tel.json()["constellation"] == "NavIC"

        an = client.post(f"/api/v1/assets/{asset['id']}/analyze", json={"timestamp_s": 0.0})
        assert an.status_code == 200
        assert an.json()["georef_mode"] == "camera_ray_navic_enu"
