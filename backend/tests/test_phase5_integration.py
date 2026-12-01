import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.db.database import Base, engine
from app.main import create_app


@pytest.fixture(autouse=True)
def reset_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "output_dir", tmp_path / "outputs")
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


def _sample_png_bytes() -> bytes:
    img = np.full((240, 320, 3), (60, 80, 65), dtype=np.uint8)
    img[40:200, 160:300] = (200, 140, 40)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_end_to_end_backend_workflow():
    with TestClient(create_app()) as client:
        # 1. Create incident
        inc = client.post("/api/v1/incidents", json={"name": "TechSpark Flood Drill", "disaster_type": "flood"}).json()
        inc_id = inc["id"]

        # 2. Upload drone image with 4 GCPs
        gcps = [
            {"pixel_x": 0, "pixel_y": 0, "lon": 80.27000, "lat": 13.08350, "label": "NW"},
            {"pixel_x": 320, "pixel_y": 0, "lon": 80.27200, "lat": 13.08350, "label": "NE"},
            {"pixel_x": 0, "pixel_y": 240, "lon": 80.27000, "lat": 13.08150, "label": "SW"},
            {"pixel_x": 320, "pixel_y": 240, "lon": 80.27200, "lat": 13.08150, "label": "SE"},
        ]
        up = client.post(
            "/api/v1/assets/upload",
            data={"incident_id": inc_id, "asset_type": "drone_image", "metadata_json": json.dumps({"gcps": gcps})},
            files={"file": ("drone.png", io.BytesIO(_sample_png_bytes()), "image/png")},
        )
        assert up.status_code == 201
        asset_id = up.json()["id"]

        # 3. Analyze image + 10m MPE georef eval
        analyze_res = client.post(
            f"/api/v1/assets/{asset_id}/analyze",
            json={"validation_gcps": [{"pixel_x": 160, "pixel_y": 120, "lon": 80.27101, "lat": 13.08251, "label": "Mid"}]},
        )
        assert analyze_res.status_code == 200
        a_body = analyze_res.json()
        assert a_body["flood_segments_saved"] >= 1
        assert a_body["georeference_eval"]["meets_10m_target"] is True

        # 4. Add roads & run road accessibility analysis
        client.post(
            f"/api/v1/incidents/{inc_id}/roads",
            json={"name": "Canal Rd", "coordinates": [[80.2705, 13.0825], [80.2719, 13.0825]]},
        )
        roads_res = client.post(f"/api/v1/incidents/{inc_id}/roads/analyze")
        assert roads_res.status_code == 200
        assert roads_res.json()[0]["status"] == "flooded"

        # 5. Run LangGraph Multi-Agent pipeline
        agents_res = client.post(f"/api/v1/incidents/{inc_id}/agents/run")
        assert agents_res.status_code == 200
        recs = agents_res.json()["recommendations"]
        assert len(recs) == 1
        rec_id = recs[0]["id"]
        assert recs[0]["verification_status"] in {"pending", "needs_human_review"}

        # 6. Human verification & approval
        verify_res = client.post(
            f"/api/v1/recommendations/{rec_id}/verify",
            json={"status": "approved", "verified_by": "Commander Sai", "verifier_notes": "Confirmed via UAV feed"},
        )
        assert verify_res.status_code == 200
        assert verify_res.json()["verification_status"] == "approved"

        # 7. GeoJSON & CSV exports
        gj = client.get(f"/api/v1/incidents/{inc_id}/export/geojson")
        assert gj.status_code == 200
        assert gj.json()["type"] == "FeatureCollection"
        assert len(gj.json()["features"]) >= 2

        csv_res = client.get(f"/api/v1/incidents/{inc_id}/export/csv")
        assert csv_res.status_code == 200
        assert "Commander Sai" in csv_res.text or "approved" in csv_res.text
