import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.db.database import Base, engine
from app.main import create_app


@pytest.fixture(autouse=True)
def reset_db_and_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "output_dir", tmp_path / "outputs")
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


def test_health_endpoint():
    with TestClient(create_app()) as client:
        res = client.get("/api/v1/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["db_ok"] is True


def test_incident_crud_and_multisource_upload():
    with TestClient(create_app()) as client:
        # 1. Create incident
        create_res = client.post(
            "/api/v1/incidents",
            json={"name": "Coastal Cyclone Assessment", "disaster_type": "cyclone"},
        )
        assert create_res.status_code == 201
        incident_id = create_res.json()["id"]

        # 2. List incidents
        list_res = client.get("/api/v1/incidents")
        assert list_res.status_code == 200
        assert len(list_res.json()) == 1

        # 3. Upload valid drone image
        meta = json.dumps({"lat": 13.0827, "lon": 80.2707, "altitude_m": 120})
        up_res = client.post(
            "/api/v1/assets/upload",
            data={"incident_id": incident_id, "asset_type": "drone_image", "metadata_json": meta},
            files={"file": ("uav_frame_01.png", io.BytesIO(b"PNGDATA"), "image/png")},
        )
        assert up_res.status_code == 201
        asset = up_res.json()
        assert asset["asset_type"] == "drone_image"
        assert asset["metadata_json"]["altitude_m"] == 120
        assert Path(asset["file_path"]).exists()

        # 4. Reject invalid extension for drone_video
        bad_res = client.post(
            "/api/v1/assets/upload",
            data={"incident_id": incident_id, "asset_type": "drone_video"},
            files={"file": ("wrong.txt", io.BytesIO(b"hello"), "text/plain")},
        )
        assert bad_res.status_code == 400
