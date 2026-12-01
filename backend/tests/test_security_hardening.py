"""Regression tests for input-boundary and configuration hardening."""

import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.core.config import settings
from app.db.database import Base, engine
from app.db.models import FloodSegment
from app.main import create_app


@pytest.fixture(autouse=True)
def reset_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "output_dir", tmp_path / "outputs")
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


def _client() -> TestClient:
    return TestClient(create_app())


def _incident_id(client: TestClient) -> str:
    res = client.post("/api/v1/incidents", json={"name": "Hardening Drill", "disaster_type": "flood"})
    assert res.status_code == 201
    return res.json()["id"]


def test_invalid_wkt_is_rejected():
    with _client() as client:
        res = client.post(
            "/api/v1/incidents",
            json={"name": "Bad Geometry", "disaster_type": "flood", "region_bbox_wkt": "NOT_A_WKT"},
        )
        assert res.status_code == 400
        assert "region_bbox_wkt" in res.json()["detail"]


def test_nonstandard_json_constants_rejected_and_size_capped():
    iid = _incident_id(_client())
    with _client() as client:
        res = client.post(
            "/api/v1/assets/upload",
            data={"incident_id": iid, "asset_type": "drone_image", "metadata_json": '{"lat": NaN}'},
            files={"file": ("frame.png", b"PNGDATA", "image/png")},
        )
        assert res.status_code == 400

        huge = json.dumps({"blob": "x" * (settings.max_metadata_kb * 1024 + 1)})
        res = client.post(
            "/api/v1/assets/upload",
            data={"incident_id": iid, "asset_type": "drone_image", "metadata_json": huge},
            files={"file": ("frame.png", b"PNGDATA", "image/png")},
        )
        assert res.status_code == 413


def test_malformed_geojson_returns_400_not_500():
    iid = _incident_id(_client())
    with _client() as client:
        res = client.post(
            f"/api/v1/incidents/{iid}/layers/import",
            data={"layer_type": "roads"},
            files={"file": ("roads.geojson", "[]", "application/geo+json")},
        )
        assert res.status_code == 400


def test_cors_never_echoes_wildcard_with_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "cors_origins", "*")
    with _client() as client:
        res = client.get("/api/v1/health", headers={"Origin": "https://evil.example"})
        assert res.headers.get("access-control-allow-origin") != "https://evil.example"


def test_docs_can_be_disabled(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "docs_enabled", False)
    with _client() as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404


def test_reanalysis_replaces_derived_rows():
    iid = _incident_id(_client())
    img = np.full((240, 320, 3), (110, 130, 150), dtype=np.uint8)
    img[100:220, 30:300] = (180, 120, 60)
    ok, encoded = cv2.imencode(".png", img)
    assert ok

    with _client() as client:
        res = client.post(
            "/api/v1/assets/upload",
            data={"incident_id": iid, "asset_type": "drone_image", "metadata_json": "{}"},
            files={"file": ("flood.png", io.BytesIO(encoded.tobytes()), "image/png")},
        )
        assert res.status_code == 201
        aid = res.json()["id"]
        assert client.post(f"/api/v1/assets/{aid}/analyze", json={}).status_code == 200
        assert client.post(f"/api/v1/assets/{aid}/analyze", json={}).status_code == 200

        from app.db.database import SessionLocal

        with SessionLocal() as db:
            count = len(list(db.scalars(select(FloodSegment).where(FloodSegment.asset_id == aid))))
        assert count == 1, "re-analysis must not duplicate flood segments"
