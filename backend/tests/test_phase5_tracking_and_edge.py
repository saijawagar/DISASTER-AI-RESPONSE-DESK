import csv
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.cv.detector import DetectionResult
from app.cv.tracker import IOUTracker
from app.db.database import Base, engine
from app.main import create_app

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_and_benchmark import benchmark_pytorch_cpu, export_floodnet_onnx, jetson_tensorrt_command  # noqa: E402


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "output_dir", tmp_path / "outputs")
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


def test_iou_tracker_avoids_duplicate_counts():
    tracker = IOUTracker(iou_threshold=0.3)
    for f_idx in range(4):
        det = DetectionResult(
            label="car",
            confidence=0.80 + 0.02 * f_idx,
            damage_level="none",
            bbox_px=[10.0 + f_idx * 2, 20.0, 60.0 + f_idx * 2, 70.0],
            model_name="visdrone.pt",
            inference_mode="visdrone_finetuned_yolov8",
        )
        tracks = tracker.update([det], frame_number=f_idx * 3, timestamp_s=f_idx * 0.2)
        assert len(tracks) == 1
        assert tracks[0].track_id == 1

    assert len(tracker.unique_tracks) == 1
    assert tracker.unique_tracks[1].frame_number == 9


def test_onnx_export_and_real_cpu_benchmark(tmp_path: Path):
    onnx_path = tmp_path / "model.onnx"
    out = export_floodnet_onnx(onnx_path, img_size=64)
    assert out.exists() and out.stat().st_size > 0

    bench = benchmark_pytorch_cpu(img_size=64, warmup=1, iters=3)
    assert bench["fps"] > 0
    assert bench["mean_latency_ms"] > 0
    assert bench["rss_memory_mb"] > 0
    assert "NOT measured on NVIDIA Jetson" in str(bench["note"])
    assert "trtexec" in jetson_tensorrt_command(onnx_path, tmp_path / "model.engine")


def test_geojson_and_csv_have_all_10_required_detection_fields(isolated_db):
    img = np.full((120, 160, 3), (50, 70, 60), dtype=np.uint8)
    _, buf = cv2.imencode(".png", img)

    with TestClient(create_app()) as client:
        inc = client.post("/api/v1/incidents", json={"name": "Export Fields Test", "disaster_type": "flood"}).json()
        asset = client.post(
            "/api/v1/assets/upload",
            data={"incident_id": inc["id"], "asset_type": "drone_image", "metadata_json": json.dumps({"lat": 13.08, "lon": 80.27})},
            files={"file": ("img.png", io.BytesIO(buf.tobytes()), "image/png")},
        ).json()

        # Insert a change-detection record via before/after to guarantee a detection row exists
        img2 = img.copy()
        cv2.rectangle(img2, (40, 30), (100, 90), (240, 240, 240), -1)
        _, buf2 = cv2.imencode(".png", img2)
        asset2 = client.post(
            "/api/v1/assets/upload",
            data={"incident_id": inc["id"], "asset_type": "drone_image", "metadata_json": json.dumps({"lat": 13.08, "lon": 80.27})},
            files={"file": ("img2.png", io.BytesIO(buf2.tobytes()), "image/png")},
        ).json()
        cd = client.post("/api/v1/assets/change-detect", json={"before_asset_id": asset["id"], "after_asset_id": asset2["id"]})
        assert cd.status_code == 200 and cd.json()["changes_saved"] >= 1

        gj = client.get(f"/api/v1/incidents/{inc['id']}/export/geojson").json()
        det_feats = [f for f in gj["features"] if f["properties"]["layer"] == "detection"]
        assert len(det_feats) >= 1
        props = det_feats[0]["properties"]
        for req_key in ("id", "object_class", "bounding_box", "latitude", "longitude", "timestamp", "confidence", "frame_number", "source_asset", "georef_method"):
            assert req_key in props

        csv_text = client.get(f"/api/v1/incidents/{inc['id']}/export/csv").text
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        det_rows = [r for r in rows if r["record_type"] == "detection"]
        assert len(det_rows) >= 1
        for req_col in ("id", "object_class", "bounding_box", "latitude", "longitude", "timestamp", "confidence", "frame_number", "source_asset", "georef_method"):
            assert req_col in det_rows[0]
