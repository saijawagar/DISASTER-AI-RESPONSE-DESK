import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.core.config import settings
from app.cv.change_detector import BeforeAfterChangeDetector
from app.cv.flood_segmenter import FloodSegmenter
from app.db.database import Base, engine
from app.main import create_app

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from datasets_info import check_dataset_ready  # noqa: E402
from train_floodnet_seg import CompactUNet, compute_iou_and_f1  # noqa: E402
from train_xbd_damage import SiameseDamageNet, compute_macro_f1  # noqa: E402


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "output_dir", tmp_path / "outputs")
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


def test_dataset_licence_and_directory_checks(tmp_path: Path):
    # Must fail when non-commercial licence is not accepted
    no_lic = check_dataset_ready("visdrone", tmp_path, accept_noncommercial=False)
    assert no_lic["ready"] is False
    assert "licence" in str(no_lic["reason"]).lower()

    # Must succeed when expected split exists and licence accepted
    (tmp_path / "VisDrone2019-DET-train").mkdir()
    ok = check_dataset_ready("visdrone", tmp_path, accept_noncommercial=True)
    assert ok["ready"] is True


def test_floodnet_unet_and_xbd_siamese_metrics():
    # FloodNet segmentation forward pass & IoU/F1
    seg = CompactUNet(num_classes=10)
    x = torch.randn(2, 3, 64, 64)
    logits = seg(x)
    assert logits.shape == (2, 10, 64, 64)
    preds = logits.argmax(dim=1)
    metrics = compute_iou_and_f1(preds, preds, num_classes=10)
    assert metrics["mean_iou"] == 1.0
    assert metrics["macro_f1"] == 1.0

    # xBD Siamese pre/post damage forward pass & Macro F1
    xbd = SiameseDamageNet(num_classes=4)
    pre = torch.randn(4, 3, 96, 96)
    post = torch.randn(4, 3, 96, 96)
    out = xbd(pre, post)
    assert out.shape == (4, 4)
    f1 = compute_macro_f1(torch.tensor([0, 1, 2, 3]), torch.tensor([0, 1, 2, 3]))
    assert f1 == 1.0


def test_fallback_label_on_flood_segmenter():
    frame = np.full((120, 160, 3), (60, 80, 65), dtype=np.uint8)
    frame[20:100, 80:150] = (200, 140, 40)
    res = FloodSegmenter().segment_image(frame)
    assert res.inference_mode == "spectral_hsv_heuristic_fallback"


def test_before_after_alignment_and_change_detection(isolated_db):
    rng = np.random.default_rng(42)
    before = rng.integers(40, 120, size=(240, 320, 3), dtype=np.uint8)
    # Add distinct corner landmarks for ORB alignment
    cv2.rectangle(before, (20, 20), (70, 70), (230, 230, 230), -1)
    cv2.circle(before, (260, 50), 22, (240, 200, 60), -1)
    cv2.rectangle(before, (40, 180), (95, 220), (80, 220, 220), -1)

    # Create post-disaster image with a slight shift + new severe damage block
    after_unshifted = before.copy()
    cv2.rectangle(after_unshifted, (140, 90), (210, 160), (20, 20, 245), -1)
    mat = np.float32([[1, 0, 6], [0, 1, -4]])
    after_shifted = cv2.warpAffine(after_unshifted, mat, (320, 240))

    cd = BeforeAfterChangeDetector()
    out = cd.detect_changes(before, after_shifted)
    assert out["changed_area_ratio"] > 0.02
    assert len(out["regions"]) >= 1

    # Verify via FastAPI endpoint
    _, buf_pre = cv2.imencode(".png", before)
    _, buf_post = cv2.imencode(".png", after_shifted)
    with TestClient(create_app()) as client:
        inc = client.post("/api/v1/incidents", json={"name": "Change Test", "disaster_type": "earthquake"}).json()
        pre_asset = client.post(
            "/api/v1/assets/upload",
            data={"incident_id": inc["id"], "asset_type": "satellite", "metadata_json": json.dumps({"lat": 13.08, "lon": 80.27})},
            files={"file": ("pre.png", io.BytesIO(buf_pre.tobytes()), "image/png")},
        ).json()
        post_asset = client.post(
            "/api/v1/assets/upload",
            data={"incident_id": inc["id"], "asset_type": "satellite", "metadata_json": json.dumps({"lat": 13.08, "lon": 80.27})},
            files={"file": ("post.png", io.BytesIO(buf_post.tobytes()), "image/png")},
        ).json()

        res = client.post(
            "/api/v1/assets/change-detect",
            json={"before_asset_id": pre_asset["id"], "after_asset_id": post_asset["id"]},
        )
        assert res.status_code == 200
        assert res.json()["changes_saved"] >= 1
        assert res.json()["inference_mode"] == "cv_orb_homography_diff"
