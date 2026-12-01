from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.agents.orchestrator import run_disaster_agents
from app.core.config import settings
from app.db.database import Base, engine
from app.main import create_app


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "output_dir", tmp_path / "outputs")
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


def test_langgraph_multi_agent_workflow():
    state = {
        "incident_id": "inc-1",
        "incident_name": "Delta Flood Zone",
        "disaster_type": "flood",
        "detections": [
            {"id": "d1", "label": "building", "confidence": 0.88, "inference_mode": "visdrone_yolov8", "damage_level": "destroyed", "lon": 80.271, "lat": 13.081},
            {"id": "d2", "label": "building", "confidence": 0.82, "inference_mode": "visdrone_yolov8", "damage_level": "major", "lon": 80.272, "lat": 13.082},
        ],
        "flood_segments": [
            {"id": "f1", "area_sqm": 32000.0, "severity": "high"},
        ],
        "roads": [
            {"name": "Harbor Link Rd", "status": "flooded", "coordinates": [[80.270, 13.080], [80.272, 13.082]]},
            {"name": "North Ridge Ave", "status": "open", "coordinates": [[80.270, 13.080], [80.275, 13.085]]},
        ],
        "facilities": [
            {"name": "Delta Clinic", "facility_type": "hospital", "population_count": 300, "status": "inundated"},
        ],
    }

    result = run_disaster_agents(state)
    assert result["requires_human_review"] is False
    assert result["damage_summary"]["counts"]["destroyed"] == 1
    assert result["spatial_summary"]["flood_level"] == "high"
    assert result["spatial_summary"]["impacted_population"] == 300
    assert len(result["recommendations"]) == 1

    rec = result["recommendations"][0]
    assert rec["priority_score"] >= 50
    assert "damage_component" in rec["score_breakdown"]
    assert rec["uncertainty"]["level"] in {"low", "medium", "high"}
    assert "d1" in rec["evidence_ids"]
    assert "f1" in rec["evidence_ids"]
    assert rec["verification_status"] == "pending"


def test_conditional_low_confidence_and_unreachable_boat_replan():
    state = {
        "incident_id": "inc-2",
        "incident_name": "Cut-Off Island",
        "disaster_type": "flood",
        "detections": [
            {"id": "d9", "label": "building", "confidence": 0.32, "inference_mode": "pretrained_coco_plus_heuristic_fallback", "damage_level": "destroyed", "lon": 80.275, "lat": 13.085},
        ],
        "flood_segments": [{"id": "f9", "area_sqm": 60000.0, "severity": "critical"}],
        "roads": [{"name": "Bridge Rd", "status": "flooded", "coordinates": [[80.270, 13.080], [80.275, 13.085]]}],
    }
    res = run_disaster_agents(state)
    assert res["requires_human_review"] is True
    assert res["unreachable_by_road"] is True
    assert res["transport_mode"] == "boat_access"
    rec = res["recommendations"][0]
    assert rec["verification_status"] == "needs_human_review"
    assert rec["resources_json"]["rescue_boats"] >= 2


def test_rejected_recommendation_replan_with_reviewer_notes(isolated_db):
    with TestClient(create_app()) as client:
        inc = client.post("/api/v1/incidents", json={"name": "Replan Test", "disaster_type": "cyclone"}).json()
        run_res = client.post(f"/api/v1/incidents/{inc['id']}/agents/run")
        assert run_res.status_code == 200
        rec_id = run_res.json()["recommendations"][0]["id"]

        rej = client.post(
            f"/api/v1/recommendations/{rec_id}/verify",
            json={"status": "rejected", "verified_by": "Commander", "verifier_notes": "Road washed out, use helicopter airlift and extra medical kits"},
        )
        assert rej.status_code == 200

        replan = client.post(f"/api/v1/recommendations/{rec_id}/replan", json={})
        assert replan.status_code == 200
        new_rec = replan.json()["recommendations"][0]
        assert new_rec["resources_json"]["transport_mode"] == "air_drop_helicopter"
        assert "helicopter" in new_rec["rationale_text"].lower()
