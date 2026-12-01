from typing import Any, TypedDict
from langgraph.graph import END, START, StateGraph

from app.core.config import settings
from app.geo.allocator import allocate_resources_by_priority
from app.geo.router import compute_shortest_route


class DisasterAgentState(TypedDict, total=False):
    incident_id: str
    incident_name: str
    disaster_type: str
    detections: list[dict[str, Any]]
    flood_segments: list[dict[str, Any]]
    roads: list[dict[str, Any]]
    facilities: list[dict[str, Any]]
    inventory: list[dict[str, Any]]

    # Rejection / Replan inputs
    rejected_recommendation: dict[str, Any] | None
    reviewer_notes: str

    # Agent outputs
    image_interpretation: dict[str, Any]
    damage_summary: dict[str, Any]
    spatial_summary: dict[str, Any]
    prioritisation: dict[str, Any]
    response_plan: dict[str, Any]

    # Conditional flags
    requires_human_review: bool
    unreachable_by_road: bool
    transport_mode: str

    recommendations: list[dict[str, Any]]
    explainability_mode: str


# 1. Image Interpretation Agent
def image_interpretation_agent(state: DisasterAgentState) -> dict[str, Any]:
    detections = state.get("detections", [])
    confs = [float(d.get("confidence", 0.0)) for d in detections if d.get("confidence") is not None]
    mean_conf = sum(confs) / len(confs) if confs else 0.0
    modes = sorted({str(d.get("inference_mode", "unknown")) for d in detections})
    heuristic_only = bool(modes) and all("heuristic" in m or "fallback" in m for m in modes)

    low_confidence = (len(detections) == 0) or (mean_conf < 0.50) or heuristic_only
    reason_parts = []
    if len(detections) == 0:
        reason_parts.append("no detections present")
    elif mean_conf < 0.50:
        reason_parts.append(f"mean confidence {mean_conf:.2f} < 0.50")
    if heuristic_only:
        reason_parts.append("heuristic/fallback CV mode active")

    return {
        "image_interpretation": {
            "total_detections": len(detections),
            "mean_confidence": round(mean_conf, 4),
            "inference_modes": modes,
            "low_confidence": low_confidence,
            "uncertainty_reason": "; ".join(reason_parts) or "Sufficient detection confidence",
        },
        "requires_human_review": low_confidence,
    }


# 2. Damage Analysis Agent
def damage_analysis_agent(state: DisasterAgentState) -> dict[str, Any]:
    detections = state.get("detections", [])
    counts = {"none": 0, "minor": 0, "major": 0, "destroyed": 0}
    evidence_ids: list[str] = []
    lons, lats = [], []

    for d in detections:
        lvl = str(d.get("damage_level", "none"))
        counts[lvl] = counts.get(lvl, 0) + 1
        if lvl in {"major", "destroyed"} and d.get("id"):
            evidence_ids.append(str(d["id"]))
        if d.get("lon") is not None and d.get("lat") is not None:
            lons.append(float(d["lon"]))
            lats.append(float(d["lat"]))

    damage_score = min(100, counts["destroyed"] * 30 + counts["major"] * 18 + counts["minor"] * 6)
    centroid = [round(sum(lons) / len(lons), 6), round(sum(lats) / len(lats), 6)] if lons else None

    return {
        "damage_summary": {
            "counts": counts,
            "damage_score": damage_score,
            "evidence_ids": evidence_ids,
            "centroid": centroid,
        }
    }


# 3. Spatial Reasoning Agent
def spatial_reasoning_agent(state: DisasterAgentState) -> dict[str, Any]:
    segments = state.get("flood_segments", [])
    roads = state.get("roads", [])
    facilities = state.get("facilities", [])
    inventory = state.get("inventory", [])
    centroid = (state.get("damage_summary") or {}).get("centroid")

    total_area_sqm = sum(float(s.get("area_sqm", 0.0)) for s in segments)
    severities = [s.get("severity", "low") for s in segments]
    flood_evidence = [str(s["id"]) for s in segments if s.get("id")]

    if "critical" in severities or total_area_sqm >= 50000:
        flood_score, flood_level = 90, "critical"
    elif "high" in severities or total_area_sqm >= 15000:
        flood_score, flood_level = 70, "high"
    elif "moderate" in severities or total_area_sqm >= 2000:
        flood_score, flood_level = 45, "moderate"
    else:
        flood_score, flood_level = (10 if segments else 0), "low"

    affected_facs = [f for f in facilities if f.get("status", "normal") != "normal"]
    impacted_pop = sum(int(f.get("population_count") or 0) for f in affected_facs)

    open_roads = [r["name"] for r in roads if r.get("status") == "open"]
    blocked_roads = [r["name"] for r in roads if r.get("status") in {"blocked", "flooded", "partially_blocked"}]

    # Check NetworkX road reachability from first available depot to target centroid
    unreachable = False
    if roads and centroid and inventory:
        depot = inventory[0]
        route = compute_shortest_route(
            roads,
            origin=(float(depot["depot_lon"]), float(depot["depot_lat"])),
            destination=(float(centroid[0]), float(centroid[1])),
        )
        unreachable = not route["reachable"]
    elif roads and len(open_roads) == 0:
        unreachable = True

    return {
        "spatial_summary": {
            "total_area_sqm": round(total_area_sqm, 2),
            "flood_level": flood_level,
            "flood_score": flood_score,
            "flood_evidence_ids": flood_evidence,
            "affected_facilities": [f.get("name") for f in affected_facs],
            "impacted_population": impacted_pop,
            "open_roads": open_roads,
            "blocked_roads": blocked_roads,
            "unreachable_by_road": unreachable,
        },
        "unreachable_by_road": unreachable,
        "transport_mode": "road_convoy",
    }


# 4. Prioritisation Agent
def prioritisation_agent(state: DisasterAgentState) -> dict[str, Any]:
    dmg = state.get("damage_summary", {})
    sp = state.get("spatial_summary", {})
    img = state.get("image_interpretation", {})

    dmg_comp = round(0.40 * int(dmg.get("damage_score", 0)), 1)
    flood_comp = round(0.35 * int(sp.get("flood_score", 0)), 1)
    pop_score = min(100, int(sp.get("impacted_population", 0)) // 10)
    pop_comp = round(0.15 * pop_score, 1)
    access_pen = 15.0 if sp.get("unreachable_by_road") else (8.0 if sp.get("blocked_roads") else 0.0)

    total = min(100, max(10, int(round(dmg_comp + flood_comp + pop_comp + access_pen))))
    severity = "critical" if total >= 75 else "high" if total >= 50 else "medium" if total >= 25 else "low"

    mean_conf = float(img.get("mean_confidence", 0.0))
    unc_level = "high" if img.get("low_confidence") else ("medium" if mean_conf < 0.75 else "low")

    return {
        "prioritisation": {
            "priority_score": total,
            "severity": severity,
            "score_breakdown": {
                "damage_component": dmg_comp,
                "flood_component": flood_comp,
                "population_component": pop_comp,
                "access_penalty": access_pen,
                "total": total,
            },
            "uncertainty": {
                "level": unc_level,
                "mean_confidence": mean_conf,
                "reason": img.get("uncertainty_reason", ""),
            },
        }
    }


# Conditional Node A: Human Review Gate (low confidence / high uncertainty)
def human_review_gate_node(state: DisasterAgentState) -> dict[str, Any]:
    return {"requires_human_review": True}


# Conditional Node B: Boat or Air Replanning (unreachable by road)
def alternate_access_replan_node(state: DisasterAgentState) -> dict[str, Any]:
    sp = state.get("spatial_summary", {})
    flood_lvl = sp.get("flood_level", "low")
    mode = "boat_access" if flood_lvl in {"moderate", "high", "critical"} else "air_drop_helicopter"
    return {"transport_mode": mode}


def _optional_llm_rationale(base_rationale: str) -> tuple[str, str]:
    """Use optional LLM if OPENAI_API_KEY is configured, otherwise deterministic offline fallback."""
    if not settings.openai_api_key:
        return base_rationale, "deterministic_offline_fallback"
    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=settings.llm_model, api_key=settings.openai_api_key, temperature=0.1)
        resp = llm.invoke(
            "Rewrite this disaster response rationale concisely without inventing any numbers:\n" + base_rationale
        )
        content = str(getattr(resp, "content", "")).strip()
        if content:
            return content, "llm_assisted"
    except Exception:
        pass
    return base_rationale, "deterministic_offline_fallback"


# 5. Emergency Response Planning Agent (handles initial plan + rejected-notes replanning)
def emergency_response_planning_agent(state: DisasterAgentState) -> dict[str, Any]:
    dmg = state.get("damage_summary", {})
    sp = state.get("spatial_summary", {})
    prio = state.get("prioritisation", {})
    counts = dmg.get("counts", {})
    centroid = dmg.get("centroid") or [80.2707, 13.0827]
    transport_mode = state.get("transport_mode", "road_convoy")
    reviewer_notes = (state.get("reviewer_notes") or "").strip()

    # Deterministic resource demand
    requested = {
        "search_and_rescue_teams": max(1, counts.get("destroyed", 0) + (1 if counts.get("major", 0) >= 2 else 0)),
        "rescue_boats": 2 if transport_mode == "boat_access" or sp.get("flood_level") in {"high", "critical"} else 0,
        "airlift_helicopters": 1 if transport_mode == "air_drop_helicopter" else 0,
        "medical_kits": 20 + counts.get("destroyed", 0) * 25 + counts.get("major", 0) * 10,
        "emergency_shelter_kits": 10 + counts.get("destroyed", 0) * 15,
    }
    requested = {k: v for k, v in requested.items() if v > 0}

    # If replanning after human rejection with notes, honor note keywords deterministically
    if reviewer_notes:
        low_notes = reviewer_notes.lower()
        if "boat" in low_notes:
            transport_mode = "boat_access"
            requested["rescue_boats"] = max(2, requested.get("rescue_boats", 0))
        if "air" in low_notes or "heli" in low_notes:
            transport_mode = "air_drop_helicopter"
            requested["airlift_helicopters"] = max(1, requested.get("airlift_helicopters", 0))
        if "medical" in low_notes:
            requested["medical_kits"] = requested.get("medical_kits", 20) + 25

    inventory = state.get("inventory", [])
    roads = state.get("roads", [])
    alloc_summary = None
    if inventory:
        alloc_summary = allocate_resources_by_priority(
            demands=[
                {
                    "zone_name": f"{state.get('incident_name', 'Primary Zone')} — Sector A",
                    "priority_score": prio.get("priority_score", 50),
                    "dest_lon": centroid[0],
                    "dest_lat": centroid[1],
                    "resources": requested,
                }
            ],
            inventory=inventory,
            roads=roads,
        )

    evidence = list(dict.fromkeys((dmg.get("evidence_ids") or []) + (sp.get("flood_evidence_ids") or [])))
    base_rationale = (
        f"Priority {prio.get('priority_score')}/100 ({str(prio.get('severity', 'medium')).upper()}) | "
        f"Transport mode: {transport_mode}. "
        f"Damage: {counts.get('destroyed', 0)} destroyed, {counts.get('major', 0)} major; "
        f"Flood: {sp.get('total_area_sqm', 0.0)} m² ({sp.get('flood_level', 'low')}); "
        f"Impacted population: {sp.get('impacted_population', 0)}."
    )
    if state.get("requires_human_review"):
        base_rationale += " Flagged for mandatory human review due to low detection confidence or heuristic fallback."
    if reviewer_notes:
        base_rationale += f" Replanned using reviewer notes: '{reviewer_notes}'."

    rationale, mode = _optional_llm_rationale(base_rationale)
    ver_status = "needs_human_review" if state.get("requires_human_review") else "pending"

    rec = {
        "zone_name": f"{state.get('incident_name', 'Primary Zone')} — Sector A",
        "priority_score": prio.get("priority_score", 50),
        "severity": prio.get("severity", "medium"),
        "resources_json": {
            **requested,
            "transport_mode": transport_mode,
            "recommended_access_corridors": sp.get("open_roads") or [],
            "inventory_allocation": alloc_summary["allocations"] if alloc_summary else [],
        },
        "score_breakdown": prio.get("score_breakdown", {}),
        "uncertainty": prio.get("uncertainty", {}),
        "rationale_text": rationale,
        "evidence_ids": evidence,
        "centroid": centroid,
        "verification_status": ver_status,
    }

    return {"recommendations": [rec], "explainability_mode": mode}


def _route_after_prioritisation(state: DisasterAgentState) -> str:
    if state.get("requires_human_review"):
        return "human_review_gate"
    if state.get("unreachable_by_road"):
        return "alternate_access_replan"
    return "response_planning"


def _route_after_human_review(state: DisasterAgentState) -> str:
    if state.get("unreachable_by_road"):
        return "alternate_access_replan"
    return "response_planning"


def build_disaster_graph():
    graph = StateGraph(DisasterAgentState)
    graph.add_node("image_interpretation", image_interpretation_agent)
    graph.add_node("damage_analysis", damage_analysis_agent)
    graph.add_node("spatial_reasoning", spatial_reasoning_agent)
    graph.add_node("prioritisation", prioritisation_agent)
    graph.add_node("human_review_gate", human_review_gate_node)
    graph.add_node("alternate_access_replan", alternate_access_replan_node)
    graph.add_node("response_planning", emergency_response_planning_agent)

    graph.add_edge(START, "image_interpretation")
    graph.add_edge("image_interpretation", "damage_analysis")
    graph.add_edge("damage_analysis", "spatial_reasoning")
    graph.add_edge("spatial_reasoning", "prioritisation")

    graph.add_conditional_edges(
        "prioritisation",
        _route_after_prioritisation,
        {
            "human_review_gate": "human_review_gate",
            "alternate_access_replan": "alternate_access_replan",
            "response_planning": "response_planning",
        },
    )
    graph.add_conditional_edges(
        "human_review_gate",
        _route_after_human_review,
        {
            "alternate_access_replan": "alternate_access_replan",
            "response_planning": "response_planning",
        },
    )
    graph.add_edge("alternate_access_replan", "response_planning")
    graph.add_edge("response_planning", END)
    return graph.compile()


def run_disaster_agents(initial_state: DisasterAgentState) -> DisasterAgentState:
    app = build_disaster_graph()
    return app.invoke(initial_state)
