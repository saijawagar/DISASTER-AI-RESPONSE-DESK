# Project Description: Agentic AI-Powered Disaster Assessment & Emergency Response System

**Competition:** PromptWars × TechSpark  
**Repository:** `/home/saijawagar/Downloads/diaster management` (single branch `main`, `< 10 MB`)

---

## 1. What This Project Does (In Simple Words)

When a natural disaster (like a flood, cyclone, or earthquake) hits a region, emergency teams receive huge amounts of raw data—satellite photos, drone images, UAV videos, and road maps—but have very little time to inspect them manually.

This platform acts as an **automated disaster command assistant**:
1. You upload satellite images, drone photos, UAV videos, or GIS layers for an incident.
2. **Computer Vision (AI)** scans the imagery to detect objects, score building/infrastructure damage, highlight flooded areas, and generate an **annotated UAV video** with live bounding boxes and flood coverage.
3. **Geospatial Processing** converts pixel coordinates into real-world **GPS coordinates (WGS84)**, checks if georeferencing accuracy meets the **10-metre Mean Positional Error (MPE)** target, and determines which **roads are open, flooded, partially blocked, or blocked**.
4. **Coordinating AI Agents (LangGraph)** analyze all of this evidence together and recommend **what emergency resources to send, where to send them, and why** (Explainable AI).
5. **Human-in-the-Loop Verification** ensures no action is finalized without a human commander reviewing and clicking **Approve** or **Reject**.
6. Everything can be visualized on an **interactive GIS map** and exported as **CSV** or **GeoJSON**.

---

## 2. How the System Works (Step-by-Step Flow)

```text
[1. Upload Data]  (Satellite / Drone Image / UAV Video / GIS Layer)
        │
        ▼
[2. AI & CV Analysis]
   ├── Object Detection & Damage Scoring  (YOLOv8 + PyTorch/OpenCV)
   ├── Flood Area Segmentation            (Water-index + HSV + Morphology)
   └── Annotated UAV Video Generation     (OpenCV VideoWriter)
        │
        ▼
[3. Geospatial Engine]
   ├── Pixel → GPS (WGS84) Georeferencing (Affine GCPs / Telemetry)
   ├── 10m MPE Accuracy Check             (Haversine Error Evaluation)
   └── Road Accessibility Analysis        (Shapely Flood & Debris Intersections)
        │
        ▼
[4. Multi-Agent LangGraph Workflow]
   ├── Agent 1: Damage Assessment Agent
   ├── Agent 2: Flood & Terrain Agent
   ├── Agent 3: Logistics & Road Agent
   └── Agent 4: Commander Priority & Explainability Agent
        │
        ▼
[5. Human Verification & Exports]
   ├── Interactive Leaflet GIS Map
   ├── Approve / Reject Recommendations
   └── Download CSV & GeoJSON Reports
```

---

## 3. Detailed Breakdown of Every Module

### A. Frontend (`frontend/`)
- **Technology:** React 18, TypeScript, Vite, Leaflet (`DisasterMap.tsx`).
- **What you see in the browser (`http://localhost:5173`):**
  - **Sidebar:** Create/switch disaster incidents and check live API/database health.
  - **Interactive GIS Map:** Color-coded markers for damaged structures (`red` = major/destroyed, `amber` = minor, `green` = none), blue flood polygons, and color-coded road lines (`green` = open, `amber` = partially blocked, `blue` = flooded, `red` = blocked).
  - **Multisource Upload Panel:** Upload `drone_image`, `satellite`, `drone_video`, or `gis_layer` with optional GCP/GPS metadata, then click **Analyze**.
  - **Annotated UAV Video Player:** Plays the AI-annotated `.mp4` video directly in the browser.
  - **AI Recommendations & Human Verification:** Displays each zone's priority score (`1–100`), severity, recommended resources (SAR teams, rescue boats, medical kits, shelter kits), plain-English explanation, and **Approve / Reject** buttons.
  - **Export Buttons:** One-click download of **GeoJSON** and **CSV** reports.

### B. Backend API (`backend/app/api/`)
- **Technology:** Python FastAPI + Pydantic validation (`routes.py`, `analysis_routes.py`).
- **Main Endpoints (`/api/v1`):**
  - `GET /health` — Checks API and database readiness.
  - `POST /incidents`, `GET /incidents` — Create and list disaster incidents.
  - `POST /assets/upload` — Securely saves multisource uploads with extension validation.
  - `POST /assets/{id}/analyze` — Runs CV detection, flood segmentation, georeferencing, and video annotation.
  - `POST /assets/{id}/georef-eval` — Evaluates positional error against the 10-metre MPE target.
  - `POST /incidents/{id}/roads/analyze` — Checks which roads intersect flood polygons or debris buffers.
  - `POST /incidents/{id}/agents/run` — Runs the 4-agent LangGraph workflow.
  - `POST /recommendations/{id}/verify` — Records human approval/rejection with verifier name and notes.
  - `GET /incidents/{id}/export/geojson` & `GET /incidents/{id}/export/csv` — Downloads reports.

### C. Computer Vision (`backend/app/cv/`)
- **Object Detection & Damage (`detector.py`):** Uses YOLOv8 (`ultralytics`) for object detection and evaluates structural damage cues (edge fragmentation + intensity variance) using PyTorch/OpenCV. Always reports its exact `inference_mode` (never disguises fallback behavior as real AI).
- **Flood Segmentation (`flood_segmenter.py`):** Uses spectral water-index + HSV color masking + OpenCV morphological cleanup to extract flood polygons and classify flood severity (`low`, `moderate`, `high`, `critical`).
- **Video Annotation (`video_annotator.py`):** Processes UAV video frames, overlays bounding boxes, damage tags, confidence scores, and a live telemetry HUD (`Frame | Detections | Flood %`), and saves an `.mp4` video.

### D. Geospatial & 10m MPE Evaluation (`backend/app/geo/`)
- **Georeferencing (`georeferencer.py`):** Fits an affine transformation from image pixel coordinates `(px, py)` to WGS84 `(lon, lat)` using Ground Control Points (`from_gcps`), or falls back to UAV center telemetry + GSD (`from_telemetry`).
- **Accuracy Evaluation:** Uses the Haversine formula to measure distance error in metres against validation checkpoints and checks `mean_positional_error_m <= 10.0`.
- **Road Accessibility (`road_analyzer.py`):** Uses Shapely to intersect road `LineString`s with flood polygons and 25m debris buffers around `major`/`destroyed` detections.

### E. Multi-Agent Orchestrator (`backend/app/agents/orchestrator.py`)
Built with **LangGraph (`StateGraph`)** passing a typed `DisasterAgentState`:
1. **Damage Assessment Agent:** Counts detections by damage level and computes a structural damage score.
2. **Flood & Terrain Agent:** Sums flooded area ($\text{m}^2$) and assigns flood severity.
3. **Logistics & Road Agent:** Identifies open supply corridors vs. flooded/blocked roads.
4. **Commander Priority & Explainability Agent:** Combines all three agent reports into a `1–100` priority score, calculates required emergency resources, and writes a clear explanation citing exact `evidence_ids`.

### F. Database (`backend/app/db/`)
- **Models (`models.py`):** `incidents`, `media_assets`, `detections`, `flood_segments`, `road_segments`, `georeference_evals`, `agent_runs`, `recommendations`.
- Supports **PostgreSQL + PostGIS (SRID 4326)** via `docker-compose.yml` for production GIS queries, and portable **SQLite** for local development and automated testing.

---

## 4. Verification Summary

- **Automated Backend Suite (`pytest`):** All **8** unit and integration tests pass (`test_phase1_api.py`, `test_phase2_cv.py`, `test_phase3_geo.py`, `test_phase4_agents.py`, `test_phase5_integration.py`).
- **Frontend Build (`npm run build`):** TypeScript check and Vite production bundle succeed cleanly.
- **Live Servers:** Backend on `http://localhost:8000` (`/docs` for interactive Swagger UI) and Frontend on `http://localhost:5173`.
