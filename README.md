# Agentic AI-Powered Disaster Assessment & Emergency Response System

**Competition:** PromptWars × TechSpark

An integrated, modular platform that analyzes satellite imagery, UAV/drone imagery and video, and GIS layers to detect disaster impact, segment flooded areas, evaluate georeferencing accuracy against a 10-metre Mean Positional Error (MPE) target, coordinate 5 specialized LangGraph AI agents, and support human-in-the-loop emergency response decisions.

---

## 1. Architecture & Modules

- **Georeferencing (`backend/app/geo/georeferencer.py`, `telemetry.py`):**
  - 3D camera ray-ground intersection (`CameraRayGeoreferencer`) with distortion undistortion (`cv2.undistortPoints`), flat-plane or optional DEM terrain refinement, ENU-to-WGS84 conversion, and horizon ray rejection (`RayMissesGroundError`).
  - CSV and DJI SRT per-frame telemetry parsing with timestamp interpolation.
  - GCP affine method (`AffineGeoreferencer.from_gcps`) and GSD fallback (`telemetry_gsd_fallback`), with `georef_method` stored on every detection/flood record and independent checkpoint evaluation (mean, median, max, RMSE, sample count vs. 10 m target).
- **Computer Vision, Tracking & Edge (`backend/app/cv/`, `backend/scripts/`):**
  - `detector.py` & `flood_segmenter.py`: Supports custom VisDrone/FloodNet/xBD weights while explicitly labelling heuristic fallbacks (`pretrained_coco_plus_heuristic_fallback`, `spectral_hsv_heuristic_fallback`).
  - `change_detector.py`: Before/after image alignment (ORB + RANSAC homography with ECC affine fallback) and change detection.
  - `tracker.py` & `video_annotator.py`: IoU multi-frame object tracking (`IOUTracker`) to prevent duplicate video counts, generating annotated `.mp4` UAV video with persistent `ID#<track_id>` labels.
  - Training & licence scripts: `datasets_info.py`, `train_visdrone_yolo.py`, `train_floodnet_seg.py`, `train_xbd_damage.py`.
  - ONNX & Jetson TensorRT script: `export_and_benchmark.py`.
- **Geospatial Layers, Routing & Allocation (`backend/app/geo/`):**
  - `layer_importer.py`: GeoJSON/CSV imports for roads, population, hospitals, shelters, critical facilities, and resource inventory.
  - `impact_analyzer.py`: Evaluates affected facilities and impacted population.
  - `router.py`: `NetworkX` road-graph routing excluding `blocked`/`flooded` roads, penalizing `partially_blocked` roads (`2.5×`), and reporting unreachable zones.
  - `allocator.py`: Priority-ordered inventory-constrained allocation reporting shortfalls, source depots, destinations, routes, and travel estimates.
- **5-Agent Conditional LangGraph (`backend/app/agents/orchestrator.py`):**
  - Separate agents: `image_interpretation_agent`, `damage_analysis_agent`, `spatial_reasoning_agent`, `prioritisation_agent`, `emergency_response_planning_agent`.
  - Conditional edges: low confidence → `human_review_gate`; unreachable zones → `alternate_access_replan` (boat/air); rejected recommendations → `POST /api/v1/recommendations/{id}/replan` using `verifier_notes`.
  - Deterministic math + optional `ChatOpenAI` rationale enrichment with `deterministic_offline_fallback`.
- **Frontend (`frontend/`):** React 18 + TypeScript + Vite + Leaflet (`DisasterMap.tsx`, `App.tsx`) rendering detections, flood polygons, facilities, roads, and supply routes, linked to the annotated UAV video player so clicking a detection jumps to its timestamp.

---

## 2. Running Locally & Tests

```bash
# Backend tests (25 tests)
cd backend
.venv/bin/pytest -v

# Start Backend (port 8000)
.venv/bin/uvicorn app.main:app --reload --port 8000

# Build & Start Frontend (port 5173)
cd ../frontend
npm install
npm run build
npm run dev
```

### Measured Local Benchmark (`export_and_benchmark.py`)
- **Hardware:** `x86_64 / 12 CPU cores / PyTorch 2.15.0+cpu` *(NOT measured on NVIDIA Jetson)*
- **CompactUNet (`[1, 3, 256, 256]`, 15 iters):** `43.82 ms` mean latency (`45.48 ms` p95), `22.82 FPS`, `552.98 MB` RSS memory.
- **Jetson TensorRT Path:** `trtexec --onnx=floodnet_unet.onnx --saveEngine=floodnet_unet.engine --fp16 --workspace=1024`.

---

## 3. Known Limitations & Remaining Gaps
- **Dataset Weights:** VisDrone, FloodNet, and xBD datasets are not included in the repository (`< 10 MB` rule); until trained weights are supplied via `.env`, CV modules run in their explicitly labelled pretrained/heuristic fallback modes.
- **Jetson Hardware:** TensorRT engine conversion is provided as a script command; Jetson-specific FPS/latency numbers are not claimed because they were not measured on Jetson hardware.
- **Optional SAR / Hyperspectral:** Not implemented in this release.
