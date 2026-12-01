import axios from 'axios';

export const API_BASE = (import.meta.env.VITE_API_BASE_URL || '/api/v1').replace(/\/$/, '');

const api = axios.create({
  baseURL: API_BASE,
  timeout: 180_000,
});

export const exportGeojsonUrl = (incidentId: string) =>
  `${API_BASE}/incidents/${incidentId}/export/geojson`;

export const exportCsvUrl = (incidentId: string) =>
  `${API_BASE}/incidents/${incidentId}/export/csv`;

export const annotatedVideoUrl = (assetId: string) =>
  `${API_BASE}/assets/${assetId}/annotated-video`;

export interface Incident {
  id: string;
  name: string;
  disaster_type: string;
  created_at: string;
}

export interface MediaAsset {
  id: string;
  incident_id: string;
  asset_type: string;
  file_path: string;
  metadata_json: Record<string, unknown>;
  annotated_video_path: string | null;
  status: string;
  created_at: string;
}

export interface Recommendation {
  id: string;
  zone_name: string;
  priority_score: number;
  severity: string;
  resources_json: Record<string, unknown>;
  score_breakdown?: Record<string, number>;
  uncertainty?: { level?: string; mean_confidence?: number; reason?: string };
  rationale_text: string;
  evidence_ids: string[];
  verification_status: 'pending' | 'needs_human_review' | 'approved' | 'rejected';
  verified_by?: string | null;
  verifier_notes?: string | null;
}

export const getHealth = () => api.get('/health').then((r) => r.data);
export const listIncidents = () => api.get<Incident[]>('/incidents').then((r) => r.data);
export const createIncident = (name: string, disaster_type: string) =>
  api.post<Incident>('/incidents', { name, disaster_type }).then((r) => r.data);

export const listAssets = (incidentId: string) =>
  api.get<MediaAsset[]>(`/incidents/${incidentId}/assets`).then((r) => r.data);

export const uploadAsset = (
  incidentId: string,
  assetType: string,
  file: File,
  metadataJson: string
) => {
  const fd = new FormData();
  fd.append('incident_id', incidentId);
  fd.append('asset_type', assetType);
  fd.append('metadata_json', metadataJson);
  fd.append('file', file);
  return api.post<MediaAsset>('/assets/upload', fd).then((r) => r.data);
};

export const analyzeAsset = (assetId: string) =>
  api.post(`/assets/${assetId}/analyze`, {}).then((r) => r.data);

export const getIncidentGeojson = (incidentId: string) =>
  api.get(`/incidents/${incidentId}/geojson`).then((r) => r.data);

export const addRoad = (incidentId: string, name: string, coordinates: number[][]) =>
  api.post(`/incidents/${incidentId}/roads`, { name, coordinates }).then((r) => r.data);

export const analyzeRoads = (incidentId: string) =>
  api.post(`/incidents/${incidentId}/roads/analyze`).then((r) => r.data);

export const runAgents = (incidentId: string) =>
  api.post(`/incidents/${incidentId}/agents/run`).then((r) => r.data);

export const listRecommendations = (incidentId: string) =>
  api.get<Recommendation[]>(`/incidents/${incidentId}/recommendations`).then((r) => r.data);

export const verifyRecommendation = (
  recId: string,
  status: 'approved' | 'rejected',
  verified_by: string,
  verifier_notes: string
) =>
  api
    .post(`/recommendations/${recId}/verify`, { status, verified_by, verifier_notes })
    .then((r) => r.data);

export const replanRecommendation = (recId: string, reviewer_notes: string = '') =>
  api.post(`/recommendations/${recId}/replan`, { reviewer_notes }).then((r) => r.data);

export const uploadTelemetry = (assetId: string, file: File) => {
  const fd = new FormData();
  fd.append('file', file);
  return api.post(`/assets/${assetId}/telemetry`, fd).then((r) => r.data);
};

export const importLayer = (incidentId: string, layerType: string, file: File) => {
  const fd = new FormData();
  fd.append('layer_type', layerType);
  fd.append('file', file);
  return api.post(`/incidents/${incidentId}/layers/import`, fd).then((r) => r.data);
};

export const analyzeImpact = (incidentId: string) =>
  api.post(`/incidents/${incidentId}/impact/analyze`).then((r) => r.data);

export const planAllocations = (incidentId: string) =>
  api.post(`/incidents/${incidentId}/allocations/plan`).then((r) => r.data);

export const listAllocations = (incidentId: string) =>
  api.get(`/incidents/${incidentId}/allocations`).then((r) => r.data);

export const runChangeDetection = (before_asset_id: string, after_asset_id: string) =>
  api.post('/assets/change-detect', { before_asset_id, after_asset_id }).then((r) => r.data);
