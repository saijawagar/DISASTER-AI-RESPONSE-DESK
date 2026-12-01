import {
  type CSSProperties,
  type FormEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  useEffect,
  useRef,
  useState,
} from 'react';
import {
  Activity,
  CheckCircle2,
  Database,
  Download,
  FileVideo,
  Inbox,
  Layers,
  LoaderCircle,
  Map as MapIcon,
  Play,
  Plus,
  RefreshCw,
  ShieldAlert,
  Table,
  Upload,
  Video,
  X,
  XCircle,
} from 'lucide-react';
import {
  analyzeAsset,
  analyzeImpact,
  createIncident,
  getHealth,
  getIncidentGeojson,
  importLayer,
  Incident,
  listAllocations,
  listAssets,
  listIncidents,
  listRecommendations,
  MediaAsset,
  planAllocations,
  Recommendation,
  replanRecommendation,
  runAgents,
  runChangeDetection,
  uploadAsset,
  uploadTelemetry,
  verifyRecommendation,
} from './api/client';
import { DisasterMap } from './components/DisasterMap';

type CenterView = 'Map' | 'Video' | 'Detections';
type Tone = 'info' | 'success' | 'error';
type Notice = { msg: string; tone: Tone };

const ANALYZABLE = new Set(['drone_image', 'satellite', 'drone_video']);

const humanize = (value: string): string =>
  value.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());

function detailOf(err: unknown, fallback: string): string {
  const e = err as { response?: { data?: { detail?: unknown } }; message?: string };
  const detail = e?.response?.data?.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail.map((item) => (item as { msg?: string })?.msg || 'Invalid input').join(', ');
  }
  return e?.message || fallback;
}

export function App() {
  const [health, setHealth] = useState<{ status: string; dialect: string } | null>(null);
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [selectedId, setSelectedId] = useState<string>('');
  const [assets, setAssets] = useState<MediaAsset[]>([]);
  const [geojson, setGeojson] = useState<any>(null);
  const [recs, setRecs] = useState<Recommendation[]>([]);
  const [allocations, setAllocations] = useState<any[]>([]);
  const [pickedRecId, setPickedRecId] = useState<string>('');
  const [view, setView] = useState<CenterView>('Map');
  const [showDataModal, setShowDataModal] = useState(false);
  const [toast, setToast] = useState<Notice | null>(null);
  const [modalNotice, setModalNotice] = useState<Notice | null>(null);
  const [loadError, setLoadError] = useState('');
  const [loadingData, setLoadingData] = useState(false);
  const [busy, setBusy] = useState<Record<string, boolean>>({});
  const [pendingDecision, setPendingDecision] = useState<'approved' | 'rejected' | null>(null);

  // Incident form
  const [newIncName, setNewIncName] = useState('');
  const [newIncType, setNewIncType] = useState('flood');

  // Upload form (structured metadata -> JSON)
  const [assetType, setAssetType] = useState('drone_image');
  const [file, setFile] = useState<File | null>(null);
  const [metaLat, setMetaLat] = useState('13.0827');
  const [metaLon, setMetaLon] = useState('80.2707');
  const [metaAlt, setMetaAlt] = useState('120');
  const [metaGsd, setMetaGsd] = useState('0.35');

  // Layer form
  const [layerType, setLayerType] = useState('roads');
  const [layerFile, setLayerFile] = useState<File | null>(null);

  // Telemetry & Change Detection forms
  const [telAssetId, setTelAssetId] = useState('');
  const [telFile, setTelFile] = useState<File | null>(null);
  const [beforeAssetId, setBeforeAssetId] = useState('');
  const [afterAssetId, setAfterAssetId] = useState('');

  // Reviewer
  const [verifierName, setVerifierName] = useState('Commander');
  const [reviewerNotes, setReviewerNotes] = useState('');
  const [pendingSeek, setPendingSeek] = useState<number | null>(null);

  const dataSeq = useRef(0);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const modalRef = useRef<HTMLDivElement | null>(null);
  const firstFieldRef = useRef<HTMLInputElement | null>(null);

  const sel = recs.find((r) => r.id === pickedRecId) || recs[0] || null;
  const annotatedAsset = assets.find((a) => a.annotated_video_path) || null;
  const detectionFeatures: any[] = (geojson?.features || []).filter(
    (f: any) => f.properties?.layer === 'detection'
  );

  function notify(msg: string, tone: Tone = 'info') {
    setToast({ msg, tone });
  }

  async function refreshIncidents() {
    try {
      const list = await listIncidents();
      setIncidents(list);
      setSelectedId((prev) => prev || list[0]?.id || '');
    } catch (err) {
      setLoadError(detailOf(err, 'Could not load incidents'));
    }
  }

  async function refreshIncidentData(id: string) {
    const seq = ++dataSeq.current;
    setLoadingData(true);
    setLoadError('');
    try {
      const [a, g, r, al] = await Promise.all([
        listAssets(id),
        getIncidentGeojson(id),
        listRecommendations(id),
        listAllocations(id),
      ]);
      if (seq !== dataSeq.current) return; // stale response after an incident switch
      setAssets(a);
      setGeojson(g);
      setRecs(r);
      setAllocations(al);
      if (a.length && !telAssetId) setTelAssetId(a[0].id);
      setPickedRecId((prev) => (r.length && !r.some((x) => x.id === prev) ? r[0].id : prev || r[0]?.id || ''));
    } catch (err) {
      if (seq === dataSeq.current) setLoadError(detailOf(err, 'Could not load incident data'));
    } finally {
      if (seq === dataSeq.current) setLoadingData(false);
    }
  }

  useEffect(() => {
    getHealth()
      .then((h) => setHealth({ status: h.status, dialect: h.dialect }))
      .catch(() => setHealth({ status: 'offline', dialect: 'unavailable' }));
    void refreshIncidents();
  }, []);

  useEffect(() => {
    if (!selectedId) {
      dataSeq.current += 1;
      setAssets([]);
      setGeojson(null);
      setRecs([]);
      setPickedRecId('');
      setLoadingData(false);
      return;
    }
    void refreshIncidentData(selectedId);
  }, [selectedId]);

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(null), 6000);
    return () => window.clearTimeout(timer);
  }, [toast]);

  useEffect(() => {
    if (!showDataModal) return;
    firstFieldRef.current?.focus();
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') setShowDataModal(false);
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [showDataModal]);

  useEffect(() => {
    if (pendingSeek === null || view !== 'Video' || !videoRef.current) return;
    const video = videoRef.current;
    video.currentTime = pendingSeek;
    void video.play().catch(() => {});
    setPendingSeek(null);
  }, [pendingSeek, view, annotatedAsset]);

  function trapModalFocus(e: ReactKeyboardEvent<HTMLDivElement>) {
    if (e.key !== 'Tab' || !modalRef.current) return;
    const focusable = Array.from(
      modalRef.current.querySelectorAll<HTMLElement>('button, input, select, textarea, a[href]')
    ).filter((el) => !el.hasAttribute('disabled'));
    if (!focusable.length) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  }

  async function handleCreateIncident(e: FormEvent) {
    e.preventDefault();
    const name = newIncName.trim();
    if (name.length < 2) {
      setModalNotice({ msg: 'Incident name must be at least 2 characters.', tone: 'error' });
      return;
    }
    try {
      const inc = await createIncident(name, newIncType);
      setNewIncName('');
      await refreshIncidents();
      setSelectedId(inc.id);
      setModalNotice({ msg: `Created incident "${inc.name}". You can now upload data.`, tone: 'success' });
      notify(`Created incident "${inc.name}".`, 'success');
    } catch (err) {
      setModalNotice({ msg: detailOf(err, 'Could not create incident.'), tone: 'error' });
    }
  }

  async function handleUploadAsset(e: FormEvent) {
    e.preventDefault();
    if (!selectedId || !file) return;
    const numbers = [metaLat, metaLon, metaAlt, metaGsd].map(Number);
    if (numbers.some((n) => !Number.isFinite(n))) {
      setModalNotice({ msg: 'Metadata coordinates must be valid numbers.', tone: 'error' });
      return;
    }
    const metadataJson = JSON.stringify({
      lat: Number(metaLat),
      lon: Number(metaLon),
      altitude_agl_m: Number(metaAlt),
      gsd_meters: Number(metaGsd),
    });
    const key = 'upload';
    setBusy((b) => ({ ...b, [key]: true }));
    try {
      await uploadAsset(selectedId, assetType, file, metadataJson);
      setFile(null);
      await refreshIncidentData(selectedId);
      setModalNotice({ msg: `${humanize(assetType)} uploaded. Click Analyze to run AI detection.`, tone: 'success' });
      notify('Media asset uploaded.', 'success');
    } catch (err) {
      setModalNotice({ msg: detailOf(err, 'Upload failed.'), tone: 'error' });
    } finally {
      setBusy((b) => ({ ...b, [key]: false }));
    }
  }

  async function handleImportLayer(e: FormEvent) {
    e.preventDefault();
    if (!selectedId || !layerFile) return;
    setBusy((b) => ({ ...b, import: true }));
    try {
      const res = await importLayer(selectedId, layerType, layerFile);
      setLayerFile(null);
      await refreshIncidentData(selectedId);
      setModalNotice({
        msg: `Imported ${res.imported_count} ${humanize(res.layer_type)} feature(s).`,
        tone: 'success',
      });
      notify(`Imported ${res.imported_count} feature(s).`, 'success');
    } catch (err) {
      setModalNotice({ msg: detailOf(err, 'Layer import failed.'), tone: 'error' });
    } finally {
      setBusy((b) => ({ ...b, import: false }));
    }
  }

  async function handleUploadTelemetry(e: FormEvent) {
    e.preventDefault();
    if (!telAssetId || !telFile) return;
    setBusy((b) => ({ ...b, telemetry: true }));
    try {
      const res = await uploadTelemetry(telAssetId, telFile);
      setTelFile(null);
      await refreshIncidentData(selectedId);
      setModalNotice({ msg: `Parsed ${res.frames_parsed} ${String(res.format).toUpperCase()} telemetry frame(s).`, tone: 'success' });
    } catch (err) {
      setModalNotice({ msg: detailOf(err, 'Telemetry upload failed.'), tone: 'error' });
    } finally {
      setBusy((b) => ({ ...b, telemetry: false }));
    }
  }

  async function handleChangeDetect(e: FormEvent) {
    e.preventDefault();
    if (!beforeAssetId || !afterAssetId) return;
    setBusy((b) => ({ ...b, change: true }));
    try {
      const res = await runChangeDetection(beforeAssetId, afterAssetId);
      await refreshIncidentData(selectedId);
      setModalNotice({ msg: `Change detection (${res.alignment_method}): ${res.changes_saved} region(s) saved.`, tone: 'success' });
    } catch (err) {
      setModalNotice({ msg: detailOf(err, 'Change detection failed.'), tone: 'error' });
    } finally {
      setBusy((b) => ({ ...b, change: false }));
    }
  }

  async function handleAnalyze(assetId: string) {
    const key = `asset-${assetId}`;
    setBusy((b) => ({ ...b, [key]: true }));
    notify('Running AI detection, segmentation and georeferencing...', 'info');
    try {
      const res = await analyzeAsset(assetId);
      await refreshIncidentData(selectedId);
      const count = res.detections_saved ?? res.video_summary?.detections_saved ?? 0;
      notify(`Analysis complete (${res.georef_mode || 'video'}): ${count} detection(s).`, 'success');
    } catch (err) {
      notify(detailOf(err, 'Analysis failed.'), 'error');
    } finally {
      setBusy((b) => ({ ...b, [key]: false }));
    }
  }

  async function handleRunAgents() {
    if (!selectedId) return;
    setBusy((b) => ({ ...b, agents: true }));
    notify('Running impact analysis, routing and the 5-agent LangGraph workflow...', 'info');
    try {
      await analyzeImpact(selectedId).catch(() => undefined);
      const res = await runAgents(selectedId);
      await planAllocations(selectedId).catch(() => undefined);
      await refreshIncidentData(selectedId);
      if (res.recommendations?.length) setPickedRecId(res.recommendations[0].id);
      notify(`Generated ${res.recommendations?.length || 0} prioritized plan(s) via ${humanize(res.transport_mode || 'road_convoy')}.`, 'success');
    } catch (err) {
      notify(detailOf(err, 'Agent run failed.'), 'error');
    } finally {
      setBusy((b) => ({ ...b, agents: false }));
    }
  }

  async function handleVerify(decision: 'approved' | 'rejected') {
    if (!sel) return;
    if (pendingDecision !== decision) {
      setPendingDecision(decision);
      return;
    }
    if (verifierName.trim().length < 2) {
      notify('Enter a reviewer name of at least 2 characters.', 'error');
      return;
    }
    setBusy((b) => ({ ...b, verify: true }));
    try {
      await verifyRecommendation(
        sel.id,
        decision,
        verifierName.trim(),
        reviewerNotes || `Marked ${decision}`
      );
      await refreshIncidentData(selectedId);
      setPendingDecision(null);
      setReviewerNotes('');
      notify(`Recommendation ${decision} by ${verifierName.trim()}.`, 'success');
    } catch (err) {
      notify(detailOf(err, 'Verification failed.'), 'error');
    } finally {
      setBusy((b) => ({ ...b, verify: false }));
    }
  }

  async function handleReplan() {
    if (!sel) return;
    setBusy((b) => ({ ...b, replan: true }));
    try {
      const res = await replanRecommendation(sel.id, reviewerNotes);
      await refreshIncidentData(selectedId);
      if (res.recommendations?.length) setPickedRecId(res.recommendations[0].id);
      notify('Replanned using reviewer notes.', 'success');
    } catch (err) {
      notify(detailOf(err, 'Replan failed.'), 'error');
    } finally {
      setBusy((b) => ({ ...b, replan: false }));
    }
  }

  function jumpVideoTo(tsSeconds: number) {
    setView('Video');
    if (!annotatedAsset) {
      notify('No annotated UAV video is available for this incident yet.', 'error');
      return;
    }
    setPendingSeek(tsSeconds);
    notify(`Jumped annotated UAV video to ${tsSeconds.toFixed(2)}s.`, 'info');
  }

  const healthTone = health?.status === 'ok' ? 'online' : health?.status === 'degraded' ? 'degraded' : 'offline';

  return (
    <div className="desk-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon"><ShieldAlert size={21} /></div>
          <div>
            <h1>DisasterAI Response Desk</h1>
            <span>Georeferenced agentic command · PromptWars × TechSpark</span>
          </div>
        </div>

        <div className="toolbar">
          <div className={`status-chip ${healthTone}`} title={`API: ${health?.status || 'connecting'} · DB: ${health?.dialect || 'unknown'}`}>
            <span className="pulse-dot" />
            <span>{health?.status || 'connecting'} · {health?.dialect || 'db'}</span>
          </div>

          <select
            className="inc-select"
            value={selectedId}
            onChange={(e) => setSelectedId(e.target.value)}
            aria-label="Select incident"
          >
            {incidents.length === 0 && <option value="">No incidents yet</option>}
            {incidents.map((i) => (
              <option key={i.id} value={i.id}>{i.name} ({humanize(i.disaster_type)})</option>
            ))}
          </select>

          <button className="btn secondary" onClick={() => setShowDataModal(true)}>
            <Plus size={15} /> Incident & Data
          </button>
          <button
            className={`btn primary ${busy.agents ? 'spinning' : ''}`}
            onClick={() => void handleRunAgents()}
            disabled={!selectedId || busy.agents}
          >
            {busy.agents ? <LoaderCircle size={15} /> : <Play size={15} />} Run AI Agents
          </button>
          {selectedId && (
            <>
              <a className="btn ghost" href={`/api/v1/incidents/${selectedId}/export/geojson`} download>
                <Download size={14} /> GeoJSON
              </a>
              <a className="btn ghost" href={`/api/v1/incidents/${selectedId}/export/csv`} download>
                <Download size={14} /> CSV
              </a>
            </>
          )}
        </div>
      </header>

      {toast && (
        <div className="toast-layer">
          <div className={`toast ${toast.tone}`} role={toast.tone === 'error' ? 'alert' : 'status'}>
            {toast.tone === 'error' ? <XCircle size={16} /> : <CheckCircle2 size={16} />}
            <span>{toast.msg}</span>
            <button className="icon-btn" aria-label="Dismiss message" onClick={() => setToast(null)}>
              <X size={14} />
            </button>
          </div>
        </div>
      )}

      <main className="desk-grid">
        {/* Priority zones & assets */}
        <aside className="pane left-pane" aria-label="Priority zones and assets">
          <div className="pane-head">
            <h2>Priority zones</h2>
            <span className="count-badge">{recs.length}</span>
          </div>

          {loadError && <div className="error-box" role="alert">{loadError}</div>}

          {loadingData && !recs.length ? (
            <div aria-label="Loading recommendations">
              <div className="skeleton card" /><div className="skeleton card" /><div className="skeleton card" />
            </div>
          ) : recs.length === 0 ? (
            <div className="empty-box">
              <Inbox size={22} />
              <strong>No agent recommendations yet.</strong>
              <small>Open <b>Incident & Data</b> to upload imagery and GIS layers, then click <b>Run AI Agents</b>.</small>
            </div>
          ) : (
            <div className="zone-list">
              {recs.map((r) => {
                const active = sel?.id === r.id;
                return (
                  <button
                    key={r.id}
                    className={`zone-row ${active ? 'active' : ''}`}
                    onClick={() => { setPickedRecId(r.id); setPendingDecision(null); }}
                    aria-pressed={active}
                  >
                    <div className="zone-row-top">
                      <strong>{r.zone_name}</strong>
                      <span className={`sev-pill ${r.severity}`}>{r.priority_score}</span>
                    </div>
                    <div className="zone-row-meta">
                      <span>{humanize(r.severity)}</span><span>·</span>
                      <span>{humanize(r.verification_status)}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          <p className="section-label">Incident assets</p>
          <div className="pane-head">
            <h2>Assets ({assets.length})</h2>
          </div>
          {assets.length === 0 ? (
            <div className="empty-box"><Database size={20} /><small>No imagery or layers uploaded.</small></div>
          ) : (
            <div className="asset-mini-list">
              {assets.map((a) => {
                const name = String(a.metadata_json?.original_filename || humanize(a.asset_type));
                const canAnalyze = ANALYZABLE.has(a.asset_type);
                const assetBusy = busy[`asset-${a.id}`];
                return (
                  <div key={a.id} className="asset-mini">
                    <div className="asset-info">
                      <strong title={name}>{name}</strong>
                      <small>{humanize(a.asset_type)} · {humanize(a.status)} · {new Date(a.created_at).toLocaleDateString()}</small>
                    </div>
                    {canAnalyze && (
                      <button
                        className={`btn mini ${assetBusy ? 'spinning' : ''}`}
                        onClick={() => void handleAnalyze(a.id)}
                        disabled={assetBusy}
                        aria-label={`Analyze ${name}`}
                      >
                        {assetBusy ? <LoaderCircle size={13} /> : <Play size={12} />} Analyze
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </aside>

        {/* Map / video / detections */}
        <section className="pane center-pane" aria-label="Incident evidence">
          <div className="center-tabs" role="tablist" aria-label="Evidence views">
            {(['Map', 'Video', 'Detections'] as CenterView[]).map((tab) => (
              <button
                key={tab}
                className={`tab ${view === tab ? 'on' : ''}`}
                role="tab"
                aria-selected={view === tab}
                aria-controls={`panel-${tab.toLowerCase()}`}
                onClick={() => setView(tab)}
              >
                {tab === 'Map' ? <MapIcon size={15} /> : tab === 'Video' ? <Video size={15} /> : <Table size={15} />}
                {tab}{tab === 'Detections' ? ` (${detectionFeatures.length})` : ''}
              </button>
            ))}
          </div>

          <div id={`panel-${view.toLowerCase()}`} role="tabpanel" aria-label={`${view} view`}>
            {view === 'Map' && (
              <div className="map-wrap">
                <DisasterMap geojson={geojson} onSelectVideoTimestamp={jumpVideoTo} />
                <div className="map-legend" aria-label="Map legend">
                  <span className="legend-chip"><i className="dot red" />Major / destroyed</span>
                  <span className="legend-chip"><i className="dot amber" />Minor damage</span>
                  <span className="legend-chip"><i className="dot green" />No damage / open road</span>
                  <span className="legend-chip"><i className="dot blue" />Flood</span>
                  <span className="legend-chip"><i className="dot teal" />Normal facility</span>
                  <span className="legend-chip"><i className="dot violet" />Impacted facility</span>
                  <span className="legend-chip"><i className="dot line red" />Blocked road</span>
                  <span className="legend-chip"><i className="dot line green" />Supply route</span>
                </div>
              </div>
            )}

            {view === 'Video' && (
              <div className="video-wrap">
                {annotatedAsset ? (
                  <video ref={videoRef} controls src={`/api/v1/assets/${annotatedAsset.id}/annotated-video`} />
                ) : (
                  <div className="empty-box">
                    <FileVideo size={24} />
                    <strong>No annotated UAV video yet.</strong>
                    <small>Upload a <code>drone_video</code> asset and click Analyze to generate one.</small>
                  </div>
                )}
              </div>
            )}

            {view === 'Detections' && (
              <div className="table-scroll" tabIndex={0} aria-label="Detection results, scrollable table">
                <table className="det-table">
                  <caption className="sr-only">Detections for the selected incident</caption>
                  <thead>
                    <tr>
                      <th scope="col">Class</th>
                      <th scope="col">Damage</th>
                      <th scope="col">Conf</th>
                      <th scope="col">Lat / Lon</th>
                      <th scope="col">Georef</th>
                      <th scope="col">Frame / Time</th>
                    </tr>
                  </thead>
                  <tbody>
                    {detectionFeatures.length === 0 && (
                      <tr><td colSpan={6}><div className="empty-box"><Inbox size={20} /><small>No detections found for this incident.</small></div></td></tr>
                    )}
                    {detectionFeatures.map((f: any) => {
                      const p = f.properties || {};
                      const hasTs = typeof p.video_timestamp_s === 'number';
                      return (
                        <tr key={p.id}>
                          <td><strong>{p.object_class || p.label}</strong></td>
                          <td><span className={`sev-pill ${p.damage_level}`}>{humanize(String(p.damage_level || 'none'))}</span></td>
                          <td>{Number(p.confidence || 0).toFixed(2)}</td>
                          <td className="mono">{Number(p.latitude).toFixed(5)}, {Number(p.longitude).toFixed(5)}</td>
                          <td>{humanize(String(p.georef_method || 'n/a'))}</td>
                          <td>
                            {hasTs ? (
                              <button
                                className="btn mini"
                                onClick={() => jumpVideoTo(p.video_timestamp_s)}
                                disabled={!annotatedAsset}
                                title={annotatedAsset ? 'Jump to video timestamp' : 'No annotated video available'}
                              >
                                F{p.frame_number} ({Number(p.video_timestamp_s).toFixed(1)}s)
                              </button>
                            ) : <span>—</span>}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>

        {/* Response inspector */}
        <aside className="pane right-pane" aria-label="Response inspector">
          {loadingData && !sel ? (
            <div aria-label="Loading response plan"><div className="skeleton card" /><div className="skeleton line" /><div className="skeleton line" /><div className="skeleton card" /></div>
          ) : !sel ? (
            <div className="empty-box">
              <ShieldAlert size={24} />
              <strong>Select a priority zone.</strong>
              <small>Inspect the AI plan, score basis and dispatch approval here.</small>
            </div>
          ) : (
            <>
              <div className="insp-head">
                <div>
                  <span className="eyebrow">Response inspector</span>
                  <h2>{sel.zone_name}</h2>
                </div>
                <div
                  className="score-orb"
                  style={{ '--pct': sel.priority_score } as CSSProperties}
                  aria-label={`Priority score ${sel.priority_score} out of 100`}
                >
                  <span>{sel.priority_score}</span>
                  <small>score</small>
                </div>
              </div>

              <div className="pane-head">
                <span className={`sev-pill ${sel.severity}`}>{humanize(sel.severity)} severity</span>
                <span className={`sev-pill ${sel.verification_status}`}>{humanize(sel.verification_status)}</span>
              </div>

              <p className="rationale">{sel.rationale_text}</p>

              <div className="insp-section">
                <div className="sec-title">Resources & transport</div>
                <div className="kv-row">
                  <span>Transport mode</span>
                  <strong>{humanize(String(sel.resources_json?.transport_mode || 'road_convoy'))}</strong>
                </div>
                {Object.entries(sel.resources_json || {})
                  .filter(([k, v]) => typeof v === 'number' && v > 0 && k !== 'priority_score')
                  .map(([k, v]) => (
                    <div key={k} className="kv-row"><span>{humanize(k)}</span><strong>{String(v)}</strong></div>
                  ))}
              </div>

              {allocations.length > 0 && (
                <div className="insp-section">
                  <div className="sec-title">Routed allocations & shortfalls</div>
                  {allocations.map((al) => (
                    <div key={al.id} className="kv-row">
                      <span>{al.resource_type.replace(/_/g, ' ')} ({al.source_name})</span>
                      <strong>
                        {al.allocated_qty}/{al.requested_qty} · {al.status === 'routed' ? `${al.travel_time_min}m` : al.status}
                      </strong>
                    </div>
                  ))}
                </div>
              )}

              {sel.score_breakdown && (
                <div className="insp-section">
                  <div className="sec-title">Basis for the score</div>
                  {Object.entries(sel.score_breakdown).map(([k, v]) => (
                    <div key={k} className="kv-row"><span>{humanize(k)}</span><strong>{String(v)}</strong></div>
                  ))}
                  <div className="meta-note">
                    Evidence: {sel.evidence_ids?.length ? sel.evidence_ids.join(', ') : 'None'} ·
                    Uncertainty: <b>{humanize(sel.uncertainty?.level || 'n/a')}</b>
                  </div>
                </div>
              )}

              <div className="verify-box">
                <label htmlFor="reviewer-name">Reviewing officer</label>
                <input
                  id="reviewer-name"
                  value={verifierName}
                  onChange={(e) => setVerifierName(e.target.value)}
                  placeholder="Officer name"
                />
                <label htmlFor="reviewer-notes">Reviewer notes</label>
                <input
                  id="reviewer-notes"
                  value={reviewerNotes}
                  onChange={(e) => setReviewerNotes(e.target.value)}
                  placeholder="Optional notes or replan instructions"
                />
                {pendingDecision && (
                  <div className="confirm-hint" role="status">
                    Click {pendingDecision === 'approved' ? 'Confirm approval' : 'Confirm rejection'} again to finalise this decision.
                  </div>
                )}
                <div className="verify-actions">
                  <button
                    className="btn approve"
                    onClick={() => void handleVerify('approved')}
                    disabled={busy.verify || sel.verification_status === 'approved'}
                  >
                    <CheckCircle2 size={15} />
                    {pendingDecision === 'approved' ? 'Confirm approval' : 'Approve dispatch'}
                  </button>
                  <button
                    className="btn reject"
                    onClick={() => void handleVerify('rejected')}
                    disabled={busy.verify}
                  >
                    <XCircle size={15} />
                    {pendingDecision === 'rejected' ? 'Confirm rejection' : 'Reject'}
                  </button>
                </div>
                {sel.verification_status === 'rejected' && (
                  <button
                    className="btn secondary full"
                    onClick={() => void handleReplan()}
                    disabled={busy.replan}
                  >
                    <RefreshCw size={14} className={busy.replan ? 'spinning' : ''} /> Replan with reviewer notes
                  </button>
                )}
                <div className="verify-status">
                  Status: <strong>{humanize(sel.verification_status)}</strong>
                  {sel.verified_by ? ` by ${sel.verified_by}` : ''}
                </div>
              </div>
            </>
          )}
        </aside>
      </main>

      {showDataModal && (
        <div
          className="modal-backdrop"
          onMouseDown={(e) => { if (e.target === e.currentTarget) setShowDataModal(false); }}
        >
          <div
            ref={modalRef}
            className="modal-card"
            role="dialog"
            aria-modal="true"
            aria-labelledby="data-modal-title"
            onKeyDown={trapModalFocus}
          >
            <div className="modal-head">
              <div>
                <h3 id="data-modal-title">Incident & Multisource Data</h3>
                <p>Create an incident, attach imagery/video, then import GIS layers for analysis.</p>
              </div>
              <button className="icon-btn" aria-label="Close dialog" onClick={() => setShowDataModal(false)}>
                <X size={18} />
              </button>
            </div>

            {modalNotice && (
              <div
                className={`toast ${modalNotice.tone} modal-notice`}
                role={modalNotice.tone === 'error' ? 'alert' : 'status'}
              >
                {modalNotice.tone === 'error' ? <XCircle size={16} /> : <CheckCircle2 size={16} />}
                <span>{modalNotice.msg}</span>
                <button className="icon-btn" aria-label="Dismiss message" onClick={() => setModalNotice(null)}><X size={14} /></button>
              </div>
            )}

            <div className="modal-grid">
              <form onSubmit={(e) => void handleCreateIncident(e)} className="modal-form">
                <h4><span className="step">1</span> Create incident</h4>
                <label htmlFor="incident-name">Incident name</label>
                <input
                  id="incident-name"
                  ref={firstFieldRef}
                  value={newIncName}
                  onChange={(e) => setNewIncName(e.target.value)}
                  placeholder="e.g. Coastal Flood — Sector 4"
                  required
                />
                <label htmlFor="incident-type">Disaster type</label>
                <select id="incident-type" value={newIncType} onChange={(e) => setNewIncType(e.target.value)}>
                  <option value="flood">Flood</option>
                  <option value="cyclone">Cyclone</option>
                  <option value="earthquake">Earthquake</option>
                  <option value="landslide">Landslide</option>
                  <option value="fire">Fire</option>
                  <option value="multi_hazard">Multi-hazard</option>
                </select>
                <button type="submit" className="btn primary">Create incident</button>
              </form>

              <form onSubmit={(e) => void handleUploadAsset(e)} className="modal-form">
                <h4><span className="step">2</span> Upload imagery / video</h4>
                <label htmlFor="asset-type">Asset type</label>
                <select id="asset-type" value={assetType} onChange={(e) => setAssetType(e.target.value)}>
                  <option value="drone_image">Drone image</option>
                  <option value="satellite">Satellite imagery</option>
                  <option value="drone_video">UAV drone video</option>
                </select>
                <label htmlFor="asset-file">File</label>
                <input
                  id="asset-file"
                  type="file"
                  accept={assetType === 'drone_video' ? 'video/mp4,video/quicktime,video/x-msvideo,video/x-matroska' : 'image/png,image/jpeg,image/tiff'}
                  onChange={(e) => setFile(e.target.files?.[0] || null)}
                  required
                />
                <p className="form-help">Georeferencing metadata (WGS84 degrees, metres above ground, ground sampling distance).</p>
                <div className="field-row">
                  <input aria-label="Latitude" type="number" step="any" value={metaLat} onChange={(e) => setMetaLat(e.target.value)} />
                  <input aria-label="Longitude" type="number" step="any" value={metaLon} onChange={(e) => setMetaLon(e.target.value)} />
                  <input aria-label="Altitude in metres" type="number" step="any" value={metaAlt} onChange={(e) => setMetaAlt(e.target.value)} />
                  <input aria-label="Ground sampling distance in metres" type="number" step="any" value={metaGsd} onChange={(e) => setMetaGsd(e.target.value)} />
                </div>
                <button type="submit" className="btn primary" disabled={!selectedId || busy.upload}>
                  {busy.upload ? <LoaderCircle size={14} className="spinning" /> : <Upload size={14} />} Upload media
                </button>
              </form>

              <form onSubmit={(e) => void handleImportLayer(e)} className="modal-form">
                <h4><span className="step">3</span> Import GIS / inventory</h4>
                <label htmlFor="layer-type">Layer type</label>
                <select id="layer-type" value={layerType} onChange={(e) => setLayerType(e.target.value)}>
                  <option value="roads">Roads (GeoJSON)</option>
                  <option value="hospitals">Hospitals (GeoJSON/CSV)</option>
                  <option value="shelters">Shelters (GeoJSON/CSV)</option>
                  <option value="critical_facilities">Critical facilities</option>
                  <option value="population">Population zones</option>
                  <option value="inventory">Inventory (CSV)</option>
                </select>
                <label htmlFor="layer-file">Layer file</label>
                <input
                  id="layer-file"
                  type="file"
                  accept=".geojson,.json,.csv"
                  onChange={(e) => setLayerFile(e.target.files?.[0] || null)}
                  required
                />
                <p className="form-help">Roads must be a GeoJSON FeatureCollection of LineStrings. Inventory must be CSV.</p>
                <button type="submit" className="btn primary" disabled={!selectedId || busy.import}>
                  {busy.import ? <LoaderCircle size={14} className="spinning" /> : <Layers size={14} />} Import layer
                </button>
              </form>

              <form onSubmit={(e) => void handleUploadTelemetry(e)} className="modal-form">
                <h4><span className="step">4</span> Attach NavIC NMEA / CSV / SRT telemetry</h4>
                <select aria-label="Target asset for telemetry" value={telAssetId} onChange={(e) => setTelAssetId(e.target.value)}>
                  <option value="">Select asset</option>
                  {assets.map((a) => (
                    <option key={a.id} value={a.id}>{humanize(a.asset_type)} ({a.id.slice(0, 8)})</option>
                  ))}
                </select>
                <input type="file" accept=".csv,.srt,.nmea,.txt" onChange={(e) => setTelFile(e.target.files?.[0] || null)} required />
                <button type="submit" className="btn primary" disabled={!telAssetId || busy.telemetry}>
                  Attach telemetry
                </button>
              </form>

              <form onSubmit={(e) => void handleChangeDetect(e)} className="modal-form">
                <h4><span className="step">5</span> Before / After change detection</h4>
                <select aria-label="Before asset" value={beforeAssetId} onChange={(e) => setBeforeAssetId(e.target.value)}>
                  <option value="">Before image asset</option>
                  {assets.map((a) => (
                    <option key={a.id} value={a.id}>{humanize(a.asset_type)} ({a.id.slice(0, 8)})</option>
                  ))}
                </select>
                <select aria-label="After asset" value={afterAssetId} onChange={(e) => setAfterAssetId(e.target.value)}>
                  <option value="">After image asset</option>
                  {assets.map((a) => (
                    <option key={a.id} value={a.id}>{humanize(a.asset_type)} ({a.id.slice(0, 8)})</option>
                  ))}
                </select>
                <button type="submit" className="btn primary" disabled={!beforeAssetId || !afterAssetId || busy.change}>
                  Compare &amp; align
                </button>
              </form>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
