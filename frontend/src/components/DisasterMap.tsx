import { useEffect, useRef } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';

interface GeoJSONFeatureCollection {
  type: 'FeatureCollection';
  features: Array<{
    type: 'Feature';
    geometry: { type: string; coordinates: unknown };
    properties: Record<string, unknown>;
  }>;
}

interface Props {
  geojson: GeoJSONFeatureCollection | null;
  onSelectVideoTimestamp?: (tsSeconds: number) => void;
}

const COLORS = {
  severe: '#f87171',
  minor: '#fbbf24',
  clear: '#34d399',
  flood: '#38bdf8',
  floodedRoad: '#60a5fa',
  roadOpen: '#34d399',
  roadBlocked: '#f87171',
  facility: '#2dd4bf',
  facilityImpacted: '#a78bfa',
  route: '#34d399',
};

const POPUP_FIELDS = [
  'layer', 'name', 'object_class', 'damage_level', 'severity', 'status',
  'confidence', 'area_sqm', 'road_type', 'resource_type', 'priority_score',
  'allocated_qty', 'travel_time_min',
];

function humanize(key: string): string {
  return key.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

/** Build popup DOM nodes with textContent — imported GIS names are untrusted. */
function popupContent(props: Record<string, unknown>): HTMLElement {
  const root = document.createElement('div');
  const title = document.createElement('div');
  title.className = 'popup-title';
  title.textContent = humanize(String(props.name || props.object_class || props.layer || 'Feature'));
  root.appendChild(title);

  for (const key of POPUP_FIELDS) {
    const value = props[key];
    if (value === undefined || value === null || value === '') continue;
    if (typeof value === 'object' || typeof value === 'boolean') continue;
    const row = document.createElement('div');
    row.className = 'popup-row';
    const label = document.createElement('strong');
    label.textContent = `${humanize(key)}: `;
    row.appendChild(label);
    row.appendChild(document.createTextNode(String(value)));
    root.appendChild(row);
  }
  return root;
}

/** Leaflet tooltips accept HTML strings; build a safe DOM node instead. */
function tooltipLabel(text: string): HTMLElement {
  const el = document.createElement('span');
  el.textContent = text;
  return el;
}

type MapFeature = { properties?: Record<string, unknown> };

function detectionColor(feature: MapFeature | undefined): string {
  const damage = String(feature?.properties?.damage_level || 'none');
  if (damage === 'destroyed' || damage === 'major') return COLORS.severe;
  if (damage === 'minor' || damage === 'moderate') return COLORS.minor;
  return COLORS.clear;
}

function facilityColor(feature: MapFeature | undefined): string {
  return String(feature?.properties?.status || 'normal') === 'normal'
    ? COLORS.facility
    : COLORS.facilityImpacted;
}

function roadColor(feature: MapFeature | undefined): string {
  const status = String(feature?.properties?.status || 'open');
  if (status === 'blocked') return COLORS.roadBlocked;
  if (status === 'flooded') return COLORS.floodedRoad;
  if (status === 'partially_blocked') return COLORS.minor;
  return COLORS.roadOpen;
}

export function DisasterMap({ geojson, onSelectVideoTimestamp }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerRef = useRef<L.LayerGroup | null>(null);
  const lastFitKeyRef = useRef<string>('');
  const callbackRef = useRef(onSelectVideoTimestamp);
  callbackRef.current = onSelectVideoTimestamp;
  const featureCount = geojson?.features.length ?? 0;

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const el = containerRef.current;
    const map = L.map(el, { zoomControl: true }).setView([13.0827, 80.2707], 13);
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 19,
    }).addTo(map);
    const group = L.layerGroup().addTo(map);
    mapRef.current = map;
    layerRef.current = group;

    const ro = new ResizeObserver(() => {
      map.invalidateSize();
    });
    ro.observe(el);
    const rafId = requestAnimationFrame(() => map.invalidateSize());

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      map.remove();
      mapRef.current = null;
      layerRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    const group = layerRef.current;
    if (!map || !group) return;
    group.clearLayers();

    if (!geojson?.features.length) {
      // Don't leave the map framing a previous incident with stale features.
      lastFitKeyRef.current = '';
      map.setView([13.0827, 80.2707], 13);
      return;
    }

    const geoLayer = L.geoJSON(geojson as GeoJSON.GeoJsonObject, {
      pointToLayer: (feature, latlng) => {
        const layerName = String(feature.properties?.layer || 'detection');
        const color = layerName === 'facility' ? facilityColor(feature) : detectionColor(feature);
        const radius = layerName === 'facility' ? 8 : 7;
        return L.circleMarker(latlng, {
          radius, color, fillColor: color, fillOpacity: 0.85, weight: 2,
        });
      },
      style: (feature) => {
        const layer = String(feature?.properties?.layer || 'detection');
        if (layer === 'facility') {
          const color = facilityColor(feature);
          return { color, fillColor: color, fillOpacity: 0.85, weight: 2, radius: 8 };
        }
        if (layer === 'detection') {
          const color = detectionColor(feature);
          return { color, fillColor: color, fillOpacity: 0.85, weight: 2, radius: 7 };
        }
        if (layer === 'flood_segment') {
          return { color: COLORS.flood, fillColor: COLORS.flood, fillOpacity: 0.3, weight: 2 };
        }
        if (layer === 'allocation_route') {
          return { color: COLORS.route, weight: 4, dashArray: '8 6', opacity: 0.95 };
        }
        if (layer === 'road') {
          return { color: roadColor(feature), weight: 4, opacity: 0.9 };
        }
        return { color: '#a5b4fc', weight: 2 };
      },
      onEachFeature: (feature, layer) => {
        const props = feature.properties || {};
        layer.bindPopup(popupContent(props));

        // Permanent labels make sparse incidents (e.g. one hospital) readable.
        const layerName = String(props.layer || 'detection');
        if ((layerName === 'facility' || layerName === 'detection') && featureCount <= 12) {
          const label = String(props.name || props.object_class || layerName);
          layer.bindTooltip(tooltipLabel(label), {
            permanent: true,
            direction: 'top',
            offset: [0, -6],
            className: 'map-label',
          });
        }

        if (layerName === 'detection' && typeof props.video_timestamp_s === 'number') {
          layer.on('click', () => callbackRef.current?.(Number(props.video_timestamp_s)));
        }
      },
    }).addTo(group);

    // Re-frame when the underlying geometry changes — not on every refresh.
    const fitKey = geojson.features
      .map((f) => `${String(f.properties?.id ?? '')}:${JSON.stringify(f.geometry?.coordinates ?? null)}`)
      .join('|');
    if (fitKey !== lastFitKeyRef.current) {
      lastFitKeyRef.current = fitKey;
      const bounds = geoLayer.getBounds();
      if (bounds.isValid()) {
        // A single point should not zoom so far in that the basemap looks blank.
        const maxZoom = featureCount <= 2 ? 14 : 16;
        map.fitBounds(bounds, { padding: [40, 40], maxZoom });
      }
    }
  }, [geojson]);

  return (
    <div className="map-stage">
      <div ref={containerRef} className="map-box" role="application" aria-label="Incident GIS map" />
      {featureCount === 0 && (
        <div className="map-empty" role="status">
          <strong>Map ready</strong>
          <span>Upload imagery or import GIS layers to see georeferenced detections, roads, flood zones and facilities.</span>
        </div>
      )}
    </div>
  );
}
