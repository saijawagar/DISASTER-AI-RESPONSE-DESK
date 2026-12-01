import csv
import io
import math
import re
from dataclasses import dataclass


@dataclass
class TelemetryFrame:
    timestamp_s: float
    lat: float
    lon: float
    altitude_agl_m: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    constellation: str = "NavIC"
    hdop: float | None = None
    satellites_used: int | None = None


def _parse_srt_time(ts: str) -> float:
    """Convert 'HH:MM:SS,mmm' or 'HH:MM:SS.mmm' to seconds."""
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid SRT timestamp: {ts}")
    h, m, s = float(parts[0]), float(parts[1]), float(parts[2])
    return h * 3600.0 + m * 60.0 + s


def _interp_angle_deg(a0: float, a1: float, alpha: float) -> float:
    """Shortest-arc linear interpolation for angles in degrees."""
    diff = ((a1 - a0 + 180.0) % 360.0) - 180.0
    return (a0 + alpha * diff) % 360.0


def parse_telemetry_csv(content: str) -> list[TelemetryFrame]:
    """
    Parse per-frame UAV telemetry CSV.
    Accepted column aliases:
      timestamp: timestamp_s, timestamp, time_s, time
      lat: lat, latitude
      lon: lon, lng, longitude
      altitude_agl_m: altitude_agl_m, altitude_agl, rel_alt, alt_agl, altitude
      yaw_deg: yaw_deg, yaw, gb_yaw
      pitch_deg: pitch_deg, pitch, gb_pitch
      roll_deg: roll_deg, roll, gb_roll
    """
    reader = csv.DictReader(io.StringIO(content.strip()))
    if not reader.fieldnames:
        raise ValueError("Telemetry CSV has no header row.")

    norm_map = {name.strip().lower(): name for name in reader.fieldnames}

    def pick(row: dict[str, str], aliases: tuple[str, ...], default: float | None = None) -> float:
        for alias in aliases:
            if alias in norm_map:
                raw = (row.get(norm_map[alias]) or "").strip()
                if raw != "":
                    return float(raw)
        if default is not None:
            return default
        raise ValueError(f"Missing required telemetry column (one of {aliases})")

    frames: list[TelemetryFrame] = []
    for idx, row in enumerate(reader):
        ts = pick(row, ("timestamp_s", "timestamp", "time_s", "time"), default=float(idx))
        lat = pick(row, ("lat", "latitude"))
        lon = pick(row, ("lon", "lng", "longitude"))
        alt = pick(row, ("altitude_agl_m", "altitude_agl", "rel_alt", "alt_agl", "altitude"))
        yaw = pick(row, ("yaw_deg", "yaw", "gb_yaw"), default=0.0)
        pitch = pick(row, ("pitch_deg", "pitch", "gb_pitch"), default=-90.0)
        roll = pick(row, ("roll_deg", "roll", "gb_roll"), default=0.0)
        constellation = (row.get(norm_map.get("constellation", ""), "") or "").strip() or "NavIC"
        hdop_raw = (row.get(norm_map.get("hdop", ""), "") or "").strip()
        sats_raw = (row.get(norm_map.get("satellites_used", ""), "") or "").strip()
        frames.append(
            TelemetryFrame(
                ts, lat, lon, alt, yaw, pitch, roll,
                constellation=constellation,
                hdop=float(hdop_raw) if hdop_raw else None,
                satellites_used=int(sats_raw) if sats_raw else None,
            )
        )

    frames.sort(key=lambda f: f.timestamp_s)
    return frames


def parse_telemetry_srt(content: str) -> list[TelemetryFrame]:
    """
    Parse DJI/standard SRT subtitle telemetry blocks.
    Extracts timestamp from SRT timecode and key:value tags such as:
      [latitude: 13.0827] [longitude: 80.2707] [rel_alt: 85.0] [gb_yaw: 45.0] [gb_pitch: -90.0] [gb_roll: 0.0]
    """
    blocks = re.split(r"\r?\n\s*\r?\n", content.strip())
    frames: list[TelemetryFrame] = []

    def extract_num(text: str, keys: tuple[str, ...], default: float | None = None) -> float:
        for k in keys:
            m = re.search(rf"(?i)\b{k}\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", text)
            if m:
                return float(m.group(1))
        if default is not None:
            return default
        raise ValueError(f"Missing {keys[0]} in SRT block: {text[:120]}")

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        tc_line = next((ln for ln in lines if "-->" in ln), None)
        if not tc_line:
            continue
        start_str = tc_line.split("-->")[0].strip()
        ts = _parse_srt_time(start_str)
        body = " ".join(lines)

        lat = extract_num(body, ("latitude", "lat"))
        lon = extract_num(body, ("longitude", "lon", "lng"))
        alt = extract_num(body, ("rel_alt", "altitude_agl", "alt_agl", "altitude", "alt"))
        yaw = extract_num(body, ("gb_yaw", "yaw_deg", "yaw"), default=0.0)
        pitch = extract_num(body, ("gb_pitch", "pitch_deg", "pitch"), default=-90.0)
        roll = extract_num(body, ("gb_roll", "roll_deg", "roll"), default=0.0)
        frames.append(TelemetryFrame(ts, lat, lon, alt, yaw, pitch, roll))

    if not frames:
        raise ValueError("No valid telemetry blocks found in SRT content.")
    frames.sort(key=lambda f: f.timestamp_s)
    return frames


def _nmea_deg_to_decimal(raw: str, hemi: str) -> float:
    """Convert NMEA DDMM.MMMM / DDDMM.MMMM to signed decimal degrees."""
    val = float(raw)
    deg = int(val // 100)
    mins = val - deg * 100.0
    dec = deg + mins / 60.0
    if hemi.upper() in {"S", "W"}:
        dec = -dec
    return round(dec, 7)


def _nmea_hhmmss_to_s(raw: str) -> float:
    raw = raw.strip()
    hh = int(raw[0:2])
    mm = int(raw[2:4])
    ss = float(raw[4:])
    return hh * 3600.0 + mm * 60.0 + ss


def parse_telemetry_nmea(
    content: str,
    default_altitude_agl_m: float = 100.0,
    default_pitch_deg: float = -90.0,
) -> list[TelemetryFrame]:
    """
    Parse NMEA-0183 positioning logs from NavIC / IRNSS ($GIGGA, $GIRMC)
    or multi-GNSS ($GNGGA, $GNRMC) receivers.
    """
    frames: list[TelemetryFrame] = []
    t0: float | None = None

    for line in content.splitlines():
        line = line.strip()
        if not line.startswith("$"):
            continue
        body = line.split("*", 1)[0]
        parts = body.split(",")
        sentence = parts[0].upper()
        talker = sentence[1:3]
        kind = sentence[3:]

        constellation = "NavIC" if talker == "GI" else "NavIC+GNSS" if talker == "GN" else "GPS"

        if kind == "GGA" and len(parts) >= 10:
            if not parts[2] or not parts[4]:
                continue
            ts_abs = _nmea_hhmmss_to_s(parts[1]) if parts[1] else float(len(frames))
            if t0 is None:
                t0 = ts_abs
            lat = _nmea_deg_to_decimal(parts[2], parts[3])
            lon = _nmea_deg_to_decimal(parts[4], parts[5])
            sats = int(parts[7]) if parts[7] else None
            hdop = float(parts[8]) if parts[8] else None
            alt = float(parts[9]) if parts[9] else default_altitude_agl_m
            frames.append(
                TelemetryFrame(
                    timestamp_s=round(ts_abs - t0, 3),
                    lat=lat,
                    lon=lon,
                    altitude_agl_m=alt,
                    yaw_deg=0.0,
                    pitch_deg=default_pitch_deg,
                    roll_deg=0.0,
                    constellation=constellation,
                    hdop=hdop,
                    satellites_used=sats,
                )
            )
        elif kind == "RMC" and len(parts) >= 9:
            if parts[2].upper() != "A" or not parts[3] or not parts[5]:
                continue
            ts_abs = _nmea_hhmmss_to_s(parts[1]) if parts[1] else float(len(frames))
            if t0 is None:
                t0 = ts_abs
            lat = _nmea_deg_to_decimal(parts[3], parts[4])
            lon = _nmea_deg_to_decimal(parts[5], parts[6])
            yaw = float(parts[8]) if parts[8] else 0.0
            frames.append(
                TelemetryFrame(
                    timestamp_s=round(ts_abs - t0, 3),
                    lat=lat,
                    lon=lon,
                    altitude_agl_m=default_altitude_agl_m,
                    yaw_deg=yaw,
                    pitch_deg=default_pitch_deg,
                    roll_deg=0.0,
                    constellation=constellation,
                )
            )

    if not frames:
        raise ValueError("No valid NMEA GGA/RMC sentences found.")
    frames.sort(key=lambda f: f.timestamp_s)
    return frames


def interpolate_telemetry(frames: list[TelemetryFrame], timestamp_s: float) -> TelemetryFrame:
    """Interpolate GNSS position, altitude, and camera orientation at an arbitrary timestamp."""
    if not frames:
        raise ValueError("Telemetry frame list is empty.")
    if timestamp_s <= frames[0].timestamp_s:
        f = frames[0]
        return TelemetryFrame(timestamp_s, f.lat, f.lon, f.altitude_agl_m, f.yaw_deg, f.pitch_deg, f.roll_deg)
    if timestamp_s >= frames[-1].timestamp_s:
        f = frames[-1]
        return TelemetryFrame(timestamp_s, f.lat, f.lon, f.altitude_agl_m, f.yaw_deg, f.pitch_deg, f.roll_deg)

    for i in range(len(frames) - 1):
        f0, f1 = frames[i], frames[i + 1]
        if f0.timestamp_s <= timestamp_s <= f1.timestamp_s:
            dt = f1.timestamp_s - f0.timestamp_s
            alpha = (timestamp_s - f0.timestamp_s) / dt if dt > 0 else 0.0
            return TelemetryFrame(
                timestamp_s=timestamp_s,
                lat=f0.lat + alpha * (f1.lat - f0.lat),
                lon=f0.lon + alpha * (f1.lon - f0.lon),
                altitude_agl_m=f0.altitude_agl_m + alpha * (f1.altitude_agl_m - f0.altitude_agl_m),
                yaw_deg=_interp_angle_deg(f0.yaw_deg, f1.yaw_deg, alpha),
                pitch_deg=f0.pitch_deg + alpha * (f1.pitch_deg - f0.pitch_deg),
                roll_deg=f0.roll_deg + alpha * (f1.roll_deg - f0.roll_deg),
                constellation=f0.constellation,
                hdop=f0.hdop,
                satellites_used=f0.satellites_used,
            )

    return frames[-1]
