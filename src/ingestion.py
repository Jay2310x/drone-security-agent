from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from .models import TelemetryFrame


_ZONE_COORDINATES: dict[str, tuple[float, float]] = {
    "main_gate": (37.4219999, -122.0840575),
    "garage": (37.4221800, -122.0838500),
    "north_perimeter": (37.4223500, -122.0841000),
    "driveway": (37.4218500, -122.0838000),
}


def load_simulated_patrol(
    path: str = "data/sim_patrol_24h.json",
) -> list[TelemetryFrame]:
    """Load and validate simulated telemetry frames from a JSON array."""
    with Path(path).open(encoding="utf-8") as file:
        records: Any = json.load(file)
    if not isinstance(records, list):
        raise ValueError("Simulated patrol JSON must contain an array of frames")
    return [TelemetryFrame.model_validate(record, strict=True) for record in records]


def _parse_clock(start_time: str) -> datetime:
    try:
        return datetime.strptime(start_time, "%H:%M")
    except ValueError as error:
        raise ValueError("start_time must use 24-hour HH:MM format") from error


def extract_video_frames(
    video_path: str,
    sample_fps: float = 0.5,
    output_dir: str = "data/extracted_frames",
    start_time: str = "12:00",
    zone: str = "main_gate",
    altitude_m: float = 20.0,
    lighting: str = "day",
) -> list[TelemetryFrame]:
    """Sample a video and create frames with deterministic synthetic telemetry."""
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("sample_fps must be a positive finite number")
    if zone not in _ZONE_COORDINATES:
        raise ValueError(f"Unsupported zone: {zone}")
    if lighting not in ("day", "dusk", "night"):
        raise ValueError(f"Unsupported lighting value: {lighting}")

    import cv2

    video = cv2.VideoCapture(video_path)
    if not video.isOpened():
        video.release()
        raise ValueError(f"Could not open video: {video_path}")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    video_fps = float(video.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(video_fps) or video_fps <= 0:
        video.release()
        raise ValueError("Video does not report a valid frame rate")

    sample_interval = 1.0 / sample_fps
    clock_start = _parse_clock(start_time)
    base_lat, base_lon = _ZONE_COORDINATES[zone]
    frames: list[TelemetryFrame] = []
    next_sample = 0.0
    frame_number = 0
    try:
        while True:
            success = video.grab()
            if not success:
                break
            video_seconds = frame_number / video_fps
            if video_seconds + 1e-9 >= next_sample:
                success, image = video.retrieve()
                if not success:
                    break
                elapsed_seconds = round(video_seconds)
                image_name = f"frame_{len(frames):06d}.jpg"
                image_path = destination / image_name
                if not cv2.imwrite(str(image_path), image):
                    raise OSError(f"Could not save extracted image: {image_path}")
                drift = len(frames) * 0.000002
                timestamp = (clock_start + timedelta(seconds=elapsed_seconds)).strftime(
                    "%H:%M:%S"
                )
                frames.append(
                    TelemetryFrame(
                        frame_id=f"video_{uuid4().hex}",
                        timestamp=timestamp,
                        source_mode="video",
                        zone=zone,
                        lat=base_lat + drift,
                        lon=base_lon + drift,
                        altitude_m=float(altitude_m),
                        battery_pct=max(0, 100 - int(elapsed_seconds // 120)),
                        lighting=lighting,
                        is_static=False,
                        image_path=str(image_path),
                        raw_description=None,
                    )
                )
                next_sample += sample_interval
            frame_number += 1
    finally:
        video.release()
    return frames


def create_injected_frame(
    description: str,
    zone: str,
    timestamp: str,
    altitude_m: float = 25.0,
    lighting: str = "night",
    battery_pct: int = 80,
) -> TelemetryFrame:
    """Build one dynamic test frame without requiring an image file."""
    if zone not in _ZONE_COORDINATES:
        raise ValueError(f"Unsupported zone: {zone}")
    if lighting not in ("day", "dusk", "night"):
        raise ValueError(f"Unsupported lighting value: {lighting}")
    lat, lon = _ZONE_COORDINATES[zone]
    return TelemetryFrame(
        frame_id=f"injected_{uuid4().hex}",
        timestamp=timestamp,
        source_mode="injected",
        zone=zone,
        lat=lat,
        lon=lon,
        altitude_m=float(altitude_m),
        battery_pct=battery_pct,
        lighting=lighting,
        is_static=False,
        image_path=None,
        raw_description=description,
    )
