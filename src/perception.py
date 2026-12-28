from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .models import DetectedObject, FrameAnalysis, TelemetryFrame

if TYPE_CHECKING:
    from google import genai

logger = logging.getLogger(__name__)
_EXHAUSTED_MODELS: set[str] = set()

LABEL_ALIASES = {
    "vehicle": "vehicle",
    "person": "person",
    "animal": "animal",
    "package": "package",
    "unknown": "unknown",
}
ACTIVITY_ALIASES = {
    "entering": "entering",
    "exiting": "exiting",
    "parked": "parked",
    "walking": "walking",
    "loitering": "loitering",
    "carrying_object": "carrying_object",
    "idle": "idle",
}


@lru_cache(maxsize=2)
def get_genai_client(api_key: str) -> genai.Client:
    from google import genai

    return genai.Client(api_key=api_key)


def _should_skip_frame_with_images(
    frame: TelemetryFrame,
    previous_image: Any | None,
    current_image: Any | None,
    diff_threshold: float,
) -> tuple[bool, float]:
    if frame.is_static:
        return True, 0.0
    if not frame.image_path:
        return False, 0.0
    if previous_image is None or current_image is None:
        return False, 0.0

    import cv2

    if previous_image.shape != current_image.shape:
        current_image = cv2.resize(
            current_image, (previous_image.shape[1], previous_image.shape[0])
        )
    score = float(cv2.absdiff(previous_image, current_image).mean())
    return score < diff_threshold, score


def should_skip_frame(
    frame: TelemetryFrame,
    prev_image_path: str | None = None,
    diff_threshold: float = 4.5,
) -> tuple[bool, float]:
    """Return whether Tier-1 triage can skip a static or near-identical frame."""
    if frame.is_static:
        return True, 0.0
    if not frame.image_path or not prev_image_path:
        return False, 0.0

    try:
        import cv2

        previous = cv2.imread(prev_image_path, cv2.IMREAD_GRAYSCALE)
        current = cv2.imread(frame.image_path, cv2.IMREAD_GRAYSCALE)
        return _should_skip_frame_with_images(
            frame, previous, current, diff_threshold
        )
    except Exception:
        return False, 0.0


def _entity_signature(*parts: str) -> str:
    value = "_".join(parts).lower()
    value = re.sub(r"[^a-z0-9]+", "_", value).strip("_")
    return value or "unknown_entity"


def _activity_for(description: str, label: str) -> str:
    text = description.lower()
    if "loiter" in text:
        return "loitering"
    if any(word in text for word in ("carrying", "holding", "package")) and label == "person":
        return "carrying_object"
    if any(word in text for word in ("walk", "pedestrian", "on foot")) and label == "person":
        return "walking"
    if any(word in text for word in ("enter", "arriv", "approach")):
        return "entering"
    if any(word in text for word in ("exit", "leav", "depart")):
        return "exiting"
    if any(word in text for word in ("parked", "stationary")):
        return "parked"
    return "parked" if label == "vehicle" else "idle"


def _deterministic_objects(description: str) -> list[DetectedObject]:
    text = description.lower()
    objects: list[DetectedObject] = []
    colors = ("black", "blue", "brown", "gray", "grey", "green", "red", "silver", "white", "yellow", "dark")
    color = next((item for item in colors if re.search(rf"\b{item}\b", text)), None)

    vehicle_patterns: tuple[tuple[str, str], ...] = (
        (r"\b(?:ford\s*)?f\s?-?\s?150\b", "Ford F150"),
        (r"\b(?:delivery\s+)?van\b", "delivery van" if "delivery" in text else "van"),
        (r"\b(?:dark\s+)?suv\b", "SUV"),
        (r"\bpickup(?:\s+truck)?\b", "pickup truck"),
        (r"\bsedan\b", "sedan"),
        (r"\btruck\b", "truck"),
        (r"\bcar\b", "car"),
    )
    matched_vehicle = False
    for pattern, subtype in vehicle_patterns:
        if re.search(pattern, text):
            object_color = "dark" if subtype == "SUV" and "dark" in text else color
            signature = _entity_signature(*(part for part in (object_color, subtype) if part))
            objects.append(
                DetectedObject(
                    label="vehicle",
                    color=object_color,
                    subtype=subtype,
                    entity_signature=signature,
                    activity=_activity_for(text, "vehicle"),
                    confidence=0.78,
                )
            )
            matched_vehicle = True
    if matched_vehicle and "vehicle" in text and not objects:
        pass

    if re.search(r"\b(person|man|woman|pedestrian|individual)\b", text):
        subtype = "person"
        objects.append(
            DetectedObject(
                label="person",
                color=None,
                subtype=subtype,
                entity_signature="person",
                activity=_activity_for(text, "person"),
                confidence=0.72,
            )
        )
    if re.search(r"\b(package|parcel|box)\b", text):
        objects.append(
            DetectedObject(
                label="package",
                color=None,
                subtype="package",
                entity_signature="package",
                activity="idle",
                confidence=0.7,
            )
        )
    if re.search(r"\b(dog|cat|animal)\b", text):
        subtype = next((animal for animal in ("dog", "cat") if animal in text), "animal")
        objects.append(
            DetectedObject(
                label="animal",
                color=None,
                subtype=subtype,
                entity_signature=_entity_signature(subtype),
                activity="walking" if "walk" in text else "idle",
                confidence=0.65,
            )
        )
    return objects


def _fallback_analysis(
    frame: TelemetryFrame, triage_diff_score: float, error_code: str | None = None
) -> FrameAnalysis:
    description = (frame.raw_description or "").strip()
    objects = _deterministic_objects(description)
    summary = description or "No notable activity detected."
    if error_code:
        summary = f"VLM fallback ({error_code})" + (f": {summary}" if description else "")
    if objects:
        descriptions = []
        for detected in objects:
            name = " ".join(part for part in (detected.color, detected.subtype) if part)
            descriptions.append(name[:1].upper() + name[1:])
        subject = " and ".join(descriptions)
        log_entry = f"{subject} spotted at {frame.zone.replace('_', ' ')}, {frame.timestamp[:5]}."
    else:
        log_entry = f"No notable activity at {frame.zone.replace('_', ' ')}, {frame.timestamp[:5]}."
    visibility_risk = (
        "high"
        if frame.altitude_m >= 35.0 and frame.lighting in ("dusk", "night")
        else "low"
    )
    return FrameAnalysis(
        frame_id=frame.frame_id,
        timestamp=frame.timestamp,
        zone=frame.zone,
        skipped_by_triage=False,
        triage_diff_score=triage_diff_score,
        objects=objects,
        scene_summary=summary,
        log_entry=log_entry,
        visibility_risk=visibility_risk,
    )


def _normalize_vlm_object(detected: dict[str, Any]) -> None:
    label = detected.get("label")
    detected["label"] = (
        LABEL_ALIASES.get(label.lower(), "vehicle")
        if isinstance(label, str)
        else "vehicle"
    )
    activity = detected.get("activity")
    detected["activity"] = (
        ACTIVITY_ALIASES.get(activity.lower(), "idle")
        if isinstance(activity, str)
        else "idle"
    )
    confidence = detected.get("confidence")
    if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
        confidence = float(confidence)
        detected["confidence"] = (
            max(0.0, min(1.0, confidence)) if math.isfinite(confidence) else 0.0
        )
    if not detected.get("entity_signature"):
        signature_source = detected.get("subtype") or detected.get("label") or "unknown_entity"
        detected["entity_signature"] = _entity_signature(str(signature_source))


def _parse_vlm_result(raw: str, batch: list[TelemetryFrame], scores: dict[str, float]) -> list[FrameAnalysis]:
    raw = re.sub(r"^\s*```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```\s*$", "", raw)
    parsed: Any = json.loads(raw)
    if isinstance(parsed, dict):
        parsed = parsed.get("analyses", parsed.get("frames", [parsed]))
    if not isinstance(parsed, list):
        raise ValueError("Gemini response did not contain a JSON array")
    by_id: dict[str, FrameAnalysis] = {}
    for item in parsed:
        if isinstance(item, dict) and isinstance(item.get("objects"), list):
            for detected in item["objects"]:
                if not isinstance(detected, dict):
                    continue
                _normalize_vlm_object(detected)
        analysis = FrameAnalysis.model_validate(item)
        if analysis.frame_id not in {frame.frame_id for frame in batch}:
            raise ValueError("Gemini returned an unknown frame_id")
        analysis.triage_diff_score = scores[analysis.frame_id]
        by_id[analysis.frame_id] = analysis
    if len(by_id) != len(batch):
        raise ValueError("Gemini response omitted one or more frames")
    return [by_id[frame.frame_id] for frame in batch]


def _analyze_vlm_batch(
    batch: list[TelemetryFrame], scores: dict[str, float], api_key: str, model: str
) -> list[FrameAnalysis]:
    from google.genai import types

    image_parts: list[Any] = []
    contexts: list[dict[str, Any]] = []
    for frame in batch:
        path = Path(frame.image_path or "")
        from PIL import Image

        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.width > 768:
                height = round(image.height * 768 / image.width)
                image = image.resize((768, height))
            encoded = BytesIO()
            image.save(encoded, format="JPEG", quality=80)
        image_parts.append(types.Part.from_bytes(data=encoded.getvalue(), mime_type="image/jpeg"))
        contexts.append(
            {
                "frame_id": frame.frame_id,
                "timestamp": frame.timestamp,
                "zone": frame.zone,
                "altitude_m": frame.altitude_m,
                "battery_pct": frame.battery_pct,
                "lighting": frame.lighting,
                "triage_diff_score": scores[frame.frame_id],
                "image_order": len(contexts),
            }
        )
    prompt = (
        "Analyze the attached surveillance images in their listed order. Return ONLY strict JSON "
        "with an 'analyses' array containing exactly one object per frame. Each object must match "
        "FrameAnalysis fields: frame_id, timestamp, zone, skipped_by_triage, triage_diff_score, "
        "objects, scene_summary, log_entry, visibility_risk. Each object in objects must match "
        "DetectedObject fields: label (vehicle/person/animal/package/unknown), color (string or null), "
        "subtype, entity_signature (lowercase letters/digits/underscores), activity "
        "(entering/exiting/parked/walking/loitering/carrying_object/idle), confidence (0..1). "
        "Do not add fields. Set frame_id/timestamp/zone/diff score exactly from context. "
        "Frame contexts: "
        + json.dumps(contexts, separators=(",", ":"))
    )
    client = get_genai_client(api_key)
    try:
        response = client.models.generate_content(
            model=model,
            contents=[*image_parts, prompt],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
    except Exception as error:
        _record_model_exhaustion(model, error)
        raise
    response_text = getattr(response, "text", None)
    if not response_text:
        raise ValueError("Gemini returned an empty response")
    return _parse_vlm_result(response_text, batch, scores)


def _is_transient_vlm_error(error: Exception) -> bool:
    status_codes = [
        getattr(error, "code", None),
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ]
    details = " ".join(str(value).upper() for value in (*status_codes, error))
    return any(
        code in details for code in ("429", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
    )


def _is_unavailable_vlm_error(error: Exception) -> bool:
    status_codes = [
        getattr(error, "code", None),
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ]
    details = " ".join(str(value).upper() for value in (*status_codes, error))
    return "503" in details or "UNAVAILABLE" in details


def _is_daily_quota_error(error: Exception) -> bool:
    status_codes = [
        getattr(error, "code", None),
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ]
    details = " ".join(str(value).upper() for value in (*status_codes, error))
    has_rate_limit = "429" in details or "RESOURCE_EXHAUSTED" in details
    return has_rate_limit and ("PERDAY" in details or "GENERATEREQUESTSPERDAY" in details)


def _record_model_exhaustion(model: str, error: Exception) -> None:
    if _is_daily_quota_error(error):
        _EXHAUSTED_MODELS.add(model)


def _analyze_vlm_batch_with_failover(
    batch: list[TelemetryFrame],
    scores: dict[str, float],
    api_key: str,
    model: str,
    fallback_model: str,
) -> list[FrameAnalysis]:
    if model in _EXHAUSTED_MODELS:
        if fallback_model and fallback_model != model and fallback_model not in _EXHAUSTED_MODELS:
            return _analyze_vlm_batch(batch, scores, api_key, fallback_model)
        raise RuntimeError(f"Gemini model {model} has exhausted its daily quota")
    try:
        return _analyze_vlm_batch(batch, scores, api_key, model)
    except Exception as error:
        if not _is_transient_vlm_error(error):
            raise
        if (
            fallback_model
            and fallback_model != model
            and fallback_model not in _EXHAUSTED_MODELS
        ):
            logger.warning(
                "Transient VLM error for %d frame(s); retrying with %s: %s",
                len(batch),
                fallback_model,
                error,
            )
            return _analyze_vlm_batch(batch, scores, api_key, fallback_model)
        if (
            fallback_model in _EXHAUSTED_MODELS
            and _is_unavailable_vlm_error(error)
        ):
            logger.warning(
                "QA model %s is exhausted; retrying VLM model %s after 1.5s",
                fallback_model,
                model,
            )
            time.sleep(1.5)
            return _analyze_vlm_batch(batch, scores, api_key, model)
        raise


def _analyze_vlm_frame(
    frame: TelemetryFrame,
    scores: dict[str, float],
    api_key: str,
    model: str,
    fallback_model: str,
) -> FrameAnalysis:
    try:
        return _analyze_vlm_batch_with_failover(
            [frame], scores, api_key, model, fallback_model
        )[0]
    except Exception as error:
        if (
            not _is_transient_vlm_error(error)
            or model in _EXHAUSTED_MODELS
        ):
            raise
        logger.warning(
            "Transient VLM error for frame %s; retrying once: %s",
            frame.frame_id,
            error,
        )
        time.sleep(1)
        return _analyze_vlm_batch([frame], scores, api_key, model)[0]


def _prepare_frame_analyses(
    frames: list[TelemetryFrame], use_vlm: bool, api_key: str
) -> tuple[
    dict[str, FrameAnalysis],
    dict[str, float],
    list[TelemetryFrame],
    str,
    str,
]:
    results: dict[str, FrameAnalysis] = {}
    scores: dict[str, float] = {}
    candidates: list[TelemetryFrame] = []
    previous_image: Any | None = None
    for frame in frames:
        current_image = None
        if frame.image_path:
            try:
                import cv2

                current_image = cv2.imread(frame.image_path, cv2.IMREAD_GRAYSCALE)
            except Exception:
                current_image = None
        try:
            skipped, score = _should_skip_frame_with_images(
                frame, previous_image, current_image, 4.5
            )
        except Exception:
            skipped, score = False, 0.0
        scores[frame.frame_id] = score
        if frame.image_path:
            previous_image = current_image
        if skipped:
            results[frame.frame_id] = FrameAnalysis(
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                zone=frame.zone,
                skipped_by_triage=True,
                triage_diff_score=score,
                objects=[],
                scene_summary="Static scene — skipped by Tier-1 triage",
                log_entry="",
                visibility_risk="low",
            )
        else:
            candidates.append(frame)

    model = os.getenv("VLM_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    fallback_model = os.getenv("QA_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"
    vlm_candidates = [
        frame
        for frame in candidates
        if use_vlm and api_key and frame.image_path and frame.source_mode == "video"
    ]
    for frame in candidates:
        if frame not in vlm_candidates:
            results[frame.frame_id] = _fallback_analysis(frame, scores[frame.frame_id])

    return results, scores, vlm_candidates, model, fallback_model


def analyze_frames(
    frames: list[TelemetryFrame], batch_size: int = 2, use_vlm: bool = True
) -> list[FrameAnalysis]:
    """Run Tier-1 triage, then batched Gemini analysis or deterministic fallback."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    results, scores, vlm_candidates, model, fallback_model = _prepare_frame_analyses(
        frames, use_vlm, api_key
    )
    batches = [
        vlm_candidates[offset : offset + batch_size]
        for offset in range(0, len(vlm_candidates), batch_size)
    ]

    with ThreadPoolExecutor(max_workers=2) as executor:
        for analyses in executor.map(
            _analyze_batch_with_fallback,
            batches,
            [scores] * len(batches),
            [api_key] * len(batches),
            [model] * len(batches),
            [fallback_model] * len(batches),
        ):
            results.update((analysis.frame_id, analysis) for analysis in analyses)

    return [results[frame.frame_id] for frame in frames]


def _analyze_batch_with_fallback(
    batch: list[TelemetryFrame],
    scores: dict[str, float],
    api_key: str,
    model: str,
    fallback_model: str,
) -> list[FrameAnalysis]:
    try:
        return _analyze_vlm_batch_with_failover(
            batch, scores, api_key, model, fallback_model
        )
    except Exception as error:
        logger.warning(
            "VLM batch failed for %d frame(s); retrying individually: %s",
            len(batch),
            error,
        )
        analyses = []
        for frame in batch:
            try:
                analyses.append(
                    _analyze_vlm_frame(frame, scores, api_key, model, fallback_model)
                )
            except Exception as frame_error:
                error_code = type(frame_error).__name__
                logger.warning(
                    "VLM fallback for frame %s: %s", frame.frame_id, frame_error
                )
                analyses.append(
                    _fallback_analysis(frame, scores[frame.frame_id], error_code)
                )
        return analyses
