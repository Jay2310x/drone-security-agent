from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Any

from .indexer import FrameIndexer
from .perception import _record_model_exhaustion, get_genai_client


def _entity_counts(logs: list[dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for record in logs:
        for detected in record.get("objects", []):
            signature = str(detected.get("entity_signature", "")).strip()
            if signature:
                counts[signature] += 1
    return counts


def _citation(frame: dict[str, Any]) -> str:
    return (
        f"[{frame.get('frame_id', 'unknown')} | {frame.get('timestamp', 'unknown')} "
        f"| {frame.get('zone', 'unknown')}]"
    )


def _unique_frames(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for frame in frames:
        frame_id = str(frame.get("frame_id", ""))
        if frame_id:
            unique.setdefault(frame_id, frame)
    return list(unique.values())


def _generate_with_gemini(prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("QA_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"
    client = get_genai_client(api_key)
    try:
        response = client.models.generate_content(model=model, contents=prompt)
    except Exception as error:
        _record_model_exhaustion(model, error)
        status_codes = [
            getattr(error, "code", None),
            getattr(error, "status_code", None),
            getattr(getattr(error, "response", None), "status_code", None),
        ]
        details = " ".join(str(value).upper() for value in (*status_codes, error))
        if not any(
            code in details
            for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")
        ):
            raise
        fallback_model = (
            os.getenv("VLM_MODEL", "gemini-3.5-flash-lite").strip()
            or "gemini-3.5-flash-lite"
        )
        try:
            response = client.models.generate_content(
                model=fallback_model, contents=prompt
            )
        except Exception as fallback_error:
            _record_model_exhaustion(fallback_model, fallback_error)
            raise
    answer = getattr(response, "text", None)
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Gemini returned an empty response")
    return answer.strip()


def _summary_fallback(
    logs: list[dict[str, Any]], alerts: list[dict[str, Any]], stats: dict[str, Any],
    counts: Counter[str],
) -> str:
    entity_summary = ", ".join(
        f"{name.replace('_', ' ')} ({count})" for name, count in counts.most_common(4)
    ) or "no identifiable entities"
    total = int(stats.get("total_frames", len(logs)))
    skipped = int(stats.get("skipped_frames", sum(bool(row.get("skipped_by_triage")) for row in logs)))
    try:
        saved_pct = float(stats.get("compute_saved_pct", 100.0 * skipped / total if total else 0.0))
    except (TypeError, ValueError):
        saved_pct = 100.0 * skipped / total if total else 0.0
    saved_pct = min(100.0, max(0.0, saved_pct))

    severity_rank = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}
    top_alert = min(
        alerts,
        key=lambda alert: severity_rank.get(str(alert.get("severity", "INFO")), 3),
        default=None,
    )
    if top_alert:
        alert_text = (
            f"{top_alert.get('severity', 'INFO')} {top_alert.get('rule_triggered', 'alert')} "
            f"at {str(top_alert.get('zone', 'unknown')).replace('_', ' ')} "
            f"({top_alert.get('message', 'event detected')})"
        )
        recommendation = str(top_alert.get("recommended_action", "Review the event"))
    else:
        alert_text = "no critical alerts were raised"
        recommendation = "continue routine monitoring"
    event_text = str(top_alert.get("message", "")) if top_alert else "routine patrol activity"
    if not event_text:
        event_text = "routine patrol activity"
    # Flatten punctuation from source records so the fallback remains one sentence.
    parts = (entity_summary, event_text, alert_text, recommendation)
    entity_summary, event_text, alert_text, recommendation = (
        re.sub(r"[.!?]+", "", part).strip(" ,") for part in parts
    )
    return (
        f"The patrol recorded {entity_summary}; key event: {event_text}; alert status: "
        f"{alert_text}; recommendation: {recommendation}; triage skipped {skipped} of "
        f"{total} frames, saving {saved_pct:.1f}% of compute."
    )


def generate_mission_summary(
    indexer: FrameIndexer, stats: dict[str, Any], use_llm: bool = True
) -> str:
    """Summarize indexed patrol evidence, falling back to a factual local summary."""
    logs = indexer.get_all_logs()
    alerts = indexer.get_all_alerts()
    counts = _entity_counts(logs)
    fallback = _summary_fallback(logs, alerts, stats, counts)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not use_llm or not api_key:
        return fallback

    context = {
        "stats": stats,
        "entity_counts": counts.most_common(),
        "indexed_logs": [
            {
                "frame_id": row.get("frame_id"),
                "timestamp": row.get("timestamp"),
                "zone": row.get("zone"),
                "log_entry": row.get("log_entry"),
                "scene_summary": row.get("scene_summary"),
            }
            for row in logs
        ],
        "alerts": alerts,
    }
    prompt = (
        "Write exactly one sharp, factual executive-summary sentence about this patrol/video. "
        "Name key vehicles or events, the most important alerts, and a concrete recommendation. "
        "Use only the supplied evidence; do not infer missing facts. Evidence JSON:\n"
        + json.dumps(context, ensure_ascii=False, default=str)
    )
    try:
        answer = _generate_with_gemini(prompt)
        answer = re.sub(r"\s+", " ", answer).strip()
        answer = re.split(r"(?<=[.!?])\s+", answer, maxsplit=1)[0]
        return answer if answer.endswith((".", "!", "?")) else f"{answer}."
    except Exception:
        # Includes transient service failures and rate-limit (429) responses.
        return fallback


def _select_relevant_frames(
    question: str,
    semantic_frames: list[dict[str, Any]],
    all_logs: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    frames = list(semantic_frames)
    question_terms = set(re.findall(r"[a-z0-9]+", question.lower()))
    broad_terms = {
        "object", "objects", "vehicle", "vehicles", "video", "patrol", "show", "seen",
        "detect", "detected", "what", "were", "the", "in", "on", "during", "all",
    }
    if not frames or question_terms & broad_terms:
        frames.extend(all_logs)
    by_id = {str(frame.get("frame_id")): frame for frame in all_logs}
    for alert in alerts:
        frame = by_id.get(str(alert.get("frame_id", "")))
        if frame and any(term in question.lower() for term in ("alert", "loiter", "recommend", "when", "time", "timeline")):
            frames.append(frame)
    return _unique_frames(frames)


def _fallback_answer(
    question: str,
    frames: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
) -> str:
    lowered = question.lower()
    citations = [_citation(frame) for frame in frames[:6]]
    citation_suffix = " Evidence: " + ", ".join(citations) + "." if citations else ""
    question_alerts = [
        alert for alert in alerts
        if not frames or any(frame.get("frame_id") == alert.get("frame_id") for frame in frames)
    ]

    if any(word in lowered for word in ("recommend", "action", "should", "respond")):
        if question_alerts:
            actions = list(dict.fromkeys(
                str(alert.get("recommended_action", "Review the event")) for alert in question_alerts
            ))
            answer = "Recommended actions from the recorded alerts: " + "; ".join(actions) + "."
        else:
            answer = "No indexed alert provides a specific response recommendation; continue routine monitoring."
    elif any(word in lowered for word in ("alert", "loiter", "intrusion", "critical")):
        if question_alerts:
            details = [
                f"{alert.get('severity')} {alert.get('rule_triggered')} at "
                f"{str(alert.get('zone', 'unknown')).replace('_', ' ')} "
                f"({alert.get('timestamp', 'unknown')}): {alert.get('message')}"
                for alert in question_alerts
            ]
            answer = "Recorded alert(s): " + "; ".join(details) + "."
        else:
            answer = "No matching alerts are recorded in the indexed patrol evidence."
    elif any(word in lowered for word in ("when", "timeline", "sequence", "time")):
        ordered = sorted(frames, key=lambda row: str(row.get("timestamp", "")))
        events = [
            f"{frame.get('timestamp')} at {str(frame.get('zone', 'unknown')).replace('_', ' ')}: "
            f"{frame.get('log_entry') or frame.get('scene_summary')}"
            for frame in ordered[:6]
        ]
        answer = "Recorded timeline: " + "; ".join(events) + "." if events else "No matching frames were retrieved."
    else:
        object_rows: list[str] = []
        for frame in frames:
            for detected in frame.get("objects", []):
                name = " ".join(
                    str(part) for part in (detected.get("color"), detected.get("subtype")) if part
                )
                if name:
                    object_rows.append(name)
        names = list(dict.fromkeys(object_rows))
        if names:
            answer = "Indexed objects include " + ", ".join(names) + "."
        else:
            event_rows = [
                str(frame.get("log_entry") or frame.get("scene_summary"))
                for frame in frames
                if frame.get("log_entry") or frame.get("scene_summary")
            ]
            answer = "Retrieved patrol evidence: " + "; ".join(dict.fromkeys(event_rows[:6])) + "." if event_rows else "No matching indexed frames were retrieved."
    return answer + citation_suffix


def answer_followup(
    question: str, indexer: FrameIndexer, use_llm: bool = True
) -> dict[str, Any]:
    """Answer a follow-up using retrieved indexed evidence and frame citations."""
    all_alerts = indexer.get_all_alerts()
    all_logs = indexer.get_all_logs()
    semantic_frames = indexer.semantic_search(question, top_k=6)
    frames = _select_relevant_frames(question, semantic_frames, all_logs, all_alerts)
    citations = [_citation(frame) for frame in frames]
    relevant_alerts = [
        alert for alert in all_alerts
        if any(frame.get("frame_id") == alert.get("frame_id") for frame in frames)
    ]
    if not frames:
        relevant_alerts = all_alerts

    answer = ""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if use_llm and api_key:
        context = {
            "retrieved_frames": [
                {
                    "citation": _citation(frame),
                    "log_entry": frame.get("log_entry"),
                    "scene_summary": frame.get("scene_summary"),
                    "objects": frame.get("objects", []),
                }
                for frame in frames
            ],
            "alerts": relevant_alerts,
        }
        prompt = (
            "Answer the question strictly from the retrieved evidence below. Do not add outside "
            "facts; if evidence is insufficient, say so. Cite supporting frames exactly as "
            "[frame_id | timestamp | zone].\nQuestion: "
            + question
            + "\nRetrieved context and alerts JSON:\n"
            + json.dumps(context, ensure_ascii=False, default=str)
        )
        try:
            answer = _generate_with_gemini(prompt)
        except Exception:
            answer = ""
    if not answer:
        answer = _fallback_answer(question, frames, relevant_alerts)
    for citation in citations:
        if citation not in answer:
            answer = f"{answer.rstrip()} {citation}"
    return {"answer": answer, "citations": citations, "matched_frames": frames}
