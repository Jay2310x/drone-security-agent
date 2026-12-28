from __future__ import annotations

import re

from src.agent_brain import DroneSecurityAgent
from src.indexer import FrameIndexer
from src.ingestion import create_injected_frame
from src.qa_engine import answer_followup, generate_mission_summary
from src.models import TelemetryFrame


def _frame(
    description: str,
    timestamp: str,
    zone: str = "garage",
    *,
    altitude_m: float = 20.0,
    lighting: str = "day",
    battery_pct: int = 80,
    is_static: bool = False,
) -> TelemetryFrame:
    frame = create_injected_frame(
        description,
        zone,
        timestamp,
        altitude_m=altitude_m,
        lighting=lighting,
        battery_pct=battery_pct,
    )
    return frame.model_copy(update={"is_static": is_static})


def _run(frames: list[TelemetryFrame]) -> tuple[FrameIndexer, DroneSecurityAgent, dict[str, object]]:
    indexer = FrameIndexer(":memory:")
    agent = DroneSecurityAgent(indexer)
    stats = agent.process_mission(frames, use_vlm=False)
    return indexer, agent, stats


def test_triage_skips_static_frames() -> None:
    frames = [
        _frame("static driveway view", f"12:{minute:02d}", is_static=True)
        for minute in range(5)
    ]
    frames.append(_frame("white van entering driveway", "12:05", "driveway"))

    _, _, stats = _run(frames)

    assert stats["skipped_frames"] == 5
    assert stats["compute_saved_pct"] > 25.0


def test_truck_logged_and_repeat_entry_detected() -> None:
    frames = [
        _frame("Blue Ford F150 parked", "12:00"),
        _frame("empty garage", "12:01"),
        _frame("Blue Ford F150 parked", "12:02"),
    ]

    indexer, _, _ = _run(frames)

    assert any("Blue Ford F150 spotted at garage, 12:00." in row["log_entry"] for row in indexer.get_all_logs())
    assert any(alert["rule_triggered"] == "REPEAT_ENTITY_ENTRY" for alert in indexer.get_all_alerts())


def test_midnight_loitering_critical_alert() -> None:
    _, _, stats = _run(
        [_frame("person loitering", "00:01", "main_gate", lighting="night")]
    )

    assert any(
        alert["severity"] == "CRITICAL"
        and alert["rule_triggered"] == "NIGHT_LOITERING_DWELL"
        and "main gate" in alert["message"]
        and "00:01" in alert["message"]
        for alert in stats["alerts"]
    )


def test_high_altitude_visibility_maneuver() -> None:
    _, _, stats = _run(
        [_frame("dark SUV parked", "19:30", "driveway", altitude_m=42.0, lighting="dusk")]
    )

    assert any(
        alert["recommended_action"] == "DESCEND_TO_15M_AND_HOVER"
        for alert in stats["alerts"]
    )


def test_low_battery_alert_deduplicated() -> None:
    _, _, stats = _run(
        [
            _frame("empty driveway", "12:00", battery_pct=23),
            _frame("empty driveway", "12:01", battery_pct=19),
            _frame("empty driveway", "12:02", battery_pct=16),
        ]
    )

    assert sum(alert["rule_triggered"] == "LOW_BATTERY_RTD" for alert in stats["alerts"]) == 1


def test_frame_index_structured_and_semantic_queries() -> None:
    indexer, _, _ = _run(
        [
            _frame("Blue Ford F150 parked", "12:00", "garage"),
            _frame("Blue Ford F150 entering", "12:02", "driveway"),
            _frame("person walking", "13:00", "main_gate"),
        ]
    )

    structured = indexer.query_structured(
        zone="garage", object_label="vehicle", start_time="12:00", end_time="12:00"
    )
    semantic = indexer.semantic_search("blue truck", top_k=6)

    assert len(structured) == 1
    assert structured[0]["timestamp"].startswith("12:00")
    assert semantic
    assert any("f150" in " ".join(obj["entity_signature"] for obj in row["objects"]) for row in semantic)


def test_whitelist_suppresses_repeat_alert() -> None:
    indexer = FrameIndexer(":memory:")
    agent = DroneSecurityAgent(indexer)
    first_mission = [
        _frame("Blue Ford F150 parked", "12:00"),
        _frame("empty garage", "12:01"),
        _frame("Blue Ford F150 parked", "12:02"),
    ]
    agent.process_mission(first_mission, use_vlm=False)
    assert any(alert["rule_triggered"] == "REPEAT_ENTITY_ENTRY" for alert in indexer.get_all_alerts())

    indexer.record_feedback("test-alert", "blue_ford_f150", "WHITELISTED")
    alerts_before = {alert["alert_id"] for alert in indexer.get_all_alerts()}
    second_mission = [
        _frame("Blue Ford F150 parked", "12:03"),
        _frame("empty garage", "12:04"),
        _frame("Blue Ford F150 parked", "12:05"),
    ]
    agent.process_mission(second_mission, use_vlm=False)

    assert not any(
        alert["rule_triggered"] == "REPEAT_ENTITY_ENTRY"
        and alert["alert_id"] not in alerts_before
        for alert in indexer.get_all_alerts()
    )


def test_dynamic_emergency_injection() -> None:
    frame = create_injected_frame(
        "person loitering after intruding through perimeter",
        "north_perimeter",
        "00:03",
        lighting="night",
    )

    _, _, stats = _run([frame])

    assert any(
        alert["rule_triggered"] == "NIGHT_LOITERING_DWELL"
        and alert["severity"] == "CRITICAL"
        for alert in stats["alerts"]
    )


def test_qa_summary_and_followup_grounded() -> None:
    indexer, _, stats = _run(
        [
            _frame("Blue Ford F150 parked", "12:00", "garage"),
            _frame("person loitering", "00:01", "main_gate", lighting="night"),
        ]
    )

    summary = generate_mission_summary(indexer, stats, use_llm=False)
    result = answer_followup("What objects were in the video?", indexer, use_llm=False)

    assert summary.strip()
    assert summary.endswith(".")
    assert len(re.findall(r"[.!?](?:\s|$)", summary)) == 1
    assert result["answer"]
    assert result["citations"]
    assert all(citation.startswith("[") and citation.endswith("]") for citation in result["citations"])
    assert result["matched_frames"]
