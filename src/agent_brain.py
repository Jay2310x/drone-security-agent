from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from .indexer import FrameIndexer
from .models import DetectedObject, FrameAnalysis, SecurityAlert, TelemetryFrame
from .perception import analyze_frames


class DroneSecurityAgent:
    """Mission-level rules engine with entity and zone-dwell memory."""

    def __init__(self, indexer: FrameIndexer) -> None:
        self.indexer = indexer
        self._entity_ledger: dict[str, dict[str, int]] = {}
        self._dwell_zone: str | None = None
        self._dwell_count = 0
        self._dwell_alerted = False
        self.low_battery_alerted: bool = False

    @staticmethod
    def _is_late_hours(frame: TelemetryFrame) -> bool:
        if frame.lighting == "night":
            return True
        try:
            hour = datetime.strptime(frame.timestamp[:5], "%H:%M").hour
        except ValueError:
            return False
        return hour >= 22 or hour < 6

    @staticmethod
    def _create_alert(
        frame: TelemetryFrame,
        severity: str,
        rule_triggered: str,
        message: str,
        recommended_action: str,
        rationale: str,
    ) -> SecurityAlert:
        return SecurityAlert(
            alert_id=f"alert_{uuid4().hex}",
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            zone=frame.zone,
            severity=severity,  # validated against the model's Literal values
            rule_triggered=rule_triggered,
            message=message,
            recommended_action=recommended_action,
            rationale=rationale,
            status="OPEN",
        )

    def _check_repeat_entry(
        self, frame: TelemetryFrame, entities: list[DetectedObject], frame_index: int
    ) -> list[SecurityAlert]:
        alerts: list[SecurityAlert] = []
        for entity in entities:
            state = self._entity_ledger.setdefault(
                entity.entity_signature, {"sightings": 0, "last_frame_index": -2}
            )
            if state["last_frame_index"] != frame_index - 1:
                state["sightings"] += 1
                if state["sightings"] >= 2 and not self.indexer.is_whitelisted(
                    entity.entity_signature
                ):
                    name = " ".join(
                        part for part in (entity.color, entity.subtype) if part
                    ).strip()
                    display_name = name[:1].upper() + name[1:] if name else entity.label.title()
                    alerts.append(
                        self._create_alert(
                            frame,
                            "WARNING",
                            "REPEAT_ENTITY_ENTRY",
                            f"{display_name} entered {state['sightings']} times today",
                            "NOTIFY_SECURITY",
                            (
                                f"Entity {entity.entity_signature} was observed in a distinct, "
                                f"non-consecutive frame entry {state['sightings']} times during this mission."
                            ),
                        )
                    )
            state["last_frame_index"] = frame_index
        return alerts

    def _check_loitering(
        self, frame: TelemetryFrame, people: list[DetectedObject]
    ) -> list[SecurityAlert]:
        alerts: list[SecurityAlert] = []
        if people:
            if self._dwell_zone == frame.zone:
                self._dwell_count += 1
            else:
                self._dwell_zone = frame.zone
                self._dwell_count = 1
                self._dwell_alerted = False
            loitering = any(person.activity == "loitering" for person in people)
            dwell_trigger = self._dwell_count >= 2
            if (
                self._is_late_hours(frame)
                and (loitering or dwell_trigger)
                and not self._dwell_alerted
            ):
                alerts.append(
                    self._create_alert(
                        frame,
                        "CRITICAL",
                        "NIGHT_LOITERING_DWELL",
                        f"Person loitering at {frame.zone.replace('_', ' ')}, {frame.timestamp[:5]}.",
                        "HOLD_HOVER_SPOTLIGHT_AND_NOTIFY_SECURITY",
                        (
                            f"A person was detected in {frame.zone.replace('_', ' ')} during "
                            f"{frame.lighting} / late-hours conditions; activity="
                            f"{', '.join(sorted({person.activity for person in people}))}, "
                            f"consecutive zone frames={self._dwell_count}."
                        ),
                    )
                )
                self._dwell_alerted = True
        else:
            self._dwell_zone = None
            self._dwell_count = 0
            self._dwell_alerted = False
        return alerts

    def _check_visibility_risk(
        self,
        frame: TelemetryFrame,
        analysis: FrameAnalysis,
        entities: list[DetectedObject],
    ) -> list[SecurityAlert]:
        alerts: list[SecurityAlert] = []
        if analysis.visibility_risk == "high" and entities:
            labels = ", ".join(sorted({entity.label for entity in entities}))
            alerts.append(
                self._create_alert(
                    frame,
                    "WARNING",
                    "HIGH_ALTITUDE_LOW_LIGHT_VISIBILITY",
                    f"Visibility risk is high for detected {labels} at {frame.zone.replace('_', ' ')}.",
                    "DESCEND_TO_15M_AND_HOVER",
                    (
                        f"The aircraft is at {frame.altitude_m:.1f} m in {frame.lighting} light; "
                        f"reduced visual detail can impair identification of {labels}."
                    ),
                )
            )
        return alerts

    def _check_low_battery(self, frame: TelemetryFrame) -> list[SecurityAlert]:
        alerts: list[SecurityAlert] = []
        if frame.battery_pct <= 20 and not self.low_battery_alerted:
            alerts.append(
                self._create_alert(
                    frame,
                    "WARNING",
                    "LOW_BATTERY_RTD",
                    f"Battery at {frame.battery_pct}% — return to dock immediately.",
                    "RETURN_TO_DOCK_AND_HANDOFF",
                    (
                        f"Remaining battery is {frame.battery_pct}%, at or below the 20% "
                        "return-to-dock safety threshold."
                    ),
                )
            )
            self.low_battery_alerted = True
        return alerts

    def _evaluate_frame(
        self, frame: TelemetryFrame, analysis: FrameAnalysis, frame_index: int
    ) -> list[SecurityAlert]:
        people = [obj for obj in analysis.objects if obj.label == "person"]
        entities = [obj for obj in analysis.objects if obj.label in ("vehicle", "person")]
        alerts = self._check_repeat_entry(frame, entities, frame_index)
        alerts.extend(self._check_loitering(frame, people))
        alerts.extend(self._check_visibility_risk(frame, analysis, entities))
        alerts.extend(self._check_low_battery(frame))
        return alerts

    def process_mission(
        self, frames: list[TelemetryFrame], use_vlm: bool = True
    ) -> dict[str, object]:
        self.low_battery_alerted = False
        analyses = analyze_frames(frames, use_vlm=use_vlm)
        mission_alerts: list[SecurityAlert] = []
        unique_entities: set[str] = set()
        for index, (frame, analysis) in enumerate(zip(frames, analyses, strict=True)):
            self.indexer.index_frame(frame, analysis)
            unique_entities.update(obj.entity_signature for obj in analysis.objects)
            for alert in self._evaluate_frame(frame, analysis, index):
                self.indexer.save_alert(alert)
                mission_alerts.append(alert)

        skipped_frames = sum(analysis.skipped_by_triage for analysis in analyses)
        total_frames = len(frames)
        analyzed_frames = total_frames - skipped_frames
        compute_saved_pct = (100.0 * skipped_frames / total_frames) if total_frames else 0.0
        counts = {
            severity: sum(alert.severity == severity for alert in mission_alerts)
            for severity in ("INFO", "WARNING", "CRITICAL")
        }
        if mission_alerts:
            summary = (
                f"Processed {total_frames} frames and raised {len(mission_alerts)} security alerts."
            )
        else:
            summary = f"Processed {total_frames} frames with no security alerts."
        return {
            "one_sentence_summary": summary,
            "total_frames": total_frames,
            "analyzed_frames": analyzed_frames,
            "skipped_frames": skipped_frames,
            "compute_saved_pct": compute_saved_pct,
            "unique_entities": sorted(unique_entities),
            "alerts_by_severity": counts,
            "logs": [analysis.model_dump(mode="json") for analysis in analyses],
            "alerts": [alert.model_dump(mode="json") for alert in mission_alerts],
        }
