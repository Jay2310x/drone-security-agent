from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True)


class TelemetryFrame(StrictModel):
    frame_id: str
    timestamp: str
    source_mode: Literal["sim", "video", "injected"]
    zone: Literal["main_gate", "garage", "north_perimeter", "driveway"]
    lat: float
    lon: float
    altitude_m: float
    battery_pct: int = Field(ge=0, le=100)
    lighting: Literal["day", "dusk", "night"]
    is_static: bool = False
    image_path: Optional[str] = None
    raw_description: Optional[str] = None


class DetectedObject(StrictModel):
    label: Literal["vehicle", "person", "animal", "package", "unknown"]
    color: Optional[str] = None
    subtype: str
    entity_signature: str = Field(pattern=r"^[a-z0-9]+(?:_[a-z0-9]+)*$")
    activity: Literal[
        "entering",
        "exiting",
        "parked",
        "walking",
        "loitering",
        "carrying_object",
        "idle",
    ]
    confidence: float = Field(ge=0.0, le=1.0)


class FrameAnalysis(StrictModel):
    frame_id: str
    timestamp: str
    zone: str
    skipped_by_triage: bool = False
    triage_diff_score: float = 0.0
    objects: list[DetectedObject] = Field(default_factory=list)
    scene_summary: str
    log_entry: str
    visibility_risk: Literal["low", "medium", "high"] = "low"


class SecurityAlert(StrictModel):
    alert_id: str
    frame_id: str
    timestamp: str
    zone: str
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    rule_triggered: str
    message: str
    recommended_action: str
    rationale: str
    status: Literal["OPEN", "CONFIRMED", "WHITELISTED"] = "OPEN"


class MissionReport(StrictModel):
    one_sentence_summary: str
    total_frames: int
    analyzed_frames: int
    skipped_frames: int
    compute_saved_pct: float
    unique_entities: list[str]
    alerts_by_severity: dict[str, int]
