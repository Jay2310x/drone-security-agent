from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.agent_brain import DroneSecurityAgent
from src.indexer import FrameIndexer
from src.ingestion import create_injected_frame, extract_video_frames, load_simulated_patrol

try:
    from src.perception import _EXHAUSTED_MODELS
except ImportError:
    _EXHAUSTED_MODELS: set[str] = set()

from src.qa_engine import answer_followup, generate_mission_summary


ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="FlytBase Drone Security Analyst",
    page_icon="◈",
    layout="wide",
)

load_dotenv()
try:
    for key in ("GEMINI_API_KEY", "VLM_MODEL", "QA_MODEL"):
        if key in st.secrets:
            value = st.secrets[key]
            if isinstance(value, str) and value.strip():
                os.environ[key] = value.strip()
except Exception:
    pass


def init_session() -> None:
    defaults: dict[str, Any] = {
        "mission_run": False,
        "stats": None,
        "indexer": None,
        "agent": None,
        "alerts": [],
        "qa_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session()

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.25rem; padding-bottom: 2rem; max-width: 1400px;}
    [data-testid="stMetric"] {background: #131922; border: 1px solid #26303d; border-radius: 10px; padding: 12px;}
    .mission-banner {background: #131922; border-left: 4px solid #E5A00D; border-radius: 8px; padding: 14px 16px; margin: 8px 0 16px 0;}
    .severity-critical {color:#FF6B6B; font-weight:700;} .severity-warning {color:#E5A00D; font-weight:700;} .severity-info {color:#94A3B8; font-weight:700;}
    .action-badge {background:#1E2936; color:#E6EDF3; border:1px solid #3A4657; border-radius:999px; padding:3px 8px; font-size:.82rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("FlytBase Drone Security Analyst Agent")
st.caption("TACTICAL OPERATIONS / LIVE MISSION INTELLIGENCE")

with st.sidebar:
    st.header("Mission Controls")
    mode = st.selectbox(
        "Mission source",
        ["24h Patrol Simulation", "Bundled Drone Video (data/sample_drone_clip.mp4)", "Upload Custom Drone Video (.mp4)"],
    )
    uploaded = None
    if mode.startswith("Upload"):
        uploaded = st.file_uploader("Drone video", type=["mp4"])

    live_enabled = st.toggle(
        "Enable Live Gemini VLM/LLM",
        value=bool(os.getenv("GEMINI_API_KEY", "").strip()),
        help="Falls back to deterministic local analysis and summaries if unavailable.",
    )
    sample_fps = st.slider("Sample FPS", 0.25, 1.0, 0.5, 0.25)

    run_clicked = st.button("Run Mission Analysis", type="primary", use_container_width=True)

    st.divider()
    with st.expander("Live Emergency Event Injector", expanded=False):
        description = st.text_area("Description", "Unknown person climbing fence near north perimeter")
        zone = st.selectbox("Zone", ["main_gate", "garage", "north_perimeter", "driveway"])
        timestamp = st.text_input("Timestamp", "12:30")
        altitude = st.number_input("Altitude (m)", 0.0, 500.0, 25.0, 1.0)
        lighting = st.selectbox("Lighting", ["day", "dusk", "night"])
        battery = st.slider("Battery (%)", 0, 100, 80)
        inject_clicked = st.button("Inject Event", use_container_width=True)

    st.divider()
    st.markdown(
        """
        <div style="background:#131922;border:1px solid #263040;border-radius:8px;padding:12px 14px;line-height:1.55;">
            <div style="color:#E5A00D;font-size:0.72rem;font-weight:700;letter-spacing:0.12em;">BUILT BY</div>
            <div style="color:#f4f6f8;font-weight:600;margin:2px 0 6px;">Jay C. Suryawanshi</div>
            <div style="font-size:0.85rem;">
                <a href="https://github.com/Jay2310x" target="_blank" rel="noopener noreferrer" style="color:#E5A00D;text-decoration:none;">GitHub</a>
                <span style="color:#687386;"> · </span>
                <a href="https://www.linkedin.com/in/jay-suryawanshi/" target="_blank" rel="noopener noreferrer" style="color:#E5A00D;text-decoration:none;">LinkedIn</a>
            </div>
            <div style="color:#c4cbd5;font-size:0.82rem;margin-top:6px;">+91 8767318622</div>
            <div style="font-size:0.82rem;">
                <a href="mailto:jcsurya2002@gmail.com" style="color:#E5A00D;text-decoration:none;">jcsurya2002@gmail.com</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def run_mission() -> None:
    indexer = FrameIndexer(str(ROOT / "data" / "drone_index.db"))
    indexer.reset()
    agent = DroneSecurityAgent(indexer)

    if mode.startswith("24h"):
        frames = load_simulated_patrol(str(ROOT / "data" / "sim_patrol_24h.json"))
    else:
        video_path: str | None = None
        if mode.startswith("Bundled"):
            candidate = ROOT / "data" / "sample_drone_clip.mp4"
            if candidate.exists():
                video_path = str(candidate)
        elif uploaded is not None:
            suffix = Path(uploaded.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_video:
                temp_video.write(uploaded.getbuffer())
                video_path = temp_video.name

        if video_path is None:
            raise ValueError("No valid uploaded or bundled MP4 is available")
        frames = extract_video_frames(
            video_path,
            sample_fps=sample_fps,
            output_dir=str(ROOT / "data" / "extracted_frames"),
        )

    stats = agent.process_mission(frames, use_vlm=live_enabled)
    st.session_state.indexer = indexer
    st.session_state.agent = agent
    st.session_state.stats = stats
    st.session_state.alerts = indexer.get_all_alerts()
    st.session_state.mission_run = True


if run_clicked:
    try:
        with st.spinner("Processing mission evidence..."):
            run_mission()
        st.success("Mission analysis complete")
    except Exception as exc:
        st.error(f"Mission could not start: {exc}")

if inject_clicked:
    if st.session_state.agent is None or st.session_state.indexer is None:
        st.warning("Run a mission before injecting an event.")
    else:
        try:
            frame = create_injected_frame(
                description=description,
                zone=zone,
                timestamp=timestamp,
                altitude_m=float(altitude),
                lighting=lighting,
                battery_pct=int(battery),
            )
            injected = st.session_state.agent.process_mission([frame], use_vlm=live_enabled)
            st.session_state.alerts = st.session_state.indexer.get_all_alerts()

            base = st.session_state.stats
            total = int(base.get("total_frames", 0)) + int(injected.get("total_frames", 0))
            skipped = int(base.get("skipped_frames", 0)) + int(injected.get("skipped_frames", 0))
            base["total_frames"] = total
            base["skipped_frames"] = skipped
            base["analyzed_frames"] = total - skipped
            base["compute_saved_pct"] = 100.0 * skipped / total if total else 0.0
            entities = set(base.get("unique_entities", []))
            entities.update(injected.get("unique_entities", []))
            base["unique_entities"] = sorted(entities)
            base["one_sentence_summary"] = generate_mission_summary(
                st.session_state.indexer, base, use_llm=live_enabled
            )
            st.success("Emergency event indexed live")
        except Exception as exc:
            st.error(f"Injection failed: {exc}")

stats = st.session_state.stats
indexer: FrameIndexer | None = st.session_state.indexer

if not st.session_state.mission_run:
    st.info("Select a mission source, then run analysis to begin.")
    st.stop()

logs = indexer.get_all_logs() if indexer else []
alerts = st.session_state.alerts

critical_alerts = sum(str(a.get("severity")) == "CRITICAL" for a in alerts)
total_alerts = len(alerts)
metric_total = int(stats.get("total_frames", len(logs)))
metric_saved = float(stats.get("compute_saved_pct", 0.0))
metric_entities = len(stats.get("unique_entities", []))

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Frames Processed", f"{metric_total}")
kpi2.metric("Triage Compute Saved", f"{metric_saved:.1f}%")
kpi3.metric(
    label="Active Alerts (Crit / Total)",
    value=f"{critical_alerts} / {total_alerts}",
)
kpi4.metric("Unique Entities Tracked", f"{metric_entities}")

if _EXHAUSTED_MODELS:
    limited_models = ", ".join(sorted(_EXHAUSTED_MODELS))
    st.warning(
        f"Daily quota reached for {limited_models}; automatic failover/fallback is active."
    )

summary = generate_mission_summary(indexer, stats, use_llm=live_enabled)
st.markdown(f'<div class="mission-banner"><b>One-Sentence Mission Summary</b><br>{summary}</div>', unsafe_allow_html=True)

alert_tab, timeline_tab, forensic_tab, qa_tab = st.tabs(
    ["Live Alerts & Drone Actions", "Patrol Timeline & Telemetry", "Forensic Frame Index", "Analyst Q&A"]
)

with alert_tab:
    severity_rank = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}
    sorted_alerts = sorted(alerts, key=lambda a: (severity_rank.get(str(a.get("severity")), 3), str(a.get("timestamp", ""))))
    if not sorted_alerts:
        st.success("No alerts recorded.")

    for alert in sorted_alerts:
        severity = str(alert.get("severity", "INFO"))
        css = severity.lower()
        status = str(alert.get("status", "OPEN"))
        frame_id = str(alert.get("frame_id", ""))
        entity_signature = None
        for record in logs:
            if record.get("frame_id") == frame_id:
                signatures = [obj.get("entity_signature") for obj in record.get("objects", [])]
                entity_signature = next((sig for sig in signatures if sig), None)
                break

        st.markdown(
            f'<span class="severity-{css}">● {severity}</span>  '
            f'<b>{alert.get("timestamp", "")}</b> · {str(alert.get("zone", "")).replace("_", " ")} · '
            f'<span class="action-badge">{alert.get("recommended_action", "REVIEW")}</span>',
            unsafe_allow_html=True,
        )
        st.write(f"**{alert.get('rule_triggered', '')}** — {alert.get('message', '')}")
        st.caption(alert.get("rationale", ""))

        c1, c2, c3 = st.columns([1, 1, 3])
        alert_key = str(alert.get("alert_id", "unknown"))
        if c1.button("Confirm Threat", key=f"confirm-{alert_key}", use_container_width=True):
            indexer.record_feedback(alert_key, entity_signature, "CONFIRMED")
            alert["status"] = "CONFIRMED"
            st.session_state.alerts = sorted_alerts
        if c2.button("Whitelist Entity", key=f"white-{alert_key}", use_container_width=True):
            indexer.record_feedback(alert_key, entity_signature, "WHITELISTED")
            alert["status"] = "WHITELISTED"
            st.session_state.alerts = sorted_alerts
        status_color = {"OPEN": "slate", "CONFIRMED": "red", "WHITELISTED": "green"}.get(status, "slate")
        c3.markdown(f":{status_color}[{status}] " + (f"`{entity_signature}`" if entity_signature else ""))
        st.divider()

with timeline_tab:
    zone_filter = st.selectbox("Filter zone", ["All", "main_gate", "garage", "north_perimeter", "driveway"], key="timeline_zone")
    triage_filter = st.selectbox("Triage status", ["All", "Analyzed", "Skipped"], key="timeline_triage")
    time_filter = st.text_input("Timestamp contains", "", key="timeline_time")

    timeline = []
    for row in logs:
        if zone_filter != "All" and row.get("zone") != zone_filter:
            continue
        if triage_filter == "Analyzed" and row.get("skipped_by_triage"):
            continue
        if triage_filter == "Skipped" and not row.get("skipped_by_triage"):
            continue
        if time_filter and time_filter not in str(row.get("timestamp", "")):
            continue
        timeline.append(
            {
                "timestamp": row.get("timestamp"),
                "zone": row.get("zone"),
                "altitude": row.get("altitude_m"),
                "battery": row.get("battery_pct"),
                "lighting": row.get("lighting"),
                "triage status": "Skipped" if row.get("skipped_by_triage") else "Analyzed",
                "log entry": row.get("log_entry") or row.get("scene_summary"),
            }
        )

    st.dataframe(pd.DataFrame(timeline), use_container_width=True, hide_index=True)

    with_thumbnails = [row for row in logs if row.get("image_path")]
    if with_thumbnails:
        st.subheader("Frame Thumbnails")
        sample = with_thumbnails[-12:] if len(with_thumbnails) > 12 else with_thumbnails
        columns = st.columns(min(6, len(sample)))
        for index, row in enumerate(sample):
            with columns[index % len(columns)]:
                path = Path(str(row["image_path"]))
                if path.exists():
                    st.image(str(path), caption=f'{row.get("timestamp", "")} · {row.get("zone", "")}', use_container_width=True)

with forensic_tab:
    fc1, fc2, fc3, fc4 = st.columns(4)
    forensic_zone = fc1.selectbox("Zone", ["All", "main_gate", "garage", "north_perimeter", "driveway"], key="forensic_zone")
    object_label = fc2.selectbox("Object label", ["All", "vehicle", "person", "animal", "package", "unknown"], key="forensic_object")
    start_time = fc3.text_input("Start time (HH:MM[:SS])", "")
    end_time = fc4.text_input("End time (HH:MM[:SS])", "")

    structured = indexer.query_structured(
        zone=None if forensic_zone == "All" else forensic_zone,
        object_label=None if object_label == "All" else object_label,
        start_time=start_time.strip() or None,
        end_time=end_time.strip() or None,
    )
    forensic_display = pd.DataFrame(structured).drop(
        columns=["image_path"], errors="ignore"
    )
    st.dataframe(forensic_display, use_container_width=True, hide_index=True)

    st.subheader("Natural-Language Semantic Search")
    semantic_query = st.text_input("Search indexed frames", placeholder='show all blue truck events')
    if semantic_query:
        semantic_results = indexer.semantic_search(semantic_query, top_k=8)
        if semantic_results:
            for row in semantic_results:
                similarity = float(row.get("similarity", 0.0))
                st.markdown(f"**{row.get('timestamp')} · {row.get('zone')}** · `{similarity:.3f}`")
                st.write(row.get("log_entry") or row.get("scene_summary"))
                st.caption(f"[{row.get('frame_id')} | {row.get('timestamp')} | {row.get('zone')}]")
        else:
            st.caption("No semantic matches retrieved.")

with qa_tab:
    presets = [
        "What objects were in the video?",
        "Show all truck events and repeat visits",
        "What happened at the main gate after midnight and what did the drone recommend?",
    ]
    bp1, bp2, bp3 = st.columns(3)
    preset_selected = False
    if bp1.button(presets[0], use_container_width=True):
        st.session_state.qa_question = presets[0]
        preset_selected = True
    if bp2.button(presets[1], use_container_width=True):
        st.session_state.qa_question = presets[1]
        preset_selected = True
    if bp3.button(presets[2], use_container_width=True):
        st.session_state.qa_question = presets[2]
        preset_selected = True

    with st.form("analyst_qa_form", border=False):
        input_column, submit_column = st.columns([5, 1], vertical_alignment="bottom")
        with input_column:
            question = st.text_input(
                "Ask the mission analyst",
                key="qa_question",
                placeholder="What happened near the north perimeter?",
            )
        with submit_column:
            submitted = st.form_submit_button(
                "Ask", type="primary", width="stretch"
            )

    if (submitted or preset_selected) and question.strip():
        st.session_state.qa_result = answer_followup(
            question, indexer, use_llm=live_enabled
        )

    result = st.session_state.qa_result
    if result:
        st.markdown("### Answer")
        st.write(result["answer"])
        if result["citations"]:
            st.caption("Citations: " + " · ".join(result["citations"]))
