from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from .models import FrameAnalysis, SecurityAlert, TelemetryFrame


class FrameIndexer:
    """SQLite persistence and lightweight structured/semantic retrieval."""

    def __init__(self, db_path: str = "data/drone_index.db") -> None:
        self.db_path = db_path
        self._memory_connection: sqlite3.Connection | None = None
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        else:
            self._memory_connection = sqlite3.connect(":memory:")
            self._memory_connection.row_factory = sqlite3.Row
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = self._memory_connection or sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS frames (
                    frame_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    source_mode TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    altitude_m REAL NOT NULL,
                    battery_pct INTEGER NOT NULL,
                    lighting TEXT NOT NULL,
                    is_static INTEGER NOT NULL,
                    image_path TEXT,
                    raw_description TEXT
                );
                CREATE TABLE IF NOT EXISTS analyses (
                    frame_id TEXT PRIMARY KEY REFERENCES frames(frame_id) ON DELETE CASCADE,
                    skipped_by_triage INTEGER NOT NULL,
                    triage_diff_score REAL NOT NULL,
                    objects_json TEXT NOT NULL,
                    scene_summary TEXT NOT NULL,
                    log_entry TEXT NOT NULL,
                    visibility_risk TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    frame_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    rule_triggered TEXT NOT NULL,
                    message TEXT NOT NULL,
                    recommended_action TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS entity_ledger (
                    entity_signature TEXT PRIMARY KEY,
                    sighting_count INTEGER NOT NULL DEFAULT 0,
                    first_timestamp TEXT NOT NULL,
                    last_timestamp TEXT NOT NULL,
                    whitelisted INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS operator_feedback (
                    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id TEXT NOT NULL,
                    entity_signature TEXT,
                    status TEXT NOT NULL,
                    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_frames_zone_timestamp
                    ON frames(zone, timestamp);
                CREATE INDEX IF NOT EXISTS idx_alerts_timestamp
                    ON alerts(timestamp);
                """
            )

    def reset(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM operator_feedback")
            connection.execute("DELETE FROM alerts")
            connection.execute("DELETE FROM entity_ledger")
            connection.execute("DELETE FROM analyses")
            connection.execute("DELETE FROM frames")

    def index_frame(self, frame: TelemetryFrame, analysis: FrameAnalysis) -> None:
        if frame.frame_id != analysis.frame_id:
            raise ValueError("Frame and analysis frame_id values must match")
        with self._connect() as connection:
            connection.execute(
                """INSERT OR REPLACE INTO frames VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    frame.frame_id,
                    frame.timestamp,
                    frame.source_mode,
                    frame.zone,
                    frame.lat,
                    frame.lon,
                    frame.altitude_m,
                    frame.battery_pct,
                    frame.lighting,
                    int(frame.is_static),
                    frame.image_path,
                    frame.raw_description,
                ),
            )
            connection.execute(
                """INSERT OR REPLACE INTO analyses VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    analysis.frame_id,
                    int(analysis.skipped_by_triage),
                    analysis.triage_diff_score,
                    json.dumps([obj.model_dump(mode="json") for obj in analysis.objects]),
                    analysis.scene_summary,
                    analysis.log_entry,
                    analysis.visibility_risk,
                ),
            )
            for detected in analysis.objects:
                if detected.label not in ("vehicle", "person"):
                    continue
                connection.execute(
                    """INSERT INTO entity_ledger
                       (entity_signature, sighting_count, first_timestamp, last_timestamp)
                       VALUES (?, 1, ?, ?)
                       ON CONFLICT(entity_signature) DO UPDATE SET
                         sighting_count = entity_ledger.sighting_count + 1,
                         last_timestamp = excluded.last_timestamp""",
                    (detected.entity_signature, frame.timestamp, frame.timestamp),
                )

    def save_alert(self, alert: SecurityAlert) -> None:
        with self._connect() as connection:
            connection.execute(
                """INSERT OR REPLACE INTO alerts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    alert.alert_id,
                    alert.frame_id,
                    alert.timestamp,
                    alert.zone,
                    alert.severity,
                    alert.rule_triggered,
                    alert.message,
                    alert.recommended_action,
                    alert.rationale,
                    alert.status,
                ),
            )

    def record_feedback(
        self, alert_id: str, entity_signature: str | None, status: str
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO operator_feedback (alert_id, entity_signature, status)
                   VALUES (?, ?, ?)""",
                (alert_id, entity_signature, status),
            )
            if entity_signature:
                whitelisted = int(status.upper() == "WHITELISTED")
                connection.execute(
                    """INSERT INTO entity_ledger
                       (entity_signature, sighting_count, first_timestamp, last_timestamp, whitelisted)
                       VALUES (?, 0, '', '', ?)
                       ON CONFLICT(entity_signature) DO UPDATE SET whitelisted = excluded.whitelisted""",
                    (entity_signature, whitelisted),
                )

    def is_whitelisted(self, entity_signature: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT whitelisted FROM entity_ledger WHERE entity_signature = ?",
                (entity_signature,),
            ).fetchone()
        return bool(row and row["whitelisted"])

    def get_all_logs(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT f.*, a.skipped_by_triage, a.triage_diff_score,
                          a.objects_json, a.scene_summary, a.log_entry, a.visibility_risk
                   FROM frames f JOIN analyses a USING (frame_id)
                   ORDER BY f.rowid"""
            ).fetchall()
        return [self._analysis_record(row) for row in rows]

    def get_all_alerts(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM alerts ORDER BY rowid").fetchall()
        return [dict(row) for row in rows]

    def query_structured(
        self,
        zone: str | None = None,
        object_label: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        parameters: list[str] = []
        if zone is not None:
            clauses.append("f.zone = ?")
            parameters.append(zone)
        if start_time is not None:
            is_minute = re.fullmatch(r"\d{2}:\d{2}", start_time) is not None
            clauses.append("substr(f.timestamp, 1, 5) >= ?" if is_minute else "f.timestamp >= ?")
            parameters.append(start_time if is_minute else start_time)
        if end_time is not None:
            is_minute = re.fullmatch(r"\d{2}:\d{2}", end_time) is not None
            clauses.append("substr(f.timestamp, 1, 5) <= ?" if is_minute else "f.timestamp <= ?")
            parameters.append(end_time)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as connection:
            rows = connection.execute(
                f"""SELECT f.*, a.skipped_by_triage, a.triage_diff_score,
                           a.objects_json, a.scene_summary, a.log_entry, a.visibility_risk
                    FROM frames f JOIN analyses a USING (frame_id)
                    {where} ORDER BY f.timestamp, f.rowid""",
                parameters,
            ).fetchall()
        records = [self._analysis_record(row) for row in rows]
        if object_label is not None:
            records = [
                record
                for record in records
                if any(obj["label"] == object_label for obj in record["objects"])
            ]
        return records

    def semantic_search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if top_k <= 0 or not query.strip():
            return []
        import numpy as np

        documents = self.get_all_logs()
        if not documents:
            return []
        tokenized = [self._tokens(self._searchable_text(row)) for row in documents]
        query_tokens = self._tokens(query)
        vocabulary = sorted(set(query_tokens).union(*(set(tokens) for tokens in tokenized)))
        if not vocabulary:
            return []
        positions = {term: index for index, term in enumerate(vocabulary)}
        matrix = np.zeros((len(documents), len(vocabulary)), dtype=np.float64)
        for row_index, tokens in enumerate(tokenized):
            for token in tokens:
                matrix[row_index, positions[token]] += 1.0
        query_vector = np.zeros(len(vocabulary), dtype=np.float64)
        for token in query_tokens:
            query_vector[positions[token]] += 1.0

        document_frequency = (matrix > 0).sum(axis=0)
        inverse_document_frequency = np.log((len(documents) + 1) / (document_frequency + 1)) + 1.0
        matrix *= inverse_document_frequency
        query_vector *= inverse_document_frequency
        norms = np.linalg.norm(matrix, axis=1)
        query_norm = float(np.linalg.norm(query_vector))
        if query_norm == 0:
            return []
        similarities = matrix @ query_vector / np.maximum(norms * query_norm, 1e-12)
        ranked = sorted(
            ((float(score), index) for index, score in enumerate(similarities) if score > 0),
            reverse=True,
        )[:top_k]
        return [{**documents[index], "similarity": score} for score, index in ranked]

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    @staticmethod
    def _searchable_text(record: dict[str, Any]) -> str:
        signatures = " ".join(obj["entity_signature"] for obj in record["objects"])
        return " ".join(
            (record["scene_summary"], record["log_entry"], record["zone"], signatures)
        )

    @staticmethod
    def _analysis_record(row: sqlite3.Row) -> dict[str, Any]:
        record = dict(row)
        record["is_static"] = bool(record["is_static"])
        record["skipped_by_triage"] = bool(record["skipped_by_triage"])
        record["objects"] = json.loads(record.pop("objects_json"))
        return record
