from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from app.models import (
    Citation,
    CitationValidation,
    Evidence,
    HarnessEvent,
    RunInfo,
    SessionSummary,
    utc_now,
)


class SessionOwnershipError(PermissionError):
    pass


class SQLiteStore:
    """Small append-oriented state store suitable for a single-process harness."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = RLock()
        self._initialize()

    def _initialize(self) -> None:
        with self._lock, self._connection:
            self._connection.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA foreign_keys=ON;

                CREATE TABLE IF NOT EXISTS threads (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT 'anonymous',
                    title TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT UNIQUE NOT NULL,
                    thread_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(thread_id) REFERENCES threads(id)
                );

                CREATE INDEX IF NOT EXISTS events_thread_sequence
                    ON events(thread_id, sequence);

                CREATE TABLE IF NOT EXISTS evidence (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(thread_id) REFERENCES threads(id)
                );

                CREATE INDEX IF NOT EXISTS evidence_thread_run
                    ON evidence(thread_id, run_id);

                CREATE TABLE IF NOT EXISTS answers (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    raw_answer TEXT NOT NULL,
                    rendered_answer TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    validation_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(thread_id) REFERENCES threads(id)
                );

                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    answer_id TEXT,
                    error_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(thread_id) REFERENCES threads(id)
                );

                CREATE INDEX IF NOT EXISTS runs_thread_created
                    ON runs(thread_id, created_at);
                """
            )

            columns = {
                row["name"]
                for row in self._connection.execute("PRAGMA table_info(threads)").fetchall()
            }
            if "user_id" not in columns:
                self._connection.execute(
                    "ALTER TABLE threads ADD COLUMN user_id TEXT NOT NULL DEFAULT 'anonymous'"
                )
            if "title" not in columns:
                self._connection.execute("ALTER TABLE threads ADD COLUMN title TEXT")
            stale_runs = self._connection.execute(
                "SELECT id, thread_id FROM runs WHERE status IN ('queued', 'running')"
            ).fetchall()
            interrupted_at = utc_now().isoformat()
            self._connection.execute(
                """
                UPDATE runs SET status='interrupted', updated_at=?
                WHERE status IN ('queued', 'running')
                """,
                (interrupted_at,),
            )
            for run in stale_runs:
                self._connection.execute(
                    """
                    INSERT INTO events(id, thread_id, run_id, type, payload_json, created_at)
                    VALUES (?, ?, ?, 'run_failed', ?, ?)
                    """,
                    (
                        f"evt_{uuid4().hex}",
                        run["thread_id"],
                        run["id"],
                        json.dumps(
                            {
                                "error_type": "RunInterrupted",
                                "message": "The server restarted before this run completed.",
                            }
                        ),
                        interrupted_at,
                    ),
                )

    def ensure_thread(self, thread_id: str, user_id: str | None = None) -> None:
        now = utc_now().isoformat()
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT user_id FROM threads WHERE id=?", (thread_id,)
            ).fetchone()
            if row is None:
                self._connection.execute(
                    """
                    INSERT INTO threads(id, user_id, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (thread_id, user_id or "anonymous", now, now),
                )
                return
            if user_id is not None and row["user_id"] != user_id:
                raise SessionOwnershipError(
                    f'Session "{thread_id}" belongs to a different user'
                )
            self._connection.execute(
                "UPDATE threads SET updated_at=? WHERE id=?", (now, thread_id)
            )

    def create_run(
        self,
        *,
        run_id: str,
        session_id: str,
        user_id: str,
        message: str,
    ) -> RunInfo:
        self.ensure_thread(session_id, user_id)
        now = utc_now().isoformat()
        title = " ".join(message.split())[:80] or None
        with self._lock, self._connection:
            self._connection.execute(
                "UPDATE threads SET title=COALESCE(title, ?), updated_at=? WHERE id=?",
                (title, now, session_id),
            )
            self._connection.execute(
                """
                INSERT INTO runs(id, thread_id, user_id, status, created_at, updated_at)
                VALUES (?, ?, ?, 'queued', ?, ?)
                """,
                (run_id, session_id, user_id, now, now),
            )
        run = self.get_run(run_id, user_id=user_id)
        if run is None:
            raise RuntimeError(f'Failed to create run "{run_id}"')
        return run

    def update_run(
        self,
        run_id: str,
        *,
        status: str,
        answer_id: str | None = None,
        error: dict[str, Any] | None = None,
    ) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                """
                UPDATE runs
                SET status=?, answer_id=COALESCE(?, answer_id), error_json=?, updated_at=?
                WHERE id=?
                """,
                (
                    status,
                    answer_id,
                    json.dumps(error, ensure_ascii=False) if error is not None else None,
                    utc_now().isoformat(),
                    run_id,
                ),
            )

    def get_run(self, run_id: str, *, user_id: str | None = None) -> RunInfo | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM runs WHERE id=?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        if user_id is not None and row["user_id"] != user_id:
            raise SessionOwnershipError(f'Run "{run_id}" belongs to a different user')
        return RunInfo(
            run_id=row["id"],
            session_id=row["thread_id"],
            user_id=row["user_id"],
            status=row["status"],
            answer_id=row["answer_id"],
            error=json.loads(row["error_json"]) if row["error_json"] else None,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_session(self, session_id: str, *, user_id: str) -> SessionSummary | None:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT t.*, COALESCE(MAX(e.sequence), 0) AS last_event_seq
                FROM threads t LEFT JOIN events e ON e.thread_id=t.id
                WHERE t.id=? GROUP BY t.id
                """,
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        if row["user_id"] != user_id:
            raise SessionOwnershipError(
                f'Session "{session_id}" belongs to a different user'
            )
        return SessionSummary(
            session_id=row["id"],
            user_id=row["user_id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_event_seq=row["last_event_seq"],
        )

    def list_sessions(self, user_id: str, limit: int = 50) -> list[SessionSummary]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT t.*, COALESCE(MAX(e.sequence), 0) AS last_event_seq
                FROM threads t LEFT JOIN events e ON e.thread_id=t.id
                WHERE t.user_id=? GROUP BY t.id
                ORDER BY t.updated_at DESC LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [
            SessionSummary(
                session_id=row["id"],
                user_id=row["user_id"],
                title=row["title"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                last_event_seq=row["last_event_seq"],
            )
            for row in rows
        ]

    def append_event(self, event: HarnessEvent) -> int:
        self.ensure_thread(event.thread_id)
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                INSERT INTO events(id, thread_id, run_id, type, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    event.id,
                    event.thread_id,
                    event.run_id,
                    event.type,
                    json.dumps(event.payload, ensure_ascii=False),
                    event.created_at.isoformat(),
                ),
            )
            sequence = int(cursor.lastrowid)
        event.seq = sequence
        event.session_id = event.thread_id
        return sequence

    def save_evidence(self, thread_id: str, run_id: str, evidence: Evidence) -> None:
        self.ensure_thread(thread_id)
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT OR REPLACE INTO evidence(
                    id, thread_id, run_id, evidence_json, content_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    evidence.id,
                    thread_id,
                    run_id,
                    evidence.model_dump_json(),
                    evidence.content_hash,
                    evidence.retrieved_at.isoformat(),
                ),
            )

    def get_evidence(self, evidence_ids: list[str]) -> dict[str, Evidence]:
        if not evidence_ids:
            return {}
        placeholders = ",".join("?" for _ in evidence_ids)
        with self._lock:
            rows = self._connection.execute(
                f"SELECT id, evidence_json FROM evidence WHERE id IN ({placeholders})",
                evidence_ids,
            ).fetchall()
        return {
            row["id"]: Evidence.model_validate_json(row["evidence_json"]) for row in rows
        }

    def get_run_evidence(self, thread_id: str, run_id: str) -> dict[str, Evidence]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT id, evidence_json FROM evidence WHERE thread_id=? AND run_id=?",
                (thread_id, run_id),
            ).fetchall()
        return {
            row["id"]: Evidence.model_validate_json(row["evidence_json"]) for row in rows
        }

    def save_answer(
        self,
        *,
        answer_id: str,
        thread_id: str,
        run_id: str,
        raw_answer: str,
        rendered_answer: str,
        citations: list[Citation],
        validation: CitationValidation,
    ) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO answers(
                    id, thread_id, run_id, raw_answer, rendered_answer,
                    citations_json, validation_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    answer_id,
                    thread_id,
                    run_id,
                    raw_answer,
                    rendered_answer,
                    json.dumps([item.model_dump(mode="json") for item in citations], ensure_ascii=False),
                    validation.model_dump_json(),
                    utc_now().isoformat(),
                ),
            )

    def get_answer(self, answer_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM answers WHERE id=?", (answer_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "thread_id": row["thread_id"],
            "run_id": row["run_id"],
            "raw_answer": row["raw_answer"],
            "rendered_answer": row["rendered_answer"],
            "citations": [Citation.model_validate(item) for item in json.loads(row["citations_json"])],
            "validation": CitationValidation.model_validate_json(row["validation_json"]),
        }

    def conversation_history(self, thread_id: str, limit: int = 12) -> list[dict[str, str]]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT type, payload_json FROM events
                WHERE thread_id=? AND type IN ('user_message', 'answer_completed')
                ORDER BY sequence DESC LIMIT ?
                """,
                (thread_id, limit),
            ).fetchall()
        history: list[dict[str, str]] = []
        for row in reversed(rows):
            payload = json.loads(row["payload_json"])
            if row["type"] == "user_message":
                history.append({"role": "user", "content": payload.get("message", "")})
            else:
                history.append({"role": "assistant", "content": payload.get("answer", "")})
        return history

    def list_events(
        self,
        thread_id: str,
        limit: int = 200,
        *,
        after_sequence: int = 0,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if user_id is not None:
            session = self.get_session(thread_id, user_id=user_id)
            if session is None:
                return []
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT id, run_id, type, payload_json, created_at, sequence
                FROM events WHERE thread_id=? AND sequence>?
                ORDER BY sequence ASC LIMIT ?
                """,
                (thread_id, after_sequence, limit),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "seq": row["sequence"],
                "session_id": thread_id,
                "thread_id": thread_id,
                "run_id": row["run_id"],
                "type": row["type"],
                "payload": json.loads(row["payload_json"]),
                "created_at": row["created_at"],
                "sequence": row["sequence"],
            }
            for row in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._connection.close()
