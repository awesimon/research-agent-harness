from __future__ import annotations

import json
import math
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
    OutputText,
    RunInfo,
    SessionSummary,
    WorkspaceSummary,
    KnowledgeBaseSummary,
    KnowledgeFileSummary,
    IngestionProgress,
    KnowledgeChunk,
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

                CREATE TABLE IF NOT EXISTS workspaces (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    position INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, path)
                );

                CREATE INDEX IF NOT EXISTS workspaces_user_position
                    ON workspaces(user_id, position);

                CREATE TABLE IF NOT EXISTS knowledge_bases (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, name)
                );
                CREATE INDEX IF NOT EXISTS knowledge_bases_user ON knowledge_bases(user_id, updated_at);

                CREATE TABLE IF NOT EXISTS knowledge_files (
                    id TEXT PRIMARY KEY,
                    knowledge_base_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    storage_path TEXT NOT NULL,
                    markdown_path TEXT,
                    parsed_markdown TEXT NOT NULL DEFAULT '',
                    checksum TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    parse_progress INTEGER NOT NULL DEFAULT 0,
                    vector_progress INTEGER NOT NULL DEFAULT 0,
                    error_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(knowledge_base_id) REFERENCES knowledge_bases(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS knowledge_files_kb ON knowledge_files(knowledge_base_id, created_at);

                CREATE TABLE IF NOT EXISTS knowledge_chunks (
                    id TEXT PRIMARY KEY,
                    file_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(file_id) REFERENCES knowledge_files(id) ON DELETE CASCADE,
                    UNIQUE(file_id, chunk_index)
                );

                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    id TEXT PRIMARY KEY,
                    file_id TEXT NOT NULL UNIQUE,
                    phase TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    processed_units INTEGER NOT NULL DEFAULT 0,
                    total_units INTEGER NOT NULL DEFAULT 0,
                    current_message TEXT NOT NULL DEFAULT '',
                    error_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(file_id) REFERENCES knowledge_files(id) ON DELETE CASCADE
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
                    output_json TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    validation_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(thread_id) REFERENCES threads(id)
                );

                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL DEFAULT 0,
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
            if "workspace_id" not in columns:
                # Existing conversations intentionally migrate to NULL: they are
                # shown in the Recent bucket until the user starts a project chat.
                self._connection.execute("ALTER TABLE threads ADD COLUMN workspace_id TEXT")
            if "workspace_position" not in columns:
                self._connection.execute(
                    "ALTER TABLE threads ADD COLUMN workspace_position INTEGER NOT NULL DEFAULT 0"
                )
            answer_columns = {
                row["name"]
                for row in self._connection.execute("PRAGMA table_info(answers)").fetchall()
            }
            if "output_json" not in answer_columns:
                self._connection.execute(
                    "ALTER TABLE answers ADD COLUMN output_json TEXT NOT NULL "
                    "DEFAULT '{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}'"
                )
            run_columns = {
                row["name"]
                for row in self._connection.execute("PRAGMA table_info(runs)").fetchall()
            }
            if "turn_index" not in run_columns:
                self._connection.execute(
                    "ALTER TABLE runs ADD COLUMN turn_index INTEGER NOT NULL DEFAULT 0"
                )
                thread_rows = self._connection.execute(
                    "SELECT DISTINCT thread_id FROM runs"
                ).fetchall()
                for thread in thread_rows:
                    run_rows = self._connection.execute(
                        """
                        SELECT rowid FROM runs WHERE thread_id=?
                        ORDER BY created_at ASC, rowid ASC
                        """,
                        (thread["thread_id"],),
                    ).fetchall()
                    for turn_index, run in enumerate(run_rows):
                        self._connection.execute(
                            "UPDATE runs SET turn_index=? WHERE rowid=?",
                            (turn_index, run["rowid"]),
                        )
            self._connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS runs_thread_turn
                ON runs(thread_id, turn_index)
                """
            )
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
            self._repair_noncanonical_citation_outputs()

    def _repair_noncanonical_citation_outputs(self) -> None:
        """Recompile persisted citation output through the canonical decoder."""
        from app.harness.citations import CitationCompiler, CitationSource

        rows = self._connection.execute(
            """
            SELECT id, run_id, raw_answer, rendered_answer FROM answers
            WHERE raw_answer LIKE '%[cite]turn%'
               OR raw_answer LIKE '%[](cite turn%'
               OR raw_answer LIKE '%(cite:%'
               OR raw_answer LIKE '%（cite:%'
            """
        ).fetchall()
        compiler = CitationCompiler()
        for row in rows:
            evidence_rows = self._connection.execute(
                "SELECT id, evidence_json FROM evidence WHERE run_id=?",
                (row["run_id"],),
            ).fetchall()
            evidence = {
                item["id"]: Evidence.model_validate_json(item["evidence_json"])
                for item in evidence_rows
            }
            source_map: dict[str, CitationSource] = {}
            tool_events = self._connection.execute(
                "SELECT payload_json FROM events WHERE run_id=? AND type='tool_result'",
                (row["run_id"],),
            ).fetchall()
            for event in tool_events:
                payload = json.loads(event["payload_json"])
                source_ids = payload.get("citation_source_ids") or []
                evidence_ids = payload.get("evidence_ids") or []
                for source_id, evidence_id in zip(source_ids, evidence_ids, strict=False):
                    item = evidence.get(evidence_id)
                    if item is not None:
                        source_map[source_id] = CitationSource(
                            source_id=source_id, evidence=item
                        )
            compiled = compiler.compile(row["raw_answer"], source_map)
            if compiled.output_text.text == row["rendered_answer"]:
                continue
            citations_payload = [
                item.model_dump(mode="json") for item in compiled.citations
            ]
            validation_payload = compiled.validation.model_dump(mode="json")
            output_payload = compiled.output_text.model_dump(mode="json")
            self._connection.execute(
                """
                UPDATE answers
                SET rendered_answer=?, output_json=?, citations_json=?, validation_json=?
                WHERE id=?
                """,
                (
                    compiled.output_text.text,
                    json.dumps(output_payload, ensure_ascii=False),
                    json.dumps(citations_payload, ensure_ascii=False),
                    json.dumps(validation_payload, ensure_ascii=False),
                    row["id"],
                ),
            )
            answer_events = self._connection.execute(
                """
                SELECT sequence, payload_json FROM events
                WHERE run_id=? AND type IN ('answer_completed', 'run_completed')
                """,
                (row["run_id"],),
            ).fetchall()
            for event in answer_events:
                payload = json.loads(event["payload_json"])
                if payload.get("answer_id") != row["id"]:
                    continue
                payload["content"] = [output_payload]
                payload["citations"] = citations_payload
                payload["validation"] = validation_payload
                self._connection.execute(
                    "UPDATE events SET payload_json=? WHERE sequence=?",
                    (
                        json.dumps(payload, ensure_ascii=False),
                        event["sequence"],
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
        workspace_id: str | None = None,
    ) -> RunInfo:
        self.ensure_thread(session_id, user_id)
        now = utc_now().isoformat()
        title = " ".join(message.split())[:80] or None
        with self._lock, self._connection:
            turn_index = int(
                self._connection.execute(
                    """
                    SELECT COALESCE(MAX(turn_index), -1) + 1 AS value
                    FROM runs WHERE thread_id=?
                    """,
                    (session_id,),
                ).fetchone()["value"]
            )
            if workspace_id is not None:
                workspace = self._connection.execute(
                    "SELECT id FROM workspaces WHERE id=? AND user_id=?",
                    (workspace_id, user_id),
                ).fetchone()
                if workspace is None:
                    raise SessionOwnershipError(
                        f'Workspace "{workspace_id}" does not exist for this user'
                    )
                current = self._connection.execute(
                    "SELECT workspace_id FROM threads WHERE id=?", (session_id,)
                ).fetchone()["workspace_id"]
                if current != workspace_id:
                    next_position = self._connection.execute(
                        """
                        SELECT COALESCE(MAX(workspace_position), -1) + 1 AS value
                        FROM threads WHERE user_id=? AND workspace_id=?
                        """,
                        (user_id, workspace_id),
                    ).fetchone()["value"]
                    self._connection.execute(
                        "UPDATE threads SET workspace_id=?, workspace_position=? WHERE id=?",
                        (workspace_id, next_position, session_id),
                    )
                self._connection.execute(
                    "UPDATE workspaces SET updated_at=? WHERE id=?",
                    (now, workspace_id),
                )
            self._connection.execute(
                "UPDATE threads SET title=COALESCE(title, ?), updated_at=? WHERE id=?",
                (title, now, session_id),
            )
            self._connection.execute(
                """
                INSERT INTO runs(
                    id, thread_id, user_id, turn_index, status, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, 'queued', ?, ?)
                """,
                (run_id, session_id, user_id, turn_index, now, now),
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

    def fail_run(self, run_id: str, *, error: dict[str, Any]) -> int | None:
        """Mark a run failed and durably append exactly one run_failed event.

        Returns False when the run is already terminal. This keeps the durable
        status and event log consistent when an exception escapes the harness
        after it has emitted its own events.
        """
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT thread_id, status FROM runs WHERE id=?", (run_id,)
            ).fetchone()
            if row is None:
                return None
            if row["status"] in {"completed", "failed", "cancelled", "interrupted"}:
                return None
            now = utc_now().isoformat()
            self._connection.execute(
                "UPDATE runs SET status='failed', error_json=?, updated_at=? WHERE id=?",
                (json.dumps(error, ensure_ascii=False), now, run_id),
            )
            event = HarnessEvent(
                thread_id=row["thread_id"],
                session_id=row["thread_id"],
                run_id=run_id,
                type="run_failed",
                payload=error,
            )
            self._connection.execute(
                "INSERT INTO events(id, thread_id, run_id, type, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (event.id, event.thread_id, run_id, event.type, json.dumps(error, ensure_ascii=False), now),
            )
            event.seq = int(self._connection.execute("SELECT last_insert_rowid()").fetchone()[0])
        return event.seq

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
            turn_index=row["turn_index"],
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
                SELECT t.*,
                    COALESCE((
                        SELECT MAX(e.sequence) FROM events e WHERE e.thread_id=t.id
                    ), 0) AS last_event_seq,
                    active.id AS active_run_id,
                    active.turn_index AS active_run_turn
                FROM threads t
                LEFT JOIN runs active ON active.id=(
                    SELECT r.id FROM runs r
                    WHERE r.thread_id=t.id AND r.status IN ('queued', 'running')
                    ORDER BY r.turn_index DESC LIMIT 1
                )
                WHERE t.id=?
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
            workspace_id=row["workspace_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_event_seq=row["last_event_seq"],
            running=row["active_run_id"] is not None,
            active_run_id=row["active_run_id"],
            active_run_turn=row["active_run_turn"],
        )

    def list_sessions(self, user_id: str, limit: int = 50) -> list[SessionSummary]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT t.*,
                    COALESCE((
                        SELECT MAX(e.sequence) FROM events e WHERE e.thread_id=t.id
                    ), 0) AS last_event_seq,
                    active.id AS active_run_id,
                    active.turn_index AS active_run_turn
                FROM threads t
                LEFT JOIN runs active ON active.id=(
                    SELECT r.id FROM runs r
                    WHERE r.thread_id=t.id AND r.status IN ('queued', 'running')
                    ORDER BY r.turn_index DESC LIMIT 1
                )
                WHERE t.user_id=?
                ORDER BY t.updated_at DESC LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [
            SessionSummary(
                session_id=row["id"],
                user_id=row["user_id"],
                title=row["title"],
                workspace_id=row["workspace_id"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                last_event_seq=row["last_event_seq"],
                running=row["active_run_id"] is not None,
                active_run_id=row["active_run_id"],
                active_run_turn=row["active_run_turn"],
            )
            for row in rows
        ]

    def list_workspaces(self, user_id: str) -> list[WorkspaceSummary]:
        with self._lock:
            workspaces = self._connection.execute(
                """
                SELECT * FROM workspaces WHERE user_id=?
                ORDER BY position ASC, created_at ASC
                """,
                (user_id,),
            ).fetchall()
            memberships = self._connection.execute(
                """
                SELECT id, workspace_id FROM threads
                WHERE user_id=? AND workspace_id IS NOT NULL
                ORDER BY workspace_position ASC, updated_at DESC
                """,
                (user_id,),
            ).fetchall()
        session_ids: dict[str, list[str]] = {}
        for row in memberships:
            session_ids.setdefault(row["workspace_id"], []).append(row["id"])
        return [
            WorkspaceSummary(
                workspace_id=row["id"],
                user_id=row["user_id"],
                path=row["path"],
                title=row["title"],
                session_ids=session_ids.get(row["id"], []),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in workspaces
        ]

    def create_workspace(self, *, user_id: str, path: str, title: str) -> tuple[WorkspaceSummary, bool]:
        now = utc_now().isoformat()
        with self._lock, self._connection:
            existing = self._connection.execute(
                "SELECT id FROM workspaces WHERE user_id=? AND path=?",
                (user_id, path),
            ).fetchone()
            created = existing is None
            if existing is None:
                workspace_id = f"ws_{uuid4().hex}"
                next_position = self._connection.execute(
                    "SELECT COALESCE(MAX(position), -1) + 1 AS value FROM workspaces WHERE user_id=?",
                    (user_id,),
                ).fetchone()["value"]
                self._connection.execute(
                    """
                    INSERT INTO workspaces(id, user_id, path, title, position, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (workspace_id, user_id, path, title, next_position, now, now),
                )
            else:
                workspace_id = existing["id"]
        workspace = next(
            item for item in self.list_workspaces(user_id) if item.workspace_id == workspace_id
        )
        return workspace, created

    def create_project_group(self, *, user_id: str, title: str) -> tuple[WorkspaceSummary, bool]:
        """Create a SaaS project grouping without binding it to a local directory.

        The workspace registry remains the durable grouping primitive used by
        the Cordis client. A virtual path preserves its wire contract while
        keeping the local-workspace implementation available for a future UI.
        """
        now = utc_now().isoformat()
        with self._lock, self._connection:
            existing = self._connection.execute(
                "SELECT id FROM workspaces WHERE user_id=? AND title=?",
                (user_id, title),
            ).fetchone()
            created = existing is None
            if existing is None:
                workspace_id = f"ws_{uuid4().hex}"
                next_position = self._connection.execute(
                    "SELECT COALESCE(MAX(position), -1) + 1 AS value FROM workspaces WHERE user_id=?",
                    (user_id,),
                ).fetchone()["value"]
                self._connection.execute(
                    """
                    INSERT INTO workspaces(id, user_id, path, title, position, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (workspace_id, user_id, f"project://{workspace_id}", title, next_position, now, now),
                )
            else:
                workspace_id = existing["id"]
        workspace = next(
            item for item in self.list_workspaces(user_id) if item.workspace_id == workspace_id
        )
        return workspace, created

    def rename_workspace(self, *, workspace_id: str, user_id: str, title: str) -> WorkspaceSummary:
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT id FROM workspaces WHERE id=? AND user_id=?",
                (workspace_id, user_id),
            ).fetchone()
            if row is None:
                raise SessionOwnershipError(f'Workspace "{workspace_id}" does not exist for this user')
            conflict = self._connection.execute(
                "SELECT id FROM workspaces WHERE user_id=? AND title=? AND id<>?",
                (user_id, title, workspace_id),
            ).fetchone()
            if conflict is not None:
                raise ValueError(f'A workspace named "{title}" already exists')
            self._connection.execute(
                "UPDATE workspaces SET title=?, updated_at=? WHERE id=?",
                (title, utc_now().isoformat(), workspace_id),
            )
        return next(item for item in self.list_workspaces(user_id) if item.workspace_id == workspace_id)

    def delete_workspace(self, *, workspace_id: str, user_id: str) -> None:
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT id FROM workspaces WHERE id=? AND user_id=?",
                (workspace_id, user_id),
            ).fetchone()
            if row is None:
                raise SessionOwnershipError(f'Workspace "{workspace_id}" does not exist for this user')
            self._connection.execute(
                "UPDATE threads SET workspace_id=NULL, workspace_position=0 WHERE workspace_id=? AND user_id=?",
                (workspace_id, user_id),
            )
            self._connection.execute("DELETE FROM workspaces WHERE id=?", (workspace_id,))

    def reorder_workspaces(self, *, user_id: str, workspace_ids: list[str]) -> list[str]:
        with self._lock, self._connection:
            actual = [
                row["id"] for row in self._connection.execute(
                    "SELECT id FROM workspaces WHERE user_id=? ORDER BY position ASC, created_at ASC",
                    (user_id,),
                ).fetchall()
            ]
            if set(actual) != set(workspace_ids) or len(actual) != len(workspace_ids):
                raise ValueError("workspace order must contain every workspace exactly once")
            now = utc_now().isoformat()
            for position, workspace_id in enumerate(workspace_ids):
                self._connection.execute(
                    "UPDATE workspaces SET position=?, updated_at=? WHERE id=?",
                    (position, now, workspace_id),
                )
        return workspace_ids

    def reorder_workspace_sessions(
        self, *, workspace_id: str, user_id: str, session_ids: list[str]
    ) -> WorkspaceSummary:
        with self._lock, self._connection:
            actual = [
                row["id"] for row in self._connection.execute(
                    "SELECT id FROM threads WHERE user_id=? AND workspace_id=?",
                    (user_id, workspace_id),
                ).fetchall()
            ]
            if set(actual) != set(session_ids) or len(actual) != len(session_ids):
                raise ValueError("session order must contain every workspace session exactly once")
            for position, session_id in enumerate(session_ids):
                self._connection.execute(
                    "UPDATE threads SET workspace_position=? WHERE id=?",
                    (position, session_id),
                )
            self._connection.execute(
                "UPDATE workspaces SET updated_at=? WHERE id=? AND user_id=?",
                (utc_now().isoformat(), workspace_id, user_id),
            )
        return next(item for item in self.list_workspaces(user_id) if item.workspace_id == workspace_id)

    @staticmethod
    def _knowledge_file_from_row(row: sqlite3.Row, chunk_count: int = 0) -> KnowledgeFileSummary:
        return KnowledgeFileSummary(
            id=row["id"], knowledge_base_id=row["knowledge_base_id"], user_id=row["user_id"],
            original_filename=row["original_filename"], content_type=row["content_type"],
            size=row["size"], checksum=row["checksum"], status=row["status"],
            parse_progress=row["parse_progress"], vector_progress=row["vector_progress"],
            error=json.loads(row["error_json"]) if row["error_json"] else None,
            chunk_count=chunk_count, created_at=row["created_at"], updated_at=row["updated_at"],
        )

    def create_knowledge_base(self, *, user_id: str, name: str, description: str = "") -> KnowledgeBaseSummary:
        name = name.strip()
        if not name:
            raise ValueError("Knowledge base name must not be blank")
        now = utc_now().isoformat(); kb_id = f"kb_{uuid4().hex}"
        with self._lock, self._connection:
            try:
                self._connection.execute(
                    "INSERT INTO knowledge_bases(id,user_id,name,description,created_at,updated_at) VALUES(?,?,?,?,?,?)",
                    (kb_id, user_id, name.strip(), description, now, now),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("Knowledge base name already exists") from exc
        return self.get_knowledge_base(kb_id, user_id=user_id)  # type: ignore[return-value]

    def list_knowledge_bases(self, user_id: str) -> list[KnowledgeBaseSummary]:
        with self._lock:
            rows = self._connection.execute("""
                SELECT b.*, COUNT(f.id) AS file_count FROM knowledge_bases b
                LEFT JOIN knowledge_files f ON f.knowledge_base_id=b.id
                WHERE b.user_id=? GROUP BY b.id ORDER BY b.updated_at DESC
            """, (user_id,)).fetchall()
        return [KnowledgeBaseSummary(id=r["id"], user_id=r["user_id"], name=r["name"], description=r["description"], status=r["status"], file_count=r["file_count"], created_at=r["created_at"], updated_at=r["updated_at"]) for r in rows]

    def get_knowledge_base(self, kb_id: str, *, user_id: str) -> KnowledgeBaseSummary | None:
        with self._lock:
            row = self._connection.execute("""
                SELECT b.*, COUNT(f.id) AS file_count FROM knowledge_bases b
                LEFT JOIN knowledge_files f ON f.knowledge_base_id=b.id
                WHERE b.id=? AND b.user_id=? GROUP BY b.id
            """, (kb_id, user_id)).fetchone()
        if row is None: return None
        return KnowledgeBaseSummary(id=row["id"], user_id=row["user_id"], name=row["name"], description=row["description"], status=row["status"], file_count=row["file_count"], created_at=row["created_at"], updated_at=row["updated_at"])

    def update_knowledge_base(self, kb_id: str, *, user_id: str, name: str | None = None, description: str | None = None, status: str | None = None) -> KnowledgeBaseSummary | None:
        current = self.get_knowledge_base(kb_id, user_id=user_id)
        if current is None: return None
        if name is not None:
            name = name.strip()
            if not name:
                raise ValueError("Knowledge base name must not be blank")
        now = utc_now().isoformat()
        with self._lock, self._connection:
            try:
                self._connection.execute("""UPDATE knowledge_bases SET name=?, description=?, status=?, updated_at=? WHERE id=? AND user_id=?""", (name.strip() if name is not None else current.name, description if description is not None else current.description, status or current.status, now, kb_id, user_id))
            except sqlite3.IntegrityError as exc: raise ValueError("Knowledge base name already exists") from exc
        return self.get_knowledge_base(kb_id, user_id=user_id)

    def delete_knowledge_base(self, kb_id: str, *, user_id: str) -> list[tuple[str, str | None]] | None:
        """Delete a knowledge base and return its persisted file paths.

        The caller must stop ingestion workers before invoking this method.
        Returning the paths from the same transaction avoids a race where a
        background task can write a new path after the caller has enumerated
        files for cleanup.
        """
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT id FROM knowledge_bases WHERE id=? AND user_id=?",
                (kb_id, user_id),
            ).fetchone()
            if row is None:
                return None
            files = self._connection.execute(
                "SELECT storage_path, markdown_path FROM knowledge_files "
                "WHERE knowledge_base_id=? AND user_id=?",
                (kb_id, user_id),
            ).fetchall()
            self._connection.execute(
                "DELETE FROM knowledge_bases WHERE id=? AND user_id=?",
                (kb_id, user_id),
            )
        return [(row["storage_path"], row["markdown_path"]) for row in files]

    def create_knowledge_file(self, *, kb_id: str, user_id: str, filename: str, content_type: str, size: int, storage_path: str, checksum: str, file_id: str | None = None) -> KnowledgeFileSummary:
        if self.get_knowledge_base(kb_id, user_id=user_id) is None: raise SessionOwnershipError("Knowledge base not found")
        now=utc_now().isoformat(); file_id=file_id or f"file_{uuid4().hex}"
        with self._lock, self._connection:
            self._connection.execute("""INSERT INTO knowledge_files(id,knowledge_base_id,user_id,original_filename,content_type,size,storage_path,checksum,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)""", (file_id,kb_id,user_id,filename,content_type,size,storage_path,checksum,now,now))
            self._connection.execute("""INSERT INTO ingestion_jobs(id,file_id,phase,created_at,updated_at) VALUES(?,?,?, ?, ?)""", (f"job_{uuid4().hex}",file_id,"queued",now,now))
            self._connection.execute("UPDATE knowledge_bases SET updated_at=? WHERE id=?", (now,kb_id))
        return self.get_knowledge_file(file_id, user_id=user_id)  # type: ignore[return-value]

    def list_pending_knowledge_file_ids(self) -> list[str]:
        """Return files whose ingestion did not reach a terminal state."""
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT f.id
                FROM knowledge_files f
                JOIN ingestion_jobs j ON j.file_id=f.id
                WHERE f.status IN ('queued', 'parsing', 'chunking', 'embedding')
                   OR j.phase IN ('queued', 'parsing', 'chunking', 'embedding')
                ORDER BY f.created_at ASC
                """
            ).fetchall()
        return [str(row["id"]) for row in rows]

    def prepare_file_for_ingestion(self, file_id: str) -> str | None:
        """Reset durable progress before replaying one file.

        Returns the previous Markdown path so the caller can remove the stale
        derived artifact outside the SQLite transaction.
        """
        now = utc_now().isoformat()
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT markdown_path FROM knowledge_files WHERE id=?", (file_id,)
            ).fetchone()
            if row is None:
                return None
            self._connection.execute(
                """
                UPDATE knowledge_files
                SET status='parsing', parse_progress=0, vector_progress=0,
                    parsed_markdown='', markdown_path=NULL, error_json=NULL,
                    updated_at=?
                WHERE id=?
                """,
                (now, file_id),
            )
            self._connection.execute(
                """
                UPDATE ingestion_jobs
                SET phase='parsing', progress=0, processed_units=0,
                    total_units=0, current_message='Queued for parsing',
                    error_json=NULL, updated_at=?
                WHERE file_id=?
                """,
                (now, file_id),
            )
            self._connection.execute("DELETE FROM knowledge_chunks WHERE file_id=?", (file_id,))
        return row["markdown_path"]

    def get_knowledge_file_for_processing(self, file_id: str) -> sqlite3.Row | None:
        with self._lock:
            return self._connection.execute("SELECT * FROM knowledge_files WHERE id=?", (file_id,)).fetchone()

    def get_knowledge_file(self, file_id: str, *, user_id: str) -> KnowledgeFileSummary | None:
        with self._lock:
            row=self._connection.execute("""SELECT f.*, COUNT(c.id) AS chunk_count FROM knowledge_files f LEFT JOIN knowledge_chunks c ON c.file_id=f.id WHERE f.id=? AND f.user_id=? GROUP BY f.id""", (file_id,user_id)).fetchone()
        return None if row is None else self._knowledge_file_from_row(row, row["chunk_count"])

    def list_knowledge_files(self, kb_id: str, *, user_id: str) -> list[KnowledgeFileSummary]:
        with self._lock:
            rows=self._connection.execute("""SELECT f.*, COUNT(c.id) AS chunk_count FROM knowledge_files f LEFT JOIN knowledge_chunks c ON c.file_id=f.id WHERE f.knowledge_base_id=? AND f.user_id=? GROUP BY f.id ORDER BY f.created_at DESC""",(kb_id,user_id)).fetchall()
        return [self._knowledge_file_from_row(r,r["chunk_count"]) for r in rows]

    def knowledge_file_paths(self, file_id: str, *, user_id: str) -> tuple[str, str | None] | None:
        with self._lock:
            row=self._connection.execute("SELECT storage_path, markdown_path FROM knowledge_files WHERE id=? AND user_id=?",(file_id,user_id)).fetchone()
        return None if row is None else (row["storage_path"], row["markdown_path"])

    def update_knowledge_file(self, file_id: str, *, user_id: str, filename: str | None = None) -> KnowledgeFileSummary | None:
        current=self.get_knowledge_file(file_id,user_id=user_id)
        if current is None:return None
        if filename is not None:
            filename = filename.strip()
            if not filename:
                raise ValueError("Filename must not be blank")
        with self._lock,self._connection:
            self._connection.execute("UPDATE knowledge_files SET original_filename=?,updated_at=? WHERE id=? AND user_id=?",(filename.strip() if filename is not None else current.original_filename,utc_now().isoformat(),file_id,user_id))
        return self.get_knowledge_file(file_id,user_id=user_id)

    def delete_knowledge_file(self, file_id: str, *, user_id: str) -> tuple[str, str | None] | None:
        # Read and delete in one transaction. This keeps cleanup metadata tied
        # to the exact row being removed and avoids a second caller observing a
        # stale path between the read and DELETE.
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT storage_path, markdown_path FROM knowledge_files WHERE id=? AND user_id=?",
                (file_id, user_id),
            ).fetchone()
            if row is None:
                return None
            self._connection.execute(
                "DELETE FROM knowledge_files WHERE id=? AND user_id=?",
                (file_id, user_id),
            )
        return row["storage_path"], row["markdown_path"]

    def set_file_processing(self, file_id: str, *, status: str, phase: str, progress: int, parse_progress: int | None = None, vector_progress: int | None = None, processed_units: int = 0, total_units: int = 0, current_message: str = "", error: dict[str, Any] | None = None, markdown: str | None = None, markdown_path: str | None = None) -> bool:
        """Update ingestion state and return whether the file row still exists.

        Ingestion and deletion can race. Returning the file update rowcount lets
        the worker discard a just-produced derived artifact when deletion won
        before it published Markdown metadata.
        """
        now = utc_now().isoformat()
        with self._lock, self._connection:
            # Deletion can legitimately win the race with a cancellation
            # callback. Both updates are deliberately no-ops if the row is gone.
            cursor = self._connection.execute("""UPDATE knowledge_files SET status=?,parse_progress=COALESCE(?,parse_progress),vector_progress=COALESCE(?,vector_progress),error_json=?,parsed_markdown=COALESCE(?,parsed_markdown),markdown_path=COALESCE(?,markdown_path),updated_at=? WHERE id=?""", (status, parse_progress, vector_progress, json.dumps(error, ensure_ascii=False) if error else None, markdown, markdown_path, now, file_id))
            self._connection.execute("""UPDATE ingestion_jobs SET phase=?,progress=?,processed_units=?,total_units=?,current_message=?,error_json=?,updated_at=? WHERE file_id=?""", (phase, max(0, min(100, progress)), processed_units, total_units, current_message, json.dumps(error, ensure_ascii=False) if error else None, now, file_id))
            return cursor.rowcount > 0

    def replace_knowledge_chunks(self, file_id: str, chunks: list[KnowledgeChunk]) -> None:
        with self._lock, self._connection:
            exists = self._connection.execute(
                "SELECT 1 FROM knowledge_files WHERE id=?", (file_id,)
            ).fetchone()
            if exists is None:
                return
            self._connection.execute("DELETE FROM knowledge_chunks WHERE file_id=?", (file_id,))
            self._connection.executemany("""INSERT INTO knowledge_chunks(id,file_id,chunk_index,content,metadata_json,embedding_json,embedding_model,created_at) VALUES(?,?,?,?,?,?,?,?)""", [(c.id, file_id, c.chunk_index, c.content, json.dumps(c.metadata, ensure_ascii=False), json.dumps(c.embedding), c.embedding_model, utc_now().isoformat()) for c in chunks])

    def search_knowledge_chunks(
        self,
        *,
        user_id: str,
        knowledge_base_ids: list[str],
        query_embedding: list[float],
        top_k: int = 8,
    ) -> list[dict[str, Any]]:
        """Return cosine-ranked completed chunks owned by ``user_id``.

        The ownership predicate is part of the SQL query, not a post-filter, so
        an LLM-supplied knowledge-base ID can never cross the tenant boundary.
        Embeddings are deliberately stored as JSON for this small SQLite
        harness; production deployments can replace this method with a vector
        database adapter without changing the tool contract.
        """
        ids = [item for item in dict.fromkeys(knowledge_base_ids) if item]
        if not ids or not query_embedding:
            return []
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT c.id AS chunk_id, c.file_id, c.chunk_index, c.content,
                       c.metadata_json, c.embedding_json, f.original_filename,
                       f.checksum, f.knowledge_base_id
                FROM knowledge_chunks c
                JOIN knowledge_files f ON f.id=c.file_id
                JOIN knowledge_bases b ON b.id=f.knowledge_base_id
                WHERE f.user_id=? AND b.user_id=?
                  AND b.status='active' AND f.status='completed'
                  AND f.knowledge_base_id IN ({placeholders})
                """,
                [user_id, user_id, *ids],
            ).fetchall()
        query_norm = math.sqrt(sum(value * value for value in query_embedding))
        if query_norm == 0:
            return []
        scored: list[dict[str, Any]] = []
        for row in rows:
            try:
                embedding = [float(value) for value in json.loads(row["embedding_json"])]
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if len(embedding) != len(query_embedding):
                continue
            denominator = query_norm * math.sqrt(sum(value * value for value in embedding))
            similarity = (sum(a * b for a, b in zip(query_embedding, embedding, strict=True)) / denominator) if denominator else 0.0
            scored.append({
                "chunk_id": row["chunk_id"],
                "file_id": row["file_id"],
                "chunk_index": row["chunk_index"],
                "content": row["content"],
                "metadata": json.loads(row["metadata_json"]) or {},
                "original_filename": row["original_filename"],
                "checksum": row["checksum"],
                "knowledge_base_id": row["knowledge_base_id"],
                "similarity": similarity,
            })
        scored.sort(key=lambda item: item["similarity"], reverse=True)
        return scored[: max(1, min(top_k, 20))]

    def get_ingestion_progress(self, file_id: str, *, user_id: str) -> IngestionProgress | None:
        with self._lock:
            row=self._connection.execute("""SELECT f.*, j.phase,j.progress,j.processed_units,j.total_units,j.current_message,j.error_json FROM knowledge_files f JOIN ingestion_jobs j ON j.file_id=f.id WHERE f.id=? AND f.user_id=?""",(file_id,user_id)).fetchone()
        if row is None:return None
        return IngestionProgress(file_id=file_id,status=row["status"],phase=row["phase"],progress=row["progress"],parse_progress=row["parse_progress"],vector_progress=row["vector_progress"],processed_units=row["processed_units"],total_units=row["total_units"],current_message=row["current_message"],error=json.loads(row["error_json"]) if row["error_json"] else None,updated_at=row["updated_at"])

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
        output_text: OutputText,
        citations: list[Citation],
        validation: CitationValidation,
    ) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO answers(
                    id, thread_id, run_id, raw_answer, rendered_answer,
                    output_json, citations_json, validation_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    answer_id,
                    thread_id,
                    run_id,
                    raw_answer,
                    output_text.text,
                    output_text.model_dump_json(),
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
            "output_text": OutputText.model_validate_json(row["output_json"]),
            "citations": [Citation.model_validate(item) for item in json.loads(row["citations_json"])],
            "validation": CitationValidation.model_validate_json(row["validation_json"]),
        }

    def conversation_history(
        self,
        thread_id: str,
        limit: int | None = None,
        *,
        turns: int | None = None,
        exclude_run_id: str | None = None,
    ) -> list[dict[str, str]]:
        """Return completed history as user/assistant messages.

        New callers should use ``turns`` (one user/assistant round). The
        positional ``limit`` argument remains a message-count compatibility
        API for existing integrations.
        """
        if turns is not None:
            row_limit = max(0, turns) * 2
        else:
            row_limit = max(0, 12 if limit is None else limit)
        if row_limit == 0:
            return []
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT type, payload_json FROM events
                WHERE thread_id=?
                  AND type IN ('user_message', 'answer_completed')
                  AND (? IS NULL OR run_id != ?)
                ORDER BY sequence DESC LIMIT ?
                """,
                (thread_id, exclude_run_id, exclude_run_id, row_limit),
            ).fetchall()
        history: list[dict[str, str]] = []
        for row in reversed(rows):
            payload = json.loads(row["payload_json"])
            if row["type"] == "user_message":
                history.append({"role": "user", "content": payload.get("message", "")})
            else:
                content = payload.get("content") or []
                output_text = content[0] if content else {}
                history.append(
                    {"role": "assistant", "content": output_text.get("text", "")}
                )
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
                SELECT e.id, e.run_id, e.type, e.payload_json, e.created_at,
                       e.sequence, r.turn_index
                FROM events e
                LEFT JOIN runs r ON r.id=e.run_id
                WHERE e.thread_id=? AND e.sequence>?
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
                "conversation_turn": row["turn_index"],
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
