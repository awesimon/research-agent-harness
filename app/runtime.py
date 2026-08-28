from __future__ import annotations

import asyncio
from collections import defaultdict
from threading import Lock
from uuid import uuid4

from app.db import SQLiteStore, SessionOwnershipError
from app.harness.loop import AgentHarness
from app.models import ChatRequest, HarnessEvent, RunStartResponse


class EventBroker:
    """Best-effort live projection of events that are already durable in SQLite."""

    def __init__(self, *, subscriber_buffer: int = 1024) -> None:
        self.subscriber_buffer = subscriber_buffer
        self._subscribers: dict[
            str, set[asyncio.Queue[HarnessEvent | None]]
        ] = defaultdict(set)

    def subscribe(self, session_id: str) -> asyncio.Queue[HarnessEvent | None]:
        queue: asyncio.Queue[HarnessEvent | None] = asyncio.Queue(
            maxsize=self.subscriber_buffer
        )
        self._subscribers[session_id].add(queue)
        return queue

    def unsubscribe(
        self, session_id: str, queue: asyncio.Queue[HarnessEvent | None]
    ) -> None:
        subscribers = self._subscribers.get(session_id)
        if subscribers is None:
            return
        subscribers.discard(queue)
        if not subscribers:
            self._subscribers.pop(session_id, None)

    def publish(self, event: HarnessEvent) -> None:
        for queue in tuple(self._subscribers.get(event.thread_id, ())):
            if queue.full():
                while not queue.empty():
                    queue.get_nowait()
                # None is a resync marker. The stream replays missing events from
                # SQLite instead of silently losing an in-memory live projection.
                queue.put_nowait(None)
                continue
            queue.put_nowait(event.model_copy(deep=True))


class RunManager:
    """Owns background agent runs independently from browser connections."""

    def __init__(self, *, harness: AgentHarness, store: SQLiteStore, broker: EventBroker):
        self.harness = harness
        self.store = store
        self.broker = broker
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._session_locks: dict[str, asyncio.Lock] = {}
        # The POST endpoint is synchronous up to task creation. Serialize the
        # get-or-create portion so concurrent retries with the same runId cannot
        # both pass the existence check and race the SQLite UNIQUE constraint.
        self._start_lock = Lock()
        self._task_sessions: dict[str, str] = {}

    def start(self, request: ChatRequest) -> RunStartResponse:
        with self._start_lock:
            return self._start_locked(request)

    def _start_locked(self, request: ChatRequest) -> RunStartResponse:
        run_id = request.run_id or f"run_{uuid4().hex}"

        # AG-UI clients may retry the POST after a dropped connection. A
        # client-generated runId is therefore an idempotency key, not a
        # request to start a second execution. Return the durable run exactly
        # as it exists and let the caller replay its event log.
        existing = self.store.get_run(run_id)
        if existing is not None:
            if existing.user_id != request.user_id:
                raise SessionOwnershipError(
                    f'Run "{run_id}" belongs to a different user'
                )
            if request.session_id is not None and request.session_id != existing.session_id:
                raise ValueError(
                    f'Run "{run_id}" belongs to session "{existing.session_id}"'
                )
            return RunStartResponse(
                run_id=existing.run_id,
                session_id=existing.session_id,
                user_id=existing.user_id,
                turn_index=existing.turn_index,
                status=existing.status,
            )

        session_id = request.session_id or f"ses_{uuid4().hex}"
        run = self.store.create_run(
            run_id=run_id,
            session_id=session_id,
            user_id=request.user_id,
            message=request.message,
            workspace_id=request.workspace_id,
        )
        queued = HarnessEvent(
            thread_id=session_id,
            session_id=session_id,
            run_id=run_id,
            type="run_queued",
            # The durable queue event is also the optimistic transcript row.
            # Execution still belongs to the backend; the display layer only
            # needs enough data to show a queued message immediately.
            payload={"user_id": request.user_id, "message": request.message},
        )
        self.store.append_event(queued)
        self.broker.publish(queued)
        task = asyncio.create_task(
            self._execute(run_id, session_id, request),
            name=f"agent-run:{run_id}",
        )
        self._tasks[run_id] = task
        self._task_sessions[run_id] = session_id
        def _on_done(_: asyncio.Task[None]) -> None:
            self._tasks.pop(run_id, None)
            self._task_sessions.pop(run_id, None)
        task.add_done_callback(_on_done)
        return RunStartResponse(
            run_id=run_id,
            session_id=session_id,
            user_id=request.user_id,
            turn_index=run.turn_index,
            status="queued",
        )

    async def _execute(
        self,
        run_id: str,
        session_id: str,
        request: ChatRequest,
    ) -> None:
        lock = self._session_locks.setdefault(session_id, asyncio.Lock())
        try:
            async with lock:
                self.store.update_run(run_id, status="running")
                result = await self.harness.run(
                    request.message,
                    thread_id=session_id,
                    user_id=request.user_id,
                    run_id=run_id,
                    require_sources=request.require_sources,
                    retrieval_mode=request.retrieval_mode,
                    response_mode=request.response_mode,
                    run_mode=request.run_mode,
                    thinking_mode=request.thinking_mode,
                    knowledge_base_ids=request.knowledge_base_ids,
                    history_turns=request.history_turns,
                    history_compression_enabled=request.history_compression_enabled,
                    history_compression_threshold=request.history_compression_threshold,
                    on_event=self.broker.publish,
                )
                self.store.update_run(
                    run_id,
                    status="completed",
                    answer_id=result.answer_id,
                )
        except asyncio.CancelledError:
            self.store.update_run(run_id, status="cancelled")
            event = HarnessEvent(
                thread_id=session_id,
                session_id=session_id,
                run_id=run_id,
                type="run_cancelled",
                payload={},
            )
            self.store.append_event(event)
            self.broker.publish(event)
            raise
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
            failed_seq = self.store.fail_run(run_id, error=error)
            if failed_seq is not None:
                event = HarnessEvent(
                    thread_id=session_id,
                    session_id=session_id,
                    run_id=run_id,
                    type="run_failed",
                    payload=error,
                    seq=failed_seq,
                )
                self.broker.publish(event)
        finally:
            current = asyncio.current_task()
            if (
                self._session_locks.get(session_id) is lock
                and not lock.locked()
                and not any(
                    task_id != run_id
                    and task is not None
                    and not task.done()
                    and self._task_sessions.get(task_id) == session_id
                    for task_id, task in self._tasks.items()
                )
            ):
                self._session_locks.pop(session_id, None)

    def cancel(self, run_id: str, *, user_id: str) -> bool:
        self.store.get_run(run_id, user_id=user_id)
        task = self._tasks.get(run_id)
        if task is None or task.done():
            return False
        task.cancel()
        return True

    async def close(self) -> None:
        tasks = tuple(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
