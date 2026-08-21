from __future__ import annotations

from dataclasses import dataclass

from app.models import ToolExecutionResult


@dataclass(frozen=True, slots=True)
class CapabilityDisabled:
    tool: str
    failure_count: int
    reason: str


class ToolCircuitBreaker:
    """Run-local capability health policy that prevents repeated dead-end calls."""

    _COUNTED_FAILURES = frozenset({"exception", "timeout"})

    def __init__(self, *, max_consecutive_failures: int = 2) -> None:
        self.max_consecutive_failures = max(1, max_consecutive_failures)
        self._failure_counts: dict[str, int] = {}
        self._disabled: set[str] = set()

    @property
    def disabled(self) -> frozenset[str]:
        return frozenset(self._disabled)

    def allows(self, tool: str) -> bool:
        return tool not in self._disabled

    def observe(
        self,
        tool: str,
        result: ToolExecutionResult,
    ) -> CapabilityDisabled | None:
        if tool in self._disabled:
            return None
        if not result.is_error:
            self._failure_counts.pop(tool, None)
            return None
        reason = str(result.metadata.get("reason", ""))
        if reason not in self._COUNTED_FAILURES:
            return None
        failure_count = self._failure_counts.get(tool, 0) + 1
        self._failure_counts[tool] = failure_count
        if failure_count < self.max_consecutive_failures:
            return None
        self._disabled.add(tool)
        return CapabilityDisabled(
            tool=tool,
            failure_count=failure_count,
            reason=reason,
        )
