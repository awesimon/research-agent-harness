from app.harness.tool_policy import ToolCircuitBreaker
from app.models import ToolExecutionResult


def test_circuit_breaker_disables_a_repeatedly_failing_capability() -> None:
    policy = ToolCircuitBreaker(max_consecutive_failures=2)
    failed = ToolExecutionResult(
        content="bad gateway",
        is_error=True,
        metadata={"reason": "exception"},
    )

    assert policy.observe("search", failed) is None
    disabled = policy.observe("search", failed)

    assert disabled is not None
    assert disabled.tool == "search"
    assert disabled.failure_count == 2
    assert not policy.allows("search")


def test_circuit_breaker_ignores_policy_rejections_and_resets_after_success() -> None:
    policy = ToolCircuitBreaker(max_consecutive_failures=2)
    duplicate = ToolExecutionResult(
        content="duplicate",
        is_error=True,
        metadata={"reason": "duplicate_tool_call"},
    )
    failed = ToolExecutionResult(
        content="timeout",
        is_error=True,
        metadata={"reason": "timeout"},
    )

    assert policy.observe("search", duplicate) is None
    assert policy.observe("search", failed) is None
    assert policy.observe("search", ToolExecutionResult(content="ok")) is None
    assert policy.observe("search", failed) is None
    assert policy.allows("search")
