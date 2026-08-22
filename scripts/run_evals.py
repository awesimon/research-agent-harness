from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from uuid import uuid4

import httpx
import yaml


ROOT = Path(__file__).resolve().parents[1]


async def evaluate_case(
    client: httpx.AsyncClient,
    case: dict,
    *,
    user_id: str,
    timeout_seconds: float,
) -> dict:
    started_at = time.perf_counter()
    response = await client.post(
        "/api/runs",
        json={
            "message": case["message"],
            "user_id": user_id,
            "require_sources": case["require_sources"],
            "response_mode": case["response_mode"],
        },
    )
    response.raise_for_status()
    started = response.json()
    deadline = time.monotonic() + timeout_seconds
    run = None
    while time.monotonic() < deadline:
        status = await client.get(
            f"/api/runs/{started['run_id']}", params={"user_id": user_id}
        )
        status.raise_for_status()
        run = status.json()
        if run["status"] in {"completed", "failed", "cancelled", "interrupted"}:
            break
        await asyncio.sleep(0.5)
    else:
        raise TimeoutError(f"case {case['id']} exceeded {timeout_seconds:g}s")

    history = await client.get(
        f"/api/sessions/{started['session_id']}/events",
        params={"user_id": user_id, "limit": 2000},
    )
    history.raise_for_status()
    events = history.json()
    terminal = next(
        (event["payload"] for event in reversed(events) if event["type"] == "run_completed"),
        None,
    )
    tools = [
        event["payload"].get("tool")
        for event in events
        if event["type"] == "tool_call"
    ]
    expected_tools = set(case.get("expected_tools", []))
    expected_any_tools = set(case.get("expected_any_tools", []))
    allowed_tools = set(case.get("allowed_tools", []))
    actual_tools = set(filter(None, tools))
    retrieval_tools = {tool for tool in actual_tools if tool.endswith("_search")}
    validation = terminal.get("validation", {}) if terminal else {}
    citations = terminal.get("citations", []) if terminal else []
    warnings = validation.get("warnings", [])
    latency_seconds = round(time.perf_counter() - started_at, 3)
    requirements = {
        "completed": run["status"] == "completed",
        "expected_tools": (
            expected_tools.issubset(actual_tools)
            and (not expected_any_tools or bool(expected_any_tools & actual_tools))
        ),
        "routing_precision": not allowed_tools or retrieval_tools.issubset(allowed_tools),
        "citation_validation": not case["require_sources"] or bool(validation.get("valid")),
        "has_citations": not case["require_sources"] or bool(citations),
        "no_fallback": not any("fallback" in warning.lower() for warning in warnings),
        "latency_budget": latency_seconds <= case.get(
            "max_latency_seconds", timeout_seconds
        ),
        "no_budget_failure": not any(
            event["type"] == "run_failed"
            and "budget exceeded" in event["payload"].get("message", "").lower()
            for event in events
        ),
    }
    return {
        "id": case["id"],
        "passed": all(requirements.values()),
        "requirements": requirements,
        "latency_seconds": latency_seconds,
        "status": run["status"],
        "turns": terminal.get("turns") if terminal else None,
        "tool_calls": tools,
        "citation_count": len(citations),
        "validation_warnings": warnings,
        "answer_preview": (
            ((terminal.get("content") or [{}])[0].get("text", "")) if terminal else ""
        )[:300],
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run real API harness evaluation cases")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--case", action="append", dest="case_ids")
    parser.add_argument("--timeout", type=float, default=240)
    args = parser.parse_args()
    catalog = yaml.safe_load((ROOT / "evals" / "cases.yaml").read_text(encoding="utf-8"))
    cases = catalog["cases"]
    if args.case_ids:
        requested = set(args.case_ids)
        cases = [case for case in cases if case["id"] in requested]
        missing = requested - {case["id"] for case in cases}
        if missing:
            raise SystemExit(f"Unknown cases: {', '.join(sorted(missing))}")
    user_id = f"eval_{uuid4().hex}"
    async with httpx.AsyncClient(
        base_url=args.base_url,
        timeout=30,
        trust_env=False,
    ) as client:
        results = []
        for case in cases:
            results.append(
                await evaluate_case(
                    client,
                    case,
                    user_id=user_id,
                    timeout_seconds=args.timeout,
                )
            )
    report = {
        "passed": sum(1 for result in results if result["passed"]),
        "total": len(results),
        "pass_rate": round(
            sum(1 for result in results if result["passed"]) / max(1, len(results)), 3
        ),
        "cases": results,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
