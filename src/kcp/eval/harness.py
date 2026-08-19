"""Evaluation harness orchestration."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from kcp.eval.cq import CQResult, run_suite
from kcp.eval.dispatch import ToolDispatcher
from kcp.eval.paths import cartridge_path, cq_suite_path, transcript_path
from kcp.eval.replay import ReplayResult, run_transcript


def run_cq_regression(
    cartridge_id: str,
    *,
    cartridge: str | Path | None = None,
    access_mode: str = "cartridge_build",
    embedder=None,
    clock=None,
    session_id: str = "cq-regression",
    on_result: Callable[[CQResult], None] | None = None,
    graph_query_timeout_s: float = 30.0,
) -> list[CQResult]:
    """Run the CQ suite for a cartridge (default-tier regression)."""
    cart = cartridge or cartridge_path(cartridge_id)
    dispatcher = ToolDispatcher(
        cart,
        access_mode=access_mode,
        embedder=embedder,
        clock=clock,
        session_id=session_id,
        graph_query_timeout_s=graph_query_timeout_s,
    )
    return run_suite(
        cq_suite_path(cartridge_id), dispatcher, on_result=on_result
    )


def run_replay(
    transcript_id: str,
    *,
    cartridge: str | Path | None = None,
    access_mode: str | None = None,
    embedder=None,
    clock=None,
) -> ReplayResult:
    """Replay a recorded transcript with no LLM in the loop."""
    from kcp.eval.replay import load_transcript

    transcript = load_transcript(transcript_path(transcript_id))
    cart = cartridge or cartridge_path(transcript.get("cartridge", "mini-test"))
    mode = access_mode or transcript.get("access_mode") or "cartridge_reason"
    dispatcher = ToolDispatcher(
        cart,
        access_mode=mode,
        embedder=embedder,
        clock=clock,
    )
    return run_transcript(transcript, dispatcher)


def summarize_cq_results(results: list[CQResult]) -> dict[str, Any]:
    passed = sum(1 for r in results if r.passed)
    return {
        "n": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "ids_failed": [r.id for r in results if not r.passed],
    }
