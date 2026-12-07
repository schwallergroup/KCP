"""Tests for competency-question eval suite."""

from __future__ import annotations

from pathlib import Path

from kcp.eval.cq import load_cqs, run_suite
from kcp.eval.dispatch import ToolDispatcher
from kcp.paths import cq_suite_path


def test_mini_test_ten_cqs_pass(mini_test_path: Path, fake_embedder, frozen_clock) -> None:
    suite = cq_suite_path("mini-test")
    cqs = load_cqs(suite)
    assert len(cqs) == 10

    dispatcher = ToolDispatcher(
        mini_test_path,
        access_mode="cartridge_build",
        embedder=fake_embedder,
        clock=frozen_clock,
        session_id="cq-suite",
    )
    results = run_suite(suite, dispatcher)
    failures = [f"{r.id}: {r.failures}" for r in results if not r.passed]
    assert not failures, "CQ regressions:\n" + "\n".join(failures)
    assert all(r.passed for r in results)
