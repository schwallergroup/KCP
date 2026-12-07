"""Load + CQ smoke tests for textbook-chem cartridge."""

from __future__ import annotations

from pathlib import Path

from kcp.eval.cq import load_cqs, run_suite
from kcp.eval.dispatch import ToolDispatcher
from kcp.manifest import load_cartridge
from kcp.paths import cq_suite_path
from kcp.store import KcpStore


def test_textbook_chem_loads(textbook_chem_path: Path) -> None:
    cart = load_cartridge(textbook_chem_path)
    assert cart.manifest.id == "textbook-chem"
    store = KcpStore.from_cartridge(cart)
    assert store.count_quads() > 0


def test_textbook_chem_cqs(textbook_chem_path: Path, fake_embedder, frozen_clock) -> None:
    suite = cq_suite_path("textbook-chem")
    assert len(load_cqs(suite)) >= 5
    dispatcher = ToolDispatcher(
        textbook_chem_path,
        access_mode="cartridge_build",
        embedder=fake_embedder,
        clock=frozen_clock,
        session_id="tb-cq",
    )
    results = run_suite(suite, dispatcher)
    failures = [f"{r.id}: {r.failures}" for r in results if not r.passed]
    assert not failures, "\n".join(failures)
