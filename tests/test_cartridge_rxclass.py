"""Slow load + CQ smoke tests for rxclass-core (requires local build)."""

from __future__ import annotations

from pathlib import Path

import pytest

from kcp.eval.cq import load_cqs, run_suite
from kcp.eval.dispatch import ToolDispatcher
from kcp.manifest import load_cartridge
from kcp.paths import REPO_ROOT, cq_suite_path
from kcp.store import KcpStore

RXCLASS = REPO_ROOT / "cartridges" / "rxclass-core"
TBOX = RXCLASS / "ontology" / "tbox.owl"

pytestmark = pytest.mark.slow


@pytest.fixture
def rxclass_core_path() -> Path:
    if not TBOX.is_file():
        pytest.skip("rxclass-core not built; see cartridges/rxclass-core/RECIPE.md")
    return RXCLASS


def test_rxclass_core_loads(rxclass_core_path: Path) -> None:
    cart = load_cartridge(rxclass_core_path)
    assert cart.manifest.id == "rxclass-core"
    assert cart.manifest.domain == "rxclass"
    store = KcpStore.from_cartridge(cart)
    assert store.count_quads() > 100
    reps = {r.name for r in (cart.manifest.representations or [])}
    assert "LABEL" in reps
    assert "SMIRKS" in reps


def test_rxclass_core_cqs(rxclass_core_path: Path, fake_embedder, frozen_clock) -> None:
    suite = cq_suite_path("rxclass-core")
    assert 8 <= len(load_cqs(suite)) <= 10
    dispatcher = ToolDispatcher(
        rxclass_core_path,
        access_mode="cartridge_build",
        embedder=fake_embedder,
        clock=frozen_clock,
        session_id="rxc-cq",
        graph_query_timeout_s=30.0,
    )
    results = run_suite(suite, dispatcher)
    failures = [f"{r.id}: {r.failures}" for r in results if not r.passed]
    assert not failures, "\n".join(failures)
