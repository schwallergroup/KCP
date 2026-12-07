"""
Pytest configuration and shared fixtures.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MINI_TEST = ROOT / "cartridges" / "mini-test"
MINI_INCONSISTENT = ROOT / "cartridges" / "mini-inconsistent"
TEXTBOOK_CHEM = ROOT / "cartridges" / "textbook-chem"
CHEBI_MINI = ROOT / "cartridges" / "chebi-mini"


@pytest.fixture
def mini_test_path() -> Path:
    """Path to the mini-test cartridge."""
    return MINI_TEST


@pytest.fixture
def mini_inconsistent_path() -> Path:
    """Path to the intentionally inconsistent mini cartridge."""
    return MINI_INCONSISTENT


@pytest.fixture
def textbook_chem_path() -> Path:
    """Path to the textbook-chem contamination-control cartridge."""
    return TEXTBOOK_CHEM


@pytest.fixture
def chebi_mini_path() -> Path:
    """Path to the chebi-mini biomedical contrast cartridge."""
    return CHEBI_MINI


@pytest.fixture
def fake_embedder():
    """Deterministic fake embedder for later search tests."""

    def _embed(text: str) -> list[float]:
        h = abs(hash(text)) % (10**9)
        return [((h >> i) & 255) / 255.0 for i in range(0, 32, 8)]

    return _embed


@pytest.fixture
def frozen_clock():
    """Injected clock returning a fixed timestamp."""
    return lambda: "2026-08-05T12:00:00Z"
