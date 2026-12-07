"""Repository-relative locations of cartridges and evaluation assets."""

from __future__ import annotations

from pathlib import Path

# src/kcp/paths.py -> repository root
REPO_ROOT = Path(__file__).resolve().parents[2]
CARTRIDGES_ROOT = REPO_ROOT / "cartridges"
EVALS_ROOT = REPO_ROOT / "evals"
TASKS_ROOT = EVALS_ROOT / "tasks"
RESULTS_ROOT = REPO_ROOT / "results"
DATA_ROOT = REPO_ROOT / "data"


def cartridge_path(cartridge_id: str) -> Path:
    return CARTRIDGES_ROOT / cartridge_id


def cq_suite_path(cartridge_id: str) -> Path:
    return EVALS_ROOT / "suites" / cartridge_id / "cqs.jsonl"


def tasks_dir(suite: str) -> Path:
    return TASKS_ROOT / suite
