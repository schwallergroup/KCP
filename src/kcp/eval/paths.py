"""Path helpers for eval assets."""

from __future__ import annotations

from pathlib import Path

# src/kcp/eval/paths.py -> KCP repo root
REPO_ROOT = Path(__file__).resolve().parents[3]
EVALS_ROOT = REPO_ROOT / "evals"
CARTRIDGES_ROOT = REPO_ROOT / "cartridges"
FIGURES_ROOT = REPO_ROOT / "figures"
DATA_ROOT = REPO_ROOT / "data"
ANNOTATION_ROOT = DATA_ROOT / "annotation_data"
ENZCHEMRED_DIR = ANNOTATION_ROOT / "Rhea" / "EnzChemRED"


def cartridge_path(cartridge_id: str) -> Path:
    return CARTRIDGES_ROOT / cartridge_id


def cq_suite_path(cartridge_id: str) -> Path:
    return EVALS_ROOT / "suites" / cartridge_id / "cqs.jsonl"


def transcript_path(transcript_id: str) -> Path:
    return EVALS_ROOT / "transcripts" / f"{transcript_id}.json"


def tasks_dir(domain: str) -> Path:
    return EVALS_ROOT / "tasks" / domain


def model_slug(model: str) -> str:
    """Filesystem-safe model identifier."""
    return (
        model.replace("/", "__")
        .replace(":", "_")
        .replace(" ", "_")
    )
