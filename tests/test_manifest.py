"""Tests for Manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from kcp.manifest import Manifest, load_cartridge, manifest_json_schema

GOLDEN = Path(__file__).resolve().parent / "goldens" / "manifest.schema.json"


def test_valid_manifest_loads(mini_test_path: Path) -> None:
    cartridge = load_cartridge(mini_test_path)
    assert cartridge.manifest.id == "mini-test"
    assert cartridge.manifest.version == "0.1.0"
    assert cartridge.manifest.knowledge_building_contract.writable is True
    assert cartridge.tbox_path.is_file()
    assert cartridge.summary_path.is_file()


def test_missing_knowledge_building_contract_fails(mini_test_path: Path, tmp_path: Path) -> None:
    raw = json.loads((mini_test_path / "manifest.json").read_text(encoding="utf-8"))
    del raw["knowledge_building_contract"]

    with pytest.raises(ValidationError):
        Manifest.model_validate(raw)

    # Also via load_cartridge on a copied cartridge
    dest = tmp_path / "broken"
    # shallow copy of required files
    import shutil

    shutil.copytree(mini_test_path, dest)
    (dest / "manifest.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_cartridge(dest)


def test_manifest_json_schema_matches_golden() -> None:
    schema = manifest_json_schema()
    assert GOLDEN.is_file(), f"Missing golden schema at {GOLDEN}"
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    # Compare normalized JSON
    assert json.loads(json.dumps(schema, sort_keys=True)) == json.loads(json.dumps(golden, sort_keys=True))
