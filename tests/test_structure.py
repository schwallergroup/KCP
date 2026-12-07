"""Tests for Structure Ops."""

from __future__ import annotations

from kcp.tools.structure import VALID_OPS, structure_op

ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"
ASPIRIN_INCHIKEY = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"


def test_known_answer_chemistry() -> None:
    key = structure_op("to_inchikey", {"smiles": ASPIRIN_SMILES})
    assert key["ok"] is True
    assert key["data"] == ASPIRIN_INCHIKEY

    sim = structure_op(
        "similarity",
        {"smiles_a": ASPIRIN_SMILES, "smiles_b": ASPIRIN_SMILES},
    )
    assert sim["ok"] is True
    assert sim["data"] == 1.0


def test_invalid_smiles_returns_valid_false() -> None:
    result = structure_op("validate_smiles", {"smiles": "not-a-smiles%%%"})
    assert result["ok"] is True
    assert result["data"]["valid"] is False
    assert result["data"]["canonical"] is None
    assert result["data"]["errors"]


def test_unknown_op_names_valid_ops() -> None:
    result = structure_op("explode_molecule", {"smiles": ASPIRIN_SMILES})
    assert result["ok"] is False
    assert result["error"]["code"] == "unknown_op"
    message = result["error"]["message"]
    for name in VALID_OPS:
        assert name in message
