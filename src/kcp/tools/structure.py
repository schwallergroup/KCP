"""
Sub-phase 6: Structure Operations (RDKit)

Purpose:
Implements the `structure_op(op, args)` tool.

Inputs:
- op: String (validate_smiles, substructure_match, descriptors, to_inchi, similarity).
- args: Dict of arguments.

Outputs:
- JSON result of the cheminformatics operation.

Requirements:
- Pure functions, known-answer chemistry.
- Invalid SMILES returns `valid: false` rather than raising.
- Unknown `op` error must name the valid ops.
"""

from __future__ import annotations

from typing import Any

from kcp.errors import err, ok

VALID_OPS = (
    "validate_smiles",
    "substructure_match",
    "descriptors",
    "to_inchi",
    "to_inchikey",
    "similarity",
)

_DESCRIPTOR_FNS: dict[str, str] = {
    "mw": "MolWt",
    "logp": "MolLogP",
    "tpsa": "TPSA",
    "hba": "NumHAcceptors",
    "hbd": "NumHDonors",
    "rotatable_bonds": "NumRotatableBonds",
}


def _require_str(args: dict[str, Any], key: str) -> str | dict[str, Any]:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        return err("bad_request", f"args.{key} must be a non-empty string")
    return value


def _mol_from_smiles(smiles: str):
    from rdkit import Chem

    return Chem.MolFromSmiles(smiles)


def _op_validate_smiles(args: dict[str, Any]) -> dict[str, Any]:
    from rdkit import Chem

    smiles = _require_str(args, "smiles")
    if isinstance(smiles, dict):
        return smiles
    mol = _mol_from_smiles(smiles)
    if mol is None:
        return ok({"valid": False, "canonical": None, "errors": ["invalid SMILES"]})
    canonical = Chem.MolToSmiles(mol)
    return ok({"valid": True, "canonical": canonical, "errors": []})


def _op_substructure_match(args: dict[str, Any]) -> dict[str, Any]:
    from rdkit import Chem

    smiles = _require_str(args, "smiles")
    if isinstance(smiles, dict):
        return smiles
    pattern = _require_str(args, "pattern")
    if isinstance(pattern, dict):
        return pattern

    mol = _mol_from_smiles(smiles)
    if mol is None:
        return ok({"matches": False, "atom_idx": [], "errors": ["invalid SMILES"]})
    patt = Chem.MolFromSmarts(pattern)
    if patt is None:
        return err("bad_request", "args.pattern is not valid SMARTS")
    matches = mol.GetSubstructMatches(patt)
    atom_idx = [list(m) for m in matches]
    return ok({"matches": bool(matches), "atom_idx": atom_idx})


def _op_descriptors(args: dict[str, Any]) -> dict[str, Any]:
    from rdkit.Chem import Descriptors

    smiles = _require_str(args, "smiles")
    if isinstance(smiles, dict):
        return smiles
    names = args.get("names")
    if not isinstance(names, list) or not names:
        return err("bad_request", "args.names must be a non-empty list of descriptor names")

    mol = _mol_from_smiles(smiles)
    if mol is None:
        return err("bad_request", "invalid SMILES")

    out: dict[str, Any] = {}
    unknown: list[str] = []
    for name in names:
        if not isinstance(name, str):
            return err("bad_request", "args.names must contain strings")
        key = name.lower()
        attr = _DESCRIPTOR_FNS.get(key)
        if attr is None:
            unknown.append(name)
            continue
        fn = getattr(Descriptors, attr)
        out[key] = float(fn(mol))
    if unknown:
        valid = ", ".join(sorted(_DESCRIPTOR_FNS))
        return err(
            "bad_request",
            f"unknown descriptor(s): {', '.join(unknown)}; valid names: {valid}",
        )
    return ok(out)


def _op_to_inchi(args: dict[str, Any]) -> dict[str, Any]:
    from rdkit import Chem

    smiles = _require_str(args, "smiles")
    if isinstance(smiles, dict):
        return smiles
    mol = _mol_from_smiles(smiles)
    if mol is None:
        return err("bad_request", "invalid SMILES")
    return ok(Chem.MolToInchi(mol))


def _op_to_inchikey(args: dict[str, Any]) -> dict[str, Any]:
    from rdkit import Chem

    smiles = _require_str(args, "smiles")
    if isinstance(smiles, dict):
        return smiles
    mol = _mol_from_smiles(smiles)
    if mol is None:
        return err("bad_request", "invalid SMILES")
    return ok(Chem.MolToInchiKey(mol))


def _op_similarity(args: dict[str, Any]) -> dict[str, Any]:
    from rdkit.Chem import DataStructs, rdFingerprintGenerator

    smiles_a = _require_str(args, "smiles_a")
    if isinstance(smiles_a, dict):
        return smiles_a
    smiles_b = _require_str(args, "smiles_b")
    if isinstance(smiles_b, dict):
        return smiles_b

    mol_a = _mol_from_smiles(smiles_a)
    mol_b = _mol_from_smiles(smiles_b)
    if mol_a is None or mol_b is None:
        return err("bad_request", "invalid SMILES in smiles_a or smiles_b")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_a = gen.GetFingerprint(mol_a)
    fp_b = gen.GetFingerprint(mol_b)
    return ok(float(DataStructs.TanimotoSimilarity(fp_a, fp_b)))


_DISPATCH = {
    "validate_smiles": _op_validate_smiles,
    "substructure_match": _op_substructure_match,
    "descriptors": _op_descriptors,
    "to_inchi": _op_to_inchi,
    "to_inchikey": _op_to_inchikey,
    "similarity": _op_similarity,
}


def structure_op(op: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Dispatch a cheminformatics op via RDKit. Always returns a structured envelope."""
    if op not in _DISPATCH:
        names = ", ".join(VALID_OPS)
        return err("unknown_op", f"unknown op {op!r}; valid ops: {names}")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return err("bad_request", "args must be an object")
    try:
        return _DISPATCH[op](args)
    except Exception as exc:  # noqa: BLE001
        return err("structure_error", str(exc))
