"""
Sub-phase 7: Reasoning (OWL-DL)

Purpose:
Implements the `reason(op, args)` tool.

Inputs:
- op: String (check_consistency, subsumption).
- args: Dict of arguments.

Outputs:
- JSON result (e.g., {entailed: bool}).

Requirements:
- Dispatches to OWL-DL reasoner (ELK/HermiT).
- Materialized triples only go to `:inferred`.
"""

from __future__ import annotations

from typing import Any

from kcp.errors import err, ok
from kcp.manifest import Cartridge
from kcp.reasoner import (
    check_subsumption,
    classify_cartridge,
    materialize_inferred,
    named_class_hierarchy_path,
)
from kcp.store import KcpStore

VALID_OPS = ("check_consistency", "subsumption", "hierarchy_path")

# HermiT classification is worst-case exponential and does not finish in a usable
# time on taxonomies with thousands of classes (e.g. rxclass ~14k). Above this
# many named classes the HermiT-backed ops refuse and steer to hierarchy_path,
# which answers named-class subsumption from the asserted graph. Small cartridges
# (chebi-mini, mini-test) stay on full OWL-DL reasoning.
HERMIT_MAX_CLASSES = 4000


def _class_count(store: KcpStore) -> int:
    try:
        result = store.query(
            "SELECT (COUNT(DISTINCT ?c) AS ?n) WHERE "
            "{ ?c a <http://www.w3.org/2002/07/owl#Class> }"
        )
        return int((result.bindings[0].get("n") or {}).get("value") or 0)
    except Exception:  # noqa: BLE001
        return 0


def _too_large_for_hermit(store: KcpStore, op: str) -> dict[str, Any] | None:
    n = _class_count(store)
    if n <= HERMIT_MAX_CLASSES:
        return None
    return err(
        "cartridge_too_large",
        f"This cartridge has {n} classes; OWL-DL '{op}' via HermiT is "
        "impractical here. For named-class subsumption use op 'hierarchy_path' "
        "(args {sub, sup}), which returns the asserted rdfs:subClassOf witness "
        "path and hop_count without full classification.",
    )


def _op_check_consistency(
    store: KcpStore,
    cartridge: Cartridge,
    args: dict[str, Any],
) -> dict[str, Any]:
    del args  # graph? reserved for later scoped checks
    too_large = _too_large_for_hermit(store, "check_consistency")
    if too_large is not None:
        return too_large
    snapshot = classify_cartridge(cartridge)
    if snapshot.consistent:
        materialize_inferred(store, snapshot)
    data: dict[str, Any] = {"consistent": snapshot.consistent}
    if snapshot.explanations:
        data["explanations"] = snapshot.explanations
    return ok(data)


def _op_subsumption(
    store: KcpStore,
    cartridge: Cartridge,
    args: dict[str, Any],
) -> dict[str, Any]:
    sub = args.get("sub")
    sup = args.get("sup")
    if not isinstance(sub, str) or not sub.strip():
        return err("bad_request", "args.sub must be a non-empty string (IRI or prefix:local)")
    if not isinstance(sup, str) or not sup.strip():
        return err("bad_request", "args.sup must be a non-empty string (IRI or prefix:local)")
    too_large = _too_large_for_hermit(store, "subsumption")
    if too_large is not None:
        return too_large
    try:
        entailed, snapshot = check_subsumption(cartridge, sub, sup)
    except ValueError as exc:
        return err("bad_request", str(exc))
    if snapshot.consistent:
        materialize_inferred(store, snapshot)
    return ok({"entailed": entailed})


def _op_hierarchy_path(
    store: KcpStore,
    cartridge: Cartridge,
    args: dict[str, Any],
) -> dict[str, Any]:
    del store  # graph read-only; no inferred materialization for this fast op
    sub = args.get("sub")
    sup = args.get("sup")
    if not isinstance(sub, str) or not sub.strip():
        return err("bad_request", "args.sub must be a non-empty string (IRI or prefix:local)")
    if not isinstance(sup, str) or not sup.strip():
        return err("bad_request", "args.sup must be a non-empty string (IRI or prefix:local)")
    try:
        result = named_class_hierarchy_path(cartridge, sub, sup)
    except ValueError as exc:
        return err("bad_request", str(exc))
    return ok(result)


_DISPATCH = {
    "check_consistency": _op_check_consistency,
    "subsumption": _op_subsumption,
    "hierarchy_path": _op_hierarchy_path,
}


def reason(
    store: KcpStore,
    cartridge: Cartridge,
    op: str,
    args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch an OWL-DL reasoning op. Always returns a structured envelope."""
    if op not in _DISPATCH:
        names = ", ".join(VALID_OPS)
        return err("unknown_op", f"unknown op {op!r}; valid ops: {names}")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return err("bad_request", "args must be an object")
    try:
        return _DISPATCH[op](store, cartridge, args)
    except Exception as exc:  # noqa: BLE001
        return err("reason_error", str(exc))
