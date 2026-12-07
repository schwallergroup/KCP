"""Draft candidate rxclass single-hop tasks from the ReactionClassifier taxonomy.

Drafted candidates are reviewed by hand and promoted into
``evals/tasks/rxclass/tasks.jsonl``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from kcp.datasets.validate import fairness_errors

_SNAR_RE = re.compile(r"(?i)nucleophilic\s+aromatic|\bSNAr\b")
_MAX_SMIRKS_QUESTION_CHARS = 400
_FAMILY_PARAPHRASE = {
    "N-arylation with Ar-X": "N-arylation with aryl halides",
}


def _paraphrase_family(label: str) -> str:
    return _FAMILY_PARAPHRASE.get(label, label)


def _snar_mechanisms(mechs: list[str]) -> bool:
    blob = " ".join(mechs)
    return bool(_SNAR_RE.search(blob))


def _reactant_phrase(label: str) -> str:
    text = label.strip()
    for sep in (" -> ", " → "):
        if sep in text:
            text = text.split(sep, 1)[0].strip()
            break
    lower = text.lower()
    if " + " in text and " to " in lower:
        idx = lower.rfind(" to ")
        if idx > lower.find(" + "):
            text = text[:idx].strip()
    return text


def n_parts_ok(code: str, parts: int) -> bool:
    return len(str(code).split(".")) == parts


def parent_code_walk(code: str) -> set[str]:
    parts = str(code).split(".")
    return {".".join(parts[:n]) for n in range(1, len(parts))}


def _contrast_needle(gold: str, foil: str) -> str | None:
    """Pick a gold substring that does not appear in the foil."""
    gold_l, foil_l = gold.lower(), foil.lower()
    candidates = [gold]
    if "(" in gold and ")" in gold:
        inner = gold[gold.find("(") + 1 : gold.rfind(")")].strip()
        if len(inner) >= 3:
            candidates.append(inner)
    for token in re.split(r"\s+", gold):
        tok = token.strip("()[],")
        if len(tok) >= 4:
            candidates.append(tok)
    for cand in candidates:
        if cand.lower() not in foil_l and cand.lower() in gold_l:
            return cand
    if gold_l != foil_l:
        return gold
    return None


def _task(
    *,
    tid: str,
    question: str,
    expect: dict[str, Any],
    tags: list[str],
    family: str,
    source_iri: str | None = None,
) -> dict[str, Any] | None:
    row: dict[str, Any] = {
        "id": tid,
        "question": question,
        "expect": expect,
        "tags": tags,
        "family": family,
        "draft": True,
    }
    if source_iri:
        row["source_iri"] = source_iri
    if fairness_errors(row):
        return None
    return row


def _load_nodes_for_draft(
    *,
    cartridge_id: str | None,
    taxonomy_path: str | Path | None,
    templates_path: str | Path | None,
    granularity_paths: list[str | Path] | None,
):
    from kcp.builder.rxclass import (
        default_granularity_paths,
        default_rxclass_data_dir,
        iter_granularity_smirks,
        load_json,
        load_rxclass_nodes,
    )

    tax_path = Path(taxonomy_path) if taxonomy_path else None
    tpl_path = Path(templates_path) if templates_path else None
    gran_list = [Path(p) for p in (granularity_paths or [])]
    if tax_path is None:
        data = default_rxclass_data_dir()
        cand = data / "taxonomy.json"
        if cand.is_file():
            tax_path = cand
            tpl_path = tpl_path or (data / "class_to_templates.json")
            if not gran_list:
                gran_list = default_granularity_paths(tax_path)
    if tax_path is None or not tax_path.is_file():
        raise FileNotFoundError("rxclass taxonomy not found; pass --taxonomy or build data/ReactionClassifier")
    taxonomy = {str(k): str(v) for k, v in load_json(tax_path).items()}
    templates: dict[str, list[str]] = {}
    if tpl_path and tpl_path.is_file():
        raw = load_json(tpl_path)
        templates = {str(k): list(v) for k, v in raw.items() if isinstance(v, list)}
    gran_pairs: list[tuple[str, str]] = []
    for gp in gran_list:
        if gp.is_file():
            gran_pairs.extend(iter_granularity_smirks(load_json(gp)))
    nodes, _stats = load_rxclass_nodes(taxonomy, templates, gran_pairs)
    del cartridge_id
    return nodes


def draft_rxclass_tasks(
    *,
    cartridge_id: str | None = "rxclass-core",
    taxonomy_path: str | Path | None = None,
    templates_path: str | Path | None = None,
    granularity_paths: list[str | Path] | None = None,
    n: int = 80,
) -> list[dict[str, Any]]:
    """Draft F1–F4 chemistry QA. Gold is chemistry strings; questions never mention the ontology."""
    nodes = _load_nodes_for_draft(
        cartridge_id=cartridge_id,
        taxonomy_path=taxonomy_path,
        templates_path=templates_path,
        granularity_paths=granularity_paths,
    )
    by_code = {n.code: n for n in nodes}
    quotas = {
        "f1": max(1, n * 20 // 80),
        "f2": max(2, n * 24 // 80),
        "f3": max(1, n * 20 // 80),
        "f4": max(1, n * 16 // 80),
    }
    out: list[dict[str, Any]] = []

    gen_pool: list[tuple[str, str, list[str], str]] = []
    exact_pool: list[tuple[str, str, list[str], str]] = []
    for node in nodes:
        if not node.functional_groups:
            continue
        for smirks in node.generalised_smirks:
            if not smirks or len(smirks) > _MAX_SMIRKS_QUESTION_CHARS or ">>" not in smirks:
                continue
            gen_pool.append((node.code, smirks, node.functional_groups, node.iri))
        if node.generalised_smirks:
            continue
        for smirks in node.smirks:
            if not smirks or len(smirks) > _MAX_SMIRKS_QUESTION_CHARS or ">>" not in smirks:
                continue
            exact_pool.append((node.code, smirks, node.functional_groups, node.iri))
    f1_pool = gen_pool + exact_pool
    seen_smirks: set[str] = set()
    f1_i = 0
    for _code, smirks, fgs, iri in f1_pool:
        if f1_i >= quotas["f1"]:
            break
        if smirks in seen_smirks:
            continue
        seen_smirks.add(smirks)
        row = _task(
            tid=f"rxc_f1_{f1_i:03d}",
            question=(f"A reaction matches this SMIRKS: `{smirks}`. Which reactant functional groups participate?"),
            expect={"answer_contains": list(fgs)},
            tags=["structure", "rxclass-f1"],
            family="f1",
            source_iri=iri,
        )
        if row:
            out.append(row)
            f1_i += 1

    snar_yes = [n for n in nodes if n.functional_groups and _snar_mechanisms(n.mechanisms) and n_parts_ok(n.code, 4)]
    snar_no = [n for n in nodes if n.functional_groups and not _snar_mechanisms(n.mechanisms) and n_parts_ok(n.code, 4)]
    half = max(1, quotas["f2"] // 2)
    f2_i = 0
    for node in snar_yes[:half]:
        phrase = _reactant_phrase(node.label)
        row = _task(
            tid=f"rxc_f2_{f2_i:03d}",
            question=(f"Do {phrase} reactions proceed by nucleophilic aromatic substitution?"),
            expect={"answer_contains": ["yes"]},
            tags=["reason", "rxclass-f2"],
            family="f2-yes",
            source_iri=node.iri,
        )
        if row:
            out.append(row)
            f2_i += 1
    for node in snar_no[:half]:
        phrase = _reactant_phrase(node.label)
        row = _task(
            tid=f"rxc_f2_{f2_i:03d}",
            question=(f"Do {phrase} reactions proceed by nucleophilic aromatic substitution?"),
            expect={"answer_contains": ["no"]},
            tags=["reason", "rxclass-f2"],
            family="f2-no",
            source_iri=node.iri,
        )
        if row:
            out.append(row)
            f2_i += 1

    f3_yes_pool = []
    for node in nodes:
        if n_parts_ok(node.code, 3) and node.parent and node.parent in by_code:
            parent = by_code[node.parent]
            if parent.label.lower().startswith("cond:"):
                continue
            f3_yes_pool.append((node, parent))
    families = [n for n in nodes if n_parts_ok(n.code, 2)]
    f3_i = 0
    yes_n = max(1, quotas["f3"] // 2)
    for node, parent in f3_yes_pool:
        if f3_i >= yes_n:
            break
        family = _paraphrase_family(parent.label)
        tag = "reason" if f3_i % 2 == 0 else "one-hop"
        row = _task(
            tid=f"rxc_f3_{f3_i:03d}",
            question=f"Is {node.label} a type of {family}?",
            expect={"answer_contains": ["yes"]},
            tags=[tag, "rxclass-f3"],
            family="f3-yes",
            source_iri=node.iri,
        )
        if row:
            out.append(row)
            f3_i += 1
    for node, parent in f3_yes_pool:
        if f3_i >= quotas["f3"]:
            break
        foil = next(
            (f for f in families if f.code != parent.code and f.code != node.parent),
            None,
        )
        if foil is None:
            continue
        family = _paraphrase_family(foil.label)
        anc = parent_code_walk(node.code)
        if foil.code in anc:
            continue
        tag = "reason" if f3_i % 2 == 0 else "one-hop"
        row = _task(
            tid=f"rxc_f3_{f3_i:03d}",
            question=f"Is {node.label} a type of {family}?",
            expect={"answer_contains": ["no"]},
            tags=[tag, "rxclass-f3"],
            family="f3-no",
            source_iri=node.iri,
        )
        if row:
            out.append(row)
            f3_i += 1

    tier2_children: dict[str, list[str]] = {}
    for node in nodes:
        if n_parts_ok(node.code, 3) and node.parent:
            tier2_children.setdefault(node.parent, []).append(node.code)
    f4_i = 0
    for node in nodes:
        if f4_i >= quotas["f4"]:
            break
        if not n_parts_ok(node.code, 4) or not node.parent or node.parent not in by_code:
            continue
        tier3 = by_code[node.parent]
        grand = tier3.parent
        siblings = [c for c in (tier2_children.get(grand) or []) if c != tier3.code]
        if not siblings:
            continue
        foil = by_code[siblings[0]]
        gold_label = tier3.label
        foil_label = foil.label
        distinctive = _contrast_needle(gold_label, foil_label)
        if not distinctive:
            continue
        phrase = _reactant_phrase(node.label)
        row = _task(
            tid=f"rxc_f4_{f4_i:03d}",
            question=(f"For {phrase}, is the typical classification {gold_label} or {foil_label}?"),
            expect={"answer_contains": [distinctive]},
            tags=["one-hop", "rxclass-f4"],
            family="f4",
            source_iri=node.iri,
        )
        if row:
            out.append(row)
            f4_i += 1

    return out[:n]


def write_rxclass_review_sheet(
    candidates: list[dict[str, Any]],
    path: str | Path,
) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# rxclass candidates review",
        "",
        "**No `tasks.jsonl` yet (by design).** Factor C `rxclass:rxclass-core` stays out of factorial until you promote verified rows here → `evals/tasks/rxclass/tasks.jsonl`.",
        "",
        f"- Candidates: **{len(candidates)}** (`evals/tasks/rxclass/candidates.jsonl`)",
        "- Existing tasks.jsonl: **0**",
        "",
        "Fairness: questions must be closed-book chemistry (SMIRKS, reactant pairs, mechanism names). Do not keep rows that mention codes, IRIs, taxonomy, ontology, cartridge, or `cond:`. Gold is chemistry strings, not class codes.",
        "",
        "Mark each row: **keep** / **edit** / **drop**. Do not promote `draft: true` without fixing gold.",
        "",
        "| id | verdict | family | question (trunc) | gold | tags |",
        "|---|---|---|---|---|---|",
    ]
    for row in candidates:
        q = str(row.get("question") or "").replace("|", "/")
        if len(q) > 90:
            q = q[:87] + "..."
        expect = row.get("expect") or {}
        gold = ", ".join(str(x) for x in (expect.get("answer_contains") or expect.get("answer_any") or []))
        gold = gold.replace("|", "/")
        tags = ",".join(row.get("tags") or [])
        family = str(row.get("family") or "")
        lines.append(f"| `{row.get('id')}` |  | {family} | {q} | {gold} | {tags} |")
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest
