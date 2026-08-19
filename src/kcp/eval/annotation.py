"""Entity annotation / grounding eval against Rhea EnzChemRED + chebi-mini."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kcp.eval.backbone import Backbone
from kcp.eval.dispatch import ToolDispatcher
from kcp.eval.live import run_agent_task
from kcp.eval.metrics import TaskRecord
from kcp.eval.paths import ENZCHEMRED_DIR, cartridge_path

CHEBI_RE = re.compile(
    r"(?:CHEBI[:_]|http://purl\.obolibrary\.org/obo/CHEBI_)(\d+)",
    re.IGNORECASE,
)


def normalize_chebi_id(value: str) -> str | None:
    """Normalize CHEBI:n / CHEBI_n / IRI → ``CHEBI:n``."""
    m = CHEBI_RE.search(str(value))
    if not m:
        return None
    return f"CHEBI:{m.group(1)}"


def chebi_mini_ids(cartridge: str | Path | None = None) -> set[str]:
    """ChEBI IDs present in the chebi-mini abox/tbox."""
    root = Path(cartridge) if cartridge else cartridge_path("chebi-mini")
    text = ""
    for rel in ("ontology/abox.ttl", "ontology/tbox.owl"):
        p = root / rel
        if p.is_file():
            text += p.read_text(encoding="utf-8")
    ids = {f"CHEBI:{n}" for n in re.findall(r"CHEBI_(\d+)", text)}
    ids |= {f"CHEBI:{n}" for n in re.findall(r"CHEBI:(\d+)", text)}
    return ids


@dataclass
class GoldMention:
    surface: str
    chebi_id: str
    offset: int = 0
    length: int = 0


@dataclass
class AnnotationDoc:
    doc_id: str
    text: str
    gold: list[GoldMention] = field(default_factory=list)
    path: str = ""

    @property
    def gold_ids(self) -> set[str]:
        return {g.chebi_id for g in self.gold}


def parse_enzchemred_doc(
    path: str | Path, *, allowed_ids: set[str] | None = None
) -> AnnotationDoc | None:
    """Parse one BioC XML document; optionally filter gold to allowed ChEBI IDs."""
    p = Path(path)
    tree = ET.parse(p)
    root = tree.getroot()
    doc = root.find("document")
    if doc is None:
        return None
    doc_id = (doc.findtext("id") or p.stem).strip()
    parts: list[str] = []
    gold: list[GoldMention] = []
    for passage in doc.findall("passage"):
        text = passage.findtext("text") or ""
        parts.append(text)
        for ann in passage.findall("annotation"):
            typ = None
            ident = None
            for inf in ann.findall("infon"):
                if inf.get("key") == "type":
                    typ = inf.text
                if inf.get("key") == "identifier":
                    ident = inf.text
            if typ != "Chemical" or not ident:
                continue
            cid = normalize_chebi_id(ident)
            if not cid:
                continue
            if allowed_ids is not None and cid not in allowed_ids:
                continue
            surface = ann.findtext("text") or ""
            loc = ann.find("location")
            offset = int(loc.get("offset", 0)) if loc is not None else 0
            length = int(loc.get("length", 0)) if loc is not None else 0
            gold.append(
                GoldMention(
                    surface=surface, chebi_id=cid, offset=offset, length=length
                )
            )
    if allowed_ids is not None and not gold:
        return None
    return AnnotationDoc(
        doc_id=doc_id,
        text="\n".join(parts).strip(),
        gold=gold,
        path=str(p),
    )


def load_filtered_enzchemred(
    directory: str | Path | None = None,
    *,
    allowed_ids: set[str] | None = None,
    limit: int | None = None,
) -> list[AnnotationDoc]:
    """Load EnzChemRED docs that mention at least one allowed ChEBI ID."""
    root = Path(directory) if directory else ENZCHEMRED_DIR
    if allowed_ids is None:
        allowed_ids = chebi_mini_ids()
    docs: list[AnnotationDoc] = []
    for path in sorted(root.glob("*.xml")):
        doc = parse_enzchemred_doc(path, allowed_ids=allowed_ids)
        if doc is None:
            continue
        docs.append(doc)
        if limit is not None and len(docs) >= limit:
            break
    return docs


def extract_predicted_ids(answer: str, iris: Sequence[str] | None = None) -> set[str]:
    """Pull ChEBI IDs from free text / JSON / grounding IRIs."""
    found: set[str] = set()
    for src in [answer, *(iris or [])]:
        for m in CHEBI_RE.finditer(str(src)):
            found.add(f"CHEBI:{m.group(1)}")
    # Also try JSON list payloads.
    text = (answer or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                data = None
        else:
            data = None
    if isinstance(data, dict):
        for key in ("entities", "chebi_ids", "ids", "grounding_iris", "final_answer"):
            val = data.get(key)
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        for k in ("id", "chebi_id", "iri"):
                            cid = normalize_chebi_id(str(item.get(k) or ""))
                            if cid:
                                found.add(cid)
                    else:
                        cid = normalize_chebi_id(str(item))
                        if cid:
                            found.add(cid)
            elif isinstance(val, str):
                cid = normalize_chebi_id(val)
                if cid:
                    found.add(cid)
                found |= extract_predicted_ids(val, None)
    elif isinstance(data, list):
        for item in data:
            cid = normalize_chebi_id(str(item))
            if cid:
                found.add(cid)
    return found


def score_ids(
    gold: set[str],
    pred: set[str],
    *,
    allowed_ids: set[str] | None = None,
) -> dict[str, int | float]:
    """
    Score predicted ChEBI IDs.

    Primary metrics when ``allowed_ids`` is set are **in-cartridge** (both gold
    and predictions intersected with the cartridge ID space). Open-world
    metrics over the raw prediction set are also returned, clearly labelled.
    """
    tp = len(gold & pred)
    fp = len(pred - gold)
    fn = len(gold - pred)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall)
        else 0.0
    )
    out: dict[str, int | float] = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    if allowed_ids is not None:
        g2 = gold & allowed_ids
        p2 = pred & allowed_ids
        tp2 = len(g2 & p2)
        fp2 = len(p2 - g2)
        fn2 = len(g2 - p2)
        p = tp2 / (tp2 + fp2) if (tp2 + fp2) else 0.0
        r = tp2 / (tp2 + fn2) if (tp2 + fn2) else 0.0
        f = (2 * p * r / (p + r)) if (p + r) else 0.0
        out.update(
            {
                "in_cartridge_tp": tp2,
                "in_cartridge_fp": fp2,
                "in_cartridge_fn": fn2,
                "in_cartridge_precision": p,
                "in_cartridge_recall": r,
                "in_cartridge_f1": f,
                "open_world_tp": tp,
                "open_world_fp": fp,
                "open_world_fn": fn,
                "open_world_precision": precision,
                "open_world_recall": recall,
                "open_world_f1": f1,
                # Primary reported fields follow in-cartridge scoping.
                "tp": tp2,
                "fp": fp2,
                "fn": fn2,
                "precision": p,
                "recall": r,
                "f1": f,
            }
        )
    return out


def cartridge_chebi_ids(cartridge_id: str = "chebi-mini") -> set[str]:
    """ChEBI IDs present in a cartridge."""
    return chebi_mini_ids(cartridge_path(cartridge_id))


def doc_to_task(doc: AnnotationDoc) -> dict[str, Any]:
    """Build an agent task that asks for ChEBI entity linking."""
    gold_list = sorted({g.chebi_id for g in doc.gold})
    return {
        "id": f"ann_{doc.doc_id}",
        "question": (
            "Identify chemical entities in the following text and ground each "
            "to a ChEBI ID. Reply with JSON: "
            '{"final_answer": "...", "grounding_iris": ["http://purl.obolibrary.org/obo/CHEBI_n", ...], '
            '"chebi_ids": ["CHEBI:n", ...]}.\n\n'
            f"Text:\n{doc.text}"
        ),
        "expect": {"grounding_iris": []},
        "tags": ["annotation", "grounding"],
        "gold_ids": gold_list,
    }


def run_annotation_eval(
    *,
    backbone: Backbone,
    access_modes: Sequence[str] = ("closed_book", "cartridge_reason"),
    docs: Sequence[AnnotationDoc] | None = None,
    doc_limit: int | None = None,
    cartridge_id: str = "chebi-mini",
    backbone_policy: str = "direct",
    model: str | None = None,
    max_steps: int = 8,
    embedder=None,
    clock=None,
    on_record: Callable[[TaskRecord], None] | None = None,
    skip_keys: set[tuple[str, str, str]] | None = None,
) -> list[TaskRecord]:
    """Run annotation linking for each doc × access mode; callback per doc."""
    if docs is None:
        docs = load_filtered_enzchemred(limit=doc_limit)
    elif doc_limit is not None:
        docs = list(docs)[:doc_limit]

    records: list[TaskRecord] = []
    cart = cartridge_path(cartridge_id)
    allowed = cartridge_chebi_ids(cartridge_id)
    for mode in access_modes:
        dispatcher = ToolDispatcher(
            cart,
            access_mode=mode,
            embedder=embedder,
            clock=clock,
            session_id=f"ann-{mode}",
        )
        for doc in docs:
            task = doc_to_task(doc)
            key = (model or "", mode, str(task["id"]))
            if skip_keys and key in skip_keys:
                continue
            rec = run_agent_task(
                task,
                dispatcher,
                backbone,
                backbone_policy=backbone_policy,
                domain="annotation",
                access_mode=mode,
                max_steps=max_steps,
            )
            answer = str((rec.extra or {}).get("answer") or "")
            pred = extract_predicted_ids(answer, rec.grounding_iris)
            gold = set(task["gold_ids"])
            metrics = score_ids(gold, pred, allowed_ids=allowed)
            rec.correct = float(metrics["f1"]) >= 1.0 or (
                int(metrics["tp"]) > 0
                and int(metrics["fp"]) == 0
                and int(metrics["fn"]) == 0
            )
            rec.grounded = int(metrics["tp"]) > 0
            rec.grounding_iris = sorted(pred)
            rec.claimed_without_iri = 0 if int(metrics["tp"]) > 0 else 1
            rec.false_positive_ids = int(metrics["fp"])
            rec.extra = {
                **dict(rec.extra or {}),
                "answer": answer,
                "gold_ids": sorted(gold),
                "pred_ids": sorted(pred),
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "false_positive_ids": metrics["fp"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "in_cartridge_precision": metrics.get("in_cartridge_precision"),
                "in_cartridge_recall": metrics.get("in_cartridge_recall"),
                "in_cartridge_f1": metrics.get("in_cartridge_f1"),
                "open_world_precision": metrics.get("open_world_precision"),
                "open_world_recall": metrics.get("open_world_recall"),
                "open_world_f1": metrics.get("open_world_f1"),
                "doc_id": doc.doc_id,
                "model": model,
                "cartridge_id": cartridge_id,
                "allowed_id_count": len(allowed),
                "doc_sample": "sorted_filename",
            }
            records.append(rec)
            if on_record is not None:
                on_record(rec)
    return records
