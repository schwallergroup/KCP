"""
Sub-phase 5: Semantic Search

Purpose:
Implements the `semantic_search(query, k=10, filters?)` tool.

Inputs:
- query: String to search for.
- k: Number of results.

Outputs:
- Ranked list of {iri, label, definition, score}, plus `synonyms` / `smiles`
  when the entity has them.

Requirements:
- Initially BM25 over rdfs:label and definitions.
- Later: Hybrid vector + keyword.
- Must use a fake embedder for the default test tier.
- Corpus/BM25/embeddings cached per store generation (A-E5).
- Exact synonyms and SMILES are indexed for ranking *and* returned: the gold
  for a task is often the IUPAC synonym or SMILES rather than the preferred
  label, so withholding them forces a second graph_query the agent frequently
  gets wrong. `flat_search` deliberately does not surface these.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kcp.errors import err, ok
from kcp.store import KcpStore

Embedder = Callable[[str], list[float]]

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_SMILES_HINT_RE = re.compile(r"[()\[\]=#@\\/+-]")

_CORPUS_SPARQL = """
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX obo: <http://purl.obolibrary.org/obo/>
SELECT ?iri ?label ?definition WHERE {
  ?iri rdfs:label ?label .
  OPTIONAL { ?iri obo:IAO_0000115 ?definition }
  OPTIONAL { ?iri rdfs:comment ?definition }
}
"""

_SYNONYM_SPARQL = """
SELECT ?iri ?synonym WHERE {
  ?iri <http://www.geneontology.org/formats/oboInOwl#hasExactSynonym> ?synonym .
}
"""

_SMILES_SPARQL = """
SELECT ?iri ?smiles WHERE {
  ?iri <https://w3id.org/chemrof/smiles_string> ?smiles .
  FILTER(isLiteral(?smiles))
}
"""

_SMIRKS_SPARQL = """
SELECT ?iri ?smirks WHERE {
  ?iri ?p ?smirks .
  FILTER(isLiteral(?smirks))
  FILTER(CONTAINS(LCASE(STR(?p)), "smirks"))
}
"""

# Per-store cache: id(store) -> (generation, docs, bm25, emb_cache)
_STORE_CACHE: dict[int, tuple[int, list["_Doc"], "_BM25", dict[str, list[float]]]] = {}

# Payload caps: entities like sulfate carry several synonyms and steroid SMILES
# run ~150 chars, so an uncapped k=10 response measurably inflates tokens_in.
MAX_SYNONYMS_PER_HIT = 3
MAX_SMILES_PER_HIT = 2


@dataclass(frozen=True)
class _Doc:
    iri: str
    label: str
    definition: str | None
    tokens: tuple[str, ...]
    synonyms: tuple[str, ...] = ()
    smiles: tuple[str, ...] = ()


def _tokenize(text: str, extra_literals: Sequence[str] = ()) -> list[str]:
    """Alphanumeric pieces, plus whole-string tokens for SMILES-like literals."""
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    for lit in extra_literals:
        s = lit.strip()
        if not s:
            continue
        tokens.append(s.lower())
        tokens.extend(t.lower() for t in _TOKEN_RE.findall(s))
    stripped = text.strip()
    if stripped and _SMILES_HINT_RE.search(stripped):
        for part in stripped.split():
            if _SMILES_HINT_RE.search(part):
                tokens.append(part.lower())
        if " " not in stripped:
            tokens.append(stripped.lower())
    return tokens


def _literal_value(binding: dict[str, Any] | None) -> str | None:
    if not binding:
        return None
    return binding.get("value")


def _literals_by_iri(store: KcpStore, sparql: str, value_key: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    try:
        for row in store.query(sparql).bindings:
            iri = _literal_value(row.get("iri"))
            value = _literal_value(row.get(value_key))
            if iri and value:
                bucket = out.setdefault(iri, [])
                if value not in bucket:
                    bucket.append(value)
    except Exception:  # noqa: BLE001
        return {}
    return out


def _build_corpus(store: KcpStore) -> list[_Doc]:
    labels_by_iri: dict[str, list[str]] = {}
    definition_by_iri: dict[str, str] = {}
    try:
        for row in store.query(_CORPUS_SPARQL).bindings:
            iri = _literal_value(row.get("iri"))
            label = _literal_value(row.get("label"))
            if not iri or not label:
                continue
            bucket = labels_by_iri.setdefault(iri, [])
            if label not in bucket:
                bucket.append(label)
            definition = _literal_value(row.get("definition"))
            if definition and iri not in definition_by_iri:
                definition_by_iri[iri] = definition
    except Exception:  # noqa: BLE001
        labels_by_iri = {}

    synonyms_by_iri = _literals_by_iri(store, _SYNONYM_SPARQL, "synonym")
    smiles_by_iri = _literals_by_iri(store, _SMILES_SPARQL, "smiles")
    smirks_by_iri = _literals_by_iri(store, _SMIRKS_SPARQL, "smirks")

    all_iris = (
        set(labels_by_iri)
        | set(synonyms_by_iri)
        | set(smiles_by_iri)
        | set(smirks_by_iri)
    )
    docs: list[_Doc] = []
    for iri in all_iris:
        labels = labels_by_iri.get(iri) or []
        synonyms = synonyms_by_iri.get(iri) or []
        smiles = smiles_by_iri.get(iri) or []
        smirks = smirks_by_iri.get(iri) or []
        display = labels[0] if labels else (synonyms[0] if synonyms else (smiles[0] if smiles else iri))
        definition = definition_by_iri.get(iri)
        parts: list[str] = []
        parts.extend(labels)
        parts.extend(synonyms)
        parts.extend(smiles)
        if definition:
            parts.append(definition)
        parts.extend(smirks)
        text = " ".join(parts)
        docs.append(
            _Doc(
                iri=iri,
                label=display,
                definition=definition,
                tokens=tuple(_tokenize(text, extra_literals=smiles)),
                # Sorted so the returned payload is stable across runs; `display`
                # and `tokens` above still use SPARQL result order, keeping
                # ranking identical to before these fields existed.
                synonyms=tuple(sorted(synonyms)),
                smiles=tuple(sorted(smiles)),
            )
        )
    docs.sort(key=lambda d: d.iri)
    return docs


class _BM25:
    """Minimal BM25 (Okapi) over an in-memory corpus."""

    def __init__(self, docs: list[_Doc], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.N = len(docs)
        self.avgdl = (sum(len(d.tokens) for d in docs) / self.N) if self.N else 0.0
        self.df: dict[str, int] = {}
        for doc in docs:
            for term in set(doc.tokens):
                self.df[term] = self.df.get(term, 0) + 1

    def score(self, query_tokens: list[str], doc: _Doc) -> float:
        if not doc.tokens or not query_tokens:
            return 0.0
        score = 0.0
        dl = len(doc.tokens)
        tf: dict[str, int] = {}
        for t in doc.tokens:
            tf[t] = tf.get(t, 0) + 1
        for term in query_tokens:
            if term not in tf:
                continue
            n_q = self.df.get(term, 0)
            idf = math.log(1.0 + (self.N - n_q + 0.5) / (n_q + 0.5))
            freq = tf[term]
            denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
            score += idf * (freq * (self.k1 + 1.0) / denom)
        return score


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _hybrid_score(bm25: float, cosine: float, *, alpha: float = 0.5) -> float:
    """Blend BM25 and cosine. Cosine is already in [0, 1]; BM25 is scaled softly."""
    bm25_n = bm25 / (1.0 + bm25)
    return alpha * bm25_n + (1.0 - alpha) * cosine


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _doc_embedding(
    text: str,
    embedder: Embedder,
    cache: dict[str, list[float]],
) -> list[float]:
    key = _text_hash(text)
    if key not in cache:
        cache[key] = embedder(text)
    return cache[key]


def _load_disk_index(index_dir: Path) -> dict[str, list[float]] | None:
    emb_path = index_dir / "embeddings.json"
    map_path = index_dir / "id_map.json"
    if not emb_path.is_file() or not map_path.is_file():
        return None
    try:
        embeddings = json.loads(emb_path.read_text(encoding="utf-8"))
        id_map = json.loads(map_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    # id_map: iri -> text hash or text; embeddings keyed by hash or iri
    out: dict[str, list[float]] = {}
    if isinstance(embeddings, dict):
        for k, v in embeddings.items():
            if isinstance(v, list):
                out[str(k)] = [float(x) for x in v]
    del id_map  # reserved for future alignment
    return out or None


def _get_cached_index(
    store: KcpStore,
    embedder: Embedder | None,
    *,
    index_dir: Path | None = None,
) -> tuple[list[_Doc], _BM25, dict[str, list[float]]]:
    gen = getattr(store, "generation", 0)
    key = id(store)
    cached = _STORE_CACHE.get(key)
    if cached is not None and cached[0] == gen:
        return cached[1], cached[2], cached[3]

    docs = _build_corpus(store)
    bm25 = _BM25(docs)
    emb_cache: dict[str, list[float]] = {}
    if index_dir is not None:
        disk = _load_disk_index(index_dir)
        if disk:
            emb_cache.update(disk)
    _STORE_CACHE[key] = (gen, docs, bm25, emb_cache)
    return docs, bm25, emb_cache


def clear_search_caches() -> None:
    """Test helper: drop in-process search caches."""
    _STORE_CACHE.clear()


def _hit_payload(doc: _Doc, score: float) -> dict[str, Any]:
    """One search hit. Empty `synonyms` / `smiles` are omitted, not sent as []."""
    hit: dict[str, Any] = {
        "iri": doc.iri,
        "label": doc.label,
        "definition": doc.definition,
        "score": score,
    }
    synonyms = [s for s in doc.synonyms if s != doc.label][:MAX_SYNONYMS_PER_HIT]
    if synonyms:
        hit["synonyms"] = synonyms
    if doc.smiles:
        hit["smiles"] = list(doc.smiles[:MAX_SMILES_PER_HIT])
    return hit


def semantic_search(
    store: KcpStore,
    query: str,
    k: int = 10,
    filters: dict[str, Any] | None = None,
    *,
    embedder: Embedder | None = None,
    index_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Rank entities by BM25 (and optional hybrid vectors). Always returns an envelope."""
    del filters  # reserved for later filter support
    if not isinstance(query, str) or not query.strip():
        return err("bad_request", "query must be a non-empty string")
    if k < 1:
        return err("bad_request", "k must be >= 1")

    try:
        idx = Path(index_dir) if index_dir is not None else None
        docs, bm25, emb_cache = _get_cached_index(store, embedder, index_dir=idx)
        if not docs:
            return ok([])

        q_tokens = _tokenize(query)
        q_vec = embedder(query) if embedder is not None else None

        ranked: list[tuple[float, str, _Doc]] = []
        for doc in docs:
            bm25_score = bm25.score(q_tokens, doc)
            if embedder is not None and q_vec is not None:
                doc_text = (
                    doc.label if not doc.definition else f"{doc.label} {doc.definition}"
                )
                cos = _cosine(q_vec, _doc_embedding(doc_text, embedder, emb_cache))
                score = _hybrid_score(bm25_score, cos)
            else:
                score = bm25_score
            # Stable order: score desc, then IRI asc
            ranked.append((score, doc.iri, doc))

        ranked.sort(key=lambda t: (-t[0], t[1]))
        hits = [_hit_payload(doc, score) for score, _, doc in ranked[:k]]
        return ok(hits)
    except Exception as exc:  # noqa: BLE001 — surface as structured error
        return err("search_error", str(exc))
