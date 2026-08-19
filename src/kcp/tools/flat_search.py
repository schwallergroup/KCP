"""Flat RAG search: prose chunks only (no IRIs)."""

from __future__ import annotations

from typing import Any

from kcp.errors import err, ok
from kcp.store import KcpStore
from kcp.tools.search import Embedder, _get_cached_index, _hybrid_score, _tokenize


def flat_search(
    store: KcpStore,
    query: str,
    k: int = 10,
    *,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """
    Rank label+definition prose chunks by BM25 (optional hybrid).

    Returns ``{text, score}`` only — no IRIs or structured fields.
    """
    if not isinstance(query, str) or not query.strip():
        return err("bad_request", "query must be a non-empty string")
    if k < 1:
        return err("bad_request", "k must be >= 1")

    try:
        docs, bm25, emb_cache = _get_cached_index(store, embedder)
        if not docs:
            return ok([])

        q_tokens = _tokenize(query)
        q_vec = embedder(query) if embedder is not None else None

        ranked: list[tuple[float, str, str]] = []
        for doc in docs:
            bm25_score = bm25.score(q_tokens, doc)
            if embedder is not None and q_vec is not None:
                doc_text = (
                    doc.label if not doc.definition else f"{doc.label} {doc.definition}"
                )
                from kcp.tools.search import _cosine, _doc_embedding

                cos = _cosine(q_vec, _doc_embedding(doc_text, embedder, emb_cache))
                score = _hybrid_score(bm25_score, cos)
            else:
                score = bm25_score
            text = doc.label if not doc.definition else f"{doc.label}. {doc.definition}"
            # Stable order: score desc, then text asc (IRI stripped from payload)
            ranked.append((score, text, doc.iri))

        ranked.sort(key=lambda t: (-t[0], t[1], t[2]))
        hits = [{"text": text, "score": score} for score, text, _ in ranked[:k]]
        return ok(hits)
    except Exception as exc:  # noqa: BLE001
        return err("search_error", str(exc))
