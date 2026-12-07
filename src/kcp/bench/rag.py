"""BM25 retrieval over a flattened cartridge ABox (the RAG arm).

Every IRI subject becomes one text document ("Entity: ... Synonyms: ... Subclass
of: ..."); the top-k documents by BM25 are pasted into the prompt.
"""

from __future__ import annotations

from pathlib import Path

import rdflib

from kcp.tools.search import _BM25, _Doc, _tokenize

RDFS_LABEL = rdflib.RDFS.label
RDFS_SUBCLASS = rdflib.RDFS.subClassOf
EXACT_SYN = rdflib.URIRef("http://www.geneontology.org/formats/oboInOwl#hasExactSynonym")
SMILES = rdflib.URIRef("https://w3id.org/chemrof/smiles_string")
CONJ_BASE = rdflib.URIRef("http://purl.obolibrary.org/obo/RO_0018033")
CONJ_ACID = rdflib.URIRef("http://purl.obolibrary.org/obo/RO_0018034")
RXC_CODE = rdflib.URIRef("https://kcp.dev/rxclass#code")
RXC_FG = rdflib.URIRef("https://kcp.dev/rxclass#hasFunctionalGroup")
RXC_MECH = rdflib.URIRef("https://kcp.dev/rxclass#hasMechanism")
RXC_SMIRKS = rdflib.URIRef("https://kcp.dev/rxclass#smirks")

SYSTEM_WITH_CONTEXT = (
    "You are a chemistry QA assistant. No tools are available. "
    "Answer the question based ONLY on the following context. "
    "If the context does not contain the answer, say 'I don't know'. "
    "Do not invent IRIs as the answer unless asked."
)


def user_content(question: str, context: str) -> str:
    return f"Answer the question based ONLY on the following context.\n\nContext:\n{context}\n\nQuestion: {question}"


def _literals(graph: rdflib.Graph, subject: rdflib.term.Identifier, pred: rdflib.URIRef) -> list[str]:
    values: list[str] = []
    seen: set[str] = set()
    for _, _, obj in graph.triples((subject, pred, None)):
        text = str(obj).strip()
        if text and text not in seen:
            seen.add(text)
            values.append(text)
    return values


def _local_name(iri: str) -> str:
    if "#" in iri:
        return iri.rsplit("#", 1)[-1]
    return iri.rstrip("/").rsplit("/", 1)[-1]


def _sibling_tbox(abox_path: Path) -> Path | None:
    for name in ("tbox.owl", "tbox.ttl", "tbox.rdf"):
        candidate = abox_path.parent / name
        if candidate.is_file():
            return candidate
    return None


def flatten_abox(abox_path: Path, tbox_path: Path | None = None) -> list[_Doc]:
    graph = rdflib.Graph()
    graph.parse(str(abox_path), format="turtle")
    tbox = tbox_path if tbox_path is not None else _sibling_tbox(abox_path)
    if tbox is not None:
        # Cartridge TBoxes are Turtle even when the file is named *.owl.
        graph.parse(str(tbox), format="turtle")

    label_map: dict[str, str] = {}
    for subj, _, obj in graph.triples((None, RDFS_LABEL, None)):
        iri = str(subj)
        if iri not in label_map:
            label_map[iri] = str(obj)

    docs: list[_Doc] = []
    # Sorted so tie-breaking in BM25 ranking does not depend on PYTHONHASHSEED.
    for subj in sorted(set(graph.subjects()), key=str):
        if not isinstance(subj, rdflib.URIRef):
            continue
        iri = str(subj)
        if not iri.startswith("http"):
            continue

        label = label_map.get(iri, _local_name(iri))
        parts = [f"Entity: {label}"]
        extra: list[str] = []

        synonyms = _literals(graph, subj, EXACT_SYN)
        if synonyms:
            parts.append(f"Synonyms: {', '.join(synonyms)}")

        smiles = _literals(graph, subj, SMILES)
        if smiles:
            parts.append(f"SMILES: {', '.join(smiles)}")
            extra.extend(smiles)

        codes = _literals(graph, subj, RXC_CODE)
        if codes:
            parts.append(f"Code: {', '.join(codes)}")

        for target in graph.objects(subj, CONJ_BASE):
            target_iri = str(target)
            parts.append(f"Is conjugate base of: {label_map.get(target_iri, _local_name(target_iri))}")
        for target in graph.objects(subj, CONJ_ACID):
            target_iri = str(target)
            parts.append(f"Is conjugate acid of: {label_map.get(target_iri, _local_name(target_iri))}")

        groups = _literals(graph, subj, RXC_FG)
        if groups:
            parts.append(f"Functional groups: {', '.join(groups)}")

        mechs = _literals(graph, subj, RXC_MECH)
        if mechs:
            parts.append(f"Mechanism: {', '.join(mechs)}")

        smirks = _literals(graph, subj, RXC_SMIRKS)
        if smirks:
            parts.append(f"SMIRKS: {' ; '.join(smirks)}")
            extra.extend(smirks)

        parents: list[str] = []
        for parent in graph.objects(subj, RDFS_SUBCLASS):
            parent_iri = str(parent)
            if parent_iri.startswith("http"):
                parents.append(label_map.get(parent_iri, _local_name(parent_iri)))
        if parents:
            parts.append(f"Subclass of: {', '.join(parents)}")

        if len(parts) == 1:
            continue
        text = ". ".join(parts) + "."
        docs.append(
            _Doc(
                iri=iri,
                label=label,
                definition=text,
                tokens=tuple(_tokenize(text, extra_literals=extra)),
                synonyms=tuple(synonyms),
                smiles=tuple(smiles),
            )
        )
    return docs


def retrieve(question: str, docs: list[_Doc], bm25: _BM25, k: int) -> list[_Doc]:
    tokens = _tokenize(question)
    ranked: list[tuple[float, _Doc]] = []
    for doc in docs:
        score = bm25.score(tokens, doc)
        if score > 0:
            ranked.append((score, doc))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in ranked[:k]]


def context_from_docs(docs: list[_Doc]) -> str:
    if not docs:
        return "No relevant context found."
    return "\n\n".join(f"Document {i}:\n{doc.definition}" for i, doc in enumerate(docs, start=1))


def build_index(abox_path: Path, tbox_path: Path | None = None) -> tuple[list[_Doc], _BM25]:
    docs = flatten_abox(abox_path, tbox_path)
    return docs, _BM25(docs)
