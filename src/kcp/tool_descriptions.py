"""Model-facing tool descriptions, shared by the MCP server and eval dispatcher.

These strings are prompt surface, not documentation: they are the only thing an
LLM sees when deciding whether a tool is worth calling and how to call it. Each
one says what comes back and when to reach for it. Keeping them in one module
stops the served surface and the evaluated surface from drifting apart.
"""

from __future__ import annotations

TOOL_DESCRIPTIONS: dict[str, str] = {
    "get_manifest": (
        "Describe the cartridge: id, domain, namespace prefixes, and the exact "
        "object/data property IRIs (with labels) available to graph_query. Call "
        "this before writing SPARQL so you use real predicates instead of "
        "guessing them."
    ),
    "get_summary": (
        "Short prose summary of what this cartridge covers and how large it is. "
        "A cheap first call when you need to judge whether the cartridge can "
        "answer the question at all."
    ),
    "semantic_search": (
        "Find cartridge entities by name, synonym, or structure (BM25 over "
        "labels, exact synonyms, and structure strings). Returns ranked hits "
        "of {iri, label, definition, score}, plus 'synonyms' (IUPAC/exact "
        "synonyms) and 'smiles' when the entity has them. Start here. If the "
        "question quotes an identifier or structure string such as a SMILES, "
        "SMIRKS, or InChI, search with that whole string verbatim as the "
        "query before trying descriptive words: those strings are indexed and "
        "usually return the matching entity as the top hit, whereas your own "
        "description of the structure will not. A hit's 'label' is the "
        "cartridge's preferred name for that entity: when it is the answer, "
        "quote it exactly rather than paraphrasing it."
    ),
    "graph_query": (
        "Run a read-only SPARQL SELECT/ASK/CONSTRUCT over the cartridge. Use it "
        "to follow relations semantic_search cannot, such as from an entity to "
        "its conjugate partner or parent class. Take entity IRIs from "
        "semantic_search and property IRIs from get_manifest. Patterns match "
        "across all cartridge graphs, so no GRAPH clause is needed. One hop: "
        "SELECT ?partner ?label WHERE { <ENTITY_IRI> <PROPERTY_IRI> ?partner . "
        "OPTIONAL { ?partner <http://www.w3.org/2000/01/rdf-schema#label> "
        "?label } }. For multi-hop chains use SPARQL property paths: a fixed "
        "two-hop step is <ENTITY_IRI> <PROP>/<PROP> ?end (three-hop: "
        "<PROP>/<PROP>/<PROP>); a chain of any length is <ENTITY_IRI> <PROP>+ "
        "?ancestor. Example (conjugate base of the conjugate base): SELECT ?end "
        "?label WHERE { <ENTITY_IRI> "
        "<http://purl.obolibrary.org/obo/RO_0018034>/"
        "<http://purl.obolibrary.org/obo/RO_0018034> ?end . OPTIONAL { ?end "
        "<http://www.w3.org/2000/01/rdf-schema#label> ?label } }"
    ),
    "flat_search": (
        "Rank prose chunks (label + definition) by relevance. Text only, no "
        "IRIs and no graph structure."
    ),
    "structure_op": (
        "Cheminformatics via RDKit: validate_smiles, canonicalize, similarity, "
        "to_inchikey. Use to check or convert a structure string rather than "
        "deriving it by hand."
    ),
    "reason": (
        "Reasoning over the cartridge. Ops: check_consistency; subsumption "
        "(args {sub, sup}) for OWL-DL entailment of whether X is a kind of Y; "
        "and hierarchy_path (args {sub, sup}) which returns the shortest "
        "asserted rdfs:subClassOf witness as {entailed, path, hop_count}. "
        "Prefer hierarchy_path for named-class taxonomy questions (e.g. is this "
        "reaction class a descendant of that family, and by how many steps) — "
        "it returns the exact ancestor chain fast without full OWL "
        "classification. Use subsumption when you need inferred (not just "
        "asserted) entailment."
    ),
    "assert": (
        "Stage new triples into your authored graph with pending provenance. "
        "They are not queryable until validate accepts them."
    ),
    "validate": (
        "Run SHACL and OWL consistency over staged statements; those that pass "
        "become queryable."
    ),
    "retract": "Remove authored statements and their provenance.",
    "provenance_query": (
        "Return PROV-O metadata (who asserted it, when, from what) for a "
        "statement or subject IRI."
    ),
}
