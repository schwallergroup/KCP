"""Resolve free-text model answers to chemical identities.

Grading by `answer_contains` asks "did the model produce our string", which
conflates chemistry with nomenclature: ChEBI lists four names for `CHEBI_29412`
and only one of them ever scored. These resolvers turn a response into a set of
*identifiers* -- entity IRIs, InChIKeys, or closed-vocabulary terms -- so the
grader can compare identities. String matching survives here only as a
name-detection primitive; the verdict is made on identifiers.

Two properties matter for correctness:

Tier precedence. A name that is one entity's `rdfs:label` and another entity's
loose `hasRelatedSynonym` belongs to the first. Without precedence,
`o-cresol sulfate` would be ambiguous between `CHEBI_133090` (its label) and
`CHEBI_133089` (its conjugate acid, which lists it as a related synonym) -- and
in a conjugate-pair benchmark the distractor is precisely the partner, so this
would silently credit wrong answers. Names that stay tied inside one tier are
genuinely ambiguous and never resolve.

Maximal match. Vocabulary terms nest: `Aryl Halide` is a substring of
`Aryl Halide/Triflate`, and `Primary Amine` of `Primary Aromatic Amine`. Longest
match wins, and a shorter term covered by a longer one is not counted, otherwise
set precision is meaningless.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kcp.eval.scoring import canonicalize_smiles, fold_text

# Lower is stronger. `rdfs:label` is ChEBI's preferred name, `hasExactSynonym`
# is asserted to denote the same entity, `hasRelatedSynonym` is looser and
# routinely leaks across conjugate pairs.
TIER_LABEL = 0
TIER_EXACT = 1
TIER_RELATED = 2

_TIER_NAMES = {TIER_LABEL: "label", TIER_EXACT: "exact", TIER_RELATED: "related"}


@dataclass(frozen=True)
class NameHit:
    """One resolved mention: which entity, via which name, at which tier."""

    iri: str
    name: str
    tier: int
    start: int

    @property
    def tier_name(self) -> str:
        return _TIER_NAMES.get(self.tier, str(self.tier))


def normalize_term(value: str) -> str:
    """Fold typography and collapse whitespace for name comparison.

    `fold_text` already unifies hyphen variants and Greek letters, which is what
    keeps `N‑methyl` (typographic dash) from being read as a different compound
    than `N-methyl`.
    """
    return re.sub(r"\s+", " ", fold_text(str(value))).strip().lower()


_norm = normalize_term


def _overlaps(span: tuple[int, int], claimed: list[tuple[int, int]]) -> bool:
    """True when `span` shares any character with an already-matched span."""
    start, end = span
    return any(start < b and a < end for a, b in claimed)


class NameResolver:
    """Map chemical names in free text to entity IRIs, by tier precedence."""

    def __init__(self, entities: dict[str, dict[str, Any]]) -> None:
        # normalized name -> {tier: {iri}}
        self._owners: dict[str, dict[int, set[str]]] = {}
        self._entities = entities
        for iri, fields in entities.items():
            self._add(iri, fields.get("label"), TIER_LABEL)
            for syn in fields.get("exact_synonyms") or []:
                self._add(iri, syn, TIER_EXACT)
            for syn in fields.get("related_synonyms") or []:
                self._add(iri, syn, TIER_RELATED)
        # Longest first so maximal match falls out of iteration order.
        self._names = sorted(self._owners, key=len, reverse=True)

    def _add(self, iri: str, name: str | None, tier: int) -> None:
        if not name:
            return
        key = _norm(name)
        # One-character names would match inside almost any prose.
        if len(key) < 2:
            return
        self._owners.setdefault(key, {}).setdefault(tier, set()).add(iri)

    @classmethod
    def from_json(cls, path: str | Path) -> NameResolver:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload.get("entities") or {})

    @property
    def entities(self) -> dict[str, dict[str, Any]]:
        return self._entities

    def owner_of(self, name: str) -> str | None:
        """The single entity a name denotes, or None if tied within its tier."""
        tiers = self._owners.get(_norm(name))
        if not tiers:
            return None
        best = min(tiers)
        owners = tiers[best]
        return next(iter(owners)) if len(owners) == 1 else None

    def find(self, text: str) -> list[NameHit]:
        """Every entity mentioned in `text`, longest names first, no overlaps."""
        if not text:
            return []
        haystack = _norm(text)
        hits: list[NameHit] = []
        claimed: list[tuple[int, int]] = []
        for name in self._names:
            for match in re.finditer(
                rf"(?<!\w){re.escape(name)}(?!\w)", haystack
            ):
                span = (match.start(), match.end())
                # Maximal match: names are scanned longest-first and must not
                # overlap. Nesting is not enough -- in "the hydrogen sulfate
                # ion", `sulfate ion` (a different ChEBI entity) only partially
                # overlaps `hydrogen sulfate`, and counting both would invent a
                # second candidate and wrongly make the answer look hedged.
                if _overlaps(span, claimed):
                    continue
                iri = self.owner_of(name)
                if iri is None:
                    # Ambiguous names still consume their span so a nested
                    # shorter name cannot resolve inside them.
                    claimed.append(span)
                    continue
                tiers = self._owners[name]
                hits.append(
                    NameHit(iri=iri, name=name, tier=min(tiers), start=span[0])
                )
                claimed.append(span)
        hits.sort(key=lambda h: h.start)
        return hits

    def resolve(self, text: str, *, exclude: Iterable[str] = ()) -> list[str]:
        """Distinct entity IRIs mentioned, in order, minus `exclude`."""
        skip = set(exclude)
        out: list[str] = []
        for hit in self.find(text):
            if hit.iri in skip or hit.iri in out:
                continue
            out.append(hit.iri)
        return out


# Spotting SMILES in prose is a precision/recall trade: short organic SMILES are
# indistinguishable from English words ("NO", "IN" and "CONS" all parse). We
# accept a token only with a structural cue (bracket, branch, bond, ring digit,
# lowercase aromatic) or, failing that, three or more characters drawn purely
# from the uppercase organic subset -- which admits `CCO` for ethanol while
# still rejecting two-letter words.
_SMILES_TOKEN_RE = re.compile(r"[A-Za-z0-9@+\-\[\]\(\)=#$:/\\%\.]{2,}")
_SMILES_CUE_RE = re.compile(r"[\[\]\(\)=#@]|[0-9]|[bcnops]")
_ORGANIC_ONLY_RE = re.compile(r"^[CNOSPFIBH]{3,}$")
_FORMULA_LIKE_RE = re.compile(r"^[A-Z][a-z]?\d*$")

# Prose punctuation that can hug a SMILES token. Brackets and parentheses are
# deliberately absent: they are SMILES syntax, so stripping them would corrupt
# `[OH-]`. A wrapping pair is handled separately.
_PROSE_EDGE = "\"'`.,;:!?*"


def _prose_tokens(text: str) -> set[str]:
    """Whitespace-delimited tokens of `text`, freed of surrounding prose marks."""
    tokens: set[str] = set()
    for raw in str(text).split():
        token = raw.strip(_PROSE_EDGE)
        if not token:
            continue
        tokens.add(token)
        # "(CCO)" and "**CCO**" are prose wrappers, but "(CCO)" is also valid
        # SMILES, so keep both readings.
        if token.startswith("(") and token.endswith(")"):
            tokens.add(token[1:-1].strip(_PROSE_EDGE))
    return {t for t in tokens if t}


class StructureResolver:
    """Extract structures from free text and reduce them to InChIKeys."""

    def __init__(self) -> None:
        self._cache: dict[str, str | None] = {}

    def to_inchikey(self, smiles: str) -> str | None:
        text = str(smiles).strip()
        if text in self._cache:
            return self._cache[text]
        key = self._compute(text)
        self._cache[text] = key
        return key

    @staticmethod
    def _compute(smiles: str) -> str | None:
        try:
            from rdkit import Chem
            from rdkit import RDLogger
        except ImportError:  # pragma: no cover - rdkit is a core dependency
            return None
        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        try:
            return Chem.MolToInchiKey(mol)
        except Exception:  # noqa: BLE001 - InChI can fail on odd valences
            return None

    def candidates(self, text: str) -> list[str]:
        """Substrings of `text` that plausibly are SMILES."""
        if not text:
            return []
        out: list[str] = []
        for match in _SMILES_TOKEN_RE.finditer(text):
            token = match.group(0).strip(".,;:")
            if len(token) < 2 or token in out:
                continue
            if not _SMILES_CUE_RE.search(token) and not _ORGANIC_ONLY_RE.match(token):
                continue
            # "H2O"/"Na" style formulas parse as SMILES but are not structures
            # the model was asked for, and would resolve to the wrong key.
            if _FORMULA_LIKE_RE.match(token):
                continue
            out.append(token)
        return out

    def find(self, text: str) -> list[str]:
        """InChIKeys for every parsable structure in `text`, in order."""
        keys: list[str] = []
        for token in self.candidates(text):
            key = self.to_inchikey(token)
            if key and key not in keys:
                keys.append(key)
        return keys

    def mentions_literally(self, text: str, gold_smiles: str) -> bool:
        """True when the gold SMILES appears verbatim as a standalone token.

        Extraction heuristics can only ever be approximate, so grading also
        looks for the gold string itself. This is gold-directed and therefore
        cannot invent false positives, and it rescues answers the general
        extractor would drop. Case matters: in SMILES, `co` is not `CO`.

        Matching is done on whole whitespace-delimited tokens, not substrings:
        water canonicalises to `O`, which as a substring would hit the oxygen
        inside oxonium's `[O+]` and so score its own conjugate acid as correct.
        """
        forms = {str(gold_smiles).strip()}
        canonical = canonicalize_smiles(gold_smiles)
        if canonical:
            forms.add(canonical)
        forms.discard("")
        return bool(forms & _prose_tokens(text))

    def matches(self, text: str, gold_smiles: str) -> bool:
        """True when `text` contains a structure identical to `gold_smiles`.

        Compares whole InChIKeys, never the 14-character skeleton block. For
        conjugate pairs the skeleton is identical and only the final
        protonation character differs -- water, oxonium and hydroxide are all
        `XLYOFNOQVPJJNP-UHFFFAOYSA-{N,O,M}` -- so a prefix comparison would
        mark essentially every answer in this suite correct.
        """
        gold = self.to_inchikey(gold_smiles)
        if gold and gold in self.find(text):
            return True
        return self.mentions_literally(text, gold_smiles)


class VocabularyResolver:
    """Maximal-match resolution of free text against a closed term vocabulary."""

    def __init__(self, terms: Sequence[str]) -> None:
        self._by_norm: dict[str, str] = {}
        for term in terms:
            key = _norm(term)
            if len(key) >= 2:
                self._by_norm.setdefault(key, str(term))
        self._names = sorted(self._by_norm, key=len, reverse=True)

    def __len__(self) -> int:
        return len(self._by_norm)

    @property
    def terms(self) -> list[str]:
        return sorted(self._by_norm.values())

    def find(self, text: str) -> list[str]:
        """Canonical terms present in `text`, longest match wins, no overlaps.

        Scanning is longest-first so a nested term cannot claim a span, but the
        result is ordered by position in the text, which makes a verdict far
        easier to check against the response by eye.
        """
        if not text:
            return []
        haystack = normalize_term(text)
        found: list[tuple[int, str]] = []
        claimed: list[tuple[int, int]] = []
        for name in self._names:
            for match in re.finditer(
                rf"(?<!\w){re.escape(name)}(?!\w)", haystack
            ):
                span = (match.start(), match.end())
                if _overlaps(span, claimed):
                    continue
                claimed.append(span)
                term = self._by_norm[name]
                if all(term != seen for _, seen in found):
                    found.append((span[0], term))
        return [term for _, term in sorted(found)]
