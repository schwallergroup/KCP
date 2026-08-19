"""Identity-based graders for the acid-base and rxclass suites.

Everything here is a pure function of `(response_text, task_dict)`, so verdicts
are unit-testable without model calls and every arm goes through one code path.

The suites are graded on identity rather than string overlap:

* acid-base -- the response is resolved to ChEBI entity IRIs (via every name
  ChEBI attests) and to InChIKeys (via RDKit), then compared to the task's
  `answer_iri` / `answer_smiles`. Either route can carry the item.
* rxclass `f1` -- set precision/recall/F1 against the cartridge's closed
  functional-group vocabulary, with maximal match, so naming a wrong group
  costs precision instead of being ignored.
* rxclass `f2`/`f3` -- polarity of the asserted proposition, with an explicit
  `undetermined` bucket rather than silently scoring a hedge.
* rxclass `f4` -- which of the two class names offered by the question was
  chosen.

Two verdicts are reported wherever the distinction is meaningful:
`lenient` (the gold identity is among those given) and `strict` (it is the only
one), so a response hedging across several compounds cannot pass as a hit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kcp.eval.resolve import (
    NameResolver,
    StructureResolver,
    VocabularyResolver,
    normalize_term,
)
from kcp.eval.scoring import score_expectation

RXCLASS_NS = "https://kcp.dev/rxclass#"


@dataclass(frozen=True)
class Verdict:
    """One graded item. `lenient`/`strict` are the headline numbers."""

    lenient: bool
    strict: bool
    naive: bool
    route: str
    resolved: tuple[str, ...] = ()
    gold: tuple[str, ...] = ()
    unresolved: bool = False
    ambiguous: bool = False
    abstained: bool = False
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    detail: str = ""


# Refusals must be separated from grader blindness: both leave nothing to
# resolve, but one is the model declining and the other is our table being too
# narrow, and only the second would invalidate the metric.
_ABSTAIN_RE = re.compile(
    r"\b(?:not\s+(?:found|listed|present|available|in\s+the\s+cartridge)"
    r"|could\s*n[o']?t\s+find|cannot\s+find|can\s*not\s+find|unable\s+to\s+(?:find|locate)"
    r"|does\s+not\s+contain|do\s+not\s+contain|no\s+(?:information|record|entry|data)"
    r"|not\s+explicitly\s+(?:listed|stated|present)"
    r"|insufficient\s+information|i\s+don'?t\s+know)\b",
    re.IGNORECASE,
)


def detect_abstention(response: str) -> bool:
    """True when the response declines rather than answers."""
    return bool(_ABSTAIN_RE.search(str(response or "")))


def naive_correct(response: str, task: dict[str, Any]) -> bool:
    """The pre-existing substring/SMILES verdict, kept for side-by-side tables."""
    expect = task.get("expect") or {}
    if not expect:
        return False
    correct, _ = score_expectation(expect, answer=response, grounding_iris=[])
    return bool(correct)


# --------------------------------------------------------------------------
# acid-base
# --------------------------------------------------------------------------


class AcidBaseGrader:
    """Grade conjugate acid/base answers by chemical identity."""

    def __init__(self, resolver: NameResolver) -> None:
        self.names = resolver
        self.structures = StructureResolver()
        # InChIKey -> IRI, so a structural answer lands on the same identity
        # space as a named one and the two routes can be compared.
        self._key_to_iri: dict[str, str] = {}
        for iri, fields in resolver.entities.items():
            smiles = fields.get("smiles")
            if not smiles:
                continue
            key = self.structures.to_inchikey(smiles)
            if key:
                self._key_to_iri.setdefault(key, iri)

    def _entities_named(self, text: str, exclude: set[str]) -> list[str]:
        return [i for i in self.names.resolve(text) if i not in exclude]

    def grade(self, response: str, task: dict[str, Any]) -> Verdict:
        response = str(response or "")
        gold_iri = str(task.get("answer_iri") or "")
        gold_smiles = str(task.get("answer_smiles") or "")
        input_iri = str(task.get("input_iri") or "")
        # The question restates its own input, and models echo it. Discount it,
        # unless it is somehow also the answer.
        echoed = {input_iri} if input_iri and input_iri != gold_iri else set()

        named = self._entities_named(response, echoed)
        by_name = gold_iri in named

        keys = self.structures.find(response)
        input_key = None
        input_smiles = str(task.get("input_smiles") or "")
        if input_smiles:
            input_key = self.structures.to_inchikey(input_smiles)
        by_structure = self.structures.matches(response, gold_smiles)

        # Fold structures into the same identity space as names.
        candidates: list[str] = list(named)
        for key in keys:
            if input_key and key == input_key:
                continue
            mapped = self._key_to_iri.get(key)
            label = mapped or f"inchikey:{key}"
            if mapped and mapped in echoed:
                continue
            if label not in candidates:
                candidates.append(label)
        if by_structure and gold_iri and gold_iri not in candidates:
            candidates.append(gold_iri)

        route = "both" if by_name and by_structure else (
            "name" if by_name else "structure" if by_structure else "none"
        )
        lenient = by_name or by_structure
        others = [c for c in candidates if c != gold_iri]
        return Verdict(
            lenient=lenient,
            strict=lenient and not others,
            naive=naive_correct(response, task),
            route=route,
            resolved=tuple(candidates),
            gold=(gold_iri,),
            unresolved=not candidates,
            ambiguous=len(candidates) > 1,
            abstained=detect_abstention(response),
            detail="" if lenient else f"others={len(others)}",
        )


# --------------------------------------------------------------------------
# rxclass
# --------------------------------------------------------------------------


def load_rxclass_vocabularies(abox: str | Path) -> tuple[list[str], list[str]]:
    """Return (functional groups, mechanism/class names) asserted by the cartridge."""
    import rdflib

    graph = rdflib.Graph()
    graph.parse(str(abox), format="turtle")
    groups = {
        str(o)
        for o in graph.objects(None, rdflib.URIRef(RXCLASS_NS + "hasFunctionalGroup"))
    }
    mechanisms = {
        str(o)
        for o in graph.objects(None, rdflib.URIRef(RXCLASS_NS + "hasMechanism"))
    }
    return sorted(groups), sorted(mechanisms)


# A leading verdict word is the most reliable polarity signal: answers state the
# verdict first and elaborate afterwards.
_LEADING_VERDICT_RE = re.compile(
    r"^\W{0,4}(yes|no|true|false|correct|incorrect)\b", re.IGNORECASE
)
# Negation of the proposition. "these do not proceed via SNAr" carries no token
# "no" at all, which is exactly why token matching mis-scored it.
_NEGATIVE_RE = re.compile(
    r"\b(?:do|does|did|is|are|was|were|would|will|can|cannot)\s*n[o']?t\b"
    r"|\bn't\b"
    r"|\bnot\s+(?:a|an|the)?\s*(?:type|kind|form|subclass|example)\b"
    r"|\bnot\s+(?:proceed|classified|considered|typically|generally|usually)\b"
    r"|\b(?:incorrect|false|untrue|unrelated|distinct\s+from|different\s+from)\b"
    r"|\brather\s+than\b|\binstead\s+of\b|\bno,\b",
    re.IGNORECASE,
)
# Deliberately narrow. Cues like "proceeds via ..." or "is classified as ..."
# affirm *something*, not necessarily the proposition asked about: "classified
# as SN2 rather than SNAr" is a no to an SNAr question. Deciding which mechanism
# was asserted is the job of `BooleanGrader.implicit_polarity`, which compares
# it to the proposition instead of guessing from sentence shape.
_POSITIVE_RE = re.compile(
    r"\byes\b|\b(?:is|are)\s+(?:a|an)\s+(?:type|kind|form|subclass|example)\s+of\b"
    r"|\b(?:do|does)\s+indeed\b|\b(?:do|does)\s+proceed\b"
    r"|\b(?:correct|true|indeed|affirmative)\b",
    re.IGNORECASE,
)


def detect_polarity(response: str) -> bool | None:
    """True/False for the asserted proposition, or None when undetermined.

    Ordered so the strongest evidence wins: an explicit leading verdict, then
    whichever cue appears first. Returning None keeps hedges out of both
    buckets instead of crediting them to one.
    """
    text = re.sub(r"\s+", " ", str(response or "")).strip()
    if not text:
        return None

    lead = _LEADING_VERDICT_RE.match(text)
    if lead:
        return lead.group(1).lower() in {"yes", "true", "correct"}

    neg = _NEGATIVE_RE.search(text)
    pos = _POSITIVE_RE.search(text)
    if neg and pos:
        return neg.start() > pos.start()
    if neg:
        return False
    if pos:
        return True
    return None


# The proposition a yes/no question asserts. f2 asks whether a mechanism
# applies, f3 whether a class falls under a parent.
_PROPOSITION_RES = (
    re.compile(r"\bproceed(?:s)?\s+(?:by|via|through)\s+(.+?)\s*\??\s*$", re.IGNORECASE),
    re.compile(r"\ba\s+type\s+of\s+(.+?)\s*\??\s*$", re.IGNORECASE),
)

# Chemists answer with the abbreviation. Without these, a response of
# "N-substitution with Heteroaryl Halides (SNAr)" would not be recognised as
# asserting nucleophilic aromatic substitution.
_MECHANISM_ALIASES: dict[str, tuple[str, ...]] = {
    "nucleophilic aromatic substitution": ("snar", "s_nar", "sn ar"),
    "nucleophilic substitution": ("sn2", "sn1"),
    "reductive amination": ("ra",),
}


def extract_proposition(question: str) -> str | None:
    """The claim a yes/no question puts to the model, or None if not recognised."""
    text = str(question or "").strip()
    for pattern in _PROPOSITION_RES:
        match = pattern.search(text)
        if match:
            return match.group(1).strip()
    return None


def _asserts(text: str, proposition: str) -> bool:
    """True when normalised `text` claims `proposition`, directly or by alias."""
    prop = normalize_term(proposition)
    if not prop:
        return False
    if prop in text:
        return True
    for alias in _MECHANISM_ALIASES.get(prop, ()):
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text):
            return True
    return False


class BooleanGrader:
    """f2/f3: polarity of the asserted proposition, explicit or implied."""

    def __init__(self, mechanisms: list[str]) -> None:
        self.mechanisms = VocabularyResolver(mechanisms)

    def implicit_polarity(self, response: str, task: dict[str, Any]) -> bool | None:
        """Read a verdict from an answer that names a mechanism instead of yes/no.

        Models frequently answer "Do these proceed by nucleophilic aromatic
        substitution?" with a mechanism name. Naming the queried mechanism is a
        yes; naming a different one is a no. Terms the question already supplied
        are ignored, so merely echoing the subject stays undetermined.
        """
        proposition = extract_proposition(task.get("question", ""))
        if not proposition:
            return None
        text = normalize_term(response)
        if not text:
            return None
        if _asserts(text, proposition):
            return True
        named = set(self.mechanisms.find(str(response or "")))
        echoed = set(self.mechanisms.find(str(task.get("question") or "")))
        other = {
            m
            for m in named - echoed
            if not _asserts(normalize_term(m), proposition)
        }
        return False if other else None

    def grade(self, response: str, task: dict[str, Any]) -> Verdict:
        gold_tokens = [
            str(x).strip().lower()
            for x in (task.get("expect") or {}).get("answer_contains") or []
        ]
        gold = True if "yes" in gold_tokens else False if "no" in gold_tokens else None

        got = detect_polarity(response)
        route = "polarity"
        if got is None:
            got = self.implicit_polarity(response, task)
            route = "polarity-implied"
        correct = got is not None and gold is not None and got == gold
        return Verdict(
            lenient=correct,
            strict=correct,
            naive=naive_correct(response, task),
            route=route if got is not None else "polarity-undetermined",
            resolved=("undetermined",) if got is None else ("yes" if got else "no",),
            gold=("yes" if gold else "no",) if gold is not None else (),
            unresolved=got is None,
            abstained=detect_abstention(response),
            detail="undetermined" if got is None else "",
        )


_CHOICE_LEAD_RE = re.compile(r"classification\s+", re.IGNORECASE)


def split_choice_options(question: str, gold: str) -> tuple[str, str | None]:
    """Recover the two class names a forced-choice question offers.

    Splitting on " or " is wrong here: the gold itself contains it
    ("Alkylation with Alkyl Halides or Sulfonates (SN2 type)"). Anchoring on the
    known gold inside the option segment avoids that.
    """
    text = str(question or "").strip().rstrip("?").strip()
    match = _CHOICE_LEAD_RE.search(text)
    segment = text[match.end():] if match else text
    if gold and gold in segment:
        if segment.startswith(gold):
            other = segment[len(gold):].strip()
            other = re.sub(r"^or\s+", "", other, flags=re.IGNORECASE).strip()
        elif segment.endswith(gold):
            other = segment[: -len(gold)].strip()
            other = re.sub(r"\s+or$", "", other, flags=re.IGNORECASE).strip()
        else:
            other = ""
        return gold, other or None
    parts = re.split(r"\s+or\s+", segment)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return gold, None


# Tokens too generic to tell two class names apart.
_CHOICE_STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "or", "and", "with", "by", "via", "to", "in",
        "for", "from", "type", "types", "reaction", "reactions", "typical",
        "classification", "class", "is", "are", "this", "that", "using",
    }
)
# Clauses that mention an option in order to reject it or contrast against it.
# Without "unlike"/"in contrast", "Unlike Gabriel Synthesis, this is Alkylation"
# would be read as choosing Gabriel.
_NEGATED_CLAUSE_RE = re.compile(
    r"\b(?:not|never|rather\s+than|instead\s+of|as\s+opposed\s+to|unlike"
    r"|in\s+contrast|by\s+contrast|compared\s+(?:to|with)|versus|vs\.?"
    r"|is\s*n[o']?t|are\s*n[o']?t|does\s*n[o']?t|do\s*n[o']?t|would\s*n[o']?t)\b",
    re.IGNORECASE,
)


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", normalize_term(text)) if t}


def _affirmed_text(text: str) -> str:
    """Drop clauses that negate, so "X, not Y" is not read as choosing Y."""
    parts = re.split(
        r"(?:[.;,:]|\bbut\b|\bwhereas\b|\bwhile\b|\bthough\b)", str(text or "")
    )
    kept = [p for p in parts if not _NEGATED_CLAUSE_RE.search(p)]
    return " . ".join(kept)


def _distinctive_tokens(option: str, rival: str | None) -> set[str]:
    option_tokens = _tokens(option)
    rival_tokens = _tokens(rival) if rival else set()
    distinctive = {
        t
        for t in option_tokens - rival_tokens
        if len(t) >= 2 and t not in _CHOICE_STOPWORDS
    }
    if not distinctive:
        distinctive = {t for t in option_tokens if t not in _CHOICE_STOPWORDS}
    return distinctive


def _option_position(response: str, option: str, rival: str | None) -> int | None:
    """Where the response first leans towards an option, or None."""
    haystack = normalize_term(response)
    best: int | None = None
    for token in _distinctive_tokens(option, rival):
        match = re.search(rf"(?<!\w){re.escape(token)}(?!\w)", haystack)
        if match and (best is None or match.start() < best):
            best = match.start()
    return best


def _option_coverage(response: str, option: str, rival: str | None) -> float:
    """Share of an option's distinguishing tokens present in the response.

    A forced choice is decided by which option the response leans towards, not
    by whether it reproduced a label verbatim: models answer f4 with
    "Alkylation with Alkyl Halides (SN2 type)", dropping "or Sulfonates" from
    the official name. Requiring the exact string would score every one of
    those wrong for a nomenclature difference, which is the artifact this
    grader exists to remove.
    """
    distinctive = _distinctive_tokens(option, rival)
    if not distinctive:
        return 0.0
    present = distinctive & _tokens(response)
    return len(present) / len(distinctive)


def grade_choice_row(response: str, task: dict[str, Any]) -> Verdict:
    """f4: did the response pick the gold class or the distractor?"""
    expect = (task.get("expect") or {}).get("answer_contains") or []
    gold = str(expect[0]) if expect else ""
    gold_opt, other_opt = split_choice_options(task.get("question", ""), gold)

    text = _affirmed_text(response)
    gold_score = _option_coverage(text, gold_opt, other_opt)
    other_score = _option_coverage(text, other_opt, gold_opt) if other_opt else 0.0

    threshold = 0.5
    gold_present = gold_score >= threshold
    other_present = other_score >= threshold

    tied = False
    if gold_present and other_present:
        # Verbose answers state the choice first and then contrast it against
        # the rival, so the earlier mention is the one being asserted.
        gold_at = _option_position(text, gold_opt, other_opt)
        other_at = _option_position(text, other_opt, gold_opt)
        if gold_at is not None and (other_at is None or gold_at < other_at):
            picked_gold, picked_other = True, False
        elif other_at is not None and (gold_at is None or other_at < gold_at):
            picked_gold, picked_other = False, True
        else:
            picked_gold = picked_other = False
            tied = True
    else:
        picked_gold = gold_present and gold_score > other_score
        picked_other = other_present and other_score > gold_score

    resolved: tuple[str, ...] = ()
    if picked_gold:
        resolved = (gold_opt,)
    elif picked_other and other_opt:
        resolved = (other_opt,)
    elif tied:
        resolved = (gold_opt, str(other_opt))
    return Verdict(
        lenient=picked_gold,
        strict=picked_gold,
        naive=naive_correct(response, task),
        route="choice",
        resolved=resolved,
        gold=(gold_opt,),
        unresolved=not resolved,
        ambiguous=tied,
        abstained=detect_abstention(response),
        detail=f"gold={gold_score:.2f} other={other_score:.2f}",
    )


class FunctionalGroupGrader:
    """f1: set-valued grading against the closed functional-group vocabulary."""

    def __init__(self, terms: list[str]) -> None:
        self.vocab = VocabularyResolver(terms)

    def grade(self, response: str, task: dict[str, Any]) -> Verdict:
        gold_raw = (task.get("expect") or {}).get("answer_contains") or []
        gold = {normalize_term(x) for x in gold_raw if str(x).strip()}
        predicted = {normalize_term(x) for x in self.vocab.find(str(response or ""))}
        # A term the question itself supplies is not evidence the model knew it.
        # f1 questions are bare SMIRKS today, so this normally removes nothing.
        echoed = {normalize_term(x) for x in self.vocab.find(str(task.get("question") or ""))}
        predicted -= echoed - gold

        hits = predicted & gold
        precision = len(hits) / len(predicted) if predicted else 0.0
        recall = len(hits) / len(gold) if gold else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        return Verdict(
            lenient=bool(gold) and recall == 1.0,
            strict=bool(gold) and predicted == gold,
            naive=naive_correct(response, task),
            route="vocab",
            resolved=tuple(sorted(predicted)),
            gold=tuple(sorted(gold)),
            unresolved=not predicted,
            ambiguous=len(predicted) > len(gold),
            precision=precision,
            recall=recall,
            f1=f1,
            detail=f"extra={len(predicted - gold)}",
        )


@dataclass
class RxClassGrader:
    """Dispatch an rxclass item to its family's grader."""

    groups: list[str] = field(default_factory=list)
    mechanisms: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._f1 = FunctionalGroupGrader(self.groups)
        self._boolean = BooleanGrader(self.mechanisms)

    @classmethod
    def from_cartridge(cls, abox: str | Path) -> RxClassGrader:
        groups, mechanisms = load_rxclass_vocabularies(abox)
        return cls(groups=groups, mechanisms=mechanisms)

    def grade(self, response: str, task: dict[str, Any]) -> Verdict:
        family = str(task.get("family") or "")
        base = family.split("-")[0]
        if base == "f1":
            return self._f1.grade(response, task)
        if base in {"f2", "f3"}:
            return self._boolean.grade(response, task)
        if base == "f4":
            return grade_choice_row(response, task)
        # Multi-hop rxclass hierarchy tasks: forced-choice of an ancestor family,
        # or a yes/no "is X a kind of Y" proposition N tiers up.
        if family.startswith("mh-rx"):
            if "choice" in family:
                return grade_choice_row(response, task)
            return self._boolean.grade(response, task)
        raise ValueError(f"unknown rxclass family: {family!r}")
