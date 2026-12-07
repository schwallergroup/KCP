"""Strict, typed scoring of a task expectation against an agent answer.

Expectation keys (all optional, AND-combined unless noted):

- ``answer_contains``: every needle must match on word/token boundaries
  (case-insensitive, after folding typographic dashes and Greek letters).
- ``answer_any``: at least one needle matches (same matcher).
- ``answer_regex``: full regex search against the answer.
- ``smiles_equals``: RDKit-canonicalize both sides and compare.
- ``numeric_equals``: ``{value, tol}``; extract numbers from the answer.
- ``grounding_iris``: citation check only (``grounded``). Does **not**
  decide ``correct`` when a chemical gold is also present
  (``answer_contains`` / ``smiles_equals`` / etc.). IRI-only tasks still
  require the field for ``correct``.
- ``grounding_iris_any``: at least one listed IRI in that field (same
  rule: citation-only when chemical gold exists).
- ``forbid_contains``: fails if any needle matches (word-boundary).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskRecord:
    """Outcome of one agent run on one task."""

    task_id: str
    domain: str = ""
    access_mode: str = ""
    backbone_policy: str = ""
    tags: list[str] = field(default_factory=list)
    correct: bool = False
    grounded: bool = False
    grounding_iris: list[str] = field(default_factory=list)
    claimed_without_iri: int = 0
    tool_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


_WORD_RE_CACHE: dict[str, re.Pattern[str]] = {}
_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.\d+|\d+\.|\.\d+|\d+)(?:[eE][-+]?\d+)?")

# Models render chemical names with typographic dashes and Greek letters while
# ontology labels use ASCII hyphens and spelled-out prefixes ("3alpha"). Both
# sides are folded so `answer_contains` grades chemistry, not typography.
_DASH_CHARS = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u2043\ufe58\ufe63\uff0d"
_GREEK_WORDS = {
    "\u03b1": "alpha",
    "\u03b2": "beta",
    "\u03b3": "gamma",
    "\u03b4": "delta",
    "\u03b5": "epsilon",
    "\u03b6": "zeta",
    "\u03b7": "eta",
    "\u03b8": "theta",
    "\u03b9": "iota",
    "\u03ba": "kappa",
    "\u03bb": "lambda",
    "\u03bc": "mu",
    "\u03bd": "nu",
    "\u03be": "xi",
    "\u03c0": "pi",
    "\u03c1": "rho",
    "\u03c3": "sigma",
    "\u03c2": "sigma",
    "\u03c4": "tau",
    "\u03c5": "upsilon",
    "\u03c6": "phi",
    "\u03c7": "chi",
    "\u03c8": "psi",
    "\u03c9": "omega",
}
_TEXT_FOLD = {ord(c): "-" for c in _DASH_CHARS}
_TEXT_FOLD[0x00A0] = " "
_TEXT_FOLD[0x2019] = "'"
for _greek, _word in _GREEK_WORDS.items():
    _TEXT_FOLD[ord(_greek)] = _word
    _TEXT_FOLD[ord(_greek.upper())] = _word


def fold_text(value: str) -> str:
    """Fold typographic variants so gold and answer compare on chemistry."""
    if not value:
        return ""
    return unicodedata.normalize("NFKC", str(value)).translate(_TEXT_FOLD)


_CHOICE_LETTER_RE = re.compile(r"(?i)(?:answer\s*[:=]\s*)?(?:\(|\[)?\b([A-D])\b(?:\)|\])?")
# CHEBI:n / ChEBI:n / CHEBI_n / OBO PURL → canonical PURL for matching.
_CHEBI_ID_RE = re.compile(
    r"(?:https?://purl\.obolibrary\.org/obo/CHEBI_|CHEBI[:_])(\d+)",
    re.IGNORECASE,
)


def canonical_grounding_iri(value: str) -> str:
    """Normalize ChEBI short IDs and PURLs to the OBO PURL; else strip."""
    text = str(value).strip()
    m = _CHEBI_ID_RE.search(text)
    if m:
        return f"http://purl.obolibrary.org/obo/CHEBI_{m.group(1)}"
    return text


def _normalize_iri_set(iris: Sequence[str]) -> set[str]:
    out: set[str] = set()
    for iri in iris:
        raw = str(iri).strip()
        if not raw:
            continue
        out.add(raw)
        out.add(canonical_grounding_iri(raw))
    return out


SubjectExistsFn = Callable[[str], bool]


def extract_choice_letter(answer: str) -> str | None:
    """Extract MCQ option letter from common answer formats."""
    text = (answer or "").strip()
    if not text:
        return None
    # Prefer explicit "Answer: B" / "(B)" / leading "B".
    m = re.search(r"(?i)\banswer\s*[:=]\s*\(?([A-D])\)?", text)
    if m:
        return m.group(1).upper()
    m = re.match(r"^\s*\(?([A-D])\)?\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"\(([A-D])\)", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # Lone letter somewhere with word boundaries.
    m = re.search(r"(?<![A-Za-z0-9])([A-D])(?![A-Za-z0-9])", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


def _match_choice_equals(answer: str, expected: Any, options: dict[str, str] | None) -> bool:
    want = str(expected).strip().upper()
    letter = extract_choice_letter(answer)
    if letter is not None and letter == want:
        return True
    # Also accept restated option text when options map is provided.
    if options:
        opt_text = options.get(want) or options.get(want.lower())
        if opt_text and word_boundary_match(answer, str(opt_text)):
            return True
    return False


class DegenerateExpectationError(ValueError):
    """Raised when a task expectation is too short / degenerate at load time."""


def _word_boundary_pattern(needle: str) -> re.Pattern[str]:
    needle = fold_text(needle)
    key = needle.lower()
    cached = _WORD_RE_CACHE.get(key)
    if cached is not None:
        return cached
    escaped = re.escape(needle)
    # Word/token boundaries: alphanumeric edges, else non-alphanumeric flanks.
    if re.fullmatch(r"[A-Za-z0-9]+", needle):
        pat = re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", re.IGNORECASE)
    else:
        pat = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)
    _WORD_RE_CACHE[key] = pat
    return pat


def word_boundary_match(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    return _word_boundary_pattern(needle).search(fold_text(haystack)) is not None


def canonicalize_smiles(smiles: str) -> str | None:
    try:
        from rdkit import Chem
    except ImportError:  # pragma: no cover
        return None
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def extract_numbers(text: str) -> list[float]:
    out: list[float] = []
    for m in _NUMBER_RE.finditer(text):
        try:
            out.append(float(m.group(0)))
        except ValueError:
            continue
    return out


def validate_expect(expect: dict[str, Any], *, task_id: str = "") -> None:
    """Reject degenerate ``answer_contains`` needles shorter than 2 chars."""
    covered_by_smiles = {str(x).strip() for x in (expect.get("smiles_equals") or [])}
    for needle in expect.get("answer_contains") or []:
        s = str(needle)
        if len(s) < 2 and s.strip() not in covered_by_smiles:
            tid = task_id or "<unknown>"
            raise DegenerateExpectationError(
                f"task {tid}: answer_contains needle {s!r} is shorter than 2 "
                "characters and is not covered by smiles_equals"
            )


def validate_task(task: dict[str, Any]) -> None:
    validate_expect(task.get("expect") or {}, task_id=str(task.get("id") or ""))


def _match_contains(answer: str, needles: Sequence[Any]) -> bool:
    return all(word_boundary_match(answer, str(n)) for n in needles)


def _match_any(answer: str, needles: Sequence[Any]) -> bool:
    return any(word_boundary_match(answer, str(n)) for n in needles)


def _match_smiles(answer: str, expected: Sequence[Any]) -> bool:
    candidates = [answer.strip()]
    # Pull SMILES-like tokens (allow common SMILES charset).
    candidates.extend(re.findall(r"[A-Za-z0-9@+\-\[\]\(\)=#\$:/\.\\%]+", answer))
    canon_answer: set[str] = set()
    for c in candidates:
        can = canonicalize_smiles(c)
        if can is not None:
            canon_answer.add(can)
    if not canon_answer:
        return False
    for exp in expected:
        can_e = canonicalize_smiles(str(exp))
        if can_e is None:
            return False
        if can_e not in canon_answer:
            return False
    return True


def _match_numeric(answer: str, spec: dict[str, Any]) -> bool:
    value = float(spec["value"])
    tol = float(spec.get("tol", 0.0))
    nums = extract_numbers(answer)
    return any(abs(n - value) <= tol for n in nums)


def score_expectation(
    expect: dict[str, Any],
    *,
    answer: str,
    grounding_iris: Sequence[str],
) -> tuple[bool, bool]:
    """
    Return ``(correct, grounded)`` for one answer against ``expect``.

    ``grounded``: response supplied at least one IRI in the field, and when the
    task lists required IRIs, all of them are present in that field.

    ``correct`` is the chemical answer. Missing IRIs do not fail ``correct``
    when a chemical gold is present; they only fail ``grounded``.
    """
    iris = [str(x) for x in grounding_iris]
    iris_set = _normalize_iri_set(iris)
    correct = True

    contains = expect.get("answer_contains") or []
    if contains and not _match_contains(answer, contains):
        correct = False

    any_needles = expect.get("answer_any") or []
    if any_needles and not _match_any(answer, any_needles):
        correct = False

    for pat in expect.get("answer_regex") or []:
        if re.search(str(pat), answer) is None:
            correct = False
            break

    smiles = expect.get("smiles_equals") or []
    if smiles and not _match_smiles(answer, smiles):
        correct = False

    numeric = expect.get("numeric_equals")
    if numeric is not None:
        specs = numeric if isinstance(numeric, list) else [numeric]
        for spec in specs:
            if not isinstance(spec, dict) or not _match_numeric(answer, spec):
                correct = False
                break

    choice = expect.get("choice_equals")
    if choice is not None:
        options = expect.get("choices") if isinstance(expect.get("choices"), dict) else None
        if not _match_choice_equals(answer, choice, options):
            correct = False

    chemical_gold = bool(
        contains
        or any_needles
        or (expect.get("answer_regex") or [])
        or smiles
        or numeric is not None
        or choice is not None
    )

    required = [canonical_grounding_iri(str(i)) for i in (expect.get("grounding_iris") or [])]
    iris_ok = (not required) or all(i in iris_set for i in required)

    any_iris = [canonical_grounding_iri(str(i)) for i in (expect.get("grounding_iris_any") or [])]
    any_iris_ok = (not any_iris) or any(i in iris_set for i in any_iris)

    # Identifier recitation is not chemical understanding: IRIs gate ``correct``
    # only on IRI-only tasks.
    if not chemical_gold and (not iris_ok or not any_iris_ok):
        correct = False

    forbid = expect.get("forbid_contains") or []
    if forbid and _match_any(answer, forbid):
        correct = False

    if required:
        grounded = all(i in iris_set for i in required)
    else:
        grounded = bool(iris)

    return correct, grounded


def verifiable_iris(
    cited: Sequence[str],
    subject_exists: SubjectExistsFn | None,
) -> dict[str, Any]:
    """Of cited IRIs, how many exist as a subject in the read set."""
    cited_list = [str(x) for x in cited]
    if subject_exists is None:
        return {
            "cited_iris": cited_list,
            "verifiable_iris": None,
            "verifiable_count": None,
            "citation_precision": None,
        }
    ok_iris = [i for i in cited_list if subject_exists(i) or subject_exists(canonical_grounding_iri(i))]
    prec = (len(ok_iris) / len(cited_list)) if cited_list else None
    return {
        "cited_iris": cited_list,
        "verifiable_iris": ok_iris,
        "verifiable_count": len(ok_iris),
        "citation_precision": prec,
    }


def score_task(
    task: dict[str, Any],
    final: dict[str, Any] | None,
    *,
    tool_calls: int = 0,
    tokens_in: int = 0,
    tokens_out: int = 0,
    domain: str = "",
    access_mode: str = "",
    backbone_policy: str = "",
    subject_exists: SubjectExistsFn | None = None,
    extra: dict[str, Any] | None = None,
) -> TaskRecord:
    """Score one agent final answer into a ``TaskRecord``."""
    answer = str((final or {}).get("final_answer") or "")
    iris = [str(x) for x in (final or {}).get("grounding_iris") or []]
    expect = task.get("expect") or {}
    correct, grounded = score_expectation(expect, answer=answer, grounding_iris=iris)
    claimed_without = 0 if grounded else 1
    verify = verifiable_iris(iris, subject_exists)
    extra_out: dict[str, Any] = {}
    if extra:
        extra_out.update(extra)
    extra_out.update(verify)
    extra_out["answer"] = answer

    return TaskRecord(
        task_id=str(task["id"]),
        domain=domain,
        access_mode=access_mode,
        backbone_policy=backbone_policy,
        tags=list(task.get("tags") or []),
        correct=correct,
        grounded=grounded,
        grounding_iris=iris,
        claimed_without_iri=claimed_without,
        tool_calls=tool_calls,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        extra=extra_out,
    )
