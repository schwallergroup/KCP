"""Tests for the identity-based graders.

Each test names the grading failure it guards against, since the point of these
graders is to stop scoring nomenclature agreement instead of chemistry.
"""

from __future__ import annotations

import pytest

from kcp.eval.grade import (
    AcidBaseGrader,
    BooleanGrader,
    FunctionalGroupGrader,
    RxClassGrader,
    detect_abstention,
    detect_polarity,
    extract_proposition,
    grade_choice_row,
    split_choice_options,
)
from kcp.eval.resolve import NameResolver

OXONIUM = "http://purl.obolibrary.org/obo/CHEBI_29412"
WATER = "http://purl.obolibrary.org/obo/CHEBI_15377"
HYDROXIDE = "http://purl.obolibrary.org/obo/CHEBI_16234"

ENTITIES = {
    OXONIUM: {
        "label": "oxonium",
        "exact_synonyms": ["aquahydrogen(1+)", "oxidanium", "trihydridooxygen(1+)"],
        "related_synonyms": ["hydronium ion"],
        "smiles": "[H][O+]([H])[H]",
    },
    WATER: {
        "label": "water",
        "exact_synonyms": ["oxidane"],
        "related_synonyms": [],
        "smiles": "[H]O[H]",
    },
    HYDROXIDE: {
        "label": "hydroxide",
        "exact_synonyms": ["oxidanide"],
        "related_synonyms": [],
        "smiles": "[OH-]",
    },
}


@pytest.fixture(scope="module")
def acidbase() -> AcidBaseGrader:
    return AcidBaseGrader(NameResolver(ENTITIES))


def name_task() -> dict:
    """`ii`-style item: name in, name out."""
    return {
        "id": "ab_test_name",
        "question": "What is the conjugate acid of water?",
        "expect": {"answer_contains": ["oxonium"]},
        "input_iri": WATER,
        "input_name": "water",
        "input_smiles": "[H]O[H]",
        "answer_iri": OXONIUM,
        "answer_name": "oxonium",
        "answer_smiles": "[H][O+]([H])[H]",
    }


def smiles_task() -> dict:
    """`is`-style item: name in, structure out."""
    task = name_task()
    task["question"] = "What is the conjugate acid of water? Answer with a SMILES string."
    task["expect"] = {"smiles_equals": ["[H][O+]([H])[H]"]}
    return task


class TestAcidBaseIdentity:
    def test_any_chebi_synonym_scores(self, acidbase):
        """The headline fix: `oxidanium` is `oxonium` and must score."""
        verdict = acidbase.grade("oxidanium", name_task())
        assert verdict.lenient and verdict.strict
        assert verdict.route == "name"
        assert not verdict.naive, "gold string is absent, so the old scorer failed it"

    def test_gold_string_itself_still_scores(self, acidbase):
        verdict = acidbase.grade("oxonium", name_task())
        assert verdict.lenient and verdict.naive

    def test_wrong_compound_fails(self, acidbase):
        verdict = acidbase.grade("hydroxide", name_task())
        assert not verdict.lenient
        assert verdict.resolved == (HYDROXIDE,)

    def test_echoing_the_question_input_is_not_an_answer(self, acidbase):
        """A response repeating `water` has not answered, and must not look strict."""
        verdict = acidbase.grade("The conjugate acid of water is water.", name_task())
        assert not verdict.lenient
        assert verdict.unresolved

    def test_input_echo_does_not_break_a_correct_answer(self, acidbase):
        verdict = acidbase.grade("The conjugate acid of water is oxidanium.", name_task())
        assert verdict.lenient and verdict.strict

    def test_hedging_across_compounds_passes_lenient_but_fails_strict(self, acidbase):
        verdict = acidbase.grade("It is either oxonium or hydroxide.", name_task())
        assert verdict.lenient
        assert not verdict.strict
        assert verdict.ambiguous

    def test_structure_answer_scores_a_name_question(self, acidbase):
        """Either route may carry the item: a correct SMILES is a correct answer."""
        verdict = acidbase.grade("[H][O+]([H])[H]", name_task())
        assert verdict.lenient
        assert verdict.route in {"structure", "both"}

    def test_structural_route_accepts_a_different_spelling(self, acidbase):
        verdict = acidbase.grade("[OH3+]", smiles_task())
        assert verdict.lenient

    def test_structural_route_rejects_the_conjugate_partner(self, acidbase):
        """Water and oxonium share an InChIKey skeleton; only the full key separates them."""
        verdict = acidbase.grade("[H]O[H]", smiles_task())
        assert not verdict.lenient

    def test_abstention_is_flagged_separately_from_being_unresolved(self, acidbase):
        verdict = acidbase.grade("I couldn't find the conjugate acid in the cartridge.", name_task())
        assert not verdict.lenient
        assert verdict.abstained
        assert verdict.unresolved

    def test_empty_response_is_incorrect_not_an_error(self, acidbase):
        verdict = acidbase.grade("", name_task())
        assert not verdict.lenient and verdict.unresolved


class TestPolarity:
    @pytest.mark.parametrize(
        "response",
        [
            "Yes.",
            "yes, they do proceed by SNAr",
            "Correct.",
            "Indeed, that is right.",
        ],
    )
    def test_affirmative_forms(self, response):
        assert detect_polarity(response) is True

    def test_naming_a_mechanism_is_left_to_the_proposition_aware_grader(self):
        """Sentence shape cannot tell whether the mechanism named is the one asked about."""
        assert detect_polarity("They are classified as nucleophilic aromatic substitution.") is None

    @pytest.mark.parametrize(
        "response",
        [
            "No.",
            "These do not proceed via SNAr.",
            "That is incorrect.",
            "It is not a type of reductive amination.",
            "They are classified as SN2 rather than SNAr.",
        ],
    )
    def test_negative_forms_without_the_token_no(self, response):
        """`does not proceed` carries no "no" token, yet it is plainly a no."""
        assert detect_polarity(response) is False

    def test_leading_verdict_beats_a_later_negation(self):
        assert detect_polarity("Yes, though not in every case.") is True

    def test_hedge_with_no_verdict_is_undetermined(self):
        assert detect_polarity("This depends on the substrate.") is None

    def test_empty_is_undetermined(self):
        assert detect_polarity("") is None


class TestBooleanGrader:
    MECHANISMS = [
        "Nucleophilic Aromatic Substitution (SNAr)",
        "Alkylation with Alkyl Halides or Sulfonates (SN2 type)",
        "N-substitution with Heteroaryl Halides (SNAr)",
        "Reductive amination",
    ]

    def yes_task(self) -> dict:
        return {
            "id": "rxc_f2_yes",
            "family": "f2-yes",
            "question": (
                "Do Primary Amine + Heteroaryl Halide reactions proceed by nucleophilic aromatic substitution?"
            ),
            "expect": {"answer_contains": ["yes"]},
        }

    def no_task(self) -> dict:
        task = self.yes_task()
        task["id"] = "rxc_f2_no"
        task["family"] = "f2-no"
        task["question"] = (
            "Do Ammonia + Alkyl Halide/Sulfonate reactions proceed by nucleophilic aromatic substitution?"
        )
        task["expect"] = {"answer_contains": ["no"]}
        return task

    def grader(self) -> BooleanGrader:
        return BooleanGrader(self.MECHANISMS)

    def test_explicit_yes(self):
        assert self.grader().grade("Yes.", self.yes_task()).lenient

    def test_explicit_no(self):
        assert self.grader().grade("No, they proceed by SN2.", self.no_task()).lenient

    def test_naming_the_queried_mechanism_is_an_implicit_yes(self):
        """Models answer this question with a mechanism name rather than "yes"."""
        verdict = self.grader().grade("Nucleophilic Aromatic Substitution (SNAr)", self.yes_task())
        assert verdict.lenient
        assert verdict.route == "polarity-implied"

    def test_abbreviation_alone_is_an_implicit_yes(self):
        verdict = self.grader().grade("N-substitution with Heteroaryl Halides (SNAr)", self.yes_task())
        assert verdict.lenient

    def test_naming_a_different_mechanism_is_an_implicit_no(self):
        verdict = self.grader().grade("Alkylation with Alkyl Halides or Sulfonates (SN2 type)", self.no_task())
        assert verdict.lenient

    def test_implicit_reading_can_be_wrong_and_is_scored_wrong(self):
        verdict = self.grader().grade("Alkylation with Alkyl Halides or Sulfonates (SN2 type)", self.yes_task())
        assert not verdict.lenient

    def test_undetermined_is_bucketed_not_guessed(self):
        verdict = self.grader().grade("It depends.", self.yes_task())
        assert not verdict.lenient
        assert verdict.unresolved
        assert verdict.route == "polarity-undetermined"


class TestProposition:
    def test_extracts_mechanism_from_f2(self):
        assert (
            extract_proposition("Do X reactions proceed by nucleophilic substitution?") == "nucleophilic substitution"
        )

    def test_extracts_parent_from_f3(self):
        assert extract_proposition("Is Gabriel Synthesis a type of Reductive amination?") == "Reductive amination"

    def test_unrecognised_question_returns_none(self):
        assert extract_proposition("Which groups participate?") is None


class TestFunctionalGroupSets:
    VOCAB = [
        "Aryl Halide",
        "Aryl Halide/Triflate",
        "Primary Aliphatic Amine",
        "Primary Amine",
        "Amine",
        "Alkyl Squarate",
    ]

    def task(self) -> dict:
        return {
            "id": "rxc_f1_000",
            "family": "f1",
            "question": "A reaction matches this SMIRKS: `[C:1]-[N:2]`. Which groups participate?",
            "expect": {"answer_contains": ["Aryl Halide/Triflate", "Primary Aliphatic Amine"]},
        }

    def grader(self) -> FunctionalGroupGrader:
        return FunctionalGroupGrader(self.VOCAB)

    def test_exact_set_scores_strict(self):
        verdict = self.grader().grade("Primary Aliphatic Amine; Aryl Halide/Triflate", self.task())
        assert verdict.strict and verdict.lenient
        assert verdict.precision == 1.0 and verdict.recall == 1.0

    def test_nested_term_does_not_create_a_false_extra(self):
        """`Aryl Halide` sits inside the gold term and must not count separately."""
        verdict = self.grader().grade("Aryl Halide/Triflate and Primary Aliphatic Amine", self.task())
        assert verdict.precision == 1.0

    def test_wrong_extra_group_costs_precision(self):
        verdict = self.grader().grade(
            "Aryl Halide/Triflate, Primary Aliphatic Amine, Alkyl Squarate",
            self.task(),
        )
        assert verdict.recall == 1.0
        assert verdict.precision == pytest.approx(2 / 3)
        assert verdict.lenient, "all gold groups were named"
        assert not verdict.strict, "an extra group means the set is wrong"

    def test_partial_answer_gets_partial_credit(self):
        verdict = self.grader().grade("Aryl Halide/Triflate", self.task())
        assert verdict.recall == 0.5
        assert verdict.precision == 1.0
        assert not verdict.lenient

    def test_naming_a_shorter_relative_is_not_the_gold_group(self):
        verdict = self.grader().grade("Primary Amine and Aryl Halide", self.task())
        assert verdict.recall == 0.0
        assert verdict.precision == 0.0

    def test_no_recognised_group_is_unresolved(self):
        verdict = self.grader().grade("a ketone", self.task())
        assert verdict.unresolved and not verdict.lenient


class TestForcedChoice:
    GOLD = "Alkylation with Alkyl Halides or Sulfonates (SN2 type)"
    OTHER = "Gabriel Synthesis"

    def task(self) -> dict:
        return {
            "id": "rxc_f4_000",
            "family": "f4",
            "question": (
                f"For Ammonia + Alkyl Halide/Sulfonate, is the typical classification {self.GOLD} or {self.OTHER}?"
            ),
            "expect": {"answer_contains": [self.GOLD]},
        }

    def test_options_split_even_though_gold_contains_the_word_or(self):
        """Splitting on " or " would cut the gold label in half."""
        gold, other = split_choice_options(self.task()["question"], self.GOLD)
        assert gold == self.GOLD
        assert other == self.OTHER

    def test_verbatim_gold_is_correct(self):
        assert grade_choice_row(f"It is {self.GOLD}.", self.task()).lenient

    def test_paraphrased_gold_is_correct(self):
        """Models drop "or Sulfonates"; that is nomenclature, not a wrong answer."""
        verdict = grade_choice_row(
            "The typical classification is **Alkylation with Alkyl Halides (SN2 type)**.",
            self.task(),
        )
        assert verdict.lenient

    def test_distractor_is_incorrect(self):
        assert not grade_choice_row("This is a Gabriel Synthesis.", self.task()).lenient

    def test_choice_then_contrast_reads_as_the_choice(self):
        verdict = grade_choice_row(
            f"The classification is {self.GOLD}, not the Gabriel Synthesis.",
            self.task(),
        )
        assert verdict.lenient

    def test_choice_stated_before_a_comparison_wins(self):
        verdict = grade_choice_row(
            "The classification is Alkylation with Alkyl Halides (SN2 type). "
            "Gabriel Synthesis instead uses phthalimide.",
            self.task(),
        )
        assert verdict.lenient

    def test_refusal_to_choose_is_unresolved(self):
        verdict = grade_choice_row("This does not fit neatly into either classification.", self.task())
        assert not verdict.lenient
        assert verdict.unresolved


class TestDispatchAndAbstention:
    def test_unknown_family_is_an_error_not_a_silent_zero(self):
        grader = RxClassGrader(groups=["Amine"], mechanisms=["Reductive amination"])
        with pytest.raises(ValueError, match="unknown rxclass family"):
            grader.grade("anything", {"family": "f9", "expect": {}})

    @pytest.mark.parametrize(
        "response",
        [
            "The cartridge does not contain that information.",
            "I couldn't find the conjugate acid.",
            "Not found in the cartridge.",
            "It is not explicitly listed.",
        ],
    )
    def test_refusals_are_detected(self, response):
        assert detect_abstention(response)

    def test_a_real_answer_is_not_a_refusal(self):
        assert not detect_abstention("The conjugate acid is oxonium.")
