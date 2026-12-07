"""Tests for identity resolution used by the identity-based graders."""

from __future__ import annotations

from kcp.eval.resolve import (
    NameResolver,
    StructureResolver,
    VocabularyResolver,
    normalize_term,
)

OXONIUM = "http://purl.obolibrary.org/obo/CHEBI_29412"
WATER = "http://purl.obolibrary.org/obo/CHEBI_15377"
CRESOL_ACID = "http://purl.obolibrary.org/obo/CHEBI_133089"
CRESOL_BASE = "http://purl.obolibrary.org/obo/CHEBI_133090"

ENTITIES = {
    OXONIUM: {
        "label": "oxonium",
        "exact_synonyms": [
            "aquahydrogen(1+)",
            "oxidanium",
            "trihydridooxygen(1+)",
        ],
        "related_synonyms": ["Hydronium ion", "H3O(+)"],
        "smiles": "[H][O+]([H])[H]",
    },
    WATER: {
        "label": "water",
        "exact_synonyms": ["oxidane"],
        "related_synonyms": ["HOH"],
        "smiles": "[H]O[H]",
    },
    CRESOL_BASE: {
        "label": "o-cresol sulfate",
        "exact_synonyms": ["2-methylphenyl sulfate"],
        "related_synonyms": [],
        "smiles": "Cc1ccccc1OS([O-])(=O)=O",
    },
    CRESOL_ACID: {
        "label": "o-cresol hydrogen sulfate",
        "exact_synonyms": [],
        # ChEBI really does list the conjugate base's name here.
        "related_synonyms": ["o-cresol sulfate"],
        "smiles": "Cc1ccccc1OS(O)(=O)=O",
    },
}


def resolver() -> NameResolver:
    return NameResolver(ENTITIES)


class TestNameResolver:
    def test_every_chebi_synonym_resolves_to_one_entity(self):
        """The failure that motivated this work: four names, one compound."""
        names = ["oxonium", "aquahydrogen(1+)", "oxidanium", "trihydridooxygen(1+)"]
        assert {resolver().owner_of(n) for n in names} == {OXONIUM}

    def test_synonym_in_prose_resolves(self):
        assert resolver().resolve("The conjugate acid is oxidanium.") == [OXONIUM]

    def test_related_synonym_resolves(self):
        assert resolver().resolve("It becomes the hydronium ion.") == [OXONIUM]

    def test_label_outranks_another_entitys_related_synonym(self):
        """`o-cresol sulfate` is the base's label and the acid's loose synonym.

        Without tier precedence this is ambiguous, and in a conjugate-pair suite
        the rival is the correct answer's own partner, so the item would be
        graded against the wrong entity.
        """
        assert resolver().owner_of("o-cresol sulfate") == CRESOL_BASE

    def test_names_tied_within_a_tier_never_resolve(self):
        tied = NameResolver(
            {
                "iri:a": {"related_synonyms": ["pyrophosphate"]},
                "iri:b": {"related_synonyms": ["pyrophosphate"]},
            }
        )
        assert tied.owner_of("pyrophosphate") is None
        assert tied.resolve("I would say pyrophosphate.") == []

    def test_conjugate_partners_stay_distinct(self):
        found = resolver().resolve("water gives oxonium")
        assert found == [WATER, OXONIUM]

    def test_typographic_dash_still_resolves(self):
        """`fold_text` unifies dash variants, so a en-dash name is not lost."""
        assert resolver().owner_of("o\u2013cresol sulfate") == CRESOL_BASE

    def test_partially_overlapping_names_do_not_both_match(self):
        """Matches must be disjoint, not merely non-nested.

        In "the hydrogen sulfate ion", `hydrogen sulfate` and `sulfate ion` name
        different ChEBI entities and overlap without nesting. Counting both
        invents a second candidate and makes a correct answer look hedged.
        """
        overlapping = NameResolver(
            {
                "iri:bisulfate": {"related_synonyms": ["hydrogen sulfate"]},
                "iri:sulfate": {"label": "sulfate", "related_synonyms": ["sulfate ion"]},
            }
        )
        assert overlapping.resolve("the hydrogen sulfate ion") == ["iri:bisulfate"]
        assert overlapping.resolve("plain sulfate here") == ["iri:sulfate"]

    def test_exclude_drops_the_question_input(self):
        found = resolver().resolve("water gives oxonium", exclude=[WATER])
        assert found == [OXONIUM]

    def test_single_character_names_are_ignored(self):
        noisy = NameResolver({"iri:x": {"label": "A"}})
        assert noisy.resolve("A compound forms.") == []


class TestVocabularyResolver:
    VOCAB = [
        "Amine",
        "Primary Amine",
        "Primary Aliphatic Amine",
        "Aryl Halide",
        "Aryl Halide/Triflate",
        "Heteroaryl Thioether",
    ]

    def test_longest_term_wins_and_nested_term_is_not_double_counted(self):
        """`Aryl Halide` must not also fire inside `Aryl Halide/Triflate`."""
        found = VocabularyResolver(self.VOCAB).find("The groups are Aryl Halide/Triflate and Primary Aliphatic Amine.")
        assert found == ["Aryl Halide/Triflate", "Primary Aliphatic Amine"]

    def test_shorter_term_still_matches_when_it_stands_alone(self):
        assert VocabularyResolver(self.VOCAB).find("just an Aryl Halide here") == ["Aryl Halide"]

    def test_case_variants_collapse(self):
        vocab = VocabularyResolver(["Aryl Halide", "Aryl halide"])
        assert len(vocab) == 1
        assert vocab.find("aryl halide") != []

    def test_absent_terms_are_not_invented(self):
        assert VocabularyResolver(self.VOCAB).find("a ketone and an alcohol") == []


class TestStructureResolver:
    def test_same_molecule_different_spelling_is_equal(self):
        assert StructureResolver().matches("I would write OCC.", "CCO")

    def test_different_molecule_is_not_equal(self):
        assert not StructureResolver().matches("The answer is CC.", "CCO")

    def test_conjugate_pair_differs_only_in_the_final_key_block(self):
        """The trap that would silently pass this whole suite.

        Water, oxonium and hydroxide share one 14-character skeleton and differ
        only in the protonation character, so comparing key prefixes would score
        every conjugate answer correct.
        """
        keys = {
            name: StructureResolver().to_inchikey(smiles)
            for name, smiles in (
                ("water", "O"),
                ("oxonium", "[H][O+]([H])[H]"),
                ("hydroxide", "[OH-]"),
            )
        }
        assert len({k[:14] for k in keys.values()}) == 1
        assert len(set(keys.values())) == 3

    def test_oxonium_text_does_not_satisfy_water_gold(self):
        """Water canonicalises to `O`, which must not match inside `[O+]`."""
        assert not StructureResolver().matches("[H][O+]([H])[H]", "[H]O[H]")

    def test_plain_organic_smiles_is_recognised(self):
        """`CCO` carries no bracket, digit or bond symbol to key off."""
        assert StructureResolver().matches("The structure is CCO.", "CCO")

    def test_markdown_and_parentheses_wrappers_are_tolerated(self):
        resolver = StructureResolver()
        assert resolver.matches("Answer: **CCO**", "CCO")
        assert resolver.matches("ethanol (CCO) forms", "CCO")

    def test_invalid_smiles_yields_no_key(self):
        assert StructureResolver().to_inchikey("not_a_molecule!!") is None


def test_normalize_term_folds_typography_and_whitespace():
    assert normalize_term("  N\u2013Methyl   Amine ") == normalize_term("n-methyl amine")
