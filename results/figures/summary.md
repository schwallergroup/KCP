# Identity-based evaluation of the six result arms

Answers are graded on **chemical identity**, not string overlap: free text is
resolved to ChEBI entity IRIs and RDKit InChIKeys, and rxclass answers to the
cartridge's closed vocabularies, before anything is compared.

## Read the arms correctly

There are only two conditions being compared, plus a ceiling:

| arm | what the model gets |
|---|---|
| closed-book | nothing |
| cartridge | tool access; it must retrieve the facts itself |
| stuffed-context | **the entire ABox pasted into every prompt** |

The `baseline_flat_rag_*` arms paste all of
`cartridges/chebi-acidbase/ontology/abox.ttl` into each prompt — 12 KB, 323
lines, all 63 conjugate triples, **every gold answer included** (stated in that
arm's own README). Retrieval cannot fail there because there is nothing to
retrieve. It is an **oracle ceiling, not a baseline**, and it only exists
because this slice is 50 entities; full ChEBI is 811 MB and does not fit in a
prompt, which is the reason cartridges exist at all.

**The question the cartridge has to answer is cartridge vs closed-book.**

## Headline

`accuracy_by_arm.png`. Strict identity accuracy, pooled over five models, on the
171 acid-base and 69 rxclass items answered by every arm and model.

| benchmark | closed-book | cartridge | stuffed-context (oracle) |
|---|---:|---:|---:|
| acid-base | 0.422 | **0.644** | 0.725 |
| rxclass | 0.646 | **0.693** | 0.762 |

Paired McNemar on identical items, cartridge vs closed-book:

- acid-base: 279 items won, 89 lost, **p < 1e-9**
- rxclass: 59 won, 43 lost, p = 0.137 (see the family breakdown — three of the
  four rxclass families are saturated and cannot show a difference)

The cartridge closes roughly two-thirds of the gap between knowing nothing and
being handed the answer key, and **for the two models that actually drive the
tools it beats the oracle**: pooled deepseek + oss on acid-base, cartridge 0.892
vs stuffed-context 0.822, 40 items won against 16 lost, p = 0.0018.

## Where the cartridge loses, and why

| model | closed-book | cartridge | oracle | cartridge abstention |
|---|---:|---:|---:|---:|
| deepseek | 0.503 | **0.924** | 0.830 | 0.000 |
| oss | 0.497 | **0.860** | 0.813 | 0.000 |
| qwen | 0.374 | 0.585 | 0.632 | 0.023 |
| apertus | 0.292 | 0.544 | 0.556 | 0.000 |
| mistral | 0.444 | 0.310 | 0.795 | **0.398** |

Mistral is the whole pooled deficit. It **declines to answer 39.8% of cartridge
items** — "The conjugate acid of X is not found in the cartridge" — for
questions the cartridge does contain. That is a tool-use failure, not a
knowledge failure, and it is the one actionable result here.

## rxclass: only `f1` discriminates

| family | n | closed-book | cartridge | oracle | chance |
|---|---:|---:|---:|---:|---:|
| f1 SMIRKS to group set | 12 | 0.000 | **0.500** | 0.000 | ~0 |
| f2 mechanism yes/no | 22 | 0.773 | 0.682 | 0.955 | 0.50 |
| f3 taxonomy yes/no | 19 | 0.632 | 0.779 | 0.821 | 0.50 |
| f4 forced choice | 16 | 0.975 | 0.750 | 1.000 | degenerate |

`f1` is the only family that isolates cartridge value, and there it is decisive:
exact-set match is **0.00 for all five models in both other arms**, including the
oracle, and 0.50 with the cartridge. Set scores (`rxclass_f1_setprf.png`):

| arm | precision | recall | F1 | exact set |
|---|---:|---:|---:|---:|
| closed-book | 0.077 | 0.200 | 0.110 | 0.000 |
| stuffed-context | 0.255 | 0.458 | 0.319 | 0.000 |
| cartridge | 0.550 | 0.542 | 0.544 | 0.500 |

Even with the whole ABox in the prompt, models never get the group set exactly
right; querying it does. Low precision is the baselines naming groups that are
not there, which the old substring metric could not see.

Two suite defects to fix before f2/f3/f4 are cited again: **f4 is degenerate** —
all 16 items share one gold answer and one distractor, so every arm is at
ceiling and it measures nothing — and f2/f3 are balanced binaries at n=22 and
n=19, so there is little range above the 0.5 chance line.

## Why the metric changed

The old grader asked whether one designated gold string appeared in the response.
That scored nomenclature, not chemistry. ChEBI lists `oxonium`,
`aquahydrogen(1+)`, `oxidanium` and `trihydridooxygen(1+)` for `CHEBI_29412` and
only one of them counted; `Aryl Halide` scored a hit inside gold
`Aryl Halide/Triflate` while naming a wrong group cost nothing; and yes/no items
were graded by looking for the token "yes", so "these do not proceed via SNAr"
failed and a hedged essay containing "yes" passed.

| benchmark | arm | old substring | identity, strict |
|---|---|---:|---:|
| acid-base | closed-book | 0.377 | 0.422 |
| acid-base | cartridge | 0.491 | 0.644 |
| acid-base | stuffed-context | 0.604 | 0.725 |
| rxclass | closed-book | 0.504 | 0.646 |
| rxclass | cartridge | 0.603 | 0.693 |
| rxclass | stuffed-context | 0.812 | 0.762 |

The old metric understated the cartridge most (+0.153 on acid-base) and
*overstated* the stuffed-context arm on rxclass (−0.049), because its verbose
answers picked up "yes" tokens for free.

## Grader checks

The grader was validated against the data, not just unit-tested:

- **No false negatives.** Every acid-base item graded wrong was re-checked for
  the gold name or gold SMILES. All apparent misses are the model naming a
  *differently protonated* compound — gold `diphosphate`, answer
  `diphosphate(2-)` — which is a real error, not a grading artifact.
- **Whole InChIKeys, never the 14-character skeleton.** Water, oxonium and
  hydroxide are all `XLYOFNOQVPJJNP-UHFFFAOYSA-{N,O,M}`; comparing prefixes
  would have marked nearly every answer in this suite correct.
- **Name tiers.** `o-cresol sulfate` is `CHEBI_133090`'s label and its own
  conjugate acid's loose synonym, so precedence (label > exact > related) is
  required or the distractor wins. Names tied inside a tier never resolve.
- **Closed-book's 16.6% unresolved rate is not a coverage gap.** Sampling those
  items: lactate's conjugate acid given as "propanoate", bicarbonate's as
  "carbon dioxide", phosphate's as "phosphite", malformed SMILES. Real errors.
- Same code path for all three arms; equivalences come from full ChEBI, not from
  the cartridge, so the cartridge's own vocabulary gets no privileged status.

Both lenient and strict verdicts are reported in the CSVs and agree on every
ranking above.

## Not measured: groundedness

The runs requested `grounding_iris`, but `scripts/run_cartridge_baseline.py`
records only `{id, question, response}`, so citations never reached disk.
Groundedness cannot be computed from these files and nothing above should be read
as a claim about it.

## Reproducing

```bash
python3 scripts/build_name_equivalences.py   # one-time; streams data/chebi.owl
python3 scripts/grade_result_arms.py         # per_item.csv, accuracy.csv, mcnemar.csv
python3 scripts/make_figures.py              # the five PNGs
python3 scripts/audit_graded_sample.py       # audit_sample.csv + diagnostic rates
```

`per_item.csv` has one row per arm x model x item with the verdict, route,
resolved identifiers and gold, so any cell can be spot-checked. Graders are in
`src/kcp/eval/grade.py`, resolvers in `src/kcp/eval/resolve.py`, covered by 75
tests in `tests/test_grade.py` and `tests/test_resolve.py`.
