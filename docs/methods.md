# Methods (KCP)

*Methods as implemented: cartridges and tools in `src/kcp/`, the benchmark
pipeline in `src/kcp/bench/`, task suites in `evals/tasks/`, and the graded run
matrix in `results/`.*

## KCP construction

A Knowledge Cartridge (KCP) is a portable, self-contained package of curated
domain knowledge that an LLM consults through a fixed tool interface rather than
from parametric memory. Each cartridge is a directory containing a typed
`manifest.json` (namespaces, declared vocabulary, reasoning profile, and a
knowledge-building contract), an ontology split into a **TBox** (`ontology/tbox.owl`,
the schema: `owl:Class` declarations, the `rdfs:subClassOf` hierarchy, labels, and
property declarations) and an **ABox** (`ontology/abox.ttl`, the instance data:
property values and typed object-to-object links), a SHACL shape file for
write-time validation, a prose `summary.md`, representation schemas, and a
retrieval index. Cartridges are produced offline by a reproducible builder
(`kcp-builder`) that computes a seed closure over the source ontology (seeds plus
bounded descendants, all ancestors, and one hop over key object properties),
partitions the retained triples into TBox and ABox, validates and canonicalizes
chemical literals with RDKit, serializes the graphs, emits the manifest, SHACL
shapes, and summary, and finally runs an OWL consistency check that a cartridge
must pass before it ships. At run time a cartridge is loaded into an in-memory
Oxigraph quad store under named graphs (`tbox`, `abox`, `inferred`, `validated`,
`prov`, and a quarantined per-session `authored` graph); the queryable "read set"
is `tbox ∪ abox ∪ inferred ∪ validated`, with reasoning materialized lazily and
agent-authored triples invisible until they pass validation.

## Ontology selection

We instantiate KCP in two chemistry domains chosen so that correct answers are
*entailed by* a public ontology rather than a matter of free-text opinion. For
Brønsted acid–base chemistry we build `chebi-acidbase` from the ChEBI ontology,
retaining acid/base entities and their conjugate relations (`RO_0018033`/
`RO_0018034`, "is conjugate base/acid of") together with each entity's systematic
IUPAC synonym (`oboInOwl:hasExactSynonym`) and canonical SMILES
(`chemrof:smiles_string`). For reaction chemistry we build `rxclass-core` from the
ReactionClassifier taxonomy, a ~14,000-class hierarchy of reaction types with
per-class reaction codes, functional groups, mechanisms, and SMIRKS templates.
These ontologies were selected because (i) their gold facts are unambiguous and
machine-checkable, (ii) they expose both flat attributes (good for single-hop
lookup) and a deep `rdfs:subClassOf` hierarchy plus relational links (necessary
for multi-hop reasoning), and (iii) they support multiple equivalent surface
representations of the same entity (name vs structure), which lets us probe
representation robustness.

## Ontology/LLM integration and the MCP baseline

The LLM never accesses the store directly; it operates through a fixed registry of
tools that are exposed as standard function-calling schemas via a Model Context
Protocol (MCP) server (`src/kcp/server.py`). This is the deliberate integration
design: the ontology is surfaced to any MCP-capable model through the same generic
tool contract, making KCP a drop-in knowledge source rather than a bespoke
prompt. The tools are `get_manifest` and `get_summary` (orientation),
`semantic_search` (ranked entity retrieval), `graph_query` (guarded read-only
SPARQL over the read set, restricted to SELECT/ASK/CONSTRUCT with a 2 s timeout
and a 100-row cap), `structure_op` (RDKit cheminformatics: canonicalization,
substructure matching, descriptors, InChIKey, similarity), `reason` (OWL
operations: consistency, subsumption, and hierarchy-path witness chains), and a
write path (`assert`/`validate`/`retract`/`provenance_query`) governed by the
cartridge's SHACL + OWL-consistency pipeline with PROV-O provenance. For
evaluation we drive these tools through an in-process dispatcher
(`ToolDispatcher`) that mirrors the MCP server exactly but runs deterministically
in the harness; every tool returns a uniform `{ok, data}`/`{ok:false, error}`
envelope and never raises into the model. The agent answers by emitting a JSON
object `{"final_answer", "grounding_iris"}`, where `grounding_iris` cites the
cartridge entities used; this citation slot is recorded but does **not** gate
correctness — its purpose is to make retrieval structurally necessary so that a
tool-equipped model cannot silently answer from memory.

## Constructing fair benchmarks from ontologies

Benchmarks are generated *from* the same ontologies that back the cartridges, so
that every gold answer is a specific ontology entity with a known IRI, and each
task carries the grounding IRIs (and, for multi-hop items, the witness IRIs and
the sequence of relational hops) needed to verify it. Fairness is enforced at
several levels. First, the identical benchmark and identical identity-based grader
are applied to every access-mode arm, with no arm-specific leniency. Second, the
grader's name-equivalence table is drawn from *full ChEBI*, not from the
cartridge, so the cartridge arm receives no privileged vocabulary — a closed-book
model that answers with a common synonym is resolved just as a cartridge model
that copies the ontology's preferred label. Third, we report a like-for-like
"common item" scope (items answered by every arm and model) alongside full
coverage. Fourth, multi-hop questions are cast as boolean or forced-choice items
so that they are graded on the answer itself and are therefore independent of any
naming advantage. Fifth, all three arms are asked to emit the same structured
final-answer format, and each cell is repeated across independent runs so that
comparisons carry across-run error bars rather than single-sample point
estimates.

## Benchmark datasets and motivation

The evaluation comprises three benchmarks totalling 440 questions per run. The
motivation is to separate two distinct capabilities that curated knowledge might
provide an LLM: *factual grounding* (does structured lookup fix wrong recall and
inconsistent naming?) and *compositional reasoning* (can the model traverse the
knowledge graph over multiple relations, where flat retrieval must fail?). The
acid–base benchmark stresses the first; the multi-hop reaction benchmark stresses
the second; the single-hop reaction benchmark bridges them. Because the same
model backbone and the same tools are held fixed while only the access mode
varies, differences between arms isolate the contribution of the cartridge and of
graph reasoning specifically.

## Acid–base and 1/2/3-hop RxClass; acid–base modality format

The **acid–base** benchmark (200 questions) asks for the conjugate acid or base of
a given species. It is split into four 50-item modality suites that cross the
input and output representation: IUPAC→IUPAC (`ii`), IUPAC→SMILES (`is`),
SMILES→IUPAC (`si`), and SMILES→SMILES (`ss`). This design tests whether a model
can identify the correct chemical entity independent of how the question names it
and how the answer must be expressed — the ontology stores both surface forms, so
a grounded model can translate between them, whereas a parametric model must both
know the chemistry and render the exact requested representation. The **RxClass**
benchmark is single-hop (80 questions) with four families: f1 asks for the
functional-group set implied by a SMIRKS template (an exact-set task, near-zero
chance baseline), f2 and f3 are balanced yes/no questions about mechanism and
taxonomy membership (chance ≈ 0.5), and f4 is a forced choice (chance ≈ 0.5). The
**multi-hop RxClass** benchmark (160 questions; 80 at 2 hops and 80 at 3 hops)
requires composing a chain of relations and hierarchy edges before a yes/no or
forced-choice answer can be given; every item records the witness IRIs and the
number of hops so that both correctness and whether the model actually traversed
the graph can be checked.

## Worked examples (drawn from the ontology)

Every reaction question is generated directly from the `rxclass-core` ontology, so
each has an explicit provenance in the graph. Namespace `rxc:` =
`https://kcp.dev/rxclass#`; the operative relation is `rdfs:subClassOf` (the
reaction-class taxonomy), with attribute relations `rxc:hasFunctionalGroup`,
`rxc:hasMechanism`, and `rxc:smirks`.

**One-hop example (single `rdfs:subClassOf` edge).**
> *"Is Alkylation with Alkyl Halides or Sulfonates (SN2 type) a type of
> N-substitution with alkyl-X?"* — gold answer: **yes**.

This is answerable by reading one edge of the hierarchy:

```
rxc:C_1_1_1  rdfs:label "Alkylation with Alkyl Halides or Sulfonates (SN2 type)"
rxc:C_1_1_1  rdfs:subClassOf  rxc:C_1_1
rxc:C_1_1    rdfs:label "N-substitution with alkyl-X"
```

i.e. the single hop `C_1_1_1 ⊑ C_1_1`. (A different one-hop question type reads an
attribute edge instead: e.g. *"Which reactant functional groups participate?"* for
`rxc:C_1_3_1_2` is answered from its `rxc:hasFunctionalGroup` values
"Aryl Halide/Triflate" and "Primary Aliphatic Amine".)

**Two-hop example (two chained `rdfs:subClassOf` edges).**
> *"Is the reaction 'Arylboronic Acid + N-Heterocycle' a kind of N-arylation with
> Ar-X?"* — gold answer: **yes**.

This requires composing two hierarchy edges — a subclass that is not asserted
directly and must be derived by transitive traversal:

```
rxc:C_1_3_11_1  rdfs:label "Arylboronic Acid + N-Heterocycle"
rxc:C_1_3_11_1  rdfs:subClassOf  rxc:C_1_3_11          # hop 1
rxc:C_1_3_11    rdfs:label "N-arylation with Arylboronic Acids"
rxc:C_1_3_11    rdfs:subClassOf  rxc:C_1_3             # hop 2
rxc:C_1_3       rdfs:label "N-arylation with Ar-X"
```

i.e. the two-hop path `C_1_3_11_1 ⊑ C_1_3_11 ⊑ C_1_3`. The task records these
intermediate/target classes as `witness_iris` and the relation sequence as
`witness_ops = [subclass, subclass]`, which is what lets us check (§Experiments)
whether a correct answer actually traversed the path rather than guessing. A
flat-retrieval model sees the leaf class but not the un-asserted transitive link to
`C_1_3`; the cartridge derives it via `graph_query`/`reason`.

## Ontology size

The **`chebi-acidbase` cartridge contains 53 chemical entities** (53 `owl:Class`
individuals with `CHEBI_*` IRIs; 52 carry a canonical SMILES, and all carry an
IUPAC synonym), connected by the ChEBI conjugate-acid/base relations
(`RO_0018033`/`RO_0018034`). The `rxclass-core` cartridge, by contrast, is a large
taxonomy of ~14,060 reaction classes.

## Grading

Answers are graded by *chemical identity*, not string overlap. For acid–base, an
`AcidBaseGrader` resolves the model's answer to canonical ChEBI IRIs by two
independent routes — a `NameResolver` over full-ChEBI labels and synonyms (with
tiered precedence and maximal matching) and a `StructureResolver` that maps any
SMILES to an InChIKey via RDKit — and folds both into a single identity space. For
RxClass, an `RxClassGrader` dispatches on task family: functional-group items are
scored by set precision/recall/F1 against the gold group set; boolean items by
polarity detection; forced-choice items by choice-token coverage; and the
multi-hop families reuse the boolean/choice graders. We report three metrics for
robustness: `naive` (a legacy substring/structure match that bypasses the
resolver entirely, serving as a grader-independent sanity check), `lenient` (the
gold identity appears among the resolved candidates), and `strict` (the gold is
the *only* resolved candidate, penalizing hedged answers that name several
compounds). Reporting the naive metric alongside the resolver-based metrics makes
the effect of the grader visible rather than hidden, and the cartridge arm's lead
holds under all three.

## LLM selection

We evaluate six open-weight models served through an OpenAI-compatible endpoint,
spanning reasoning and non-reasoning architectures and two orders of magnitude in
scale: DeepSeek-V4-Flash (≈304B), GLM-5.2 (≈753B), gpt-oss-120B, Qwen3.6-35B-A3B
(a 35B mixture-of-experts with 3B active), Mistral-Small-3.2-24B, and
Apertus-v1.5-70B. The first four are reasoning models and are run with their
native thinking mode explicitly enabled (provider-specific flags:
`reasoning_effort` for gpt-oss, `enable_thinking` for Qwen, and a `thinking`
toggle for DeepSeek and GLM); Mistral and Apertus are non-reasoning and are run
plainly. We do not run a reasoning on/off ablation per model; the reasoning versus
non-reasoning contrast is provided by the model set itself. Reasoning traces are
captured verbatim from the provider's dedicated field and are never merged into
the graded answer, so chain-of-thought never inflates or contaminates scoring.

## RAG setup

The retrieval-augmented baseline is a true flat RAG: for each entity in the
relevant ABox we build one flattened text document concatenating its label,
synonyms, SMILES, code, conjugate/relational partners, functional groups,
mechanism, SMIRKS, and parent classes. Documents are ranked against the question
with Okapi BM25 (parameters $k_1=1.5$, $b=0.75$), and the top-5 documents are
stuffed into the prompt as context, with the model instructed to answer only from
that context and to abstain otherwise. The BM25 score of a document $d$ for query
$q$ is

$$\mathrm{BM25}(q,d)=\sum_{t\in q}\mathrm{IDF}(t)\,\frac{f(t,d)\,(k_1+1)}{f(t,d)+k_1\!\left(1-b+b\,\frac{|d|}{\mathrm{avgdl}}\right)},$$

with $f(t,d)$ the term frequency, $|d|$ the document length, and $\mathrm{avgdl}$
the mean document length. The same BM25 machinery over structured entity fields
also backs the cartridge's `semantic_search` tool (the shipped runs use lexical
BM25 retrieval; a hybrid embedding path exists but is disabled), so the RAG and
cartridge arms differ not in the retriever but in whether the model can then
*follow the graph* — RAG receives inert prose with no IRIs, whereas the cartridge
exposes the entities as queryable, typed graph nodes.

## Graph reasoning (formalization)

We model each cartridge as an RDF knowledge graph $G=(V,E)$ whose vertices $V$ are
IRIs (classes and entities) and whose labelled edges
$E\subseteq V\times P\times V$ are typed relations $p\in P$ (e.g.
`rdfs:subClassOf`, `RO_0018033`). The TBox induces a partial order $\sqsubseteq$
on classes via `rdfs:subClassOf`, and OWL entailment lets us ask whether
$\mathcal{T}\models A\sqsubseteq B$ (subsumption). A **$k$-hop question** is one
whose answer requires a relational path

$$e_0 \xrightarrow{p_1} e_1 \xrightarrow{p_2} \cdots \xrightarrow{p_k} e_k,$$

where the sought answer is $e_k$ (or a boolean/choice predicate evaluated over the
chain). Single-hop factual lookup is the special case $k=1$. Flat retrieval
returns a set of documents $R_q=\operatorname{top\text{-}k}_d \mathrm{BM25}(q,d)$
ranked by lexical similarity to $q$; it can surface $e_0$ but cannot *compose* the
path, because intermediate entities $e_1,\dots,e_{k-1}$ are not lexically implied
by the question. The cartridge instead evaluates the chain constructively:
`graph_query` traverses $E$ by SPARQL, and the `reason` tool returns, for a
subsumption goal, a witness path
$\pi=(c_0\sqsubseteq c_1\sqsubseteq\cdots\sqsubseteq c_m)$ over the asserted
hierarchy (`hierarchy_path`) or a full OWL-DL entailment on small cartridges. This
formal gap — retrieval approximates $e_k$ by similarity, whereas traversal derives
$e_k$ by composition — is the mechanism our multi-hop benchmark is designed to
expose, and it predicts (and we observe) that RAG degrades with $k$ while the
cartridge does not. To quantify whether a correct multi-hop answer was actually
*derived* rather than recalled, we define a traversal indicator
$\mathrm{witness}(a)=\mathbb{1}[\exists\, \text{tool call whose arguments reference a gold witness IRI of } a]$
and report the share of correct answers with $\mathrm{witness}=1$.

## Experiments

We run the full factorial of three access-mode arms — one-shot (closed-book, no
tools), RAG (flat BM25 top-5), and cartridge (agentic tool use with reasoning,
`cartridge_reason`, up to 8 steps) — across the three benchmarks and all six
models, holding the model and tools fixed so that arm differences isolate the
value of structured, reasoned access. Each configuration is executed three times,
once at temperature $T=0$ and twice at $T=0.1$. Per-run accuracy in a cell is
$a_r=\frac{1}{n}\sum_{i=1}^{n}\mathbb{1}[\text{correct}_{i,r}]$; tables
(`results/accuracy.csv`) report the mean and sample standard deviation of $a_r$
over the three runs. Figure bars show the same mean, with a 95% Wilson score
interval at the cell's item count $n$ as the error bar. Two analyses are reported. **(1) QA accuracy:**
strict identity accuracy per model $\times$ arm $\times$ benchmark, with the
naive/lenient robustness checks and the acid–base modality and RxClass-family
breakdowns. **(2) Reasoning and grounding analysis:** for the tool-using arms we
log the full per-item tool trace (tool names, arguments, outcomes), token counts,
latency, whether the reasoning tool was invoked, and the traversal indicator
$\mathrm{witness}(a)$ above, allowing us to distinguish genuine graph traversal
from parametric recall and to relate reasoning behaviour to accuracy across the
reasoning and non-reasoning models.
