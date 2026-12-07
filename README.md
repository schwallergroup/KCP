<<<<<<< HEAD
# Knowledge Cartridge Protocol (KCP)

A **knowledge cartridge** is a portable, typed package of curated domain knowledge
(an OWL/RDF ontology split into TBox and ABox, SHACL shapes, a manifest and a short
summary) that an LLM agent consults through a fixed tool interface instead of
relying on parametric memory. KCP serves cartridges over the
[Model Context Protocol](https://modelcontextprotocol.io) and ships the benchmark
used to measure what structured, reasoned access buys on chemistry QA.

## Install

```bash
conda env create -f environment.yml && conda activate kcp   # Python, RDKit, Java
# or, with Python >= 3.11 and a Java runtime already on PATH:
pip install -e ".[bench,dev]"
```

Java is only needed by the OWL reasoner (HermiT): the `reason` tool and write-path
validation. Graphviz (`dot`) is only needed for the trace-analysis graphs.

## Quickstart

```bash
kcp --cartridge cartridges/chebi-acidbase --access-mode cartridge_reason   # MCP server (stdio)
```

`notebooks/quickstart.ipynb` walks through loading a cartridge, every tool, the
quarantined write path and, optionally, a live agent run. It runs offline.

### Tools and access modes

Every tool returns `{"ok": true, "data": ...}` or `{"ok": false, "error": {"code", "message"}}`.

| Access mode | Tools |
|---|---|
| `closed_book` | none |
| `flat_rag` | `flat_search` (prose chunks, no IRIs) |
| `cartridge` | `get_manifest`, `get_summary`, `semantic_search`, `graph_query` |
| `cartridge_reason` | + `structure_op` (RDKit), `reason` (OWL / subsumption witness paths) |
| `cartridge_build` | + `assert`, `validate`, `retract`, `provenance_query` |

Agent-authored triples stay in a per-session quarantine graph, invisible to queries,
until they pass SHACL and OWL-consistency validation. See [`docs/protocol.md`](docs/protocol.md)
and [`docs/architecture.md`](docs/architecture.md).

## The benchmark

Three arms answer the same 440 questions with the same six open-weight models:

* **Closed book**: question only, one call.
* **RAG**: the top 5 BM25 documents from a flattened view of the cartridge ABox are
  pasted into the prompt, one call.
* **Cartridge**: a tool-using agent over the cartridge (`cartridge_reason`, at most 8 steps).

| Suite | Items | Cartridge | Question |
|---|---|---|---|
| Acid–base | 4 × 50 | `chebi-acidbase` (ChEBI 249) | conjugate acid/base, IUPAC name or SMILES on either side |
| RxClass 1-hop | 80 | `rxclass-core` (ReactionClassifier) | functional groups, mechanism, taxonomy, forced choice |
| RxClass 2-hop | 80 | `rxclass-core` | "is reaction X a kind of family Y?" over two `subClassOf` edges |
| RxClass 3-hop | 80 | `rxclass-core` | the same over three edges |

Models: DeepSeek-V4-Flash, gpt-oss-120b, Qwen3.6-35B-A3B and GLM-5.2 (reasoning enabled),
Mistral-Small-3.2-24B and Apertus-v1.5-70B. Each cell runs three times (T = 0, 0.1, 0.1).
Answers are graded by chemical identity, not string overlap (`kcp.eval.grade`). Full
methods: [`docs/methods.md`](docs/methods.md).

### Results

Strict accuracy, mean over the six models (per model, per run: `results/accuracy.csv`):

| Arm | Acid–base | RxClass 1-hop | RxClass 2-hop | RxClass 3-hop |
|---|---|---|---|---|
| Closed book | 0.48 | 0.60 | 0.61 | 0.54 |
| RAG | **0.83** | 0.65 | 0.60 | 0.47 |
| Cartridge | 0.82 | **0.78** | **0.80** | **0.77** |

RAG declines as the number of hops grows; the cartridge arm does not. Figures are in
[`results/figures`](results/figures).

### Reproduce

Everything below runs offline from a clone:

```bash
kcp-bench reproduce   # results/raw -> per_item.csv, accuracy.csv, frontier_per_item.csv -> figures
```

This regrades the 23,760 shipped raw records (`results/raw/<benchmark>/<arm>/<model>/run<i>.jsonl.gz`)
and the frontier-model API runs (`results/frontier`, single runs of Claude Opus 5,
Gemini 3.1 Pro and GPT-5.6), reproducing the committed CSVs byte for byte. Figures are
pixel-identical with matplotlib 3.10. `kcp-bench traces --help` lists the tool-call and
reasoning-trace analyses.

To rebuild the cartridges and task suites from the pinned public sources (ChEBI release 249
and ReactionClassifier `4d26f18`, checksummed by `scripts/fetch_data.sh`):

```bash
make data   # byte-identical to the committed cartridges/ and evals/tasks/
```

To query models yourself, point KCP at any OpenAI-compatible endpoint (`cp .env.example .env`):

```bash
kcp-bench run --smoke --dry-run           # build every prompt and tool set, no API calls
kcp-bench run --smoke --out results/smoke # 2 items per benchmark and arm, run 0
kcp-bench run                             # full matrix; resumable, retries errored items
```

The shipped matrix is complete except for 160 Apertus cartridge episodes that ended in an
API error (Apertus often emits invalid native tool calls). They are graded as incorrect, and
`kcp-bench run` would retry them.

## Repository layout

```
src/kcp/            server, store, manifest, reasoner, tools/   the protocol
src/kcp/builder/    kcp-builder: cartridges from OWL / ReactionClassifier / ChEBI
src/kcp/eval/       LLM backbone, agent loop, scoring, identity graders
src/kcp/datasets/   task-suite construction and validation
src/kcp/bench/      kcp-bench: run, grade, figures, trace analysis
cartridges/         chebi-acidbase, rxclass-core (+ small test fixtures)
evals/tasks/        benchmark task suites;  evals/suites/  competency questions
results/            raw outputs, graded CSVs, figures
```

## Development

```bash
make test   # pytest (offline; `pytest -m live` calls the configured API)
make lint
```

## Data and licences

Code: MIT. Cartridges and tasks derive from
[ChEBI](https://www.ebi.ac.uk/chebi/) (CC BY 4.0) and
[ReactionClassifier](https://github.com/schwallergroup/ReactionClassifier) (MIT). The
`mini-test`, `mini-inconsistent`, `chebi-mini` and `textbook-chem` cartridges are small
hand-written test fixtures; `textbook-chem` uses invented entity names.
=======
# KCP
>>>>>>> origin/main
