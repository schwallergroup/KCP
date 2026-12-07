# KCP Architecture: how a Knowledge Cartridge is built and how LLMs use it

*Reference for scientific writing. Everything below is grounded in the current
codebase (`src/kcp/`, `cartridges/`, `evals/`). Where a design choice matters
for a claim in the paper, it is called out explicitly.*

---

## 1. What KCP is, in one paragraph

A **Knowledge Cartridge (KCP)** is a self-contained, portable package of curated
domain knowledge — an ontology (schema + instance data), validation rules, a
prose summary, and metadata — that an LLM consults *through a fixed set of tools*
rather than from its own parametric memory. At run time the cartridge is loaded
into an in-memory RDF quad store, and an LLM agent answers questions by calling
tools (semantic search, SPARQL graph queries, an OWL reasoner, chemistry
structure ops) against that store, then returns a final answer plus the IRIs of
the entities it used. KCP is therefore two things: (a) a **static artifact** (the
cartridge on disk) and (b) a **runtime** (store + tools + agent loop) that turns
an LLM into a grounded, auditable question-answerer.

The core scientific hypothesis the system is built to test: *giving an LLM
structured, tool-mediated access to a curated ontology improves factual QA — and,
unlike flat retrieval, this advantage persists on questions that require
multi-hop traversal of the knowledge graph.*

---

## 2. The cartridge (static artifact)

A cartridge is a directory. Layout (see `cartridges/rxclass-core/`,
`cartridges/chebi-acidbase/`):

```
cartridges/<id>/
  manifest.json                 # typed metadata + contracts — the entry point
  summary.md                    # prose overview, served verbatim to the LLM
  ontology/tbox.owl             # TBox: the schema graph (Turtle, despite .owl)
  ontology/abox.ttl             # ABox: the instance-data graph (Turtle)
  shapes/constraints.shacl.ttl  # SHACL shapes, used only on the write path
  representations/schemas.json  # how each surface form (SMILES/label/…) is validated
  index/{embeddings,id_map}.json# retrieval index (embeddings are a placeholder — see §7)
  workspace/                    # scratch space for agent writes
```

### 2.1 TBox vs ABox — the central modelling distinction

The ontology is split into two named graphs, and this split is load-bearing for
the whole design:

- **TBox** (`tbox.owl`) is the **schema / terminology**: class declarations
  (`owl:Class`), the `rdfs:subClassOf` hierarchy, class labels, and property
  declarations (domain/range/type). Example (rxclass-core):
  `rxc:C_1_1_10_1 a owl:Class ; rdfs:label "Secondary Amine + Heteroaryl Thioether -> Tertiary Amine" ; rdfs:subClassOf rxc:C_1_1_10 .`
- **ABox** (`abox.ttl`) is the **instance / assertional data**: the property
  values and object-to-object links. Example:
  `obo:CHEBI_15366 obo:RO_0018034 obo:CHEBI_30089 ; oboInOwl:hasExactSynonym "acetic acid" ; chemrof:smiles_string "CC(=O)O" .`
  (i.e. acetic acid *is the conjugate acid of* acetate, with its IUPAC synonym
  and SMILES.)

Why it matters for the paper: the TBox is what makes **reasoning** possible
(subsumption, hierarchy paths), and the ABox is what makes **factual lookup**
possible. Multi-hop questions are answered by chaining ABox links and/or climbing
the TBox hierarchy — something flat text retrieval cannot do.

### 2.2 The manifest (`manifest.json`)

A typed contract describing the cartridge (parsed by the Pydantic `Manifest`
model in `src/kcp/manifest.py`). Key blocks:

- `namespaces` — prefix→IRI map used to expand `prefix:local` tokens.
- `vocabulary` — `class_count`, `key_classes`, and the declared object/data
  properties (e.g. rxclass: `rxc:code`, `rxc:hasFunctionalGroup`,
  `rxc:hasMechanism`, `rxc:smirks`; acid-base: the `RO_0018033/34` conjugate
  relations, `chemrof:smiles_string`, `oboInOwl:hasExactSynonym`).
- `reasoning` — OWL profile (`EL`), reasoner (`ELK` for the 14k-class rxclass
  tree; `HermiT` for the small acid-base cartridge), and
  `materialize_on_load: false` (**no inference runs at load** — see §3).
- `representations` — the surface forms an entity can take (e.g. `LABEL`,
  `SMIRKS`, `SMILES`, `IUPAC_NAME`) and how each is validated.
- `retrieval` — declares a vector index and indexed fields (but
  `embedding_model: null` — see §7).
- `knowledge_building_contract` — the rules for *writing* to the cartridge:
  which graph authored triples go to (`kcp:authored/{session_id}`), which
  predicates are `allowed`/`forbidden`, the `validation_pipeline`
  (`[shacl, owl_consistency]`), and that provenance is required. This governs the
  `cartridge_build` write path (§5).
- `provenance` — source data, license, and what built the cartridge.

### 2.3 Summary, shapes, representations

- `summary.md` — free-form prose returned verbatim by the `get_summary` tool, so
  the agent can orient itself (what the cartridge covers, counts, sources).
- `shapes/constraints.shacl.ttl` — SHACL constraints (currently minimal: every
  `owl:Class` should carry an `rdfs:label`). Used **only** when an agent asserts
  new knowledge, never at load.
- `representations/schemas.json` — maps each representation to a
  `{validator, property}` pair (e.g. `SMILES → {rdkit.canonicalize, chemrof:smiles_string}`),
  which is what lets the system check and canonicalize surface forms.

### 2.4 How cartridges are built (`kcp-builder`)

Cartridges are produced offline by a builder (`src/kcp/builder/`), not at run
time. Two paths in practice:

1. **Generic OWL-seed pipeline** (`build_cartridge`, used for ChEBI-derived
   cartridges): parse seed IRIs → compute a **seed closure** (seeds + bounded
   descendants + all ancestors + one hop over key object properties) → **split**
   the kept triples into TBox vs ABox → **validate/canonicalize SMILES** with
   RDKit (dropping invalid literals) → serialize `tbox.owl`/`abox.ttl` → write
   shapes, representations, a stub index, `manifest.json`, `summary.md`, and a
   `build_report.json` → optionally run a **consistency check** and refuse to
   ship an inconsistent cartridge.
2. **Domain adapters** (e.g. `from-rxclass`): materialize the ontology directly
   from source data (ReactionClassifier taxonomy + SMIRKS templates) into the
   same TBox/ABox/manifest file set.

(`chebi-acidbase` is built by a bespoke script,
`kcp.builder.acidbase`, that stream-parses full ChEBI and
seeds from the eval task ids.) The upshot for the paper: **the cartridge is a
curated, validated, provenance-tracked artifact produced by a reproducible
pipeline — not an ad-hoc dump.**

---

## 3. The runtime store (`src/kcp/store.py`)

On load, `KcpStore.from_cartridge()` parses the TBox and ABox Turtle files into an
in-memory **Oxigraph** quad store under distinct named graphs:

| named graph | contents |
|---|---|
| `…/tbox` | schema (from `tbox.owl`) |
| `…/abox` | instance data (from `abox.ttl`) |
| `…/inferred` | reasoner-materialized subclass edges — **empty until the `reason` tool runs** |
| `…/validated` | agent-authored triples that passed validation |
| `…/prov` | provenance records for authored triples |
| `…/authored/{session}` | **pending** agent writes — *quarantined* |

The **read set** (the "answer view" every query sees) is
`tbox ∪ abox ∪ inferred ∪ validated`. Two design choices here matter:

- **No reasoning at load** (`materialize_on_load: false`): the `inferred` graph is
  populated lazily, only when an agent calls the `reason` tool. This keeps load
  cheap and makes reasoning an explicit, auditable step.
- **Write quarantine**: the pending `authored/{session}` graph is deliberately
  *excluded* from the read set. Agent-asserted knowledge is invisible to queries
  until it passes the validation pipeline and is copied into `validated`. This is
  what prevents an agent from "hallucinating itself" a fact and then reading it
  back.

---

## 4. The tool layer — how the LLM touches the knowledge

The LLM never sees the raw store; it acts only through a fixed tool registry
(`ToolDispatcher`, `src/kcp/eval/dispatch.py`). The dispatcher binds each tool to
the cartridge+store, exposes them to the model as **OpenAI function-calling
schemas** (`openai_tool_schemas()`), and returns a uniform result envelope —
`{"ok": true, "data": …}` on success, `{"ok": false, "error": {code, message}}`
on failure. **Tools never raise into the model; every failure is a structured
envelope**, so the agent can recover.

The tools (implementations in `src/kcp/tools/`):

| tool | what it does | in → out |
|---|---|---|
| `get_manifest` | returns the manifest (with property IRIs resolved to labels) | — → manifest dict |
| `get_summary` | returns `summary.md` verbatim | — → text |
| `semantic_search` | ranked entity retrieval over the cartridge; **BM25** over labels/definitions/synonyms/SMILES/SMIRKS (optionally hybridised with embeddings — see §7) | `query, k` → `[{iri, label, definition, score, synonyms?, smiles?}]` |
| `graph_query` | guarded read-only **SPARQL** (SELECT/ASK/CONSTRUCT only; updates blocked) over the read set; 2 s timeout, 100-row cap | `sparql` → bindings/boolean/triples |
| `structure_op` | cheminformatics via **RDKit**: `validate_smiles`, `substructure_match`, `descriptors`, `to_inchi/inchikey`, `similarity` | `op, args` → result |
| `reason` | **OWL reasoning**: `check_consistency`, `subsumption` (full OWL-DL entailment, materialized into `inferred`), `hierarchy_path` (fast asserted-subclass witness chain) | `op, args` → `{entailed, path, hop_count, …}` |
| `flat_search` | the flat-RAG baseline tool: same BM25 corpus as `semantic_search` but **stripped to prose only — no IRIs, no structured fields** | `query, k` → `[{text, score}]` |
| write tools | `assert` / `validate` / `retract` / `provenance_query` — the `cartridge_build` path: stage triples with PROV-O, run SHACL + OWL-consistency, promote to `validated` or reject | see §2.2 |

Note for honesty in the writeup: `reason` on the 14k-class rxclass tree uses the
fast **`hierarchy_path`** (asserted subclass chain) rather than full OWL-DL
classification, which is guard-railed off above ~4000 classes. Full OWL-DL
consistency/subsumption is used on the small acid-base cartridge.

### 4.1 Access modes — the ablation ladder

The same machinery is gated into nested tool sets (`ACCESS_MODE_TOOLS`,
`src/kcp/server.py`), which *are* the experimental arms:

| access mode | tools exposed | role |
|---|---|---|
| `closed_book` | none | parametric baseline (one-shot) |
| `flat_rag` | `flat_search` | flat retrieval baseline (prose only, no graph) |
| `cartridge` | manifest, summary, semantic_search, graph_query | grounded lookup |
| `cartridge_reason` | + `structure_op`, `reason` | grounded lookup **+ reasoning** (the arm evaluated) |
| `cartridge_build` | + `assert`, `validate`, `retract`, `provenance_query` | knowledge authoring |

This ladder is exactly what isolates the contribution of structure and reasoning:
`closed_book` → `flat_rag` → `cartridge_reason` moves from "no access" to "flat
text" to "full structured, reasoned access", holding the model fixed.

---

## 5. How the LLM is integrated (the agent loop)

Integration is via an **OpenAI-compatible chat backbone** (`OpenAICompatBackbone`,
`src/kcp/eval/backbone.py`) driving a tool-use loop
(`run_agent_task`, `src/kcp/eval/agent.py`).

1. **System prompt / contract.** The system message is selected by access mode.
   The **cartridge contract** instructs the model: the cartridge is the
   *authority*; **do not answer from memory — search first** (start with
   `semantic_search`); answer with the cartridge's **own strings, copied
   character-for-character** in the representation the question uses; and read the
   systematic name via `graph_query` when needed. (The `flat_rag` and
   `closed_book` prompts are the degraded variants — retrieve-then-answer, or
   answer-from-knowledge.)
2. **Tool loop.** Up to `max_steps` (8) iterations: the model emits tool calls →
   the dispatcher executes them against the store → results are appended to the
   conversation → repeat. Each step's tool calls, arguments, outcomes, and the
   model's reasoning trace are recorded.
3. **Final-answer protocol.** The model signals completion by emitting a JSON
   object `{"final_answer": "...", "grounding_iris": ["..."]}`. `grounding_iris`
   lists the cartridge entities it used.
4. **Grounding as citation, not gate.** `grounding_iris` is scored as a
   *citation/provenance* signal (was the answer backed by real entities?) but
   **does not gate correctness** — the answer is graded on chemical identity.
   Requiring the field is what makes retrieval *structurally necessary* in tool
   modes: without it, a model could satisfy the schema from memory alone.
5. **Reasoning capture.** Reasoning-capable models return their chain-of-thought
   in a separate `reasoning_content` field; it is captured verbatim and **never
   merged into the graded answer**.

Because the backbone is OpenAI-compatible, any served model (the six models
in the study; a mix of reasoning and non-reasoning) plugs in unchanged — the
*model* varies while the *cartridge, tools, and contract* stay fixed.

---

## 6. How this is evaluated

Answers are graded by **identity**, not string match: an `AcidBaseGrader` /
`RxClassGrader` resolves the model's answer to canonical IRIs (via full-ChEBI name
equivalences and RDKit structure resolution) and compares to the gold IRI. Three
metrics are reported for robustness — `naive` (substring), `lenient` (gold among
resolved), `strict` (gold is the *only* resolved) — plus multi-hop questions that
are boolean/forced-choice and therefore naming-independent. The same grader is
applied to every arm, and name equivalences come from full ChEBI (not the
cartridge) so the cartridge's own vocabulary gets no privileged treatment.

---

## 7. Honest caveats (important for the writeup)

- **"Semantic search" is BM25, not neural embeddings, by default.** The shipped
  `index/embeddings.json` is an empty placeholder and `embedding_model` is
  `null`; the live harness passes no embedder, so `semantic_search` ranks by
  Okapi BM25 over the entity corpus. Embeddings are supported (hybrid cosine+BM25)
  but not used in the reported runs. Describe it as *lexical/BM25 retrieval over
  structured entity fields*, not vector search.
- **Reasoning on the large cartridge is hierarchy-path, not full OWL-DL.** On the
  14k-class rxclass tree the `reason` tool walks asserted `rdfs:subClassOf`
  witness chains; full OWL-DL classification is reserved for small cartridges.
- **Writes are quarantined until validated** (SHACL + OWL consistency) — a
  deliberate integrity property, not an afterthought.

---

## 8. Component & data-flow diagram

```mermaid
flowchart TB
    subgraph BUILD["① Construction (offline, kcp-builder)"]
        SRC["Source knowledge<br/>(ChEBI OWL, ReactionClassifier<br/>taxonomy + SMIRKS)"]
        BUILDER["kcp-builder<br/>seed closure · TBox/ABox split ·<br/>SMILES validation · SHACL ·<br/>consistency check"]
        SRC --> BUILDER
    end

    subgraph CART["② Cartridge (portable artifact on disk)"]
        MAN["manifest.json<br/>(namespaces, vocabulary,<br/>reasoning, contracts)"]
        TBOX["ontology/tbox.owl<br/>SCHEMA: classes,<br/>subClassOf, labels, properties"]
        ABOX["ontology/abox.ttl<br/>INSTANCES: property values,<br/>object links"]
        SHACL["shapes/constraints.shacl.ttl"]
        SUM["summary.md"]
        REP["representations/schemas.json"]
        IDX["index/ (BM25 corpus;<br/>embeddings placeholder)"]
    end
    BUILDER --> MAN & TBOX & ABOX & SHACL & SUM & REP & IDX

    subgraph STORE["③ Runtime store (Oxigraph, in-memory quads)"]
        GT["graph: tbox"]
        GA["graph: abox"]
        GI["graph: inferred<br/>(empty until reason runs)"]
        GV["graph: validated"]
        GP["graph: prov"]
        GAU["graph: authored/session<br/>(QUARANTINED — excluded from reads)"]
        READSET(["READ SET =<br/>tbox ∪ abox ∪ inferred ∪ validated"])
        GT --> READSET
        GA --> READSET
        GI --> READSET
        GV --> READSET
    end
    TBOX -->|load_cartridge| GT
    ABOX -->|load_cartridge| GA

    subgraph TOOLS["④ Tool layer (ToolDispatcher — uniform ok/err envelope)"]
        T_MAN["get_manifest"]
        T_SUM["get_summary"]
        T_SEM["semantic_search (BM25)"]
        T_GQ["graph_query (SPARQL, read-only, capped)"]
        T_STR["structure_op (RDKit)"]
        T_REA["reason (OWL: consistency /<br/>subsumption / hierarchy_path)"]
        T_FLAT["flat_search (prose only, no IRIs)"]
        T_WR["assert / validate / retract /<br/>provenance_query"]
    end
    READSET --> T_SEM & T_GQ & T_REA & T_FLAT
    MAN --> T_MAN
    SUM --> T_SUM
    T_REA -.materializes.-> GI
    T_WR -->|stage + PROV| GAU
    T_WR -->|SHACL + OWL consistency| GV
    SHACL -.validates writes.-> T_WR

    subgraph ACCESS["⑤ Access-mode gate (the experimental arms)"]
        AM["closed_book ⊂ flat_rag ⊂<br/>cartridge ⊂ cartridge_reason ⊂ cartridge_build"]
    end
    AM -->|selects tool subset| TOOLS

    subgraph AGENT["⑥ LLM agent loop"]
        LLM["LLM (OpenAI-compatible backbone)<br/>reasoning + non-reasoning models"]
        CONTRACT["System contract:<br/>'cartridge is authority — search first,<br/>copy exact strings, cite grounding_iris'"]
        LOOP{"tool calls?<br/>(≤ 8 steps)"}
        FINAL["final_answer JSON<br/>+ grounding_iris"]
        CONTRACT --> LLM
        LLM --> LOOP
        LOOP -->|yes| TOOLS
        TOOLS -->|results| LLM
        LOOP -->|no| FINAL
    end
    ACCESS --> AGENT

    subgraph EVAL["⑦ Evaluation"]
        GRADE["Identity graders<br/>(ChEBI/RDKit resolution)<br/>naive · lenient · strict"]
        GROUND["grounding check<br/>(citation, NOT correctness gate)"]
    end
    FINAL --> GRADE
    FINAL --> GROUND

    QUESTION(["Chemistry QA question"]) --> LLM
```

## 9. Agent-loop detail (one question, cartridge_reason arm)

```mermaid
flowchart TD
    Q(["Question"]) --> SYS["Apply cartridge contract<br/>(search first; do not use memory)"]
    SYS --> S1["semantic_search / get_summary<br/>→ locate candidate entities + IRIs"]
    S1 --> S2["graph_query (SPARQL)<br/>→ read exact labels / synonyms / follow links"]
    S2 --> NEED{"needs reasoning?"}
    NEED -->|"hierarchy / subsumption"| R["reason<br/>hierarchy_path / subsumption"]
    NEED -->|"structure"| STR["structure_op (RDKit)"]
    NEED -->|no| A
    R --> A["Compose final_answer<br/>(verbatim cartridge string)<br/>+ grounding_iris"]
    STR --> A
    A --> G["Identity grader<br/>(strict / lenient / naive)"]
    A --> C["Citation check<br/>(grounding_iris → grounded)"]
```
