# KCP protocol notes

Extracted tool / manifest contracts for citation independent of the paper.
Authoritative runtime models live in `src/kcp/manifest.py` and tool modules
under `src/kcp/tools/`.

## Manifest (required fields)

- `id`, `version`, `domain`, `name`
- `namespaces`, `vocabulary`, `reasoning`, `representations`, `retrieval`
- **`knowledge_building_contract`** (required): writable flag, target graph
  pattern, allowed/forbidden predicates, validation pipeline, provenance
- `summary_ref`, `provenance`

## Tool envelope

Every tool returns `{ "ok": true, "data": ... }` or
`{ "ok": false, "error": { "code": "...", "message": "..." } }`.

## Access modes

| Mode | Tools |
|---|---|
| `closed_book` | (none) |
| `flat_rag` | `flat_search` only (prose chunks, no IRIs) |
| `cartridge` | manifest, summary, semantic_search, graph_query |
| `cartridge_reason` | + structure_op, reason |
| `cartridge_build` | + assert, validate, retract, provenance_query |

## Read-set invariants

Named graphs `:tbox` / `:abox` are read-only for agents. Pending authored
triples live in `:authored/{session}` and are invisible to queries until
`validate` promotes them to `:validated`.
