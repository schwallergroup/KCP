"""
Sub-phase 1: The Manifest as a Typed Object

Defines the Pydantic model for the cartridge manifest (§4.2) and provides
`load_cartridge(path) -> Cartridge`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ObjectProperty(BaseModel):
    model_config = ConfigDict(extra="allow")

    iri: str
    domain: str | None = None
    range: str | None = None


class DataProperty(BaseModel):
    model_config = ConfigDict(extra="allow")

    iri: str
    datatype: str | None = None


class Vocabulary(BaseModel):
    model_config = ConfigDict(extra="allow")

    class_count: int | None = None
    key_classes: list[str] = Field(default_factory=list)
    object_properties: list[ObjectProperty] = Field(default_factory=list)
    data_properties: list[DataProperty] = Field(default_factory=list)


class Reasoning(BaseModel):
    model_config = ConfigDict(extra="allow")

    owl_profile: str | None = None
    reasoners: list[str] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)
    materialize_on_load: bool = False


class Representation(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    validator: str | None = None
    property: str | None = None


class Retrieval(BaseModel):
    model_config = ConfigDict(extra="allow")

    vector_index: bool = False
    embedding_model: str | None = None
    indexed_fields: list[str] = Field(default_factory=list)


class KnowledgeBuildingContract(BaseModel):
    model_config = ConfigDict(extra="allow")

    writable: bool = True
    target_graph_pattern: str
    allowed_predicates: list[str] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)
    validation_pipeline: list[str] = Field(default_factory=list)
    provenance_required: bool = True
    min_confidence_to_query: float = 0.0


class ProvenanceMeta(BaseModel):
    model_config = ConfigDict(extra="allow")

    source: str | None = None
    license: str | None = None
    built_by: str | None = None


class Manifest(BaseModel):
    """Cartridge manifest (§4.2)."""

    model_config = ConfigDict(extra="allow")

    id: str
    version: str
    domain: str
    name: str
    description: str = ""
    namespaces: dict[str, str] = Field(default_factory=dict)
    vocabulary: Vocabulary | None = None
    reasoning: Reasoning | None = None
    representations: list[Representation] = Field(default_factory=list)
    retrieval: Retrieval | None = None
    knowledge_building_contract: KnowledgeBuildingContract
    summary_ref: str = "summary.md"
    provenance: ProvenanceMeta | None = None


class Cartridge(BaseModel):
    """Loaded cartridge: validated manifest plus resolved on-disk paths."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    path: Path
    manifest: Manifest
    tbox_path: Path
    abox_path: Path
    shapes_path: Path
    summary_path: Path
    workspace_path: Path


def load_cartridge(path: str | Path) -> Cartridge:
    """Load and validate a cartridge directory."""
    root = Path(path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Cartridge directory not found: {root}")

    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {root}")

    raw: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = Manifest.model_validate(raw)

    tbox_path = root / "ontology" / "tbox.owl"
    abox_path = root / "ontology" / "abox.ttl"
    shapes_path = root / "shapes" / "constraints.shacl.ttl"
    summary_path = root / manifest.summary_ref
    workspace_path = root / "workspace"

    for required in (tbox_path, abox_path, shapes_path, summary_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing required cartridge file: {required}")

    workspace_path.mkdir(parents=True, exist_ok=True)

    return Cartridge(
        path=root,
        manifest=manifest,
        tbox_path=tbox_path,
        abox_path=abox_path,
        shapes_path=shapes_path,
        summary_path=summary_path,
        workspace_path=workspace_path,
    )


def manifest_json_schema() -> dict[str, Any]:
    """Return the JSON Schema for Manifest (for golden snapshots)."""
    return Manifest.model_json_schema()
