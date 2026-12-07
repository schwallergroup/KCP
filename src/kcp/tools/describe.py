"""Manifest view returned by get_manifest.

The manifest lists property IRIs but not what they mean. `RO_0018033` and
`RO_0018034` are indistinguishable to a model deciding which direction to
traverse, so labels are resolved from the cartridge itself and attached to each
property entry. This keeps cartridge manifests free of duplicated label text.
"""

from __future__ import annotations

from typing import Any

from kcp.manifest import Cartridge
from kcp.store import KcpStore

_PROPERTY_KEYS = ("object_properties", "data_properties")


def _declared_property_iris(vocab: dict[str, Any]) -> list[str]:
    iris: list[str] = []
    for key in _PROPERTY_KEYS:
        for prop in vocab.get(key) or []:
            if not isinstance(prop, dict):
                continue
            iri = str(prop.get("iri") or "").strip()
            # Only absolute IRIs are queryable; prefixed forms like
            # "rdfs:subClassOf" are already readable and need no lookup.
            if iri.startswith("http"):
                iris.append(iri)
    return iris


def _labels_for(store: KcpStore, iris: list[str]) -> dict[str, str]:
    if not iris:
        return {}
    values = " ".join(f"<{iri}>" for iri in dict.fromkeys(iris))
    sparql = (
        f"SELECT ?iri ?label WHERE {{ VALUES ?iri {{ {values} }} "
        "?iri <http://www.w3.org/2000/01/rdf-schema#label> ?label . }"
    )
    labels: dict[str, str] = {}
    try:
        for row in store.query(sparql).bindings:
            iri = (row.get("iri") or {}).get("value")
            label = (row.get("label") or {}).get("value")
            if iri and label:
                labels.setdefault(str(iri), str(label))
    except Exception:  # noqa: BLE001 - discovery must not fail on a label lookup
        return {}
    return labels


def manifest_payload(cartridge: Cartridge, store: KcpStore) -> dict[str, Any]:
    """Manifest dict with `label` attached to every property it declares."""
    data = cartridge.manifest.model_dump(mode="json")
    vocab = data.get("vocabulary")
    if not isinstance(vocab, dict):
        return data
    labels = _labels_for(store, _declared_property_iris(vocab))
    if not labels:
        return data
    for key in _PROPERTY_KEYS:
        props = vocab.get(key)
        if not isinstance(props, list):
            continue
        for prop in props:
            if isinstance(prop, dict) and not prop.get("label"):
                label = labels.get(str(prop.get("iri") or ""))
                if label:
                    prop["label"] = label
    return data
