"""get_manifest must explain its own vocabulary.

A bare `RO_0018033` tells a model nothing about which way to traverse, so
property labels are resolved from the cartridge and attached to the manifest.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kcp.eval.dispatch import ToolDispatcher
from kcp.paths import cartridge_path


def test_manifest_properties_carry_labels_from_the_graph() -> None:
    cart = cartridge_path("chebi-acidbase")
    if not (cart / "manifest.json").is_file():
        pytest.skip("chebi-acidbase cartridge not built")
    dispatcher = ToolDispatcher(cart, access_mode="cartridge")
    payload = dispatcher.call("get_manifest", {})
    assert payload["ok"] is True
    props = payload["data"]["vocabulary"]["object_properties"]
    by_iri = {p["iri"]: p.get("label") for p in props}
    assert by_iri["http://purl.obolibrary.org/obo/RO_0018033"] == "is conjugate base of"
    assert by_iri["http://purl.obolibrary.org/obo/RO_0018034"] == "is conjugate acid of"


def test_manifest_still_loads_when_properties_have_no_labels(
    mini_test_path: Path,
) -> None:
    dispatcher = ToolDispatcher(mini_test_path, access_mode="cartridge")
    payload = dispatcher.call("get_manifest", {})
    assert payload["ok"] is True
    assert payload["data"]["id"] == "mini-test"
