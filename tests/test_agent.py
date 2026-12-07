"""Offline tests of the agent loop against a scripted backbone."""

from __future__ import annotations

import json

import pytest

from kcp.eval.agent import FORCE_FINAL, run_agent_task
from kcp.eval.backbone import BackboneResponse, MockBackbone
from kcp.eval.dispatch import ToolDispatcher
from kcp.paths import cartridge_path


def test_agent_tool_loop_with_mock(fake_embedder) -> None:
    calls = [
        BackboneResponse(
            tool_calls=[
                {
                    "id": "1",
                    "name": "semantic_search",
                    "arguments": {"query": "zorblidine", "k": 3},
                }
            ]
        ),
        BackboneResponse(
            content=json.dumps(
                {
                    "final_answer": "zorblidine",
                    "grounding_iris": ["https://kcp.dev/textbook-chem#zorblidine"],
                }
            )
        ),
    ]
    backbone = MockBackbone(calls)
    dispatcher = ToolDispatcher(
        cartridge_path("textbook-chem"),
        access_mode="cartridge",
        embedder=fake_embedder,
    )
    task = {
        "id": "x",
        "question": "Find zorblidine",
        "expect": {
            "answer_contains": ["zorblidine"],
            "grounding_iris": ["https://kcp.dev/textbook-chem#zorblidine"],
        },
        "tags": ["lookup"],
    }
    rec = run_agent_task(
        task,
        dispatcher,
        backbone,
        backbone_policy="direct",
        domain="textbook",
        access_mode="cartridge",
    )
    assert rec.correct is True
    assert rec.tool_calls == 1
    assert rec.grounded is True


def test_closed_book_agent_uses_no_tools_prompt(fake_embedder) -> None:
    seen: list[str] = []

    def script(messages):
        seen.append(str(messages[0].get("content") or ""))
        return BackboneResponse(content='{"final_answer": "acetate", "grounding_iris": []}')

    dispatcher = ToolDispatcher(
        cartridge_path("mini-test"),
        access_mode="closed_book",
        embedder=fake_embedder,
    )
    rec = run_agent_task(
        {
            "id": "x",
            "question": "conjugate base of acetic acid?",
            "expect": {"answer_contains": ["acetate"]},
            "tags": ["lookup"],
        },
        dispatcher,
        MockBackbone(script),
        backbone_policy="direct",
        domain="acidbase",
        access_mode="closed_book",
    )
    assert rec.correct is True
    assert seen
    assert "Use tools when available" not in seen[0]
    assert "No tools are available" in seen[0]
    assert not dispatcher.openai_tool_schemas()


def test_forced_final_answer_after_step_budget(fake_embedder) -> None:
    """A model still calling tools when the budget runs out is asked once for its answer."""
    search = BackboneResponse(tool_calls=[{"id": "1", "name": "semantic_search", "arguments": {"query": "zorblidine"}}])
    final = BackboneResponse(content='{"final_answer": "zorblidine", "grounding_iris": []}')
    seen: list[list[dict]] = []

    def script(messages):
        seen.append(list(messages))
        return search if len(seen) <= 2 else final

    dispatcher = ToolDispatcher(cartridge_path("textbook-chem"), access_mode="cartridge", embedder=fake_embedder)
    rec = run_agent_task(
        {"id": "x", "question": "Find zorblidine", "expect": {"answer_contains": ["zorblidine"]}, "tags": ["lookup"]},
        dispatcher,
        MockBackbone(script),
        access_mode="cartridge",
        max_steps=2,
    )
    assert rec.correct is True
    assert rec.tool_calls == 2
    assert rec.extra["forced_final"] is True
    assert seen[-1][-1] == {"role": "user", "content": FORCE_FINAL}
    assert [s["tool"] for s in rec.extra["tool_trace"]] == ["semantic_search", "semantic_search"]


@pytest.mark.live
def test_backbone_smoke() -> None:
    """Opt-in: one chat completion against the configured endpoint."""
    import os

    from kcp.eval.backbone import OpenAICompatBackbone, api_settings

    if not api_settings()["api_key"]:
        pytest.skip("KCP_API_KEY not configured")
    model = os.environ.get("KCP_SMOKE_MODEL", "mistralai/Mistral-Small-3.2-24B-Instruct-2506")
    resp = OpenAICompatBackbone(model=model, max_tokens=32).complete(
        [{"role": "user", "content": "Reply with the single word: pong"}]
    )
    assert resp.content
    assert "pong" in resp.content.lower()
