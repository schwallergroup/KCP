"""Backbone behaviour: tool fallback, prompts, final-answer parsing, reasoning flags."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kcp.eval.backbone import (
    OpenAICompatBackbone,
    assistant_message_text,
    model_supports_reasoning,
    parse_final_answer,
    reasoning_disable_extra_body,
    reasoning_extra_body,
    structured_final_answer,
    system_prompt,
)


class _FakeCompletions:
    def __init__(self, parent: _FakeClient) -> None:
        self.parent = parent

    def create(self, **kwargs: Any) -> Any:
        self.parent.calls.append(kwargs)
        if self.parent.fail_once and not self.parent.failed:
            self.parent.failed = True
            raise RuntimeError("tool calling not supported by this endpoint")

        # Minimal OpenAI-like response object.
        class Msg:
            content = '{"final_answer": "ok", "grounding_iris": []}'
            tool_calls = None

        class Choice:
            message = Msg()

        class Usage:
            prompt_tokens = 1
            completion_tokens = 1

        class Resp:
            choices = [Choice()]
            usage = Usage()

        return Resp()


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_once = True
        self.failed = False
        self.chat = type("C", (), {"completions": _FakeCompletions(self)})()


def test_native_tools_retried_next_task(monkeypatch, tmp_path: Path) -> None:
    fake = _FakeClient()
    monkeypatch.setattr("kcp.eval.backbone._openai_client", lambda: fake)
    bb = OpenAICompatBackbone(model="mock/model", max_retries=1)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "graph_query",
                "description": "q",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    r1 = bb.complete([{"role": "user", "content": "q1"}], tools)
    assert r1.fallback_reason is not None
    assert "tools" not in fake.calls[-1]
    # Next task should attempt native tools again.
    fake.fail_once = False
    r2 = bb.complete([{"role": "user", "content": "q2"}], tools)
    assert "tools" in fake.calls[-1]
    assert r2.native_tools_used is True


def test_reasoning_flags_per_family() -> None:
    assert model_supports_reasoning("zai-org/GLM-5.2")
    assert model_supports_reasoning("Qwen/Qwen3.6-35B-A3B")
    assert not model_supports_reasoning("swiss-ai/Apertus-v1.5-70B")
    assert reasoning_extra_body("openai/gpt-oss-120b") == {"reasoning_effort": "medium"}
    assert reasoning_extra_body("zai-org/GLM-5.2") == {"thinking": {"type": "enabled"}}
    assert reasoning_disable_extra_body("Qwen/Qwen3.6-35B-A3B") == {"enable_thinking": False}
    on = OpenAICompatBackbone(model="deepseek-ai/DeepSeek-V4-Flash-0731", reasoning="on")
    assert on._reasoning_kwargs() == {"extra_body": {"thinking": {"type": "enabled"}}}
    assert OpenAICompatBackbone(model="deepseek-ai/DeepSeek-V4-Flash-0731")._reasoning_kwargs() == {}
    assert OpenAICompatBackbone(model="mistralai/Mistral-Small", reasoning="on")._reasoning_kwargs() == {}


def test_closed_book_prompt_does_not_tell_model_to_use_tools() -> None:
    closed = system_prompt("direct", "closed_book")
    tools = system_prompt("direct", "cartridge_reason")
    assert "No tools are available" in closed
    assert "semantic_search" not in closed
    assert "No tools are available" not in tools
    assert "semantic_search" in tools
    assert "final_answer" in closed
    assert "final_answer" in tools


def test_cartridge_prompt_requires_grounding_and_verbatim_labels() -> None:
    """The two levers that make retrieval necessary and its result usable."""
    for policy in ("direct", "cot"):
        prompt = system_prompt(policy, "cartridge")
        # Citation slot is what forces a lookup: it cannot be filled from memory.
        assert "grounding_iris" in prompt
        # Without this the model paraphrases a correct hit into a wrong answer.
        assert "copied character for character" in prompt
        assert "search the cartridge first" in prompt
        # The crossmodal suites ask for a specific representation, so the
        # prompt has to name each one rather than always demanding the label.
        assert "'label'" in prompt
        assert "'synonyms'" in prompt
        assert "'smiles'" in prompt
        assert "same representation the question uses" in prompt


def test_closed_book_is_not_asked_to_cite_iris_it_cannot_have() -> None:
    for policy in ("direct", "cot"):
        assert "grounding_iris" not in system_prompt(policy, "closed_book")


def test_flat_rag_prompt_points_at_flat_search_only() -> None:
    prompt = system_prompt("direct", "flat_rag")
    assert "flat_search" in prompt
    # flat_rag returns no IRIs, so asking for citations would be unanswerable.
    assert "grounding_iris" not in prompt
    assert "semantic_search" not in prompt


def test_structured_final_answer_rejects_narration_but_keeps_real_answers() -> None:
    """Tell 'the model answered' apart from 'the model thought out loud'."""
    narration = (
        'We need to answer: "Which reactant functional groups participate?" '
        "Based on the SMIRKS, the reactants are an aromatic amine and a halide."
    )
    assert structured_final_answer(narration) is None
    assert structured_final_answer("") is None
    # parse_final_answer would hand this back as the answer, which is the bug.
    fallback = parse_final_answer(narration) or {}
    assert fallback["final_answer"] == narration

    parsed = structured_final_answer('{"final_answer": "acetate"}')
    assert parsed is not None and parsed["final_answer"] == "acetate"

    fenced = structured_final_answer('```json\n{"final_answer": "oxonium"}\n```')
    assert fenced is not None and fenced["final_answer"] == "oxonium"

    embedded = structured_final_answer('Here is my answer: {"final_answer": "amide", "grounding_iris": []} done')
    assert embedded is not None and embedded["final_answer"] == "amide"

    harmony = (
        '<|channel|>analysis<|message|>thinking about it\n<|channel|>final<|message|>{"final_answer": "water"}<|end|>'
    )
    got = structured_final_answer(harmony)
    assert got is not None and got["final_answer"] == "water"


def test_parse_final_answer_from_harmony_and_reasoning_content() -> None:
    payload = '{"final_answer": "acetate", "grounding_iris": ["ChEBI:30089"]}'
    harmony = f"<|channel|>analysis<|message|>thinking\n<|channel|>final<|message|>{payload}<|end|>"
    parsed = parse_final_answer(harmony)
    assert parsed is not None
    assert parsed["final_answer"] == "acetate"

    class Msg:
        content = None
        reasoning_content = payload
        reasoning = None
        refusal = None
        model_extra = {"reasoning_content": payload}

    text = assistant_message_text(Msg())
    parsed2 = parse_final_answer(text)
    assert parsed2 is not None
    assert parsed2["final_answer"] == "acetate"


def test_assistant_text_from_content_parts() -> None:
    class Msg:
        content = [{"type": "text", "text": '{"final_answer": "water"}'}]
        reasoning_content = None
        reasoning = None
        refusal = None
        model_extra = None

    text = assistant_message_text(Msg())
    parsed = parse_final_answer(text)
    assert parsed is not None
    assert parsed["final_answer"] == "water"
