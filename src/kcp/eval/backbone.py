"""LLM backbone adapters for live eval (OpenAI-compatible EPFL + mock).

Factor A (c): ``policy`` is prompt-level (direct/cot); ``reasoning`` is a
model switch (on/off) for models that support it (gpt-oss, Qwen when
available). See ``project_notes/plans/decisions.md``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

from kcp.eval.paths import REPO_ROOT
from kcp.server import ACCESS_MODE_TOOLS

_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

# Models that participate in the reasoning on/off contrast (exact ids).
REASONING_CAPABLE_MODELS = frozenset(
    {
        "openai/gpt-oss-120b",
        "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "deepseek-ai/DeepSeek-V4-Flash-0731",
        "Qwen/Qwen3-VL-235B-A22B-Thinking-fp8",
    }
)

# Paper-prep EPFL trio (explicit CLI / smoke defaults).
EPFL_REASONING_MODELS = (
    "openai/gpt-oss-120b",
    "deepseek-ai/DeepSeek-V4-Flash-0731",
    "Qwen/Qwen3-VL-235B-A22B-Thinking-fp8",
)


def model_supports_reasoning(model: str) -> bool:
    """True if this model id should participate in reasoning on/off."""
    if model in REASONING_CAPABLE_MODELS:
        return True
    m = model.lower()
    if "gpt-oss" in m:
        return True
    if "deepseek" in m:
        return True
    if "qwen3" in m or "thinking" in m:
        return True
    return False


def reasoning_extra_body(model: str, *, effort: str = "medium") -> dict[str, Any]:
    """Provider-specific chat.completions extra_body for reasoning=on."""
    m = model.lower()
    if "gpt-oss" in m:
        return {"reasoning_effort": effort}
    if "qwen" in m:
        return {"enable_thinking": True}
    if "deepseek" in m:
        # RCP OpenAI-compat: try common DeepSeek thinking flag; smoke may mark unsupported.
        return {"thinking": {"type": "enabled"}}
    return {}


def _valid_tool_name(name: Any) -> bool:
    return isinstance(name, str) and bool(_TOOL_NAME_RE.fullmatch(name))


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip("'").strip('"')
        if key:
            os.environ.setdefault(key, val)


def load_epfl_env() -> None:
    """Load EPFL credentials from chem-kg/.env if not already set."""
    _load_env_file(REPO_ROOT / "chem-kg" / ".env")
    _load_env_file(REPO_ROOT / ".env")


def epfl_settings() -> dict[str, str]:
    load_epfl_env()
    return {
        "base_url": os.environ.get(
            "EPFL_BASE_URL", "https://inference.rcp.epfl.ch/v1"
        ),
        "api_key": os.environ.get("EPFL_API_KEY", ""),
        "model": os.environ.get(
            "EPFL_MODEL",
            "mistralai/Mistral-Small-3.2-24B-Instruct-2506-bfloat16",
        ),
        "provider": os.environ.get("LLM_PROVIDER", "epfl").lower(),
    }


# Grade chemical answers, not identifier recitation: `grounding_iris` is a
# citation slot, never a correctness gate (see kcp.eval.scoring). Requiring the
# field is what makes retrieval structurally necessary in tool modes — without
# it a model can satisfy the schema from parametric memory alone.
_JSON_FINISH_CLOSED = (
    "When you can answer, reply with a final JSON object: "
    '{"final_answer": "..."}.'
)

_JSON_FINISH_TOOLS = (
    "When you are done, reply with a final JSON object: "
    '{"final_answer": "...", "grounding_iris": ["..."]}, where grounding_iris '
    "lists the IRIs of the cartridge entities you used (empty list if none)."
)

# The cartridge is the authority on naming. Models paraphrase retrieved names
# into common usage ("hydronium" for `aquahydrogen(1+)`) and re-render them with
# typographic dashes, which is the dominant source of wrong-but-plausible
# answers. Naming the exact field to copy matters: told only to "use the
# cartridge's wording", models quote a synonym ("pyruvic acid") instead of the
# preferred label ("2-oxopropanoic acid"), which is just as ungradeable.
_CARTRIDGE_CONTRACT = (
    "A domain knowledge cartridge is attached and is the authority for this "
    "task. Do not answer chemistry questions from memory alone: search the "
    "cartridge first, even when you think you already know the answer, because "
    "the expected answer uses the cartridge's own naming, which often differs "
    "from common usage. Start with semantic_search; call get_summary or "
    "get_manifest when you need to know what the cartridge covers, which "
    "properties exist, or which property holds a given representation (its "
    "'representations' list), and graph_query to follow a relation from one "
    "entity to another or to read a property the search hits do not show. "
    "Answer with the cartridge's own strings, copied character for "
    "character, in the same representation the question uses or asks for. To "
    "find out which representation that is, look at how the question names "
    "its input: search for that input and see whether the string it used "
    "matches the entity's 'label' or one of its 'synonyms', then answer with "
    "the same kind of string for the answer entity. If the question asks for "
    "a structure, answer with the 'smiles' value. If it asks about a "
    "property, such as the functional groups of a reaction class, give that "
    "property's values exactly as the cartridge writes them. An entity's "
    "'label' is often a short trivial name while its 'synonyms' hold the "
    "systematic IUPAC name, so these are not interchangeable: when the "
    "question used a systematic name, a bare 'label' is the wrong answer, and "
    "you should read the entity's synonym property with graph_query before "
    "replying. Do not paraphrase, abbreviate, or change hyphens, Greek "
    "letters, brackets, or capitalisation. You may add a short explanation "
    "after the exact string."
)

SYSTEM_DIRECT = (
    "You are a chemistry QA assistant. "
    + _CARTRIDGE_CONTRACT
    + " "
    + _JSON_FINISH_TOOLS
)

SYSTEM_COT = (
    "You are a chemistry QA assistant. Think step by step before acting. "
    + _CARTRIDGE_CONTRACT
    + " "
    + _JSON_FINISH_TOOLS
)

SYSTEM_DIRECT_CLOSED = (
    "You are a chemistry QA assistant. No tools are available; "
    "answer from your own knowledge. " + _JSON_FINISH_CLOSED
)

SYSTEM_COT_CLOSED = (
    "You are a chemistry QA assistant. Think step by step before acting. "
    "No tools are available; answer from your own knowledge. "
    + _JSON_FINISH_CLOSED
)

# flat_rag has only flat_search: no IRIs, no manifest, no graph.
_FLAT_CONTRACT = (
    "A flat text index of a domain corpus is attached. Use flat_search to "
    "retrieve passages before answering, and prefer the retrieved wording over "
    "your own phrasing when naming a compound or class."
)

SYSTEM_DIRECT_FLAT = (
    "You are a chemistry QA assistant. "
    + _FLAT_CONTRACT
    + " "
    + _JSON_FINISH_CLOSED
)

SYSTEM_COT_FLAT = (
    "You are a chemistry QA assistant. Think step by step before acting. "
    + _FLAT_CONTRACT
    + " "
    + _JSON_FINISH_CLOSED
)

POLICY_SYSTEM: dict[str, str] = {
    "direct": SYSTEM_DIRECT,
    "cot": SYSTEM_COT,
}


def system_prompt(policy: str, access_mode: str = "") -> str:
    """Mode-aware system prompt.

    closed_book must never be told to use tools; flat_rag has no IRIs to cite,
    so only the cartridge modes get the grounding slot and the verbatim-label
    contract.
    """
    cot = policy == "cot"
    if access_mode == "closed_book":
        return SYSTEM_COT_CLOSED if cot else SYSTEM_DIRECT_CLOSED
    if access_mode == "flat_rag":
        return SYSTEM_COT_FLAT if cot else SYSTEM_DIRECT_FLAT
    return SYSTEM_COT if cot else SYSTEM_DIRECT


@dataclass
class BackboneResponse:
    content: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    raw: Any = None
    native_tools_used: bool = True
    fallback_reason: str | None = None
    retry_count: int = 0
    latency_s: float = 0.0


class Backbone(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> BackboneResponse: ...


@lru_cache(maxsize=1)
def _openai_client():
    from openai import OpenAI

    settings = epfl_settings()
    if not settings["api_key"]:
        raise RuntimeError(
            "EPFL_API_KEY not set — export it or put it in chem-kg/.env"
        )
    return OpenAI(
        base_url=settings["base_url"],
        api_key=settings["api_key"],
        timeout=120.0,
    )


def git_commit_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def write_run_manifest(
    out_dir: str | Path,
    *,
    models: Sequence[str],
    temperature: float,
    max_tokens: int,
    policies: Sequence[str],
    reasoning_levels: Sequence[str],
    access_modes: Sequence[str] | None = None,
    metrics_version: int = 2,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write once-per-run manifest (no API key)."""
    settings = epfl_settings()
    host = urlparse(settings["base_url"]).hostname or settings["base_url"]
    modes = list(access_modes) if access_modes is not None else list(ACCESS_MODE_TOOLS)
    payload: dict[str, Any] = {
        "models": list(models),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "base_url_host": host,
        "metrics_version": metrics_version,
        "git_commit": git_commit_sha(),
        "utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policies": list(policies),
        "reasoning_levels": list(reasoning_levels),
        "reasoning_capable_models": sorted(REASONING_CAPABLE_MODELS),
        "access_mode_tools": {m: list(ACCESS_MODE_TOOLS[m]) for m in modes},
    }
    if extra:
        payload.update(extra)
    # Hard guard: never write secrets.
    blob = json.dumps(payload, indent=2) + "\n"
    assert "EPFL_API_KEY" not in blob
    assert settings["api_key"] not in blob if settings["api_key"] else True
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    out = path / "run_manifest.json"
    out.write_text(blob, encoding="utf-8")
    return out


class OpenAICompatBackbone:
    """OpenAI-compatible EPFL RCP client (any served model)."""

    def __init__(
        self,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2000,
        max_retries: int = 3,
        use_native_tools: bool = True,
        reasoning: str = "off",
        reasoning_effort: str = "medium",
    ) -> None:
        settings = epfl_settings()
        self.model = model or settings["model"]
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.prefer_native_tools = use_native_tools
        self.reasoning = reasoning if reasoning in ("off", "on") else "off"
        self.reasoning_effort = reasoning_effort
        self.fallback_count = 0

    def _reasoning_kwargs(self) -> dict[str, Any]:
        if self.reasoning != "on" or not model_supports_reasoning(self.model):
            return {}
        body = reasoning_extra_body(self.model, effort=self.reasoning_effort)
        return {"extra_body": body} if body else {}

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> BackboneResponse:
        client = _openai_client()
        use_native = bool(tools) and self.prefer_native_tools
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        kwargs.update(self._reasoning_kwargs())
        if use_native:
            kwargs["tools"] = list(tools)
            kwargs["tool_choice"] = "auto"

        last_err: Exception | None = None
        fallback_reason: str | None = None
        native_used = use_native
        retry_count = 0
        work_messages = list(messages)
        t0 = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                resp = client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message
                usage = getattr(resp, "usage", None)
                tool_calls: list[dict[str, Any]] = []
                for tc in msg.tool_calls or []:
                    name = getattr(getattr(tc, "function", None), "name", None)
                    if not _valid_tool_name(name):
                        continue
                    args_raw = tc.function.arguments or "{}"
                    try:
                        args = json.loads(args_raw)
                    except json.JSONDecodeError:
                        args = {"_raw": args_raw}
                    tool_calls.append(
                        {
                            "id": tc.id or f"call_{len(tool_calls)}",
                            "name": name,
                            "arguments": args,
                        }
                    )
                content = assistant_message_text(msg)
                if not tool_calls and content:
                    tool_calls = [
                        c
                        for c in _parse_json_tool_calls(content)
                        if _valid_tool_name(c.get("name"))
                    ]
                return BackboneResponse(
                    content=content,
                    tool_calls=tool_calls,
                    tokens_in=int(getattr(usage, "prompt_tokens", 0) or 0),
                    tokens_out=int(getattr(usage, "completion_tokens", 0) or 0),
                    raw=resp,
                    native_tools_used=native_used and "tools" in kwargs,
                    fallback_reason=fallback_reason,
                    retry_count=retry_count,
                    latency_s=time.perf_counter() - t0,
                )
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                err_text = str(exc).lower()
                # Per-task fallback: strip tools for this attempt only; next
                # complete() call still prefers native tools.
                if tools and use_native and "tool" in err_text and "tools" in kwargs:
                    fallback_reason = f"tool_api_error: {exc}"
                    self.fallback_count += 1
                    native_used = False
                    kwargs.pop("tools", None)
                    kwargs.pop("tool_choice", None)
                    work_messages = _strip_invalid_tool_messages(list(work_messages))
                    work_messages = _inject_tool_prompt(work_messages, tools)
                    kwargs["messages"] = work_messages
                if attempt >= self.max_retries:
                    break
                retry_count += 1
                time.sleep(1.5 * (2**attempt))
        raise RuntimeError(f"EPFL chat failed after retries: {last_err}") from last_err


# Deprecated alias — prefer OpenAICompatBackbone.
EpflMistralBackbone = OpenAICompatBackbone


class MockBackbone:
    """Scripted backbone for offline factorial wiring tests."""

    def __init__(
        self,
        script: Sequence[BackboneResponse] | Callable[[list[dict[str, Any]]], BackboneResponse],
    ) -> None:
        self._script = list(script) if not callable(script) else None
        self._fn = script if callable(script) else None
        self._i = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> BackboneResponse:
        del tools
        if self._fn is not None:
            return self._fn(messages)
        assert self._script is not None
        if self._i >= len(self._script):
            return BackboneResponse(
                content=json.dumps(
                    {"final_answer": "out of script", "grounding_iris": []}
                )
            )
        resp = self._script[self._i]
        self._i += 1
        return resp


def _strip_invalid_tool_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop assistant tool_calls with empty/invalid names (and orphan tool msgs)."""
    out: list[dict[str, Any]] = []
    valid_ids: set[str] = set()
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            kept = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                name = fn.get("name") if isinstance(fn, dict) else None
                if _valid_tool_name(name):
                    kept.append(tc)
                    if tc.get("id"):
                        valid_ids.add(str(tc["id"]))
            if kept:
                cleaned = dict(msg)
                cleaned["tool_calls"] = kept
                out.append(cleaned)
            elif msg.get("content"):
                out.append({"role": "assistant", "content": msg.get("content")})
            continue
        if role == "tool":
            tid = str(msg.get("tool_call_id") or "")
            if valid_ids and tid and tid not in valid_ids:
                continue
            out.append(msg)
            continue
        out.append(msg)
    return out


def _inject_tool_prompt(
    messages: list[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    names = [t["function"]["name"] for t in tools]
    hint = (
        "Available tools: "
        + ", ".join(names)
        + '. To call a tool reply ONLY with JSON: '
        '{"tool_calls":[{"name":"...","arguments":{...}}]}. '
        'To finish reply ONLY with JSON: '
        '{"final_answer":"..."}.'
    )
    out = list(messages)
    if out and out[0].get("role") == "system":
        out[0] = {
            "role": "system",
            "content": str(out[0].get("content") or "") + "\n" + hint,
        }
    else:
        out.insert(0, {"role": "system", "content": hint})
    return out


def _parse_json_tool_calls(content: str) -> list[dict[str, Any]]:
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < 0:
            return []
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return []
    calls = data.get("tool_calls") if isinstance(data, dict) else None
    if not isinstance(calls, list):
        return []
    out: list[dict[str, Any]] = []
    for i, c in enumerate(calls):
        if not isinstance(c, dict) or not _valid_tool_name(c.get("name")):
            continue
        out.append(
            {
                "id": c.get("id") or f"call_{i}",
                "name": c["name"],
                "arguments": c.get("arguments") or {},
            }
        )
    return out


_HARMONY_FINAL_RE = re.compile(
    r"<\|channel\|>final(?:<\|constrain\|>\w+)?<\|message\|>(.*?)(?:<\|end\|>|$)",
    re.DOTALL,
)


def _content_part_text(value: Any) -> str:
    """Flatten OpenAI-style content (str, list of parts, or dict) to text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        chunks: list[str] = []
        for part in value:
            chunks.append(_content_part_text(part))
        return "\n".join(c for c in chunks if c)
    if isinstance(value, dict):
        for key in ("text", "content", "output_text"):
            if key in value and value[key]:
                return _content_part_text(value[key])
        return ""
    return str(value)


def _attr(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, dict) and name in extra:
        return extra.get(name)
    return getattr(obj, name, None)


def harmony_final_channel(text: str) -> str | None:
    """Return the Harmony ``final`` channel body if present."""
    if not text or "<|channel|>final" not in text:
        return None
    m = _HARMONY_FINAL_RE.search(text)
    if not m:
        return None
    body = m.group(1).strip()
    return body or None


def assistant_message_text(msg: Any) -> str:
    """Extract visible assistant text from a chat-completions message.

    gpt-oss / Harmony servers often leave ``content`` empty and put the
    answer in ``reasoning_content``, ``reasoning``, or a ``final`` channel.
    """
    content = _content_part_text(_attr(msg, "content"))
    extras: list[str] = []
    for key in ("reasoning_content", "reasoning", "refusal"):
        val = _content_part_text(_attr(msg, key))
        if val and val != content:
            extras.append(val)
    blob = "\n".join(p for p in [content, *extras] if p)
    final = harmony_final_channel(blob)
    if final:
        return final
    return content.strip() or blob.strip()


def structured_final_answer(content: str | None) -> dict[str, Any] | None:
    """The final-answer object, or None if the model never emitted one.

    `parse_final_answer` falls back to raw text so a run always yields
    something, which means a model that narrates ("We need to answer...")
    instead of answering gets its scratchpad recorded as the answer. Callers
    that can re-prompt need to tell those two cases apart.
    """
    if not content:
        return None
    text = content.strip()
    channel = harmony_final_channel(text)
    if channel:
        text = channel
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "final_answer" in data:
            return data
    return None


def parse_final_answer(content: str | None) -> dict[str, Any] | None:
    if not content:
        return None
    text = content.strip()
    channel = harmony_final_channel(text)
    if channel:
        text = channel
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < 0:
            return {"final_answer": text, "grounding_iris": []}
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return {"final_answer": text, "grounding_iris": []}
    if isinstance(data, dict) and "final_answer" in data:
        return data
    return {"final_answer": text, "grounding_iris": []}
