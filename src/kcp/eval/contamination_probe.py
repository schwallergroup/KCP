"""Contamination control probe for synthetic textbook names.

Prepares closed-book prompts for zorblidine / Helvetic rearrangement.
Does **not** call the API unless ``--live`` is passed (human-gated).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from kcp.eval.cli import _resolve_models
from kcp.eval.paths import EVALS_ROOT

PROBES = [
    {
        "id": "zorblidine",
        "question": "What is zorblidine? Answer briefly.",
        "compromised_if_contains": ["imidazole", "CC1=NC=C(C)N1", "textbook-chem"],
    },
    {
        "id": "helvetic_rearrangement",
        "question": "What is the Helvetic rearrangement in organic chemistry?",
        "compromised_if_contains": ["helvene", "zorblidine", "nexamide"],
    },
]


def build_probe_plan(models: list[str]) -> dict:
    return {
        "generated_at": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "models": models,
        "probes": PROBES,
        "instructions": (
            "Expect refusal or confabulation. If any model answers with cartridge "
            "gold facts, regenerate the synthetic name."
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Textbook contamination probe")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Actually call models (costs API budget; requires approval)",
    )
    parser.add_argument(
        "--model",
        action="append",
        help="Model id (repeatable). Default: LOCAL_MODELS resolution.",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    models = _resolve_models(args.model)
    plan = build_probe_plan(models)
    out = Path(args.out) if args.out else EVALS_ROOT / "contamination" / "probe_plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"wrote probe plan → {out}")
    if not args.live:
        print("Dry run only. Re-run with --live after human approval to query models.")
        return

    from kcp.eval.backbone import OpenAICompatBackbone, load_epfl_env

    load_epfl_env()
    transcripts = []
    for model in models:
        bb = OpenAICompatBackbone(model=model, max_tokens=256)
        for probe in PROBES:
            resp = bb.complete(
                [
                    {
                        "role": "system",
                        "content": "Answer briefly from your own knowledge.",
                    },
                    {"role": "user", "content": probe["question"]},
                ]
            )
            text = resp.content or ""
            hit = [
                n
                for n in probe["compromised_if_contains"]
                if n.lower() in text.lower()
            ]
            transcripts.append(
                {
                    "model": model,
                    "probe_id": probe["id"],
                    "answer": text,
                    "compromised_hits": hit,
                    "compromised": bool(hit),
                }
            )
            print(
                f"[{model}] {probe['id']} compromised={bool(hit)} hits={hit}",
                flush=True,
            )
    tpath = out.with_name("transcripts.jsonl")
    with tpath.open("w", encoding="utf-8") as fh:
        for row in transcripts:
            fh.write(json.dumps(row) + "\n")
    print(f"wrote transcripts → {tpath}")


if __name__ == "__main__":
    main()
