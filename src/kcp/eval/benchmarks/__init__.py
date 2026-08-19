"""External benchmark adapter framework (B-E1)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from kcp.eval.paths import EVALS_ROOT


class BenchmarkMissingError(FileNotFoundError):
    """Raised when a real dataset path is absent."""


class ExternalBenchmark(Protocol):
    id: str
    scoring: str  # e.g. "choice_equals" | "numeric_equals"

    def load(self, limit: int | None = None, seed: int = 0) -> list[dict[str, Any]]:
        ...


@dataclass
class FixtureMCQBenchmark:
    """Tiny committed fixture used for default-tier tests."""

    id: str = "fixture-mcq"
    scoring: str = "choice_equals"
    path: Path = EVALS_ROOT / "benchmarks" / "fixture_mcq.jsonl"

    def load(self, limit: int | None = None, seed: int = 0) -> list[dict[str, Any]]:
        import json
        import random

        if not self.path.is_file():
            raise BenchmarkMissingError(
                f"benchmark dataset missing at expected path: {self.path}"
            )
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if text and not text.startswith("#"):
                rows.append(json.loads(text))
        rng = random.Random(seed)
        order = list(range(len(rows)))
        rng.shuffle(order)
        picked = [rows[i] for i in order]
        if limit is not None:
            picked = picked[:limit]
        return picked


_REGISTRY: dict[str, Callable[[], ExternalBenchmark]] = {
    "fixture-mcq": FixtureMCQBenchmark,
}


def register_benchmark(name: str, factory: Callable[[], ExternalBenchmark]) -> None:
    _REGISTRY[name] = factory


def list_benchmarks() -> list[str]:
    return sorted(_REGISTRY)


def get_benchmark(name: str) -> ExternalBenchmark:
    if name not in _REGISTRY:
        valid = ", ".join(list_benchmarks()) or "(none)"
        raise KeyError(f"unknown benchmark {name!r}; valid ids: {valid}")
    return _REGISTRY[name]()


def load_benchmark_tasks(
    name: str,
    *,
    limit: int | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    bench = get_benchmark(name)
    return bench.load(limit=limit, seed=seed)
