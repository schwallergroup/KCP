"""Single source of truth for the benchmark matrix and its file layout."""

from __future__ import annotations

from dataclasses import dataclass

from kcp.paths import CARTRIDGES_ROOT, RESULTS_ROOT, TASKS_ROOT


@dataclass(frozen=True)
class Model:
    short: str
    id: str
    reasoning: bool  # sent the provider's reasoning-enable flag
    size: str  # parameter count shown on figure axes


MODELS: dict[str, Model] = {
    m.short: m
    for m in (
        Model("deepseek", "deepseek-ai/DeepSeek-V4-Flash-0731", True, "304B"),
        Model("oss", "openai/gpt-oss-120b", True, "120B"),
        Model("qwen", "Qwen/Qwen3.6-35B-A3B", True, "35B-A3B"),
        Model("glm", "zai-org/GLM-5.2", True, "753B"),
        Model("mistral", "mistralai/Mistral-Small-3.2-24B-Instruct-2506", False, "24B"),
        Model("apertus", "swiss-ai/Apertus-v1.5-70B", False, "70B"),
    )
}
MODEL_ORDER: tuple[str, ...] = tuple(MODELS)

ARMS = ("one_shot", "rag", "cartridge")
BENCHMARKS = ("acidbase", "rxclass", "rxclass_2hop", "rxclass_3hop")

# Run index -> sampling temperature: one greedy run plus two stochastic replicates.
RUN_TEMPS = {0: 0.0, 1: 0.1, 2: 0.1}

MAX_TOKENS = 4000  # headroom for reasoning traces before the final answer
MAX_STEPS = 8  # tool-loop budget for the cartridge arm
RAG_K = 5  # BM25 documents stuffed into the RAG prompt
CARTRIDGE_ACCESS_MODE = "cartridge_reason"

# Acid-base suites: (question form, answer form).
ACIDBASE_SUITES = {
    "acidbase_ii": ("name", "name"),
    "acidbase_si": ("smiles", "name"),
    "acidbase_is": ("name", "smiles"),
    "acidbase_ss": ("smiles", "smiles"),
}

NAME_EQUIVALENCES = TASKS_ROOT / "acidbase" / "name_equivalences.json"
RAW_ROOT = RESULTS_ROOT / "raw"
FRONTIER_ROOT = RESULTS_ROOT / "frontier"
FIGURES_ROOT = RESULTS_ROOT / "figures"


def cartridge_for(benchmark: str):
    """Cartridge directory backing a benchmark."""
    return CARTRIDGES_ROOT / ("chebi-acidbase" if benchmark == "acidbase" else "rxclass-core")
