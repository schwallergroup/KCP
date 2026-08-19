"""Evaluation harness: CQ regression, transcript replay, live factorial."""

from kcp.eval.harness import run_cq_regression, run_replay, summarize_cq_results
from kcp.eval.report import RunSink, new_figures_run_dir

__all__ = [
    "run_cq_regression",
    "run_replay",
    "summarize_cq_results",
    "RunSink",
    "new_figures_run_dir",
]
