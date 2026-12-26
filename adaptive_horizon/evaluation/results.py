"""Loading and selecting from saved cross-validation / budget result files."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvalScope:
    mode: str
    eval_T: int | None = None


def load_payload(path: Path):
    """Load a saved result file."""
    return json.loads(Path(path).read_text())


def summary_for_eval_T(summaries, eval_T: int):
    for summary in summaries:
        if int(summary["eval_T"]) == eval_T:
            return summary
    available = ", ".join(str(summary["eval_T"]) for summary in summaries)
    raise ValueError(f"Validation horizon T={eval_T} not found. Available: {available}")


def scope_summary(summary, eval_scope: EvalScope):
    """The stats dict (mean/median/CI) of a model summary for the eval scope."""
    if eval_scope.mode == "overall":
        return summary["overall"]
    if eval_scope.eval_T is None:
        raise ValueError("Single-horizon scope requires an evaluation horizon")
    return summary_for_eval_T(summary["by_eval_T"], eval_scope.eval_T)


def metric_for_scope(summary, metric: str, eval_scope: EvalScope):
    return float(scope_summary(summary, eval_scope)[metric])


def select_fixed_result(summary, metric: str, eval_scope: EvalScope):
    """The fixed-horizon summary with the lowest metric for the eval scope."""
    return min(
        summary["fixed"],
        key=lambda item: metric_for_scope(item, metric, eval_scope),
    )
