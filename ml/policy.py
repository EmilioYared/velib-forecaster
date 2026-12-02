"""The rules that decide whether to retrain and whether a candidate may replace the champion.

The primary metric is MAE in bikes on the hold-out of the selected dataset version.
**Lower is better.** The thresholds below were fixed before any evaluation was run and
are changed only through a pull request.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

PRIMARY_METRIC = "mae"
LOWER_IS_BETTER = True

# Quality floor: the candidate must beat the "no change" forecast by at least this share.
MIN_GAIN_OVER_NAIVE = 0.05
# Minimum improvement: the candidate must beat the champion by at least this many bikes.
MIN_IMPROVEMENT = 0.05
# Retraining: the champion is retrained when its error grew by at least this many bikes.
MAX_DEGRADATION = 0.10


@dataclass(frozen=True)
class Decision:
    promote: bool
    reason: str
    candidate_mae: float
    naive_mae: float
    champion_mae: float | None
    floor: float
    passes_floor: bool
    improvement: float | None
    passes_improvement: bool | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check(value: float, name: str) -> None:
    if not (value == value and value >= 0 and value != float("inf")):
        raise ValueError(f"{name} must be a finite, non-negative number, got {value!r}")


def decide(candidate_mae: float, naive_mae: float, champion_mae: float | None) -> Decision:
    """Promote only if the candidate passes the quality floor and beats the champion clearly.

    `champion_mae` is None for the first release: there is nothing to beat, so the floor decides.
    All three errors must come from the same hold-out rows.
    """
    _check(candidate_mae, "candidate_mae")
    _check(naive_mae, "naive_mae")
    if champion_mae is not None:
        _check(champion_mae, "champion_mae")

    floor = naive_mae * (1 - MIN_GAIN_OVER_NAIVE)
    passes_floor = candidate_mae <= floor
    improvement = None if champion_mae is None else champion_mae - candidate_mae
    passes_improvement = None if improvement is None else improvement >= MIN_IMPROVEMENT

    if not passes_floor:
        promote = False
        reason = (
            f"rejected: quality floor not met, candidate MAE {candidate_mae:.3f} is above "
            f"{floor:.3f} (naive {naive_mae:.3f} minus {MIN_GAIN_OVER_NAIVE:.0%})"
        )
    elif champion_mae is None:
        promote = True
        reason = (
            f"promoted: first release, candidate MAE {candidate_mae:.3f} "
            f"meets the floor {floor:.3f}"
        )
    elif passes_improvement:
        promote = True
        reason = (
            f"promoted: candidate MAE {candidate_mae:.3f} beats champion {champion_mae:.3f} "
            f"by {improvement:.3f}, at least {MIN_IMPROVEMENT:.2f} required"
        )
    else:
        promote = False
        reason = (
            f"retained: candidate MAE {candidate_mae:.3f} against champion {champion_mae:.3f}, "
            f"improvement {improvement:.3f} is below the required {MIN_IMPROVEMENT:.2f}"
        )
    return Decision(
        promote=promote,
        reason=reason,
        candidate_mae=candidate_mae,
        naive_mae=naive_mae,
        champion_mae=champion_mae,
        floor=floor,
        passes_floor=passes_floor,
        improvement=improvement,
        passes_improvement=passes_improvement,
    )


def should_retrain(
    has_champion: bool,
    champion_dataset_version: str | None,
    dataset_version: str,
    champion_mae_now: float | None,
    champion_mae_at_approval: float | None,
) -> tuple[bool, str]:
    """Retrain for a first release, a dataset version the champion has not seen, or a clear drop."""
    if not has_champion:
        return True, "no champion yet: train the first release"
    if champion_dataset_version != dataset_version:
        return True, (
            f"new dataset version {dataset_version} "
            f"(champion was trained on {champion_dataset_version})"
        )
    if champion_mae_now is not None and champion_mae_at_approval is not None:
        degradation = champion_mae_now - champion_mae_at_approval
        if degradation >= MAX_DEGRADATION:
            return True, (
                f"champion degraded by {degradation:.3f} bikes, "
                f"at least {MAX_DEGRADATION:.2f} triggers retraining"
            )
    return False, f"champion was already trained on {dataset_version} and has not degraded"
