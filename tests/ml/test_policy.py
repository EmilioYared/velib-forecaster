"""The promotion and retraining rules, with candidates that pass and candidates that fail."""

from __future__ import annotations

import math

import pytest

from ml.policy import (
    LOWER_IS_BETTER,
    MAX_DEGRADATION,
    MIN_GAIN_OVER_NAIVE,
    MIN_IMPROVEMENT,
    decide,
    should_retrain,
)

NAIVE = 2.0
FLOOR = NAIVE * (1 - MIN_GAIN_OVER_NAIVE)  # 1.9


def test_thresholds_are_the_documented_ones():
    assert LOWER_IS_BETTER is True
    assert MIN_GAIN_OVER_NAIVE == 0.05
    assert MIN_IMPROVEMENT == 0.05
    assert MAX_DEGRADATION == 0.10


class TestFirstRelease:
    def test_candidate_meeting_the_floor_becomes_champion(self):
        decision = decide(candidate_mae=1.85, naive_mae=NAIVE, champion_mae=None)

        assert decision.promote is True
        assert decision.reason.startswith("promoted: first release")
        assert decision.passes_improvement is None

    def test_candidate_below_the_floor_is_rejected(self):
        decision = decide(candidate_mae=1.95, naive_mae=NAIVE, champion_mae=None)

        assert decision.promote is False
        assert "quality floor not met" in decision.reason

    def test_candidate_worse_than_naive_is_rejected(self):
        assert decide(2.4, NAIVE, None).promote is False

    def test_exactly_on_the_floor_passes(self):
        assert decide(FLOOR, NAIVE, None).promote is True

    def test_just_above_the_floor_fails(self):
        assert decide(FLOOR + 0.001, NAIVE, None).promote is False


class TestAgainstAChampion:
    def test_clear_improvement_is_promoted(self):
        decision = decide(candidate_mae=1.70, naive_mae=NAIVE, champion_mae=1.85)

        assert decision.promote is True
        assert decision.improvement == pytest.approx(0.15)
        assert "beats champion" in decision.reason

    def test_small_improvement_keeps_the_champion(self):
        decision = decide(candidate_mae=1.82, naive_mae=NAIVE, champion_mae=1.85)

        assert decision.promote is False
        assert decision.passes_floor is True
        assert decision.passes_improvement is False
        assert decision.reason.startswith("retained")

    def test_equal_candidate_keeps_the_champion(self):
        assert decide(1.85, NAIVE, 1.85).promote is False

    def test_worse_candidate_keeps_the_champion(self):
        decision = decide(candidate_mae=1.88, naive_mae=NAIVE, champion_mae=1.80)

        assert decision.promote is False
        assert decision.improvement == pytest.approx(-0.08)

    def test_improvement_exactly_at_the_minimum_is_promoted(self):
        assert decide(1.75, NAIVE, 1.75 + MIN_IMPROVEMENT).promote is True

    def test_improvement_just_under_the_minimum_is_not(self):
        assert decide(1.75, NAIVE, 1.75 + MIN_IMPROVEMENT - 0.001).promote is False

    def test_floor_is_checked_before_the_champion(self):
        """Beating a bad champion is not enough: the candidate must still pass the floor."""
        decision = decide(candidate_mae=1.95, naive_mae=NAIVE, champion_mae=2.30)

        assert decision.promote is False
        assert decision.passes_improvement is True
        assert "quality floor not met" in decision.reason

    def test_decision_serialises_for_the_run_log(self):
        payload = decide(1.70, NAIVE, 1.85).to_dict()

        assert payload["promote"] is True
        assert set(payload) >= {"reason", "candidate_mae", "naive_mae", "champion_mae", "floor"}


@pytest.mark.parametrize(
    ("candidate", "naive", "champion"),
    [
        (-1.0, 2.0, None),
        (1.0, -2.0, None),
        (1.0, 2.0, -0.5),
        (math.nan, 2.0, None),
        (1.0, math.inf, None),
    ],
)
def test_invalid_metrics_are_refused(candidate, naive, champion):
    with pytest.raises(ValueError, match="finite, non-negative"):
        decide(candidate, naive, champion)


class TestRetrainingRule:
    def test_first_release_trains(self):
        retrain, reason = should_retrain(False, None, "v1", None, None)

        assert retrain is True
        assert "no champion yet" in reason

    def test_new_dataset_version_trains(self):
        retrain, reason = should_retrain(True, "v1", "v2", 2.0, 1.87)

        assert retrain is True
        assert "new dataset version v2" in reason

    def test_same_version_without_degradation_does_not_train(self):
        retrain, reason = should_retrain(True, "v2", "v2", 1.88, 1.87)

        assert retrain is False
        assert "has not degraded" in reason

    def test_same_version_with_degradation_trains(self):
        retrain, reason = should_retrain(True, "v2", "v2", 1.87 + MAX_DEGRADATION, 1.87)

        assert retrain is True
        assert "degraded" in reason

    def test_degradation_just_under_the_limit_does_not_train(self):
        assert should_retrain(True, "v2", "v2", 1.87 + MAX_DEGRADATION - 0.001, 1.87)[0] is False

    def test_unknown_approval_score_does_not_trigger_on_its_own(self):
        assert should_retrain(True, "v2", "v2", 2.5, None)[0] is False
