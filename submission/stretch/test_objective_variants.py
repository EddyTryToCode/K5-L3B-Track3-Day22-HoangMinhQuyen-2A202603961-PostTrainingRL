"""Unit tests with hand-calculated examples for Bonus S4 objective variants."""

import pytest

from rlvr.objectives import aggregate_loss
from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    gspo_sequence_loss,
)


def test_dr_grpo_advantages_no_std_scaling():
    adv, zero_frac = dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], G=4)
    assert adv == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert zero_frac == 0.0


def test_dr_grpo_vs_grpo_vs_dapo_aggregation():
    per_token = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(per_token, mask, max_len=4) == pytest.approx(0.25)


def test_gspo_sequence_level_ratio_and_clip():
    # Geometric mean of [1.0, 1.44] = 1.2 -> unclipped = clipped = 1.2 -> loss = -1.2
    assert gspo_sequence_loss([1.0, 1.44], [1, 1], adv=1.0, eps_low=0.2, eps_high=0.2) == pytest.approx(-1.2)
    # Geometric mean of [1.0, 1.69] = 1.3 -> clipped at 1.2 (symmetric) vs 1.28 (Clip-Higher)
    assert gspo_sequence_loss([1.0, 1.69], [1, 1], adv=1.0, eps_low=0.2, eps_high=0.2) == pytest.approx(-1.2)
    assert gspo_sequence_loss([1.0, 1.69], [1, 1], adv=1.0, eps_low=0.2, eps_high=0.28) == pytest.approx(-1.28)
    # Masked-out token (ratio=100.0) does not affect sequence ratio
    assert gspo_sequence_loss([1.0, 1.44, 100.0], [1, 1, 0], adv=1.0) == pytest.approx(-1.2)
    # All masked -> 0.0
    assert gspo_sequence_loss([1.0], [0], adv=1.0) == 0.0
