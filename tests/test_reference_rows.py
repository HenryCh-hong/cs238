"""Hand-computed checks of the constant-position reference utility (experiments/reference_rows.py)."""
from __future__ import annotations

import numpy as np

import pandas as pd
import pytest

from experiments.reference_rows import _excludes_zero, constant_position_utility, with_constant_policies
from src.utility import UtilityParams

R = np.array([0.01, -0.02, 0.03])  # r^2 = 0.0001, 0.0004, 0.0009
P1 = UtilityParams(lam=1.0, tau=1e-4)


def _close(got, want):
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-15)


def test_always_long_pays_entry_cost_on_first_date_only():
    # r - r^2 = 0.0099, -0.0204, 0.0291; minus tau |1 - 0| = 0.0001 on the first date
    _close(constant_position_utility(R, 1, P1), [0.0098, -0.0204, 0.0291])


def test_always_short_and_always_flat():
    # -r - r^2 = -0.0101, 0.0196, -0.0309; minus tau |-1 - 0| = 0.0001 on the first date
    _close(constant_position_utility(R, -1, P1), [-0.0102, 0.0196, -0.0309])
    # flat: no exposure and no trade
    np.testing.assert_array_equal(constant_position_utility(R, 0, P1), [0.0, 0.0, 0.0])


def test_lambda_scales_penalty_and_no_cost_when_already_in_position():
    p5 = UtilityParams(lam=5.0, tau=1e-4)
    # r - 5 r^2 = 0.0095, -0.0220, 0.0255; first date minus 0.0001 when starting flat
    _close(constant_position_utility(R, 1, p5), [0.0094, -0.0220, 0.0255])
    _close(constant_position_utility(R, 1, p5, q_prev0=1), [0.0095, -0.0220, 0.0255])


def _toy_log():
    dates = pd.date_range("2020-01-01", periods=3)
    rows = [{"date": d, "policy": pol, "realized_return": r, "net_utility": u}
            for pol, us in (("free_only", [0.001, 0.002, 0.003]), ("optimal_voi", [0.0, 0.001, 0.002]))
            for d, r, u in zip(dates, R, us)]
    return pd.DataFrame(rows)


def test_row_order_of_the_log_does_not_matter():
    log = _toy_log()
    a = with_constant_policies(log, P1)
    b = with_constant_policies(log.sample(frac=1.0, random_state=0), P1)
    key = ["policy", "date"]
    pd.testing.assert_frame_equal(a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True))
    long_ = a[a["policy"] == "always_long"].sort_values("date")["net_utility"].to_numpy()
    _close(long_, [0.0098, -0.0204, 0.0291])


def test_a_policy_missing_a_date_is_rejected():
    log = _toy_log().iloc[:-1]  # optimal_voi loses its last date
    with pytest.raises(ValueError):
        with_constant_policies(log, P1)


def test_excludes_zero_flag():
    assert _excludes_zero(-2.0, -0.1) and _excludes_zero(0.1, 2.0)
    assert not _excludes_zero(-1.0, 1.0) and not _excludes_zero(-1.0, 0.0) and not _excludes_zero(0.0, 1.0)
