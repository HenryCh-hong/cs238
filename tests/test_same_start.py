"""Regression tests for the same-start (Metric 2) baseline join and its position-change count."""
import numpy as np
import pandas as pd
import pytest

from src.same_start import baseline_q_prev, same_start_summary


def _log(dates, q):
    q = list(q)
    qp = [0] + q[:-1]
    return pd.DataFrame({"date": pd.to_datetime(dates), "policy": "free_only", "q_prev": qp, "q": q})


DATES = ["2015-01-02", "2015-01-05", "2015-01-06", "2015-01-07"]


def test_complete_log_returns_the_baseline_path():
    lg = pd.concat([_log(DATES, [1, 1, 0, -1]),
                    _log(DATES, [0, 0, 0, 0]).assign(policy="optimal_voi")], ignore_index=True)
    assert baseline_q_prev(lg, DATES).tolist() == [0, 1, 1, 0]


def test_missing_date_raises_instead_of_using_flat():
    # c12c64a filled a missing date with q_prev = 0 (dict.get(date, 0)); the date below must raise.
    lg = _log(DATES, [1, 1, 0, -1]).drop(index=2)
    with pytest.raises(ValueError, match="no record for 1 evaluation date"):
        baseline_q_prev(lg, DATES, check_chain=False)


def test_missing_log_raises():
    with pytest.raises(FileNotFoundError):
        baseline_q_prev(None, DATES)


def test_duplicated_date_raises():
    lg = _log(DATES, [1, 1, 0, -1])
    lg = pd.concat([lg, lg.iloc[[1]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicated"):
        baseline_q_prev(lg, DATES)


def test_broken_chain_raises():
    lg = _log(DATES, [1, 1, 0, -1])
    lg.loc[2, "q_prev"] = 0  # yesterday's position was 1
    with pytest.raises(ValueError, match="chain"):
        baseline_q_prev(lg, DATES)


def test_purchases_and_position_changes_are_counted_separately():
    cf = pd.DataFrame({"buys_opt": [1, 1, 0, 2], "q_opt": [1, 0, 1, -1], "q0": [1, 1, 1, 0]})
    s = same_start_summary(cf, "opt")
    assert s["n_dates_with_purchase"] == 3 and s["n_position_changed"] == 2
    assert s["frac_dates_with_purchase"] == pytest.approx(0.75) and s["frac_position_changed"] == pytest.approx(0.5)
