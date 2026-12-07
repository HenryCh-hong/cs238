"""Hand-computed checks of the pure helpers behind the report tables (experiments/report_tables.py).

No test here reads a result file: the logs are not in the repository.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
import pytest

from experiments.reference_rows import BLOCKS, SEEDS
from experiments.report_tables import (ALPHA, BLOCK, CORRELATIONS, KEY_NAME, N_BOOT, PAPER_NAME, SEED_LABEL, TAB1_ROWS,
                                       Sheet, _by_policy, belief_chain, block_starts, check_saved_sweep, correlation,
                                       correlation_se_iid, correlation_sweep, days_differing, fmt_int, fmt_interval,
                                       fmt_num, lambda_words, long_entry_threshold, long_keep_threshold, mean_se_iid,
                                       mean_sweep, partial_correlation, period_stats, require, require_close,
                                       resampled_sums, same_bootstrap_defaults, same_start_arm, sample_sd, sd_se_iid,
                                       tab1_tex, tab2_tex, tab3_tex)
from src.backtest import BELIEF_COLS
from src.belief_model import GaussianJointModel
from src.evaluation import _block_indices, block_bootstrap, mean_ci, paired_differences
from src.utility import UtilityParams

# Four days. Z, X0 and W are orthogonal to each other and each sums to zero.
Z = np.array([-1.0, -1.0, 1.0, 1.0])
X0 = np.array([-1.0, 1.0, -1.0, 1.0])
W = np.array([1.0, -1.0, -1.0, 1.0])


# ---------------------------------------------------------------------- number formatting
def test_negative_numbers_are_in_math_mode_with_two_decimals():
    assert fmt_num(-3.3572) == "$-3.36$"
    assert fmt_num(0.6192) == "$0.62$"
    assert fmt_num(4.0) == "$4.00$"


def test_signed_numbers_show_a_plus_and_other_decimals_work():
    assert fmt_num(0.838, signed=True) == "$+0.84$"
    assert fmt_num(-0.043139, 3, signed=True) == "$-0.043$"
    assert fmt_num(0.0304, 3, signed=True) == "$+0.030$"
    assert fmt_num(128.069, 1) == "$128.1$"


def test_a_value_that_rounds_to_zero_has_no_sign():
    assert fmt_num(-0.004) == "$0.00$"
    assert fmt_num(-0.004, signed=True) == "$0.00$"
    assert fmt_num(0.0, signed=True) == "$0.00$"
    assert fmt_num(-0.006) == "$-0.01$"


def test_whole_numbers_get_a_thousands_comma():
    assert fmt_int(4010) == "$4{,}010$"
    assert fmt_int(100) == "$100$"
    assert fmt_int(0) == "$0$"
    assert fmt_int(np.int64(2984)) == "$2{,}984$"
    with pytest.raises(ValueError):
        fmt_int(2.5)


def test_interval_end_points_are_signed():
    assert fmt_interval(-5.95396, -0.98463) == "[$-5.95$, $-0.98$]"
    assert fmt_interval(-1.52521, 0.67484) == "[$-1.53$, $+0.67$]"
    assert fmt_interval(0.25, 1.0, 1) == "[$+0.2$, $+1.0$]"
    with pytest.raises(ValueError):
        fmt_interval(1.0, -1.0)


def test_an_interval_end_just_below_zero_prints_as_zero_at_one_decimal():
    # With two decimals this interval reads as if it excluded zero by a hair; with one it ends at zero, unsigned.
    assert fmt_interval(-2.749, -0.005) == "[$-2.75$, $-0.01$]"
    assert fmt_interval(-2.749, -0.005, 1) == "[$-2.7$, $0.0$]"
    assert fmt_interval(-0.04, 0.04, 1) == "[$0.0$, $0.0$]"


# ---------------------------------------------------------------------- settings read from the code
def test_bootstrap_defaults_are_read_from_the_function_and_must_agree():
    def reference(data, stat, block=21, n_boot=2000, seed=0, alpha=0.05): ...
    def same(log, baseline="free_only", block=21, n_boot=2000, seed=0): ...
    def fewer_resamples(log, block=21, n_boot=500): ...
    def shorter_blocks(log, block=5, n_boot=2000): ...

    assert same_bootstrap_defaults(reference, same) == {"block": 21, "n_boot": 2000, "seed": 0, "alpha": 0.05}
    with pytest.raises(RuntimeError):
        same_bootstrap_defaults(reference, same, fewer_resamples)
    with pytest.raises(RuntimeError):
        same_bootstrap_defaults(reference, shorter_blocks)
    # the constants of the script are the defaults of the bootstrap that made the published tables
    got = same_bootstrap_defaults(block_bootstrap, paired_differences)
    assert (got["block"], got["n_boot"], got["alpha"]) == (BLOCK, N_BOOT, ALPHA)


def test_lambda_words_name_the_smallest_and_the_largest_lambda():
    want = {1.0: "less risk-averse", 5.0: "more risk-averse"}
    assert lambda_words([1.0, 5.0]) == want
    assert lambda_words([5, 1]) == want
    assert lambda_words([1, 3, 5]) == want  # a lambda in between gets no word
    assert lambda_words([1.0]) == {} and lambda_words([2.0, 2.0]) == {} and lambda_words([]) == {}


# ---------------------------------------------------------------------- partial correlation
def test_partial_correlation_hand_computed():
    # x = X0 and y = Z + X0 + W. Plain correlations: r_xy = 4 / sqrt(4 * 12) = 1/sqrt(3), r_yz = 1/sqrt(3), r_xz = 0,
    # so the partial correlation is (1/sqrt(3)) / sqrt(1 - 1/3) = 1/sqrt(2).
    # Same thing by residuals: after removing Z, x leaves X0 and y leaves X0 + W; their correlation is 4 / (2 sqrt(8)).
    y = Z + X0 + W
    assert partial_correlation(X0, y, Z) == pytest.approx(1 / math.sqrt(2), abs=1e-12)
    assert partial_correlation(-X0, y, Z) == pytest.approx(-1 / math.sqrt(2), abs=1e-12)
    assert partial_correlation(y, X0, Z) == pytest.approx(1 / math.sqrt(2), abs=1e-12)  # symmetric in x and y


def test_partial_correlation_ignores_the_part_of_x_explained_by_z():
    # x = Z + 2 X0 = [-3, 1, -1, 3]: r_xz = 1/sqrt(5), r_xy = 12 / sqrt(20 * 12) = sqrt(3/5), r_yz = 1/sqrt(3);
    # (sqrt(3/5) - 1/sqrt(15)) / sqrt((4/5)(2/3)) = 1/sqrt(2), the same as for x = X0.
    y = Z + X0 + W
    assert partial_correlation(Z + 2 * X0, y, Z) == pytest.approx(1 / math.sqrt(2), abs=1e-12)


def test_partial_correlation_can_be_zero_when_the_plain_correlation_is_not():
    # x = Z + X0 and y = Z + W share only Z: plain correlation 4 / (sqrt(8) sqrt(8)) = 0.5, partial correlation 0.
    x, y = Z + X0, Z + W
    assert np.corrcoef(x, y)[0, 1] == pytest.approx(0.5, abs=1e-12)
    assert correlation(x, y) == pytest.approx(0.5, abs=1e-12)
    assert partial_correlation(x, y, Z) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------- standard errors for independent days
def test_independent_days_standard_error():
    # sqrt((1 - 0.36) / 16) = 0.2, with 18 days and nothing held fixed, or 19 days and one variable held fixed
    assert correlation_se_iid(0.6, 18) == pytest.approx(0.2, abs=1e-15)
    assert correlation_se_iid(-0.6, 19, n_given=1) == pytest.approx(0.2, abs=1e-15)
    with pytest.raises(ValueError):
        correlation_se_iid(0.5, 3, n_given=1)


def test_independent_days_standard_errors_of_a_mean_and_of_a_standard_deviation():
    x = np.array([-2.0, 0.0, 0.0, 2.0])
    # mean 0, sum of squares 8: sd = sqrt(8 / 3); standard error of the mean = sqrt(8 / 3) / sqrt(4) = sqrt(2 / 3)
    assert sample_sd(x) == pytest.approx(math.sqrt(8 / 3), abs=1e-15)
    assert mean_se_iid(x) == pytest.approx(math.sqrt(2 / 3), abs=1e-15)
    # central moments m2 = 8 / 4 = 2 and m4 = 32 / 4 = 8: sqrt((8 - 2^2) / (4 * 4 * 2)) = sqrt(1 / 8)
    assert sd_se_iid(x) == pytest.approx(math.sqrt(1 / 8), abs=1e-15)
    # a shift changes neither; a factor of -3 multiplies both by 3
    assert mean_se_iid(5.0 - 3.0 * x) == pytest.approx(3 * math.sqrt(2 / 3), abs=1e-14)
    assert sd_se_iid(5.0 - 3.0 * x) == pytest.approx(3 * math.sqrt(1 / 8), abs=1e-14)
    # when every day is equally far from the mean the sd is known exactly: m4 = m2^2
    assert sd_se_iid([-1.0, 1.0, -1.0, 1.0]) == pytest.approx(0.0, abs=1e-15)
    for bad in ([1.0], [3.0, 3.0, 3.0]):
        with pytest.raises(ValueError):
            sd_se_iid(bad)
    with pytest.raises(ValueError):
        mean_se_iid([1.0])


# ---------------------------------------------------------------------- position threshold
def test_long_entry_threshold_hand_computed():
    # lam = 1, tau = 0.01, var = 0.08: m - (0.08 + m^2) - 0.01 = 0 at m = 0.1 (0.1 - 0.09 - 0.01 = 0)
    assert long_entry_threshold(0.08, UtilityParams(lam=1.0, tau=0.01)) == pytest.approx(0.1, abs=1e-12)
    # lam = 5, tau = 0.003, var = 0.003: m - 5 (0.003 + m^2) - 0.003 = 0 at m = 0.02 (0.02 - 0.017 - 0.003 = 0)
    assert long_entry_threshold(0.003, UtilityParams(lam=5.0, tau=0.003)) == pytest.approx(0.02, abs=1e-12)


def test_long_entry_threshold_matches_the_closed_form_and_rises_with_lambda():
    var, tau = 1.6e-4, 1e-4
    for lam in (1.0, 5.0):
        closed = (1 - math.sqrt(1 - 4 * lam * (lam * var + tau))) / (2 * lam)
        assert long_entry_threshold(var, UtilityParams(lam=lam, tau=tau)) == pytest.approx(closed, rel=1e-10)
    assert long_entry_threshold(var, UtilityParams(5.0, tau)) > long_entry_threshold(var, UtilityParams(1.0, tau))


def test_long_entry_threshold_fails_when_long_never_pays():
    # at its best point m = 1/2 the long position is worth 0.5 - (0.3 + 0.25) < 0
    with pytest.raises(ValueError):
        long_entry_threshold(0.3, UtilityParams(lam=1.0, tau=0.0))


def test_long_keep_threshold_hand_computed():
    # lam = 1, tau = 0.01, var = 0.1: m - (0.1 + m^2) + 0.01 = 0 at m = 0.1 (0.1 - 0.11 + 0.01 = 0)
    assert long_keep_threshold(0.1, UtilityParams(lam=1.0, tau=0.01)) == pytest.approx(0.1, abs=1e-12)
    # the threshold can be negative: lam = 5, tau = 0.011, var = 0.0001: m - 5 (0.0001 + m^2) + 0.011 = 0 at m = -0.01
    # (-0.01 - 5 x 0.0002 + 0.011 = 0); the other root, 0.21, is above the top of the parabola (0.1)
    assert long_keep_threshold(0.0001, UtilityParams(lam=5.0, tau=0.011)) == pytest.approx(-0.01, abs=1e-12)


def test_long_keep_threshold_matches_the_closed_form_and_lies_two_trading_costs_below_entry():
    var, tau = 1.6e-4, 1e-4
    for lam in (1.0, 5.0):
        params = UtilityParams(lam=lam, tau=tau)
        closed = (1 - math.sqrt(1 - 4 * lam * (lam * var - tau))) / (2 * lam)
        keep, entry = long_keep_threshold(var, params), long_entry_threshold(var, params)
        assert keep == pytest.approx(closed, rel=1e-10)
        assert keep < entry
        assert entry - keep == pytest.approx(2 * tau, rel=0.01)  # to first order in m
    # without a trading cost there is one threshold, not two
    free = UtilityParams(lam=1.0, tau=0.0)
    assert long_keep_threshold(var, free) == pytest.approx(long_entry_threshold(var, free), abs=1e-15)


def test_long_keep_threshold_fails_when_long_never_pays():
    with pytest.raises(ValueError):
        long_keep_threshold(0.3, UtilityParams(lam=1.0, tau=0.0))


# ---------------------------------------------------------------------- the exact arm of the same-start comparison
def _toy_counterfactuals() -> pd.DataFrame:
    """Four days with lam = 1, tau = 0.01 and prices 0.001 (A), 0.002 (B); u(q) = q r - q^2 r^2 - 0.01 |q - q_prev|.

    day 1  nothing bought, stays at q0 = 1: gain 0
    day 2  starts long, r = 0.1, buys A and goes flat: u(0) - u(1) = -0.01 - 0.09 = -0.1, less 0.001
    day 3  starts flat, r = -0.2, buys B and goes short: u(-1) - u(1) = 0.15 - (-0.25) = 0.4, less 0.002
    day 4  starts short, r = 0.05, buys both and goes long: u(1) - u(0) = 0.0275 - (-0.01) = 0.0375, less 0.003
    """
    return pd.DataFrame({"q_prev": [0, 1, 0, -1], "realized_return": [0.1, 0.1, -0.2, 0.05], "buys_opt": [0, 1, 1, 2],
                         "q0": [1, 1, 1, 0], "q_A": [1, 0, 1, 0], "q_B": [1, 1, -1, 0], "q_AB": [1, 0, -1, 1],
                         "real_full_opt": [0.0, -0.101, 0.398, 0.0345]})


def test_same_start_arm_recovers_position_gain_and_prices_hand_computed():
    arm = same_start_arm(_toy_counterfactuals(), UtilityParams(lam=1.0, tau=0.01), 0.001, 0.002)
    assert arm["q"].tolist() == [1, 0, -1, 1]
    np.testing.assert_allclose(arm["before_prices"], [0.0, -0.1, 0.4, 0.0375], atol=1e-15)
    np.testing.assert_allclose(arm["paid"], [0.0, 0.001, 0.002, 0.003], atol=1e-15)
    # the gain before prices is exactly zero where the position is the one never buy takes
    assert arm["before_prices"][0] == 0.0


def test_same_start_arm_takes_the_common_position_when_both_forecasts_fit():
    cf = _toy_counterfactuals().iloc[[1]].assign(q_B=0)  # with equal prices A and B give the same gain and position
    arm = same_start_arm(cf, UtilityParams(lam=1.0, tau=0.01), 0.001, 0.001)
    assert arm["q"].tolist() == [0] and arm["paid"].tolist() == [0.001]


@pytest.mark.parametrize("change", [
    {"real_full_opt": [0.0, -0.101 + 1e-6, 0.398, 0.0345]},  # one purchase that neither forecast reproduces
    {"real_full_opt": [1e-6, -0.101, 0.398, 0.0345]},        # a gain on a day without a purchase
    {"real_full_opt": [0.0, -0.101, 0.398, 0.0345 + 1e-6]},  # two purchases that do not add up
    {"buys_opt": [0, 1, 1, 3]},                               # an impossible number of purchases
])
def test_same_start_arm_refuses_a_day_it_cannot_reproduce(change):
    with pytest.raises(ValueError):
        same_start_arm(_toy_counterfactuals().assign(**change), UtilityParams(lam=1.0, tau=0.01), 0.001, 0.002)


def test_same_start_arm_refuses_an_ambiguous_day():
    # r = 0 and equal prices: long and short are worth the same (-tau), so one purchase fits A and B with different positions
    cf = pd.DataFrame({"q_prev": [0], "realized_return": [0.0], "buys_opt": [1], "q0": [0], "q_A": [1], "q_B": [-1],
                       "q_AB": [0], "real_full_opt": [-0.011]})
    with pytest.raises(ValueError):
        same_start_arm(cf, UtilityParams(lam=1.0, tau=0.01), 0.001, 0.001)


# ---------------------------------------------------------------------- the belief after each forecast
def _toy_model() -> GaussianJointModel:
    # y0, A and B are independent with variance 1, and r = y0 + A + B + noise of variance 1 (order r, y0, A, B)
    cov = np.array([[4.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]])
    return GaussianJointModel(np.zeros(4), cov)


def test_belief_chain_conditions_on_one_forecast_at_a_time():
    def moments(chain):
        return [(b.mean, b.var) for b in chain]

    model = _toy_model()
    # each forecast seen adds its value to the mean of r and removes one unit of variance
    chain = belief_chain(model, 2.0, [("A", -1.0), ("B", 0.5)])
    np.testing.assert_allclose(moments(chain), [(2.0, 3.0), (1.0, 2.0), (1.5, 1.0)], rtol=0, atol=1e-12)
    other_order = belief_chain(model, 2.0, [("B", 0.5), ("A", -1.0)])
    np.testing.assert_allclose(moments(other_order), [(2.0, 3.0), (2.5, 2.0), (1.5, 1.0)], rtol=0, atol=1e-12)
    np.testing.assert_allclose(moments(belief_chain(model, -3.0, [])), [(-3.0, 3.0)], rtol=0, atol=1e-12)
    with pytest.raises(KeyError):
        belief_chain(model, 2.0, [("A", 1.0), ("A", 1.0)])  # a forecast is seen once


# ---------------------------------------------------------------------- comparing two policies' rows
def test_days_differing_counts_rows_and_treats_two_missing_values_as_equal():
    a = pd.DataFrame({"q": [1, 0, -1, 1], "purchases": ["A", None, "A>B", None], "x": [0.1, np.nan, 0.3, 0.4]})
    b = a.copy()
    assert days_differing(a, b, ["q", "purchases", "x"]) == 0
    b.loc[2, "purchases"] = "B>A"  # same forecasts, other order
    b.loc[3, "purchases"] = "A"  # bought on one side only
    assert days_differing(a, b, ["purchases"]) == 2
    assert days_differing(a, b, ["q"]) == 0
    b.loc[2, "q"] = 0  # a second difference on a day that already differs
    assert days_differing(a, b, ["q", "purchases"]) == 2
    b.loc[1, "x"] = 0.2  # missing on one side only
    assert days_differing(a, b, ["x"]) == 1


def test_days_differing_float_tolerance():
    a = pd.DataFrame({"x": [1.0, 2.0]})
    b = pd.DataFrame({"x": [1.0 + 1e-15, 2.5]})  # 1e-15 is a few rounding steps away from 1.0
    assert days_differing(a, b, ["x"]) == 2
    assert days_differing(a, b, ["x"], atol=1e-12) == 1
    with pytest.raises(ValueError):
        days_differing(a, b.iloc[:1], ["x"])


def _toy_log() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=3)
    return pd.DataFrame([{"date": d, "policy": p, "net_utility": u}
                         for p, us in (("free_only", [0.001, 0.002, 0.003]), ("optimal_voi", [0.0, 0.001, 0.005]))
                         for d, u in zip(dates, us)])


def test_by_policy_puts_each_policy_in_date_order_whatever_the_row_order():
    log = _toy_log()
    dates = list(pd.date_range("2020-01-01", periods=3))
    for frame in (log, log.iloc[::-1], log.sample(frac=1.0, random_state=1)):
        got = _by_policy(frame)
        assert set(got) == {"free_only", "optimal_voi"}
        for g in got.values():
            assert list(g["date"]) == dates and list(g.index) == [0, 1, 2]
        assert got["free_only"]["net_utility"].tolist() == [0.001, 0.002, 0.003]
        assert got["optimal_voi"]["net_utility"].tolist() == [0.0, 0.001, 0.005]


def test_by_policy_refuses_policies_on_different_dates():
    log = _toy_log()
    with pytest.raises(ValueError):
        _by_policy(log.iloc[:-1])  # optimal_voi loses its last date
    moved = log.copy()
    moved.loc[moved.index[-1], "date"] = pd.Timestamp("2020-02-01")  # as many dates, but one is another day
    with pytest.raises(ValueError):
        _by_policy(moved)


# ---------------------------------------------------------------------- the checks that stop a run
def test_require_close_stops_the_run_on_any_disagreement(capsys):
    require_close("same numbers", [1.0, 2.0], [1.0, 2.0 + 1e-12])  # inside the tolerance of 1e-9
    assert capsys.readouterr().out.lstrip().startswith("ok")
    for got, want in (([1.0, 2.0], [1.0, 2.0 + 1e-6]),              # further apart than the tolerance
                      ([1.0, float("nan")], [1.0, float("nan")]),   # a missing value agrees with nothing
                      ([float("inf")], [float("inf")]),
                      ([1.0, 2.0], [1.0, 2.0, 3.0]),                # different lengths
                      ([[1.0, 2.0]], [1.0, 2.0]),                   # different shapes
                      ([], [])):                                    # nothing was compared
        with pytest.raises(SystemExit):
            require_close("numbers that differ", got, want)
        assert capsys.readouterr().out.lstrip().startswith("FAIL")
    require_close("just inside", 1.0, 1.25, tol=0.5)
    with pytest.raises(SystemExit):
        require_close("the tolerance itself is too far", 1.0, 1.5, tol=0.5)


def test_require_stops_the_run_with_the_name_of_the_check():
    require(True, "holds")
    with pytest.raises(SystemExit, match="check failed: does not hold"):
        require(False, "does not hold")


# ---------------------------------------------------------------------- the second bootstrap implementation
def test_block_starts_are_the_draws_of_the_first_implementation():
    for n, block in ((10, 3), (10, 5), (7, 21), (12, 4), (5, 1)):
        starts, used, tail = block_starts(n, block, n_boot=6, seed=3)
        assert used == max(1, min(block, n // 2)) and tail == n - (starts.shape[1] - 1) * used and 1 <= tail <= used
        rng = np.random.default_rng(3)
        for b in range(6):
            mine = np.concatenate([(s + np.arange(used)) % n for s in starts[b]])[:n]
            assert (mine == _block_indices(n, block, rng)).all()


def test_resampled_sums_hand_computed():
    x = np.array([1.0, 10.0, 100.0, 1000.0])
    # blocks of 2 days, counted round the end: the four block sums are 11, 110, 1100 and 1001
    pair = np.array([11.0, 110.0, 1100.0, 1001.0])
    starts, used, tail = block_starts(4, 2, n_boot=8, seed=0)
    assert (used, tail, starts.shape) == (2, 2, (8, 2))
    np.testing.assert_array_equal(resampled_sums(x, 2, 8, 0)[:, 0], pair[starts[:, 0]] + pair[starts[:, 1]])
    # five days: two blocks of 2 and the first day of a third block
    y = np.array([1.0, 10.0, 100.0, 1000.0, 10000.0])
    pair = np.array([11.0, 110.0, 1100.0, 11000.0, 10001.0])
    starts, used, tail = block_starts(5, 2, n_boot=8, seed=0)
    assert (used, tail, starts.shape) == (2, 1, (8, 3))
    np.testing.assert_array_equal(resampled_sums(y, 2, 8, 0)[:, 0],
                                  pair[starts[:, 0]] + pair[starts[:, 1]] + y[starts[:, 2]])
    with pytest.raises(ValueError):
        resampled_sums(np.empty((1, 0)), 2, 8, 0)


def test_resampled_sums_are_the_sums_of_the_resamples_of_the_first_implementation():
    x = np.random.default_rng(1).normal(size=(3, 37))
    for block in (1, 5, 21, 40):
        for seed in (0, 7):
            got = resampled_sums(x, block, 40, seed)
            assert got.shape == (40, 3)
            rng = np.random.default_rng(seed)
            resamples = [_block_indices(37, block, rng) for _ in range(40)]
            for k in range(3):
                np.testing.assert_allclose(got[:, k], [x[k][idx].sum() for idx in resamples], rtol=0, atol=1e-12)


def test_mean_sweep_gives_the_intervals_of_the_first_implementation():
    def excludes_zero(ci):
        return ci["lo"] > 0 or ci["hi"] < 0

    rng = np.random.default_rng(2)
    series = {"clearly above zero": 1.0 + 0.5 * rng.normal(size=60), "centred on zero": np.tile([1.0, -1.0], 30),
              "below zero": -0.3 + rng.normal(size=60)}
    blocks, seeds, n_boot = (3, 8), (0, 1, 2), 200
    got = mean_sweep(series, seed=11, blocks=blocks, seeds=seeds, n_boot=n_boot)
    assert set(got) == set(series)
    for name, x in series.items():
        assert set(got[name]) == set(blocks)
        for block in blocks:
            g = got[name][block]
            run = mean_ci(x, block=block, n_boot=n_boot, seed=11)
            np.testing.assert_allclose([g["mean"], g["lo"], g["hi"]], [run["estimate"], run["lo"], run["hi"]],
                                       rtol=0, atol=1e-12)
            assert g["run_excludes_zero"] == int(excludes_zero(run))
            each = [mean_ci(x, block=block, n_boot=n_boot, seed=s) for s in seeds]
            np.testing.assert_allclose(
                [g["lo_min"], g["lo_max"], g["hi_min"], g["hi_max"]],
                [min(c["lo"] for c in each), max(c["lo"] for c in each), min(c["hi"] for c in each),
                 max(c["hi"] for c in each)], rtol=0, atol=1e-12)
            assert g["n_excluding_zero"] == sum(excludes_zero(c) for c in each)
    # both answers of the count occur in this example
    assert got["clearly above zero"][3]["n_excluding_zero"] == len(seeds)
    assert got["centred on zero"][3]["n_excluding_zero"] == 0


def _random_period(n: int, seed: int) -> pd.DataFrame:
    """A period of the archive in which r depends on the free forecast and on A but not on B.

    The columns have very different sizes (r in per cent, B forty times the others).
    """
    rng = np.random.default_rng(seed)
    y0 = rng.normal(size=n)
    a = 0.5 * y0 + rng.normal(size=n)
    b = 40.0 * rng.normal(size=n)
    r = 0.01 * (0.8 * y0 + 0.5 * a + rng.normal(size=n))
    return pd.DataFrame(dict(zip(BELIEF_COLS, (r, y0, a, b))))


def test_correlation_sweep_gives_the_block_bootstrap_of_the_first_implementation():
    d = _random_period(80, seed=3)
    r, y0, a, b = (d[c].to_numpy() for c in BELIEF_COLS)
    blocks, seeds, n_boot = (4, 10), (0, 1), 150
    got = correlation_sweep(d, seed=5, blocks=blocks, seeds=seeds, n_boot=n_boot)
    assert tuple(got) == CORRELATIONS == ("corr_y0_r", "pcorr_A", "pcorr_B")
    inputs = {"corr_y0_r": ([y0, r], correlation), "pcorr_A": ([a, r, y0], partial_correlation),
              "pcorr_B": ([b, r, y0], partial_correlation)}
    for name, (arrays, stat) in inputs.items():
        for block in blocks:
            first = block_bootstrap(arrays, stat, block=block, n_boot=n_boot, seed=5)
            g = got[name][block]
            np.testing.assert_allclose([g["se"], g["lo"], g["hi"]], [first["se"], first["lo"], first["hi"]],
                                       rtol=0, atol=1e-10)
            each = [block_bootstrap(arrays, stat, block=block, n_boot=n_boot, seed=s) for s in seeds]
            assert g["n_excluding_zero"] == sum(c["lo"] > 0 or c["hi"] < 0 for c in each)
    # both answers of the count occur: r depends on the free forecast and not on B
    assert got["corr_y0_r"][4]["n_excluding_zero"] == len(seeds) and got["pcorr_B"][4]["n_excluding_zero"] == 0


# ---------------------------------------------------------------------- a saved sweep file against a recomputed sweep
def _toy_sweep() -> tuple[dict, pd.DataFrame]:
    """A recomputed sweep (as ``mean_sweep`` returns it for one series) and the rows of a file that agrees with it."""
    got = {b: {"mean": 0.5, "lo": -1.0 - b / 100, "hi": 2.0 + b / 100, "run_excludes_zero": 0, "lo_min": -1.5,
               "lo_max": -0.5, "hi_min": 1.5 + b, "hi_max": 2.5 + b, "n_excluding_zero": 3} for b in BLOCKS}
    rows = []
    for b in BLOCKS:
        g = got[b]
        rows.append({"block": b, "seed": "7", "n_seeds": 1, "mean_bp": g["mean"], "ci_lo_bp": g["lo"],
                     "ci_hi_bp": g["hi"], "n_excluding_zero": 0})
        rows.append({"block": b, "seed": SEED_LABEL, "n_seeds": len(SEEDS), "mean_bp": g["mean"],
                     "ci_lo_min_bp": g["lo_min"], "ci_lo_max_bp": g["lo_max"], "ci_hi_min_bp": g["hi_min"],
                     "ci_hi_max_bp": g["hi_max"], "n_excluding_zero": 3})
    return got, pd.DataFrame(rows)


def test_a_saved_sweep_that_agrees_passes():
    got, rows = _toy_sweep()
    check_saved_sweep("toy.csv", "toy", rows, got, 7, "mean_bp")
    check_saved_sweep("toy.csv", "toy", rows.sample(frac=1.0, random_state=0), got, 7, "mean_bp")  # any row order


def test_a_saved_sweep_with_repeated_missing_or_changed_rows_stops_the_run():
    got, rows = _toy_sweep()
    seed_rows = rows.index[rows["n_seeds"] > 1]

    def changed(column, value, row=seed_rows[0]):
        out = rows.copy()
        out.loc[row, column] = value
        return out

    bad = {
        "a seed-sweep row twice (would turn 3 of 100 into 6 of 100)": pd.concat([rows, rows.loc[[seed_rows[0]]]]),
        "the whole file twice": pd.concat([rows, rows]),
        "a block length missing": rows[rows["block"] != BLOCKS[-1]],
        "a run-seed row missing": rows.drop(index=rows.index[0]),
        "another count": changed("n_excluding_zero", 4),
        "another end point": changed("ci_hi_max_bp", rows.loc[seed_rows[0], "ci_hi_max_bp"] + 1e-6),
        "another mean": changed("mean_bp", 0.5 + 1e-6, row=rows.index[0]),
        "other seeds": changed("seed", "0..9"),
        "fewer seeds": changed("n_seeds", len(SEEDS) - 1),
    }
    for what, frame in bad.items():
        with pytest.raises(SystemExit):
            check_saved_sweep("toy.csv", what, frame, got, 7, "mean_bp")
    with pytest.raises(SystemExit):
        check_saved_sweep("toy.csv", "another run seed", rows, got, 8, "mean_bp")


# ---------------------------------------------------------------------- Table 3: one period of the archive
def test_period_stats_hand_computed():
    # The four orthogonal days, repeated. Per period of four days r is 3 bp + (-100, -100, -100, +300) bp.
    k = 2 * (BLOCK // 4)  # the bootstrap then uses blocks of 4 (BLOCK // 4) days: whole periods
    n = 4 * k
    z, x0, w = (np.tile(v, k) for v in (Z, X0, W))
    d = pd.DataFrame(dict(zip(BELIEF_COLS, (0.0003 + 0.01 * (z + x0 + w), z, x0, z - w))))
    got = period_stats(d, seed=1)
    assert got["days"] == n
    assert got["mean_r_bp"] == pytest.approx(3.0, abs=1e-9)
    # sum of squares 3 * 100^2 + 300^2 = 120,000 per period of four days
    sd = math.sqrt(120000.0 * k / (n - 1))
    assert got["sd_r_bp"] == pytest.approx(sd, abs=1e-9)
    assert got["mean_r_se_iid_bp"] == pytest.approx(sd / math.sqrt(n), abs=1e-9)
    # m2 = 120,000 / 4 = 3 * 100^2 and m4 = (3 * 100^4 + 300^4) / 4 = 21 * 100^4:
    # sqrt((21 - 9) * 100^4 / (4 n * 3 * 100^2)) = 100 / sqrt(n)
    assert got["sd_r_se_iid_bp"] == pytest.approx(100.0 / math.sqrt(n), abs=1e-9)
    # free forecast Z against r = Z + X0 + W: 1 / sqrt(3). Forecast A = X0 given Z: 1 / sqrt(2) (see above).
    # Forecast B = Z - W: after removing Z it leaves -W, r leaves X0 + W: -4 / (2 sqrt(8)) = -1 / sqrt(2).
    assert got["corr_y0_r"] == pytest.approx(1 / math.sqrt(3), abs=1e-12)
    assert got["pcorr_A"] == pytest.approx(1 / math.sqrt(2), abs=1e-12)
    assert got["pcorr_B"] == pytest.approx(-1 / math.sqrt(2), abs=1e-12)
    assert got["corr_y0_r_se_iid"] == pytest.approx(math.sqrt((1 - 1 / 3) / (n - 2)), abs=1e-12)
    assert got["pcorr_A_se_iid"] == pytest.approx(math.sqrt(0.5 / (n - 3)), abs=1e-12)
    assert got["pcorr_B_se_iid"] == pytest.approx(math.sqrt(0.5 / (n - 3)), abs=1e-12)
    # Every block holds whole periods, so every resample holds each of the four days k times, with its own r and
    # forecasts: no statistic varies between resamples. (Resampling the columns separately would not give zero.)
    for key in ("mean_r_se_block_bp", "sd_r_se_block_bp", *(f"{c}_se_block" for c in CORRELATIONS)):
        assert got[key] == pytest.approx(0.0, abs=1e-9), key
    for c in CORRELATIONS:
        assert got[f"{c}_ci_lo_block"] == pytest.approx(got[c], abs=1e-9)
        assert got[f"{c}_ci_hi_block"] == pytest.approx(got[c], abs=1e-9)


def test_period_stats_block_standard_errors_equal_the_second_implementation():
    d = _random_period(90, seed=6)
    n = len(d)
    got = period_stats(d, seed=4)
    r_bp = d[BELIEF_COLS[0]].to_numpy() * 1e4
    sums = resampled_sums([r_bp, r_bp ** 2], BLOCK, N_BOOT, 4)
    assert got["mean_r_se_block_bp"] == pytest.approx((sums[:, 0] / n).std(ddof=1), rel=1e-9)
    resampled_sd = np.sqrt((sums[:, 1] - sums[:, 0] ** 2 / n) / (n - 1))
    assert got["sd_r_se_block_bp"] == pytest.approx(resampled_sd.std(ddof=1), rel=1e-9)
    assert got["mean_r_se_block_bp"] > 0 and got["sd_r_se_block_bp"] > 0
    sweep = correlation_sweep(d, 4, blocks=(BLOCK,), seeds=(0,))
    for c in CORRELATIONS:
        np.testing.assert_allclose(
            [got[f"{c}_se_block"], got[f"{c}_ci_lo_block"], got[f"{c}_ci_hi_block"]],
            [sweep[c][BLOCK][k] for k in ("se", "lo", "hi")], rtol=0, atol=1e-10)
        assert got[f"{c}_se_block"] > 0


# ---------------------------------------------------------------------- numbers sheet
def test_sheet_keeps_full_precision_and_refuses_duplicates():
    s = Sheet()
    s.add("a.x", 0.1 + 0.2, "bp", "a float", "file.csv", "sum")
    s.add("a.n", np.int64(2984), "days", "a count", "file.csv", "count")
    s.add("a.word", "long", "position", "a word", "file.csv", "lookup")
    s.alias("b.x", "a.x", "the same float, cited in the text")
    with pytest.raises(KeyError):
        s.add("a.x", 1.0, "bp", "again", "file.csv", "sum")
    with pytest.raises(ValueError):
        s.add("a.nan", float("nan"), "bp", "missing", "file.csv", "sum")
    with pytest.raises(TypeError):
        s.add("a.flag", True, "none", "a flag", "file.csv", "test")
    f = s.frame()
    assert list(f.columns) == ["key", "value", "unit", "meaning", "source_file", "how_computed"]
    assert f["value"].tolist() == ["0.30000000000000004", "2984", "long", "0.30000000000000004"]
    assert float(f["value"][0]) == 0.1 + 0.2 and s["b.x"] == s["a.x"] and "a.n" in s and len(s) == 4
    assert f["how_computed"][3].startswith("same number as a.x")


# ---------------------------------------------------------------------- the LaTeX the tables are made of
TOY_CORR = {"fit": {"corr_y0_r": 0.25, "pcorr_A": -0.0625, "pcorr_B": 0.125},
            "test": {"corr_y0_r": 0.5, "pcorr_A": -0.75, "pcorr_B": 0.375}}
TOY_SE = {"block": {"corr_y0_r": 0.017, "pcorr_A": 0.03125, "pcorr_B": 0.047},
          "iid": {"corr_y0_r": 0.011, "pcorr_A": 0.015625, "pcorr_B": 0.019}}


def _toy_sheet(seeds_lam5: int = 20) -> Sheet:
    s, n = Sheet(), 0

    def put(key, value):
        s.add(key, value, "unit", "meaning", "file", "how")

    for lam in (1, 5):
        put(f"setting.lam{lam}.lambda", float(lam))
        for p in TAB1_ROWS:
            for cell in ("mean_net_bp", "diff_bp", "diff_ci_lo_bp", "diff_ci_hi_bp", "days_with_purchase_pct", "days_long_pct"):
                n += 1
                put(f"tab1.lam{lam}.{KEY_NAME[p]}.{cell}", {"diff_ci_lo_bp": -n - 0.5, "diff_ci_hi_bp": n + 0.375}.get(cell, n / 4))
        for cell, v in (("predicted_gain_bp", 0.5), ("realized_gain_bp", -1.25), ("realized_gain_ci_lo_bp", -2.0),
                        ("realized_gain_ci_hi_bp", -0.5), ("realized_minus_predicted_bp", -1.75),
                        ("realized_minus_predicted_ci_lo_bp", -2.5), ("realized_minus_predicted_ci_hi_bp", 0.375),
                        ("intervals_excluding_zero", 7 * lam), ("intervals_total", 100), ("sweep_block_lengths", 5),
                        ("sweep_seeds", 20 if lam == 1 else seeds_lam5)):
            put(f"tab2.lam{lam}.{cell}", v)
    for per, year in (("fit", 1999), ("test", 2015)):
        put(f"tab3.{per}.first_date", f"{year}-01-26")
        put(f"tab3.{per}.last_date", f"{year + 10}-12-31")
        put(f"tab3.{per}.days", 4010 if per == "fit" else 2984)
        put(f"tab3.{per}.mean_r_bp", 2.5)
        put(f"tab3.{per}.sd_r_bp", 125.25)
        for kind, mean_se, sd_se in (("block", 1.75, 8.25), ("iid", 1.5, 3.5)):
            put(f"tab3.{per}.mean_r_se_{kind}_bp", mean_se)
            put(f"tab3.{per}.sd_r_se_{kind}_bp", sd_se)
            for name in CORRELATIONS:
                put(f"tab3.{per}.{name}_se_{kind}", TOY_SE[kind][name])
        for name in CORRELATIONS:
            put(f"tab3.{per}.{name}", TOY_CORR[per][name])
    return s


def _body_rows(tex: str) -> list[str]:
    return [line for line in tex.splitlines() if line.endswith(r"\\") and r"\multicolumn" not in line]


def _outside_math(tex: str) -> str:
    """What a table sets outside math mode: comment lines, column counts and the arguments of rules are removed."""
    body = "\n".join(line for line in tex.splitlines() if not line.startswith("%"))
    for pattern in (r"\\multicolumn\{\d+\}", r"\\cmidrule\([lr]+\)\{\d+-\d+\}", r"\\addlinespace\[\d+pt\]"):
        body = re.sub(pattern, "", body)
    return "".join(body.split("$")[::2])


TABLES = [(lambda s: tab1_tex(s, (1.0, 5.0)), 6), (lambda s: tab2_tex(s, (1.0, 5.0)), 7),
          (lambda s: tab3_tex(s, "block"), 5), (lambda s: tab3_tex(s, "iid"), 5),
          (lambda s: tab1_tex(s, (1.0, 5.0), notes=False), 6), (lambda s: tab2_tex(s, (1.0, 5.0), notes=False), 7),
          (lambda s: tab3_tex(s, "block", notes=False), 5)]


@pytest.mark.parametrize("build, n_cols", TABLES)
def test_each_table_is_one_tabular_with_full_rows(build, n_cols):
    tex = build(_toy_sheet())
    lines = tex.strip().splitlines()
    assert lines[0].startswith(r"\begin{tabular}") and lines[-1] == r"\end{tabular}"
    assert tex.count(r"\begin{") == 1 and tex.count(r"\end{") == 1
    for word in (r"\caption", r"\label", r"\begin{table", r"\small", r"\scriptsize", "return", "free_only", "myopic",
                 "optimal", "nan"):
        assert word not in tex
    assert all(r in tex for r in (r"\toprule", r"\midrule", r"\bottomrule"))
    assert tex.count("$") % 2 == 0
    rows = _body_rows(tex)
    assert rows and all(row.count("&") == n_cols - 1 for row in rows)
    # every spanning row covers all columns, or is part of a head that adds up to all columns
    for line in tex.splitlines():
        spans = [int(k) for k in re.findall(r"\\multicolumn\{(\d+)\}", line)]
        if spans:
            assert sum(spans) + line.count("&") + 1 - len(spans) == n_cols, line


@pytest.mark.parametrize("build, n_cols", TABLES)
def test_every_digit_of_a_table_is_in_math_mode(build, n_cols):
    # one digit font in the whole table: no digit may be set as text
    tex = build(_toy_sheet())
    assert not re.search(r"\d", _outside_math(tex)), re.findall(r".{0,20}\d.{0,20}", _outside_math(tex))
    assert _outside_math(r"a $1$ b2 \multicolumn{3}{c}{x} % 4") == r"a  b2 {c}{x} % 4"  # the helper does see text digits


def test_table_cells_come_from_the_sheet():
    s = _toy_sheet()
    t1 = tab1_tex(s, (1.0, 5.0))
    assert [PAPER_NAME[p] for p in TAB1_ROWS] == ["never buy", "always long", "always flat", "random", "always buy",
                                                  "greedy", "exact"]
    assert all(t1.count(rf"\quad {PAPER_NAME[p]} &") == 2 for p in TAB1_ROWS)  # one row per lambda, the name alone
    assert r"\quad never buy & $0.25$ & --- & --- & $1.25$ & $1.50$ \\" in t1  # the baseline has no difference
    # means with two decimals, interval end points with one
    assert r"\quad always long & $1.75$ & $+2.00$ & [$-9.5$, $+10.4$] & $2.75$ & $3.00$ \\" in t1
    assert r"Difference from never buy" in t1 and r"Share of days (\%)} \\" in t1
    assert r"Policy & (bp/day) & (bp/day) & $95\%$ interval & with a purchase & long \\" in t1
    t2 = tab2_tex(s, (1.0, 5.0))
    assert r"$5$ & $+0.50$ & $-1.25$ & [$-2.0$, $-0.5$] & $-1.75$ & [$-2.5$, $+0.4$] & $35$ of $100$ \\" in t2
    assert r"$1$ & $+0.50$ & $-1.25$ & [$-2.0$, $-0.5$] & $-1.75$ & [$-2.5$, $+0.4$] & $7$ of $100$ \\" in t2
    assert r"$5$ block lengths $\times$ $20$ seeds" in t2
    # the head says that the two agents start each day from the same position (not the gain of Table 1)
    assert r"\multicolumn{5}{c}{Gain of exact over never buy, same starting position (bp/day)}" in t2
    for kind, tex in (("block", tab3_tex(s, "block")), ("iid", tab3_tex(s, "iid"))):
        se = TOY_SE[kind]
        mean_se, sd_se = {"block": ("$1.75$", "$8.25$"), "iid": ("$1.50$", "$3.50$")}[kind]
        assert "$1999$--$2009$" in tex and "$2015$--$2025$" in tex
        assert _body_rows(tex) == [
            r"Days & $4{,}010$ &  & $2{,}984$ &  \\",
            rf"Mean of next-day price change $r$ (bp) & $2.50$ & ({mean_se}) & $2.50$ & ({mean_se}) \\",
            rf"Standard deviation of $r$ (bp) & $125.25$ & ({sd_se}) & $125.25$ & ({sd_se}) \\",
            rf"Correlation of free forecast $y_0$ with $r$ & $+0.250$ & (${se['corr_y0_r']:.3f}$) & $+0.500$ & "
            rf"(${se['corr_y0_r']:.3f}$) \\",
            rf"Partial correlation of forecast A with $r$ given $y_0$ & $-0.062$ & (${se['pcorr_A']:.3f}$) & $-0.750$ & "
            rf"(${se['pcorr_A']:.3f}$) \\",
            rf"Partial correlation of forecast B with $r$ given $y_0$ & $+0.125$ & (${se['pcorr_B']:.3f}$) & $+0.375$ & "
            rf"(${se['pcorr_B']:.3f}$) \\"]
    assert "block bootstrap, blocks of $21$ days" in tab3_tex(s, "block")
    assert "independent days" in tab3_tex(s, "iid") and "block bootstrap" not in tab3_tex(s, "iid")
    with pytest.raises(KeyError):
        tab3_tex(s, "other")


def test_notes_and_lambda_words_can_be_left_out_without_changing_a_number():
    s = _toy_sheet()
    with_notes = (tab1_tex(s, (1.0, 5.0)), tab2_tex(s, (1.0, 5.0)), tab3_tex(s, "block"))
    without = (tab1_tex(s, (1.0, 5.0), notes=False), tab2_tex(s, (1.0, 5.0), notes=False),
               tab3_tex(s, "block", notes=False))
    assert r"{$\lambda = 1$ (less risk-averse)} \\" in with_notes[0]
    assert r"{$\lambda = 5$ (more risk-averse)} \\" in with_notes[0]
    assert r"{$\lambda = 1$} \\" in without[0] and r"{$\lambda = 5$} \\" in without[0]
    assert [t.count(r"\footnotesize") for t in with_notes] == [0, 2, 1]
    for a, b in zip(with_notes, without):
        assert r"\footnotesize" not in b and "risk-averse" not in b and r"\addlinespace[3pt]" not in b
        assert _body_rows(a) == _body_rows(b)


def test_table_2_refuses_lambdas_that_were_swept_differently():
    with pytest.raises(ValueError):
        tab2_tex(_toy_sheet(seeds_lam5=10), (1.0, 5.0))
