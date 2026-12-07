"""Hand-computed checks of the helpers behind the report figures (experiments/report_figures.py).

No test reads the replay logs (they are not in the repository). The drawing code is run on a toy day and on
synthetic series, and the print checks of the script are run on what it draws.
"""
from __future__ import annotations

import dataclasses

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Text

import experiments.report_tables as report_tables
from experiments.report_figures import (
    CUMULATIVE_POLICIES, FIG1_H, FIG1_H_MAX, FIG2_H, FIG2_H_MAX, FIG_W, MIN_FONT, POLICY_DASH, POLICY_WORDS,
    POSITION_DASH, POSITION_WORDS, RC, SMALL, TRACE_DATE, TracedDay, axis_ticks, check_print_size, check_traced_day,
    contrast_ratio, cumulative_difference, figure_numbers, figure_one, figure_two, overlapping_texts, purchase_list,
    save_checked, signed, smallest_font, spread_labels, stop_position_after, switching_points, thousands, trace_day,
)
from experiments.report_tables import Sheet
from src.belief_model import GaussianJointModel
from src.utility import UtilityParams, choose_position

MINUS = "−"
# Words that must not appear in a figure: names of the code, and the word the paper replaces by "price change".
FORBIDDEN = ("return", "free_only", "always_buy", "myopic", "optimal", "voi", "nan", "basis point")


def _texts(fig) -> list[str]:
    """Every visible, non-empty text of a drawn figure."""
    return [t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


# ---------------------------------------------------------------------- numbers as text
def test_signed_numbers_carry_a_sign_and_a_typographic_minus():
    assert signed(2.1188) == "+2.12"
    assert signed(-2.4909) == MINUS + "2.49"
    assert signed(45.4412, 1) == "+45.4"
    # a value that rounds to zero has no sign
    assert signed(0.0) == "0.00"
    assert signed(-0.004) == "0.00"


def test_thousands_separator_on_axis_labels():
    assert thousands(-12000.0) == MINUS + "12,000"
    assert thousands(4000.0) == "4,000"
    assert thousands(0.0) == "0"
    assert thousands(-0.0) == "0"


def test_purchase_list_keeps_the_order_bought():
    assert purchase_list("A>B") == ("A", "B")
    assert purchase_list("B>A") == ("B", "A")
    assert purchase_list("B") == ("B",)
    assert purchase_list(float("nan")) == ()  # the log stores no purchase as a missing value
    assert purchase_list("") == ()


# ---------------------------------------------------------------------- where the best position changes
def test_switching_points_without_risk_penalty():
    # lam = 0: E[u] = q m - tau |q - q_prev|, with tau = 1 bp.
    p = UtilityParams(lam=0.0, tau=1e-4)
    # from flat: long pays m - tau, short pays -m - tau, flat pays 0 -> long above +tau, short below -tau
    got = switching_points(0.0, p, 0, -0.01, 0.01)
    assert [(a, b) for _, a, b in got] == [(-1, 0), (0, 1)]
    np.testing.assert_allclose([x for x, _, _ in got], [-1e-4, 1e-4], rtol=0, atol=1e-15)
    # from long: long pays m, flat pays -tau, short pays -m - 2 tau. All three meet at m = -tau, so flat
    # is never strictly best and the position goes straight from short to long there.
    got = switching_points(0.0, p, 1, -0.01, 0.01)
    assert [(a, b) for _, a, b in got] == [(-1, 1)]
    np.testing.assert_allclose(got[0][0], -1e-4, rtol=0, atol=1e-15)
    # from short: the mirror image
    got = switching_points(0.0, p, -1, -0.01, 0.01)
    assert [(a, b) for _, a, b in got] == [(-1, 1)]
    np.testing.assert_allclose(got[0][0], 1e-4, rtol=0, atol=1e-15)


def test_trading_cost_moves_the_long_threshold_with_yesterdays_position():
    # lam = 1, tau = 0.00485, v = 0.01475, so v + tau = 0.0196 and v - tau = 0.0099.
    p = UtilityParams(lam=1.0, tau=0.00485)
    v = 0.01475
    # from flat: long beats flat when m - m^2 - v - tau > 0, i.e. m (1 - m) > 0.0196; 0.02 * 0.98 = 0.0196.
    got = switching_points(v, p, 0, -0.05, 0.05)
    assert [(a, b) for _, a, b in got] == [(-1, 0), (0, 1)]
    np.testing.assert_allclose([x for x, _, _ in got], [-0.02, 0.02], rtol=0, atol=1e-12)
    # from long: long beats flat when m - m^2 - v > -tau, i.e. m (1 - m) > 0.0099; 0.01 * 0.99 = 0.0099.
    # short beats flat when -m - m^2 - v - 2 tau > -tau, i.e. m^2 + m + 0.0196 < 0; root at m = -0.02.
    # (long and short cross at m = -tau = -0.00485, where flat is best: not a switching point.)
    got = switching_points(v, p, 1, -0.05, 0.05)
    assert [(a, b) for _, a, b in got] == [(-1, 0), (0, 1)]
    np.testing.assert_allclose([x for x, _, _ in got], [-0.02, 0.01], rtol=0, atol=1e-12)
    # the range is open: a switching point outside it is not reported
    assert switching_points(v, p, 1, 0.011, 0.05) == []


# ---------------------------------------------------------------------- cumulative lines and their labels
def test_cumulative_difference_in_bp_and_independent_of_row_order():
    dates = pd.date_range("2020-01-01", periods=3)
    rows = [{"date": d, "policy": pol, "net_utility": u}
            for pol, us in (("free_only", [0.001, 0.002, 0.003]), ("optimal_voi", [0.0, 0.001, 0.005]))
            for d, u in zip(dates, us)]
    log = pd.DataFrame(rows)
    # daily differences -0.001, -0.001, +0.002 = -10, -10, +20 bp; running sum -10, -20, 0
    for frame in (log, log.sample(frac=1.0, random_state=0)):
        got = cumulative_difference(frame, "optimal_voi")
        np.testing.assert_allclose(got.to_numpy(), [-10.0, -20.0, 0.0], rtol=0, atol=1e-9)
        assert list(got.index) == list(dates)
    with pytest.raises(ValueError):
        cumulative_difference(log.iloc[:-1], "optimal_voi")  # optimal_voi loses its last date


def test_spread_labels_moves_labels_apart_as_little_as_possible():
    assert spread_labels([0.0, 10.0], 4.0) == [0.0, 10.0]          # already far enough: untouched
    assert spread_labels([0.0, 1.0], 4.0) == [-1.5, 2.5]           # centred on 0.5, 4 apart
    assert spread_labels([1.0, 0.0], 4.0) == [2.5, -1.5]           # answers follow the input order
    assert spread_labels([0.0, 0.0, 10.0], 4.0) == [-2.0, 2.0, 10.0]
    assert spread_labels([0.0, 1.0, 2.0], 4.0) == [-3.0, 1.0, 5.0]  # centred on 1, 4 apart
    assert spread_labels([], 4.0) == []


def test_axis_ticks_are_the_multiples_of_the_step_inside_the_range():
    assert axis_ticks(-12600.0, 1349.0, 4000.0) == [-12000.0, -8000.0, -4000.0, 0.0]
    assert axis_ticks(-12600.0, 4000.0, 4000.0) == [-12000.0, -8000.0, -4000.0, 0.0, 4000.0]  # an end counts
    assert axis_ticks(-4000.0, -4000.0, 4000.0) == [-4000.0]
    assert axis_ticks(100.0, 300.0, 4000.0) == []  # a tick is never placed outside the range
    assert axis_ticks(-1.0, 1.0, 0.5) == [-1.0, -0.5, 0.0, 0.5, 1.0]
    for lo, hi, step in ((0.0, 1.0, 0.0), (0.0, 1.0, -1.0), (1.0, 0.0, 1.0)):
        with pytest.raises(ValueError):
            axis_ticks(lo, hi, step)


def test_contrast_ratio_against_white():
    assert contrast_ratio("black") == pytest.approx(21.0, abs=1e-12)  # (1 + 0.05) / (0 + 0.05)
    assert contrast_ratio("white") == pytest.approx(1.0, abs=1e-12)
    assert contrast_ratio("white", "black") == pytest.approx(21.0, abs=1e-12)  # the order does not matter
    # mid grey #777777: channel 119 / 255 = 0.4667 -> ((0.4667 + 0.055) / 1.055)^2.4 = 0.1845;
    # (1 + 0.05) / (0.1845 + 0.05) = 4.48
    assert contrast_ratio("#777777") == pytest.approx(4.48, abs=0.005)
    # pure green carries 0.7152 of the luminance: 1.05 / 0.7652
    assert contrast_ratio("#00ff00") == pytest.approx(1.05 / 0.7652, abs=1e-12)


# ---------------------------------------------------------------------- what the print checks look at
def test_smallest_font_ignores_empty_and_hidden_text():
    fig = plt.figure(figsize=(2, 1))
    try:
        fig.text(0.1, 0.5, "nine", fontsize=9)
        fig.text(0.5, 0.5, "seven and a half", fontsize=7.5)
        fig.text(0.1, 0.1, "", fontsize=3)
        fig.text(0.5, 0.1, "hidden", fontsize=4, visible=False)
        assert smallest_font(fig) == 7.5
    finally:
        plt.close(fig)


def test_overlapping_texts_finds_a_label_on_another_label():
    fig = plt.figure(figsize=(4, 2))
    try:
        fig.text(0.1, 0.5, "first label", fontsize=8)
        second = fig.text(0.12, 0.5, "second label", fontsize=8)
        fig.text(0.6, 0.5, "far away", fontsize=8)
        ax = fig.add_axes([0.1, 0.1, 0.01, 0.01])  # tick labels crowd each other here and are left out
        ax.set_xticks([0.0, 0.5, 1.0])
        fig.canvas.draw()
        assert overlapping_texts(fig) == [("first label", "second label")]
        second.set_visible(False)
        fig.canvas.draw()
        assert overlapping_texts(fig) == []
    finally:
        plt.close(fig)


def _plain_figure(width: float = FIG_W, height: float = 2.0, texts=((0.1, 0.5, "a label", 8.0),)):
    fig = plt.figure(figsize=(width, height))
    for x, y, words, size in texts:
        fig.text(x, y, words, fontsize=size)
    fig.canvas.draw()
    return fig


def test_check_print_size_refuses_each_kind_of_fault():
    faults = {
        "print size": [_plain_figure(width=5.0), _plain_figure(height=2.3)],  # not 5.5 in wide; taller than allowed
        "below": [_plain_figure(texts=((0.1, 0.5, "small print", 6.5),))],
        "outside": [_plain_figure(texts=((0.95, 0.5, "a label that leaves the page", 8.0),))],
        "overlap": [_plain_figure(texts=((0.1, 0.5, "a label", 8.0), (0.11, 0.5, "another label", 8.0)))],
    }
    good = _plain_figure(height=2.2)
    try:
        check_print_size(good, "good", 2.2)
        for message, figures in faults.items():
            for fig in figures:
                with pytest.raises(AssertionError, match=message):
                    check_print_size(fig, "faulty", 2.2)
    finally:
        plt.close("all")


def test_nothing_is_written_when_one_figure_fails_its_check(tmp_path):
    sheet = Sheet()
    sheet.add("toy.number", 1.5, "bp", "a number", "file", "typed")
    out = tmp_path / "figures"
    try:
        good, bad = _plain_figure(), _plain_figure(texts=((0.1, 0.5, "small print", 6.0),))
        with pytest.raises(AssertionError):
            save_checked((("good", good, 2.2), ("bad", bad, 2.2)), sheet, out)
        assert not out.exists()  # the good figure was not written either
        save_checked((("good", good, 2.2),), sheet, out)
        assert sorted(p.name for p in out.iterdir()) == ["figure_numbers.csv", "good.pdf", "good.png"]
        assert pd.read_csv(out / "figure_numbers.csv")["key"].tolist() == ["toy.number"]
    finally:
        plt.close("all")


# ---------------------------------------------------------------------- reading one date from the log
TOY_PARAMS = UtilityParams(lam=0.1, tau=1e-4)
TOY_PRICES = {"A": 0.1, "B": 0.1}


def _toy_model() -> GaussianJointModel:
    # y0, A and B are independent and r = 2 y0 + A + 0.5 B + noise, with Var(y0) = Var(A) = 1e-4, Var(B) = 4e-4 and
    # Var(noise) = 2e-4 (order r, y0, A, B): Var(r) = 4 + 1 + 1 + 2 = 8, Cov(r, B) = 0.5 * 4 = 2, all times 1e-4.
    cov = 1e-4 * np.array([[8.0, 2.0, 1.0, 2.0], [2.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [2.0, 0.0, 0.0, 4.0]])
    return GaussianJointModel(np.zeros(4), cov)


def _toy_day_log(two_purchases: bool = False) -> pd.DataFrame:
    """One date under _toy_model, lam = 0.1, trading cost 1 bp, both agents long the day before.

    Free forecast 1 bp -> belief mean 2 bp, variance 8e-4 - 4e-4 = 4e-4. Long is worth
    2e-4 - 0.1 (4e-4 + 4e-8) = 1.59996 bp, flat -1 bp: never buy stays long.
    Seeing B = -6 bp moves the mean by 0.5 * -6 = -3 bp to -1 bp and the variance to 4e-4 - 1e-4 = 3e-4. Long and
    short are then worth -1.30001 bp each, flat -1 bp: the agent goes flat.
    Seeing A = +3 bp as well moves the mean by +3 bp to +2 bp and the variance to 2e-4: long is worth
    2e-4 - 0.1 (2e-4 + 4e-8) = 1.79996 bp.
    """
    shared = {"date": pd.Timestamp("2020-01-02"), "q_prev": 1, "y0": 0.0001, "m_prior": 0.0002, "v_prior": 0.0004,
              "realized_return": 0.003}
    never = {**shared, "policy": "free_only", "purchases": np.nan, "n_purchases": 0, "revealed_A": np.nan,
             "revealed_B": np.nan, "m_post": 0.0002, "v_post": 0.0004, "G_final": 0.000159996, "q": 1,
             "acquisition_cost": 0.0, "net_utility": 0.0029991}
    if two_purchases:
        exact = {**shared, "policy": "optimal_voi", "purchases": "B>A", "n_purchases": 2, "revealed_A": 0.0003,
                 "revealed_B": -0.0006, "m_post": 0.0002, "v_post": 0.0002, "G_final": 0.000179996, "q": 1,
                 "acquisition_cost": 0.00002, "net_utility": 0.0029791}
    else:
        exact = {**shared, "policy": "optimal_voi", "purchases": "B", "n_purchases": 1, "revealed_A": np.nan,
                 "revealed_B": -0.0006, "m_post": -0.0001, "v_post": 0.0003, "G_final": -0.0001, "q": 0,
                 "acquisition_cost": 0.00001, "net_utility": -0.00011}
    return pd.DataFrame([never, exact])


def _trace(log: pd.DataFrame, date: str = "2020-01-02") -> TracedDay:
    return trace_day(log, date, "optimal_voi", TOY_PRICES, _toy_model())


def test_trace_day_reads_one_date_in_bp():
    d = _trace(_toy_day_log())
    assert (d.q_prev, d.q, d.never_buy_q, d.bought) == (1, 0, 1, ("B",))
    np.testing.assert_allclose(
        [d.free_forecast_bp, d.mean_before_bp, d.mean_after_bp, d.next_day_bp, d.stop_value_bp,
         d.never_buy_stop_value_bp, d.net_bp, d.never_buy_net_bp, d.paid_bp, d.seen_bp["B"]],
        [1.0, 2.0, -1.0, 30.0, -1.0, 1.59996, -1.1, 29.991, 0.1, -6.0], rtol=0, atol=1e-9)
    assert (d.var_before, d.var_after) == (0.0004, 0.0003)  # variances stay fractions squared
    assert d.price_bp == {"B": 0.1}  # only the forecasts bought
    # the belief after the purchase comes from the model and is the logged one
    assert list(d.after_bp) == ["B"]
    assert d.after_bp["B"] == pytest.approx(-1.0, abs=1e-9) and d.after_var["B"] == pytest.approx(3e-4, abs=1e-15)


def test_trace_day_gives_the_belief_after_each_purchase_in_the_order_bought():
    d = _trace(_toy_day_log(two_purchases=True))
    assert d.bought == ("B", "A") and list(d.after_bp) == ["B", "A"]
    np.testing.assert_allclose([d.after_bp["B"], d.after_bp["A"]], [-1.0, 2.0], rtol=0, atol=1e-9)
    np.testing.assert_allclose([d.after_var["B"], d.after_var["A"]], [3e-4, 2e-4], rtol=0, atol=1e-15)
    assert d.mean_after_bp == pytest.approx(d.after_bp["A"], abs=1e-9)  # the last belief is the logged final one
    # had the agent stopped after B it would have gone flat (see _toy_day_log); after A as well it stays long
    assert stop_position_after(d, "B", TOY_PARAMS) == 0
    assert stop_position_after(d, "A", TOY_PARAMS) == 1
    assert d.price_bp == {"B": 0.1, "A": 0.1} and d.paid_bp == pytest.approx(0.2, abs=1e-12)


def test_trace_day_rejects_rows_that_do_not_belong_together():
    log = _toy_day_log()
    with pytest.raises(KeyError):
        _trace(log, "2020-01-03")  # no such date
    other_start = log.copy()
    other_start.loc[other_start["policy"] == "free_only", "q_prev"] = 0  # the two agents must start alike
    with pytest.raises(ValueError):
        _trace(other_start)
    miscounted = log.copy()
    miscounted.loc[miscounted["policy"] == "optimal_voi", "n_purchases"] = 2  # 'B' is one purchase
    with pytest.raises(ValueError):
        _trace(miscounted)
    baseline_buys = log.copy()
    baseline_buys.loc[baseline_buys["policy"] == "free_only", "n_purchases"] = 1
    with pytest.raises(ValueError):
        _trace(baseline_buys)


def test_trace_day_rejects_a_model_that_does_not_reproduce_the_logged_beliefs():
    exact = _toy_day_log()["policy"] == "optimal_voi"
    for column, value in (("m_post", -0.00010001),  # 0.0001 bp off: the tolerance is 1e-9 bp
                          ("v_post", 0.00030001), ("revealed_B", -0.0005)):
        log = _toy_day_log()
        log.loc[exact, column] = value
        with pytest.raises(ValueError, match="belief model"):
            _trace(log)
    log = _toy_day_log()
    log["m_prior"] = 0.00021  # both rows, so that only the model disagrees
    with pytest.raises(ValueError, match="before the purchases"):
        _trace(log)
    other_model = GaussianJointModel(np.zeros(4), 2.0 * _toy_model().cov)  # same means, twice the variances
    with pytest.raises(ValueError, match="belief model"):
        trace_day(_toy_day_log(), "2020-01-02", "optimal_voi", TOY_PRICES, other_model)


def test_check_traced_day_stops_when_the_log_does_not_follow_from_the_beliefs():
    for log in (_toy_day_log(), _toy_day_log(two_purchases=True)):
        d = _trace(log)
        check_traced_day(d, TOY_PARAMS)  # the logged positions and stop values are the hand-computed ones
        changes = ({"stop_value_bp": d.stop_value_bp + 1e-6},  # G_final of exact
                   {"never_buy_stop_value_bp": d.never_buy_stop_value_bp - 1e-6},  # G_final of never buy
                   {"q": -1}, {"never_buy_q": 0},
                   {"paid_bp": d.paid_bp + 0.1},  # one price too many
                   {"mean_after_bp": d.mean_after_bp + 3.0})  # a belief under which another position is best
        for change in changes:
            with pytest.raises(SystemExit):
                check_traced_day(dataclasses.replace(d, **change), TOY_PARAMS)
        with pytest.raises(SystemExit):
            check_traced_day(d, UtilityParams(lam=1.0, tau=1e-4))  # the day was decided under another lambda


# ---------------------------------------------------------------------- the figures, drawn from toy data
DRAWN_PARAMS = UtilityParams(lam=1.0, tau=1e-4)
VAR_BEFORE, VAR_AFTER = 1.6425e-4, 1.6424e-4


def _toy_drawn_day(**changes) -> TracedDay:
    """A day with the geometry the layout of figure 1 was tuned for: yesterday long, lam = 1, trading cost 1 bp.

    lam x variance is 1.64 bp. From long, long is best above 1.64 - 1 = +0.64 bp and short below
    -(1.64 + 1) = -2.64 bp; an agent that is flat goes long only above 1.64 + 1 = +2.64 bp.
    Before the purchases the belief mean is +2.1 bp (long, worth 2.1 - 1.64 = +0.46 bp); after A it is -2.7 bp
    (short would be best: 2.7 - 1.64 - 2 = -0.94 bp beats flat at -1 bp); after B it is -2.5 bp (flat, -1 bp).
    """
    g0, q0 = choose_position(2.1e-4, 2.1e-4 ** 2 + VAR_BEFORE, 1, DRAWN_PARAMS)
    g1, q1 = choose_position(-2.5e-4, 2.5e-4 ** 2 + VAR_AFTER, 1, DRAWN_PARAMS)
    assert (q0, q1) == (1, 0)
    day = TracedDay(
        date=pd.Timestamp("2020-03-04"), q_prev=1, free_forecast_bp=3.0, mean_before_bp=2.1, var_before=VAR_BEFORE,
        bought=("A", "B"), seen_bp={"A": -150.0, "B": 40.0}, price_bp={"A": 0.1, "B": 0.1}, paid_bp=0.2,
        mean_after_bp=-2.5, var_after=VAR_AFTER, q=q1, stop_value_bp=g1 * 1e4, next_day_bp=45.0, net_bp=-1.2,
        never_buy_q=q0, never_buy_stop_value_bp=g0 * 1e4, never_buy_net_bp=44.8,
        after_bp={"A": -2.7, "B": -2.5}, after_var={"A": 1.64245e-4, "B": VAR_AFTER})
    return dataclasses.replace(day, **changes)


def _toy_runs(greedy_gap: float = 0.3, second_scale: float = 0.1) -> list[dict]:
    """Two runs with smooth cumulative lines that start at zero and never rise above it; the second lambda loses a
    tenth of what the first loses. Lowest point -10,000 bp, so the shared y-range is -12,000 - 600 to 0 + 800 bp."""
    dates = pd.bdate_range("2015-01-02", periods=1500)
    t = np.linspace(0.0, 1.0, len(dates))
    runs = []
    for lam, scale in ((1.0, 1.0), (5.0, second_scale)):
        exact = pd.Series(-10000.0 * scale * t, index=dates)
        series = {"optimal_voi": exact, "myopic_voi": exact + greedy_gap,
                  "always_buy": pd.Series(-9000.0 * scale * t - 150.0 * (1.0 - np.cos(12.0 * t)), index=dates),
                  "random": pd.Series(-4000.0 * scale * t ** 2, index=dates)}
        runs.append({"tag": f"toy_lam{lam:g}", "lam": lam, "series": series, "n": len(dates),
                     "greedy_gap": greedy_gap})
    return runs


def _no_forbidden_words(texts: list[str]) -> None:
    for words in texts:
        assert not any(bad in words.lower() for bad in FORBIDDEN), words


def test_figure_one_passes_the_print_checks_and_marks_the_toy_day():
    day = _toy_drawn_day()
    with plt.rc_context(RC):
        try:
            fig, marks = figure_one(day, DRAWN_PARAMS)
            fig.canvas.draw()
            check_print_size(fig, "toy figure 1", FIG1_H_MAX)
            texts = _texts(fig)
            legend = [t.get_text() for t in fig.axes[1].get_legend().get_texts()]
        finally:
            plt.close("all")
    # the marks are the toy day's beliefs on the value of stopping there
    np.testing.assert_allclose(marks["before"], (2.1, day.never_buy_stop_value_bp), rtol=0, atol=1e-12)
    np.testing.assert_allclose(marks["after"], (-2.5, -1.0), rtol=0, atol=1e-9)
    assert [(a, b) for _, a, b in marks["switches"]] == [(-1, 0), (0, 1)]
    assert [signed(x * 1e4) for x, _, _ in marks["switches"]] == [MINUS + "2.64", "+0.64"]
    assert signed(marks["flat_start"] * 1e4) == "+2.64"
    assert marks["leave_bp"] == pytest.approx(1.0, abs=1e-12)  # going flat from long pays the trading cost
    # what a reader sees
    assert legend == ["long", "flat", "short", "best of the three"]  # more than one series: a legend
    for words in ("(a)", "4 March 2020, next-day price change: +45.0 bp", "(b)", "yesterday's position: long",
                  "free forecast: +3.00 bp", "belief mean: +2.10 bp", "buy A? yes, pays 0.1 bp",
                  f"sees A: {MINUS}150.00 bp", f"belief mean: {MINUS}2.70 bp",  # the belief between the two purchases
                  "buy B? yes, pays 0.1 bp", "sees B: +40.00 bp", f"belief mean: {MINUS}2.50 bp",
                  "never buy picks", "exact picks", "net utility: +44.80 bp", f"net utility: {MINUS}1.20 bp",
                  "before: +2.10", f"after: {MINUS}2.50", MINUS + "2.64", "+0.64",
                  "after going flat:\nlong only above +2.64", "flat: pays 1 bp\ntrading cost",
                  "belief mean of next-day price change (bp)", "expected utility (bp)"):
        assert words in texts, words
    assert texts.count("stop") == 2 and texts.count("long") >= 3 and texts.count("short") >= 3
    _no_forbidden_words(texts)


def test_figure_one_shows_a_forecast_that_was_declined():
    day = _toy_drawn_day(bought=("A",), seen_bp={"A": -150.0}, price_bp={"A": 0.1}, paid_bp=0.1,
                         after_bp={"A": -2.5}, after_var={"A": VAR_AFTER})
    with plt.rc_context(RC):
        try:
            fig, _ = figure_one(day, DRAWN_PARAMS)
            fig.canvas.draw()
            check_print_size(fig, "toy figure 1, one purchase", FIG1_H_MAX)
            texts = _texts(fig)
        finally:
            plt.close("all")
    assert "buy A? yes, pays 0.1 bp" in texts and "buy B? no" in texts
    assert not any(words.startswith("sees B") for words in texts)


def test_figure_one_refuses_a_day_its_layout_cannot_show():
    faults = {
        "outside the axes": {"mean_before_bp": 7.0},            # the marker would be right of the x-range
        "off the drawn curve": {"stop_value_bp": -0.5},         # the marker would float above the curve
        "labels differ": {"var_before": 1.70e-4},               # +0.70 before the purchases, +0.64 after
        "buys a forecast": {"bought": ()},                      # nothing to draw in panel (a)
    }
    with plt.rc_context(RC):
        for message, change in faults.items():
            try:
                with pytest.raises(AssertionError, match=message):
                    figure_one(_toy_drawn_day(**change), DRAWN_PARAMS)
            finally:
                plt.close("all")


def test_figure_two_passes_the_print_checks_with_one_scale_and_a_legend():
    with plt.rc_context(RC):
        try:
            fig = figure_two(_toy_runs())
            fig.canvas.draw()
            check_print_size(fig, "toy figure 2", FIG2_H_MAX)
            texts = _texts(fig)
            left, right = fig.axes
            limits = (left.get_ylim(), right.get_ylim())
            ticks = (list(left.get_yticks()), list(right.get_yticks()))
            legend = [t.get_text() for t in right.get_legend().get_texts()]
            # the zero line comes first, then one line per policy; matplotlib keeps the dash pattern it was given
            styles = [line._unscaled_dash_pattern for line in left.get_lines()[1:1 + len(CUMULATIVE_POLICIES)]]
        finally:
            plt.close("all")
    assert limits[0] == limits[1] == (-12600.0, 800.0)  # one y-scale for both panels
    assert ticks[0] == ticks[1] == [-12000.0, -8000.0, -4000.0, 0.0]
    # the scale is printed once, on the left panel
    assert [texts.count(label) for label in (MINUS + "12,000", MINUS + "8,000", MINUS + "4,000", "0")] == [1, 1, 1, 1]
    assert legend == ["exact (greedy within 1 bp of it)", "always buy", "random", "never buy (zero line)"]
    # a direct label at the end of each line in each panel; the legend repeats two of the names as they are
    assert [texts.count(name) for name in ("exact", "always buy", "random")] == [2, 3, 3]
    assert "λ = 1, less risk-averse" in texts and "λ = 5, more risk-averse" in texts
    assert "cumulative net utility\nminus never buy (bp)" in texts
    assert len(set(styles)) == len(CUMULATIVE_POLICIES)  # readable in grey: each line has its own dash pattern
    _no_forbidden_words(texts)


def test_figure_two_without_notes_keeps_only_lambda_in_the_panel_titles():
    with plt.rc_context(RC):
        try:
            fig = figure_two(_toy_runs(), notes=False)
            fig.canvas.draw()
            check_print_size(fig, "toy figure 2, no notes", FIG2_H_MAX)
            texts = _texts(fig)
        finally:
            plt.close("all")
    assert "λ = 1" in texts and "λ = 5" in texts and not any("risk-averse" in words for words in texts)


def test_figure_two_refuses_to_hide_greedy_when_it_is_visibly_apart_from_exact():
    with plt.rc_context(RC):
        try:
            with pytest.raises(AssertionError, match="greedy"):
                figure_two(_toy_runs(greedy_gap=500.0))
        finally:
            plt.close("all")


def test_figure_two_refuses_a_legend_that_would_cover_a_line():
    # the legend stands in the lower left of the last panel; here the lines of that panel fall as far as the first's
    with plt.rc_context(RC):
        try:
            with pytest.raises(AssertionError, match="legend of figure 2 would cover"):
                figure_two(_toy_runs(second_scale=1.0))
        finally:
            plt.close("all")


def test_figure_numbers_hold_what_the_figures_draw():
    day, runs = _toy_drawn_day(), _toy_runs()
    log = pd.DataFrame({"policy": ["optimal_voi"] * 4 + ["free_only"] * 4,
                        "purchases": ["A>B", "A", np.nan, "A>B"] + [np.nan] * 4})
    with plt.rc_context(RC):
        try:
            _, marks = figure_one(day, DRAWN_PARAMS)
        finally:
            plt.close("all")
    sheet = figure_numbers(log, day, DRAWN_PARAMS, marks, runs)
    assert sheet["fig1a.date"] == "2020-03-04" and sheet["fig1a.previous_position"] == "long"
    assert sheet["fig1a.belief_mean_before_bp"] == 2.1 and sheet["fig1a.next_day_price_change_bp"] == 45.0
    assert sheet["fig1a.forecast_A.belief_mean_after_bp"] == -2.7 and sheet["fig1a.forecast_B.seen_bp"] == 40.0
    # stopping after A the agent would have gone short, after B it goes flat (see _toy_drawn_day)
    assert sheet["fig1a.forecast_A.position_if_it_stopped"] == "short"
    assert sheet["fig1a.forecast_B.position_if_it_stopped"] == "flat"
    assert (sheet["fig1a.never_buy.position"], sheet["fig1a.exact.position"]) == ("long", "flat")
    assert (sheet["fig1a.never_buy.net_utility_bp"], sheet["fig1a.exact.net_utility_bp"]) == (44.8, -1.2)
    assert sheet["fig1a.days_with_the_same_purchases"] == 2 and sheet["fig1a.test_days"] == 4
    assert sheet["fig1b.flat_line_bp"] == pytest.approx(-1.0, abs=1e-12)
    # the switching points are stored for the belief variance after the purchases and before them
    after, before = sheet["fig1b.switch_flat_to_long_bp"], sheet["fig1b.switch_flat_to_long_before_purchases_bp"]
    assert before - after == pytest.approx((VAR_BEFORE - VAR_AFTER) * 1e4, rel=1e-3)  # lam = 1: it moves with lam x variance
    assert signed(after) == signed(before) == "+0.64"
    assert sheet["fig1b.long_from_flat_before_purchases_bp"] == pytest.approx(
        report_tables.long_entry_threshold(VAR_BEFORE, DRAWN_PARAMS) * 1e4, abs=1e-9)
    assert sheet["fig1b.after.distance_to_switching_point_bp"] == pytest.approx(
        min(abs(x * 1e4 + 2.5) for x, _, _ in marks["switches"]), abs=1e-12)
    assert sheet["fig1b.after.expected_utility_flat_bp"] == pytest.approx(-1.0, abs=1e-12)
    exact, random = runs[0]["series"]["optimal_voi"], runs[1]["series"]["random"]
    assert sheet["fig2.lam1.test_days"] == 1500
    assert sheet["fig2.lam1.exact.end_bp"] == exact.iloc[-1] == -10000.0
    assert sheet["fig2.lam1.exact.change_last_7_days_bp"] == exact.iloc[-1] - exact.iloc[-8]
    assert sheet["fig2.lam5.random.lowest_bp"] == random.min() == -400.0
    assert sheet["fig2.lam5.random.highest_bp"] == 0.0
    assert sheet["fig2.lam5.greedy_largest_gap_to_exact_bp"] == 0.3
    frame = sheet.frame()
    assert list(frame.columns) == list(Sheet.COLUMNS) and frame["key"].is_unique


# ---------------------------------------------------------------------- constants
def test_print_constants_respect_the_paper_limits():
    assert FIG_W == 5.5 and FIG1_H <= FIG1_H_MAX == 2.6 and FIG2_H <= FIG2_H_MAX == 2.2
    assert MIN_FONT == 7.0 and SMALL >= MIN_FONT and RC["font.size"] == 8.0
    assert RC["pdf.fonttype"] == 42
    # readable in grey: no two series share a dash pattern
    assert len({str(v) for v in POLICY_DASH.values()}) == len(POLICY_DASH) == len(CUMULATIVE_POLICIES)
    assert len({str(v) for v in POSITION_DASH.values()}) == len(POSITION_DASH) == 3


def test_the_traced_date_and_the_words_are_those_of_the_tables():
    # one definition for tables and figures: the figure script imports the very objects of the table script
    assert TRACE_DATE is report_tables.TRACED_DAY and pd.Timestamp(TRACE_DATE) == pd.Timestamp(TRACE_DATE).normalize()
    assert POLICY_WORDS is report_tables.PAPER_NAME and POSITION_WORDS is report_tables.POSITION
    assert {p: POLICY_WORDS[p] for p in ("free_only", "always_buy", "random", "myopic_voi", "optimal_voi")} == {
        "free_only": "never buy", "always_buy": "always buy", "random": "random", "myopic_voi": "greedy",
        "optimal_voi": "exact"}
    assert POSITION_WORDS == {-1: "short", 0: "flat", 1: "long"}
