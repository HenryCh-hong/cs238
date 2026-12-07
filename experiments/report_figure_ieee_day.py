"""The one-day figure of the report at the IEEE two-column size (7.14 in wide, 2.60 in tall; text block 516 pt).

    python -m experiments.report_figure_ieee_day --out <folder>

Cheap enough for the laptop: reads the saved replay log and its manifest only (no replay, no fitting).

Writes, into the output folder,
  fig_day.pdf / .png    (a) the decisions of the traced date (2015-09-10, risk weight 1): free forecast, the two
                            purchases, positions and net utility of never buy and of exact
                        (b) expected utility of short / flat / long against the belief mean when yesterday's
                            position was long, with the belief before (open circle) and after (filled circle)
                            the purchases

The drawing code is experiments.report_figures.figure_one, unchanged. Only its size constants are set, in memory
and for the duration of the run (FIG_W 5.5 -> 7.14, PANEL_A_W 2.95 -> 3.15, FIG1_H = FIG1_H_MAX = 2.6); fonts stay
8 / 7.5 pt. experiments/report_figures.py and its outputs (fig1_one_day.*) are not touched.

Checks, all before anything is written:
  * check_traced_day: the logged positions and stop values follow from the logged beliefs;
  * every text of the figure that holds a digit (tick labels aside) must be one of the labels built from the
    published rows fig1a.* / fig1b.* of final_report/figures/figure_numbers.csv, and each of those labels must
    be in the figure;
  * check_print_size: width exactly 7.14 in, height at most 2.60 in, no text under 7 pt, nothing outside the
    page, no overlapping texts.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import experiments.report_figures as rf  # noqa: E402
from src.config import resolve  # noqa: E402

NAME = "fig_day"
IEEE_FIG_W = 7.14     # inches: the IEEE text block is 516 pt = 7.140 in
IEEE_PANEL_A_W = 3.15  # inches of the figure given to panel (a)
IEEE_FIG_H = 2.6      # inches: the smallest height at which the box chain of panel (a) passes its gap check
PUBLISHED = resolve("../final_report/figures/figure_numbers.csv")  # the numbers of the verified figure 1
MATCH_TOL_BP = 1e-6   # a value of this run must equal the published one this closely


@contextmanager
def ieee_size():
    """Set the size constants of experiments.report_figures for this run only, and put them back afterwards."""
    old = (rf.FIG_W, rf.PANEL_A_W, rf.FIG1_H, rf.FIG1_H_MAX)
    rf.FIG_W, rf.PANEL_A_W, rf.FIG1_H, rf.FIG1_H_MAX = IEEE_FIG_W, IEEE_PANEL_A_W, IEEE_FIG_H, IEEE_FIG_H
    try:
        yield
    finally:
        rf.FIG_W, rf.PANEL_A_W, rf.FIG1_H, rf.FIG1_H_MAX = old


def expected_labels(day: rf.TracedDay, marks: dict) -> list[tuple[str, str]]:
    """(published key, label the figure must show) pairs, the labels built from the PUBLISHED values.

    Each value of this run is first compared with the published one (MATCH_TOL_BP); the label is then formatted
    from the published value with the formats of experiments.report_figures, so a figure that shows it shows the
    published number at the printed precision.
    """
    rf._require(PUBLISHED.exists(), f"{PUBLISHED} is missing: the published figure numbers cannot be checked")
    pub = pd.read_csv(PUBLISHED).set_index("key")["value"]
    signed = rf.signed

    def number(key: str, got: float) -> float:
        want = float(pub[key])
        ok = abs(got - want) <= MATCH_TOL_BP
        print(f"  {key:44s} this run {got:+.6f}   published {want:+.6f} -> {'OK' if ok else 'MISMATCH'}")
        rf._require(ok, f"{key}: this run gives {got}, figure_numbers.csv has {want}")
        return want

    def word(key: str, got: str) -> str:
        want = str(pub[key])
        print(f"  {key:44s} this run {got:>9s}   published {want:>9s} -> {'OK' if got == want else 'MISMATCH'}")
        rf._require(got == want, f"{key}: this run gives {got!r}, figure_numbers.csv has {want!r}")
        return want

    rf._require(day.bought == ("A", "B"), f"the traced date buys {day.bought}, not A then B as published")
    rf._require(len(marks["switches"]) == 2 and marks["flat_start"] is not None,
                f"panel (b) marks {marks['switches']} / {marks['flat_start']}, not two switching points and a "
                "threshold from flat as published")
    date = word("fig1a.date", str(day.date.date()))
    rf._require(date == rf.TRACE_DATE, f"published date {date} is not the traced date {rf.TRACE_DATE}")
    prev = word("fig1a.previous_position", rf.POSITION_WORDS[day.q_prev])
    word("fig1a.never_buy.position", rf.POSITION_WORDS[day.never_buy_q])  # drawn as the filled chip, not as text
    word("fig1a.exact.position", rf.POSITION_WORDS[day.q])
    (s_lo, _, _), (s_hi, _, _) = marks["switches"]
    leave = -number("fig1b.flat_line_bp", -marks["leave_bp"])
    out = [
        ("fig1a.next_day_price_change_bp",
         f"{day.date.day} {day.date:%B %Y}, next-day price change: "
         f"{signed(number('fig1a.next_day_price_change_bp', day.next_day_bp), 1)} bp"),
        ("fig1a.previous_position", f"yesterday's position: {prev}"),
        ("fig1a.free_forecast_bp", f"free forecast: {signed(number('fig1a.free_forecast_bp', day.free_forecast_bp))} bp"),
        ("fig1a.belief_mean_before_bp",
         f"belief mean: {signed(number('fig1a.belief_mean_before_bp', day.mean_before_bp))} bp"),
    ]
    for j in day.bought:
        out += [
            (f"fig1a.forecast_{j}.price_bp",
             f"buy {j}? yes, pays {number(f'fig1a.forecast_{j}.price_bp', day.price_bp[j]):g} bp"),
            (f"fig1a.forecast_{j}.seen_bp", f"sees {j}: {signed(number(f'fig1a.forecast_{j}.seen_bp', day.seen_bp[j]))} bp"),
            (f"fig1a.forecast_{j}.belief_mean_after_bp",
             f"belief mean: {signed(number(f'fig1a.forecast_{j}.belief_mean_after_bp', day.after_bp[j]))} bp"),
        ]
    out += [
        ("fig1a.never_buy.net_utility_bp",
         f"net utility: {signed(number('fig1a.never_buy.net_utility_bp', day.never_buy_net_bp))} bp"),
        ("fig1a.exact.net_utility_bp", f"net utility: {signed(number('fig1a.exact.net_utility_bp', day.net_bp))} bp"),
        ("fig1b.switch_short_to_flat_bp", signed(number("fig1b.switch_short_to_flat_bp", s_lo * rf.BP))),
        ("fig1b.switch_flat_to_long_bp", signed(number("fig1b.switch_flat_to_long_bp", s_hi * rf.BP))),
        ("fig1b.long_from_flat_bp",
         f"after going flat:\nlong only above {signed(number('fig1b.long_from_flat_bp', marks['flat_start'] * rf.BP))}"),
        ("fig1b.before.belief_mean_bp", f"before: {signed(number('fig1b.before.belief_mean_bp', marks['before'][0]))}"),
        ("fig1b.after.belief_mean_bp", f"after: {signed(number('fig1b.after.belief_mean_bp', marks['after'][0]))}"),
        ("fig1b.flat_line_bp", f"{rf.POSITION_WORDS[0]}: pays {leave:g} bp\ntrading cost"),
    ]
    return out


def check_drawn_numbers(fig, day: rf.TracedDay, marks: dict) -> None:
    """Every number the figure shows is a published one, and every published label is shown."""
    print(f"=== numbers of {NAME} against {PUBLISHED.name} (nothing is written unless all agree) ===")
    labels = expected_labels(day, marks)
    ticks = rf._tick_labels(fig)
    texts = [t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and id(t) not in ticks]
    for key, label in labels:
        shown = label in texts
        print(f"  drawn {label!r:62s} <- {key}: {'in the figure' if shown else 'NOT IN THE FIGURE'}")
        rf._require(shown, f"the figure does not show {label!r} ({key})")
    known = {label for _, label in labels}
    stray = [t for t in texts if any(ch.isdigit() for ch in t) and t not in known]
    print(f"  texts with a digit that are not a published label: {stray or 'none'}")
    rf._require(not stray, f"the figure shows numbers that are not in figure_numbers.csv: {stray}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="output folder (created if missing)")
    out = resolve(ap.parse_args(argv).out)
    with ieee_size(), plt.rc_context(rf.RC):
        log, params, _ = rf.load(rf.TRACE_TAG)
        day = rf.trace_day(log, rf.TRACE_DATE, rf.TRACE_POLICY, rf.load_prices_bp(rf.TRACE_TAG),
                           rf.fitted_model(rf.TRACE_TAG))
        rf.check_traced_day(day, params)
        rf.print_traced_day(day, params)
        # the intermediate position (if exact had stopped after the first purchase), checked against the published row
        pub = pd.read_csv(PUBLISHED).set_index("key")["value"]
        stops = {j: rf.stop_position_after(day, j, params) for j in day.bought}
        for j, q in stops.items():
            want = str(pub[f"fig1a.forecast_{j}.position_if_it_stopped"])
            print(f"  fig1a.forecast_{j}.position_if_it_stopped this run {rf.POSITION_WORDS[q]}  published {want}")
            rf._require(rf.POSITION_WORDS[q] == want, f"position if it stopped after {j}: {q} vs published {want}")
        rf.STOP_POSITIONS = stops
        fig, marks = rf.figure_one(day, params)
        try:
            rf.print_figure_one_b(day, params, marks)
            fig.canvas.draw()
            check_drawn_numbers(fig, day, marks)
            print("=== print-size check (nothing is written unless it passes) ===")
            rf.check_print_size(fig, NAME, IEEE_FIG_H)
            out.mkdir(parents=True, exist_ok=True)
            fig.savefig(out / f"{NAME}.pdf", metadata={"CreationDate": None, "ModDate": None})
            fig.savefig(out / f"{NAME}.png", dpi=300)
            print(f"  wrote {out / (NAME + '.pdf')} and .png")
        finally:
            plt.close(fig)
            rf.STOP_POSITIONS = None


if __name__ == "__main__":
    main()
