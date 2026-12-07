"""The two metrics at lambda = 1 as two stacked panels at the IEEE column width (3.48 in wide, 2.90 in tall).

    python -m experiments.report_figure_ieee_metrics --out <folder>

Cheap enough for the laptop: reads saved files only (no replay, no fitting).

Writes, into the output folder,
  fig_metrics.pdf / .png   (a) Metric 1: running sum over the test dates of (policy - never buy) net utility,
                               each policy on its own positions (always buy, random, exact; greedy stays
                               within 1 bp of exact and is not drawn)
                           (b) Metric 2: running sums of the predicted and the realized gain of exact over
                               never buy, both starting every day from never buy's previous position

The data, colours, dash patterns, line widths, y-scale and end labels are those of
experiments/report_figure_metrics.py (figure 2 of the single-column report); only the arrangement differs: the
panels are stacked and share the date axis. Neither that script, experiments/report_figures.py, nor their outputs
(fig2_metrics.*) are touched: the width constant of experiments.report_figures is set in memory for the duration
of the run, because its check_print_size compares against it.

Sources: results/logs/exp1_lam1_log.csv.gz and results/tables/exp1_lam1_paired.csv (panel a, through
experiments.report_figures.load_cumulative, which checks the line ends against the paired table);
results/tables/exp2_counterfactuals_lam1.csv.gz and results/tables/exp2_voi_calibration.csv (panel b, through
experiments.report_figure_metrics.load_same_start, which checks the means of both lines against the published
calibration row).

Checks, all before anything is written:
  * the five line ends equal the rows *.end_bp of final_report/figures/fig2_metrics_numbers.csv to 0.05 bp;
  * the predicted line ends above zero and the realized line below it (the caption of the report says so);
  * check_print_size: width exactly 3.48 in, height at most 2.90 in, no text under 7 pt, nothing outside the
    page, no overlapping texts.
"""
from __future__ import annotations

import argparse
import math
from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import experiments.report_figure_metrics as fm  # noqa: E402
import experiments.report_figures as rf  # noqa: E402
from src.config import resolve  # noqa: E402

NAME = "fig_metrics"
FIG_W = 3.48     # inches: the IEEE column is 252 pt = 3.487 in
PANEL_H = 1.05   # inches: height of each of the two panels
LEFT, RIGHT_PAD, BOTTOM, TAG_H, GAP = 0.74, 0.70, 0.24, 0.22, 0.12  # inches
FIG_H = BOTTOM + PANEL_H + GAP + TAG_H + PANEL_H + TAG_H  # 2.90 in
TITLE_A = "Metric 1, own path: each policy vs. never buy"
TITLE_B = "Metric 2, same start: exact vs. never buy"
PUBLISHED = resolve("../final_report/figures/fig2_metrics_numbers.csv")  # the numbers of the verified figure 2
END_TOL_BP = 0.05  # a line end must equal the published one this closely


@contextmanager
def ieee_width():
    """Set the width constant of experiments.report_figures for this run only, and put it back afterwards."""
    old = rf.FIG_W
    rf.FIG_W = FIG_W
    try:
        yield
    finally:
        rf.FIG_W = old


def check_line_ends(run: dict, gain: dict) -> None:
    """The ends of the five drawn lines against the published numbers of figure 2 (metrics)."""
    rf._require(PUBLISHED.exists(), f"{PUBLISHED} is missing: the published line ends cannot be checked")
    pub = pd.read_csv(PUBLISHED).set_index("key")["value"]
    ends = {f"fig2m.a.{rf.POLICY_WORDS[pol].replace(' ', '_')}.end_bp": float(run["series"][pol].iloc[-1])
            for pol in rf.CUMULATIVE_POLICIES}
    ends["fig2m.b.predicted.end_bp"] = float(gain["pred"].iloc[-1])
    ends["fig2m.b.realized.end_bp"] = float(gain["real"].iloc[-1])
    print(f"=== line ends of {NAME} against {PUBLISHED.name} (nothing is written unless all agree) ===")
    for key, got in ends.items():
        want = float(pub[key])
        ok = abs(got - want) <= END_TOL_BP
        print(f"  {key:28s} this run {got:+12,.1f} bp   published {want:+12,.1f} bp -> {'OK' if ok else 'MISMATCH'}")
        rf._require(ok, f"{key}: the line ends at {got} bp, {PUBLISHED.name} has {want} bp")
    pred_end, real_end = ends["fig2m.b.predicted.end_bp"], ends["fig2m.b.realized.end_bp"]
    print(f"  panel (b): predicted ends {'above' if pred_end > 0 else 'NOT ABOVE'} zero, "
          f"realized ends {'below' if real_end < 0 else 'NOT BELOW'} zero")
    rf._require(pred_end > 0 > real_end, "panel (b): predicted must end above zero and realized below it")
    print(f"  greedy is not drawn: it stays within {run['greedy_gap']:.4f} bp of exact on every date")
    rf._require(run["greedy_gap"] < 1.0, "greedy leaves exact by 1 bp or more: it must then be drawn")


def figure(run: dict, gain: dict):
    panel_a = {pol: run["series"][pol] for pol in rf.CUMULATIVE_POLICIES}
    panel_b = {"pred": gain["pred"], "real": gain["real"]}
    every = list(panel_a.values()) + list(panel_b.values())
    lo, hi = min(float(s.min()) for s in every), max(float(s.max()) for s in every)
    step = fm.TICK_STEP_BP
    y_lo, y_hi = math.floor(lo / step) * step - 600.0, max(hi, 0.0) + 800.0
    ticks = rf.axis_ticks(y_lo, y_hi, step)
    rf._require(len(ticks) >= 2 and 0.0 in ticks, f"y ticks {ticks} do not show the scale and the zero line")
    left, right_pad, bottom, tag_h, gap = LEFT, RIGHT_PAD, BOTTOM, TAG_H, GAP
    w = FIG_W - left - right_pad
    h = PANEL_H
    fig_h = bottom + h + gap + tag_h + h + tag_h
    bp_per_inch = (y_hi - y_lo) / h
    print(f"=== {NAME} layout: {FIG_W} x {fig_h:.2f} in, two panels of {w:.2f} x {h:.2f} in, shared y-range "
          f"{y_lo:,.0f} to {y_hi:,.0f} bp, ticks {[rf.thousands(t) for t in ticks]} ===")
    fig = plt.figure(figsize=(FIG_W, fig_h))
    axes = []
    for k in range(2):  # k = 0 is the top panel (a)
        y0 = bottom + (1 - k) * (h + gap + tag_h)
        ax = fig.add_axes([left / FIG_W, y0 / fig_h, w / FIG_W, h / fig_h])
        axes.append(ax)
        dates = run["series"][rf.TRACE_POLICY].index
        ax.axhline(0.0, color=rf.INK, lw=0.6, zorder=2)
        ax.set_yticks(ticks)
        ax.set_xlim(dates[0], dates[-1] + (dates[-1] - dates[0]) * rf.END_PAD)
        ax.set_ylim(y_lo, y_hi)
        ax.yaxis.set_major_formatter(lambda val, _pos: rf.thousands(val))
        ax.xaxis.set_major_locator(mdates.YearLocator(base=2))
        ax.xaxis.set_minor_locator(mdates.YearLocator(base=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.grid(True, axis="both", which="major", color=rf.GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        if k == 0:
            ax.tick_params(axis="x", labelbottom=False)
    fig.text(0.012, (bottom + h + (gap + tag_h) / 2) / fig_h, "cumulative utility difference (bp)", rotation=90,
             va="center", ha="left", fontsize=rf.FONT)

    ax = axes[0]
    print("  panel (a): Metric 1, each policy on its own positions")
    for pol, s in panel_a.items():
        rf._require(y_lo < float(s.min()) and float(s.max()) < y_hi, f"{pol} leaves the y-range")
        ax.plot(s.index, s.to_numpy(), color=rf.POLICY_COLORS[pol], lw=rf.POLICY_WIDTH[pol], linestyle=rf.POLICY_DASH[pol],
                zorder=4 if pol == rf.TRACE_POLICY else 3)
    fm._end_labels(ax, w, [(rf.POLICY_WORDS[p], float(s.iloc[-1])) for p, s in panel_a.items()], bp_per_inch)
    rf._tag(ax, 0.0, 1.0 + 0.19 / h, "(a)", TITLE_A, ax.transAxes)

    ax = axes[1]
    print("  panel (b): Metric 2, exact, same-start comparison")
    for key, color, dash, lw, z in (("pred", fm.PRED_COLOR, fm.PRED_DASH, fm.PRED_WIDTH, 3),
                                    ("real", fm.REAL_COLOR, fm.REAL_DASH, fm.REAL_WIDTH, 4)):
        s = panel_b[key]
        rf._require(y_lo < float(s.min()) and float(s.max()) < y_hi, f"{key} leaves the y-range")
        ax.plot(s.index, s.to_numpy(), color=color, lw=lw, linestyle=dash, zorder=z)
    fm._end_labels(ax, w, [("predicted", float(panel_b["pred"].iloc[-1])), ("realized", float(panel_b["real"].iloc[-1]))],
                   bp_per_inch)
    rf._tag(ax, 0.0, 1.0 + 0.19 / h, "(b)", TITLE_B, ax.transAxes)
    return fig, fig_h


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="output folder (created if missing)")
    out = resolve(ap.parse_args(argv).out)
    with ieee_width(), plt.rc_context(rf.RC):
        run = rf.load_cumulative(fm.TAG)
        gain = fm.load_same_start(run["series"][rf.TRACE_POLICY].index)
        check_line_ends(run, gain)
        fig, fig_h = figure(run, gain)
        try:
            print("=== print-size check (nothing is written unless it passes) ===")
            fig.canvas.draw()
            rf._require(abs(fig_h - FIG_H) < 1e-9, f"the figure is {fig_h} in tall, not {FIG_H}")
            rf.check_print_size(fig, NAME, fig_h)
            out.mkdir(parents=True, exist_ok=True)
            fig.savefig(out / f"{NAME}.pdf", metadata={"CreationDate": None, "ModDate": None})
            fig.savefig(out / f"{NAME}.png", dpi=300)
            print(f"  wrote {out / (NAME + '.pdf')} and .png")
        finally:
            plt.close(fig)


if __name__ == "__main__":
    main()
