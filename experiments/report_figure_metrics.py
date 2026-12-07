"""Figure 2 of the final report: the two metrics at lambda = 1, at print size (5.5 in wide, FIG_H tall).

    python -m experiments.report_figure_metrics --out <folder>     (default: results/figures/report)

Cheap enough for the laptop: reads saved files only (no replay, no fitting).

Writes, into the output folder,
  fig2_metrics.pdf / .png     (a) Metric 1: running sum over the test dates of (policy - never buy) net utility,
                                  each policy on its own position path (exact, always buy, random; greedy is
                                  within 1 bp of exact and not drawn)
                              (b) Metric 2: running sums of the predicted and the realized gain of exact over
                                  never buy, both starting every day from never buy's previous position
  fig2_metrics_numbers.csv    every number the figure draws, in the columns of numbers_sheet.csv

Sources: results/logs/exp1_lam1_log.csv.gz and results/tables/exp1_lam1_paired.csv (panel a, through
experiments.report_figures.load_cumulative, which checks the line ends against the paired table);
results/tables/exp2_counterfactuals_lam1.csv.gz and results/tables/exp2_voi_calibration.csv (panel b: the
means of both lines are checked against the published calibration row before anything is drawn).

The older two-panel figure (lambda = 1 and lambda = 5, Metric 1 only) is still made by
experiments/report_figures.py as fig2_cumulative; this script does not touch it.
"""
from __future__ import annotations

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.report_figures import (  # noqa: E402
    BP, CUMULATIVE_POLICIES, END_PAD, FIG_W, GRID, INK, INK2, POLICY_COLORS, POLICY_DASH,
    POLICY_WIDTH, POLICY_WORDS, RC, SMALL, TABLES, TRACE_POLICY, _require, _tag, axis_ticks, check_print_size,
    load_cumulative, spread_labels, thousands)
from experiments.report_tables import Sheet  # noqa: E402
from src.config import resolve  # noqa: E402

TAG = "exp1_lam1"
CF_FILE = "exp2_counterfactuals_lam1.csv.gz"
CAL_ARM = "full_optimal_policy(net)"
TICK_STEP_BP = 4000.0
FIG_H = 1.85  # inches; included at the full text width, so the fonts print at their nominal size
PRED_COLOR, PRED_DASH, PRED_WIDTH = INK2, (0, (4.0, 2.0)), 1.25
REAL_COLOR, REAL_DASH, REAL_WIDTH = POLICY_COLORS[TRACE_POLICY], "-", POLICY_WIDTH[TRACE_POLICY]


def load_same_start(dates: pd.DatetimeIndex) -> dict:
    """Running sums (bp) of the predicted and realized gain of exact over never buy, same start, lambda = 1."""
    cf = pd.read_csv(TABLES / CF_FILE, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    _require(not cf[["pred_full_opt", "real_full_opt"]].isna().any().any(), f"{CF_FILE} has missing values")
    _require(len(cf) == len(dates) and bool((cf["date"].to_numpy() == dates.to_numpy()).all()),
             f"{CF_FILE} does not cover the dates of {TAG}_log.csv.gz once each")
    _require(bool((cf["lam"] == 1.0).all()), f"{CF_FILE} is not lambda = 1")
    pred = pd.Series(cf["pred_full_opt"].to_numpy() * BP, index=dates)
    real = pd.Series(cf["real_full_opt"].to_numpy() * BP, index=dates)
    cal = pd.read_csv(TABLES / "exp2_voi_calibration.csv")
    row = cal[(cal["arm"] == CAL_ARM) & (cal["lam"] == 1.0)]
    _require(len(row) == 1, f"exp2_voi_calibration.csv has no single {CAL_ARM} row for lambda = 1")
    row = row.iloc[0]
    for name, s, col in (("predicted", pred, "pred_mean_bp"), ("realized", real, "real_mean_bp")):
        ok = abs(float(s.mean()) - float(row[col])) < 1e-9
        print(f"  {name:9s} gain: mean {s.mean():+.6f} bp/day vs exp2_voi_calibration.csv {col} {float(row[col]):+.6f}"
              f" -> {'OK' if ok else 'MISMATCH'}; sum {s.sum():+,.1f} bp")
        _require(ok, f"{name} mean {s.mean()} != published {row[col]}")
    return {"pred": pred.cumsum(), "real": real.cumsum(), "n": len(cf)}


def _end_labels(ax, w: float, items, bp_per_inch: float) -> None:
    """Direct labels at the right end of each line: (name, end value) pairs, spread so they do not touch."""
    ends = [y for _, y in items]
    ys = spread_labels(ends, (SMALL * 1.22 / 72) * bp_per_inch)
    x_end = 1.0 / (1.0 + END_PAD)
    for (name, y_end), y_lab in zip(items, ys):
        ax.plot([x_end, 1.0 + 0.02 / w, 1.0 + 0.075 / w], [y_end, y_end, y_lab], color=INK2, lw=0.5,
                transform=ax.get_yaxis_transform(), clip_on=False, zorder=5, solid_capstyle="butt")
        ax.plot([x_end], [y_end], marker="o", markersize=2.6, markerfacecolor=INK2, markeredgecolor="white",
                markeredgewidth=0.4, transform=ax.get_yaxis_transform(), clip_on=False, zorder=6)
        ax.text(1.0 + 0.10 / w, y_lab, name, transform=ax.get_yaxis_transform(), fontsize=SMALL,
                va="center_baseline", ha="left", clip_on=False)
        print(f"    end label '{name}' at {y_lab:+.0f} bp for a line ending at {y_end:+.1f} bp")


def figure(run: dict, gain: dict):
    panel_a = {pol: run["series"][pol] for pol in CUMULATIVE_POLICIES}
    panel_b = {"pred": gain["pred"], "real": gain["real"]}
    every = list(panel_a.values()) + list(panel_b.values())
    lo, hi = min(float(s.min()) for s in every), max(float(s.max()) for s in every)
    y_lo, y_hi = math.floor(lo / TICK_STEP_BP) * TICK_STEP_BP - 600.0, max(hi, 0.0) + 800.0
    ticks = axis_ticks(y_lo, y_hi, TICK_STEP_BP)
    _require(len(ticks) >= 2 and 0.0 in ticks, f"y ticks {ticks} do not show the scale and the zero line")
    left, gutter, right_pad, bottom, top = 0.78, 0.30, 0.66, 0.24, FIG_H - 0.22
    w = (FIG_W - left - gutter - 2 * right_pad) / 2
    h = top - bottom
    bp_per_inch = (y_hi - y_lo) / h
    print(f"=== figure 2 (metrics) layout: shared y-range {y_lo:,.0f} to {y_hi:,.0f} bp, "
          f"ticks {[thousands(t) for t in ticks]} ===")
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    axes = []
    for k in range(2):
        x0 = left + k * (w + right_pad + gutter)
        ax = fig.add_axes([x0 / FIG_W, bottom / FIG_H, w / FIG_W, h / FIG_H])
        axes.append(ax)
        dates = run["series"][TRACE_POLICY].index
        ax.axhline(0.0, color=INK, lw=0.6, zorder=2)
        ax.set_yticks(ticks)
        ax.set_xlim(dates[0], dates[-1] + (dates[-1] - dates[0]) * END_PAD)
        ax.set_ylim(y_lo, y_hi)
        ax.yaxis.set_major_formatter(lambda val, _pos: thousands(val))
        ax.xaxis.set_major_locator(mdates.YearLocator(base=3))
        ax.xaxis.set_minor_locator(mdates.YearLocator(base=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.grid(True, axis="both", which="major", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        if k:
            ax.tick_params(axis="y", left=False, labelleft=False)
        else:
            ax.set_ylabel("cumulative difference\nfrom never buy (bp)", linespacing=1.15)

    ax = axes[0]
    print("  panel (a): Metric 1, own paths")
    for pol, s in panel_a.items():
        _require(y_lo < float(s.min()) and float(s.max()) < y_hi, f"{pol} leaves the y-range")
        ax.plot(s.index, s.to_numpy(), color=POLICY_COLORS[pol], lw=POLICY_WIDTH[pol], linestyle=POLICY_DASH[pol],
                zorder=4 if pol == TRACE_POLICY else 3)
    _end_labels(ax, w, [(POLICY_WORDS[p], float(s.iloc[-1])) for p, s in panel_a.items()], bp_per_inch)
    _tag(ax, 0.0, 1.0 + 0.19 / h, "(a)", "each policy on its own path", ax.transAxes)

    ax = axes[1]
    print("  panel (b): Metric 2, same start")
    for key, color, dash, lw, z in (("pred", PRED_COLOR, PRED_DASH, PRED_WIDTH, 3), ("real", REAL_COLOR, REAL_DASH,
                                                                                    REAL_WIDTH, 4)):
        s = panel_b[key]
        _require(y_lo < float(s.min()) and float(s.max()) < y_hi, f"{key} leaves the y-range")
        ax.plot(s.index, s.to_numpy(), color=color, lw=lw, linestyle=dash, zorder=z)
    _end_labels(ax, w, [("predicted", float(panel_b["pred"].iloc[-1])), ("realized", float(panel_b["real"].iloc[-1]))],
                bp_per_inch)
    _tag(ax, 0.0, 1.0 + 0.19 / h, "(b)", "exact, same start", ax.transAxes)
    return fig


def numbers(run: dict, gain: dict) -> Sheet:
    sheet = Sheet()
    log_src = f"results/logs/{TAG}_log.csv.gz"
    cf_src = f"results/tables/{CF_FILE}"
    for pol in CUMULATIVE_POLICIES:
        s, name = run["series"][pol], POLICY_WORDS[pol]
        k = f"fig2m.a.{name.replace(' ', '_')}"
        line = f"running sum over the test dates of (net_utility of {pol} - net_utility of free_only) x 1e4"
        sheet.add(f"{k}.end_bp", float(s.iloc[-1]), "bp", f"Figure 2a, lambda = 1: where the {name} line ends "
                  f"({s.index[-1].date()})", log_src, f"last value of the {line}; equals n x mean_diff_bp of "
                  f"{TAG}_paired.csv (checked)")
        sheet.add(f"{k}.lowest_bp", float(s.min()), "bp", f"Figure 2a, lambda = 1: lowest point of the {name} line, on "
                  f"{s.idxmin().date()}", log_src, f"minimum of the {line}")
        sheet.add(f"{k}.highest_bp", float(s.max()), "bp", f"Figure 2a, lambda = 1: highest point of the {name} line, "
                  f"on {s.idxmax().date()}", log_src, f"maximum of the {line}")
    sheet.add("fig2m.a.greedy_largest_gap_to_exact_bp", run["greedy_gap"], "bp", "Figure 2a, lambda = 1: largest "
              "distance between the greedy line (not drawn) and the exact line on any date", log_src,
              "maximum over dates of |cumulative greedy - cumulative exact|")
    for key, col, name in (("pred", "pred_full_opt", "predicted"), ("real", "real_full_opt", "realized")):
        s = gain[key]
        line = f"running sum over the test dates of {col} x 1e4"
        sheet.add(f"fig2m.b.{name}.end_bp", float(s.iloc[-1]), "bp", f"Figure 2b, lambda = 1: where the {name} gain "
                  f"line ends ({s.index[-1].date()})", cf_src, f"last value of the {line}; its mean per day equals "
                  "the published value in exp2_voi_calibration.csv (checked)")
        sheet.add(f"fig2m.b.{name}.lowest_bp", float(s.min()), "bp", f"Figure 2b, lambda = 1: lowest point of the "
                  f"{name} gain line, on {s.idxmin().date()}", cf_src, f"minimum of the {line}")
        sheet.add(f"fig2m.b.{name}.highest_bp", float(s.max()), "bp", f"Figure 2b, lambda = 1: highest point of the "
                  f"{name} gain line, on {s.idxmax().date()}", cf_src, f"maximum of the {line}")
    return sheet


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/figures/report", help="output folder (created if missing)")
    out = resolve(ap.parse_args(argv).out)
    with plt.rc_context(RC):
        run = load_cumulative(TAG)
        gain = load_same_start(run["series"][TRACE_POLICY].index)
        fig = figure(run, gain)
        sheet = numbers(run, gain)
        try:
            print("=== print-size check (nothing is written unless it passes) ===")
            fig.canvas.draw()
            check_print_size(fig, "fig2_metrics", FIG_H)
            out.mkdir(parents=True, exist_ok=True)
            fig.savefig(out / "fig2_metrics.pdf", metadata={"CreationDate": None, "ModDate": None})
            fig.savefig(out / "fig2_metrics.png", dpi=300)
            sheet.frame().to_csv(out / "fig2_metrics_numbers.csv", index=False)
            print(f"  wrote {out / 'fig2_metrics.pdf'}, .png and fig2_metrics_numbers.csv ({len(sheet)} rows)")
        finally:
            plt.close(fig)


if __name__ == "__main__":
    main()
