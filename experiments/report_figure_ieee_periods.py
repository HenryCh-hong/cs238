"""Appendix figure at the IEEE column width (3.48 x 1.75 in): forecast correlations in the fit and the test period.

    python -m experiments.report_figure_ieee_periods --out <folder>

Reads one file only, final_report/tables/numbers_sheet.csv; nothing is recomputed (no replay, no fitting).

Writes, into the output folder,
  fig_periods.pdf / .png     three rows (free forecast y0: correlation with r; forecasts A and B: partial
                             correlation with r given y0), each with an open dot for the fit period (1999-2014)
                             and a filled dot for the test period (2015-2026) on a bar that spans the 95%
                             block-bootstrap interval (21-day blocks)
  fig_periods_numbers.csv    the eighteen values drawn, in the columns of numbers_sheet.csv

For period in (fit, test) and name in (corr_y0_r, pcorr_A, pcorr_B) the sheet keys are tab3.{period}.{name} (the
estimate printed in Table III of the report), tab3.{period}.{name}_ci_lo_block and tab3.{period}.{name}_ci_hi_block
(the interval ends, which are drawn only).

Checks, all before anything is written:
  * the eighteen values equal the table EXPECTED below at three decimals;
  * what the caption of the report states: for forecasts A and B the bar contains zero in both periods; for the
    free forecast the fit-period bar contains zero and the test-period bar does not;
  * check_print_size of experiments.report_figures: width exactly 3.48 in, height at most 1.75 in, no text under
    7 pt, nothing outside the page, no overlapping texts (its width constant is set in memory for the run);
  * the row labels are tick labels, which that check leaves out: they must not touch each other or the axes.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import experiments.report_figures as rf  # noqa: E402
from experiments.report_tables import Sheet  # noqa: E402
from src.config import resolve  # noqa: E402

NAME = "fig_periods"
FIG_W, FIG_H = 3.48, 1.75  # inches: the IEEE column is 252 pt = 3.487 in
LEFT, RIGHT, BOTTOM, TOP = 1.42, 0.08, 0.36, 0.26  # margins around the axes, inches
SHEET = resolve("../final_report/tables/numbers_sheet.csv")
SHEET_NAME = "final_report/tables/numbers_sheet.csv"
ROWS = (("corr_y0_r", "free forecast $y_0$:\ncorrelation with $r$",
         "correlation of the free forecast y0 with r"),
        ("pcorr_A", "forecast A: partial\ncorrelation with $r$ given $y_0$",
         "partial correlation of forecast A with r given y0"),
        ("pcorr_B", "forecast B: partial\ncorrelation with $r$ given $y_0$",
         "partial correlation of forecast B with r given y0"))
# period -> (vertical offset of its mark within a row, face colour of its dot, legend entry)
PERIODS = {"fit": (+0.17, "white", "fit period, 1999–2014"), "test": (-0.17, rf.INK, "test period, 2015–2026")}
PARTS = (("", "estimate"), ("_ci_lo_block", "lower end of the 95% block-bootstrap interval (21-day blocks)"),
         ("_ci_hi_block", "upper end of the 95% block-bootstrap interval (21-day blocks)"))
X_RANGE, X_TICKS = (-0.16, 0.24), (-0.1, 0.0, 0.1, 0.2)
# (estimate, lower end, upper end) at three decimals; the estimates are those printed in Table III
EXPECTED = {
    ("corr_y0_r", "fit"): ("+0.028", "-0.005", "+0.062"), ("corr_y0_r", "test"): ("+0.082", "+0.034", "+0.124"),
    ("pcorr_A", "fit"): ("+0.030", "-0.019", "+0.081"), ("pcorr_A", "test"): ("-0.043", "-0.133", "+0.045"),
    ("pcorr_B", "fit"): ("+0.013", "-0.046", "+0.074"), ("pcorr_B", "test"): ("+0.104", "-0.012", "+0.212"),
}
# does the 95% interval contain zero? (what the caption of the report states)
CONTAINS_ZERO = {("corr_y0_r", "fit"): True, ("corr_y0_r", "test"): False, ("pcorr_A", "fit"): True,
                 ("pcorr_A", "test"): True, ("pcorr_B", "fit"): True, ("pcorr_B", "test"): True}


@contextmanager
def ieee_width():
    """Set the width constant of experiments.report_figures for this run only, and put it back afterwards."""
    old = rf.FIG_W
    rf.FIG_W = FIG_W
    try:
        yield
    finally:
        rf.FIG_W = old


def load_values() -> dict[tuple[str, str], tuple[float, float, float]]:
    """(name, period) -> (estimate, lower end, upper end), read from the numbers sheet and checked."""
    rf._require(SHEET.exists(), f"{SHEET} is missing")
    frame = pd.read_csv(SHEET)
    rf._require(not frame["key"].duplicated().any(), f"{SHEET_NAME} has a key twice")
    sheet = frame.set_index("key")["value"]
    print(f"=== {NAME}: eighteen values of {SHEET_NAME} (nothing is written unless all equal the expected table) ===")
    out = {}
    for name, _, _ in ROWS:
        for period in PERIODS:
            keys = [f"tab3.{period}.{name}{suffix}" for suffix, _ in PARTS]
            est, lo, hi = (float(sheet[k]) for k in keys)
            got = tuple(f"{x:+.3f}" for x in (est, lo, hi))
            ok = got == EXPECTED[name, period]
            print(f"  {name:10s} {period:4s}: {got[0]}  [{got[1]}, {got[2]}]   expected {EXPECTED[name, period][0]}  "
                  f"[{EXPECTED[name, period][1]}, {EXPECTED[name, period][2]}] -> {'OK' if ok else 'MISMATCH'}")
            rf._require(ok, f"{name}, {period}: the sheet gives {got}, expected {EXPECTED[name, period]}")
            rf._require(lo < est < hi, f"{name}, {period}: the estimate {est} is not inside its interval [{lo}, {hi}]")
            rf._require(X_RANGE[0] < lo and hi < X_RANGE[1], f"{name}, {period}: the interval leaves the x-axis")
            zero = lo <= 0.0 <= hi
            print(f"  {'':10s} {'':4s}  the interval {'contains' if zero else 'does not contain'} zero"
                  f" -> {'OK' if zero == CONTAINS_ZERO[name, period] else 'NOT WHAT THE CAPTION STATES'}")
            rf._require(zero == CONTAINS_ZERO[name, period],
                        f"{name}, {period}: the interval [{lo}, {hi}] does not match the caption of the report")
            out[name, period] = (est, lo, hi)
    return out


def figure(values: dict):
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([LEFT / FIG_W, BOTTOM / FIG_H, (FIG_W - LEFT - RIGHT) / FIG_W, (FIG_H - BOTTOM - TOP) / FIG_H])
    ax.axvline(0.0, color=rf.INK, lw=0.6, zorder=1)
    for i, (name, _, _) in enumerate(ROWS):
        y = len(ROWS) - 1 - i  # first row on top
        for period, (dy, face, _) in PERIODS.items():
            est, lo, hi = values[name, period]
            ax.plot([lo, hi], [y + dy, y + dy], color=rf.INK2, lw=1.0, solid_capstyle="butt", zorder=2)
            ax.plot([est], [y + dy], marker="o", markersize=4.2, markerfacecolor=face, markeredgecolor=rf.INK,
                    markeredgewidth=0.9, zorder=3, linestyle="none")
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([label for _, label, _ in ROWS][::-1], fontsize=rf.SMALL, linespacing=1.1)
    ax.set_ylim(-0.6, len(ROWS) - 0.4)
    ax.set_xlim(*X_RANGE)
    ax.set_xticks(X_TICKS)
    ax.set_xlabel("correlation (dot) and 95% interval (bar)")
    ax.tick_params(axis="y", length=0)
    ax.grid(True, axis="x", color=rf.GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    handles = [Line2D([], [], marker="o", markersize=4.2, markerfacecolor=face, markeredgecolor=rf.INK,
                      markeredgewidth=0.9, color=rf.INK2, lw=1.0) for _, face, _ in PERIODS.values()]
    ax.legend(handles, [words for _, _, words in PERIODS.values()], loc="lower right", bbox_to_anchor=(1.0, 1.0),
              ncol=2, handlelength=1.6, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.0, borderpad=0.15)
    return fig


def check_row_labels(fig) -> None:
    """The row labels (y tick labels) stay clear of each other and of the plot area. The figure must be drawn."""
    ax = fig.axes[0]
    renderer = fig.canvas.get_renderer()
    boxes = [(lab.get_text(), lab.get_window_extent(renderer)) for lab in ax.get_yticklabels() if lab.get_text().strip()]
    rf._require(len(boxes) == len(ROWS), f"{len(boxes)} row labels, not {len(ROWS)}")
    boxes.sort(key=lambda b: b[1].y0)
    to_pt = 72.0 / fig.dpi
    gaps = [(upper.y0 - lower.y1) * to_pt for (_, lower), (_, upper) in zip(boxes, boxes[1:])]
    clear = (ax.get_window_extent(renderer).x0 - max(b.x1 for _, b in boxes)) * to_pt
    print(f"  row labels: gaps between them {', '.join(f'{g:.1f}' for g in gaps)} pt; "
          f"{clear:.1f} pt left of the plot area")
    rf._require(min(gaps) >= 2.0, f"row labels closer than 2 pt: gaps {gaps} pt")
    rf._require(clear >= 1.0, f"a row label reaches the plot area ({clear} pt)")


def numbers(values: dict) -> Sheet:
    """One row per drawn value; the key is the sheet key with the prefix of this figure."""
    out = Sheet()
    for name, _, words in ROWS:
        for period in PERIODS:
            for (suffix, part), value in zip(PARTS, values[name, period]):
                key = f"tab3.{period}.{name}{suffix}"
                meaning = (f"Figure fit period vs test period, {period} period: {words}" if not suffix else
                           f"Figure fit period vs test period, {period} period: {part} of the {words}")
                out.add(f"fig_periods.{period}.{name}{suffix}", value, "correlation", meaning, SHEET_NAME,
                        f"value of the key {key} of the numbers sheet, read as is (nothing recomputed)")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="output folder (created if missing)")
    out = resolve(ap.parse_args(argv).out)
    with ieee_width(), plt.rc_context(rf.RC):
        values = load_values()
        sheet = numbers(values)
        rf._require(len(sheet) == 18, f"{len(sheet)} values, not eighteen")
        fig = figure(values)
        try:
            print("=== print-size check (nothing is written unless it passes) ===")
            fig.canvas.draw()
            rf.check_print_size(fig, NAME, FIG_H)
            check_row_labels(fig)
            out.mkdir(parents=True, exist_ok=True)
            fig.savefig(out / f"{NAME}.pdf", metadata={"CreationDate": None, "ModDate": None})
            fig.savefig(out / f"{NAME}.png", dpi=300)
            sheet.frame().to_csv(out / f"{NAME}_numbers.csv", index=False)
            print(f"  wrote {out / (NAME + '.pdf')}, .png and {NAME}_numbers.csv ({len(sheet)} rows)")
        finally:
            plt.close(fig)


if __name__ == "__main__":
    main()
