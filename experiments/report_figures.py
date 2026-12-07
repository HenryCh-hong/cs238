"""The two figures of the final report at print size (single column: 5.5 in wide, 10 pt Times).

    python -m experiments.report_figures --out <folder>        (default: results/figures/report)
    python -m experiments.report_figures --no-notes            (leave out the plain words after lambda in figure 2)

Cheap enough for the laptop: reads the two saved Exp1 replay logs, their manifests and the published paired
tables (no replay, no fitting) and runs in a few seconds.

Writes, into the output folder,
  fig1_one_day.pdf / .png     (a) the decisions of one traced date, drawn with that date's logged values
                              (b) expected utility of long / flat / short against the belief mean, for
                                  the previous position and belief variance of the same date
  fig2_cumulative.pdf / .png  running sum over the test dates of (policy - never buy) net utility,
                              lam = 1 and lam = 5 on one shared y-scale
  figure_numbers.csv          every number the two figures draw, at full precision, in the six columns of
                              numbers_sheet.csv (key, value, unit, meaning, source_file, how_computed)
The PDFs are vector with embedded TrueType fonts (pdf.fonttype = 42); the PNGs are 300 dpi previews.
Nothing is written unless every check passes: both figures are drawn and checked first, then all files are saved.

Every number drawn or annotated is computed here from
  results/logs/exp1_lam{1,5}_log.csv.gz, results/tables/exp1_lam{1,5}_manifest.json and
  results/tables/exp1_lam{1,5}_paired.csv,
and printed. The traced date and the words for policies and positions are defined once, in
experiments/report_tables.py, and imported: never buy (free_only), always buy, random, greedy (myopic_voi),
exact (optimal_voi), next-day price change, bp, long / flat / short.

Colour. A policy keeps the colour it has in experiments/make_figures.py; never buy is the baseline and
is drawn in ink in both figures (the zero line of figure 2). Colour is never the only cue: every series of
figure 2 also has its own dash pattern, a direct label at its end and a legend entry, because two of the three
colours are pale against white (the contrast ratios are printed by the run). End markers and label leaders are
neutral ink, so coloured ink is data only. Figure 1b uses ink only.

The layout of figure 1 was tuned for the traced date. Another date (TRACED_DAY in report_tables.py) is drawn with
the same code, and the run stops if a marker or a switching point leaves the axes or two texts overlap.
"""
from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from experiments.make_figures import POLICY_COLORS  # noqa: E402
from experiments.reference_rows import load  # noqa: E402
from experiments.report_tables import PAPER_NAME as POLICY_WORDS  # noqa: E402
from experiments.report_tables import POSITION as POSITION_WORDS  # noqa: E402
from experiments.report_tables import TRACED_DAY as TRACE_DATE  # noqa: E402
from experiments.report_tables import Sheet, _manifest, belief_chain, fitted_model, lambda_words  # noqa: E402
from src import voi  # noqa: E402
from src.belief_model import GaussianJointModel  # noqa: E402
from src.config import resolve  # noqa: E402
from src.utility import UtilityParams, choose_position, expected_utility, stop_value_array  # noqa: E402

TABLES = resolve("results/tables")
BP = 1e4  # fraction of capital -> basis points

# ------------------------------------------------------------------ what is drawn
TRACE_TAG = "exp1_lam1"
TRACE_POLICY = "optimal_voi"
BASELINE = "free_only"
FORECASTS = ("A", "B")  # the forecasts on sale
CUMULATIVE_POLICIES = ("always_buy", "random", "optimal_voi")  # draw order: exact on top
LAST_DAYS = 7  # figure_numbers.csv also reports the change of each line of figure 2 over this many last test days

# ------------------------------------------------------------------ print size
FIG_W = 5.5  # text width of the paper, inches
FIG1_H, FIG1_H_MAX = 2.6, 2.6
FIG2_H, FIG2_H_MAX = 2.2, 2.2
FONT, SMALL, MIN_FONT = 8.0, 7.5, 7.0
# Panel (a) labels the position each intermediate belief would choose if the agent stopped there, when a caller
# sets this to {forecast: position} (experiments.report_figure_ieee_day does); None draws the original figure.
STOP_POSITIONS: dict | None = None
PANEL_A_W = 2.95  # inches of figure 1 given to the schematic
X_RANGE_BP = (-6.0, 6.0)  # belief-mean range of figure 1b
Y_RANGE_BP = (-3.6, 5.0)
END_PAD = 0.025  # figure 2: blank fraction of the date range after the last date, so the last days read as data
TICK_STEP_BP = 4000.0  # figure 2: distance between y ticks
MATCH_TOL_BP = 1e-9  # a belief recomputed from the manifest must equal the logged one this closely

INK, INK2, RULE, GRID = "#111111", "#454542", "#8c8b86", "#e3e2dd"
BOX_FACE = "#f5f5f2"
# Dash patterns (points on / off). A series keeps its pattern everywhere it appears.
POSITION_DASH = {1: "-", 0: (0, (4.0, 2.0)), -1: (0, (5.0, 1.6, 1.2, 1.6))}
POLICY_DASH = {"optimal_voi": "-", "always_buy": (0, (4.5, 1.8)), "random": (0, (1.0, 1.1))}
POLICY_WIDTH = {"optimal_voi": 1.4, "always_buy": 1.25, "random": 1.35}

RC = {
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": FONT,
    "axes.labelsize": FONT, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "legend.fontsize": SMALL,
    "axes.unicode_minus": True, "axes.linewidth": 0.6, "axes.edgecolor": RULE, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "xtick.minor.width": 0.5,
    "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "axes.labelpad": 2.5,
    "text.color": INK, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.solid_capstyle": "butt", "lines.dash_capstyle": "butt",
}


# ------------------------------------------------------------------ pure helpers
def signed(x: float, decimals: int = 2) -> str:
    """Number with an explicit sign and a typographic minus: +2.12, −2.49, 0.00."""
    s = f"{abs(x):.{decimals}f}"
    if float(s) == 0.0:
        return s
    return ("+" if x > 0 else "−") + s


def thousands(x: float) -> str:
    """Axis label with a thousands separator and a typographic minus: −12,000."""
    s = f"{abs(x):,.0f}"
    return s if float(s.replace(",", "")) == 0.0 or x > 0 else "−" + s


def purchase_list(purchases) -> tuple[str, ...]:
    """Logged purchase string to the ordered forecasts bought: 'A>B' -> ('A', 'B'); missing -> ()."""
    if not isinstance(purchases, str) or not purchases:
        return ()
    return tuple(purchases.split(">"))


def switching_points(v: float, params: UtilityParams, q_prev: int, lo: float, hi: float,
                     eps: float = 1e-9) -> list[tuple[float, int, int]]:
    """Belief means in (lo, hi) where the best position changes: (mean, position below, position above).

    ``v`` is the belief variance of the next-day price change; means are fractions (1 bp = 1e-4).
    Candidates are ``voi.breakpoints`` (every pairwise crossing of the three expected utilities);
    one is kept only if ``choose_position`` differs ``eps`` below and ``eps`` above it.
    """
    out: list[tuple[float, int, int]] = []
    for x in sorted(voi.breakpoints(v, params.lam, params.tau, q_prev)):
        if not lo < x < hi or (out and x - out[-1][0] <= 2 * eps):
            continue
        below = choose_position(x - eps, (x - eps) ** 2 + v, q_prev, params)[1]
        above = choose_position(x + eps, (x + eps) ** 2 + v, q_prev, params)[1]
        if below != above:
            out.append((float(x), int(below), int(above)))
    return out


def cumulative_difference(log: pd.DataFrame, policy: str, baseline: str = BASELINE) -> pd.Series:
    """Running sum over dates of (policy - baseline) net utility, in bp, indexed by date."""
    wide = log.pivot(index="date", columns="policy", values="net_utility").sort_index()
    if wide[[policy, baseline]].isna().any().any():
        raise ValueError(f"{policy} or {baseline} has no row on some date")
    return ((wide[policy] - wide[baseline]) * BP).cumsum()


def spread_labels(targets, min_gap: float) -> list[float]:
    """Label positions at least ``min_gap`` apart, in the order of ``targets``, moved as little as possible.

    Least-squares solution: with the targets sorted, y_k - k * min_gap must be non-decreasing, which is
    an isotonic regression (pool adjacent violators). Returned in the order the targets were given.
    """
    t = [float(x) for x in targets]
    order = sorted(range(len(t)), key=lambda i: t[i])
    blocks: list[list[float]] = []  # [sum, count] of pooled shifted targets
    for k, i in enumerate(order):
        blocks.append([t[i] - k * min_gap, 1.0])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, c = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += c
    z = [s / c for s, c in blocks for _ in range(int(c))]
    out = [0.0] * len(t)
    for k, i in enumerate(order):
        out[i] = z[k] + k * min_gap
    return out


def axis_ticks(lo: float, hi: float, step: float) -> list[float]:
    """Multiples of ``step`` inside [lo, hi]: axis_ticks(-12600, 1349, 4000) -> [-12000, -8000, -4000, 0]."""
    if not (step > 0 and lo <= hi):
        raise ValueError(f"bad tick request: {lo}, {hi}, {step}")
    return [k * step for k in range(math.ceil(lo / step), math.floor(hi / step) + 1)]


def contrast_ratio(colour: str, background: str = "white") -> float:
    """WCAG 2 contrast ratio of two colours (1 = no contrast, 21 = black on white)."""
    def luminance(c: str) -> float:
        rgb = [u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4 for u in to_rgb(c)]
        return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]

    a, b = sorted((luminance(colour), luminance(background)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def _require(ok: bool, message: str) -> None:
    """An assertion that is not removed by ``python -O``."""
    if not ok:
        raise AssertionError(message)


def _tick_labels(fig) -> set[int]:
    return {id(lab) for ax in fig.axes for axis in (ax.xaxis, ax.yaxis)
            for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()) for lab in (tick.label1, tick.label2)}


def smallest_font(fig) -> float:
    """Smallest font size (points) among the visible, non-empty texts of a figure."""
    sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    return float(min(sizes)) if sizes else math.inf


def overlapping_texts(fig, slack_pt: float = 0.5) -> list[tuple[str, str]]:
    """Pairs of visible texts whose boxes overlap by more than ``slack_pt`` points (tick labels are left out).

    The figure must have been drawn. Used as a check that no label sits on another.
    """
    renderer = fig.canvas.get_renderer()
    skip = _tick_labels(fig)
    boxes = [(t.get_text(), Text.get_window_extent(t, renderer)) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip() and id(t) not in skip]
    slack = slack_pt * fig.dpi / 72.0
    return [(a, b) for i, (a, p) in enumerate(boxes) for b, q in boxes[i + 1:]
            if min(p.x1, q.x1) - max(p.x0, q.x0) > slack and min(p.y1, q.y1) - max(p.y0, q.y0) > slack]


# ------------------------------------------------------------------ the traced date
@dataclass(frozen=True)
class TracedDay:
    """One date of the replay, as logged (money in bp, variances as fractions squared).

    ``after_bp`` / ``after_var`` hold the belief about the next-day price change after each forecast bought, in the
    order bought. They are recomputed from the fitted belief of the manifest (the log keeps only the first and the
    last belief), and ``trace_day`` refuses a model that does not reproduce the logged ones.
    """

    date: pd.Timestamp
    q_prev: int
    free_forecast_bp: float
    mean_before_bp: float
    var_before: float
    bought: tuple[str, ...]
    seen_bp: dict[str, float]
    price_bp: dict[str, float]
    paid_bp: float
    mean_after_bp: float
    var_after: float
    q: int
    stop_value_bp: float
    next_day_bp: float
    net_bp: float
    never_buy_q: int
    never_buy_stop_value_bp: float
    never_buy_net_bp: float
    after_bp: dict[str, float] = field(default_factory=dict)
    after_var: dict[str, float] = field(default_factory=dict)


def load_prices_bp(tag: str) -> dict[str, float]:
    """Forecast prices of a run, in bp, from its manifest."""
    dec = _manifest(tag)["config"]["decision"]
    return {j: float(dec[f"cost_{j}"]) * BP for j in FORECASTS}


def trace_day(log: pd.DataFrame, date: str, policy: str, price_bp: dict[str, float], model: GaussianJointModel,
              baseline: str = BASELINE) -> TracedDay:
    """The logged decisions of ``policy`` on ``date``, plus what the never-buy agent did that date.

    ``model`` is the joint Gaussian belief of the run (order r, y0, A, B). It gives the belief after each purchase,
    and it must reproduce the logged belief before the purchases and after all of them.
    """
    rows = log[log["date"] == pd.Timestamp(date)].set_index("policy")
    if policy not in rows.index or baseline not in rows.index:
        raise KeyError(f"{policy} or {baseline} has no row on {date}")
    a, b = rows.loc[policy], rows.loc[baseline]
    for col in ("q_prev", "y0", "m_prior", "v_prior", "realized_return"):
        if a[col] != b[col]:
            raise ValueError(f"{col} differs between {policy} and {baseline} on {date}")
    if int(b["n_purchases"]) != 0:
        raise ValueError(f"{baseline} bought a forecast on {date}")
    bought = purchase_list(a["purchases"])
    if len(bought) != int(a["n_purchases"]):
        raise ValueError(f"purchases {a['purchases']!r} disagrees with n_purchases {a['n_purchases']}")
    seen = {j: float(a[f"revealed_{j}"]) for j in bought}
    chain = belief_chain(model, float(a["y0"]), [(j, seen[j]) for j in bought])
    for name, belief, m, v in (("before the purchases", chain[0], float(a["m_prior"]), float(a["v_prior"])),
                               ("after the purchases", chain[-1], float(a["m_post"]), float(a["v_post"]))):
        if abs(belief.mean - m) * BP > MATCH_TOL_BP or abs(math.sqrt(belief.var) - math.sqrt(v)) * BP > MATCH_TOL_BP:
            raise ValueError(f"the belief model gives mean {belief.mean * BP} bp, sd {math.sqrt(belief.var) * BP} bp "
                             f"{name} on {date}; the log has {m * BP} bp, {math.sqrt(v) * BP} bp")
    return TracedDay(
        date=pd.Timestamp(date), q_prev=int(a["q_prev"]), free_forecast_bp=float(a["y0"]) * BP,
        mean_before_bp=float(a["m_prior"]) * BP, var_before=float(a["v_prior"]), bought=bought,
        seen_bp={j: seen[j] * BP for j in bought}, price_bp={j: price_bp[j] for j in bought},
        paid_bp=float(a["acquisition_cost"]) * BP,
        mean_after_bp=float(a["m_post"]) * BP, var_after=float(a["v_post"]), q=int(a["q"]),
        stop_value_bp=float(a["G_final"]) * BP, next_day_bp=float(a["realized_return"]) * BP,
        net_bp=float(a["net_utility"]) * BP, never_buy_q=int(b["q"]),
        never_buy_stop_value_bp=float(b["G_final"]) * BP, never_buy_net_bp=float(b["net_utility"]) * BP,
        after_bp={j: chain[k + 1].mean * BP for k, j in enumerate(bought)},
        after_var={j: chain[k + 1].var for k, j in enumerate(bought)})


def check_traced_day(d: TracedDay, params: UtilityParams) -> None:
    """The logged positions and stop values must follow from the logged beliefs under src/utility.py,
    and the logged amount paid must be the sum of the manifest prices of the forecasts bought."""
    for name, m_bp, v, q, g_bp in (("never buy", d.mean_before_bp, d.var_before, d.never_buy_q,
                                    d.never_buy_stop_value_bp),
                                   ("exact", d.mean_after_bp, d.var_after, d.q, d.stop_value_bp)):
        m = m_bp / BP
        g, q_star = choose_position(m, m * m + v, d.q_prev, params)
        if q_star != q or abs(g * BP - g_bp) > 1e-9:
            raise SystemExit(f"{name}: logged position {q} / stop value {g_bp} bp is not what src.utility gives "
                             f"({q_star} / {g * BP} bp)")
    paid = sum(d.price_bp.values())
    if abs(d.paid_bp - paid) > 1e-9:
        raise SystemExit(f"logged acquisition cost {d.paid_bp} bp is not the sum of the prices of "
                         f"{d.bought} ({paid} bp)")


def stop_position_after(d: TracedDay, j: str, params: UtilityParams) -> int:
    """The position that would be best if the agent stopped right after seeing forecast ``j``."""
    m = d.after_bp[j] / BP
    return choose_position(m, m * m + d.after_var[j], d.q_prev, params)[1]


def print_traced_day(d: TracedDay, params: UtilityParams) -> None:
    print(f"=== figure 1a: {d.date.date()}, {TRACE_POLICY} and {BASELINE} rows of {TRACE_TAG}_log.csv.gz ===")
    print(f"  yesterday's position   q_prev           = {d.q_prev:+d} -> {POSITION_WORDS[d.q_prev]}")
    print(f"  free forecast          y0               = {d.free_forecast_bp:+.4f} bp -> "
          f"drawn {signed(d.free_forecast_bp)}")
    print(f"  belief mean before     m_prior          = {d.mean_before_bp:+.4f} bp -> drawn {signed(d.mean_before_bp)}")
    print(f"  bought, in order       purchases        = {'>'.join(d.bought) or 'nothing'}")
    for j in d.bought:
        print(f"  forecast {j} seen        revealed_{j}       = {d.seen_bp[j]:+.4f} bp -> drawn {signed(d.seen_bp[j])}"
              f";  price of {j} (manifest cost_{j}) = {d.price_bp[j]:g} bp")
        print(f"  belief mean after {j}    (manifest model)  = {d.after_bp[j]:+.4f} bp -> drawn {signed(d.after_bp[j])}"
              f";  stopping there, the best position would be {POSITION_WORDS[stop_position_after(d, j, params)]}")
    print(f"  belief mean after      m_post           = {d.mean_after_bp:+.4f} bp (the manifest model reproduces it and "
          "m_prior: checked)")
    print(f"  position chosen        q                = {d.q:+d} -> {POSITION_WORDS[d.q]}")
    print(f"  never buy chose        q ({BASELINE})    = {d.never_buy_q:+d} -> {POSITION_WORDS[d.never_buy_q]}")
    print(f"  next-day price change  realized_return  = {d.next_day_bp:+.4f} bp -> drawn {signed(d.next_day_bp, 1)}")
    print(f"  net utility that date  net_utility      = exact {d.net_bp:+.4f} bp -> drawn {signed(d.net_bp)};  "
          f"never buy {d.never_buy_net_bp:+.4f} bp -> drawn {signed(d.never_buy_net_bp)}")
    print(f"  not drawn: exact paid {d.paid_bp:g} bp for forecasts in all")


# ------------------------------------------------------------------ drawing helpers
def _arrow(ax, p0, p1, color=INK, lw=1.0, dash="-", head=0.062) -> None:
    """Straight arrow from p0 to p1 (data units = inches on the schematic axes) with a filled head."""
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    bx, by = x1 - ux * head, y1 - uy * head  # base of the head
    ax.plot([x0, bx], [y0, by], color=color, lw=lw, linestyle=dash, solid_capstyle="butt", zorder=3)
    hw = head * 0.42
    ax.add_patch(Polygon([(x1, y1), (bx - uy * hw, by + ux * hw), (bx + uy * hw, by - ux * hw)],
                         closed=True, facecolor=color, edgecolor="none", zorder=3))


def _tag(ax, x, y, label, note, transform) -> None:
    """Panel label in bold followed by a short plain note, e.g. '(a)  10 September 2015'."""
    t = ax.text(x, y, label, transform=transform, fontsize=FONT, fontweight="bold", va="top", ha="left")
    if note:
        ax.annotate(note, xy=(1, 1), xycoords=t, xytext=(4, 0), textcoords="offset points",
                    fontsize=FONT, va="top", ha="left", annotation_clip=False)


# ------------------------------------------------------------------ figure 1
def draw_schematic(ax, d: TracedDay) -> None:
    """Panel (a): beliefs as boxes, down = buy the next forecast, right = stop and pick a position."""
    _require(len(d.bought) >= 1, "the traced date must be one on which the traced policy buys a forecast")
    W, H = PANEL_A_W, FIG1_H
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    exact_c, never_c = POLICY_COLORS[TRACE_POLICY], INK2  # never buy is the baseline: ink, as in figure 2
    pitch, pad = 0.139, 0.058          # line pitch and vertical padding of a box, inches
    x0, bw = 0.07, 1.53                # left edge and width of the belief boxes
    x_text, x_mark = x0 + 0.19, x0 + 0.10
    x_down = x0 + 0.24                 # x of the downward arrows
    chip_w, chip_h, chip_gap = 0.29, 0.19, 0.025
    x_chip = W - 0.03 - (3 * chip_w + 2 * chip_gap)
    y_top, y_floor = H - 0.31, 0.33    # top of the first box; lowest allowed bottom of the last box

    def height(n_lines: int) -> float:
        return n_lines * pitch + 2 * pad

    gap = min(0.55, (y_top - y_floor - height(3) - len(d.bought) * height(2)) / len(d.bought))
    _require(gap >= 0.28, "the belief boxes of panel (a) do not fit under each other")

    def box(y_top: float, lines: list[tuple[str, str | None]]) -> tuple[float, float]:
        """Rounded box with one text line per entry; an entry's mark is 'open', 'filled' or None."""
        h = height(len(lines))
        ax.add_patch(FancyBboxPatch((x0, y_top - h), bw, h, boxstyle="round,pad=0,rounding_size=0.045",
                                    facecolor=BOX_FACE, edgecolor=RULE, linewidth=0.6, zorder=1))
        for k, (text, mark) in enumerate(lines):
            y = y_top - pad - (k + 0.5) * pitch
            ax.text(x_text, y, text, fontsize=FONT, va="center_baseline", ha="left", zorder=4)
            if mark:
                ax.plot([x_mark], [y + 0.004], marker="o", markersize=4.6, markeredgewidth=0.9, zorder=4,
                        markeredgecolor=INK, markerfacecolor="white" if mark == "open" else INK)
        return y_top - h, y_top - h / 2

    def chips(y_mid: float, chosen: int, color: str, who: str, net_bp: float) -> None:
        """One agent: its name, the three positions with the chosen one filled, and its net utility that date."""
        ax.text(x_chip, y_mid + chip_h / 2 + 0.045, f"{who} picks", fontsize=FONT, va="bottom", ha="left")
        for k, q in enumerate((-1, 0, 1)):
            x = x_chip + k * (chip_w + chip_gap)
            on = q == chosen
            ax.add_patch(FancyBboxPatch((x, y_mid - chip_h / 2), chip_w, chip_h, zorder=2,
                                        boxstyle="round,pad=0,rounding_size=0.035",
                                        facecolor=color if on else "white",
                                        edgecolor=color if on else RULE, linewidth=0.6))
            ax.text(x + chip_w / 2, y_mid, POSITION_WORDS[q], fontsize=SMALL, va="center_baseline", ha="center",
                    color="white" if on else INK2, fontweight="bold" if on else "normal", zorder=4)
        ax.text(x_chip, y_mid - chip_h / 2 - 0.05, f"net utility: {signed(net_bp)} bp", fontsize=SMALL,
                va="top", ha="left")

    # the chain of beliefs
    first = [(f"yesterday's position: {POSITION_WORDS[d.q_prev]}", None),
             (f"free forecast: {signed(d.free_forecast_bp)} bp", None),
             (f"belief mean: {signed(d.mean_before_bp)} bp", "open")]
    y_bottom, y_first = box(y_top, first)
    y_last = y_first
    for k, j in enumerate(d.bought):
        y_next = y_bottom - gap
        _arrow(ax, (x_down, y_bottom), (x_down, y_next), color=exact_c, lw=1.2)
        ax.text(x_down + 0.09, (y_bottom + y_next) / 2, f"buy {j}? yes, pays {d.price_bp[j]:g} bp",
                fontsize=FONT, va="center_baseline", ha="left")
        last = k == len(d.bought) - 1
        y_bottom, y_mid = box(y_next, [(f"sees {j}: {signed(d.seen_bp[j])} bp", None),
                                       (f"belief mean: {signed(d.after_bp[j])} bp", "filled" if last else None)])
        y_last = y_mid
        if not last and STOP_POSITIONS is not None:  # what stopping here would have chosen (no number: words only)
            ax.plot([x0 + bw, x0 + bw + 0.10], [y_mid, y_mid], color=INK2, lw=0.8, linestyle=(0, (2.0, 1.4)),
                    solid_capstyle="butt", zorder=3)
            ax.text(x0 + bw + 0.13, y_mid, f"if it stopped\nhere: {POSITION_WORDS[STOP_POSITIONS[j]]}", fontsize=SMALL,
                    va="center", ha="left", color=INK, linespacing=1.1, zorder=4)
    declined = [j for j in FORECASTS if j not in d.bought]
    if declined:  # the chain ends because the agent declines what is still on sale
        ax.plot([x_down, x_down], [y_bottom, y_bottom - 0.10], color=exact_c, lw=1.2, solid_capstyle="butt", zorder=3)
        ax.plot([x_down - 0.045, x_down + 0.045], [y_bottom - 0.10] * 2, color=exact_c, lw=1.2,
                solid_capstyle="butt", zorder=3)
        ax.text(x_down + 0.09, y_bottom - 0.07, f"buy {' or '.join(declined)}? no", fontsize=FONT,
                va="center_baseline", ha="left")

    # stopping: the never-buy agent at the first belief, the traced agent at its last belief
    x_right = x0 + bw
    _arrow(ax, (x_right, y_first), (x_chip - 0.04, y_first), color=never_c, lw=1.0, dash=(0, (3.0, 1.6)))
    ax.text((x_right + x_chip - 0.04) / 2, y_first + 0.035, "stop", fontsize=FONT, va="bottom", ha="center")
    chips(y_first, d.never_buy_q, never_c, POLICY_WORDS[BASELINE], d.never_buy_net_bp)
    _arrow(ax, (x_right, y_last), (x_chip - 0.04, y_last), color=exact_c, lw=1.2)
    ax.text((x_right + x_chip - 0.04) / 2, y_last + 0.035, "stop", fontsize=FONT, va="bottom", ha="center")
    chips(y_last, d.q, exact_c, POLICY_WORDS[TRACE_POLICY], d.net_bp)

    # what the market then did is one fact of the date, the same for both agents: it stands in the title of the panel
    _tag(ax, 0.02, H - 0.03, "(a)", f"{d.date.day} {d.date:%B %Y}, next-day price change: {signed(d.next_day_bp, 1)} bp",
         ax.transData)


def draw_expected_utility(ax, d: TracedDay, params: UtilityParams) -> dict:
    """Panel (b): expected utility of each position against the belief mean; returns what was marked."""
    lo, hi = X_RANGE_BP
    y_lo, y_hi = Y_RANGE_BP
    v = d.var_after
    switches = switching_points(v, params, d.q_prev, lo / BP, hi / BP)
    to_long_from_flat = [s for s in switching_points(v, params, 0, lo / BP, hi / BP) if s[2] == 1]
    m = np.union1d(np.linspace(lo, hi, 601) / BP, [s[0] for s in switches])
    s2 = m * m + v

    def envelope(x_bp: float, var: float = v) -> float:
        x = x_bp / BP
        return float(stop_value_array(np.array([x]), np.array([x * x + var]), d.q_prev, params)[0]) * BP

    for q in (1, 0, -1):
        ax.plot(m * BP, expected_utility(q, m, s2, d.q_prev, params) * BP, color=INK2, lw=0.8,
                linestyle=POSITION_DASH[q], zorder=2)
    ax.plot(m * BP, stop_value_array(m, s2, d.q_prev, params) * BP, color=INK, lw=2.0, zorder=3,
            solid_joinstyle="miter")
    ax.set_xlim(lo, hi)
    ax.set_ylim(y_lo, y_hi)
    height_in = ax.get_position().height * ax.figure.get_figheight()
    line_bp = 2.0 / 72 * (y_hi - y_lo) / height_in  # thickness of the envelope line in bp

    # The curves use the variance after the purchases; the numbers sheet quotes thresholds for the variance before
    # them. A label is drawn only if both variances print the same number.
    def same_label(drawn: list, name: str, q_prev: int) -> None:
        other = switching_points(d.var_before, params, q_prev, lo / BP, hi / BP)
        ok = len(other) == len(drawn) and all(signed(a[0] * BP) == signed(b[0] * BP) and a[1:] == b[1:]
                                              for a, b in zip(drawn, other))
        _require(ok, f"{name}: the labels differ between the belief variance before and after the purchases "
                     f"({[x[0] * BP for x in other]} against {[x[0] * BP for x in drawn]} bp)")

    same_label(switches, "switching points of panel (b)", d.q_prev)

    # switching points for yesterday's position: drop lines from the kinks of the upper envelope
    for x, below, above in switches:
        ax.plot([x * BP, x * BP], [y_lo, envelope(x * BP)], color=RULE, lw=0.6, zorder=1)
        left = above == 0  # label on the side away from the flat segment
        ax.text(x * BP + (-0.14 if left else 0.14), y_lo + 0.22, signed(x * BP), fontsize=FONT,
                va="bottom", ha="right" if left else "left")
    # The threshold for going long once the agent is flat. It belongs to a different previous position than the
    # curves, so it is a leader from its own label down to the curve and does not reach the row of switching points.
    flat_start = None
    if d.q_prev != 0 and to_long_from_flat:
        same_label(switching_points(v, params, 0, lo / BP, hi / BP), "threshold from flat", 0)
        flat_start = to_long_from_flat[0][0]
        y_top = y_hi - 1.35
        _require(envelope(flat_start * BP) < y_top - 0.5, "no room for the leader of the threshold from flat")
        ax.plot([flat_start * BP] * 2, [envelope(flat_start * BP), y_top], color=INK2, lw=0.7,
                linestyle=(0, (1.2, 1.6)), zorder=1)
        ax.text(flat_start * BP - 1.1, y_top + 0.12, f"after going flat:\nlong only above {signed(flat_start * BP)}",
                fontsize=SMALL, va="bottom", ha="center", linespacing=1.15)

    # the traced date: belief mean before the purchases and after them, on the value of stopping there
    before = (d.mean_before_bp, d.never_buy_stop_value_bp)
    after = (d.mean_after_bp, d.stop_value_bp)
    for name, (x, y) in (("before", before), ("after", after)):
        _require(lo < x < hi and y_lo < y < y_hi, f"the '{name}' marker ({x} bp, {y} bp) is outside the axes of "
                 f"panel (b) ({lo}..{hi} bp, {y_lo}..{y_hi} bp)")
        _require(abs(y - envelope(x)) < 0.25 * line_bp, f"the '{name}' marker is {abs(y - envelope(x))} bp off the "
                 f"drawn curve, more than a quarter of its thickness ({line_bp} bp)")
    for x, _, _ in switches:
        _require(y_lo < envelope(x * BP) < y_hi, f"the switching point at {x * BP} bp is outside the axes")
    ax.plot(*before, marker="o", markersize=5.2, markerfacecolor="white", markeredgecolor=INK,
            markeredgewidth=1.0, zorder=5, linestyle="none")
    ax.plot(*after, marker="o", markersize=3.6, markerfacecolor=INK, markeredgecolor="white",
            markeredgewidth=0.6, zorder=5, linestyle="none")
    ax.annotate(f"before: {signed(d.mean_before_bp)}", xy=before, xytext=(-9, 14), textcoords="offset points",
                fontsize=FONT, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2, shrinkA=1.5, shrinkB=3.5))
    mid_flat = sum(s[0] for s in switches) / len(switches) * BP if switches else d.mean_after_bp
    ax.annotate(f"after: {signed(d.mean_after_bp)}", xy=after, xytext=(mid_flat, after[1] + 0.95), textcoords="data",
                fontsize=FONT, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2, shrinkA=1.5, shrinkB=2.6))

    # direct labels of the three lines, beside the stretch where each is best
    def eu(q: int, x_bp: float) -> float:
        x = x_bp / BP
        return float(expected_utility(q, x, x * x + v, d.q_prev, params)) * BP

    leave_bp = params.tau * abs(0 - d.q_prev) * BP  # what going flat costs from yesterday's position
    flat_label = POSITION_WORDS[0] if leave_bp == 0 else f"{POSITION_WORDS[0]}: pays {leave_bp:g} bp\ntrading cost"
    ax.text(-5.25, eu(-1, -5.25) + 0.62, POSITION_WORDS[-1], fontsize=FONT, ha="left", va="center")
    ax.text(5.9, eu(1, 5.9) - 1.75, POSITION_WORDS[1], fontsize=FONT, ha="right", va="center")
    ax.text(5.9, eu(0, 5.9) - 0.2, flat_label, fontsize=FONT, ha="right", va="top", linespacing=1.15)

    ax.set_xticks(np.arange(lo, hi + 1e-9, 2.0))
    ax.set_yticks(np.arange(-2.0, y_hi + 1e-9, 2.0))
    ax.set_xlim(lo, hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("belief mean of next-day price change (bp)")
    ax.set_ylabel("expected utility (bp)")
    handles = [Line2D([], [], color=INK2, lw=0.8, linestyle=POSITION_DASH[q]) for q in (1, 0, -1)]
    handles.append(Line2D([], [], color=INK, lw=2.0))
    ax.legend(handles, [POSITION_WORDS[1], POSITION_WORDS[0], POSITION_WORDS[-1], "best of the three"],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4, handlelength=1.5, handletextpad=0.4,
              columnspacing=0.8, borderaxespad=0.0, borderpad=0.15)
    return {"switches": switches, "flat_start": flat_start, "before": before, "after": after,
            "envelope_bp": line_bp, "leave_bp": leave_bp}


def figure_one(d: TracedDay, params: UtilityParams):
    fig = plt.figure(figsize=(FIG_W, FIG1_H))
    ax_a = fig.add_axes([0.0, 0.0, PANEL_A_W / FIG_W, 1.0])
    draw_schematic(ax_a, d)
    left, right, bottom, top = PANEL_A_W + 0.50, FIG_W - 0.06, 0.40, FIG1_H - 0.40
    ax_b = fig.add_axes([left / FIG_W, bottom / FIG1_H, (right - left) / FIG_W, (top - bottom) / FIG1_H])
    marks = draw_expected_utility(ax_b, d, params)
    _tag(ax_b, (PANEL_A_W + 0.08) / FIG_W, (FIG1_H - 0.03) / FIG1_H, "(b)",
         f"yesterday's position: {POSITION_WORDS[d.q_prev]}", fig.transFigure)
    return fig, marks


def print_figure_one_b(d: TracedDay, params: UtilityParams, marks: dict) -> None:
    v = d.var_after
    print(f"=== figure 1b: expected utility of each position, yesterday = {POSITION_WORDS[d.q_prev]}, "
          f"lam = {params.lam:g}, trading cost = {params.tau * BP:g} bp ===")
    print(f"  curves use the belief variance after the purchases, v_post = {v:.6e} (sd {math.sqrt(v) * BP:.2f} bp); "
          f"before them v_prior = {d.var_before:.6e}")
    grid = np.linspace(*X_RANGE_BP, 601) / BP
    gap = np.abs(stop_value_array(grid, grid * grid + v, d.q_prev, params)
                 - stop_value_array(grid, grid * grid + d.var_before, d.q_prev, params)).max() * BP
    print(f"  largest difference between the drawn upper envelope and the one at v_prior: {gap:.4f} bp "
          f"(the envelope line is {marks['envelope_bp']:.2f} bp thick)")
    for x, below, above in marks["switches"]:
        print(f"  best position switches {POSITION_WORDS[below]} -> {POSITION_WORDS[above]} at belief mean "
              f"{x * BP:+.4f} bp -> drawn {signed(x * BP)}")
    for q0 in (1, 0, -1):
        for name, var in (("v_post", v), ("v_prior", d.var_before)):
            pts = ", ".join(f"{POSITION_WORDS[a]}->{POSITION_WORDS[b]} at {x * BP:+.4f}"
                            for x, a, b in switching_points(var, params, q0, -20 / BP, 20 / BP))
            print(f"    switching points if yesterday {POSITION_WORDS[q0]:5s} ({name}): {pts} bp")
    if marks["flat_start"] is not None:
        print(f"  from flat, long only above {marks['flat_start'] * BP:+.4f} bp -> "
              f"drawn {signed(marks['flat_start'] * BP)} (the same label at v_prior: checked)")
    print(f"  flat line at {-marks['leave_bp']:+.4f} bp: going flat from {POSITION_WORDS[d.q_prev]} pays the trading "
          f"cost of {marks['leave_bp']:g} bp")
    print(f"  marker 'before': belief mean {marks['before'][0]:+.4f} bp, value of stopping "
          f"{marks['before'][1]:+.4f} bp ({BASELINE} G_final) -> label {signed(marks['before'][0])}")
    print(f"  marker 'after':  belief mean {marks['after'][0]:+.4f} bp, value of stopping {marks['after'][1]:+.4f} bp "
          f"({TRACE_POLICY} G_final) -> label {signed(marks['after'][0])}")
    for name, m_bp, var in (("before", d.mean_before_bp, d.var_before), ("after", d.mean_after_bp, v)):
        m = m_bp / BP
        eus = ", ".join(f"{POSITION_WORDS[q]} {float(expected_utility(q, m, m * m + var, d.q_prev, params)) * BP:+.4f}"
                        for q in (1, 0, -1))
        print(f"    expected utility at the belief {name}: {eus} bp")


# ------------------------------------------------------------------ figure 2
def load_cumulative(tag: str) -> dict:
    """Cumulative (policy - never buy) series of one run, checked against its published paired table."""
    log, params, _ = load(tag)
    pub = pd.read_csv(TABLES / f"{tag}_paired.csv").set_index("policy")
    series = {pol: cumulative_difference(log, pol) for pol in (*CUMULATIVE_POLICIES, "myopic_voi")}
    n = len(series[TRACE_POLICY])
    print(f"=== figure 2, lam = {params.lam:g}: {tag}_log.csv.gz, {n} dates "
          f"{series[TRACE_POLICY].index[0].date()} to {series[TRACE_POLICY].index[-1].date()} ===")
    for pol in CUMULATIVE_POLICIES:
        s, row = series[pol], pub.loc[pol]
        want = n * float(row["mean_diff_bp"])
        ok = int(row["n_dates"]) == n and abs(s.iloc[-1] - want) < 1e-6
        print(f"  {POLICY_WORDS[pol]:10s} end {s.iloc[-1]:+12.4f} bp = {n} x {float(row['mean_diff_bp']):+.6f} "
              f"({tag}_paired.csv mean_diff_bp) = {want:+12.4f} -> {'OK' if ok else 'MISMATCH'};  "
              f"lowest {s.min():+.1f} on {s.idxmin().date()}, highest {s.max():+.1f} on {s.idxmax().date()};  "
              f"last {LAST_DAYS} dates {s.iloc[-1] - s.iloc[-1 - LAST_DAYS]:+.1f}")
        _require(ok, f"{tag} {pol}: end of the cumulative line {s.iloc[-1]} != n x published mean {want}")
    gap = float((series["myopic_voi"] - series[TRACE_POLICY]).abs().max())
    print(f"  greedy is not drawn: largest |cumulative greedy - cumulative exact| over the dates = {gap:.4f} bp")
    return {"tag": tag, "lam": params.lam, "series": series, "n": n, "greedy_gap": gap}


def figure_two(runs: list[dict], notes: bool = True):
    lo = min(float(r["series"][p].min()) for r in runs for p in CUMULATIVE_POLICIES)
    hi = max(float(r["series"][p].max()) for r in runs for p in CUMULATIVE_POLICIES)
    step = TICK_STEP_BP
    y_lo, y_hi = math.floor(lo / step) * step - 600.0, max(hi, 0.0) + 800.0
    left, gutter, bottom, top = 0.78, 0.66, 0.24, FIG2_H - 0.22
    w = (FIG_W - left - len(runs) * gutter) / len(runs)
    h = top - bottom
    bp_per_inch = (y_hi - y_lo) / h
    worst_gap = max(r["greedy_gap"] for r in runs)
    line_bp = POLICY_WIDTH[TRACE_POLICY] / 72 * bp_per_inch
    _require(worst_gap < 0.25 * line_bp, "greedy would be visibly apart from exact; draw it as its own line")
    within = max(1, math.ceil(worst_gap))  # whole bp that bounds the greedy / exact difference
    ticks = axis_ticks(y_lo, y_hi, step)  # every multiple of the step inside the range, above zero too
    _require(len(ticks) >= 2 and 0.0 in ticks, f"y ticks {ticks} do not show the scale and the zero line")
    words = lambda_words([r["lam"] for r in runs]) if notes else {}
    print(f"=== figure 2 layout: shared y-range {y_lo:,.0f} to {y_hi:,.0f} bp, ticks {[thousands(t) for t in ticks]}; "
          f"the exact line is {line_bp:.0f} bp thick, greedy is within {worst_gap:.4f} bp of it -> "
          f"legend says 'within {within} bp' ===")

    fig = plt.figure(figsize=(FIG_W, FIG2_H))
    axes = []
    for k, run in enumerate(runs):
        ax = fig.add_axes([(left + k * (w + gutter)) / FIG_W, bottom / FIG2_H, w / FIG_W, h / FIG2_H])
        axes.append(ax)
        dates = run["series"][TRACE_POLICY].index
        ax.axhline(0.0, color=INK, lw=0.6, zorder=2)
        for pol in CUMULATIVE_POLICIES:
            s = run["series"][pol]
            _require(y_lo < float(s.min()) and float(s.max()) < y_hi, f"{pol} leaves the y-range of figure 2")
            ax.plot(s.index, s.to_numpy(), color=POLICY_COLORS[pol], lw=POLICY_WIDTH[pol],
                    linestyle=POLICY_DASH[pol], zorder=4 if pol == TRACE_POLICY else 3)
        ax.set_yticks(ticks)
        ax.set_xlim(dates[0], dates[-1] + (dates[-1] - dates[0]) * END_PAD)
        ax.set_ylim(y_lo, y_hi)
        ax.yaxis.set_major_formatter(lambda val, _pos: thousands(val))
        ax.xaxis.set_major_locator(mdates.YearLocator(base=2))
        ax.xaxis.set_minor_locator(mdates.YearLocator(base=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.grid(True, axis="both", which="major", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        if k:  # the scale is shared: gridlines carry it, and bare tick marks would read as ticks of the labels beside them
            ax.tick_params(axis="y", left=False, labelleft=False)
        else:
            ax.set_ylabel("cumulative net utility\nminus never buy (bp)", linespacing=1.15)
        # direct labels at the line ends, moved apart where two ends coincide; marker and leader in neutral ink
        ends = [float(run["series"][pol].iloc[-1]) for pol in CUMULATIVE_POLICIES]
        min_gap = (SMALL * 1.22 / 72) * bp_per_inch
        ys = spread_labels(ends, min_gap)
        x_end = 1.0 / (1.0 + END_PAD)  # the last date, in axes units
        for pol, y_end, y_lab in zip(CUMULATIVE_POLICIES, ends, ys):
            ax.plot([x_end, 1.0 + 0.02 / w, 1.0 + 0.075 / w], [y_end, y_end, y_lab], color=INK2,
                    lw=0.5, transform=ax.get_yaxis_transform(), clip_on=False, zorder=5, solid_capstyle="butt")
            ax.plot([x_end], [y_end], marker="o", markersize=2.6, markerfacecolor=INK2,
                    markeredgecolor="white", markeredgewidth=0.4, transform=ax.get_yaxis_transform(),
                    clip_on=False, zorder=6)
            name = POLICY_WORDS[pol]
            ax.text(1.0 + 0.10 / w, y_lab, name, transform=ax.get_yaxis_transform(), fontsize=SMALL,
                    va="center_baseline", ha="left", clip_on=False)
            print(f"  lam = {run['lam']:g}: end label '{name}' at {y_lab:+.0f} bp for a line ending at {y_end:+.1f} bp")
        note = f"λ = {run['lam']:g}" + (f", {words[run['lam']]}" if run["lam"] in words else "")
        _tag(ax, 0.0, 1.0 + 0.19 / h, f"({'abcdefgh'[k]})", note, ax.transAxes)

    handles = [Line2D([], [], color=POLICY_COLORS[p], lw=POLICY_WIDTH[p], linestyle=POLICY_DASH[p])
               for p in (TRACE_POLICY, "always_buy", "random")]
    handles.append(Line2D([], [], color=INK, lw=0.6))
    labels = [f"{POLICY_WORDS[TRACE_POLICY]} ({POLICY_WORDS['myopic_voi']} within {within} bp of it)",
              POLICY_WORDS["always_buy"], POLICY_WORDS["random"], f"{POLICY_WORDS[BASELINE]} (zero line)"]
    # The legend stands on a white plate, so the grid does not run through its text. The plate sits in the corner of
    # the axes (a gap would leave stubs of gridlines that read as tick marks), above the grid and below the axis
    # lines and the data, so it cannot thin an axis line or hide a line of the plot.
    last = axes[-1]
    leg = last.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.0, 0.0), handlelength=2.6,
                      handletextpad=0.5, labelspacing=0.3, borderaxespad=0.0, borderpad=0.5,
                      frameon=True, fancybox=False, framealpha=1.0, facecolor="white", edgecolor="none")
    leg.set_zorder(2.4)  # grid 0.5 < zero line 2 < legend < axis lines 2.5 < data 3 and 4
    fig.canvas.draw()  # the plate has a size only once it is drawn
    plate = leg.get_window_extent()
    for pol in CUMULATIVE_POLICIES:  # no line may run through the legend
        line = runs[-1]["series"][pol]
        xy = last.transData.transform(np.column_stack([mdates.date2num(line.index), line.to_numpy()]))
        hidden = (xy[:, 0] > plate.x0) & (xy[:, 0] < plate.x1) & (xy[:, 1] > plate.y0) & (xy[:, 1] < plate.y1)
        _require(not hidden.any(), f"the legend of figure 2 would cover {int(hidden.sum())} dates of the "
                 f"{POLICY_WORDS[pol]} line; move the legend")
    return fig


# ------------------------------------------------------------------ the numbers the figures draw
def figure_numbers(log: pd.DataFrame, d: TracedDay, params: UtilityParams, marks: dict, runs: list[dict]) -> Sheet:
    """Every number of the two figures at full precision, in the columns of the numbers sheet."""
    sheet = Sheet()
    day = str(d.date.date())
    src = f"results/logs/{TRACE_TAG}_log.csv.gz"
    man = f"results/tables/{TRACE_TAG}_manifest.json"
    at = f"row with date = {day} and policy = {TRACE_POLICY}"
    at0 = f"row with date = {day} and policy = {BASELINE}"
    who = f"Figure 1a, {day}"

    def drawn(x: float, decimals: int = 2) -> str:
        return f" (drawn as {signed(x, decimals)})"

    sheet.add("fig1a.date", day, "date", f"{who}: the traced date", "experiments/report_tables.py", "TRACED_DAY")
    sheet.add("fig1a.previous_position", POSITION_WORDS[d.q_prev], "position", f"{who}: yesterday's position of both "
              "agents", src, f"q_prev = {d.q_prev} in the {at} (the same in the {at0}: checked)")
    sheet.add("fig1a.free_forecast_bp", d.free_forecast_bp, "bp", f"{who}: free forecast{drawn(d.free_forecast_bp)}",
              src, f"y0 x 1e4 in the {at}")
    sheet.add("fig1a.belief_mean_before_bp", d.mean_before_bp, "bp",
              f"{who}: belief mean of the next-day price change before any purchase{drawn(d.mean_before_bp)}", src,
              f"m_prior x 1e4 in the {at}")
    for k, j in enumerate(d.bought):
        seen_so_far = " and ".join(d.bought[:k + 1])
        sheet.add(f"fig1a.forecast_{j}.price_bp", d.price_bp[j], "bp", f"{who}: price paid for forecast {j} "
                  f"(drawn as {d.price_bp[j]:g})", man, f"config.decision.cost_{j} x 1e4")
        sheet.add(f"fig1a.forecast_{j}.seen_bp", d.seen_bp[j], "bp", f"{who}: forecast {j} as seen{drawn(d.seen_bp[j])}",
                  src, f"revealed_{j} x 1e4 in the {at}")
        sheet.add(f"fig1a.forecast_{j}.belief_mean_after_bp", d.after_bp[j], "bp",
                  f"{who}: belief mean after seeing {seen_so_far}{drawn(d.after_bp[j])}", f"{src}; {man}",
                  f"mean of r given y0 and {seen_so_far} under the joint Gaussian first_belief_model of the manifest "
                  f"(src.belief_model), with y0 and revealed_* of the {at}, x 1e4; the same routine reproduces the "
                  "logged m_prior and m_post (checked)")
        sheet.add(f"fig1a.forecast_{j}.position_if_it_stopped", POSITION_WORDS[stop_position_after(d, j, params)],
                  "position", f"{who}: the position that would be best if exact stopped after seeing {seen_so_far} "
                  "(not drawn)", f"{src}; {man}", "src.utility.choose_position at that belief and the logged q_prev")
    for name, q, net, row in (("never_buy", d.never_buy_q, d.never_buy_net_bp, at0), ("exact", d.q, d.net_bp, at)):
        sheet.add(f"fig1a.{name}.position", POSITION_WORDS[q], "position", f"{who}: position {name.replace('_', ' ')} "
                  "picks", src, f"q = {q} in the {row}")
        sheet.add(f"fig1a.{name}.net_utility_bp", net, "bp", f"{who}: net utility of {name.replace('_', ' ')} on that "
                  f"date{drawn(net)}", src, f"net_utility x 1e4 in the {row}")
    sheet.add("fig1a.exact.prices_paid_bp", d.paid_bp, "bp", f"{who}: prices exact paid in all (not drawn; part of its "
              "net utility)", src, f"acquisition_cost x 1e4 in the {at}")
    sheet.add("fig1a.next_day_price_change_bp", d.next_day_bp, "bp", f"{who}: next-day price change"
              f"{drawn(d.next_day_bp, 1)}", src, f"realized_return x 1e4 in the {at}")
    bought = log.loc[log["policy"] == TRACE_POLICY, "purchases"].fillna("")
    pattern = ">".join(d.bought)
    sheet.add("fig1a.days_with_the_same_purchases", int((bought == pattern).sum()), "days",
              f"{who}: test days on which exact buys what it buys on the traced date ({' then '.join(d.bought)}); "
              "not drawn, it says how typical the traced date is", src,
              f"count of rows of policy {TRACE_POLICY} whose purchases column is {pattern!r}")
    sheet.add("fig1a.test_days", int(len(bought)), "days", f"{who}: number of test days", src,
              f"number of rows of policy {TRACE_POLICY}")

    who = f"Figure 1b, {day}"
    util = "src.utility.expected_utility with lam and tau of the manifest and q_prev of the traced date"
    sheet.add("fig1b.belief_sd_bp", math.sqrt(d.var_after) * BP, "bp", f"{who}: standard deviation of the belief the "
              "curves are drawn for (after the purchases; not drawn)", src, f"sqrt(v_post) x 1e4 in the {at}")
    sheet.add("fig1b.belief_sd_before_purchases_bp", math.sqrt(d.var_before) * BP, "bp", f"{who}: standard deviation "
              "of the belief before the purchases, the one the numbers sheet uses for thresholds (not drawn)", src,
              f"sqrt(v_prior) x 1e4 in the {at}")
    sheet.add("fig1b.flat_line_bp", -marks["leave_bp"], "bp", f"{who}: level of the flat line: going flat from "
              f"{POSITION_WORDS[d.q_prev]} pays the trading cost (label says {marks['leave_bp']:g} bp)", man,
              "minus config.decision.tau x |0 - q_prev| x 1e4")
    for x, below, above in marks["switches"]:
        key = f"fig1b.switch_{POSITION_WORDS[below]}_to_{POSITION_WORDS[above]}"
        other = [s for s in switching_points(d.var_before, params, d.q_prev, X_RANGE_BP[0] / BP, X_RANGE_BP[1] / BP)
                 if s[1:] == (below, above)][0][0]
        what = (f"belief mean at which the best position changes from {POSITION_WORDS[below]} to "
                f"{POSITION_WORDS[above]} when yesterday's position is {POSITION_WORDS[d.q_prev]}")
        how = f"crossing of the expected utilities of the two positions ({util})"
        sheet.add(f"{key}_bp", x * BP, "bp", f"{who}: {what}, for the belief variance after the purchases"
                  f"{drawn(x * BP)}", f"{src}; {man}", f"{how}, variance v_post")
        sheet.add(f"{key}_before_purchases_bp", other * BP, "bp", f"{who}: {what}, for the belief variance before the "
                  "purchases (prints the same label: checked)", f"{src}; {man}", f"{how}, variance v_prior")
    if marks["flat_start"] is not None:
        other = [s for s in switching_points(d.var_before, params, 0, X_RANGE_BP[0] / BP, X_RANGE_BP[1] / BP)
                 if s[2] == 1][0][0]
        what = "belief mean above which an agent that is flat goes long"
        how = f"crossing of the expected utilities of long and flat for q_prev = 0 ({util.split(' and q_prev')[0]})"
        sheet.add("fig1b.long_from_flat_bp", marks["flat_start"] * BP, "bp", f"{who}: {what}, for the belief variance "
                  f"after the purchases{drawn(marks['flat_start'] * BP)}", f"{src}; {man}", f"{how}, variance v_post")
        sheet.add("fig1b.long_from_flat_before_purchases_bp", other * BP, "bp", f"{who}: {what}, for the belief variance "
                  "before the purchases; equals text.lam1.long_entry_threshold_bp of the numbers sheet (prints the "
                  "same label: checked)", f"{src}; {man}", f"{how}, variance v_prior")
    for name, (x, y), var, col in (("before", marks["before"], d.var_before, f"G_final x 1e4 in the {at0}"),
                                   ("after", marks["after"], d.var_after, f"G_final x 1e4 in the {at}")):
        sheet.add(f"fig1b.{name}.belief_mean_bp", x, "bp", f"{who}: x of the '{name}' marker{drawn(x)}", src,
                  f"{'m_prior' if name == 'before' else 'm_post'} x 1e4 in the {at}")
        sheet.add(f"fig1b.{name}.value_of_stopping_bp", y, "bp", f"{who}: y of the '{name}' marker, the expected utility "
                  "of the best position at that belief", src, col)
        for q in (1, 0, -1):
            m = x / BP
            sheet.add(f"fig1b.{name}.expected_utility_{POSITION_WORDS[q]}_bp",
                      float(expected_utility(q, m, m * m + var, d.q_prev, params)) * BP, "bp",
                      f"{who}: expected utility of {POSITION_WORDS[q]} at the belief {name} the purchases (not drawn as a "
                      "number)", f"{src}; {man}", f"{util}, at the logged belief mean and variance")
    if marks["switches"]:
        nearest = min(marks["switches"], key=lambda s: abs(s[0] * BP - marks["after"][0]))
        sheet.add("fig1b.after.distance_to_switching_point_bp", abs(nearest[0] * BP - marks["after"][0]), "bp",
                  f"{who}: distance from the belief mean after the purchases to the nearest switching point "
                  f"({POSITION_WORDS[nearest[1]]} / {POSITION_WORDS[nearest[2]]}); the marker covers this gap in print",
                  f"{src}; {man}", "absolute difference of fig1b.after.belief_mean_bp and that switching point (v_post)")

    for run in runs:
        L, tag = f"lam{run['lam']:g}", run["tag"]
        src2 = f"results/logs/{tag}_log.csv.gz"
        who = f"Figure 2, lambda = {run['lam']:g}"
        first = run["series"][TRACE_POLICY]
        sheet.add(f"fig2.{L}.test_days", run["n"], "days", f"{who}: test days on the x-axis, {first.index[0].date()} to "
                  f"{first.index[-1].date()}", src2, "number of dates of the log")
        for pol in CUMULATIVE_POLICIES:
            s, name = run["series"][pol], POLICY_WORDS[pol]
            k = f"fig2.{L}.{name.replace(' ', '_')}"
            line = f"running sum over the test dates of (net_utility of {pol} - net_utility of {BASELINE}) x 1e4"
            sheet.add(f"{k}.end_bp", float(s.iloc[-1]), "bp", f"{who}: where the {name} line ends "
                      f"({s.index[-1].date()}); a plain sum of daily differences, not compounded", src2,
                      f"last value of the {line}; equals n x mean_diff_bp of {tag}_paired.csv (checked)")
            sheet.add(f"{k}.lowest_bp", float(s.min()), "bp", f"{who}: lowest point of the {name} line, on "
                      f"{s.idxmin().date()}", src2, f"minimum of the {line}")
            sheet.add(f"{k}.highest_bp", float(s.max()), "bp", f"{who}: highest point of the {name} line, on "
                      f"{s.idxmax().date()}", src2, f"maximum of the {line}")
            sheet.add(f"{k}.change_last_{LAST_DAYS}_days_bp", float(s.iloc[-1] - s.iloc[-1 - LAST_DAYS]), "bp",
                      f"{who}: change of the {name} line over the last {LAST_DAYS} test dates, "
                      f"{s.index[-LAST_DAYS].date()} to {s.index[-1].date()} (how much of the line's right end is one "
                      "week of data)", src2, f"last value minus the value {LAST_DAYS} dates earlier of the {line}")
        sheet.add(f"fig2.{L}.greedy_largest_gap_to_exact_bp", run["greedy_gap"], "bp",
                  f"{who}: largest distance between the greedy line (not drawn) and the exact line on any date", src2,
                  "maximum over dates of |cumulative greedy - cumulative exact|")
    return sheet


# ------------------------------------------------------------------ output
def check_print_size(fig, name: str, max_height: float) -> None:
    """Width exactly FIG_W, height within the limit, no text under MIN_FONT, nothing outside the page, no text on
    another text. The figure must have been drawn."""
    w, h = fig.get_size_inches()
    small = smallest_font(fig)
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    inside = box.x0 >= -0.005 and box.y0 >= -0.005 and box.x1 <= w + 0.005 and box.y1 <= h + 0.005
    clashes = overlapping_texts(fig)
    print(f"  {name}: {w:.2f} x {h:.2f} in (limit {FIG_W:.2f} x {max_height:.2f}); smallest text {small:g} pt "
          f"(limit {MIN_FONT:g}); ink spans x {box.x0:.3f}..{box.x1:.3f}, y {box.y0:.3f}..{box.y1:.3f} in "
          f"-> {'inside the page' if inside else 'CLIPPED'}; overlapping texts: {clashes or 'none'}")
    _require(abs(w - FIG_W) < 1e-9 and h <= max_height + 1e-9, f"{name}: wrong print size {w} x {h}")
    _require(small >= MIN_FONT, f"{name}: text of {small} pt is below {MIN_FONT} pt")
    _require(inside, f"{name}: something is drawn outside the {w} x {h} in page")
    _require(not clashes, f"{name}: texts overlap: {clashes}")


def save_checked(figures, numbers: Sheet, out: Path) -> None:
    """Check every figure, and only then create the folder and write every file.

    ``figures`` holds (name, figure, largest height in inches). A failed check raises before anything is written,
    so the output folder never holds a new figure next to a stale one.
    """
    print("=== print-size checks (nothing is written unless all pass) ===")
    for name, fig, max_height in figures:
        fig.canvas.draw()
        check_print_size(fig, name, max_height)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig, _ in figures:
        fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(out / f"{name}.png", dpi=300)
        print(f"  wrote {out / (name + '.pdf')} and .png")
    numbers.frame().to_csv(out / "figure_numbers.csv", index=False)
    print(f"  wrote {out / 'figure_numbers.csv'} ({len(numbers)} rows)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/figures/report", help="output folder (created if missing)")
    ap.add_argument("--no-notes", action="store_true",
                    help="leave out the plain words after lambda in the panel titles of figure 2")
    args = ap.parse_args(argv)
    out = resolve(args.out)
    with plt.rc_context(RC):
        log, params, _ = load(TRACE_TAG)
        day = trace_day(log, TRACE_DATE, TRACE_POLICY, load_prices_bp(TRACE_TAG), fitted_model(TRACE_TAG))
        check_traced_day(day, params)
        print_traced_day(day, params)
        fig1, marks = figure_one(day, params)
        print_figure_one_b(day, params, marks)
        runs = [load_cumulative(tag) for tag in ("exp1_lam1", "exp1_lam5")]
        fig2 = figure_two(runs, notes=not args.no_notes)
        numbers = figure_numbers(log, day, params, marks, runs)
        print("=== colours of figure 2 against white (contrast 3:1 is the usual floor for a line) ===")
        for pol in CUMULATIVE_POLICIES:
            print(f"  {POLICY_WORDS[pol]:10s} {POLICY_COLORS[pol]}: contrast {contrast_ratio(POLICY_COLORS[pol]):.2f}:1; "
                  f"dash pattern {POLICY_DASH[pol]}, line width {POLICY_WIDTH[pol]} pt, direct label and legend entry")
        try:
            save_checked((("fig1_one_day", fig1, FIG1_H_MAX), ("fig2_cumulative", fig2, FIG2_H_MAX)), numbers, out)
        finally:
            plt.close(fig1)
            plt.close(fig2)


if __name__ == "__main__":
    main()
