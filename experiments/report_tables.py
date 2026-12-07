"""Tables 1-3 of the final report and the numbers sheet, all computed from the saved results.

Cheap enough for the laptop: arithmetic on saved replay logs and tables (no replay, no model fitting).

    python -m experiments.report_tables --out <folder>        # default folder: results/tables/report
    python -m experiments.report_tables --tab3-se iid         # print the independent-days standard error in Table 3
    python -m experiments.report_tables --no-notes            # leave out the note rows and the words after lambda
    python -m experiments.report_tables --recompute-sweeps    # also rerun experiments/reference_rows.py's own sweep code

Reads  results/logs/exp1_lam{1,5}_log.csv.gz, results/logs/exp3_lam{1,5}_c*_log.csv.gz,
       results/tables/{exp1,exp3}_*_manifest.json, results/tables/exp2_counterfactuals_lam{1,5}.csv.gz,
       data/processed/forecast_archive.csv, configs/default.toml, and, as cross-checks,
       results/tables/{exp1_lam*_paired, exp1_lam*_summary, reference_rows, reference_rows_vs_always_long,
       exp2_voi_calibration, exp3_cost_sensitivity, bootstrap_sensitivity, predicted_vs_realized_sensitivity}.csv
Writes <out>/
  tab1_policies.tex            policies: mean net utility, difference from never buy, share of days with a purchase
                               and share of days long
  tab2_predicted_realized.tex  gain from buying: predicted by the model against realized (Experiment 2)
  tab3_fit_vs_test.tex         the fit period against the test period
  numbers_sheet.csv            key, value, unit, meaning, source_file, how_computed: every number the tables
                               print and every number the text cites, at full precision

Each .tex file holds one tabular environment (it needs \\usepackage{booktabs} only). Every digit is in math mode,
so a table is set in one digit font. Means are printed with two decimals; the end points of bootstrap intervals
with one, because their second decimal changes with the bootstrap seed (the numbers sheet keeps full precision).
The widths were checked with the paper's style at its 9 pt size (the size command "small") and the Times-like
text font of report_sample.tex: the float that includes a table has to set that size and that font.
The tables print from the numbers sheet, so a cell and its sheet row cannot disagree. Nothing is written unless
every check passes (tolerance 1e-9 bp).

All intervals: circular block bootstrap with the defaults of src.evaluation.block_bootstrap (block 21 days,
2000 resamples, 95%) and the run seed of the manifest, exactly as experiments/reference_rows.py and
results/tables/exp1_lam*_paired.csv.

Which checks are outside checks. exp1_lam*_paired.csv, exp1_lam*_summary.csv, exp2_voi_calibration.csv and
exp3_cost_sensitivity.csv were written by the replay pipeline: reproducing them is a check against other code.
reference_rows.csv, reference_rows_vs_always_long.csv, bootstrap_sensitivity.csv and
predicted_vs_realized_sensitivity.csv were written by experiments/reference_rows.py with functions this script
imports: equality with them only shows that the saved files are not stale. For those numbers the outside check is a
second implementation in this file (plain arithmetic for the constant-position rows, and ``resampled_sums``, a
bootstrap that adds block sums instead of indexing days), which must agree with the first to 1e-9.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import time
from pathlib import Path
from typing import Sequence

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from experiments.reference_rows import (BLOCKS, CONSTANT, SEEDS, TOL_BP, load, predicted_vs_realized, reference_rows,
                                        sensitivity, vs_always_long, with_constant_policies)
from src.backtest import BELIEF_COLS, load_archive
from src.belief_model import GaussianBelief, GaussianJointModel
from src.config import load_config, resolve
from src.evaluation import block_bootstrap, mean_ci, paired_differences
from src.utility import UtilityParams, choose_position, expected_utility

TABLES = resolve("results/tables")
LOGS = resolve("results/logs")
TAGS = ("exp1_lam1", "exp1_lam5")
TRACED_DAY = "2015-09-10"  # the day followed step by step in the paper (lambda = 1); Figure 1 imports it from here
BP = 1e4
DEC_BP, DEC_CI, DEC_PCT, DEC_CORR = 2, 1, 2, 3  # decimals printed in the tables (DEC_CI: interval end points)
FLOAT_ATOL = 1e-12  # two logged floats closer than this (1e-8 bp) count as equal


def same_bootstrap_defaults(reference, *others, names=("block", "n_boot")) -> dict:
    """Defaults of ``names`` in ``reference``; raises if one of ``others`` has a different default.

    The settings reported in the sheet are read from one function while Table 1 is computed through another,
    so the two sets of defaults have to be the same.
    """
    ref = inspect.signature(reference).parameters
    for fn in others:
        got = inspect.signature(fn).parameters
        for name in names:
            if got[name].default != ref[name].default:
                raise RuntimeError(f"default {name} of {fn.__name__} is {got[name].default}, but {reference.__name__} "
                                   f"has {ref[name].default}: the reported bootstrap settings would be wrong")
    return {name: p.default for name, p in ref.items() if p.default is not inspect.Parameter.empty}


# The bootstrap behind every published interval: the defaults of src.evaluation.block_bootstrap.
_BOOT = same_bootstrap_defaults(block_bootstrap, paired_differences)
BLOCK, N_BOOT, ALPHA = (_BOOT[k] for k in ("block", "n_boot", "alpha"))
LEVEL = f"{100 * (1 - ALPHA):g}"  # "95"
PCT_LO, PCT_HI = f"{100 * ALPHA / 2:g}", f"{100 * (1 - ALPHA / 2):g}"  # "2.5", "97.5"
BOOT = (f"circular block bootstrap of the daily values (block {BLOCK} days, {N_BOOT} resamples, seed = run seed "
        "of the manifest; src.evaluation.mean_ci)")
SEED_LABEL = f"{SEEDS[0]}..{SEEDS[-1]}"
SWEEP = (f"block lengths {list(BLOCKS)} x seeds {SEED_LABEL} ({len(BLOCKS) * len(SEEDS)} bootstrap intervals, "
         f"{N_BOOT} resamples each)")

# Names used in the paper (plain words) and in the keys of the numbers sheet. Figure 1 and 2 import them from here.
PAPER_NAME = {"free_only": "never buy", "always_long": "always long", "always_flat": "always flat",
              "random": "random", "always_buy": "always buy", "myopic_voi": "greedy", "optimal_voi": "exact"}
KEY_NAME = {p: name.replace(" ", "_") for p, name in PAPER_NAME.items()}
TAB1_ROWS = ("free_only", "always_long", "always_flat", "random", "always_buy", "myopic_voi", "optimal_voi")
POSITION = {1: "long", 0: "flat", -1: "short"}
COMPARISONS = {"optimal_voi": "exact", "always_buy": "always_buy", "random": "random"}  # each minus never buy
PURCHASE_PATTERNS = {"": "nothing", "A": "A_only", "B": "B_only", "A>B": "A_then_B", "B>A": "B_then_A"}
GENERATED = ("% generated by experiments/report_tables.py from the saved results; do not edit by hand\n"
             "% widths were checked at the 9 pt size of the paper's style with its Times-like text font: "
             "keep that size and font in the float")


def lambda_words(lams) -> dict[float, str]:
    """Plain words for the lambdas that are compared: the smallest is the less risk-averse, the largest the more."""
    values = sorted({float(x) for x in lams})
    if len(values) < 2:
        return {}
    return {values[0]: "less risk-averse", values[-1]: "more risk-averse"}


# ---------------------------------------------------------------------- pure helpers
def fmt_num(x: float, decimals: int = 2, signed: bool = False) -> str:
    """One LaTeX math cell: fmt_num(-3.357) -> '$-3.36$'. signed=True puts '+' on positive values.

    A value that rounds to zero prints without a sign (never '$-0.00$').
    """
    digits = f"{abs(float(x)):.{decimals}f}"
    if float(digits) == 0.0:
        sign = ""
    elif x < 0:
        sign = "-"
    else:
        sign = "+" if signed else ""
    return f"${sign}{digits}$"


def fmt_int(n: int) -> str:
    """Whole number with a thousands comma: fmt_int(4010) -> '$4{,}010$'."""
    if int(n) != n:
        raise ValueError(f"not a whole number: {n!r}")
    return "$" + f"{int(n):,}".replace(",", "{,}") + "$"


def fmt_interval(lo: float, hi: float, decimals: int = 2) -> str:
    """Interval with signed end points: fmt_interval(-5.954, -0.985) -> '[$-5.95$, $-0.98$]'."""
    if lo > hi:
        raise ValueError(f"interval end points out of order: {lo}, {hi}")
    return f"[{fmt_num(lo, decimals, signed=True)}, {fmt_num(hi, decimals, signed=True)}]"


def partial_correlation(x, y, z) -> float:
    """Sample partial correlation of x and y given z (the correlation of their residuals after a line in z)."""
    c = np.corrcoef(np.vstack([x, y, z]))
    rxy, rxz, ryz = c[0, 1], c[0, 2], c[1, 2]
    return float((rxy - rxz * ryz) / np.sqrt((1.0 - rxz * rxz) * (1.0 - ryz * ryz)))


def correlation(x, y) -> float:
    return float(np.corrcoef(x, y)[0, 1])


def sample_sd(x) -> float:
    return float(np.std(x, ddof=1))


def correlation_se_iid(rho: float, n: int, n_given: int = 0) -> float:
    """Textbook standard error of a (partial) correlation: sqrt((1 - rho^2) / (n - 2 - n_given)).

    It is the one behind the usual t test (rho / se has n - 2 - n_given degrees of freedom) and assumes
    independent days with constant variance. n_given = number of variables held fixed.
    """
    dof = n - 2 - n_given
    if dof <= 0:
        raise ValueError(f"need more than {2 + n_given} observations, got {n}")
    return float(np.sqrt((1.0 - rho * rho) / dof))


def mean_se_iid(x) -> float:
    """Standard error of a mean for independent days: sd (ddof 1) / sqrt(n)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        raise ValueError("need at least two observations")
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def sd_se_iid(x) -> float:
    """Standard error of a standard deviation for independent days, without assuming a normal distribution.

    With m2 and m4 the second and fourth central moments of the sample: sqrt((m4 - m2^2) / (4 n m2)).
    (Var(s^2) = (mu4 - sigma^4) / n, and s = sqrt(s^2) has derivative 1 / (2 sigma).)
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        raise ValueError("need at least two observations")
    d = x - x.mean()
    m2, m4 = float(np.mean(d ** 2)), float(np.mean(d ** 4))
    if m2 <= 0:
        raise ValueError("the sample is constant")
    return float(np.sqrt((m4 - m2 * m2) / (4.0 * len(x) * m2)))


def long_entry_threshold(var: float, params: UtilityParams) -> float:
    """Belief mean m above which an agent that is flat goes long, when its belief about r has variance var.

    Long beats flat when expected_utility(1, m, var + m^2, q_prev=0) > expected_utility(0, ...) = 0, that is
    m - lam (var + m^2) - tau > 0. The left side rises in m up to m = 1 / (2 lam); the threshold is its root there.
    """
    def gain(m: float) -> float:
        s2 = var + m * m
        return float(expected_utility(1, m, s2, 0, params) - expected_utility(0, m, s2, 0, params))

    top = 1.0 / (2.0 * params.lam) if params.lam > 0 else 1.0
    if not gain(top) > 0:
        raise ValueError("a flat agent never goes long under these parameters")
    return float(brentq(gain, 0.0, top, xtol=1e-18, rtol=1e-14))


def long_keep_threshold(var: float, params: UtilityParams) -> float:
    """Belief mean m above which an agent that is already long stays long instead of going flat.

    Staying long beats going flat when expected_utility(1, m, var + m^2, q_prev=1) > expected_utility(0, ..., q_prev=1),
    that is m - lam (var + m^2) > -tau: leaving costs the trading cost, so this threshold lies 2 tau below the entry
    threshold of ``long_entry_threshold`` (to first order). At the root long also beats short, because the root is
    above -tau.
    """
    def gain(m: float) -> float:
        s2 = var + m * m
        return float(expected_utility(1, m, s2, 1, params) - expected_utility(0, m, s2, 1, params))

    top = 1.0 / (2.0 * params.lam) if params.lam > 0 else 1.0
    if not gain(top) > 0:
        raise ValueError("a long agent never stays long under these parameters")
    if not gain(-1.0) < 0:
        raise ValueError("a long agent stays long at every belief mean above -100% under these parameters")
    return float(brentq(gain, -1.0, top, xtol=1e-18, rtol=1e-14))


def same_start_arm(cf: pd.DataFrame, params: UtilityParams, price_A: float, price_B: float,
                   atol: float = FLOAT_ATOL) -> dict[str, np.ndarray]:
    """What the exact policy did on each day of the same-start comparison (the exp2 counterfactual file).

    The file gives the number of purchases (buys_opt), the position after each possible set of purchases (q0 with
    none, q_A, q_B, q_AB) and the realized gain over not buying (real_full_opt), but not the position the exact
    policy ended in. It is recovered here: none bought -> q0, both -> q_AB, one -> q_A or q_B, whichever reproduces
    real_full_opt. Every day is then checked: real_full_opt must equal u(q) - u(q0) - prices paid, with
    u(q) = q r - lam q^2 r^2 - tau |q - q_prev|. Raises ValueError when a day cannot be reproduced or is ambiguous.

    Returns arrays over days: ``q`` (position of the exact arm), ``before_prices`` (u(q) - u(q0), zero when the
    position is the one never buy takes) and ``paid`` (prices paid).
    """
    r, qp = cf["realized_return"].to_numpy(dtype=float), cf["q_prev"].to_numpy(dtype=float)
    real, n_buys = cf["real_full_opt"].to_numpy(dtype=float), cf["buys_opt"].to_numpy()

    def u(q: np.ndarray) -> np.ndarray:
        return q * r - params.lam * q * q * r * r - params.tau * np.abs(q - qp)

    q0, qa, qb, qab = (cf[c].to_numpy(dtype=float) for c in ("q0", "q_A", "q_B", "q_AB"))
    if not np.isin(n_buys, (0, 1, 2)).all():
        raise ValueError("buys_opt must be 0, 1 or 2 on every day")
    fits_a = np.isclose(real, u(qa) - u(q0) - price_A, rtol=0.0, atol=atol)
    fits_b = np.isclose(real, u(qb) - u(q0) - price_B, rtol=0.0, atol=atol)
    one = n_buys == 1
    if (one & ~fits_a & ~fits_b).any():
        raise ValueError("a day with one purchase is reproduced by neither forecast A nor forecast B")
    if (one & fits_a & fits_b & (qa != qb)).any():
        raise ValueError("a day with one purchase is reproduced by A and by B with different positions")
    q = np.where(n_buys == 0, q0, np.where(n_buys == 2, qab, np.where(fits_a, qa, qb)))
    paid = np.where(n_buys == 0, 0.0, np.where(n_buys == 2, price_A + price_B, np.where(fits_a, price_A, price_B)))
    before_prices = u(q) - u(q0)
    if not np.allclose(before_prices - paid, real, rtol=0.0, atol=atol):
        raise ValueError("real_full_opt is not u(q) - u(q0) - prices paid on every day")
    return {"q": q, "before_prices": before_prices, "paid": paid}


def days_differing(a: pd.DataFrame, b: pd.DataFrame, cols, atol: float = 0.0) -> int:
    """Number of rows on which a and b differ in any of cols.

    Two missing values count as equal; two floats count as equal when they are within atol.
    """
    if len(a) != len(b):
        raise ValueError("frames have different lengths")
    differ = np.zeros(len(a), dtype=bool)
    for c in cols:
        x, y = a[c].reset_index(drop=True), b[c].reset_index(drop=True)
        both_missing = (x.isna() & y.isna()).to_numpy(dtype=bool)
        if pd.api.types.is_float_dtype(x) and pd.api.types.is_float_dtype(y):
            same = np.abs(x.to_numpy() - y.to_numpy()) <= atol  # False when either is missing
        else:
            same = (x == y).fillna(False).to_numpy(dtype=bool)
        differ |= ~(same | both_missing)
    return int(differ.sum())


def belief_chain(model: GaussianJointModel, y0: float, seen: Sequence[tuple[str, float]]) -> list[GaussianBelief]:
    """Beliefs about r after the free forecast and then after each forecast seen, in the order given.

    Plain Gaussian conditioning of the joint model (order r, y0, A, B) with src.belief_model; nothing is fitted.
    """
    out = [model.belief({"y0": float(y0)})]
    for name, value in seen:
        out.append(out[-1].condition(name, float(value)))
    return out


# ---------------------------------------------------------------------- a second bootstrap implementation
def block_starts(n: int, block: int, n_boot: int, seed: int) -> tuple[np.ndarray, int, int]:
    """Block starts of every resample, drawn exactly as src.evaluation._block_indices draws them.

    Returns (starts, block, tail): starts has one row per resample; a resample is the blocks of length ``block``
    that begin at starts[b, :-1], followed by the first ``tail`` days of the block that begins at starts[b, -1].
    """
    block = max(1, min(int(block), n // 2))
    n_blocks = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = np.empty((n_boot, n_blocks), dtype=np.int64)
    for b in range(n_boot):  # one draw per resample, like the loop of src.evaluation.block_bootstrap
        starts[b] = rng.integers(0, n, size=n_blocks)
    return starts, block, n - (n_blocks - 1) * block


def resampled_sums(rows, block: int, n_boot: int, seed: int) -> np.ndarray:
    """Sum of each row of ``rows`` (m series of n days) over every resample of the circular block bootstrap.

    Returns an array (n_boot, m). The resamples are those of src.evaluation.block_bootstrap(block, n_boot, seed) for
    series of this length, but a resample is never built: its sum is the sum of the circular block sums that start
    at the drawn days. Dividing by n gives the resampled mean; sums of products give resampled correlations.
    """
    z = np.atleast_2d(np.asarray(rows, dtype=float))
    n = z.shape[1]
    if n == 0:
        raise ValueError("no days to resample")
    starts, block, tail = block_starts(n, block, n_boot, seed)

    def window(length: int) -> np.ndarray:  # w[k, s] = z[k, s] + ... + z[k, s + length - 1], days counted round the end
        ext = np.concatenate([z, z[:, :length - 1]], axis=1)
        return np.lib.stride_tricks.sliding_window_view(ext, length, axis=1).sum(axis=-1)

    full, last = window(block), window(tail)
    out = np.empty((n_boot, z.shape[0]))
    for k in range(z.shape[0]):
        out[:, k] = full[k][starts[:, :-1]].sum(axis=1) + last[k][starts[:, -1]]
    return out


def _percentile_ends(boots: np.ndarray) -> np.ndarray:
    """Lower and upper end of the interval of each column of ``boots`` (resamples in rows): array (2, m)."""
    return np.percentile(boots, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)], axis=0)


def _excludes_zero(lo: float, hi: float) -> bool:
    return bool(lo > 0 or hi < 0)


def mean_sweep(series: dict[str, np.ndarray], seed: int, blocks=BLOCKS, seeds=SEEDS, n_boot: int = N_BOOT) -> dict:
    """Bootstrap interval of the mean of each daily series at every block length: run seed, and across ``seeds``.

    out[name][block] = {"mean", "lo", "hi" (run seed), "run_excludes_zero" (0 or 1), "lo_min", "lo_max", "hi_min",
    "hi_max" (range of each end point over ``seeds``), "n_excluding_zero" (how many of the ``seeds`` intervals
    exclude zero)}. All series must have the same length; computed with ``resampled_sums``.
    """
    names = list(series)
    z = np.vstack([np.asarray(series[k], dtype=float) for k in names])
    n = z.shape[1]
    out: dict = {k: {} for k in names}
    for block in blocks:
        run = _percentile_ends(resampled_sums(z, block, n_boot, seed) / n)
        ends = np.stack([_percentile_ends(resampled_sums(z, block, n_boot, s) / n) for s in seeds])  # (seeds, 2, m)
        for j, k in enumerate(names):
            lo, hi = ends[:, 0, j], ends[:, 1, j]
            out[k][block] = {"mean": float(z[j].mean()), "lo": float(run[0, j]), "hi": float(run[1, j]),
                             "run_excludes_zero": int(_excludes_zero(run[0, j], run[1, j])),
                             "lo_min": float(lo.min()), "lo_max": float(lo.max()), "hi_min": float(hi.min()),
                             "hi_max": float(hi.max()),
                             "n_excluding_zero": int(sum(_excludes_zero(a, b) for a, b in zip(lo, hi)))}
    return out


CORRELATIONS = ("corr_y0_r", "pcorr_A", "pcorr_B")  # the three correlations of Table 3, in the order of its rows


def correlation_sweep(d: pd.DataFrame, seed: int, blocks=BLOCKS, seeds=SEEDS, n_boot: int = N_BOOT) -> dict:
    """The block-length x seed sweep for the three correlations of Table 3 on one period of the archive.

    out[name][block] = {"se", "lo", "hi" (run seed), "n_excluding_zero" (of the ``seeds`` intervals)}.
    The resampled correlations come from resampled sums of the series and of their products (``resampled_sums``);
    every series is first centred and scaled, which leaves a correlation unchanged.
    """
    x = np.vstack([d[c].to_numpy(dtype=float) for c in BELIEF_COLS])
    x = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    r, y0, a, b = x
    rows = np.vstack([r, y0, a, b, r * r, y0 * y0, a * a, b * b, r * y0, a * r, a * y0, b * r, b * y0])
    n = x.shape[1]

    def stats(sums: np.ndarray) -> np.ndarray:  # (n_boot, 13) -> (n_boot, 3) in the order of CORRELATIONS
        m = sums / n
        var = m[:, 4:8] - m[:, 0:4] ** 2

        def corr(col: int, i: int, j: int) -> np.ndarray:
            return (m[:, col] - m[:, i] * m[:, j]) / np.sqrt(var[:, i] * var[:, j])

        c_r0, c_ar, c_a0, c_br, c_b0 = corr(8, 0, 1), corr(9, 2, 0), corr(10, 2, 1), corr(11, 3, 0), corr(12, 3, 1)

        def partial(c_xr: np.ndarray, c_x0: np.ndarray) -> np.ndarray:
            return (c_xr - c_x0 * c_r0) / np.sqrt((1.0 - c_x0 ** 2) * (1.0 - c_r0 ** 2))

        return np.column_stack([c_r0, partial(c_ar, c_a0), partial(c_br, c_b0)])

    out: dict = {k: {} for k in CORRELATIONS}
    for block in blocks:
        boots = stats(resampled_sums(rows, block, n_boot, seed))
        run, se = _percentile_ends(boots), boots.std(axis=0, ddof=1)
        ends = np.stack([_percentile_ends(stats(resampled_sums(rows, block, n_boot, s))) for s in seeds])
        for j, k in enumerate(CORRELATIONS):
            out[k][block] = {"se": float(se[j]), "lo": float(run[0, j]), "hi": float(run[1, j]),
                             "n_excluding_zero": int(sum(_excludes_zero(lo, hi) for lo, hi in ends[:, :, j]))}
    return out


class Sheet:
    """The numbers sheet. Every number is stored once under a key, and the tables print from here."""

    COLUMNS = ("key", "value", "unit", "meaning", "source_file", "how_computed")

    def __init__(self) -> None:
        self._rows: dict[str, dict] = {}

    def add(self, key: str, value, unit: str, meaning: str, source: str, how: str):
        if key in self._rows:
            raise KeyError(f"duplicate key {key!r}")
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{key}: store a count or a word, not a boolean")
        if isinstance(value, np.integer):
            value = int(value)
        elif isinstance(value, (float, np.floating)):
            value = float(value)
            if not np.isfinite(value):
                raise ValueError(f"{key}: non-finite value {value}")
        self._rows[key] = {"key": key, "value": value, "unit": unit, "meaning": meaning, "source_file": source,
                           "how_computed": how}
        return value

    def alias(self, key: str, of: str, meaning: str) -> None:
        """Same number under a second key (a number the text cites that is also a table cell)."""
        row = self._rows[of]
        self.add(key, row["value"], row["unit"], meaning, row["source_file"], f"same number as {of}: " + row["how_computed"])

    def __getitem__(self, key: str):
        return self._rows[key]["value"]

    def __contains__(self, key: str) -> bool:
        return key in self._rows

    def __len__(self) -> int:
        return len(self._rows)

    def frame(self) -> pd.DataFrame:
        """Full precision: floats are written with repr (the shortest text that reads back to the same float)."""
        rows = [{**r, "value": repr(r["value"]) if isinstance(r["value"], float) else str(r["value"])}
                for r in self._rows.values()]
        return pd.DataFrame(rows, columns=list(self.COLUMNS))


# ---------------------------------------------------------------------- checks
def require(ok: bool, what: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        raise SystemExit(f"check failed: {what}. Nothing written.")


def require_close(what: str, got, want, tol: float = TOL_BP, other: str = "published") -> None:
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    with np.errstate(invalid="ignore"):  # inf - inf is nan, and nan fails the comparison below
        dev = float(np.max(np.abs(got - want))) if got.shape == want.shape and got.size else float("inf")
    require(dev < tol, f"{what}: max |computed - {other}| = {dev:.1e} (tolerance {tol:g})")


def _lam_key(lam: float) -> str:
    return f"lam{lam:g}"


def _manifest(tag: str) -> dict:
    with open(TABLES / f"{tag}_manifest.json") as f:
        return json.load(f)


def fitted_model(tag: str) -> GaussianJointModel:
    """The joint Gaussian belief the replay used (order r, y0, A, B), read from the run's manifest. No fitting."""
    fm = _manifest(tag)["first_belief_model"]
    return GaussianJointModel(np.array(fm["mean"], dtype=float), np.array(fm["cov"], dtype=float))


def _by_policy(log: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Each policy's rows in date order; all policies must cover the same dates."""
    out = {p: g.sort_values("date").reset_index(drop=True) for p, g in log.groupby("policy", sort=False)}
    dates = out["free_only"]["date"]
    if any(len(g) != len(dates) or not (g["date"] == dates).all() for g in out.values()):
        raise ValueError("policies do not cover the same dates")
    return out


def check_saved_sweep(file: str, what: str, rows: pd.DataFrame, got: dict, seed: int, mean_col: str) -> None:
    """The rows of one quantity in a saved sweep file against the sweep recomputed in this run (``mean_sweep``).

    The file must hold exactly one run-seed row and one seed-sweep row per block length, so a file with repeated or
    missing rows cannot change the 'N of 100' counts. End points must agree to the tolerance, counts exactly.
    """
    one, many = rows[rows["n_seeds"] == 1], rows[rows["n_seeds"] > 1]
    shape_ok = (len(rows) == 2 * len(BLOCKS) and sorted(one["block"]) == sorted(BLOCKS)
                and sorted(many["block"]) == sorted(BLOCKS) and bool((one["seed"].astype(str) == str(seed)).all())
                and bool((many["seed"].astype(str) == SEED_LABEL).all()) and bool((many["n_seeds"] == len(SEEDS)).all()))
    require(shape_ok, f"{file}, {what}: one run-seed row and one row for seeds {SEED_LABEL} at each block length "
            f"{list(BLOCKS)}, nothing else")
    one, many = one.set_index("block").loc[list(BLOCKS)], many.set_index("block").loc[list(BLOCKS)]
    saved = np.column_stack([one[[mean_col, "ci_lo_bp", "ci_hi_bp"]].to_numpy(dtype=float),
                             many[["ci_lo_min_bp", "ci_lo_max_bp", "ci_hi_min_bp", "ci_hi_max_bp"]].to_numpy(dtype=float)])
    mine = [[got[b][k] for k in ("mean", "lo", "hi", "lo_min", "lo_max", "hi_min", "hi_max")] for b in BLOCKS]
    require_close(f"{file}, {what}: every interval end point of the sweep, recomputed in this run with the "
                  "second bootstrap implementation", mine, saved, other="saved")
    counts = [[got[b]["run_excludes_zero"], got[b]["n_excluding_zero"]] for b in BLOCKS]
    saved_counts = np.column_stack([one["n_excluding_zero"], many["n_excluding_zero"]]).astype(int).tolist()
    require(counts == saved_counts, f"{file}, {what}: the counts of intervals excluding zero, recomputed in this run, "
            f"are the saved ones ({sum(c[1] for c in counts)} of {len(BLOCKS) * len(SEEDS)})")


# ---------------------------------------------------------------------- run settings
def setting_numbers(sheet: Sheet, seed: int) -> None:
    """The settings the tables and their notes print: lambda, trading cost, prices, bootstrap settings."""
    for tag in TAGS:
        dec = _manifest(tag)["config"]["decision"]
        src, L = f"results/tables/{tag}_manifest.json", _lam_key(dec["lam"])
        sheet.add(f"setting.{L}.lambda", float(dec["lam"]), "none", f"{tag}: weight lambda on q^2 r^2 in the utility",
                  src, "config.decision.lam")
        sheet.add(f"setting.{L}.trading_cost_bp", dec["tau"] * BP, "bp", f"{tag}: trading cost tau per unit change of "
                  "position", src, "config.decision.tau x 1e4")
        for s in ("A", "B"):
            sheet.add(f"setting.{L}.price_{s}_bp", dec[f"cost_{s}"] * BP, "bp", f"{tag}: price of forecast {s} "
                      "(default price)", src, f"config.decision.cost_{s} x 1e4")
    src = "src/evaluation.py"
    used = ("the same default in src.evaluation.paired_differences, through which Table 1 is computed (checked when "
            "this script starts); that the published tables used it is shown by reproducing them with it in this run")
    sheet.add("setting.bootstrap.block_days", BLOCK, "days", "block length of the circular block bootstrap", src,
              f"default of the argument block of src.evaluation.block_bootstrap; {used}")
    sheet.add("setting.bootstrap.resamples", N_BOOT, "count", "number of bootstrap resamples", src,
              f"default of the argument n_boot of src.evaluation.block_bootstrap; {used}")
    sheet.add("setting.bootstrap.interval_level_pct", 100 * (1 - ALPHA), "%", "level of every interval", src,
              "100 x (1 - alpha), alpha = default of the argument alpha of src.evaluation.block_bootstrap; the end "
              f"points are the {PCT_LO}th and {PCT_HI}th percentiles of the resampled means")
    sheet.add("setting.bootstrap.seed", seed, "none", "bootstrap seed (the run seed)",
              f"results/tables/{TAGS[0]}_manifest.json", "seed of the manifest (the same in both Experiment 1 runs)")
    src = "experiments/reference_rows.py"
    sheet.add("setting.sweep.block_lengths", ", ".join(str(b) for b in BLOCKS), "days",
              "block lengths of the robustness sweep of every 'intervals excluding zero' count", src, "BLOCKS")
    sheet.add("setting.sweep.seeds", SEED_LABEL, "none", "bootstrap seeds of the robustness sweep", src, "SEEDS")
    sheet.add("setting.sweep.intervals", len(BLOCKS) * len(SEEDS), "count",
              "bootstrap intervals in one robustness sweep", src, "number of block lengths x number of seeds")


# ---------------------------------------------------------------------- Table 1 and the numbers from the Exp1 logs
def policy_numbers(sheet: Sheet, tag: str, log: pd.DataFrame, params: UtilityParams, seed: int) -> None:
    lam, L = params.lam, _lam_key(params.lam)
    src = f"results/logs/{tag}_log.csv.gz; results/tables/{tag}_manifest.json"
    full = with_constant_policies(log, params)
    rows = reference_rows(full, lam, seed).set_index("policy")
    n = int(rows["n_dates"].iloc[0])
    w = _by_policy(log)
    ex, gr, nb, fo = w["optimal_voi"], w["myopic_voi"], w["free_only"], w["fixed_order"]

    # the published tables must be reproduced before anything is used
    cols = ["diff_vs_free_only_bp", "ci_lo_bp", "ci_hi_bp"]
    pub = pd.read_csv(TABLES / f"{tag}_paired.csv").set_index("policy")
    require(set(pub.index) == set(log["policy"].unique()) and bool((pub["n_dates"] == n).all()),
            f"{tag}_paired.csv covers the six logged policies on {n} days")
    require_close(f"{tag}_paired.csv, differences and intervals of the six logged policies",
                  rows.loc[pub.index, cols], pub[["mean_diff_bp", "ci_lo_bp", "ci_hi_bp"]])
    ref = pd.read_csv(TABLES / "reference_rows.csv")
    ref = ref[ref["lam"] == lam].set_index("policy")
    require_close(f"same as the saved reference_rows.csv (written by the same code; shows only that the file is not "
                  f"stale), lambda = {lam:g}, all nine rows",
                  rows.loc[ref.index, ["mean_net_bp", *cols]], ref[["mean_net_bp", *cols]], other="saved")
    g = log.groupby("policy", sort=False)
    share = pd.DataFrame({"buy_any": g["n_purchases"].apply(lambda s: float((s > 0).mean())),
                          "buy_both": g["n_purchases"].apply(lambda s: float((s == 2).mean())),
                          **{word: g["q"].apply(lambda s, q=q: float((s == q).mean())) for q, word in POSITION.items()}})
    summ = pd.read_csv(TABLES / f"{tag}_summary.csv").set_index("policy")
    require_close(f"{tag}_summary.csv, mean net utility and shares of the six logged policies",
                  np.column_stack([rows.loc[summ.index, "mean_net_bp"], share.loc[summ.index]]),
                  summ[["mean_net_bp", "freq_buy_any", "freq_buy_both", "frac_long", "frac_flat", "frac_short"]])
    constant = pd.DataFrame({name: {"buy_any": 0.0, "buy_both": 0.0, **{word: float(q == k) for k, word in POSITION.items()}}
                             for name, q in CONSTANT.items()}).T  # holds q on every day and buys nothing
    share = pd.concat([share, constant])

    # the outside check of Table 1: plain arithmetic for the constant positions, and the second bootstrap
    r, nb_net = nb["realized_return"].to_numpy(dtype=float), nb["net_utility"].to_numpy(dtype=float)
    by_hand = {"always_long": r - lam * r * r, "always_flat": np.zeros(n)}
    by_hand["always_long"][0] -= params.tau  # starts flat: one trade, on the first day
    net = {p: by_hand[p] if p in by_hand else w[p]["net_utility"].to_numpy(dtype=float) for p in TAB1_ROWS}
    others = [p for p in TAB1_ROWS if p != "free_only"]
    daily = np.vstack([(net[p] - nb_net) * BP for p in others])
    ends = _percentile_ends(resampled_sums(daily, BLOCK, N_BOOT, seed) / n)
    require_close(f"Table 1 (lambda = {lam:g}) recomputed a second way: always long as r - lambda r^2 less the trading "
                  "cost on the first day, always flat as zero, every mean, and every interval with the second "
                  "bootstrap implementation",
                  np.column_stack([[net[p].mean() * BP for p in others], daily.mean(axis=1), ends[0], ends[1]]),
                  rows.loc[others, ["mean_net_bp", *cols]], other="first implementation")

    for p in TAB1_ROWS:
        k, who = f"tab1.{L}.{KEY_NAME[p]}", f"Table 1, lambda = {lam:g}, {PAPER_NAME[p]}"
        if p in CONSTANT:
            series = (f"net utility of holding {POSITION[CONSTANT[p]]} on every test day and buying nothing, from "
                      "realized_return (experiments.reference_rows.constant_position_utility: starts flat, so it pays "
                      "the trading cost once, on the first day)")
            by_def = f"by construction: holds {POSITION[CONSTANT[p]]} on every day and buys nothing"
        else:
            series, by_def = f"net_utility of policy {p}", ""
        sheet.add(f"{k}.mean_net_bp", rows.loc[p, "mean_net_bp"], "bp/day", f"{who}: mean net utility", src,
                  f"mean over the {n} test days of {series}, x 1e4")
        if p != "free_only":
            diff = f"({series}) minus (net_utility of policy free_only) on the same day, each on its own position path"
            sheet.add(f"{k}.diff_bp", rows.loc[p, "diff_vs_free_only_bp"], "bp/day",
                      f"{who}: mean difference from never buy", src, f"mean over the {n} test days of {diff}, x 1e4")
            for end, col, pct in (("lo", "ci_lo_bp", PCT_LO), ("hi", "ci_hi_bp", PCT_HI)):
                sheet.add(f"{k}.diff_ci_{end}_bp", rows.loc[p, col], "bp/day",
                          f"{who}: {'lower' if end == 'lo' else 'upper'} end of the {LEVEL}% interval of the difference "
                          f"from never buy (the table prints {DEC_CI} decimal; the end itself moves by a few tenths of a bp with the bootstrap "
                          "seed, see results/tables/bootstrap_sensitivity.csv)", src,
                          f"{pct}th percentile of the {BOOT} of that daily difference")
        sheet.add(f"{k}.days_with_purchase_pct", 100.0 * share.loc[p, "buy_any"], "%",
                  f"{who}: share of test days with at least one purchase", src,
                  by_def or f"100 x share of the {n} rows of policy {p} with n_purchases > 0")
        sheet.add(f"{k}.days_long_pct", 100.0 * share.loc[p, "long"], "%", f"{who}: share of test days long", src,
                  by_def or f"100 x share of the {n} rows of policy {p} with q = 1")

    # ---- numbers the text cites, from the same log
    T = f"lambda = {lam:g}"
    sheet.add(f"text.{L}.days_same_position_greedy_exact", int((ex["q"] == gr["q"]).sum()), "days",
              f"{T}: test days on which greedy and exact chose the same position (of {n})", src,
              "count of dates with q of myopic_voi = q of optimal_voi")
    sheet.add(f"text.{L}.days_purchases_differ_greedy_exact", days_differing(ex, gr, ["purchases"]), "days",
              f"{T}: test days on which the purchases of greedy and exact differ", src,
              "count of dates on which the purchases column (what was bought, in order) of myopic_voi differs from "
              "that of optimal_voi")
    compared = [c for c in log.columns if c not in ("date", "policy", "decision_seconds")]
    not_identical = [c for c in compared if days_differing(ex, fo, [c]) > 0]
    sheet.add(f"text.{L}.days_exact_differs_from_fixed_order", days_differing(ex, fo, compared, atol=FLOAT_ATOL), "days",
              f"{T}: test days on which exact and fixed_order differ in anything logged", src,
              "count of dates on which optimal_voi and fixed_order differ in any log column other than "
              f"decision_seconds (a timing); floats within {FLOAT_ATOL:g} count as equal. Columns that are not "
              f"bit-for-bit identical: {', '.join(not_identical) or 'none'}")
    for p in ("free_only", "optimal_voi"):
        who = f"{T}, {PAPER_NAME[p]}"
        for q, word in POSITION.items():
            k = f"text.{L}.{KEY_NAME[p]}.days_{word}_pct"
            if f"tab1.{L}.{KEY_NAME[p]}.days_{word}_pct" in sheet:
                sheet.alias(k, f"tab1.{L}.{KEY_NAME[p]}.days_{word}_pct", f"{who}: share of test days {word}")
            else:
                sheet.add(k, 100.0 * share.loc[p, word], "%", f"{who}: share of test days {word}", src,
                          f"100 x share of the {n} rows of policy {p} with q = {q}")
    sheet.alias(f"text.{L}.exact.days_with_purchase_pct", f"tab1.{L}.exact.days_with_purchase_pct",
                f"{T}, exact: share of test days with at least one purchase (default price)")
    sheet.add(f"text.{L}.exact.days_second_purchase_pct", 100.0 * share.loc["optimal_voi", "buy_both"], "%",
              f"{T}, exact: share of test days with a second purchase (default price)", src,
              f"100 x share of the {n} rows of policy optimal_voi with n_purchases = 2")
    bought = ex["purchases"].fillna("")
    require(set(bought) <= set(PURCHASE_PATTERNS), f"every purchases entry of exact is one of "
            f"{[p or 'empty' for p in PURCHASE_PATTERNS]} (lambda = {lam:g})")
    for pattern, name in PURCHASE_PATTERNS.items():
        words = name.replace("_", " ")
        sheet.add(f"text.{L}.exact.days_buys_{name}", int((bought == pattern).sum()), "days",
                  f"{T}, exact: test days on which it buys {words} (of {n}; the five counts add up to {n})", src,
                  f"count of rows of policy optimal_voi whose purchases column is {pattern!r}"
                  + (" (empty: nothing bought)" if not pattern else ""))

    d = (ex["net_utility"] - nb["net_utility"]).to_numpy() * BP
    pair = "net_utility of optimal_voi minus net_utility of free_only, x 1e4"
    parts = (("position_effect", "gross_utility", 1.0, "the part that comes from the positions held (q r - lambda q^2 r^2; "
              "zero on a day with the same position)", "gross_utility of optimal_voi minus that of free_only"),
             ("trading_cost", "transaction_cost", -1.0, "the part that comes from trading costs (negative: exact paid more; "
              "the two arrive from different previous positions, so this is not zero on same-position days)",
              "minus (transaction_cost of optimal_voi minus that of free_only)"),
             ("prices_paid", "acquisition_cost", -1.0, "the part that is the prices exact paid for forecasts",
              "minus acquisition_cost of optimal_voi (never buy pays none)"))
    part = {name: sign * (ex[col] - nb[col]).to_numpy() * BP for name, col, sign, _, _ in parts}
    require_close(f"net utility = gross utility - trading cost - prices paid on every row of exact and never buy "
                  f"(lambda = {lam:g})", sum(part.values()), d, other="logged net utility")
    differ = (ex["q"] != nb["q"]).to_numpy()
    start_differs = (ex["q_prev"] != nb["q_prev"]).to_numpy()
    sheet.add(f"text.{L}.exact_minus_never_buy.sum_bp", d.sum(), "bp",
              f"{T}: sum over all {n} test days of exact minus never buy net utility", src, f"sum over dates of {pair}")
    for name, col, _, meaning, how in parts:
        sheet.add(f"text.{L}.exact_minus_never_buy.{name}_sum_bp", part[name].sum(), "bp",
                  f"{T}: of that sum over all {n} test days, {meaning}", src, f"sum over dates of {how}, x 1e4")
    for name, mask, rel in (("differ", differ, "!="), ("same", ~differ, "=")):
        word = "different positions" if name == "differ" else "the same position"
        where = f"dates with q of optimal_voi {rel} q of free_only"
        sheet.add(f"text.{L}.positions_{name}.days", int(mask.sum()), "days",
                  f"{T}: test days on which exact and never buy hold {word}", src, f"count of {where}")
        sheet.add(f"text.{L}.positions_{name}.sum_bp", d[mask].sum(), "bp",
                  f"{T}: exact minus never buy net utility, summed over the days on which they hold {word}. It is the "
                  "sum of three parts (position effect, trading costs, prices paid: the three rows that follow), not "
                  "one of them", src, f"sum of {pair} over {where}")
        for part_name, col, _, meaning, how in parts:
            sheet.add(f"text.{L}.positions_{name}.{part_name}_sum_bp", part[part_name][mask].sum(), "bp",
                      f"{T}: of the sum over the days on which exact and never buy hold {word}, {meaning}", src,
                      f"sum of {how}, x 1e4, over {where}")
    for name, mask, rel in (("same", ~start_differs, "="), ("differ", start_differs, "!=")):
        word = "the same position" if name == "same" else "different positions"
        sheet.add(f"text.{L}.previous_position_{name}.days", int(mask.sum()), "days",
                  f"{T}: test days that exact and never buy, each on its own path, start from {word} (Table 1 compares "
                  "the two paths; Table 2 starts both from never buy's previous position on every day)", src,
                  f"count of dates with q_prev of optimal_voi {rel} q_prev of free_only")
    for a, wa in POSITION.items():
        for b, wb in POSITION.items():
            if a == b:
                continue
            cell = ((nb["q"] == a) & (ex["q"] == b)).to_numpy()
            k = f"text.{L}.never_buy_{wa}_exact_{wb}"
            where = f"dates with q of free_only = {a} and q of optimal_voi = {b}"
            sheet.add(f"{k}.days", int(cell.sum()), "days", f"{T}: test days on which never buy is {wa} and exact is {wb}",
                      src, f"count of {where}")
            sheet.add(f"{k}.sum_bp", d[cell].sum(), "bp",
                      f"{T}: exact minus never buy net utility, summed over the days on which never buy is {wa} and "
                      f"exact is {wb}", src, f"sum of {pair} over {where}")
    # the cell with the largest loss at lambda = 1 (never buy long, exact flat), split by where exact started the
    # day: already flat (carried over) or still long (left that day)
    cell = ((nb["q"] == 1) & (ex["q"] == 0)).to_numpy()
    for q_start, word in POSITION.items():
        part_cell = cell & (ex["q_prev"] == q_start).to_numpy()
        k = f"text.{L}.never_buy_long_exact_flat.exact_started_{word}"
        where = f"dates with q of free_only = 1, q of optimal_voi = 0 and q_prev of optimal_voi = {q_start}"
        sheet.add(f"{k}.days", int(part_cell.sum()), "days",
                  f"{T}: of the test days on which never buy is long and exact is flat, those on which exact started "
                  f"the day {word}", src, f"count of {where}")
        sheet.add(f"{k}.sum_bp", d[part_cell].sum(), "bp",
                  f"{T}: exact minus never buy net utility, summed over the days on which never buy is long, exact is "
                  f"flat and exact started the day {word}", src, f"sum of {pair} over {where}")

    # which way the purchases of greedy and exact differ, and how much the exact plan expected to gain on those days
    bought_gr = gr["purchases"].fillna("")
    purchases_differ = (bought != bought_gr).to_numpy()
    require(int(purchases_differ.sum()) == sheet[f"text.{L}.days_purchases_differ_greedy_exact"],
            f"the purchases of greedy and exact differ on {int(purchases_differ.sum())} days (lambda = {lam:g})")
    counts_differ = (gr["n_purchases"].to_numpy() != ex["n_purchases"].to_numpy())
    require(bool((counts_differ <= purchases_differ).all()) and bool((gr["date"].to_numpy() == ex["date"].to_numpy()).all()),
            f"every day on which greedy and exact buy a different number of forecasts is among those days "
            f"({int(counts_differ.sum())} days, lambda = {lam:g})")
    one_way = purchases_differ & (bought_gr == "").to_numpy() & (bought != "").to_numpy()
    other_way = purchases_differ & (bought_gr != "").to_numpy() & (bought == "").to_numpy()
    sheet.add(f"text.{L}.purchases_differ.days_greedy_stops_exact_buys", int(one_way.sum()), "days",
              f"{T}: of the days on which the purchases of greedy and exact differ, those on which greedy buys nothing "
              "and exact buys", src, "count of dates with an empty purchases column for myopic_voi and a non-empty one "
              "for optimal_voi")
    sheet.add(f"text.{L}.purchases_differ.days_greedy_buys_exact_stops", int(other_way.sum()), "days",
              f"{T}: of the days on which the purchases of greedy and exact differ, those on which greedy buys and "
              "exact buys nothing", src, "count of dates with a non-empty purchases column for myopic_voi and an empty "
              "one for optimal_voi")
    stop_now = np.array([choose_position(m, v_ + m * m, qp, params)[0]
                         for m, v_, qp in zip(ex["m_prior"], ex["v_prior"], ex["q_prev"])])
    planned_gain = (ex["predicted_value"].to_numpy(dtype=float) - stop_now) * BP
    require(bool((planned_gain > -TOL_BP).all()),
            f"the value of the exact plan is never below the value of stopping at once (lambda = {lam:g}, {n} days)")
    no_purchase = (ex["n_purchases"] == 0).to_numpy()
    require_close(f"on the {int(no_purchase.sum())} days on which exact buys nothing its plan is worth exactly the value "
                  f"of stopping at once (lambda = {lam:g})",
                  planned_gain[no_purchase], np.zeros(int(no_purchase.sum())), other="zero")
    sheet.add(f"text.{L}.purchases_differ.max_predicted_gain_of_exact_bp",
              float(planned_gain[purchases_differ].max()) if purchases_differ.any() else 0.0, "bp",
              f"{T}: largest gain over stopping at once that the exact plan predicted on a day on which the purchases "
              "of greedy and exact differ (0 if there is no such day)", src,
              "max over those dates of (predicted_value of optimal_voi minus the value of stopping at once), x 1e4; the "
              "value of stopping at once is src.utility.choose_position at m_prior, v_prior + m_prior^2 and q_prev")

    # exact minus always long
    long_ = vs_always_long(full, lam, seed).iloc[0]
    pub = pd.read_csv(TABLES / "reference_rows_vs_always_long.csv")
    pub = pub[pub["lam"] == lam].iloc[0]
    got = [long_["mean_diff_bp"], long_["ci_lo_bp"], long_["ci_hi_bp"]]
    require_close(f"same as the saved reference_rows_vs_always_long.csv (written by the same code), lambda = {lam:g}",
                  got, pub[["mean_diff_bp", "ci_lo_bp", "ci_hi_bp"]].to_numpy(dtype=float), other="saved")
    vs_long = (net["optimal_voi"] - net["always_long"]) * BP
    ends = _percentile_ends(resampled_sums(vs_long, BLOCK, N_BOOT, seed) / n)
    require_close(f"exact minus always long (lambda = {lam:g}) recomputed a second way (plain arithmetic, second "
                  "bootstrap implementation)", [vs_long.mean(), ends[0, 0], ends[1, 0]], got, other="first implementation")
    k = f"text.{L}.exact_minus_always_long"
    series = "net_utility of optimal_voi minus the net utility of holding long on every day (see tab1 always_long)"
    sheet.add(f"{k}.diff_bp", got[0], "bp/day", f"{T}: mean of exact minus always long net utility", src,
              f"mean over the {n} test days of {series}, x 1e4")
    sheet.add(f"{k}.ci_lo_bp", got[1], "bp/day", f"{T}: lower end of the {LEVEL}% interval of exact minus always long",
              src, f"{PCT_LO}th percentile of the {BOOT} of that daily difference")
    sheet.add(f"{k}.ci_hi_bp", got[2], "bp/day", f"{T}: upper end of the {LEVEL}% interval of exact minus always long",
              src, f"{PCT_HI}th percentile of the {BOOT} of that daily difference")

    # robustness counts: how many of the block-length x seed intervals exclude zero (recomputed here, every run)
    sens_file = "results/tables/bootstrap_sensitivity.csv"
    sens = pd.read_csv(TABLES / Path(sens_file).name)
    sens = sens[sens["lam"] == lam]
    require(set(sens["comparison"]) == {f"{p} - free_only" for p in COMPARISONS},
            f"{Path(sens_file).name} (lambda = {lam:g}) holds the comparisons {[f'{p} - free_only' for p in COMPARISONS]}")
    sweep = mean_sweep({p: (net[p] - nb_net) * BP for p in COMPARISONS}, seed)
    for p, name in COMPARISONS.items():
        what = f"{T}, {name.replace('_', ' ')} minus never buy"
        check_saved_sweep(Path(sens_file).name, f"{p} - free_only (lambda = {lam:g})",
                          sens[sens["comparison"] == f"{p} - free_only"], sweep[p], seed, "mean_diff_bp")
        k = f"text.{L}.robustness.{name}_minus_never_buy"
        how = (f"of the bootstrap intervals of that daily difference over {SWEEP}; recomputed in this run from the log "
               f"with experiments.report_tables.mean_sweep and equal to the rows of {sens_file}")
        sheet.add(f"{k}.intervals_excluding_zero", sum(sweep[p][b]["n_excluding_zero"] for b in BLOCKS), "count",
                  f"{what}: bootstrap intervals that exclude zero", f"{src}; {sens_file}", f"number that exclude zero {how}")
        sheet.add(f"{k}.intervals_total", len(BLOCKS) * len(SEEDS), "count", f"{what}: bootstrap intervals computed",
                  f"{src}; {sens_file}", f"number {how}")

    # position threshold implied by the fitted belief
    v = log["v_prior"].unique()
    require(len(v) == 1, f"the belief variance before purchases (v_prior) is the same on every row of {tag}")
    thr = long_entry_threshold(float(v[0]), params)
    flat = nb[nb["q_prev"] == 0]
    require(bool(((flat["m_prior"] > thr) == (flat["q"] == 1)).all()),
            f"never buy, starting flat, goes long exactly when its belief mean is above {thr * BP:.4f} bp "
            f"({len(flat)} days, lambda = {lam:g})")
    sheet.add(f"text.{L}.long_entry_threshold_bp", thr * BP, "bp",
              f"{T}: belief mean of r above which an agent that is flat goes long (fitted belief, before purchases; "
              "after purchases the variance is slightly smaller and the threshold moves in the fourth significant "
              "digit: quote two decimals at lambda = 1 and one decimal at lambda = 5)", src,
              "root m of expected_utility(1, m, v + m^2, q_prev = 0) = expected_utility(0, m, v + m^2, q_prev = 0) "
              "from src/utility.py, i.e. m - lam (v + m^2) - tau = 0, with v = v_prior of the log (one value on all "
              "rows) and lam, tau of the manifest; x 1e4. Checked against the log: never buy, starting flat, goes "
              "long exactly on the days with m_prior above it")
    keep = long_keep_threshold(float(v[0]), params)
    was_long = nb[nb["q_prev"] == 1]
    require(bool(((was_long["m_prior"] > keep) == (was_long["q"] == 1)).all()),
            f"never buy, starting long, stays long exactly when its belief mean is above {keep * BP:.4f} bp "
            f"({len(was_long)} days, lambda = {lam:g})")
    sheet.add(f"text.{L}.long_keep_threshold_bp", keep * BP, "bp",
              f"{T}: belief mean of r above which an agent that is already long stays long (fitted belief, before "
              "purchases; after a purchase it moves in the second decimal at lambda = 5, so quote one decimal there or "
              "say 'before purchases'). Between this threshold and the entry threshold an agent that was long or flat "
              "yesterday keeps that position; one that was short goes flat", src,
              "root m of expected_utility(1, m, v + m^2, q_prev = 1) = expected_utility(0, m, v + m^2, q_prev = 1) "
              "from src/utility.py, i.e. m - lam (v + m^2) + tau = 0, with v = v_prior of the log and lam, tau of the "
              "manifest; x 1e4. Checked against the log: never buy, starting long, stays long exactly on the days "
              "with m_prior above it")
    for name, rows_p in w.items():
        require(bool((rows_p["date"].to_numpy() == nb["date"].to_numpy()).all())
                and bool((rows_p["m_prior"].to_numpy() == nb["m_prior"].to_numpy()).all()),
                f"the belief mean before purchases of {name} is that of never buy on every day (lambda = {lam:g})")
    between = ((nb["m_prior"] > keep) & (nb["m_prior"] < thr)).to_numpy()
    sheet.add(f"text.{L}.never_buy.days_mean_between_thresholds_pct", 100.0 * float(between.mean()), "%",
              f"{T}: share of test days on which the belief mean before purchases lies between the keep-long threshold "
              "and the entry threshold (the belief before purchases is the same for every policy)", src,
              f"100 x share of the {n} rows of policy free_only with long_keep_threshold < m_prior < "
              "long_entry_threshold")
    if "text.belief_sd_before_purchases_bp" not in sheet:
        sheet.add("text.belief_sd_before_purchases_bp", float(np.sqrt(v[0])) * BP, "bp",
                  "standard deviation of r under the fitted belief once y0 is seen (the same on every day)", src,
                  "sqrt(v_prior) x 1e4; v_prior takes one value on all rows of the log")


# ---------------------------------------------------------------------- Table 2
def gain_numbers(sheet: Sheet, tag: str, log: pd.DataFrame, params: UtilityParams, seed: int) -> None:
    lam, L = params.lam, _lam_key(params.lam)
    cf_file = f"results/tables/exp2_counterfactuals_lam{lam:g}.csv.gz"
    sens_file = "results/tables/predicted_vs_realized_sensitivity.csv"
    cf = pd.read_csv(TABLES / Path(cf_file).name, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    w = _by_policy(log)
    nb, ex = w["free_only"], w["optimal_voi"]
    require(not cf[["pred_full_opt", "real_full_opt"]].isna().any().any() and not cf["date"].duplicated().any()
            and len(cf) == len(nb) and bool((cf["date"] == nb["date"]).all()),
            f"exp2 counterfactuals (lambda = {lam:g}) cover the {len(nb)} test days once each, no missing values")
    require(bool((cf["q_prev"] == nb["q_prev"]).all()),
            f"exp2 counterfactuals (lambda = {lam:g}) start every day from the previous position of never buy")
    pred, real = cf["pred_full_opt"].to_numpy() * BP, cf["real_full_opt"].to_numpy() * BP
    ci_real = mean_ci(real, block=BLOCK, n_boot=N_BOOT, seed=seed)
    ci_gap = mean_ci(real - pred, block=BLOCK, n_boot=N_BOOT, seed=seed)
    same_start = (ex["q_prev"] == nb["q_prev"]).to_numpy()
    own_path = (ex["net_utility"] - nb["net_utility"]).to_numpy() * BP
    require_close(f"on the {int(same_start.sum())} days on which exact, on its own path, starts from the position never "
                  f"buy starts from, the realized gain of Table 2 is the daily difference of Table 1 (lambda = {lam:g})",
                  real[same_start], own_path[same_start], other="Table 1 daily difference")

    pub = pd.read_csv(TABLES / "exp2_voi_calibration.csv")
    pub = pub[(pub["arm"] == "full_optimal_policy(net)") & (pub["lam"] == lam)].iloc[0]
    require_close(f"exp2_voi_calibration.csv (lambda = {lam:g}), predicted and realized gain with its interval",
                  [pred.mean(), ci_real["estimate"], ci_real["lo"], ci_real["hi"]],
                  pub[["pred_mean_bp", "real_mean_bp", "real_ci_lo_bp", "real_ci_hi_bp"]].to_numpy(dtype=float))
    quantities = {"realized gain": (real, ci_real), "realized - predicted gain": (real - pred, ci_gap)}
    sens = pd.read_csv(TABLES / Path(sens_file).name)
    sens = sens[sens["lam"] == lam]
    require(set(sens["quantity"]) == set(quantities),
            f"{Path(sens_file).name} (lambda = {lam:g}) holds the quantities {list(quantities)}")
    sweep = mean_sweep({name: series for name, (series, _) in quantities.items()}, seed)
    for name, (_, ci) in quantities.items():
        check_saved_sweep(Path(sens_file).name, f"'{name}' (lambda = {lam:g})", sens[sens["quantity"] == name],
                          sweep[name], seed, "mean_bp")
        require_close(f"'{name}' at block {BLOCK} and the run seed (lambda = {lam:g}): the second bootstrap "
                      "implementation against src.evaluation.mean_ci",
                      [sweep[name][BLOCK][k] for k in ("mean", "lo", "hi")], [ci["estimate"], ci["lo"], ci["hi"]],
                      other="first implementation")

    k, who, n = f"tab2.{L}", f"Table 2, lambda = {lam:g}", len(cf)
    same = "both arms start the day from the previous position of never buy"
    other_table = (f"This is not Table 1's difference from never buy, where exact follows its own position path: the two "
                   f"daily values are equal on the {int(same_start.sum())} days with the same start (checked) and differ "
                   f"on the other {int((~same_start).sum())}")
    sheet.add(f"{k}.predicted_gain_bp", pred.mean(), "bp/day",
              f"{who}: gain from buying that the fitted model predicted for the exact policy over not buying", cf_file,
              f"mean over the {n} test days of pred_full_opt x 1e4 (value of the exact plan minus the value of "
              f"stopping at once, under the agent's belief, net of prices; {same})")
    sheet.add(f"{k}.realized_gain_bp", ci_real["estimate"], "bp/day",
              f"{who}: gain from buying that the exact policy realized over not buying", cf_file,
              f"mean over the {n} test days of real_full_opt x 1e4 (realized utility of the exact policy minus prices "
              f"paid, minus the realized utility of not buying; {same}). {other_table}")
    for end, pct in (("lo", PCT_LO), ("hi", PCT_HI)):
        side = "lower" if end == "lo" else "upper"
        sheet.add(f"{k}.realized_gain_ci_{end}_bp", ci_real[end], "bp/day",
                  f"{who}: {side} end of the {LEVEL}% interval of the realized gain (the table prints {DEC_CI} decimal)",
                  cf_file, f"{pct}th percentile of the {BOOT} of real_full_opt x 1e4")
    sheet.add(f"{k}.realized_minus_predicted_bp", ci_gap["estimate"], "bp/day",
              f"{who}: realized minus predicted gain from buying", cf_file,
              f"mean over the {n} test days of (real_full_opt - pred_full_opt) x 1e4")
    for end, pct in (("lo", PCT_LO), ("hi", PCT_HI)):
        side = "lower" if end == "lo" else "upper"
        sheet.add(f"{k}.realized_minus_predicted_ci_{end}_bp", ci_gap[end], "bp/day",
                  f"{who}: {side} end of the {LEVEL}% interval of realized minus predicted (the table prints {DEC_CI} "
                  "decimal)", cf_file, f"{pct}th percentile of the {BOOT} of (real_full_opt - pred_full_opt) x 1e4")
    sheet.add(f"{k}.days_same_start_as_table1", int(same_start.sum()), "days",
              f"{who}: test days on which exact and never buy start from the same position in the Experiment 1 log (on "
              "these days the daily realized gain equals Table 1's daily exact minus never buy)", cf_file,
              "count of dates with q_prev of optimal_voi = q_prev of free_only in the Experiment 1 log; on these "
              "dates real_full_opt equals net_utility of optimal_voi minus net_utility of free_only (checked)")

    # where the realized gain of Table 2 comes from: days with a different position, and the prices paid
    dec = _manifest(tag)["config"]["decision"]
    arm = same_start_arm(cf, params, dec["cost_A"], dec["cost_B"])
    q0 = cf["q0"].to_numpy(dtype=float)
    moved = arm["q"] != q0
    require(bool((q0 == nb["q"].to_numpy(dtype=float)).all()),
            f"same-start comparison (lambda = {lam:g}): the no-purchase position q0 of the exp2 file is the position "
            "never buy took in the Experiment 1 log on every day")
    require_close(f"same-start comparison (lambda = {lam:g}): realized gain = gain before prices on the days with a "
                  "different position - prices paid, summed over all days",
                  (arm["before_prices"][moved].sum() - arm["paid"].sum()) * BP, real.sum(), other="sum of real_full_opt")
    kk, T2 = f"text.{L}.same_start", f"lambda = {lam:g}, same-start comparison of Table 2"
    rebuilt = ("the position of the exact arm is rebuilt by experiments.report_tables.same_start_arm from buys_opt, q0, "
               "q_A, q_B, q_AB and checked on every day against real_full_opt")
    sheet.add(f"{kk}.realized_gain_sum_bp", real.sum(), "bp",
              f"{T2}: realized gain summed over the {n} test days (the mean of Table 2 times the number of days)",
              cf_file, "sum over dates of real_full_opt x 1e4")
    sheet.add(f"{kk}.positions_differ.days", int(moved.sum()), "days",
              f"{T2}: test days on which the exact arm ends in a position other than the one never buy takes", cf_file,
              f"count of dates with a position different from q0; {rebuilt}")
    sheet.add(f"{kk}.positions_differ.before_prices_sum_bp", arm["before_prices"][moved].sum() * BP, "bp",
              f"{T2}: realized gain before prices, summed over the days with a different position (utility of the "
              "position the exact arm took, trading cost included, minus that of never buy's position; on all other "
              "days this part is exactly zero)", cf_file,
              f"sum over those dates of u(q) - u(q0), u(q) = q r - lam q^2 r^2 - tau |q - q_prev|, x 1e4; {rebuilt}")
    sheet.add(f"{kk}.prices_paid_sum_bp", -arm["paid"].sum() * BP, "bp",
              f"{T2}: prices the exact arm paid for forecasts over the {n} test days, as a negative number. The realized "
              "gain summed over all days is the before-prices sum plus this number (checked)", cf_file,
              f"minus the sum over dates of the prices of the forecasts bought, x 1e4; {rebuilt}")
    sheet.add(f"{kk}.exact.days_long_pct", 100.0 * float((arm["q"] == 1).mean()), "%",
              f"{T2}: share of test days on which the exact arm ends long", cf_file,
              f"100 x share of the {n} dates with position 1; {rebuilt}")
    sheet.add(f"{kk}.never_buy.days_long_pct", 100.0 * float((q0 == 1).mean()), "%",
              f"{T2}: share of test days on which never buy is long", cf_file, f"100 x share of the {n} dates with q0 = 1")

    def how(quantity: str) -> str:
        return (f"of the bootstrap intervals of the daily {quantity} over {SWEEP}; recomputed in this run from "
                f"{cf_file} with experiments.report_tables.mean_sweep and equal to the rows of {sens_file}")

    src = f"{cf_file}; {sens_file}"
    gap, total = sweep["realized - predicted gain"], len(BLOCKS) * len(SEEDS)
    sheet.add(f"{k}.intervals_excluding_zero", sum(gap[b]["n_excluding_zero"] for b in BLOCKS), "count",
              f"{who}: bootstrap intervals of realized minus predicted that exclude zero", src,
              f"number that exclude zero {how('realized minus predicted gain')}")
    sheet.add(f"{k}.intervals_total", total, "count",
              f"{who}: bootstrap intervals of realized minus predicted computed", src,
              f"number {how('realized minus predicted gain')}")
    sheet.add(f"{k}.sweep_block_lengths", len(BLOCKS), "count", f"{who}: block lengths in the sweep (table note)",
              "experiments/reference_rows.py", "number of block lengths in BLOCKS")
    sheet.add(f"{k}.sweep_seeds", len(SEEDS), "count", f"{who}: seeds per block length in the sweep (table note)",
              "experiments/reference_rows.py", "number of seeds in SEEDS")
    kk, realized = f"text.{L}.robustness.realized_gain", sweep["realized gain"]
    sheet.add(f"{kk}.intervals_excluding_zero", sum(realized[b]["n_excluding_zero"] for b in BLOCKS), "count",
              f"lambda = {lam:g}: bootstrap intervals of the realized gain that exclude zero", src,
              f"number that exclude zero {how('realized gain')}")
    sheet.add(f"{kk}.intervals_total", total, "count",
              f"lambda = {lam:g}: bootstrap intervals of the realized gain computed", src, f"number {how('realized gain')}")


# ---------------------------------------------------------------------- Table 3
def _correlation_inputs(d: pd.DataFrame) -> dict:
    """name -> (arrays, statistic, number of variables held fixed) for the three correlations of Table 3."""
    r, y0, a, b = (d[c].to_numpy(dtype=float) for c in BELIEF_COLS)
    return {"corr_y0_r": ([y0, r], correlation, 0), "pcorr_A": ([a, r, y0], partial_correlation, 1),
            "pcorr_B": ([b, r, y0], partial_correlation, 1)}


def correlation_stats(d: pd.DataFrame, seed: int, block: int = BLOCK) -> dict[str, float]:
    """The three correlations of Table 3 on one period, each with its block-bootstrap standard error and interval
    (src.evaluation.block_bootstrap) and its independent-days standard error."""
    out = {}
    for name, (arrays, stat, n_given) in _correlation_inputs(d).items():
        boot = block_bootstrap(arrays, stat, block=block, n_boot=N_BOOT, seed=seed)
        out[name] = boot["estimate"]
        out[f"{name}_se_block"], out[f"{name}_ci_lo_block"], out[f"{name}_ci_hi_block"] = boot["se"], boot["lo"], boot["hi"]
        out[f"{name}_se_iid"] = correlation_se_iid(boot["estimate"], len(d), n_given)
    return out


def period_stats(d: pd.DataFrame, seed: int) -> dict[str, float]:
    """Moments of r and the (partial) correlations of the forecasts with r on one period of the archive."""
    r = d[BELIEF_COLS[0]].to_numpy(dtype=float) * BP
    kw = {"block": BLOCK, "n_boot": N_BOOT, "seed": seed}
    return {"days": len(d), "mean_r_bp": float(r.mean()), "mean_r_se_block_bp": mean_ci(r, **kw)["se"],
            "mean_r_se_iid_bp": mean_se_iid(r), "sd_r_bp": sample_sd(r),
            "sd_r_se_block_bp": block_bootstrap(r, sample_sd, **kw)["se"], "sd_r_se_iid_bp": sd_se_iid(r),
            **correlation_stats(d, seed)}


def period_numbers(sheet: Sheet, seed: int, test_dates: pd.Series, se_kind: str) -> None:
    man = _manifest(TAGS[0])
    data, fit_log, fitted = man["data"], man["belief_fits"], man["first_belief_model"]
    cfg = load_config()
    for tag in TAGS:
        m = _manifest(tag)
        require(m["data"] == data and m["first_belief_model"] == fitted
                and m["config"]["periods"] == cfg["periods"] and m["config"]["belief"] == cfg["belief"],
                f"{tag}_manifest.json: same archive, date split and fitted belief as {TAGS[0]}, and the split and "
                "belief settings of configs/default.toml")
    arch_file = man["config"]["forecast"]["archive_path"]
    path = resolve(arch_file)
    require(hashlib.sha256(path.read_bytes()).hexdigest() == data["sha256"],
            f"{arch_file} is the file the replay read (sha256 recorded in the manifest)")
    arch = load_archive(path)
    cal_end, eval_start = pd.Timestamp(data["calibration_end"]), pd.Timestamp(data["evaluation_start"])
    test = arch[arch["date"] >= eval_start]
    # the rows the belief was fitted on (src.backtest.BeliefSchedule, mode "fixed"): decision date up to
    # calibration_end and the price change known by the first test day
    fit = arch[(arch["date"] <= cal_end) & (arch["return_date"] <= test["date"].iloc[0])]
    require(len(fit_log) == 1 and man["config"]["belief"]["mode"] == "fixed", "the belief was fitted once (mode fixed)")
    require(len(fit) == data["n_calibration_rows"] == int(fit_log[0]["n"])
            and str(fit["date"].iloc[0]) == fit_log[0]["first_row"] and str(fit["date"].iloc[-1]) == fit_log[0]["last_row"],
            f"fit period: {len(fit)} archive rows, {fit['date'].iloc[0].date()} to {fit['date'].iloc[-1].date()}, as in "
            "the manifest's record of the belief fit")
    require(len(test) == data["n_eval"] and bool((test["date"].reset_index(drop=True) == test_dates).all()),
            f"test period: {len(test)} archive rows, {test['date'].iloc[0].date()} to {test['date'].iloc[-1].date()}, "
            "the dates of the replay log")
    r_fit = fit["realized_return"].to_numpy()
    require_close("fitted belief in the manifest: mean and standard deviation of r equal those of the fit-period rows",
                  [r_fit.mean() * BP, r_fit.std(ddof=1) * BP], [fitted["mean"][0] * BP, np.sqrt(fitted["cov"][0][0]) * BP])

    src = f"{arch_file}; results/tables/{TAGS[0]}_manifest.json"
    r_col, y0_col, a_col, b_col = BELIEF_COLS
    r_is = (f"r = {r_col} = AdjClose[t+1] / AdjClose[t] - 1: the change of the dividend-adjusted close, so dividends are "
            "included (src/data_pipeline.py: compute_target; configs/default.toml [data])")
    rows_of = {"fit": f"the {len(fit)} archive rows with date <= {data['calibration_end']} (the rows the belief was "
                      "fitted on)",
               "test": f"the {len(test)} archive rows with date >= {data['evaluation_start']} (the replay days)"}
    block_se = ("standard deviation (ddof 1) over the resamples of a circular block bootstrap that resamples whole "
                f"days (block {BLOCK} days, {N_BOOT} resamples, seed = run seed; src.evaluation.block_bootstrap)")
    iid_se = {"corr": "textbook formula sqrt((1 - rho^2) / (n - 2 - k)), k = number of variables held fixed; it assumes "
                      "independent days with constant variance",
              "mean": "sd (ddof 1) / sqrt(n); it assumes independent days",
              "sd": "sqrt((m4 - m2^2) / (4 n m2)) with m2, m4 the second and fourth central sample moments; it assumes "
                    "independent days, not a normal distribution"}
    printed = {kind: " (the one printed in Table 3)" if kind == se_kind else " (not printed in the table)"
               for kind in ("block", "iid")}
    stats = {"corr_y0_r": (0, "correlation of the free forecast y0 with r", f"Pearson correlation of {y0_col} and {r_col}"),
             "pcorr_A": (1, "partial correlation of forecast A with r given y0",
                         f"sample partial correlation of {a_col} and {r_col} given {y0_col}, (r_Ar - r_A0 r_r0) / "
                         "sqrt((1 - r_A0^2)(1 - r_r0^2)) from Pearson correlations"),
             "pcorr_B": (1, "partial correlation of forecast B with r given y0",
                         f"sample partial correlation of {b_col} and {r_col} given {y0_col}, (r_Br - r_B0 r_r0) / "
                         "sqrt((1 - r_B0^2)(1 - r_r0^2)) from Pearson correlations")}
    for per, d in (("fit", fit), ("test", test)):
        s, k, who, rows = period_stats(d, seed), f"tab3.{per}", f"Table 3, {per} period", rows_of[per]
        sheet.add(f"{k}.first_date", str(d["date"].iloc[0].date()), "date", f"{who}: first decision day", src,
                  f"first date of {rows}")
        sheet.add(f"{k}.last_date", str(d["date"].iloc[-1].date()), "date", f"{who}: last decision day", src,
                  f"last date of {rows}")
        sheet.add(f"{k}.days", s["days"], "days", f"{who}: number of days", src, f"number of rows: {rows}")
        for name, label, how, kind in (("mean_r", "mean of the next-day price change r", "mean", "mean"),
                                       ("sd_r", "standard deviation of the next-day price change r",
                                        "standard deviation (ddof 1)", "sd")):
            sheet.add(f"{k}.{name}_bp", s[f"{name}_bp"], "bp", f"{who}: {label} (change of the dividend-adjusted close)",
                      src, f"{how} of {r_col} x 1e4 over {rows}. {r_is}")
            sheet.add(f"{k}.{name}_se_block_bp", s[f"{name}_se_block_bp"], "bp",
                      f"{who}: block-bootstrap standard error of the {label}{printed['block']}", src,
                      f"{block_se} of the {how} of {r_col} x 1e4 over {rows}")
            sheet.add(f"{k}.{name}_se_iid_bp", s[f"{name}_se_iid_bp"], "bp",
                      f"{who}: independent-days standard error of the {label}{printed['iid']}", src,
                      f"{iid_se[kind]}; n = {s['days']}")
        for name, (n_given, label, how) in stats.items():
            sheet.add(f"{k}.{name}", s[name], "correlation", f"{who}: {label}", src, f"{how}, over {rows}")
            sheet.add(f"{k}.{name}_se_block", s[f"{name}_se_block"], "correlation",
                      f"{who}: block-bootstrap standard error of the {label}{printed['block']}", src,
                      f"{block_se} of that statistic")
            sheet.add(f"{k}.{name}_se_iid", s[f"{name}_se_iid"], "correlation",
                      f"{who}: independent-days standard error of the {label}{printed['iid']}", src,
                      f"{iid_se['corr']}; n = {s['days']}, k = {n_given}")
            for end, pct in (("lo", PCT_LO), ("hi", PCT_HI)):
                sheet.add(f"{k}.{name}_ci_{end}_block", s[f"{name}_ci_{end}_block"], "correlation",
                          f"{who}: {'lower' if end == 'lo' else 'upper'} end of the {LEVEL}% block-bootstrap interval "
                          f"of the {label} (not printed in the table)", src,
                          f"{pct}th percentile over the resamples of the same block bootstrap as the standard error")

        # the same block-length x seed sweep as for Tables 1 and 2: does a correlation differ from zero at every block?
        sweep = correlation_sweep(d, seed)
        first = {block: s if block == BLOCK else correlation_stats(d, seed, block) for block in BLOCKS}
        require_close(f"{per} period: standard error and interval of the three correlations at the run seed and each "
                      f"block length {list(BLOCKS)}, second bootstrap implementation against "
                      "src.evaluation.block_bootstrap",
                      [[sweep[name][b][e] for e in ("se", "lo", "hi")] for name in CORRELATIONS for b in BLOCKS],
                      [[first[b][f"{name}_{e}_block"] for e in ("se", "ci_lo", "ci_hi")] for name in CORRELATIONS
                       for b in BLOCKS], other="first implementation")
        for name, (_, label, _) in stats.items():
            kk = f"{k}.{name}_sweep"
            how = (f"circular block bootstrap of that statistic (whole days resampled, {N_BOOT} resamples; "
                   "experiments.report_tables.correlation_sweep, equal at the run seed to "
                   "src.evaluation.block_bootstrap: checked)")
            for b in BLOCKS:
                e = sweep[name][b]
                at = f"with blocks of {b} days"
                sheet.add(f"{kk}.block{b}.se", e["se"], "correlation",
                          f"{who}: block-bootstrap standard error of the {label} {at} (run seed)", src, how)
                for end, word in (("lo", "lower"), ("hi", "upper")):
                    sheet.add(f"{kk}.block{b}.ci_{end}", e[end], "correlation",
                              f"{who}: {word} end of the {LEVEL}% interval of the {label} {at} (run seed)", src, how)
                sheet.add(f"{kk}.block{b}.intervals_excluding_zero", e["n_excluding_zero"], "count",
                          f"{who}: of the {len(SEEDS)} intervals of the {label} {at} (seeds {SEED_LABEL}), those that "
                          "exclude zero", src, how)
            sheet.add(f"{kk}.intervals_excluding_zero", sum(sweep[name][b]["n_excluding_zero"] for b in BLOCKS), "count",
                      f"{who}: bootstrap intervals of the {label} that exclude zero, over {SWEEP}. A count that is "
                      f"neither 0 nor {len(BLOCKS) * len(SEEDS)} means the conclusion depends on the block length or "
                      "the seed", src, how)
            sheet.add(f"{kk}.intervals_total", len(BLOCKS) * len(SEEDS), "count",
                      f"{who}: bootstrap intervals of the {label} computed in the sweep", src,
                      "number of block lengths x number of seeds")

    sheet.alias("text.fit_days", "tab3.fit.days", "number of days the belief was fitted on")
    sheet.alias("text.test_days", "tab3.test.days", "number of test days")
    sheet.add("text.fitted_prior_mean_r_bp", fitted["mean"][0] * BP, "bp",
              "mean of r under the fitted belief before any forecast is seen", f"results/tables/{TAGS[0]}_manifest.json",
              "first_belief_model.mean[0] x 1e4 (order r, y0, A, B); equals the fit-period mean of r (checked)")


# ---------------------------------------------------------------------- price sweep (Experiment 3)
def price_sweep_numbers(sheet: Sheet, lam: float, test_dates: pd.Series) -> None:
    L = _lam_key(lam)
    pub = pd.read_csv(TABLES / "exp3_cost_sensitivity.csv")
    pub = pub[(pub["policy"] == "optimal_voi") & (pub["lam"] == lam)].set_index("tag")
    tags = sorted((p.name[:-len("_log.csv.gz")] for p in LOGS.glob(f"exp3_{L}_c*_log.csv.gz")),
                  key=lambda t: float(t.split("_c")[1]))
    require(set(tags) == set(pub.index), f"the exp3 logs for lambda = {lam:g} are the {len(pub)} runs of "
            "exp3_cost_sensitivity.csv")
    want_dates = pd.to_datetime(test_dates).reset_index(drop=True)
    same_position = []  # per price: do greedy and exact hold the same position on every day?
    for tag in tags:
        dec = _manifest(tag)["config"]["decision"]
        price = f"{dec['cost_A'] * BP:g}"
        require(dec["cost_A"] == dec["cost_B"] and dec["lam"] == lam and price == tag.split("_c")[1],
                f"{tag}: each forecast costs {price} bp, lambda = {lam:g} (manifest)")
        log = pd.read_csv(LOGS / f"{tag}_log.csv.gz", usecols=["date", "policy", "n_purchases", "net_utility", "q"],
                          parse_dates=["date"])
        ex = log[log["policy"] == "optimal_voi"].sort_values("date").reset_index(drop=True)
        gr = log[log["policy"] == "myopic_voi"].sort_values("date").reset_index(drop=True)
        require(len(gr) == len(ex) and bool((gr["date"] == ex["date"]).all()),
                f"{tag}: greedy and exact have rows on the same days")
        same_position.append(int((gr["q"] != ex["q"]).sum()) == 0)
        row = pub.loc[tag]
        require(len(ex) == len(want_dates) and bool((ex["date"] == want_dates).all()) and int(row["n_dates"]) == len(ex),
                f"{tag}: the exact policy has one row on each of the {len(want_dates)} test days of Experiment 1, and "
                "exp3_cost_sensitivity.csv counts the same number of days")
        got = [100.0 * float((ex["n_purchases"] > 0).mean()), 100.0 * float((ex["n_purchases"] == 2).mean()),
               float(ex["net_utility"].mean()) * BP]
        require_close(f"exp3_cost_sensitivity.csv, exact policy in {tag}", got,
                      [100.0 * row["freq_buy_any"], 100.0 * row["freq_buy_both"], row["mean_net_bp"]])
        k = f"text.price_sweep.{L}.price{price}bp.exact"
        who = f"lambda = {lam:g}, exact policy, each forecast costs {price} bp"
        src, n = f"results/logs/{tag}_log.csv.gz; results/tables/{tag}_manifest.json", len(ex)
        sheet.add(f"{k}.days_with_purchase_pct", got[0], "%", f"{who}: share of test days with at least one purchase",
                  src, f"100 x share of the {n} rows of policy optimal_voi with n_purchases > 0")
        sheet.add(f"{k}.days_both_purchased_pct", got[1], "%", f"{who}: share of test days with both forecasts bought",
                  src, f"100 x share of the {n} rows of policy optimal_voi with n_purchases = 2")
        sheet.add(f"{k}.mean_net_bp", got[2], "bp/day", f"{who}: mean net utility", src,
                  f"mean over the {n} test days of net_utility of policy optimal_voi, x 1e4")
    src = f"results/logs/exp3_{L}_c*_log.csv.gz"
    sheet.add(f"text.price_sweep.{L}.prices", len(tags), "count",
              f"lambda = {lam:g}: prices in the price sweep (one run each; the same price for both forecasts)", src,
              "number of exp3 logs for this lambda")
    sheet.add(f"text.price_sweep.{L}.prices_with_same_positions_greedy_exact", int(sum(same_position)), "count",
              f"lambda = {lam:g}: prices in the price sweep at which greedy and exact hold the same position on every "
              "test day", src, "number of exp3 logs in which q of myopic_voi = q of optimal_voi on every date")
    default = f"text.price_sweep.{L}.price{sheet[f'setting.{L}.price_A_bp']:g}bp.exact.mean_net_bp"
    require(default in sheet and abs(sheet[default] - sheet[f"tab1.{L}.exact.mean_net_bp"]) < TOL_BP,
            f"the default-price run of the price sweep repeats the Experiment 1 run (exact policy, lambda = {lam:g})")


# ---------------------------------------------------------------------- one traced day
def traced_day_numbers(sheet: Sheet, tag: str, log: pd.DataFrame, params: UtilityParams, day: str) -> None:
    src, t = f"results/logs/{tag}_log.csv.gz", pd.Timestamp(day)
    model = fitted_model(tag)
    for p in ("optimal_voi", "free_only"):
        row = log[(log["date"] == t) & (log["policy"] == p)]
        require(len(row) == 1, f"the {tag} log has one row for {p} on {day}")
        row = row.iloc[0]
        k = f"text.traced_day.{KEY_NAME[p]}"
        who = f"{day}, lambda = {params.lam:g}, {PAPER_NAME[p]}"
        at = f"row with date = {day} and policy = {p}"
        bought = "" if pd.isna(row["purchases"]) else str(row["purchases"])
        sheet.add(f"{k}.previous_position", POSITION[int(row["q_prev"])], "position",
                  f"{who}: position held from the day before", src, f"q_prev = {int(row['q_prev'])} in the {at}")
        sheet.add(f"{k}.belief_mean_before_bp", row["m_prior"] * BP, "bp", f"{who}: belief mean of r before any purchase",
                  src, f"m_prior x 1e4 in the {at}")
        sheet.add(f"{k}.purchases", bought.replace(">", " then ") or "none", "text", f"{who}: forecasts bought, in order",
                  src, f"purchases = '{bought}' in the {at}")
        seen = [(j, float(row[f"revealed_{j}"])) for j in bought.split(">") if j]
        chain = belief_chain(model, float(row["y0"]), seen)
        require_close(f"{p} on {day}: Gaussian conditioning of the fitted belief of the manifest on the logged "
                      "forecasts gives the logged belief mean and standard deviation before and after the purchases",
                      [chain[0].mean * BP, np.sqrt(chain[0].var) * BP, chain[-1].mean * BP, np.sqrt(chain[-1].var) * BP],
                      [row["m_prior"] * BP, np.sqrt(row["v_prior"]) * BP, row["m_post"] * BP, np.sqrt(row["v_post"]) * BP],
                      other="logged")
        for step in range(1, len(seen)):  # beliefs between two purchases: not in the log
            names = " and ".join(j for j, _ in seen[:step])
            kk = f"{k}.after_{names.replace(' and ', '_and_')}"
            how = (f"mean of r given y0 and {names} under the joint Gaussian first_belief_model of "
                   f"results/tables/{tag}_manifest.json (src.belief_model), with y0 and revealed_* of the {at}; the "
                   "same routine reproduces the logged m_prior and m_post (checked)")
            sheet.add(f"{kk}.belief_mean_bp", chain[step].mean * BP, "bp",
                      f"{who}: belief mean of r after seeing {names} and before deciding on the next forecast",
                      f"{src}; results/tables/{tag}_manifest.json", how + ", x 1e4")
            sheet.add(f"{kk}.position_if_it_stopped", POSITION[choose_position(*chain[step].return_moments(),
                                                                                int(row["q_prev"]), params)[1]], "position",
                      f"{who}: the position that would be best if it stopped after seeing {names} (it went on to buy)",
                      f"{src}; results/tables/{tag}_manifest.json",
                      "src.utility.choose_position at that belief (mean and variance) and the logged q_prev")
        sheet.add(f"{k}.belief_mean_after_bp", row["m_post"] * BP, "bp", f"{who}: belief mean of r after its purchases",
                  src, f"m_post x 1e4 in the {at}")
        sheet.add(f"{k}.position", POSITION[int(row["q"])], "position", f"{who}: position chosen", src,
                  f"q = {int(row['q'])} in the {at}")
        sheet.add(f"{k}.next_day_price_change_bp", row["realized_return"] * BP, "bp", f"{who}: next-day price change r",
                  src, f"realized_return x 1e4 in the {at}")
        sheet.add(f"{k}.trading_cost_bp", row["transaction_cost"] * BP, "bp", f"{who}: trading cost paid", src,
                  f"transaction_cost x 1e4 in the {at}")
        sheet.add(f"{k}.prices_paid_bp", row["acquisition_cost"] * BP, "bp", f"{who}: prices paid for forecasts", src,
                  f"acquisition_cost x 1e4 in the {at}")
        sheet.add(f"{k}.net_utility_bp", row["net_utility"] * BP, "bp", f"{who}: net utility", src,
                  f"net_utility x 1e4 in the {at}")
    ex = _by_policy(log)["optimal_voi"]
    pattern = ex.loc[ex["date"] == t, "purchases"].fillna("").iloc[0]
    sheet.add("text.traced_day.days_with_the_same_purchases", int((ex["purchases"].fillna("") == pattern).sum()), "days",
              f"{day}, lambda = {params.lam:g}: test days on which exact buys what it buys on the traced day "
              f"({sheet['text.traced_day.exact.purchases']}), of {len(ex)}; it says how typical the traced day is", src,
              f"count of rows of policy optimal_voi whose purchases column is {pattern!r}, the entry of the traced day")


# ---------------------------------------------------------------------- LaTeX
def _note(n_cols: int, text: str) -> str:
    return rf"\multicolumn{{{n_cols}}}{{@{{}}l}}{{\footnotesize {text}}} \\"


def tab1_tex(sheet: Sheet, lams, notes: bool = True) -> str:
    words = lambda_words(lams) if notes else {}
    out = [r"\begin{tabular}{@{}lrrrrr@{}}", GENERATED, r"\toprule",
           r" & Mean net utility & \multicolumn{2}{c}{Difference from never buy} "
           r"& \multicolumn{2}{c@{}}{Share of days (\%)} \\",
           r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
           rf"Policy & (bp/day) & (bp/day) & ${LEVEL}\%$ interval & with a purchase & long \\",
           r"\midrule"]
    for i, lam in enumerate(lams):
        if i:
            out.append(r"\addlinespace")
        tag = f" ({words[float(lam)]})" if float(lam) in words else ""
        out.append(rf"\multicolumn{{6}}{{@{{}}l}}{{$\lambda = {sheet[f'setting.{_lam_key(lam)}.lambda']:g}${tag}}} \\")
        for p in TAB1_ROWS:
            k = f"tab1.{_lam_key(lam)}.{KEY_NAME[p]}"
            if p == "free_only":
                diff, ci = "---", "---"
            else:
                diff = fmt_num(sheet[f"{k}.diff_bp"], DEC_BP, signed=True)
                ci = fmt_interval(sheet[f"{k}.diff_ci_lo_bp"], sheet[f"{k}.diff_ci_hi_bp"], DEC_CI)
            out.append(rf"\quad {PAPER_NAME[p]} & {fmt_num(sheet[f'{k}.mean_net_bp'], DEC_BP)} & {diff} & {ci} & "
                       rf"{fmt_num(sheet[f'{k}.days_with_purchase_pct'], DEC_PCT)} & "
                       rf"{fmt_num(sheet[f'{k}.days_long_pct'], DEC_PCT)} \\")
    return "\n".join([*out, r"\bottomrule", r"\end{tabular}"]) + "\n"


def tab2_tex(sheet: Sheet, lams, notes: bool = True) -> str:
    out = [r"\begin{tabular}{@{}lrrrrrr@{}}", GENERATED, r"\toprule",
           r" & \multicolumn{5}{c}{Gain of exact over never buy, same starting position (bp/day)} & Intervals \\",
           r"\cmidrule(lr){2-6}",
           rf"$\lambda$ & Predicted & Realized & ${LEVEL}\%$ interval & Realized $-$ predicted & ${LEVEL}\%$ interval "
           r"& excluding $0$ \\",
           r"\midrule"]
    sweeps = set()
    for lam in lams:
        k = f"tab2.{_lam_key(lam)}"
        sweeps.add((sheet[f"{k}.sweep_block_lengths"], sheet[f"{k}.sweep_seeds"]))
        gap_ci = fmt_interval(sheet[f"{k}.realized_minus_predicted_ci_lo_bp"],
                              sheet[f"{k}.realized_minus_predicted_ci_hi_bp"], DEC_CI)
        out.append(
            rf"${sheet[f'setting.{_lam_key(lam)}.lambda']:g}$ & "
            rf"{fmt_num(sheet[f'{k}.predicted_gain_bp'], DEC_BP, signed=True)} & "
            rf"{fmt_num(sheet[f'{k}.realized_gain_bp'], DEC_BP, signed=True)} & "
            rf"{fmt_interval(sheet[f'{k}.realized_gain_ci_lo_bp'], sheet[f'{k}.realized_gain_ci_hi_bp'], DEC_CI)} & "
            rf"{fmt_num(sheet[f'{k}.realized_minus_predicted_bp'], DEC_BP, signed=True)} & {gap_ci} & "
            rf"{fmt_int(sheet[f'{k}.intervals_excluding_zero'])} of {fmt_int(sheet[f'{k}.intervals_total'])} \\")
    if len(sweeps) != 1:
        raise ValueError("the two lambdas were swept over different block lengths or seeds")
    blocks, seeds = sweeps.pop()
    out.append(r"\bottomrule")
    if notes:
        out[-1] += r"\addlinespace[3pt]"
        out += [_note(7, "Same starting position: both start each day from the position never buy held the day before."),
                _note(7, r"Intervals excluding $0$: bootstrap intervals of realized $-$ predicted, "
                         rf"{fmt_int(blocks)} block lengths $\times$ {fmt_int(seeds)} seeds.")]
    return "\n".join([*out, r"\end{tabular}"]) + "\n"


def tab3_tex(sheet: Sheet, se_kind: str, notes: bool = True) -> str:
    periods = ("fit", "test")

    def years(per: str) -> str:
        return f"${sheet[f'tab3.{per}.first_date'][:4]}$--${sheet[f'tab3.{per}.last_date'][:4]}$"

    def row(label: str, key: str, fmt, se_key: str = "", se_decimals: int = DEC_CORR) -> str:
        cells = []
        for per in periods:
            cells.append(fmt(sheet[f"tab3.{per}.{key}"]))
            cells.append(f"({fmt_num(sheet[f'tab3.{per}.{se_key}'], se_decimals)})" if se_key else "")
        return f"{label} & " + " & ".join(cells) + r" \\"

    def corr(x: float) -> str:
        return fmt_num(x, DEC_CORR, signed=True)

    def bp(x: float) -> str:
        return fmt_num(x, DEC_BP)

    note = {"block": f"Standard errors in parentheses: block bootstrap, blocks of {fmt_int(BLOCK)} days.",
            "iid": "Standard errors in parentheses: formula for independent days."}[se_kind]
    out = [r"\begin{tabular}{@{}lr@{\ }lr@{\ }l@{}}", GENERATED, r"\toprule",
           r" & \multicolumn{2}{c}{Fit period} & \multicolumn{2}{c@{}}{Test period} \\",
           rf" & \multicolumn{{2}}{{c}}{{{years('fit')}}} & \multicolumn{{2}}{{c@{{}}}}{{{years('test')}}} \\",
           r"\midrule",
           row("Days", "days", fmt_int),
           row("Mean of next-day price change $r$ (bp)", "mean_r_bp", bp, f"mean_r_se_{se_kind}_bp", DEC_BP),
           row("Standard deviation of $r$ (bp)", "sd_r_bp", bp, f"sd_r_se_{se_kind}_bp", DEC_BP),
           row("Correlation of free forecast $y_0$ with $r$", "corr_y0_r", corr, f"corr_y0_r_se_{se_kind}"),
           row("Partial correlation of forecast A with $r$ given $y_0$", "pcorr_A", corr, f"pcorr_A_se_{se_kind}"),
           row("Partial correlation of forecast B with $r$ given $y_0$", "pcorr_B", corr, f"pcorr_B_se_{se_kind}"),
           r"\bottomrule"]
    if notes:
        out[-1] += r"\addlinespace[3pt]"
        out.append(_note(5, note))
    return "\n".join([*out, r"\end{tabular}"]) + "\n"


# ---------------------------------------------------------------------- optional: the first implementation again
def recompute_sweeps(runs: dict) -> None:
    """Rerun experiments/reference_rows.py's own sweep code on the logs and compare with the saved CSV files.

    The default run already recomputes every sweep with the second implementation (``mean_sweep``); this repeats it
    with the code that wrote the files (about 30 s).
    """
    def compare(name: str, got: pd.DataFrame) -> None:
        pub = pd.read_csv(TABLES / f"{name}.csv")
        num = [c for c in pub.columns if c.endswith("_bp")]
        ok = (len(got) == len(pub) and (got["n_excluding_zero"].to_numpy() == pub["n_excluding_zero"].to_numpy()).all()
              and np.allclose(got[num].to_numpy(dtype=float), pub[num].to_numpy(dtype=float), rtol=0, atol=TOL_BP,
                              equal_nan=True))
        require(bool(ok), f"{name}.csv: all {len(pub)} rows recomputed with experiments/reference_rows.py agree "
                f"(tolerance {TOL_BP:g} bp, counts exactly)")

    compare("bootstrap_sensitivity", pd.concat([sensitivity(log, params.lam, seed) for log, params, seed in runs.values()],
                                               ignore_index=True))
    compare("predicted_vs_realized_sensitivity",
            predicted_vs_realized({params.lam: seed for _, params, seed in runs.values()}))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/tables/report", help="output folder (a relative path starts at the repo root)")
    ap.add_argument("--tab3-se", choices=("block", "iid"), default="block",
                    help="standard error printed in Table 3: block bootstrap (default) or the independent-days formula; "
                         "the numbers sheet always holds both")
    ap.add_argument("--no-notes", action="store_true",
                    help="leave out the note rows under Tables 2 and 3 and the plain words after lambda in Table 1, "
                         "so that these sentences can be written in the captions instead")
    ap.add_argument("--recompute-sweeps", action="store_true",
                    help="also rerun the sweep code of experiments/reference_rows.py (the default run already "
                         "recomputes every sweep with a second implementation)")
    args = ap.parse_args(argv)
    t0 = time.time()
    sheet = Sheet()
    runs = {tag: load(tag) for tag in TAGS}
    seeds = {seed for _, _, seed in runs.values()}
    lams = [params.lam for _, params, _ in runs.values()]
    print("checks (the run stops at the first failure and writes nothing):", flush=True)
    require(len(seeds) == 1, f"one run seed in both manifests: {sorted(seeds)}")
    log1, params1, seed = runs[TAGS[0]]
    test_dates = _by_policy(log1)["free_only"]["date"]
    setting_numbers(sheet, seed)
    for tag, (log, params, _) in runs.items():
        require(_by_policy(log)["free_only"]["date"].equals(test_dates), f"{tag}: the same test days as {TAGS[0]}")
        policy_numbers(sheet, tag, log, params, seed)
        gain_numbers(sheet, tag, log, params, seed)
        price_sweep_numbers(sheet, params.lam, test_dates)
    period_numbers(sheet, seed, test_dates, args.tab3_se)
    traced_day_numbers(sheet, TAGS[0], log1, params1, TRACED_DAY)
    if args.recompute_sweeps:
        recompute_sweeps(runs)

    notes = not args.no_notes
    files = {"tab1_policies.tex": tab1_tex(sheet, lams, notes), "tab2_predicted_realized.tex": tab2_tex(sheet, lams, notes),
             "tab3_fit_vs_test.tex": tab3_tex(sheet, args.tab3_se, notes)}
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text(text)
        print(f"\n=== {name} ===\n{text}", end="")
    sheet.frame().to_csv(out / "numbers_sheet.csv", index=False)
    print(f"\nwrote {len(files)} tables and numbers_sheet.csv ({len(sheet)} rows) to {out}")
    print(f"--- done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
