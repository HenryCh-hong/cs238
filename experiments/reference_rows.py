"""Reference rows for the Exp1 policy table, and bootstrap sensitivity of the paired intervals.

Cheap enough for the laptop: arithmetic on the two saved Exp1 replay logs (no replay, no fitting).

    python -m experiments.reference_rows

Reads  results/logs/exp1_lam{1,5}_log.csv.gz, results/tables/exp1_lam{1,5}_manifest.json,
       results/tables/exp2_counterfactuals_lam{1,5}.csv.gz and results/tables/exp2_voi_calibration.csv.
Writes results/tables/
  reference_rows.csv                 the six logged policies plus always_long / always_flat / always_short:
                                     mean net utility and paired difference vs free_only (bp/date)
  reference_rows_vs_always_long.csv  optimal_voi minus always_long (same bootstrap)
  bootstrap_sensitivity.csv          the paired intervals at each block length: at the run seed, and across 20 other seeds
  predicted_vs_realized_sensitivity.csv
                                     the same block / seed sweep for the Exp2 full-policy numbers: the realized gain
                                     from buying, and realized minus predicted gain per date (both arms start each
                                     date from the free-only policy's previous position)

A constant-position reference holds q on every date, buys nothing and, like the replay
(q_prev0 = 0 in src/backtest.py), starts flat: it pays tau |q - 0| on the first date only.

The published intervals (results/tables/exp1_lam*_paired.csv) come from
src.evaluation.paired_differences with block = 21, n_boot = 2000 and seed = cfg["seed"]
(experiments/run_replay.py: run), i.e. the manifest seed, not the function default seed = 0.
"""
from __future__ import annotations

import json
import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

from src.config import resolve
from src.evaluation import mean_ci, paired_differences
from src.utility import UtilityParams, realized_utility

TABLES = resolve("results/tables")
LOGS = resolve("results/logs")
TAGS = ("exp1_lam1", "exp1_lam5")
CONSTANT = {"always_long": 1, "always_flat": 0, "always_short": -1}
COMPARISONS = ("optimal_voi", "always_buy", "random")  # each minus free_only
BLOCKS = (5, 10, 21, 42, 63)
SEEDS = tuple(range(20))  # bootstrap seeds for the seed sweep at each block length
TOL_BP = 1e-9  # largest accepted deviation from the published paired tables
HEADLINE = (-3.3572, -5.9540, -0.9846)  # optimal_voi - free_only at lam = 1, n = 2984 (exp1_lam1_paired.csv)


def constant_position_utility(r, q: int, params: UtilityParams, q_prev0: int = 0) -> np.ndarray:
    """Per-date net utility of holding q on every date, starting from q_prev0 (no purchases)."""
    r = np.asarray(r, dtype=float)
    u = np.asarray(realized_utility(q, r, q, params), dtype=float)  # q_prev = q: no trade
    u[0] = realized_utility(q, r[0], q_prev0, params)  # first date: trade from q_prev0 into q
    return u


def load(tag: str) -> tuple[pd.DataFrame, UtilityParams, int]:
    """Saved replay log, utility parameters and bootstrap seed (all from the run's manifest)."""
    with open(TABLES / f"{tag}_manifest.json") as f:
        cfg = json.load(f)["config"]
    log = pd.read_csv(LOGS / f"{tag}_log.csv.gz", parse_dates=["date"])
    return log, UtilityParams(lam=float(cfg["decision"]["lam"]), tau=float(cfg["decision"]["tau"])), int(cfg["seed"])


def check_headline(log: pd.DataFrame, seed: int) -> bool:
    """Reproduce the published optimal_voi - free_only interval (lam = 1) from the saved log."""
    two = log[log["policy"].isin(["optimal_voi", "free_only"])]
    row = paired_differences(two, baseline="free_only", seed=seed).set_index("policy").loc["optimal_voi"]
    got = tuple(round(float(row[c]), 4) for c in ("mean_diff_bp", "ci_lo_bp", "ci_hi_bp"))
    ok = got == HEADLINE and int(row["n_dates"]) == 2984
    print(f"self-check optimal_voi - free_only, lam=1, block=21, n_boot=2000, seed={seed}: "
          f"{got[0]:.4f} [{got[1]:.4f}, {got[2]:.4f}], n={int(row['n_dates'])} -> "
          f"{'MATCHES' if ok else 'DOES NOT MATCH'} published "
          f"{HEADLINE[0]:.4f} [{HEADLINE[1]:.4f}, {HEADLINE[2]:.4f}] to 4 decimals", flush=True)
    return ok


def with_constant_policies(log: pd.DataFrame, params: UtilityParams) -> pd.DataFrame:
    """Long (date, policy, net_utility) frame: the logged policies plus the constant-position references."""
    if not log.groupby("date")["realized_return"].nunique().eq(1).all():
        raise ValueError("realized_return differs across policies on some date")
    if log.groupby("policy")["date"].nunique().nunique() != 1 or log.duplicated(["date", "policy"]).any():
        raise ValueError("policies do not all cover the same dates exactly once")
    base = log[log["policy"] == "free_only"].sort_values("date")
    r = base["realized_return"].to_numpy()
    extra = [pd.DataFrame({"date": base["date"].to_numpy(), "policy": name,
                           "net_utility": constant_position_utility(r, q, params)})
             for name, q in CONSTANT.items()]
    return pd.concat([log[["date", "policy", "net_utility"]], *extra], ignore_index=True)


def reference_rows(full: pd.DataFrame, lam: float, seed: int) -> pd.DataFrame:
    """One row per policy: mean net utility and the paired difference vs free_only (bp/date)."""
    out = paired_differences(full, baseline="free_only", seed=seed).set_index("policy")
    out["mean_net_bp"] = full.groupby("policy")["net_utility"].mean() * 1e4
    out = out.loc[pd.unique(full["policy"])].reset_index().rename(columns={"mean_diff_bp": "diff_vs_free_only_bp"})
    out.insert(0, "lam", lam)
    return out[["lam", "policy", "n_dates", "mean_net_bp", "diff_vs_free_only_bp", "ci_lo_bp", "ci_hi_bp"]]


def vs_always_long(full: pd.DataFrame, lam: float, seed: int) -> pd.DataFrame:
    """optimal_voi minus always_long, same bootstrap."""
    two = full[full["policy"].isin(["optimal_voi", "always_long"])]
    out = paired_differences(two, baseline="always_long", seed=seed)
    out = out[out["policy"] == "optimal_voi"].copy()
    out.insert(0, "lam", lam)
    return out[["lam", "policy", "baseline", "n_dates", "mean_diff_bp", "ci_lo_bp", "ci_hi_bp"]]


def _excludes_zero(lo: float, hi: float) -> bool:
    return bool(lo > 0 or hi < 0)


def sensitivity(log: pd.DataFrame, lam: float, seed: int) -> pd.DataFrame:
    """Paired intervals vs free_only at each block length: at the run seed, and across SEEDS.

    One bootstrap seed cannot separate a block-length effect from resampling noise, so every
    block length gets two rows. The run-seed row fills ci_lo_bp / ci_hi_bp; the seed-sweep row
    fills the min / max of each endpoint and counts the intervals that exclude 0.
    excludes_zero is True only if every interval behind the row excludes 0.
    """
    wide = log.pivot(index="date", columns="policy", values="net_utility").sort_index()
    if wide.isna().any().any():
        raise ValueError("some policy has no row on some date; paired differences would be undefined")
    rows = []
    for pol in COMPARISONS:
        d = (wide[pol] - wide["free_only"]).to_numpy() * 1e4  # the series paired_differences bootstraps
        head = {"lam": lam, "comparison": f"{pol} - free_only", "mean_diff_bp": float(d.mean())}
        rows += _sweep(d, head, seed)
    out = pd.DataFrame(rows)
    out["excludes_zero"] = out["n_excluding_zero"] == out["n_seeds"]
    return out[["lam", "comparison", "block", "seed", "n_seeds", "mean_diff_bp", "ci_lo_bp", "ci_hi_bp", "ci_lo_min_bp",
                "ci_lo_max_bp", "ci_hi_min_bp", "ci_hi_max_bp", "n_excluding_zero", "excludes_zero"]]


def _sweep(d: np.ndarray, head: dict, seed: int) -> list[dict]:
    """Run-seed row and seed-sweep row of the block-bootstrap interval of mean(d), per block length."""
    rows = []
    for block in BLOCKS:
        ci = mean_ci(d, block=block, seed=seed)
        rows.append({**head, "block": block, "seed": str(seed), "n_seeds": 1, "ci_lo_bp": ci["lo"],
                     "ci_hi_bp": ci["hi"], "n_excluding_zero": int(_excludes_zero(ci["lo"], ci["hi"]))})
        cis = [mean_ci(d, block=block, seed=s) for s in SEEDS]
        lo, hi = [c["lo"] for c in cis], [c["hi"] for c in cis]
        rows.append({**head, "block": block, "seed": f"{SEEDS[0]}..{SEEDS[-1]}", "n_seeds": len(SEEDS),
                     "ci_lo_min_bp": min(lo), "ci_lo_max_bp": max(lo), "ci_hi_min_bp": min(hi), "ci_hi_max_bp": max(hi),
                     "n_excluding_zero": sum(_excludes_zero(a, b) for a, b in zip(lo, hi))})
    return rows


def predicted_vs_realized(seeds: dict[float, int]) -> pd.DataFrame:
    """Exp2 full-policy gain from buying: realized, and realized minus predicted, with the block / seed sweep.

    Per date, pred_full_opt is the gain the fitted model expects from the two-step policy over not
    buying, and real_full_opt is the gain that policy realized, net of prices paid; both arms start
    the date from the free-only policy's previous position (experiments/run_experiments.py: exp2).
    An interval of realized minus predicted that excludes 0 rejects the prediction on this split.
    """
    pub = pd.read_csv(TABLES / "exp2_voi_calibration.csv")
    pub = pub[pub["arm"] == "full_optimal_policy(net)"].set_index("lam")
    rows = []
    for lam, seed in seeds.items():
        cf = pd.read_csv(TABLES / f"exp2_counterfactuals_lam{lam:g}.csv.gz").sort_values("date")
        if cf[["pred_full_opt", "real_full_opt"]].isna().any().any() or cf["date"].duplicated().any():
            raise ValueError("exp2 counterfactual table has missing values or repeated dates")
        pred, real = cf["pred_full_opt"].to_numpy() * 1e4, cf["real_full_opt"].to_numpy() * 1e4
        ci = mean_ci(real, block=21, seed=seed)
        want = pub.loc[lam, ["pred_mean_bp", "real_mean_bp", "real_ci_lo_bp", "real_ci_hi_bp"]].to_numpy(dtype=float)
        dev = np.abs(np.array([pred.mean(), ci["estimate"], ci["lo"], ci["hi"]]) - want).max()
        print(f"exp2 lam={lam:g}: predicted {pred.mean():.4f}, realized {ci['estimate']:.4f} "
              f"[{ci['lo']:.4f}, {ci['hi']:.4f}], n={len(cf)}; max |computed - published| = {dev:.1e} bp", flush=True)
        if not dev < TOL_BP:
            raise SystemExit(f"exp2 lam={lam:g}: published predicted / realized numbers not reproduced; nothing written")
        for name, d in (("realized gain", real), ("realized - predicted gain", real - pred)):
            head = {"lam": lam, "quantity": name, "n_dates": len(cf), "pred_mean_bp": float(pred.mean()),
                    "mean_bp": float(d.mean())}
            rows += _sweep(d, head, seed)
    out = pd.DataFrame(rows)
    out["excludes_zero"] = out["n_excluding_zero"] == out["n_seeds"]
    return out[["lam", "quantity", "n_dates", "pred_mean_bp", "block", "seed", "n_seeds", "mean_bp", "ci_lo_bp",
                "ci_hi_bp", "ci_lo_min_bp", "ci_lo_max_bp", "ci_hi_min_bp", "ci_hi_max_bp", "n_excluding_zero",
                "excludes_zero"]]


def main() -> None:
    t0 = time.time()
    runs = {tag: load(tag) for tag in TAGS}
    if not check_headline(runs["exp1_lam1"][0], runs["exp1_lam1"][2]):
        raise SystemExit("self-check failed: the published headline interval was not reproduced; nothing written")
    ref, long_, sens = [], [], []
    for tag, (log, params, seed) in runs.items():
        full = with_constant_policies(log, params)
        rows = reference_rows(full, params.lam, seed)
        pub = pd.read_csv(TABLES / f"{tag}_paired.csv").set_index("policy")
        got = rows.set_index("policy").loc[pub.index, ["diff_vs_free_only_bp", "ci_lo_bp", "ci_hi_bp"]]
        dev = np.abs(got.to_numpy() - pub[["mean_diff_bp", "ci_lo_bp", "ci_hi_bp"]].to_numpy()).max()
        print(f"{tag}: max |computed - published {tag}_paired.csv| over the logged policies = {dev:.1e} bp", flush=True)
        if not dev < TOL_BP:
            raise SystemExit(f"{tag}: computed table deviates from the published one by {dev:.1e} bp; nothing written")
        ref.append(rows)
        long_.append(vs_always_long(full, params.lam, seed))
        sens.append(sensitivity(log, params.lam, seed))
    tables = {"reference_rows": pd.concat(ref, ignore_index=True),
              "reference_rows_vs_always_long": pd.concat(long_, ignore_index=True),
              "bootstrap_sensitivity": pd.concat(sens, ignore_index=True),
              "predicted_vs_realized_sensitivity": predicted_vs_realized(
                  {params.lam: seed for _, params, seed in runs.values()})}
    for name, tab in tables.items():
        tab.to_csv(TABLES / f"{name}.csv", index=False)
        print(f"=== {name} ===")
        with pd.option_context("display.width", 220, "display.max_columns", 30):
            print(tab.round(4).to_string(index=False), flush=True)
    print(f"--- done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
