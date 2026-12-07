"""Repeated simulation matched to the SPY setting (report Q2 control). Separate from the pilot simulator.

    nice -n 19 python -m experiments.matched_simulation validate          # vectorized planner vs reference
    nice -n 19 python -m experiments.matched_simulation run --reps-known 1000 --reps-refit 500

Truth: the joint Gaussian of (r, y0, A, B) fitted on the 4,010 fit-period days (Ledoit-Wolf, the
frozen belief of the replay). Each simulated day is an independent draw from it.

Experiment K (known parameters): the planner uses the true model. Each repetition draws 2,984
evaluation days and scores exact against never buy in the same-start comparison of the report
(tau = 1 bp, price 0.1 bp per forecast, lam in {1, 5}). Under a correct model the mean realized gain
equals the mean predicted gain up to sampling error, so the calibration error (realized minus
predicted, bp/day) is centred on zero; its spread is the sampling error at the empirical sample size.

Experiment E (estimated parameters): each repetition also draws 4,010 fitting days from the truth,
refits the belief with the same estimator, plans with the refitted belief and is scored on 2,984 fresh
evaluation days from the truth. This adds estimation error at the empirical fitting size.

Both report how often the calibration error is at or below the observed SPY value (-3.54 bp/day at
lam = 1; -0.38 at lam = 5). Draws are i.i.d., so serial dependence and volatility clustering of the
real data are not reproduced.

The exact planner is vectorized over days: the inner expectation uses the closed form of src.voi and
the outer one a fixed composite Gauss-Legendre rule (``validate`` compares it with src.planner on the
2,984 SPY days). Tie rules follow src.planner (STOP unless better by PLAN_TOL; A before B) and
src.utility.choose_position.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

from src.belief_model import GaussianJointModel, fit_joint_gaussian
from src.planner import PLAN_TOL
from src.utility import TIE_ATOL, TIE_RTOL, UtilityParams
from src.voi import expected_stop_value_gaussian_array

OUT = Path(__file__).resolve().parents[1] / "results" / "checklist" / "simulation"
OBSERVED_ERROR_BP = {1.0: -3.5408, 5.0: -0.3788}  # exp2_counterfactuals: mean(real_full_opt - pred_full_opt)
N_FIT, N_EVAL = 4010, 2984
PRICE, TAU = 1e-5, 1e-4
POS = np.array([-1, 0, 1])
IDX = {"y0": 1, "A": 2, "B": 3}


# ---------------------------------------------------------------------- model algebra
@dataclass
class Linear:
    """Belief about r after observing the set S: mean mu_r + w . (x_S - mu_S), variance v."""
    cols: list
    w: np.ndarray
    v: float


def conditional(model: GaussianJointModel, observed: tuple[str, ...]) -> Linear:
    cols = [IDX[o] for o in observed]
    S = model.cov
    Soo = S[np.ix_(cols, cols)]
    Sro = S[0, cols]
    w = np.linalg.solve(Soo, Sro)
    return Linear(cols, w, float(S[0, 0] - Sro @ w))


def cond_mean(model: GaussianJointModel, lin: Linear, X: np.ndarray) -> np.ndarray:
    """X: (..., 4) rows ordered (r, y0, A, B)."""
    return model.mean[0] + (X[..., lin.cols] - model.mean[lin.cols]) @ lin.w


# ---------------------------------------------------------------------- utility pieces
def _vals(m, v, qp, p: UtilityParams):
    m = np.asarray(m, float)
    return np.stack([q * m - p.lam * q * q * (m * m + v) - p.tau * np.abs(q - qp) for q in POS], axis=-1)


def stop_value(m, v, qp, p):
    return _vals(m, v, qp, p).max(axis=-1)


def choose(m, v, qp, p):
    """Vectorized src.utility.choose_position: ties go to the smallest trade, then |q|, then lowest q."""
    vals = _vals(m, v, qp, p)
    best = vals.max(axis=-1, keepdims=True)
    tol = TIE_ATOL + TIE_RTOL * np.abs(vals).max(axis=-1, keepdims=True)
    tied = vals >= best - tol
    qp_b = np.broadcast_to(np.asarray(qp), np.shape(m))[..., None]
    key = np.abs(POS - qp_b) * 100 + np.abs(POS) * 10 + (POS + 1)
    key = np.where(tied, key, 10 ** 6)
    return POS[np.argmin(key, axis=-1)]


def exp_stop(m, delta, v, qp, p):
    """E_{X~N(m,delta)} G(X, v - delta) for arrays m and qp (qp in {-1,0,1})."""
    m = np.asarray(m, float)
    qp = np.broadcast_to(np.asarray(qp), m.shape)
    out = np.empty(m.shape)
    for q in (-1, 0, 1):
        mask = qp == q
        if mask.any():
            out[mask] = expected_stop_value_gaussian_array(m[mask], delta, v, q, p)
    return out


def gl_rule(half_width: float = 8.0, panels: int = 80, order: int = 8):
    x, w = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(-half_width, half_width, panels + 1)
    a, b = edges[:-1, None], edges[1:, None]
    z = (0.5 * (b - a) * x + 0.5 * (a + b)).ravel()
    wz = (0.5 * (b - a) * w).ravel() * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    return z, wz


# ---------------------------------------------------------------------- vectorized exact planner
class Planner:
    def __init__(self, model: GaussianJointModel, p: UtilityParams, costs=(PRICE, PRICE), rule=None):
        self.model, self.p = model, p
        self.cA, self.cB = costs
        self.L0 = conditional(model, ("y0",))
        self.LA = conditional(model, ("y0", "A"))
        self.LB = conditional(model, ("y0", "B"))
        self.LAB = conditional(model, ("y0", "A", "B"))
        self.v0, self.vA, self.vB, self.vAB = self.L0.v, self.LA.v, self.LB.v, self.LAB.v
        self.dA, self.dB = max(self.v0 - self.vA, 0.0), max(self.v0 - self.vB, 0.0)
        self.dB_A, self.dA_B = max(self.vA - self.vAB, 0.0), max(self.vB - self.vAB, 0.0)
        self.z, self.wz = rule if rule is not None else gl_rule()

    def _q_first(self, m0, qp, d1, v1, d2_1, c1, c2, chunk=400):
        out = np.empty(len(m0))
        s = np.sqrt(d1)
        for i in range(0, len(m0), chunk):
            x = m0[i:i + chunk, None] + s * self.z[None, :]
            q = np.broadcast_to(qp[i:i + chunk, None], x.shape)
            h = np.maximum(stop_value(x, v1, q, self.p), -c2 + exp_stop(x, d2_1, v1, q, self.p))
            out[i:i + chunk] = -c1 + h @ self.wz
        return out

    def day(self, X: np.ndarray, qp: np.ndarray) -> dict:
        """X: (n, 4) draws (r, y0, A, B) for n days; qp: previous positions. Returns per-day arrays."""
        p, mod = self.p, self.model
        r = X[:, 0]
        m0 = cond_mean(mod, self.L0, X)
        G0 = stop_value(m0, self.v0, qp, p)
        q0 = choose(m0, self.v0, qp, p)
        QA = self._q_first(m0, qp, self.dA, self.vA, self.dB_A, self.cA, self.cB)
        QB = self._q_first(m0, qp, self.dB, self.vB, self.dA_B, self.cB, self.cA)
        best_B = QB > QA + PLAN_TOL
        Qbest = np.where(best_B, QB, QA)
        buy = Qbest > G0 + PLAN_TOL
        first = np.where(buy, np.where(best_B, 2, 1), 0)  # 0 stop, 1 A, 2 B
        V = np.where(buy, Qbest, G0)
        mA, mB, mAB = cond_mean(mod, self.LA, X), cond_mean(mod, self.LB, X), cond_mean(mod, self.LAB, X)
        # second stage after A (buy B?) and after B (buy A?)
        secB = (-self.cB + exp_stop(mA, self.dB_A, self.vA, qp, p)) > stop_value(mA, self.vA, qp, p) + PLAN_TOL
        secA = (-self.cA + exp_stop(mB, self.dA_B, self.vB, qp, p)) > stop_value(mB, self.vB, qp, p) + PLAN_TOL
        both = ((first == 1) & secB) | ((first == 2) & secA)
        qA, qB, qAB = choose(mA, self.vA, qp, p), choose(mB, self.vB, qp, p), choose(mAB, self.vAB, qp, p)
        q = np.where(first == 0, q0, np.where(both, qAB, np.where(first == 1, qA, qB)))
        fee = np.where(first == 0, 0.0, np.where(both, self.cA + self.cB, np.where(first == 1, self.cA, self.cB)))

        def u(qq):
            return qq * r - p.lam * qq * qq * r * r - p.tau * np.abs(qq - qp)

        return {"pred": V - G0, "real": u(q) - fee - u(q0), "q": q, "q0": q0, "buys": (first > 0).astype(int) + both,
                "m0": m0, "first": first}


def never_buy_path(model: GaussianJointModel, p: UtilityParams, X: np.ndarray, q_start: int = 0) -> np.ndarray:
    """Previous position of never buy on each day; X has shape (reps, n, 4). Returns (reps, n)."""
    L0 = conditional(model, ("y0",))
    m0 = cond_mean(model, L0, X)
    reps, n = m0.shape
    qp = np.empty((reps, n), dtype=int)
    cur = np.full(reps, q_start)
    for t in range(n):
        qp[:, t] = cur
        cur = choose(m0[:, t], L0.v, cur, p)
    return qp


# ---------------------------------------------------------------------- commands
def _spy_setting():
    from experiments.run_replay import prepare
    from src.config import load_config, with_overrides

    cfg = with_overrides(load_config("configs/default.toml"), decision={"lam": 1.0})
    archive, mask, schedule, info = prepare(cfg)
    ev = archive.loc[mask].reset_index(drop=True)
    model = schedule.model_for(pd.Timestamp(ev["date"].iloc[0]), 0)
    return archive, mask, ev, model


def validate(args) -> pd.DataFrame:
    from src.config import resolve

    _, _, ev, model = _spy_setting()
    X = ev[["realized_return", "free_forecast", "rf_forecast", "gb_forecast"]].to_numpy(float)
    rows = []
    for lam in (1.0, 5.0):
        cf = pd.read_csv(resolve(f"results/tables/exp2_counterfactuals_lam{lam:g}.csv.gz"), parse_dates=["date"])
        qp = cf["q_prev"].to_numpy(int)
        t0 = time.time()
        res = Planner(model, UtilityParams(lam=lam, tau=TAU)).day(X, qp)
        dt = time.time() - t0
        ref_pred, ref_real = cf["pred_full_opt"].to_numpy(), cf["real_full_opt"].to_numpy()
        rows.append({"lam": lam, "seconds": dt,
                     "max_abs_pred_diff_bp": float(np.abs(res["pred"] - ref_pred).max() * 1e4),
                     "mean_pred_vec_bp": float(res["pred"].mean() * 1e4), "mean_pred_ref_bp": float(ref_pred.mean() * 1e4),
                     "mean_real_vec_bp": float(res["real"].mean() * 1e4), "mean_real_ref_bp": float(ref_real.mean() * 1e4),
                     "days_buys_differ": int((res["buys"] != cf["buys_opt"].to_numpy()).sum()),
                     "days_real_differ": int((np.abs(res["real"] - ref_real) > 1e-13).sum()),
                     "days_q0_differ": int((res["q0"] != cf["q0"].to_numpy()).sum())})
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "validation_vs_reference.csv", index=False)
    print(out.to_string(index=False))
    return out


def run(args) -> None:
    _, _, ev, truth = _spy_setting()
    OUT.mkdir(parents=True, exist_ok=True)
    rule = gl_rule()
    recs = []
    t_start = time.time()
    lams = [float(x) for x in args.lams.split(",")]
    for lam in lams:
        p = UtilityParams(lam=lam, tau=TAU)
        # Experiment K: known parameters
        rng = np.random.default_rng([20261205, int(lam), 1])
        plan = Planner(truth, p, rule=rule)
        for b0 in range(0, args.reps_known, args.batch):
            nb = min(args.batch, args.reps_known - b0)
            X = truth.sample(nb * N_EVAL, rng).reshape(nb, N_EVAL, 4)
            qp = never_buy_path(truth, p, X)
            for k in range(nb):
                res = plan.day(X[k], qp[k])
                recs.append(_rec("K_known", lam, b0 + k, res, N_EVAL))
        print(f"lam={lam:g} K done ({time.time() - t_start:.0f}s)", flush=True)
        # Experiment E: refit on a simulated fit period, plan with the estimate, score under the truth
        rng = np.random.default_rng([20261205, int(lam), 2])
        for k in range(args.reps_refit):
            fitX = truth.sample(N_FIT, rng)
            est = fit_joint_gaussian(fitX, method="ledoit_wolf")
            X = truth.sample(N_EVAL, rng)[None]
            qp = never_buy_path(est, p, X)[0]
            res = Planner(est, p, rule=rule).day(X[0], qp)
            rec = _rec("E_refit", lam, k, res, N_EVAL)
            rec["shrinkage"] = float(est.meta.get("shrinkage", np.nan)) if hasattr(est, "meta") else np.nan
            recs.append(rec)
        print(f"lam={lam:g} E done ({time.time() - t_start:.0f}s)", flush=True)
    df = pd.DataFrame(recs)
    tag = "_".join(f"lam{x:g}" for x in lams)
    df.to_csv(OUT / f"matched_simulation_reps_{tag}.csv", index=False)
    with open(OUT / f"matched_simulation_manifest_{tag}.json", "w") as f:
        json.dump({"truth_mean": truth.mean.tolist(), "truth_cov": truth.cov.tolist(), "n_fit": N_FIT, "n_eval": N_EVAL,
                   "tau": TAU, "price": PRICE, "lams": lams, "reps_known": args.reps_known, "reps_refit": args.reps_refit,
                   "rng_seed": 20261205, "gl_nodes": int(len(rule[0])), "seconds": time.time() - t_start}, f, indent=2)
    summarize(args)


def summarize(args) -> None:
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("matched_simulation_reps_*.csv"))], ignore_index=True)
    summ = []
    for (exp, lam), g in df.groupby(["experiment", "lam"]):
        e = g["error_bp"].to_numpy()
        thr = OBSERVED_ERROR_BP[lam]
        summ.append({"experiment": exp, "lam": lam, "reps": len(g), "observed_error_bp": thr,
                     "share_at_or_below_observed": float((e <= thr).mean()), "n_at_or_below": int((e <= thr).sum()),
                     "error_mean_bp": float(e.mean()), "error_sd_bp": float(e.std(ddof=1)),
                     "error_p2.5": float(np.percentile(e, 2.5)), "error_p97.5": float(np.percentile(e, 97.5)),
                     "pred_mean_bp": float(g["pred_bp"].mean()), "real_mean_bp": float(g["real_bp"].mean()),
                     "buy_rate_mean": float(g["buy_rate"].mean()), "pos_change_rate_mean": float(g["pos_change_rate"].mean())})
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "matched_simulation_summary.csv", index=False)
    print(s.to_string(index=False))


def _rec(exp, lam, k, res, n):
    pred, real = res["pred"].mean() * 1e4, res["real"].mean() * 1e4
    return {"experiment": exp, "lam": lam, "rep": k, "pred_bp": pred, "real_bp": real, "error_bp": real - pred,
            "buy_rate": float((res["buys"] > 0).mean()), "pos_change_rate": float((res["q"] != res["q0"]).mean()), "n": n}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("validate", "run", "summarize"))
    ap.add_argument("--lams", default="1,5")
    ap.add_argument("--reps-known", type=int, default=1000)
    ap.add_argument("--reps-refit", type=int, default=500)
    ap.add_argument("--batch", type=int, default=50)
    args = ap.parse_args(argv)
    {"validate": validate, "run": run, "summarize": summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
