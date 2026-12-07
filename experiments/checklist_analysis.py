"""Checks and tables for the final-report checklist, computed from archived outputs and the checklist reruns.

    python -m experiments.checklist_analysis      # writes results/checklist/tables/*.csv and verification.csv

Provenance labels used in verification.csv:
  archived    recomputed here from the archived replay outputs of commit c12c64a (no planner rerun)
  rerun       reproduced by rerunning the archived decision rule with the current code on the same archive
  new         produced by an experiment that did not exist before (checklist_runs.py, matched_simulation.py)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import load_config, resolve, with_overrides
from src.evaluation import block_bootstrap, mean_ci
from src.same_start import baseline_q_prev
from src.utility import UtilityParams, choose_position

SEED, BLOCK, NBOOT, BP = 20261115, 21, 2000, 1e4
CK = resolve("results/checklist")
TAB = CK / "tables"
VER: list[dict] = []


def ver(item, quantity, target, value, provenance, source, tol=None, note=""):
    if tol is None or target is None or value is None:
        status = "reported"
    else:
        status = "match" if abs(float(value) - float(target)) <= tol else "DIFFERS"
    VER.append({"item": item, "quantity": quantity, "target": target, "value": value, "status": status,
                "provenance": provenance, "source": source, "note": note})


def ci(x, seed=SEED):
    c = mean_ci(np.asarray(x, float), block=BLOCK, n_boot=NBOOT, seed=seed)
    return c["estimate"], c["lo"], c["hi"]


def log(path):
    return pd.read_csv(resolve(path), parse_dates=["date"])


def pol(lg, name):
    return lg[lg.policy == name].sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------- position changes and loss decomposition
def same_start_checks():
    rows = []
    for lam, tgt in ((1, 374), (5, 73)):
        ss = log(f"results/checklist/samestart/ss_default_lam{lam}_samestart.csv.gz")
        arch = log(f"results/tables/exp2_counterfactuals_lam{lam}.csv.gz")
        man = json.load(open(CK / "manifests" / f"ss_default_lam{lam}.json"))
        n_changed = int((ss.q_opt != ss.q0).sum())
        ver("position changes", f"lam={lam}: same-start days exact and never buy chose different final positions",
            tgt, n_changed, "rerun", f"ss_default_lam{lam}_samestart.csv.gz (q_opt != q0)", tol=0)
        ver("position changes", f"lam={lam}: same-start days with a forecast purchase (separate field)", None,
            int((ss.buys_opt > 0).sum()), "rerun", "buys_opt > 0")
        ver("position changes", f"lam={lam}: never buy same-start position equals its own-path position", True,
            man["never_buy_same_start_equals_own_path"], "rerun", "manifest", tol=0)
        same = {k: float(np.abs(ss[k] - arch[k]).max()) for k in ("pred_full_opt", "real_full_opt")}
        ver("position changes", f"lam={lam}: max |rerun - archived| of predicted and realized gain (utility units)", 0.0,
            max(same.values()), "rerun", "vs exp2_counterfactuals", tol=1e-12)
        ver("position changes", f"lam={lam}: days on which rerun and archived purchase counts differ", 0,
            int((ss.buys_opt != arch.buys_opt).sum()), "rerun", "vs exp2_counterfactuals", tol=0)
        # direct count agrees with the reconstruction used for the published 374 / 73
        d = ss.q_opt.to_numpy() * ss.realized_return.to_numpy()
        comp = {
            "direction": (ss.dir_opt - ss.dir0).sum() * BP,
            "quadratic_penalty": -(ss.quad_opt - ss.quad0).sum() * BP,
            "turnover_cost": -(ss.tc_opt - ss.tc0).sum() * BP,
            "forecast_fees": -ss.fee_opt.sum() * BP,
        }
        comp["total"] = sum(comp.values())
        changed = (ss.q_opt != ss.q0).to_numpy()
        for k in ("direction", "quadratic_penalty", "turnover_cost"):
            col = {"direction": ("dir_opt", "dir0", 1), "quadratic_penalty": ("quad_opt", "quad0", -1),
                   "turnover_cost": ("tc_opt", "tc0", -1)}[k]
            comp[f"{k}_on_changed_days"] = col[2] * (ss[col[0]] - ss[col[1]])[changed].sum() * BP
        rows.append({"lam": lam, "n_position_changed": n_changed, "n_purchase_days": int((ss.buys_opt > 0).sum()),
                     "realized_total_bp": ss.real_full_opt.sum() * BP, **comp})
        del d
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "loss_decomposition.csv", index=False)
    r1 = out[out.lam == 1].iloc[0]
    ver("loss decomposition", "lam=1 same-start realized total (bp)", -8065, r1.realized_total_bp, "rerun", "sum real_full_opt", tol=1)
    ver("loss decomposition", "lam=1 forecast fees (bp)", -294.6, r1.forecast_fees, "rerun", "sum fee_opt", tol=0.05)
    ver("loss decomposition", "lam=1 before fees (bp)", -7770.4, r1.total - r1.forecast_fees, "rerun", "components", tol=0.5)
    for k in ("direction", "quadratic_penalty", "turnover_cost"):
        ver("loss decomposition", f"lam=1 {k} (bp)", None, r1[k], "rerun", "components")
    return out


# ---------------------------------------------------------------------- Metric 2 baseline join of the published run
def published_join():
    from src.config import config_hash
    base = load_config("configs/default.toml")
    for lam in (1, 5):
        lg = log(f"results/logs/exp1_lam{lam}_log.csv.gz")
        cf = log(f"results/tables/exp2_counterfactuals_lam{lam}.csv.gz")
        qp = baseline_q_prev(lg, cf["date"])  # raises on any missing, duplicated or broken record
        ver("Metric 2 join", f"lam={lam}: published q_prev equals never buy's logged previous position on every date",
            2984, int((qp == cf.q_prev.to_numpy()).sum()), "archived", "exp2_counterfactuals vs exp1 log", tol=0)
        man = json.load(open(resolve(f"results/tables/exp1_lam{lam}_manifest.json")))
        h = config_hash(with_overrides(base, decision={"lam": float(lam)}))
        ver("Metric 2 join", f"lam={lam}: config hash of the run equals configs/default.toml with lam={lam}",
            man["config_hash"], h, "archived", f"exp1_lam{lam}_manifest.json", note="equal" if h == man["config_hash"] else "differ")
        ver("Metric 2 join", f"lam={lam}: archive sha256 in the manifest", "4848ac43",
            man["data"]["sha256"][:8], "archived", f"exp1_lam{lam}_manifest.json; git {man['git_commit'][:7]}")


# ---------------------------------------------------------------------- calibration window and expanding belief
def calibration_window():
    t = pd.read_csv(resolve("results/tables/exp4_calibration_size.csv"))
    t = t[t.policy == "optimal_voi"][["lam", "calibration_days", "freq_buy_any", "mean_diff_bp", "ci_lo_bp", "ci_hi_bp",
                                     "rho_A_given_y0", "rho_B_given_y0"]].reset_index(drop=True)
    arch = log("results/tables/exp2_counterfactuals_lam1.csv.gz")  # noqa: F841 (fit window start dates below)
    a = pd.read_csv(resolve("data/processed/forecast_archive.csv"), parse_dates=["date"])
    cal = a[a.date <= "2014-12-31"]
    t["first_fit_date"] = [str(cal["date"].iloc[-int(n)].date()) for n in t["calibration_days"]]
    for k, r in t.iterrows():  # Metric 2 (same start) for lam = 1, from the checklist reruns
        if r.lam != 1:
            continue
        f = "ss_default_lam1" if r.calibration_days == 4010 else f"ss_fit{int(r.calibration_days)}_lam1"
        ss = log(f"results/checklist/samestart/{f}_samestart.csv.gz")
        e = ci((ss.real_full_opt - ss.pred_full_opt) * BP)
        rl = ci(ss.real_full_opt * BP)
        t.loc[k, ["m2_pred", "m2_real", "m2_real_lo", "m2_real_hi", "m2_err", "m2_err_lo", "m2_err_hi", "m2_pos_changed"]] = (
            ss.pred_full_opt.mean() * BP, *rl, *e, int((ss.q_opt != ss.q0).sum()))
    for k, r in t.iterrows():  # why the window matters: fitted mean of r against the threshold for going long
        if r.lam != 1:
            continue
        tag = "nall" if r.calibration_days == 4010 else f"n{int(r.calibration_days)}"
        man = json.loads(resolve(f"results/tables/exp4_lam1_{tag}_manifest.json").read_text())
        fb, dec = man["first_belief_model"], man["config"]["decision"]
        assert int(fb["meta"]["n"]) == int(r.calibration_days)
        mu, cov = np.array(fb["mean"]), np.array(fb["cov"])  # order (r, y0, yA, yB)
        v_unc = cov[0, 0]
        v_y0 = cov[0, 0] - cov[0, 1] ** 2 / cov[1, 1]  # variance of r given the free forecast (belief before buying)
        long_thr = dec["lam"] * v_y0 + dec["tau"]  # flat -> long when the belief mean exceeds lam v + tau
        nb = pol(log(f"results/logs/exp4_lam1_{tag}_log.csv.gz"), "free_only")
        t.loc[k, ["fit_mean_r_bp", "fit_sd_r_bp", "long_threshold_bp", "margin_bp", "margin_unconditional_v_bp",
                  "never_buy_long_share"]] = (
            mu[0] * BP, np.sqrt(v_unc) * BP, long_thr * BP, (mu[0] - long_thr) * BP,
            (mu[0] - (dec["lam"] * v_unc + dec["tau"])) * BP, float((nb.q == 1).mean()))
    t.to_csv(TAB / "calibration_window.csv", index=False)
    for n, tgt in ((250, 4.29), (500, 6.44), (1000, 4.13), (2000, 0.63), (4010, 0.11)):
        r = t[(t.lam == 1) & (t.calibration_days == n)].iloc[0]
        ver("calibration window", f"lam=1 n={n}: margin, fitted mean of r minus long threshold lam v + tau (bp)", tgt,
            round(float(r.margin_bp), 4), "archived", f"exp4_lam1 manifest (first_belief_model)", tol=0.005,
            note=f"fitted mean {r.fit_mean_r_bp:.2f}, sd {r.fit_sd_r_bp:.1f} bp; never buy long {r.never_buy_long_share:.1%}")
    targets = {250: (0.37, 0.36, -0.92, 1.85), 500: (0.0, 0.0, 0.0, 0.0), 1000: (18.63, -0.20, -0.99, 0.66),
               2000: (98.19, -2.16, -4.26, -0.40), 4010: (96.15, -3.36, -5.95, -0.98)}
    for n, (f, m, lo, hi) in targets.items():
        r = t[(t.lam == 1) & (t.calibration_days == n)].iloc[0]
        ver("calibration window", f"lam=1 n={n}: buy share (%)", f, r.freq_buy_any * 100, "archived", "exp4_calibration_size.csv", tol=0.005)
        ver("calibration window", f"lam=1 n={n}: Metric 1 (bp/day)", m, r.mean_diff_bp, "archived", "exp4_calibration_size.csv", tol=0.005)
        ver("calibration window", f"lam=1 n={n}: CI low", lo, r.ci_lo_bp, "archived", "exp4_calibration_size.csv", tol=0.005)
        ver("calibration window", f"lam=1 n={n}: CI high", hi, r.ci_hi_bp, "archived", "exp4_calibration_size.csv", tol=0.005)
    return t


def expanding_belief():
    rows = []
    fixed = pol(log("results/logs/exp1_lam1_log.csv.gz"), "optimal_voi")
    for tag, label, tgt in (("diag_expanding", "shrinkage", (-1.41, -4.24, 0.91)),
                            ("diag_expanding_sample", "sample covariance", (-1.22, -3.92, 1.08))):
        p = pd.read_csv(resolve(f"results/diagnostics/{tag}_paired.csv")).set_index("policy").loc["optimal_voi"]
        for q, v, tt in (("mean", p.mean_diff_bp, tgt[0]), ("lo", p.ci_lo_bp, tgt[1]), ("hi", p.ci_hi_bp, tgt[2])):
            ver("expanding belief", f"{label}: Metric 1 vs its own never buy, {q}", tt, v, "archived", f"{tag}_paired.csv", tol=0.005)
        lg = log(f"results/logs/{tag}_log.csv.gz")
        ex, nb = pol(lg, "optimal_voi"), pol(lg, "free_only")
        assert (ex.date.to_numpy() == fixed.date.to_numpy()).all()
        d_exact = ci((ex.net_utility - fixed.net_utility) * BP)
        nb_fixed = pol(log("results/logs/exp1_lam1_log.csv.gz"), "free_only")
        d_nb = ci((nb.net_utility - nb_fixed.net_utility) * BP)
        rows.append({"variant": label, "metric1_vs_own_never_buy": p.mean_diff_bp, "lo": p.ci_lo_bp, "hi": p.ci_hi_bp,
                     "exact_expanding_minus_exact_fixed": d_exact[0], "ef_lo": d_exact[1], "ef_hi": d_exact[2],
                     "never_buy_expanding_minus_fixed": d_nb[0], "nf_lo": d_nb[1], "nf_hi": d_nb[2],
                     "exact_buy_share": float((ex.n_purchases > 0).mean())})
        ver("expanding belief", f"{label}: direct paired exact(expanding) - exact(fixed), bp/day", None,
            f"{d_exact[0]:+.2f} [{d_exact[1]:+.2f}, {d_exact[2]:+.2f}]", "new", f"{tag}_log vs exp1_lam1_log",
            note="new analysis of archived logs")
        ss_path = CK / "samestart" / f"ss_{tag}_samestart.csv.gz"
        if ss_path.exists():
            ss = pd.read_csv(ss_path)
            e = ci((ss.real_full_opt - ss.pred_full_opt) * BP)
            rows[-1].update({"m2_pred": ss.pred_full_opt.mean() * BP, "m2_real": ss.real_full_opt.mean() * BP,
                             "m2_err": e[0], "m2_err_lo": e[1], "m2_err_hi": e[2]})
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "expanding_belief.csv", index=False)
    return out


# ---------------------------------------------------------------------- zero price stops
def zero_price_stops():
    from src.planner import PLAN_TOL
    rows = []
    for lam in (1, 5):
        e = pol(log(f"results/logs/exp3_lam{lam}_c0_log.csv.gz"), "optimal_voi")
        none, one = e[e.n_purchases == 0], e[e.n_purchases == 1]
        first_gain = np.maximum(none.voi_A_0, none.voi_B_0)  # net one-step value at price 0 = gross VOI
        rows.append({"lam": lam, "days": len(e), "no_purchase_days": len(none), "one_purchase_days": len(one),
                     "both_days": int((e.n_purchases == 2).sum()),
                     "max_first_step_gain_on_no_purchase_days": float(first_gain.max()) if len(none) else np.nan,
                     "max_plan_gain_on_no_purchase_days": float((none.predicted_value - none.G_final).max()) if len(none) else np.nan,
                     "max_second_step_gain_on_one_purchase_days": float(one.voi_next_1.max()) if len(one) else np.nan,
                     "skips_within_PLAN_TOL": int((first_gain <= PLAN_TOL).sum() + (one.voi_next_1 <= PLAN_TOL).sum()),
                     "skips_total": len(none) + len(one), "PLAN_TOL": PLAN_TOL,
                     "no_purchase_dates": ";".join(str(d.date()) for d in none.date)})
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "zero_price_stops.csv", index=False)
    for r in out.itertuples():
        ver("zero-price stops", f"lam={r.lam}: skipped purchases explained by PLAN_TOL", r.skips_total,
            r.skips_within_PLAN_TOL, "archived", "exp3_lam*_c0_log (voi_A_0, voi_B_0, voi_next_1)", tol=0)
    return out


# ---------------------------------------------------------------------- worked example
def worked_example():
    from experiments.run_replay import prepare
    cfg = with_overrides(load_config("configs/default.toml"), decision={"lam": 1.0})
    a, mask, sch, _ = prepare(cfg)
    p = UtilityParams(lam=1.0, tau=1e-4)
    d = pd.Timestamp("2015-09-10")
    row = a[a.date == d].iloc[0]
    m = sch.model_for(d, 0)
    b0 = m.belief({"y0": row.free_forecast})
    bA = b0.condition("A", row.rf_forecast)
    bAB = bA.condition("B", row.gb_forecast)
    out = []
    for name, b in (("free only", b0), ("after A", bA), ("after A and B", bAB)):
        G, q = choose_position(*b.return_moments(), 1, p)
        out.append({"belief": name, "mean_bp": b.mean * BP, "sd_bp": np.sqrt(b.var) * BP, "position_if_stop": q})
    out = pd.DataFrame(out)
    out.to_csv(TAB / "worked_example_2015-09-10.csv", index=False)
    ver("worked example", "posterior mean after A (bp)", -2.65, out.mean_bp[1], "archived", "frozen belief", tol=0.005)
    ver("worked example", "position if stopped after A (-1 short)", -1, out.position_if_stop[1], "archived", "frozen belief", tol=0)
    ver("worked example", "posterior mean after B (bp)", -2.49, out.mean_bp[2], "archived", "frozen belief", tol=0.005)
    ver("worked example", "position after B (0 flat)", 0, out.position_if_stop[2], "archived", "frozen belief", tol=0)
    return out


# ---------------------------------------------------------------------- statistics
def stats_checks():
    errs = {}
    for lam in (1, 5):
        cf = log(f"results/tables/exp2_counterfactuals_lam{lam}.csv.gz")
        errs[lam] = (cf.real_full_opt - cf.pred_full_opt).to_numpy() * BP
    d = errs[1] - errs[5]
    rows = []
    for block in (5, 10, 21, 42, 63):
        los, his = [], []
        for s in range(20):
            c = mean_ci(d, block=block, n_boot=NBOOT, seed=s)
            los.append(c["lo"]), his.append(c["hi"])
        rows.append({"block": block, "lo_min": min(los), "lo_max": max(los), "hi_min": min(his), "hi_max": max(his),
                     "n_excluding_zero": int(sum(h < 0 or l > 0 for l, h in zip(los, his)))})
    main = ci(d)
    out = pd.DataFrame(rows)
    out.insert(0, "quantity", "calibration error lam=1 minus lam=5 (paired)")
    out["estimate"], out["lo_run_seed"], out["hi_run_seed"] = main
    out.to_csv(TAB / "lambda_difference.csv", index=False)
    ver("statistics", "paired difference of calibration errors, lam=1 minus lam=5 (bp/day)", None,
        f"{main[0]:+.2f} [{main[1]:+.2f}, {main[2]:+.2f}]; {out.n_excluding_zero.sum()} of 100 robustness intervals exclude 0",
        "new", "exp2_counterfactuals_lam1/5", note="new analysis of archived logs")
    # seeds versus block lengths, from the existing robustness tables
    b = pd.read_csv(resolve("results/tables/bootstrap_sensitivity.csv"))
    pv = pd.read_csv(resolve("results/tables/predicted_vs_realized_sensitivity.csv"))
    split = []
    for lam in (1.0, 5.0):
        sb = b[(b.lam == lam) & (b.comparison == "optimal_voi - free_only") & (b.n_seeds == 20)]
        run = b[(b.lam == lam) & (b.comparison == "optimal_voi - free_only") & (b.n_seeds == 1)]
        split.append(_split(sb, run, lam, "Metric 1 exact - never buy"))
        for q in pv.quantity.unique():
            sp = pv[(pv.lam == lam) & (pv.quantity == q) & (pv.n_seeds == 20)]
            rp = pv[(pv.lam == lam) & (pv.quantity == q) & (pv.n_seeds == 1)]
            split.append(_split(sp, rp, lam, f"Metric 2 {q}"))
    s = pd.DataFrame(split)
    s.to_csv(TAB / "bootstrap_seeds_vs_blocks.csv", index=False)
    return out, s


def _split(seeds: pd.DataFrame, run: pd.DataFrame, lam, label):
    """Seed variation = widest within-block range of an endpoint; block variation = range of run-seed endpoints."""
    seed_lo = float((seeds.ci_lo_max_bp - seeds.ci_lo_min_bp).max())
    seed_hi = float((seeds.ci_hi_max_bp - seeds.ci_hi_min_bp).max())
    return {"lam": lam, "quantity": label,
            "seed_range_lo_max_over_blocks": seed_lo, "seed_range_hi_max_over_blocks": seed_hi,
            "block_range_lo_run_seed": float(run.ci_lo_bp.max() - run.ci_lo_bp.min()),
            "block_range_hi_run_seed": float(run.ci_hi_bp.max() - run.ci_hi_bp.min()),
            "lo_min_all": float(seeds.ci_lo_min_bp.min()), "hi_max_all": float(seeds.ci_hi_max_bp.max()),
            "n_excluding_zero_of_100": int(seeds.n_excluding_zero.sum())}


def random_reseeded(n_seeds: int = 200):
    """Repeat RANDOM's own coin flips (policy seeds), not only the bootstrap around one realized path."""
    from experiments.run_replay import POLICY_ORDER, prepare
    out = []
    for lam in (1.0, 5.0):
        cfg = with_overrides(load_config("configs/default.toml"), decision={"lam": lam})
        a, mask, sch, _ = prepare(cfg)
        ev = a.loc[mask].reset_index(drop=True)
        p = UtilityParams(lam=lam, tau=1e-4)
        model = sch.model_for(pd.Timestamp(ev.date.iloc[0]), 0)
        mom = {}
        for i, row in enumerate(ev.itertuples(index=False)):
            b0 = model.belief({"y0": row.free_forecast})
            bA, bB = b0.condition("A", row.rf_forecast), b0.condition("B", row.gb_forecast)
            bAB = bA.condition("B", row.gb_forecast)
            mom[i] = {(): b0.return_moments(), ("A",): bA.return_moments(), ("B",): bB.return_moments(),
                      ("A", "B"): bAB.return_moments()}
        lg = log(f"results/logs/exp1_lam{lam:g}_log.csv.gz")
        nb, rd = pol(lg, "free_only"), pol(lg, "random")
        r = ev.realized_return.to_numpy()
        k = POLICY_ORDER.index("random")
        ords = [pd.Timestamp(d).toordinal() for d in ev.date]
        res = []
        for s in [SEED] + list(range(n_seeds)):
            qp, net, nbuy = 0, np.empty(len(ev)), np.empty(len(ev), int)
            for i in range(len(ev)):
                rng = np.random.default_rng([s, k, ords[i]])
                rem, bought = ["A", "B"], []
                while rem:
                    if rng.random() >= 0.5:
                        break
                    bought.append(rem.pop(int(rng.integers(len(rem)))))
                key = tuple(sorted(bought))
                _, q = choose_position(*mom[i][key], qp, p)
                net[i] = q * r[i] - lam * q * q * r[i] ** 2 - 1e-4 * abs(q - qp) - 1e-5 * len(bought)
                nbuy[i] = len(bought)
                qp = q
            d = (net - nb.net_utility.to_numpy()) * BP
            if s == SEED:
                ver("RANDOM", f"lam={lam:g}: reseeding code reproduces the archived RANDOM path (max |net diff|)", 0.0,
                    float(np.abs(net - rd.net_utility.to_numpy()).max()), "archived", "exp1 log", tol=1e-15)
                continue
            c = mean_ci(d, block=BLOCK, n_boot=NBOOT, seed=SEED)
            res.append({"lam": lam, "policy_seed": s, "metric1_bp": c["estimate"], "lo": c["lo"], "hi": c["hi"],
                        "excludes_zero": bool(c["hi"] < 0 or c["lo"] > 0), "buy_share": float((nbuy > 0).mean())})
        out.append(pd.DataFrame(res))
    out = pd.concat(out, ignore_index=True)
    out.to_csv(TAB / "random_reseeded.csv", index=False)
    for lam, g in out.groupby("lam"):
        ver("RANDOM", f"lam={lam:g}: Metric 1 over {len(g)} policy seeds: median [2.5%, 97.5%]; share whose interval excludes 0",
            None, f"{g.metric1_bp.median():+.2f} [{g.metric1_bp.quantile(.025):+.2f}, {g.metric1_bp.quantile(.975):+.2f}]; "
                  f"{g.excludes_zero.mean():.0%}", "new", "random_reseeded.csv")
    return out


# ---------------------------------------------------------------------- new replays: tau, lam = 2, prices
def _ss_row(ss: pd.DataFrame) -> dict:
    pred = ss.pred_full_opt.mean() * BP
    real = ci(ss.real_full_opt * BP)
    err = ci((ss.real_full_opt - ss.pred_full_opt) * BP)
    return {"ss_buy_share": float((ss.buys_opt > 0).mean()), "ss_pos_changed": int((ss.q_opt != ss.q0).sum()),
            "ss_pos_changed_share": float((ss.q_opt != ss.q0).mean()), "m2_pred": pred,
            "m2_real": real[0], "m2_real_lo": real[1], "m2_real_hi": real[2],
            "m2_err": err[0], "m2_err_lo": err[1], "m2_err_hi": err[2],
            "greedy_exact_ss_pos_differ": int((ss.q_myo != ss.q_opt).sum())}


def _switch_share(x: pd.DataFrame) -> float:
    """Share of evaluation dates on which a policy's own-path position differs from its own previous position.

    Initial-flat convention: the previous position of the first test day is 0. A move from short to long counts as
    one switching date. The logged q_prev must equal the logged q of the day before (own-path chain)."""
    q, qp = x.q.to_numpy(int), x.q_prev.to_numpy(int)
    assert (qp == np.concatenate([[0], q[:-1]])).all(), "logged q_prev does not chain to the previous day's q"
    return float((q != qp).mean())


def _own_row(lg: pd.DataFrame, paired: pd.DataFrame | None = None) -> dict:
    nb, ex, gr = pol(lg, "free_only"), pol(lg, "optimal_voi"), pol(lg, "myopic_voi")
    m1 = ci((ex.net_utility - nb.net_utility) * BP)
    return {"own_exact_buy_share": float((ex.n_purchases > 0).mean()), "own_m1": m1[0], "own_m1_lo": m1[1], "own_m1_hi": m1[2],
            "never_buy_switch_share": _switch_share(nb), "exact_switch_share": _switch_share(ex),
            "never_buy_long": float((nb.q == 1).mean()),
            "never_buy_flat": float((nb.q == 0).mean()), "exact_long": float((ex.q == 1).mean()),
            "own_pos_differ_share": float((ex.q != nb.q).mean()),
            "greedy_exact_own_pos_differ": int((gr.q != ex.q).sum()),
            "greedy_exact_purchases_differ": int((gr.purchases.fillna("") != ex.purchases.fillna("")).sum())}


def new_replays():
    rows = []
    for lam in (1, 5):
        for tau in (0, 0.5, 1, 2):
            if tau == 1:
                lg = log(f"results/logs/exp1_lam{lam}_log.csv.gz")
                ss = log(f"results/checklist/samestart/ss_default_lam{lam}_samestart.csv.gz")
                src = "archived own path + rerun same start"
            else:
                lg = log(f"results/checklist/logs/tau{tau:g}_lam{lam}_ownpath_log.csv.gz")
                ss = log(f"results/checklist/samestart/tau{tau:g}_lam{lam}_samestart.csv.gz")
                src = "new"
            rows.append({"lam": lam, "tau_bp": tau, "source": src, **_own_row(lg), **_ss_row(ss)})
    tau = pd.DataFrame(rows)
    tau.to_csv(TAB / "tau_sweep.csv", index=False)
    lg = log("results/checklist/logs/lam2_ownpath_log.csv.gz")
    ss = log("results/checklist/samestart/lam2_samestart.csv.gz")
    lam2 = pd.DataFrame([{"lam": 2, "source": "new (exploratory)", **_own_row(lg), **_ss_row(ss)}])
    lam2.to_csv(TAB / "lam2.csv", index=False)
    rows = []
    for c in (0, 0.01, 0.03, 0.1, 0.3, 1):
        f = "ss_default_lam1" if c == 0.1 else f"price{c:g}_lam1"
        ss = log(f"results/checklist/samestart/{f}_samestart.csv.gz")
        rows.append({"price_bp": c, **_ss_row(ss)})
    price = pd.DataFrame(rows)
    price.to_csv(TAB / "price_q2.csv", index=False)
    r = tau[(tau.lam == 1) & (tau.tau_bp == 1)].iloc[0]
    ver("tau sweep", "tau=1 row reproduces Metric 1 exact (bp/day)", -3.36, r.own_m1, "archived", "exp1 log", tol=0.005)
    ver("tau sweep", "tau=1 row reproduces Metric 2 realized (bp/day)", -2.70, r.m2_real, "rerun", "ss_default", tol=0.005)
    for r in tau.itertuples():
        ver("tau sweep", f"lam={r.lam} tau={r.tau_bp:g}: switching dates, never buy / exact (% of 2984; logged q_prev "
            "chains to the previous q, first day from flat)", None,
            f"{r.never_buy_switch_share:.2%} / {r.exact_switch_share:.2%}",
            "archived" if r.tau_bp == 1 else "new", "exp1 log" if r.tau_bp == 1 else f"tau{r.tau_bp:g}_lam{r.lam} log")
    return tau, lam2, price


def q1_sweep():
    """Q1 at the default price and across the price sweep: purchase and position disagreements kept apart."""
    rows = []
    for lam in (1, 5):
        for c in (0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10):
            lg = log(f"results/logs/exp3_lam{lam}_c{c:g}_log.csv.gz")
            ex, gr = pol(lg, "optimal_voi"), pol(lg, "myopic_voi")
            pur = (gr.purchases.fillna("") != ex.purchases.fillna("")).to_numpy()
            rows.append({"lam": lam, "price_bp": c, "days": len(ex), "purchases_differ": int(pur.sum()),
                         "positions_differ": int((gr.q != ex.q).sum()),
                         "greedy_stops_exact_buys": int((pur & (gr.n_purchases < ex.n_purchases)).sum()),
                         "exact_buy_any": float((ex.n_purchases > 0).mean()), "exact_buy_both": float((ex.n_purchases == 2).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "q1_price_sweep.csv", index=False)
    d = out[out.price_bp == 0.1].set_index("lam")
    ver("Q1", "default price: purchase disagreement days lam=1 / lam=5", "1 / 8",
        f"{d.loc[1, 'purchases_differ']} / {d.loc[5, 'purchases_differ']}", "archived", "exp3 logs at 0.1 bp")
    ver("Q1", "price sweep: position disagreement days, all 16 runs", 0, int(out.positions_differ.sum()), "archived",
        "exp3 logs", tol=0)
    return out


def q1_new_tau():
    """Greedy versus exact at the new trading costs: every day on which their positions differ."""
    rows = []
    for lam in (1, 5):
        for tau in (0, 0.5, 2):
            lg = log(f"results/checklist/logs/tau{tau:g}_lam{lam}_ownpath_log.csv.gz")
            ex, gr = pol(lg, "optimal_voi"), pol(lg, "myopic_voi")
            ss = log(f"results/checklist/samestart/tau{tau:g}_lam{lam}_samestart.csv.gz")
            for hist, idx in (("own_path", np.flatnonzero(ex.q.to_numpy() != gr.q.to_numpy())),
                              ("same_start", np.flatnonzero(ss.q_opt.to_numpy() != ss.q_myo.to_numpy()))):
                for i in idx:
                    if hist == "own_path":
                        r = {"date": ex.date[i], "q_prev": ex.q_prev[i], "exact_bought": ex.purchases[i],
                             "greedy_bought": gr.purchases[i], "q_exact": ex.q[i], "q_greedy": gr.q[i],
                             "greedy_one_step_net_A": ex.voi_A_0[i], "greedy_one_step_net_B": ex.voi_B_0[i]}
                    else:
                        r = {"date": ss.date[i], "q_prev": ss.q_prev[i], "exact_bought": ss.purchases_opt[i],
                             "greedy_bought": ss.purchases_myo[i], "q_exact": ss.q_opt[i], "q_greedy": ss.q_myo[i],
                             "exact_predicted_advantage_bp": ss.pred_full_opt[i] * BP}
                    rows.append({"lam": lam, "tau_bp": tau, "history": hist, **r})
            pur = (gr.purchases.fillna("") != ex.purchases.fillna("")).to_numpy()
            rows.append({"lam": lam, "tau_bp": tau, "history": "own_path_count", "purchases_differ": int(pur.sum()),
                         "greedy_stops_exact_buys": int((pur & (gr.n_purchases < ex.n_purchases).to_numpy()).sum())})
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "q1_new_tau.csv", index=False)
    return out


def expanding_vs_fixed_calibration():
    """Paired difference of the Metric 2 calibration error, expanding minus fixed belief (lam = 1)."""
    fixed = log("results/tables/exp2_counterfactuals_lam1.csv.gz")
    ef = (fixed.real_full_opt - fixed.pred_full_opt).to_numpy() * BP
    rows = []
    for tag, label in (("diag_expanding", "shrinkage"), ("diag_expanding_sample", "sample covariance")):
        ss = log(f"results/checklist/samestart/ss_{tag}_samestart.csv.gz")
        assert (ss.date.to_numpy() == fixed.date.to_numpy()).all()
        e = (ss.real_full_opt - ss.pred_full_opt).to_numpy() * BP
        d = ci(e - ef)
        rows.append({"variant": label, "calib_error_expanding": e.mean(), "calib_error_fixed": ef.mean(),
                     "paired_diff": d[0], "lo": d[1], "hi": d[2]})
        ver("expanding belief", f"{label}: Metric 2 calibration error, expanding minus fixed (paired, bp/day)", None,
            f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]", "new", f"ss_{tag} vs exp2_counterfactuals_lam1")
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "expanding_vs_fixed_calibration.csv", index=False)
    return out


# ---------------------------------------------------------------------- forecast dispersion and simulated position changes
def forecast_dispersion():
    """Forecast spreads in the fit and test periods, and how often exact and never buy end in different positions under
    the fitted model (matched simulation) versus on the SPY test days. Positions depend on the forecasts only."""
    from experiments.run_replay import prepare
    a, eval_mask, _, _ = prepare(load_config("configs/default.toml"))
    a = a.assign(date=pd.to_datetime(a["date"]))
    fit = a[(a.date >= "1999-01-26") & (a.date <= "2014-12-31")]
    test = a.loc[eval_mask]
    cols = ["realized_return", "free_forecast", "rf_forecast", "gb_forecast"]
    rows = []
    zf = fit[cols].to_numpy() * BP
    for lab, d in (("fit", fit), ("test", test)):
        z = d[cols].to_numpy() * BP
        row = {"period": lab, "n": len(d)}
        for j, c in enumerate(cols):
            row[f"sd_{c}"] = z[:, j].std(ddof=1)
            row[f"mean_{c}"] = z[:, j].mean()
        for j, c in ((2, "rf_forecast"), (3, "gb_forecast")):  # residual of a paid forecast given y0, fit-period coefficients
            b = np.polyfit(zf[:, 1], zf[:, j], 1)
            res = z[:, j] - np.polyval(b, z[:, 1])
            row[f"resid_mean_{c}"], row[f"resid_sd_{c}"] = res.mean(), res.std(ddof=1)
        rows.append(row)
    fd = pd.DataFrame(rows)
    for k, d in ((0, fit), (1, test)):  # training-window length of the walk-forward forecast models behind each row
        yrs = (pd.to_datetime(d["train_end"]) - pd.to_datetime(d["train_start"])).dt.days / 365.25
        fd.loc[k, ["n_train_min", "n_train_max", "train_years_min", "train_years_max"]] = (
            d["n_train"].min(), d["n_train"].max(), yrs.min(), yrs.max())
    fd.to_csv(TAB / "forecast_dispersion.csv", index=False)
    ver("forecast dispersion", "training window of the forecast models (years), fit period -> test period", None,
        f"{fd.loc[0, 'train_years_min']:.1f}-{fd.loc[0, 'train_years_max']:.1f} -> "
        f"{fd.loc[1, 'train_years_min']:.1f}-{fd.loc[1, 'train_years_max']:.1f}", "archived", "forecast archive 4848ac43",
        note=f"n_train {int(fd.loc[0, 'n_train_min'])}-{int(fd.loc[0, 'n_train_max'])} -> "
             f"{int(fd.loc[1, 'n_train_min'])}-{int(fd.loc[1, 'n_train_max'])} rows")
    for c in cols[1:]:
        ver("forecast dispersion", f"sd of {c} (bp), fit -> test", None,
            f"{fd.loc[0, f'sd_{c}']:.1f} -> {fd.loc[1, f'sd_{c}']:.1f}", "archived", "forecast archive 4848ac43")
    ver("forecast dispersion", "mean residual of gb_forecast given y0 in the test period (fit coefficients, bp)", None,
        f"{fd.loc[1, 'resid_mean_gb_forecast']:.2f}", "archived", "forecast archive 4848ac43")
    out = []
    for lam, n_spy in ((1, None), (5, None)):
        ss = pd.read_csv(CK / "samestart" / f"ss_default_lam{lam}_samestart.csv.gz")
        spy = float((ss.q_opt != ss.q0).mean())
        p = CK / "simulation" / f"matched_simulation_reps_lam{lam}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        for e, g in d.groupby("experiment"):
            r = {"lam": lam, "experiment": e, "reps": len(g), "spy_pos_change_rate": spy,
                 "sim_min": g.pos_change_rate.min(), "sim_median": g.pos_change_rate.median(),
                 "sim_max": g.pos_change_rate.max(), "n_at_or_below_spy": int((g.pos_change_rate <= spy).sum())}
            hb = g[g.buy_rate >= 0.9]
            r["reps_buy_ge_90"] = len(hb)
            r["n_at_or_below_spy_buy_ge_90"] = int((hb.pos_change_rate <= spy).sum())
            r["min_buy_ge_90"] = hb.pos_change_rate.min() if len(hb) else np.nan
            out.append(r)
            ver("matched simulation", f"{e} lam={lam}: share of days with different positions, sim min/median/max vs SPY",
                None, f"{r['sim_min']:.3f}/{r['sim_median']:.3f}/{r['sim_max']:.3f} vs {spy:.3f}; "
                f"{r['n_at_or_below_spy']} of {len(g)} at or below; buy>=90%: {r['n_at_or_below_spy_buy_ge_90']} of {len(hb)}",
                "new", p.name)
    pd.DataFrame(out).to_csv(TAB / "simulation_position_changes.csv", index=False)


# ---------------------------------------------------------------------- robustness sweep for the newer intervals
def _sweep(x):
    """100 robustness intervals (blocks 5/10/21/42/63 x seeds 0..19) of the mean of a daily series."""
    x = np.asarray(x, float)
    los, his = [], []
    for block in (5, 10, 21, 42, 63):
        for s in range(20):
            c = mean_ci(x, block=block, n_boot=NBOOT, seed=s)
            los.append(c["lo"]), his.append(c["hi"])
    los, his = np.array(los), np.array(his)
    est, lo, hi = ci(x)
    return {"estimate": est, "lo_run": lo, "hi_run": hi, "lo_min": los.min(), "hi_max": his.max(),
            "n_excluding_zero": int(((his < 0) | (los > 0)).sum())}


def robustness_new():
    """Robustness intervals for the checklist results whose 95% interval is quoted in the report."""
    series = {}
    def err(tag):
        ss = pd.read_csv(CK / "samestart" / f"{tag}_samestart.csv.gz")
        return (ss.real_full_opt - ss.pred_full_opt).to_numpy() * BP, ss
    for tag in ("tau0_lam1", "tau0.5_lam1", "tau2_lam1", "price0_lam1", "price0.01_lam1", "price0.03_lam1",
                "price0.3_lam1", "price1_lam1", "ss_fit2000_lam1", "ss_diag_expanding", "ss_diag_expanding_sample", "lam2"):
        e, ss = err(tag)
        series[f"Metric 2 realized - predicted: {tag}"] = e
        if tag.startswith("price"):
            series[f"Metric 2 realized gain: {tag}"] = ss.real_full_opt.to_numpy() * BP
    def m1(lg):
        ex, nb = pol(lg, "optimal_voi"), pol(lg, "free_only")
        return (ex.net_utility - nb.net_utility).to_numpy() * BP
    series["Metric 1: lam2"] = m1(log(CK / "logs" / "lam2_ownpath_log.csv.gz"))
    for c in ("0.3", "1"):
        series[f"Metric 1: price {c} bp (exp3)"] = m1(log(f"results/logs/exp3_lam1_c{c}_log.csv.gz"))
    series["Metric 1: last 2000 fit days (exp4)"] = m1(log("results/logs/exp4_lam1_n2000_log.csv.gz"))
    # reference policies (constant positions), built exactly as experiments/reference_rows.py builds them
    from experiments.reference_rows import load as _rr_load, with_constant_policies
    e1, params, _ = _rr_load("exp1_lam1")
    full = with_constant_policies(e1, params)
    for a_, b_ in (("optimal_voi", "always_long"), ("always_flat", "free_only")):
        series[f"exp1 lam1: {a_} - {b_}"] = (pol(full, a_).net_utility - pol(full, b_).net_utility).to_numpy() * BP
    fixed = log("results/tables/exp2_counterfactuals_lam1.csv.gz")
    ef = (fixed.real_full_opt - fixed.pred_full_opt).to_numpy() * BP
    fx = pol(log("results/logs/exp1_lam1_log.csv.gz"), "optimal_voi")
    for tag in ("diag_expanding", "diag_expanding_sample"):
        e, _ = err(f"ss_{tag}")
        series[f"paired calibration change, expanding - fixed: {tag}"] = e - ef
        ex = pol(log(f"results/logs/{tag}_log.csv.gz"), "optimal_voi")
        series[f"paired exact(expanding) - exact(fixed), own path: {tag}"] = (ex.net_utility - fx.net_utility).to_numpy() * BP
    rows = []
    for k, x in series.items():
        r = {"quantity": k, **_sweep(x)}
        rows.append(r)
        ver("robustness", k, None, f"{r['estimate']:+.2f} [{r['lo_run']:+.2f}, {r['hi_run']:+.2f}]; "
            f"{r['n_excluding_zero']} of 100 exclude 0; range [{r['lo_min']:+.2f}, {r['hi_max']:+.2f}]", "new",
            "checklist samestart/logs and archived logs")
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "robustness_new.csv", index=False)
    return out


def metric1_gap_by_subperiod():
    """Report Table VII: running sum at lam=1 of exact minus never buy (own path), by sub-period."""
    lg = log("results/logs/exp1_lam1_log.csv.gz")
    ex, nb = pol(lg, "optimal_voi"), pol(lg, "free_only")
    assert (ex.date.to_numpy() == nb.date.to_numpy()).all()
    d = (ex.net_utility.to_numpy() - nb.net_utility.to_numpy()) * BP
    y = ex.date.dt.year.to_numpy()
    for lab, m, tgt in (("2015-2019", y <= 2019, -1202), ("2020", y == 2020, -2796), ("2021", y == 2021, -342),
                        ("2022 on", y >= 2022, -5678), ("all test days", y > 0, -10018)):
        ver("loss decomposition", f"lam=1 Metric 1 running sum of exact - never buy, {lab} (bp)", tgt,
            round(float(d[m].sum()), 2), "archived", "exp1_lam1 log", tol=0.5, note="target = printed Table VII value")


def inverse_portfolio_checks():
    """Appendix F targets from the authors' checklist, read from experiments/inverse_replay.py outputs."""
    inv = resolve("results/local_inverse")
    if not (inv / "results.csv").exists():
        return
    res, alp = pd.read_csv(inv / "results.csv"), pd.read_csv(inv / "alpha.csv")
    sub, tim = pd.read_csv(inv / "subperiods.csv"), pd.read_csv(inv / "timing.csv")

    def row(df, lam, strategy, history=None):
        m = (df.lam == lam) & (df.strategy == strategy)
        if history is not None:
            m &= df.history == history
        r = df[m]
        assert len(r) == 1, (lam, strategy, history)
        return r.iloc[0]

    src, prov = "results/local_inverse", "archived"
    cap, bh, nb = (row(res, 1.0, k, "own_path") for k in ("capped_disagreement", "buy_and_hold", "never_buy"))
    checks = [("capped, own path, lam=1: net bp/day", 2.85, cap.net_bp, 0.005, ""),
              ("capped, own path, lam=1: SPY beta", 0.07, cap.beta, 0.005, ""),
              ("capped, own path, lam=1: mean daily turnover", 0.123, cap.mean_turnover, 0.0005, ""),
              ("capped, own path, lam=1: mean signed exposure", -0.043, cap.mean_signed_exposure, 0.0005, ""),
              ("capped, own path, lam=1: annualized Sharpe", 0.80, cap.sharpe_ann, 0.005, ""),
              ("buy and hold: annualized Sharpe", 0.81, bh.sharpe_ann, 0.005, ""),
              ("capped, own path, lam=1: RMS SPY move on long days (bp)", 127, cap.rms_move_long_bp, 0.5,
               "target = printed App. F value"),
              ("capped, own path, lam=1: RMS SPY move on short days (bp)", 83, cap.rms_move_short_bp, 0.5,
               "target = printed App. F value"),
              ("never buy, own path, lam=1: net bp/day", 5.44, nb.net_bp, 0.005,
               "printed 5.43 is the correct rounding: the earlier saved result was the same 5.434766 and already "
               "charged the 1 bp entry from flat; the 5.44 target was misrounded")]
    a = row(alp, 1.0, "capped_disagreement", "own_path")
    checks += [("capped, own path, lam=1: intercept bp/day", 2.45, a.alpha_bp, 0.005, ""),
               ("capped, own path, lam=1: intercept 95% low", 0.39, a.alpha_lo_bp, 0.005, ""),
               ("capped, own path, lam=1: intercept 95% high", 4.58, a.alpha_hi_bp, 0.005, "")]
    for per, tgt in (("2015-2019", 0.96), ("2020", 7.77), ("2021", 1.21), ("2022 on", 4.11)):
        r = sub[(sub.lam == 1.0) & (sub.history == "own_path") & (sub.period == per)].iloc[0]
        checks.append((f"capped, own path, lam=1: net bp/day {per}", tgt, r.net_bp, 0.005, ""))
    ss = row(res, 1.0, "capped_disagreement", "same_start")
    a = row(alp, 1.0, "capped_disagreement", "same_start")
    checks += [("capped, same start, lam=1: net bp/day", 2.08, ss.net_bp, 0.005, ""),
               ("capped, same start, lam=1: intercept bp/day", 1.72, a.alpha_bp, 0.005, ""),
               ("capped, same start, lam=1: intercept 95% low", 0.32, a.alpha_lo_bp, 0.005, ""),
               ("capped, same start, lam=1: intercept 95% high", 3.28, a.alpha_hi_bp, 0.005, ""),
               ("capped, own path, lam=5: net bp/day", -0.25, row(res, 5.0, "capped_disagreement", "own_path").net_bp,
                0.005, "value -0.24497 rounds to -0.24 (printed in App. F); the -0.25 target rounds twice")]
    for q, tgt, val, tol, note in checks:
        ver("disagreement portfolio", q, tgt, round(float(val), 5), prov, src, tol=tol, note=note)
    t = row(tim, 1.0, "capped_disagreement")
    ver("disagreement portfolio", "timing, capped lam=1: scored signal dates (next open to the following open)", None,
        int(t.n_scored_signal_dates), "new", src,
        note=f"of {int(t.n_signal_dates)} signal dates; unscored: {t.unscored_signal_dates} (exit open after the last "
             f"price date {t.last_price_date_in_file})")
    ver("disagreement portfolio", "timing, capped lam=1: first signal / final signal / final entry / final exit", None,
        f"{t.first_signal_date} / {t.final_signal_date} / {t.final_entry_date} / {t.final_exit_date}", "new", src,
        note="per-date rows in next_open_dates_lam1.csv; the SPY regression uses the same scored dates")
    for q, val in (("timing, capped lam=1: overnight gross bp/day", t.overnight_gross_bp),
                   ("timing, capped lam=1: next-session gross bp/day", t.session_gross_bp),
                   ("timing, capped lam=1: next-open net bp/day (slip 0/1/2 bp)",
                    f"{t.next_open_net_bp_slip0:+.2f} / {t.next_open_net_bp_slip1:+.2f} / {t.next_open_net_bp_slip2:+.2f}"),
                   ("timing, capped lam=1: next-open intercept",
                    f"{t.next_open_alpha_bp:+.2f} [{t.next_open_alpha_lo_bp:+.2f}, {t.next_open_alpha_hi_bp:+.2f}]")):
        ver("disagreement portfolio", q, None, val if isinstance(val, str) else round(float(val), 3), "new", src,
            note="open prices from the local download of 2026-11-15 22:13 UTC (CI's was 2026-11-16 05:49 UTC)")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    q1_sweep()
    q1_new_tau()
    expanding_vs_fixed_calibration()
    published_join()
    same_start_checks()
    calibration_window()
    expanding_belief()
    zero_price_stops()
    worked_example()
    stats_checks()
    new_replays()
    random_reseeded()
    forecast_dispersion()
    robustness_new()
    metric1_gap_by_subperiod()
    inverse_portfolio_checks()
    sim = CK / "simulation" / "matched_simulation_summary.csv"
    if sim.exists():
        for r in pd.read_csv(sim).itertuples():
            ver("matched simulation", f"{r.experiment} lam={r.lam:g}: share of {r.reps} reps with error <= {r.observed_error_bp:.2f}",
                None, f"{r.share_at_or_below_observed:.3f} ({r.n_at_or_below}); error sd {r.error_sd_bp:.2f}", "new",
                "matched_simulation_summary.csv")
    v = pd.DataFrame(VER)
    v.to_csv(CK / "verification.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 90, "display.max_rows", 500):
        print(v[["item", "quantity", "target", "value", "status", "provenance"]].to_string(index=False))


if __name__ == "__main__":
    main()
