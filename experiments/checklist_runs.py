"""Replays added for the final-report checklist (December 2026). Archived results are not touched.

    nice -n 19 python -m experiments.checklist_runs --workers 3            # all jobs
    python -m experiments.checklist_runs --only ss_default_lam1 --max-dates 20   # smoke

Jobs (outputs under results/checklist/):
  ss_default_lam{1,5}     same-start rerun with the current code from the archived exp1 own-path logs:
                          a direct count of changed positions and a check against exp2_counterfactuals
  tau{0,0.5,2}_lam{1,5}   transaction-cost check: own-path replay (never buy, greedy, exact) + same-start
  lam2                    exploratory intermediate risk weight (tau = 1 bp, price 0.1 bp): own path + same start
  price{c}_lam1           same-start predicted and realized gain at other forecast prices, from the archived
                          exp3 own-path logs of never buy (Q2 price robustness)
  ss_fit{n}_lam1          Metric 2 for the fitting-window variants (most recent n fit days), from the archived
                          exp4 own-path logs of never buy
  ss_diag_expanding[_sample]  Metric 2 for the expanding belief (refit every 21 dates), from the archived
                          diagnostic own-path logs of never buy
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

from experiments.run_replay import _git_commit, _sha256, make_policies, prepare, run, settings_from_cfg
from src.config import config_hash, load_config, resolve, with_overrides
from src.same_start import baseline_q_prev, same_start_full, same_start_summary

OUT = resolve("results/checklist")
OWN_POLICIES = ("free_only", "myopic_voi", "optimal_voi")


def jobs_all() -> list[dict]:
    jobs = []
    for lam in (1.0, 5.0):
        for tau_bp in (0.0, 0.5, 2.0):
            jobs.append({"tag": f"tau{tau_bp:g}_lam{lam:g}", "decision": {"lam": lam, "tau": tau_bp * 1e-4},
                         "own_path": True})
    jobs.append({"tag": "lam2", "decision": {"lam": 2.0}, "own_path": True})
    for lam in (1.0, 5.0):
        jobs.append({"tag": f"ss_default_lam{lam:g}", "decision": {"lam": lam}, "own_path": False,
                     "baseline_log": f"results/logs/exp1_lam{lam:g}_log.csv.gz"})
    for c_bp in (0.0, 0.01, 0.03, 0.3, 1.0):
        jobs.append({"tag": f"price{c_bp:g}_lam1", "decision": {"lam": 1.0, "cost_A": c_bp * 1e-4, "cost_B": c_bp * 1e-4},
                     "own_path": False, "baseline_log": f"results/logs/exp3_lam1_c{c_bp:g}_log.csv.gz"})
    for tag, method in (("diag_expanding", "ledoit_wolf"), ("diag_expanding_sample", "sample")):
        jobs.append({"tag": f"ss_{tag}", "decision": {"lam": 1.0}, "belief": {"mode": "expanding", "method": method},
                     "own_path": False, "baseline_log": f"results/logs/{tag}_log.csv.gz"})
    for n in (250, 500, 1000, 2000):
        jobs.append({"tag": f"ss_fit{n}_lam1", "decision": {"lam": 1.0}, "belief": {"mode": "fixed", "calibration_days": n},
                     "own_path": False, "baseline_log": f"results/logs/exp4_lam1_n{n}_log.csv.gz"})
    return jobs


def run_job(job: dict, max_dates: int = 0) -> dict:
    t0 = time.time()
    cfg = with_overrides(load_config("configs/default.toml"), decision=job["decision"], belief=job.get("belief", {}))
    tag = job["tag"]
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "samestart").mkdir(parents=True, exist_ok=True)
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    archive, eval_mask, schedule, info = prepare(cfg)
    if max_dates:
        idx = np.flatnonzero(eval_mask)[:max_dates]
        eval_mask = np.zeros_like(eval_mask)
        eval_mask[idx] = True
    manifest = {"tag": tag, "job": job, "config": cfg, "config_hash": config_hash(cfg), "data": info,
                "git_commit_base": _git_commit(), "script_sha256": _sha256(Path(__file__)),
                "same_start_sha256": _sha256(resolve("src/same_start.py")), "max_dates": max_dates}
    if job["own_path"]:
        log, summary, paired, _ = run(cfg, tag=tag, max_dates=max_dates, policy_names=OWN_POLICIES, save=False,
                                      progress_every=0)
        log.to_csv(OUT / "logs" / f"{tag}_ownpath_log.csv.gz", index=False)
        summary.to_csv(OUT / "logs" / f"{tag}_ownpath_summary.csv")
        paired.to_csv(OUT / "logs" / f"{tag}_ownpath_paired.csv", index=False)
        base_log = log
    else:
        base_log = pd.read_csv(resolve(job["baseline_log"]), parse_dates=["date"])
        manifest["baseline_log_sha256"] = _sha256(resolve(job["baseline_log"]))
    ev = archive.loc[eval_mask].reset_index(drop=True)
    qp = baseline_q_prev(base_log, ev["date"], baseline="free_only", check_chain=not max_dates)
    settings = settings_from_cfg(cfg)
    opt, myo = make_policies(cfg, ("optimal_voi", "myopic_voi"))
    cf = same_start_full(ev, schedule, qp, settings, (opt, myo), names=("opt", "myo"))
    # never buy's same-start position must be its own-path position (same q_prev, same belief, no purchase)
    nb = base_log.loc[base_log.policy == "free_only"].set_index("date")["q"].reindex(pd.to_datetime(cf["date"]))
    manifest["never_buy_same_start_equals_own_path"] = bool((nb.to_numpy() == cf["q0"].to_numpy()).all())
    cf.to_csv(OUT / "samestart" / f"{tag}_samestart.csv.gz", index=False)
    manifest["same_start_counts"] = same_start_summary(cf, "opt")
    manifest["runtime_seconds"] = time.time() - t0
    with open(OUT / "manifests" / f"{tag}.json", "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    return {"tag": tag, "runtime_s": manifest["runtime_seconds"], **manifest["same_start_counts"]}


def _star(a):
    return run_job(*a)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-dates", type=int, default=0)
    args = ap.parse_args(argv)
    jobs = jobs_all()
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        jobs = [j for j in jobs if j["tag"] in keep]
    if args.workers <= 1:
        res = [run_job(j, args.max_dates) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(_star, [(j, args.max_dates) for j in jobs]))
    print(pd.DataFrame(res).to_string(index=False))


if __name__ == "__main__":
    main()
