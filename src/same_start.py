"""Same-start comparison (report Metric 2): exact and greedy against never buy from one previous position.

On each evaluation date every arm starts from the position that the baseline policy (``free_only``,
called NEVER BUY in the report) held at the previous close on its own path. The arms differ only in
that day's purchases and the final position chosen after them, so the comparison isolates each day's
purchases from earlier differences in position.

Two rules make the comparison auditable:

* ``baseline_q_prev`` requires exactly one baseline record per evaluation date. A missing log, a
  missing date or a duplicated date raises; nothing is filled in with ``q_prev = 0``. (The replay at
  commit c12c64a used ``dict.get(date, 0)``, which would have filled a missing date silently.)
* ``same_start_full`` logs the final position of every arm, so "days on which the position changed"
  is counted directly from positions and kept separate from "days with a purchase".
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.utility import UtilityParams, choose_position


def baseline_q_prev(log: pd.DataFrame | None, dates: Sequence, baseline: str = "free_only",
                    check_chain: bool = True, q_prev0: int = 0) -> np.ndarray:
    """Previous position of ``baseline`` on each date in ``dates``, from its own-path replay log.

    Raises FileNotFoundError when ``log`` is None and ValueError when the baseline has no record, a
    duplicated record or a missing record for any requested date, or (with ``check_chain``) when its
    logged path is not a chain (each q_prev must equal the previous day's q, the first one ``q_prev0``).
    """
    if log is None:
        raise FileNotFoundError("the same-start comparison needs the baseline policy's own-path replay log")
    b = log.loc[log["policy"] == baseline, ["date", "q_prev", "q"]].copy()
    if b.empty:
        raise ValueError(f"the log has no records of the baseline policy {baseline!r}")
    b["date"] = pd.to_datetime(b["date"])
    dup = b["date"][b["date"].duplicated()]
    if len(dup):
        raise ValueError(f"the baseline log has {len(dup)} duplicated date(s), first {pd.Timestamp(dup.iloc[0]).date()}")
    b = b.sort_values("date").set_index("date")
    want = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    missing = want.difference(b.index)
    if len(missing):
        raise ValueError(f"the baseline log has no record for {len(missing)} evaluation date(s), "
                         f"first {missing[0].date()}")
    if check_chain:
        qp, q = b["q_prev"].to_numpy(), b["q"].to_numpy()
        if qp[0] != q_prev0 or not np.array_equal(qp[1:], q[:-1]):
            raise ValueError("the baseline log is not one own-path chain (q_prev[t] != q[t-1])")
    out = b["q_prev"].reindex(want).to_numpy()
    if not np.isin(out, (-1, 0, 1)).all():
        raise ValueError("baseline q_prev outside {-1, 0, 1}")
    return out.astype(int)


def same_start_full(ev: pd.DataFrame, schedule, q_prev: np.ndarray, settings, policies: Sequence,
                    names: Sequence[str] = ("opt", "myo")) -> pd.DataFrame:
    """Run each policy in ``policies`` from ``q_prev[i]`` on evaluation row i; never buy is the reference.

    ``ev``: evaluation rows of the archive; ``schedule``: the BeliefSchedule of the replay; ``settings``:
    ReplaySettings. One output row per date with, for never buy (suffix 0) and each arm (suffix _<name>):
    the final position, the utility components (direction q r, quadratic penalty lam q^2 r^2, turnover
    cost tau |q - q_prev|) and the prices paid, plus the arm's predicted gain (exact plan value minus
    G(b0), when the policy reports one) and realized gain (net utility minus never buy's).
    """
    from src.policies import ForecastVault, run_episode

    if len(q_prev) != len(ev):
        raise ValueError("q_prev must have one entry per evaluation row")
    p: UtilityParams = settings.params
    setup = settings.setup
    recs = []
    for i, row in enumerate(ev.itertuples(index=False)):
        t = pd.Timestamp(row.date)
        qp = int(q_prev[i])
        b0 = schedule.model_for(t, i).belief({"y0": float(row.free_forecast)})
        G0, q0 = choose_position(*b0.return_moments(), qp, p)
        r = float(row.realized_return)
        rec = {"date": t, "q_prev": qp, "G0": G0, "q0": q0, "m0": b0.mean, "v0": b0.var, "realized_return": r,
               "dir0": q0 * r, "quad0": p.lam * q0 * q0 * r * r, "tc0": p.tau * abs(q0 - qp)}
        u0 = rec["dir0"] - rec["quad0"] - rec["tc0"]
        for name, pol in zip(names, policies):
            vault = ForecastVault({"A": float(row.rf_forecast), "B": float(row.gb_forecast)}, dict(settings.costs))
            ep = run_episode(pol, b0, vault, setup, qp, np.random.default_rng(0))
            q = int(ep.q)
            d, quad, tc, fee = q * r, p.lam * q * q * r * r, p.tau * abs(q - qp), float(ep.total_cost)
            rec.update({f"q_{name}": q, f"purchases_{name}": ">".join(ep.purchases), f"buys_{name}": len(ep.purchases),
                        f"dir_{name}": d, f"quad_{name}": quad, f"tc_{name}": tc, f"fee_{name}": fee,
                        f"real_full_{name}": (d - quad - tc - fee) - u0})
            if ep.initial_predicted_value is not None:
                rec[f"pred_full_{name}"] = float(ep.initial_predicted_value) - G0
        recs.append(rec)
    return pd.DataFrame(recs)


def same_start_summary(cf: pd.DataFrame, name: str = "opt") -> dict:
    """Counts kept apart: dates with a purchase vs dates on which the final position changed."""
    n = len(cf)
    bought = cf[f"buys_{name}"].to_numpy() > 0
    changed = cf[f"q_{name}"].to_numpy() != cf["q0"].to_numpy()
    return {"n_dates": n, "n_dates_with_purchase": int(bought.sum()), "frac_dates_with_purchase": float(bought.mean()),
            "n_position_changed": int(changed.sum()), "frac_position_changed": float(changed.mean())}
