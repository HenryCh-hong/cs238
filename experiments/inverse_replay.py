"""Exploratory follow-up: inverse and disagreement portfolios built from archived replay decisions.

    python -m experiments.inverse_replay            # writes results/local_inverse/*.csv

No forecast model is retrained and no planner is rerun: positions come from the archived own-path logs
(results/logs/exp1_lam{1,5}_log.csv.gz, replay commit c12c64a) and from the same-start rerun
(results/checklist/samestart/ss_default_lam{1,5}_samestart.csv.gz). The original SPY test period is
discovery data for this extension; nothing here is a held-out test of these rules.

Positions (decided at the close of day t, held to the close of t+1, return r_{t+1}):
  q_N  never buy;  q_E  exact
  inverse exact            -q_E
  uncapped disagreement     q_N - q_E                   (can reach +-2)
  capped disagreement       sign(q_N - q_E)
  long-only disagreement    +1 if q_N = +1 and q_E = 0, else 0
Position histories:
  own path    each underlying policy carries its own previous position (Metric 1 logs)
  same start  exact is evaluated from never buy's previous position (Metric 2 rerun)
In both, a derived portfolio pays turnover on ITS OWN holdings, |h_t - h_{t-1}|, starting flat.

Accounting (original-replication assumptions):
  * 1 bp per unit of turnover; zero cash yield; zero borrowing cost for shorts or the 2x uncapped leg.
  * Every portfolio that needs exact's action pays exact's forecast purchases that day (0.1 bp each),
    including days on which it ends flat.
  * gross = h r; net = gross - turnover cost - forecast fees; utility = net - lam h^2 r^2.
  * Fill at the same close whose price and volume the features use (not executable as stated).
Executable-timing check: r_{t+1} is split into the overnight leg (close t -> open t+1) and the next
session (open t+1 -> close t+1), and the rules are re-scored with entry at the next open (open t+1 ->
open t+2), extra slippage of 0, 1 or 2 bp per unit of turnover on top of the 1 bp cost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import resolve
from src.evaluation import block_bootstrap

OUT = resolve("results/local_inverse")
TAU, LAMS, SEED, BLOCK, NBOOT = 1e-4, (1.0, 5.0), 20261115, 21, 2000
BP = 1e4


def _positions(qn: np.ndarray, qe: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "buy_and_hold": np.ones_like(qn),
        "never_buy": qn,
        "exact": qe,
        "inverse_exact": -qe,
        "uncapped_disagreement": qn - qe,
        "capped_disagreement": np.sign(qn - qe),
        "long_only_disagreement": ((qn == 1) & (qe == 0)).astype(int),
    }


USES_EXACT = {"exact", "inverse_exact", "uncapped_disagreement", "capped_disagreement", "long_only_disagreement"}


def score(h: np.ndarray, r: np.ndarray, fees: np.ndarray, lam: float, slip: float = 0.0) -> dict[str, np.ndarray]:
    h = h.astype(float)
    turn = np.abs(np.diff(np.concatenate([[0.0], h])))
    gross = h * r
    net = gross - (TAU + slip) * turn - fees
    return {"gross": gross, "net": net, "util": net - lam * h * h * r * r, "turnover": turn, "h": h}


def metrics(s: dict, r_mkt: np.ndarray) -> dict:
    net = s["net"]
    w = np.cumprod(1.0 + net)
    dd = w / np.maximum.accumulate(np.concatenate([[1.0], w]))[1:] - 1.0
    X = np.column_stack([np.ones_like(r_mkt), r_mkt])
    a, b = np.linalg.lstsq(X, net, rcond=None)[0]
    return {"gross_bp": s["gross"].mean() * BP, "net_bp": net.mean() * BP, "utility_bp": s["util"].mean() * BP,
            "sharpe_ann": net.mean() / net.std(ddof=1) * np.sqrt(252), "max_drawdown": dd.min(),
            "mean_signed_exposure": s["h"].mean(), "mean_abs_exposure": np.abs(s["h"]).mean(),
            "mean_turnover": s["turnover"].mean(), "beta": b, "alpha_bp": a * BP,
            # root-mean-square market move on long and on short days (explains beta vs mean signed exposure)
            "rms_move_long_bp": _rms(r_mkt[s["h"] > 0]), "rms_move_short_bp": _rms(r_mkt[s["h"] < 0])}


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x)) * BP) if len(x) else float("nan")


def _intercept(y, x):
    X = np.column_stack([np.ones_like(x), x])
    return float(np.linalg.lstsq(X, y, rcond=None)[0][0])


def alpha_ci(net, r_mkt) -> dict:
    ci = block_bootstrap([net * BP, r_mkt], _intercept, block=BLOCK, n_boot=NBOOT, seed=SEED)
    return {"alpha_bp": ci["estimate"], "alpha_lo_bp": ci["lo"], "alpha_hi_bp": ci["hi"]}


def load_inputs(lam: float):
    lg = pd.read_csv(resolve(f"results/logs/exp1_lam{lam:g}_log.csv.gz"), parse_dates=["date"])
    nb = lg[lg.policy == "free_only"].sort_values("date").reset_index(drop=True)
    ex = lg[lg.policy == "optimal_voi"].sort_values("date").reset_index(drop=True)
    assert (nb["date"].to_numpy() == ex["date"].to_numpy()).all() and len(nb) == 2984
    ss = pd.read_csv(resolve(f"results/checklist/samestart/ss_default_lam{lam:g}_samestart.csv.gz"), parse_dates=["date"])
    assert (ss["date"].to_numpy() == nb["date"].to_numpy()).all()
    assert (ss["q0"].to_numpy() == nb["q"].to_numpy()).all(), "same-start never buy must equal its own path"
    r = nb["realized_return"].to_numpy(float)
    return {"date": nb["date"], "r": r,
            "own": (nb["q"].to_numpy(int), ex["q"].to_numpy(int), ex["acquisition_cost"].to_numpy(float)),
            "same": (ss["q0"].to_numpy(int), ss["q_opt"].to_numpy(int), ss["fee_opt"].to_numpy(float))}


def open_legs(dates: pd.Series, r_archive: np.ndarray) -> pd.DataFrame:
    """Overnight and next-session legs of r_{t+1} and the open-to-open return from open t+1 to open t+2."""
    px = pd.read_csv(resolve("data/raw/SPY_daily.csv"), parse_dates=["Date"]).set_index("Date")
    f = px["Adj Close"] / px["Close"]
    ao, ac = px["Open"] * f, px["Adj Close"]
    nxt = ac.index.to_series().shift(-1)
    df = pd.DataFrame({"date": pd.to_datetime(dates)})
    d = df["date"]
    t1 = nxt.reindex(d).to_numpy()
    t2 = nxt.reindex(pd.DatetimeIndex(t1)).to_numpy()
    c_t, o_1, c_1 = ac.reindex(d).to_numpy(), ao.reindex(pd.DatetimeIndex(t1)).to_numpy(), ac.reindex(pd.DatetimeIndex(t1)).to_numpy()
    o_2 = ao.reindex(pd.DatetimeIndex(t2)).to_numpy()
    df["entry_date"], df["exit_date"] = pd.DatetimeIndex(t1), pd.DatetimeIndex(t2)  # next open, the open after
    df["entry_open"], df["exit_open"] = o_1, o_2
    df["overnight"] = o_1 / c_t - 1.0
    df["session"] = c_1 / o_1 - 1.0
    df["close_to_close_local"] = c_1 / c_t - 1.0
    df["open_to_open"] = o_2 / o_1 - 1.0
    df["r_archive"] = r_archive
    return df


def open_last_date() -> str:
    px = pd.read_csv(resolve("data/raw/SPY_daily.csv"), parse_dates=["Date"])
    return str(px["Date"].max().date())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, sub, timing, alphas = [], [], [], []
    for lam in LAMS:
        inp = load_inputs(lam)
        r, dates = inp["r"], inp["date"]
        for conv in ("own", "same"):
            qn, qe, fee_e = inp[conv]
            for name, h in _positions(qn, qe).items():
                fees = fee_e if name in USES_EXACT else np.zeros_like(r)
                s = score(h, r, fees, lam)
                rows.append({"lam": lam, "history": "own_path" if conv == "own" else "same_start", "strategy": name,
                             **metrics(s, r), "n_days": len(r)})
                if name in ("capped_disagreement", "uncapped_disagreement", "long_only_disagreement", "buy_and_hold"):
                    alphas.append({"lam": lam, "history": rows[-1]["history"], "strategy": name, **alpha_ci(s["net"], r)})
                if name == "capped_disagreement":
                    yrs = dates.dt.year.to_numpy()
                    for lab, m in (("2015-2019", yrs <= 2019), ("2020", yrs == 2020), ("2021", yrs == 2021),
                                   ("2022 on", yrs >= 2022)):
                        sub.append({"lam": lam, "history": rows[-1]["history"], "strategy": name, "period": lab,
                                    "n_days": int(m.sum()), "net_bp": s["net"][m].mean() * BP,
                                    "gross_bp": s["gross"][m].mean() * BP})
        # executable-timing check on the own path
        legs = open_legs(dates, r)
        ok = np.isfinite(legs[["overnight", "session", "open_to_open"]]).all(axis=1).to_numpy()
        # every scored signal has an entry and an exit open on the two trading days after it
        sc = legs[ok]
        assert (sc.entry_date > sc.date).all() and (sc.exit_date > sc.entry_date).all()
        assert (sc.entry_open > 0).all() and (sc.exit_open > 0).all()
        legs.assign(scored=ok)[["date", "entry_date", "exit_date", "entry_open", "exit_open", "scored"]].rename(
            columns={"date": "signal_date"}).to_csv(OUT / f"next_open_dates_lam{lam:g}.csv", index=False)
        dates_info = {"n_signal_dates": len(legs), "n_scored_signal_dates": int(ok.sum()),
                      "first_signal_date": sc.date.min().date(), "final_signal_date": sc.date.max().date(),
                      "final_entry_date": sc.entry_date.max().date(), "final_exit_date": sc.exit_date.max().date(),
                      "unscored_signal_dates": ";".join(str(x.date()) for x in legs.date[~ok]),
                      "last_price_date_in_file": open_last_date()}
        qn, qe, fee_e = inp["own"]
        for name, h in _positions(qn, qe).items():
            fees = fee_e if name in USES_EXACT else np.zeros_like(r)
            hh = h.astype(float)
            base = score(h, r, fees, lam)
            rec = {"lam": lam, "strategy": name, "n_days_all_legs": int(ok.sum()), **dates_info,
                   "max_abs_local_vs_archive_return_bp": float(np.nanmax(np.abs(legs["close_to_close_local"] - r)) * BP),
                   "close_to_close_net_bp": base["net"].mean() * BP,
                   "overnight_gross_bp": np.nanmean(hh * legs["overnight"].to_numpy()) * BP,
                   "session_gross_bp": np.nanmean(hh * legs["session"].to_numpy()) * BP}
            for slip_bp in (0.0, 1.0, 2.0):
                ex_ret = np.where(ok, legs["open_to_open"].to_numpy(), 0.0)
                s = score(h, ex_ret, fees, lam, slip=slip_bp * 1e-4)
                rec[f"next_open_net_bp_slip{slip_bp:g}"] = s["net"][ok].mean() * BP
                if slip_bp == 0.0:
                    rec["next_open_gross_bp"] = s["gross"][ok].mean() * BP
                    m = metrics({k: v[ok] for k, v in s.items()}, ex_ret[ok])
                    rec["next_open_sharpe_ann"], rec["next_open_beta_vs_open_to_open"] = m["sharpe_ann"], m["beta"]
                    if name == "capped_disagreement":
                        # the SPY regression uses exactly the scored signal dates of the strategy
                        assert len(s["net"][ok]) == len(ex_ret[ok]) == int(ok.sum())
                        a = alpha_ci(s["net"][ok], ex_ret[ok])
                        rec.update({f"next_open_{k}": v for k, v in a.items()})
            timing.append(rec)
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(sub).to_csv(OUT / "subperiods.csv", index=False)
    pd.DataFrame(timing).to_csv(OUT / "timing.csv", index=False)
    pd.DataFrame(alphas).to_csv(OUT / "alpha.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(pd.DataFrame(rows).round(3).to_string(index=False))
        print(pd.DataFrame(alphas).round(3).to_string(index=False))
        print(pd.DataFrame(sub).round(3).to_string(index=False))
        print(pd.DataFrame(timing).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
