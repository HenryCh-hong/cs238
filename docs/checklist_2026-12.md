# Final-report checklist runs (December 2026)

Everything here was added after the archived replay (commit `c12c64a`, GitHub Actions run 43812639591, forecast
archive SHA-256 `4848ac43…`). No archived output was modified. All runs use the same forecast archive; none retrains a
forecast model.

## Provenance labels (used in `results/checklist/verification.csv`)

| Label | Meaning |
|---|---|
| archived | recomputed from the archived replay logs/tables of `c12c64a` without rerunning the planner |
| rerun | the archived decision rule rerun with the current code on the same archive; must equal the archived output |
| new | an experiment or analysis that did not exist before |

## Code changes

- `src/same_start.py` (new): `baseline_q_prev` requires exactly one `never buy` record per evaluation date, checks
  that the records form one path, and raises on a missing log, missing date, duplicate or broken chain (the old code
  defaulted to flat). `same_start_full` logs purchases and positions in separate fields plus the utility terms.
- `experiments/run_experiments.py` exp2: uses the above; the summary now has separate
  `frac_dates_with_purchase` and `frac_position_changed` (at `c12c64a` the field named for position changes held the
  share of days with a purchase).
- `tests/test_same_start.py`: regression tests (missing date, missing log, duplicate, broken chain, purchases vs
  position changes).

## Scripts and outputs

| Script | What it does | Outputs |
|---|---|---|
| `experiments/checklist_runs.py` | same-start rerun at the defaults; trading cost 0/0.5/2 bp; lambda = 2; prices 0–1 bp (Metric 2); fitting windows (Metric 2); refitted belief (Metric 2) | `results/checklist/{logs,samestart,manifests}/` |
| `experiments/checklist_analysis.py` | all checks and derived tables (position changes, loss decomposition, join check, fitting window, refitted belief, zero-price stops, worked example, paired differences, seeds vs block lengths, reseeded RANDOM, forecast dispersion, simulation position changes) | `results/checklist/verification.csv`, `results/checklist/tables/*.csv` |
| `experiments/matched_simulation.py` | repeated simulation matched to the SPY setting: known parameters (1,000 reps) and re-estimated belief (500 reps) per lambda; `validate` checks the vectorized planner against the replay on the SPY days | `results/checklist/simulation/` |
| `experiments/inverse_replay.py` | exploratory disagreement portfolios (inverse, uncapped, capped, long-only), own path and same start, subperiods, alpha, beta and the root-mean-square SPY move on long and on short days, next-open timing check | `results/local_inverse/` |
| `experiments/report_tables_checklist.py` | LaTeX tables for the report | `../final_report/tables/checklist/` |

Run order (each is light except the replays and the simulation, which were run with `nice -n 19`):

```
nice -n 19 python -m experiments.checklist_runs --workers 3
nice -n 19 python -m experiments.matched_simulation validate
nice -n 19 python -m experiments.matched_simulation run --lams 1 --reps-known 1000 --reps-refit 500
nice -n 19 python -m experiments.matched_simulation run --lams 5 --reps-known 1000 --reps-refit 500
python -m experiments.matched_simulation summarize
python -m experiments.inverse_replay
python -m experiments.checklist_analysis
python -m experiments.report_tables_checklist
```

Local environment of these runs: Python 3.14, NumPy 2.4.2, SciPy 1.17.1, pandas 3.0.1, scikit-learn 1.8.0. The local
`data/raw/SPY_daily.csv` (SHA-256 `2da4f59d…`, yfinance 1.3.0, downloaded 2026-11-15 22:13 UTC) is a separate download
made about 7.5 hours *before* CI's (`1d1edce4…`, yfinance 1.8.0, 2026-11-16 05:49 UTC); an earlier version of this note
called it a later download, which was wrong. Both end on 2026-11-13. Its returns match the archive's to within 0.01 bp.
It is used only for open prices in the timing check of `inverse_replay.py`.

## Next-open timing check: dates and sample (December 6 revision)

A signal formed after the close of day t enters at the open of the next trading day and exits at the open of the
trading day after that. `inverse_replay.py` writes one row per signal date to
`results/local_inverse/next_open_dates_lam{1,5}.csv` (signal, entry and exit dates, entry and exit opens, scored flag)
and asserts that every scored signal has both opens and that the SPY regression uses exactly the scored dates.

- Scored signal dates: 2,983 of 2,984 (first signal 2015-01-02, entry 2015-01-05, exit 2015-01-06).
- Final scored signal 2026-11-11, entry at the 2026-11-12 open, exit at the 2026-11-13 open.
- The last archived signal, 2026-11-12 (a Thursday), was not scored: its exit would be the open of Monday
  2026-11-16, and both price files end on 2026-11-13. So no outcome after 2026-11-13 entered any analysis.
- Values unchanged by the trace: +2.63 bp/day net, +2.51 and +2.39 with 1 and 2 bp slippage, intercept +2.44
  [+0.42, +4.75]. The overnight/session split stays on all 2,984 close-to-close signal dates.

## Table IX switching column (December 6 revision)

`checklist_analysis._switch_share` counts, for each policy and setting, the share of the 2,984 test days on which its
own-path position differs from its own previous position (first day from flat; short to long counts once). It asserts
that the logged `q_prev` equals the previous day's logged `q` on every day; this held in all eight settings for both
NEVER BUY and EXACT. Values are rows "switching dates" of `verification.csv` and column `exact_switch_share` of
`results/checklist/tables/tau_sweep.csv`.

## Known small differences from targets

Both are the only `DIFFERS` rows of `results/checklist/verification.csv`; its `note` column gives the cause.

- `never buy` net return 5.434766 bp/day, printed as 5.43 in Table XII, vs a target of 5.44. The target was
  misrounded: the earlier saved result was the same 5.434766 and already charged the 1 bp entry from flat. (An earlier
  version of this note and of Appendix F wrongly blamed the entry charge; the December 6 revision removed that claim.)
- capped disagreement rule, own path, lambda = 5: net return -0.24497 bp/day, printed as -0.24 in Appendix F, vs a
  target of -0.25. The target rounds twice (-0.24497 -> -0.245 -> -0.25); the code and the value agree.

Provenance of the Appendix F numbers: the portfolio values are recomputed from archived decisions (`archived` in
`verification.csv`); the timing check is `new` because it uses open prices from the separate local download.

## Table X margin columns and forecast training windows (December 6 revision, second pass)

- `checklist_analysis.calibration_window` reads each fitting-window manifest (`results/tables/exp4_lam1_n*_manifest.json`,
  `first_belief_model`) and computes the margin: fitted mean of r minus the threshold for going long, lam v + tau, with
  v the fitted variance of r given y0. Values (bp): +4.29 (250 fit days), +6.44 (500), +4.13 (1,000), +0.63 (2,000),
  +0.11 (4,010); NEVER BUY was long on 99.3, 100.0, 91.8, 86.2 and 73.5% of test days. Using the unconditional variance
  gives the same values to two decimals. Rows "margin" of `verification.csv`; columns `margin_bp`,
  `never_buy_long_share` of `results/checklist/tables/calibration_window.csv`.
- `forecast_dispersion` adds the training-window length of the walk-forward forecast models: 5.0-20.8 years behind the
  fit-period forecasts and 20.8-32.8 years behind the test-period forecasts (`n_train` 1,260-5,250 and 5,250-8,253).
- The code of the report's post-replay analyses is in commit `fb72229` on `main`.
