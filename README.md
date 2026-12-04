# Roblox Breakout Forecaster

`main.py` reads one Roblox snapshot and ranks the undervisited games
(under 25,000 visits) most likely to reach 100,000 total visits within the
next 30 days. It writes `{"ranked": [...]}` (at most 10 ids, likeliest first).

## How it forecasts

- **Robust level:** the median of non-zero daily visits in the last 7 days —
  a single spike day cannot move a median, so one-day wonders are exposed.
- **Momentum:** log-linear slope and acceleration of daily visits, recent
  vs prior-week growth, and the ramp from the first week to the last 3 days.
- **Staying power:** favorites share and average session length, plus age
  and current visits.
- **Two linear models** (fitted offline on the 12 practice snapshots) predict
  log 30-day future visits — one for new games (7 or fewer non-zero days),
  one for established games. The prediction becomes a breakout probability
  through a lognormal tail: P(future visits >= 100,000 − current visits).
  Games are ranked by predicted future visits.
- **Week kind:** the ratio of big games' (25,000+ visits) total daily visits
  on the last day vs the first day. Below 0.875 the week looks like a
  no-breakout week, so the answer is empty. Above 1.30 the week looks viral,
  so up to 10 games are picked. Otherwise the pick count follows the
  expected number of breakouts (3 picks when few are expected, else 6),
  because extra wrong picks cost NDCG points.

## Running it

```
python3 main.py [input.json output.json]
```

Without arguments it reads the single `.in` file from `$MAKEFUN_INPUT_DIR`
(or `/input`) and writes the matching `.out` to `$MAKEFUN_OUTPUT_DIR`
(or `/output`). Python 3.13 stdlib only, deterministic, no network.
