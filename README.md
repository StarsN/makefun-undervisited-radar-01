# Undervisited Radar: Rank the Next Roblox Breakout

A Python 3 stdlib-only program that reads one snapshot of Roblox game
records and ranks the eligible games (under 25,000 total visits) most
likely to pass 100,000 visits within the next 30 days.

## Run

```
python3 main.py <input.json> <output.json>
```

With no arguments it reads the single `.in` file in `/input` and writes
`/output/<id>.out`, as the grader runs it.

## How it forecasts

1. **Robust per-game features.** Each game's recent level is the median of
   its nonzero daily visits in the last week, so a one-day spike cannot
   inflate it; launch slope and acceleration are measured on its nonzero
   days only, alongside growth of the recent level versus the earlier
   week, favorites share, session length, age, and current visits.
2. **Two fitted models.** Two small linear models, fitted on the kit's 12
   practice snapshots, map the features to log future 30-day visits: one
   for very new launches (5 or fewer nonzero days) and one for established
   games. A lognormal tail turns the prediction into P(breakout) against
   the visits still needed to reach 100,000.
3. **Week-kind gate.** The day-13/day-0 drift of the established games'
   total daily visits reveals the week kind. Below 0.875 the week is one
   where nothing breaks out, so the answer is an empty list; above 1.30
   it is a viral week and up to 10 games are picked. Otherwise the pick
   count maximises the expected NDCG score under that week kind's
   breakout-count prior, so low-probability extra picks are left out.

Deterministic, no network, no randomness; a case runs in well under a
second.
