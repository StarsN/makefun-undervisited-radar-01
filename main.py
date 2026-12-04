#!/usr/bin/env python3
"""Roblox breakout forecaster (undervisited radar).

Reads one snapshot (games with 14 days of daily visits) and ranks the
eligible games (visits < 25,000) most likely to reach 100,000 total visits
within the next 30 days.

Method (fitted offline on the 12 practice snapshots):
  * Per-game robust features: median of non-zero daily visits in the last
    7 days (a single spike day cannot move a median), log-linear slope and
    acceleration of daily visits, recent-vs-prior-week growth, favorites
    share, session length, age, current visits.
  * Two ridge regressions predict log 30-day future visits, one for new
    games (<= 7 non-zero days) and one for established games. The prediction
    is turned into P(breakout) with a lognormal tail (need = 100,000 -
    current visits, sigma = residual std of the fit). Games are ranked by
    predicted log future visits.
  * Week kind from a platform-wide aggregate: total daily visits of big
    games (visits >= 25,000) on the last day vs the first day. Below 0.875
    the week looks like a no-breakout week, so the answer is empty. Above
    1.30 the week looks viral, so up to 10 games are picked. Otherwise the
    pick count follows the expected number of breakouts B (sum of the
    P(breakout) values): 3 picks when B < 2.5, else 6.

Deterministic, stdlib only, no network, no clock use.
"""

import json
import math
import os
import statistics
import sys

ELIGIBLE_MAX = 25000
BREAKOUT_AT = 100000
DRIFT_EMPTY_BELOW = 0.875
DRIFT_VIRAL_ABOVE = 1.30
EXPECTED_BREAKOUTS_FEW_BELOW = 2.5

# [intercept, log1p(med7), slope, slope7, accel, growth, log fav share,
#  session/10, log1p(age), log1p(visits), nz frac, slope*log1p(age),
#  log1p(med7)*slope, ramp, med3/med7]
BETA_NEW = [
    1.7348237579831376, 1.0747253927836746, 0.03757604184616181,
    0.03757604184616389, 0.03757604184616389, 0.8674118789916307,
    0.029008423486144987, 0.25541611597418584, 0.04462765157535167,
    -0.22306679164630291, -0.23829752618627756, 0.9962629992048608,
    0.11144276498372217, 0.0, 1.9676500585289625,
]
SIGMA_NEW = 0.877447750071764
BETA_EST = [
    2.945689002489272, 0.9892652250981252, 1.538839173846812,
    3.2091453308342275, -2.208892218123888, -0.7105918984788788,
    0.06315478630366594, 0.08250993101559442, -0.0835535689586592,
    -0.005255096830873918, 1.0912565402757979, -1.357902206446751,
    0.5785451291682658, 0.9571471988091949, -0.17146283195643852,
]
SIGMA_EST = 0.6736680334307131


def _median(xs):
    return statistics.median(xs) if xs else 0.0


def _log_slope(points):
    """Slope of log(daily visits) against day index over nonzero days."""
    if len(points) < 2:
        return 0.0
    xs = [i for i, _ in points]
    ys = [math.log(x) for _, x in points]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def features(game):
    d = game["daily_visits"]
    n = len(d)
    nz = [(i, x) for i, x in enumerate(d) if x > 0]
    med7 = _median([x for x in d[-7:] if x > 0])
    med3 = _median([x for x in d[-3:] if x > 0])
    prev = _median([x for x in d[-14:-7] if x > 0]) if n >= 14 else 0.0
    first = _median([x for x in d[:7] if x > 0])
    slope = _log_slope(nz)
    slope7 = _log_slope([(i, x) for i, x in nz if i >= n - 7])
    slope_first = _log_slope([(i, x) for i, x in nz if i < 7])
    if prev > 0 and med7 > 0:
        growth = math.log(med7 / prev)
    elif med7 > 0:
        growth = 0.5
    else:
        growth = -0.5
    ramp = math.log(med3 / first) if first > 0 and med3 > 0 else 0.0
    log_med = math.log1p(med7)
    fav_share = game["favorites"] / max(game["visits"], 1)
    log_fav = math.log(max(fav_share, 1e-4))
    log_age = math.log1p(game["days_since_release"])
    return [
        log_med,
        slope,
        slope7,
        slope7 - slope_first,
        max(-2.0, min(2.0, growth)),
        log_fav,
        game["avg_session_min"] / 10.0,
        log_age,
        math.log1p(game["visits"]),
        len(nz) / max(n, 1),
        slope * log_age,
        log_med * slope,
        ramp,
        med3 / med7 if med7 else 0.0,
    ]


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def predict(game):
    """Return (predicted log 30-day future visits, P(breakout)).

    A game with no non-zero daily visits in the last 7 days is dead from
    a standing start: it cannot reach 100,000 in 30 days except by an
    unpredictable late rise no signal catches, so its probability is 0
    and it is never ranked.
    """
    d = game["daily_visits"]
    if not any(x > 0 for x in d[-7:]):
        return float("-inf"), 0.0
    is_new = sum(1 for x in d if x > 0) <= 7
    beta = BETA_NEW if is_new else BETA_EST
    sigma = SIGMA_NEW if is_new else SIGMA_EST
    feats = features(game)
    mu = beta[0] + sum(b * f for b, f in zip(beta[1:], feats))
    if sum(1 for x in d if x > 0) <= 2:
        # Two days of data cannot support a steep forecast: discount the
        # prediction so a two-day spike cannot outrank steadier games.
        mu -= 0.5
    need = max(BREAKOUT_AT - game["visits"], 1)
    prob = 1.0 - _norm_cdf((math.log(need) - mu) / sigma)
    return mu, prob


def platform_drift(games):
    """Last-day vs first-day total daily visits of big games."""
    big = [g for g in games if g["visits"] >= ELIGIBLE_MAX]
    if not big:
        return 1.0

    def total(day_idx):
        s = 0
        for g in big:
            d = g["daily_visits"]
            if d:
                s += d[min(day_idx, len(d) - 1)]
        return s

    first = total(0)
    if first <= 0:
        return 1.0
    return total(13) / first


def rank(snapshot):
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    if drift < DRIFT_EMPTY_BELOW:
        return []
    scored = []
    expected = 0.0
    for game in games:
        if game["visits"] >= ELIGIBLE_MAX:
            continue
        mu, prob = predict(game)
        if mu == float("-inf"):
            continue  # zero recent activity: P(breakout) forced to 0
        scored.append((mu, game["id"]))
        expected += prob
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    if drift > DRIFT_VIRAL_ABOVE:
        k = 10
    elif expected < EXPECTED_BREAKOUTS_FEW_BELOW:
        k = 3
    else:
        k = 6
    return [gid for _, gid in scored[:k]]


def resolve_paths(argv):
    if len(argv) >= 3:
        return argv[1], argv[2]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ins = sorted(
        f for f in os.listdir(in_dir) if f.endswith(".in")
    ) if os.path.isdir(in_dir) else []
    if not ins:
        raise SystemExit("no .in file found in %s" % in_dir)
    name = ins[0]
    case_id = name[: -len(".in")]
    return os.path.join(in_dir, name), os.path.join(out_dir, case_id + ".out")


def main(argv):
    in_path, out_path = resolve_paths(argv)
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    answer = {"ranked": rank(snapshot)}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(answer, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
