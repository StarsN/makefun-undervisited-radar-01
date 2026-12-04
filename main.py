#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes a
ranked list of at most 10 eligible game ids (visits < 25,000) most likely to
reach 100,000 visits within the next 30 days.

Method: for each eligible game, robust per-game features are computed from
its 14 daily-visit counts (a median-based recent level that a one-day spike
cannot inflate, launch slope and acceleration on its nonzero days, growth
of the recent level vs the earlier week, favorites share, session length,
age, current visits). Two small linear models fitted on the kit's 12
practice snapshots map those features to log future 30-day visits -- one
model for very new launches (5 or fewer nonzero days, whose level and
trajectory are estimated from their few live days) and one for established
games -- and a lognormal tail turns the prediction into P(breakout).
The week kind is read from platform-wide drift: the day-13/day-0 ratio of
total daily visits of the established (ineligible) games. A ratio under
0.875 means a week where nothing breaks out, so the answer is empty; a
ratio over 1.30 means a viral week (up to 10 picks), otherwise the number
of picks is chosen to maximise the expected NDCG score under the week
kind's breakout-count prior. Pure Python 3 stdlib, deterministic.
"""

import json
import math
import os
import sys

# Fitted on the kit's 12 practice snapshots (log future 30-day visits):
#   new launches (<= 5 nonzero days), residual sigma 0.819
BETA_NEW = [-0.767845, 1.015645, 4.071807, 0.000000, 0.142199, -0.787667,
            -0.011715, 0.172304, 4.248722, -8.320601, 2.647242, 0.000000,
            0.000000, 1.078771, -0.171591, -0.767845, 5.451502, -0.787667,
            0.000000, -0.011715, 0.172304, 0.142199, 4.071807, 0.598229,
            -0.036917]
SIGMA_NEW = 0.818784
#   established games (> 5 nonzero days), residual sigma 0.587
BETA_OLD = [1.818983, 1.322500, -0.281394, -0.503240, 0.597868, 1.288842,
            0.144438, 0.055127, -0.057623, -0.015282, -0.459087, 0.438909,
            0.002354, 0.410844, 0.000000, 0.000000, 0.750544, 0.000000,
            0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
            0.000000]
SIGMA_OLD = 0.586890

NONE_RATIO = 0.875   # established-games drift below this: nothing breaks out
VIRAL_RATIO = 1.30   # above this: viral week
NORMAL_RATIO = 1.10  # above this: normal week, else quiet week

W = [1.0 / math.log2(i + 2) for i in range(10)]  # NDCG rank weights


def median(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0:
        return 0.0
    if n % 2:
        return float(vals[n // 2])
    return 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def log_slope(days):
    """Log-linear slope of daily visits over the nonzero days."""
    xs, ys = [], []
    for t, v in enumerate(days):
        if v > 0:
            xs.append(t)
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_features(g):
    d = g.get("daily_visits") or []
    nz_days = [v for v in d if v > 0]
    nz = len(nz_days)
    # Recent level: median of the nonzero days in the last week. A one-day
    # spike cannot move a median, so spike games are not mistaken for
    # sustained growers. For new launches this is the median of their few
    # live days.
    lvl = median([v for v in d[-7:] if v > 0])
    lvl1 = median([v for v in d[:7] if v > 0])
    r3 = sum(nz_days[-3:]) / len(nz_days[-3:]) if nz_days else 0.0
    if len(nz_days) >= 7:
        rprev = sum(nz_days[-7:-3]) / len(nz_days[-7:-3])
    elif len(nz_days) > 3:
        rprev = sum(nz_days[:-3]) / len(nz_days[:-3])
    else:
        rprev = r3
    if lvl1 > 0:
        growth = clip(math.log((lvl + 1.0) / (lvl1 + 1.0)) / 7.0, -0.15, 0.30)
    else:
        growth = 0.0
    accel = clip(math.log((r3 + 1.0) / (rprev + 1.0)), -0.7, 0.7) if rprev > 0 else 0.0
    spike = min(max(d) / max(1.0, lvl), 30.0) if lvl > 0 else 0.0
    visits = g.get("visits", 0)
    return {
        "visits": visits,
        "fav": g.get("favorites", 0) / max(1, visits),
        "sess": float(g.get("avg_session_min", 0.0)),
        "age": max(1, int(g.get("days_since_release", 1))),
        "lvl": lvl,
        "r3": r3,
        "growth": growth,
        "ls": clip(log_slope(d), -0.3, 0.4),
        "accel": accel,
        "spike": spike,
        "nz": nz,
    }


def design(f, wk):
    """Feature vector, in exactly the order the fitted models expect."""
    nz5 = 1.0 if f["nz"] <= 5 else 0.0
    nz3 = 1.0 if f["nz"] <= 3 else 0.0
    g10 = f["growth"] * 10.0
    return [
        1.0,
        math.log1p(f["lvl"]),
        math.log1p(f["r3"]),
        g10,
        f["ls"] * 10.0,
        f["accel"],
        f["fav"] * 10.0,
        f["sess"] / 10.0,
        math.log(f["age"]),
        math.log1p(f["visits"]),
        math.log1p(min(f["spike"], 10.0)),
        g10 * f["fav"] * 10.0,
        g10 * f["sess"] / 10.0,
        wk,
        nz3,
        nz5,
        math.log1p(f["nz"]),
        f["accel"] * nz5,
        g10 * nz5,
        f["fav"] * 10.0 * nz5,
        f["sess"] / 10.0 * nz5,
        f["ls"] * 10.0 * nz5,
        math.log1p(f["r3"]) * nz5,
        f["fav"] * 10.0 * nz3,
        f["sess"] / 10.0 * nz3,
    ]


def norm_sf(x):
    """Survival function of the standard normal."""
    return 0.5 * (1.0 - math.erf(x / math.sqrt(2.0)))


def breakout_prob(f, wk):
    x = design(f, wk)
    if f["nz"] <= 5:
        beta, sigma = BETA_NEW, SIGMA_NEW
    else:
        beta, sigma = BETA_OLD, SIGMA_OLD
    mu = sum(b * v for b, v in zip(beta, x))
    need = 100000 - f["visits"]
    if need <= 0:
        return 1.0
    return norm_sf((math.log(need) - mu) / sigma)


def week_prior(ratio):
    """(kind, plausible breakout counts) from established-games drift."""
    if ratio > VIRAL_RATIO:
        return "viral", [11, 12, 13, 14, 15, 16, 17, 18]
    if ratio > NORMAL_RATIO:
        return "normal", [4, 5, 6, 7, 8]
    return "quiet", [2, 3, 4]


def choose_k(probs, counts):
    """Pick count maximising expected NDCG over the breakout-count prior."""
    best_k, best_score = 0, 0.0
    for k in range(0, 11):
        total = 0.0
        for b in counts:
            if b == 0 and k == 0:
                total += 1.0
                continue
            den = sum(W[:min(max(k, b), 10)])
            num = sum(probs[i] * W[i] for i in range(min(k, len(probs))))
            total += num / den if den > 0 else 0.0
        total /= len(counts)
        if total > best_score:
            best_score, best_k = total, k
    return best_k


def rank(snapshot):
    games = snapshot.get("games") or []
    # Platform drift from established games (visits >= 25,000): their
    # day-13 vs day-0 total daily visits. Falls back to all games if a
    # snapshot holds no established game.
    estab = [g for g in games if g.get("visits", 0) >= 25000]
    pool = estab if estab else games
    first = sum((g.get("daily_visits") or [0])[0] for g in pool)
    last = sum((g.get("daily_visits") or [0])[-1] for g in pool)
    ratio = (last / first) if first > 0 else 1.0
    if ratio < NONE_RATIO:
        return []
    wk = math.log(ratio) if ratio > 0 else 0.0
    _, counts = week_prior(ratio)
    scored = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        f = game_features(g)
        scored.append((breakout_prob(f, wk), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [p for p, _ in scored]
    k = choose_k(probs, counts)
    return [gid for _, gid in scored[:k]]


def find_paths():
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) == 2:
        return sys.argv[1], None
    # The harness mounts the case under /input and expects /output, or
    # passes the directories via MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not ins:
        raise SystemExit("no .in file found in input dir")
    name = ins[0]
    return os.path.join(in_dir, name), os.path.join(
        out_dir, name[:-3] + ".out")


def main():
    in_path, out_path = find_paths()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank(snapshot)
    if out_path is None:
        out_path = os.path.splitext(in_path)[0] + ".out"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
