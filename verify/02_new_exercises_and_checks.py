"""Checks for: "Your turn: fill in the question marks" (Section 2), the clean-comparison line of
"Staggered adoption, live" (Section 5), and "Prior predictive check, live" / "Posterior predictive
check, live" (Section 6).

Each widget is ported line by line (same seeds, same random stream as the browser via deckjs) and
compared with an independent derivation (exhaustive enumeration, closed forms, scipy).
Run: cd verify && python3 02_new_exercises_and_checks.py
"""
import itertools
import math
import os

import numpy as np
from scipy import stats

from deckjs import Checker, expit, mulberry32, randn

c = Checker("02 New exercises and model checks")

# ---------------------------------------------------------------- fill in the question marks
T = "Fill in the question marks"
# patients 1..8: (stone, treatment, observed Y)
P = [("small", 0, 1), ("small", 0, 1), ("small", 0, 1), ("small", 1, 1),
     ("large", 1, 1), ("large", 1, 0), ("large", 1, 0), ("large", 0, 0)]


def bounds(fill):
    """Port of poFillRes: ATE interval given the filled missing cells (None = '?')."""
    s1 = u1 = s0 = u0 = 0
    for (_, t, y), f in zip(P, fill):
        if t:
            s1 += y
            if f is None:
                u0 += 1
            else:
                s0 += f
        else:
            s0 += y
            if f is None:
                u1 += 1
            else:
                s1 += f
    n = len(P)
    return (s1 - s0 - u0) / n, (s1 + u1 - s0) / n


def ate(fill):
    y1 = [y if t else f for (_, t, y), f in zip(P, fill)]
    y0 = [f if t else y for (_, t, y), f in zip(P, fill)]
    return np.mean(y1) - np.mean(y0)


presets = {
    "none": [None] * 8,
    "sharp": [y for _, _, y in P],
    "mono": [(1 if y == 1 else None) if t == 0 else (0 if y == 0 else None) for _, t, y in P],
    "worst": [0 if t == 0 else 1 for _, t, _ in P],
    "best": [1 if t == 0 else 0 for _, t, _ in P],
}
# independent: enumerate all 2^8 completions consistent with each preset
for name, pre in presets.items():
    free = [k for k, v in enumerate(pre) if v is None]
    vals = []
    for bits in itertools.product([0, 1], repeat=len(free)):
        f = list(pre)
        for k, b in zip(free, bits):
            f[k] = b
        vals.append(ate(f))
    lo, hi = bounds(pre)
    c.close(f"{T}: preset '{name}' lower bound = min over all completions", lo, min(vals), 1e-12)
    c.close(f"{T}: preset '{name}' upper bound = max over all completions", hi, max(vals), 1e-12)
c.true(f"{T}: no assumptions gives [-0.625, +0.375], width 1, contains 0",
       bounds(presets["none"]) == (-0.625, 0.375))
c.true(f"{T}: 'A changes nothing' gives ATE exactly 0", bounds(presets["sharp"]) == (0.0, 0.0))
c.true(f"{T}: 'A never hurts' forces 5 cells and gives [0, +0.375]",
       sum(v is not None for v in presets["mono"]) == 5 and bounds(presets["mono"]) == (0.0, 0.375))
c.true(f"{T}: 'best case for A' equals the god's-eye table (ATE 0.375)", ate(presets["best"]) == 0.375)
c.true(f"{T}: worst case -0.625 is below the naive -0.25 (the naive number is not a bound)",
       ate(presets["worst"]) == -0.625 < -0.25)
# notes: conditional ignorability fills with same-size averages -> ATE 1/6
y1 = [1, 1, 1, 1, 1, 0, 0, 1 / 3]
y0 = [1, 1, 1, 1, 0, 0, 0, 0]
c.close(f"{T} (notes): ignorability-style fill gives ATE 1/6", np.mean(y1) - np.mean(y0), 1 / 6, 1e-12)

# ---------------------------------------------------------------- staggered: clean comparisons
T = "Staggered adoption, live"


def staggered(g, never):
    P_ = 8
    cohorts = [("Early", 3, 6), ("Late", 6, 3)] + ([("Never", math.inf, 0)] if never else [])
    Y = {}
    for name, s, lev in cohorts:
        for p in range(1, P_ + 1):
            D = p >= s
            Y[name, p] = lev + 0.5 * p + ((1 + g * (p - s)) if D else 0)
    cs = tru = n = 0
    for name, s, _ in cohorts:
        if s > P_:
            continue
        for p in range(s, P_ + 1):
            ctl = [cn for cn, cs_, _ in cohorts if cs_ > p]
            if not ctl:
                continue
            cs += (Y[name, p] - Y[name, s - 1]) - np.mean([Y[cn, p] - Y[cn, s - 1] for cn in ctl])
            tru += 1 + g * (p - s)
            n += 1
    return cs / n, tru / n, n


for g in [0, 0.5, 1, 1.25, 2]:
    est, tru, n = staggered(g, True)
    att_all = np.mean([1 + g * (p - 3) for p in range(3, 9)] + [1 + g * (p - 6) for p in range(6, 9)])
    c.close(f"{T}: clean comparisons equal the true average effect over all 9 treated cells (growth {g})", est, att_all, 1e-9)
    est2, tru2, n2 = staggered(g, False)
    c.true(f"{T}: without a never-treated cohort only 3 of 9 cells have a clean control (growth {g})", n2 == 3)
    c.close(f"{T}: ... and on those 3 cells the estimate equals the truth (growth {g})", est2, tru2, 1e-9)

# ---------------------------------------------------------------- prior predictive check
T = "Prior predictive check, live"
rng = mulberry32(2026)
K, n = 2000, [87, 263, 270, 80]
z = [[randn(rng) for _ in n] for _ in range(K)]
u = [[rng() for _ in n] for _ in range(K)]
seed = [math.floor(rng() * 4294967296) for _ in range(K)]


# the per-patient uniforms of fake study k come from mulberry32(seed[k]) and are the same for every prior:
# draw them once (same order as the browser: cell by cell, patient by patient), then compare with numpy
U = np.array([[r() for _ in range(sum(n))] for r in (mulberry32(sd) for sd in seed)])
cuts = np.cumsum([0] + n)
Z, UU = np.array(z), np.array(u)


def prior_stats(s):
    th = 1 / (1 + np.exp(-s * Z)) if s else UU                      # K x 4 success rates
    y = np.stack([(U[:, cuts[ci]:cuts[ci + 1]] < th[:, [ci]]).sum(1) for ci in range(4)], 1)
    rate = y / np.array(n)
    ext = np.mean((rate < 0.05) | (rate > 0.95))
    tau = 100 * ((357 / 700) * (rate[:, 0] - rate[:, 2]) + (343 / 700) * (rate[:, 1] - rate[:, 3]))
    return ext, np.mean(np.abs(tau) > 30)


expected = {10: (0.76, 0.57), 2.5: (0.24, 0.41), 1.5: (0.05, 0.28), 0: (0.11, 0.32)}  # numbers quoted in the notes
for s, (e_ext, e_big) in expected.items():
    ext, big = prior_stats(s)
    lab = f"Normal(0, {s}^2)" if s else "Beta(1, 1)"
    c.close(f"{T}: {lab} share of extreme fake rates (notes)", ext, e_ext, 0.006)
    c.close(f"{T}: {lab} share of fake effects beyond +/-30 pp (notes)", big, e_big, 0.006)
    if s:
        # independent: the prior probability that expit(N(0, s^2)) is outside [0.05, 0.95]
        exact = 2 * (1 - stats.norm.cdf(math.log(0.95 / 0.05) / s))
        c.close(f"{T}: {lab} matches the exact prior probability within MC + binomial noise", ext, exact, 0.03)
    else:
        c.close(f"{T}: Beta(1,1) extreme share is about 10 % plus binomial noise", ext, 0.10, 0.02)
# the 1.5 message claims "a quarter" of fake studies have effects beyond +/-30 pp
c.true(f"{T}: Normal(0, 1.5^2) readout says 'a quarter' of fake studies exceed +/-30 pp", 0.2 <= prior_stats(1.5)[1] <= 0.33)

# ---------------------------------------------------------------- posterior predictive check
T = "Posterior predictive check, live"


def rgamma(r, k):
    d = k - 1 / 3
    cc = 1 / math.sqrt(9 * d)
    while True:
        while True:
            x = randn(r)
            v = 1 + cc * x
            if v > 0:
                break
        v = v * v * v
        uu = r()
        if uu < 1 - 0.0331 * x ** 4:
            return d * v
        if math.log(uu) < 0.5 * x * x + d * (1 - v + math.log(v)):
            return d * v


def rbeta(r, a, b):
    g = rgamma(r, a)
    return g / (g + rgamma(r, b))


rng = mulberry32(77)
Kp, nn, yy = 4000, [87, 263, 270, 80], [81, 192, 234, 55]
reps = {"M1": [], "M2": []}
for _ in range(Kp):
    thA = rbeta(rng, 1 + 273, 1 + 77)
    thB = rbeta(rng, 1 + 289, 1 + 61)
    th4 = [rbeta(rng, 1 + s, 1 + nn[ci] - s) for ci, s in enumerate(yy)]
    for m, th in (("M1", [thA, thA, thB, thB]), ("M2", th4)):
        reps[m].append([sum(rng() < p for _ in range(nn[ci])) for ci, p in enumerate(th)])
reps = {m: np.array(v) for m, v in reps.items()}
picks = {"A small": lambda r: r[:, 0], "B large": lambda r: r[:, 3], "A all": lambda r: r[:, 0] + r[:, 1]}
obs = {"A small": 81, "B large": 55, "A all": 273}


def tail(v, o):
    m = v.mean()
    return np.mean(np.abs(v - m) >= abs(o - m))


t1 = tail(picks["A small"](reps["M1"]), 81)
t2 = tail(picks["B large"](reps["M1"]), 55)
t3 = tail(picks["A all"](reps["M1"]), 273)
c.true(f"{T}: one-rate model FAILS 'A small' (tail < 1 %), notes say 0.3 %", t1 < 0.01 and abs(t1 - 0.003) < 0.002, f"tail {t1:.4f}")
c.true(f"{T}: one-rate model FAILS 'B large' (tail < 1 %), notes say 0.6 %", t2 < 0.01 and abs(t2 - 0.006) < 0.002, f"tail {t2:.4f}")
c.true(f"{T}: one-rate model passes 'A all' (it was fitted to it)", t3 > 0.5, f"tail {t3:.4f}")
for st in picks:
    tt = tail(picks[st](reps["M2"]), obs[st])
    c.true(f"{T}: stone-size model passes '{st}'", tt > 0.05, f"tail {tt:.4f}")
v = picks["A small"](reps["M1"])
c.close(f"{T}: one-rate model expects about 68 A-small successes (notes)", v.mean(), 68, 0.6)
c.true(f"{T}: ... middle 95 % 59 to 76 (notes)", np.quantile(v, 0.025) >= 58 and np.quantile(v, 0.975) <= 77)
# independent: beta-binomial predictive under the one-rate model, P(|rep - mean| >= |81 - mean|)
bb = stats.betabinom(87, 1 + 273, 1 + 77)
mu = bb.mean()
k = np.arange(88)
exact_tail = bb.pmf(k)[np.abs(k - mu) >= abs(81 - mu)].sum()
c.close(f"{T}: 'A small' tail matches the exact beta-binomial tail", t1, exact_tail, 0.002)
# readout mirror: the failing message names the checked statistic and the direction of the misfit
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "index.en.qmd"), encoding="utf-8") as fh:
    deck = fh.read()
c.true(f"{T}: readout's failing message depends on the statistic",
       'byPcStat.startsWith("B") ? "how badly B does on large stones" : "how well A does on small stones"' in deck)
for m in ("M1", "M2"):
    for st in picks:
        v_ = picks[st](reps[m])
        if tail(v_, obs[st]) < 0.01:
            said = "how badly B does on large stones" if st.startswith("B") else "how well A does on small stones"
            right = (st == "B large" and obs[st] < v_.mean()) or (st == "A small" and obs[st] > v_.mean())
            c.true(f"{T}: failing readout for {m}, '{st}' says '{said}', and the data agree", right,
                   f"observed {obs[st]}, replicated mean {v_.mean():.1f}")

c.done()
