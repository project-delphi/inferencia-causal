#!/usr/bin/env python3
"""Regression checks for index.en.qmd, section 5 "When Confounders Are Unobserved".

Covers: E-value (static and live), Rosenbaum/Manski, difference in differences
(idea widget, formal algebra, regression), staggered adoption (worked example,
Goodman-Bacon decomposition, live TWFE widget), instrumental variables (LATE
algebra, population widget, weak-instrument sampling widget), regression
discontinuity (bandwidth widget), synthetic control (weights, placebo test),
the casebook's internal arithmetic and the `rdd2` three.js scene.

Every seeded widget is reproduced bit for bit (deckjs.mulberry32 / randn, plus a
vectorised mulberry32 checked against it) and compared with an independent truth
(closed form, or a large numpy Monte Carlo with a different RNG).

Checks marked "DECK WRONG" are written against the correct statement, so they
FAIL until the deck is fixed.

Run:  cd verify && python3 05_designs.py      (Python 3.9+, numpy, scipy)
"""
import math
import os
import re
import warnings

import numpy as np
from scipy import optimize, stats

from deckjs import Checker, mulberry32, ols_fit, randn

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "..", "index.en.qmd"), encoding="utf-8") as fh:
    DECK = fh.read()
with open(os.path.join(HERE, "..", "assets", "three-scenes.js"), encoding="utf-8") as fh:
    SCENES = fh.read()

c = Checker("05 designs: When Confounders Are Unobserved")


def m32_stream(seed, n):
    """Vectorised mulberry32: the k-th output only depends on seed + k*0x6D2B79F5."""
    k = np.arange(1, n + 1, dtype=np.uint64)
    a = ((np.uint64(int(seed) & 0xFFFFFFFF) + k * np.uint64(0x6D2B79F5)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    with np.errstate(over="ignore"):
        t = (a ^ (a >> np.uint32(15))) * (a | np.uint32(1))
        t = (t + (t ^ (t >> np.uint32(7))) * (t | np.uint32(61))) ^ t
        r = t ^ (t >> np.uint32(14))
    return r.astype(np.float64) / 4294967296.0


_g = mulberry32(3933 + 7919)
c.true("helper: vectorised mulberry32 matches deckjs.mulberry32 (5000 draws)",
       np.array_equal(np.array([_g() for _ in range(5000)]), m32_stream(3933 + 7919, 5000)))

# =====================================================================================
# Kidney stones (Charig 1986): A = open (T=1), B = keyhole (T=0)
# =====================================================================================
nA = {"s": 87, "l": 263}
sA = {"s": 81, "l": 192}
nB = {"s": 270, "l": 80}
sB = {"s": 234, "l": 55}
N = 700
wS = {k: (nA[k] + nB[k]) / N for k in "sl"}          # 0.51, 0.49
pA = {k: sA[k] / nA[k] for k in "sl"}
pB = {k: sB[k] / nB[k] for k in "sl"}
adjA = sum(wS[k] * pA[k] for k in "sl")
adjB = sum(wS[k] * pB[k] for k in "sl")
failA, failB = 1 - adjA, 1 - adjB
RR = failB / failA


def evalue(rr):
    rr = max(rr, 1 / rr)
    return rr + math.sqrt(rr * (rr - 1))


def bound(rr_eu, rr_ud):
    """VanderWeele-Ding bounding factor."""
    return rr_eu * rr_ud / (rr_eu + rr_ud - 1)


T = "Sensitivity analysis: the E-value"
c.close(f"{T}: adjusted success A (%)", 100 * adjA, 83.3, 0.05)
c.close(f"{T}: adjusted success B (%)", 100 * adjB, 77.9, 0.05)
c.close(f"{T}: adjusted failure A (%)", 100 * failA, 16.7, 0.05)
c.close(f"{T}: adjusted failure B (%)", 100 * failB, 22.1, 0.05)
c.close(f"{T}: adjusted effect +5.4 pp", 100 * (adjA - adjB), 5.4, 0.05)
c.close(f"{T}: failure RR = B/A", RR, 1.32, 0.005)
c.close(f"{T}: E-value from rounded RR 1.32", 1.32 + math.sqrt(1.32 * 0.32), 1.97, 0.005)
c.close(f"{T}: E-value from unrounded RR", evalue(RR), 1.97, 0.005)
c.close(f"{T}: success RR = A/B", adjA / adjB, 1.07, 0.005)
c.close(f"{T}: E-value on the success scale", evalue(adjA / adjB), 1.34, 0.005)
c.true(f"{T}: success and failure RRs are not reciprocals", abs(adjA / adjB - 1 / RR) > 0.2,
       f"A/B success {adjA / adjB:.3f} vs 1/(failure RR) {1 / RR:.3f}")
# the E-value is the equal-strength point on the bounding-factor frontier
e_solved = optimize.brentq(lambda e: bound(e, e) - RR, 1.0001, 50)
c.close(f"{T}: E solves B(E,E) = RR (bounding factor)", e_solved, evalue(RR), 1e-9)
# sharpness: binary U with P(U=1|B)=1, P(U=1|A)=1/E and P(fail|U=1)=E*P(fail|U=0), no effect at all
E = evalue(RR)
f0 = 0.1
risk = lambda q: f0 * (1 + (E - 1) * q)  # noqa: E731
c.close(f"{T}: a null-effect confounder with both links = E produces the observed RR",
        risk(1.0) / risk(1 / E), RR, 1e-9)
c.true(f"{T}: 'frailty twice as common and doubling the risk could erase' (B(2,2) >= RR)",
       bound(2, 2) >= RR, f"B(2,2) = {bound(2, 2):.4f} vs RR {RR:.4f}")
# DECK WRONG: "explains the whole effect away only if both its links reach the E-value".
# Counterexample: treatment link 1.4 (< E = 1.97), outcome link 10, no causal effect:
rr_cx = (f0 * 10) / (f0 * (1 + 9 / 1.4))   # P(U=1|B) = 1, P(U=1|A) = 1/1.4
c.true(f"{T}: DECK WRONG: a confounder with one link BELOW the E-value can still explain RR away "
       "(text must not say 'only if both links reach the E-value')",
       rr_cx >= RR and "only if **both** its links reach the E-value" not in DECK
       # the live slide's notes repeat it at RR = 3 (links (3.5, 20) give B = 3.11 >= 3, though 3.5 < E = 5.45)
       and "so only a confounder that more than quintuples the risk and is five times as common" not in DECK
       and bound(3.5, 20) >= 3 > 0,
       f"links (1.4, 10) give confounded RR {rr_cx:.3f} >= {RR:.3f}; correct: 'if both reach it, it can; "
       "if both stay below it, it cannot'")
# DECK WRONG (WARNING): the outcome link must be measured within a treatment arm (and stone size)
c.true(f"{T}: DECK WRONG: outcome link must be conditional on the arm, "
       "P(fail | U=1, same arm) / P(fail | U=0, same arm)",
       r"$P(\text{fail} \mid U{=}1) / P(\text{fail} \mid U{=}0)$" not in DECK,
       "VanderWeele & Ding (2017) define RR_UD within each exposure level and covariate stratum")
# CI and its E-value
var_rd = sum(wS[k] ** 2 * (pA[k] * (1 - pA[k]) / nA[k] + pB[k] * (1 - pB[k]) / nB[k]) for k in "sl")
se_rd = math.sqrt(var_rd)
lo, hi = adjA - adjB - 1.96 * se_rd, adjA - adjB + 1.96 * se_rd
c.close(f"{T}: 95% CI lower end (pp), delta method", 100 * lo, -1.2, 0.05)
c.close(f"{T}: 95% CI upper end (pp), delta method", 100 * hi, 12.0, 0.06)
vA_ = sum(wS[k] ** 2 * pA[k] * (1 - pA[k]) / nA[k] for k in "sl")
vB_ = sum(wS[k] ** 2 * pB[k] * (1 - pB[k]) / nB[k] for k in "sl")
se_log = math.sqrt(vB_ / failB ** 2 + vA_ / failA ** 2)
rr_lo = math.exp(math.log(RR) - 1.96 * se_log)
c.true(f"{T}: RR-scale CI also contains 1, so 'E-value for the interval is 1' holds", rr_lo <= 1,
       f"RR 95% CI [{rr_lo:.3f}, {math.exp(math.log(RR) + 1.96 * se_log):.3f}]")

T = "The E-value, live"
ok = True
for rr in np.arange(1.05, 5.0001, 0.01):
    E = evalue(rr)
    us = np.arange(rr + 0.02, 12, 0.02)
    vs = rr * (us - 1) / (us - rr)
    ok &= bool(np.allclose(us * vs / (us + vs - 1), rr))        # curve = {B(u, v) = RR}
    ok &= abs(rr * (E - 1) / (E - rr) - E) < 1e-9                 # the dot lies on the curve
    ok &= 1 <= E <= 12                                            # dot inside the plot
c.true(f"{T}: curve v = RR(u-1)/(u-RR) is the B(u,v)=RR frontier and the dot (E,E) lies on it, slider 1.05..5", ok)
c.close(f"{T}: RR 3 -> E-value 'about 5.4'", evalue(3), 5.4, 0.06)
c.close(f"{T}: E-value at the default 1.32", evalue(1.32), 1.97, 0.005)
c.true(f"{T}: readout at 1.32 says 'fragile' (E < 2.5) and at 3 says 'robust' (E > 4)",
       evalue(1.32) < 2.5 and evalue(3) > 4)
c.true(f"{T}: points above the curve are stronger than needed (B increasing in both links)",
       bound(5, 3) > bound(5, 2) > RR and bound(1.4, 10) > RR > bound(1.4, 3))

T = "More ways to ask 'how wrong could we be?'"
c.close(f"{T}: evalues.RR(est = 2.0) point E-value", evalue(2.0), 2 + math.sqrt(2), 1e-12)
c.close(f"{T}: evalues.RR(lo = 1.5) CI E-value", evalue(1.5), 1.5 + math.sqrt(0.75), 1e-12)

# =====================================================================================
T = "Manski bounds"
EY1 = (273 / 700, 623 / 700)
EY0 = (289 / 700, 639 / 700)
c.close(f"{T}: E[Y(1)] lower 0.39", EY1[0], 0.39, 0.005)
c.close(f"{T}: E[Y(1)] upper 0.89", EY1[1], 0.89, 0.005)
c.close(f"{T}: E[Y(0)] lower 0.41", EY0[0], 0.41, 0.005)
c.close(f"{T}: E[Y(0)] upper 0.91", EY0[1], 0.91, 0.005)
c.close(f"{T}: ATE lower -0.52", EY1[0] - EY0[1], -0.52, 0.005)
c.close(f"{T}: ATE upper +0.48", EY1[1] - EY0[0], 0.48, 0.005)
c.close(f"{T}: width exactly 1", (EY1[1] - EY0[0]) - (EY1[0] - EY0[1]), 1.0, 1e-12)
rs = np.random.default_rng(5)
p_t, p1, p0 = rs.uniform(0.01, 0.99, (3, 20000))
lo_m = p_t * p1 - ((1 - p_t) * p0 + p_t)
hi_m = (p_t * p1 + (1 - p_t)) - (1 - p_t) * p0
c.true(f"{T}: binary outcome: width always 1 and interval always contains 0 (20,000 random designs)",
       np.allclose(hi_m - lo_m, 1) and bool(np.all((lo_m <= 0) & (hi_m >= 0))))

# =====================================================================================
T = "Difference in differences: the idea"
ok = True
for drift in np.arange(-3, 3.0001, 0.25):
    ctrl0, ctrl1, tr0, effect = 10, 13, 14, 5
    assumed = tr0 + (ctrl1 - ctrl0)
    trNo1 = assumed + drift
    tr1 = trNo1 + effect
    did = (tr1 - tr0) - (ctrl1 - ctrl0)
    ok &= abs(did - (5 + drift)) < 1e-12 and abs((did - effect) - drift) < 1e-12
    ok &= 8 <= min(ctrl0, tr0, trNo1) and max(tr1, assumed) <= 26          # inside the y-domain
c.true(f"{T}: DiD = 5 + drift, bias = drift exactly, all points inside [8, 26] (slider -3..3)", ok)
c.close(f"{T}: after-only comparison 9", 22 - 13, 9, 0)
c.close(f"{T}: before-after in treated 8", 22 - 14, 8, 0)
c.close(f"{T}: Predict: drift +2 -> DiD 7", (14 + 3 + 2 + 5 - 14) - 3, 7, 0)

T = "Difference in differences in practice"
Xd = [[1, tg, po, tg * po] for tg in (0, 1) for po in (0, 1)]
yd = [10, 13, 14, 22]
b = ols_fit(Xd, yd)
c.close(f"{T}: alpha 10", b[0], 10, 1e-9)
c.close(f"{T}: gamma_group 4", b[1], 4, 1e-9)
c.close(f"{T}: gamma_post 3", b[2], 3, 1e-9)
c.close(f"{T}: beta_DiD 5 = the 2x2 DiD", b[3], 5, 1e-9)

T = "Difference in differences: the formal statement"
# Monte Carlo: levels differ by group, common trend, heterogeneous effects -> DiD hits ATT, not ATE
rs = np.random.default_rng(11)
n = 400_000
lev = rs.normal(0, 1, n)
Tg = (rs.uniform(size=n) < 1 / (1 + np.exp(-2 * lev))).astype(int)        # high-level units select in
tau_i = 1 + 2 * lev + rs.normal(0, 1, n)                                   # effect grows with level
pre = 5 + 3 * lev + rs.normal(0, 1, n)
post = 5 + 3 * lev + 2 + rs.normal(0, 1, n) + Tg * tau_i                   # common trend +2
did_mc = (post[Tg == 1].mean() - pre[Tg == 1].mean()) - (post[Tg == 0].mean() - pre[Tg == 0].mean())
att_mc, ate_mc = tau_i[Tg == 1].mean(), tau_i.mean()
c.close(f"{T}: Theorem 15: DiD targets the ATT (MC, n=400k)", did_mc, att_mc, 0.02)
c.true(f"{T}: ... and not the ATE when effects differ by group", abs(did_mc - ate_mc) > 0.5,
       f"DiD {did_mc:.3f}, ATT {att_mc:.3f}, ATE {ate_mc:.3f}")

# =====================================================================================
# Staggered adoption: TWFE and the Goodman-Bacon decomposition
# =====================================================================================


def twfe(Y, D):
    """TWFE coefficient on D for a balanced panel Y[unit, period] (unit + period dummies)."""
    U, P = Y.shape
    X, y = [], []
    for i in range(U):
        for p in range(P):
            X.append([1] + [1 if i == k else 0 for k in range(1, U)] + [1 if p == k else 0 for k in range(1, P)] + [D[i, p]])
            y.append(Y[i, p])
    return ols_fit(X, y)[-1]


def bacon(Y, starts):
    """Goodman-Bacon (2021) Theorem 1, one unit per timing group; starts[i] = first treated period (1-based) or None."""
    U, P = Y.shape
    nk = 1 / U
    D = np.array([[1 if s is not None and p + 1 >= s else 0 for p in range(P)] for s in starts], float)
    Dt = D - D.mean(1, keepdims=True) - D.mean(0, keepdims=True) + D.mean()
    VD = (Dt ** 2).mean()
    Dbar = D.mean(1)
    out = []

    def dd(tr, co, pre_idx, post_idx):
        return (Y[tr, post_idx].mean() - Y[tr, pre_idx].mean()) - (Y[co, post_idx].mean() - Y[co, pre_idx].mean())

    timed = [i for i, s in enumerate(starts) if s is not None]
    never = [i for i, s in enumerate(starts) if s is None]
    for k in timed:
        tk = starts[k] - 1
        for u in never:
            s_ = (2 * nk) ** 2 * 0.25 * Dbar[k] * (1 - Dbar[k]) / VD
            out.append((s_, dd(k, u, np.arange(0, tk), np.arange(tk, P)), "clean"))
        for l in timed:
            if starts[l] <= starts[k]:
                continue
            tl = starts[l] - 1
            nkl = 0.5
            s_k = ((2 * nk) * (1 - Dbar[l])) ** 2 * nkl * (1 - nkl) * (Dbar[k] - Dbar[l]) / (1 - Dbar[l]) * (1 - Dbar[k]) / (1 - Dbar[l]) / VD
            s_l = ((2 * nk) * Dbar[k]) ** 2 * nkl * (1 - nkl) * (Dbar[l] / Dbar[k]) * (Dbar[k] - Dbar[l]) / Dbar[k] / VD
            out.append((s_k, dd(k, l, np.arange(0, tk), np.arange(tk, tl)), "clean"))
            out.append((s_l, dd(l, k, np.arange(tk, tl), np.arange(tl, P)), "forbidden"))
    return out


T = "Staggered adoption: how TWFE goes wrong"
Yw = np.array([[0, 1, 3], [0, 0, 1]], float)
Dw = np.array([[0, 1, 1], [0, 0, 1]], float)
c.close(f"{T}: average effect over treated cells (1+3+1)/3", (1 + 3 + 1) / 3, 1.67, 0.005)
c.close(f"{T}: TWFE regression gives exactly 0", twfe(Yw, Dw), 0.0, 1e-9)
bw = bacon(Yw, [2, 3])
c.close(f"{T}: clean 2x2 (E vs L, periods 1->2) = +1", bw[0][1], 1.0, 1e-12)
c.close(f"{T}: forbidden 2x2 (L vs E, periods 2->3) = -1", bw[1][1], -1.0, 1e-12)
c.close(f"{T}: Goodman-Bacon weight on each comparison = 1/2", bw[0][0], 0.5, 1e-12)
c.close(f"{T}: weighted average of the 2x2s reproduces TWFE", sum(s * v for s, v, _ in bw), twfe(Yw, Dw), 1e-9)

T = "Staggered adoption, live: watch TWFE flip sign"


def stag(g, never=True):
    P = 8
    cohorts = [("Early", 3, 6), ("Late", 6, 3)] + ([("Never", None, 0)] if never else [])
    Y = np.array([[lev + 0.5 * p + ((1 + g * (p - s)) if s is not None and p >= s else 0) for p in range(1, P + 1)]
                  for _, s, lev in cohorts])
    D = np.array([[1 if s is not None and p >= s else 0 for p in range(1, P + 1)] for _, s, _ in cohorts], float)
    att = (Y - np.array([[lev + 0.5 * p for p in range(1, P + 1)] for _, _, lev in cohorts]))[D == 1].mean()
    return Y, D, twfe(Y, D), att, [s for _, s, _ in cohorts]


_, _, tw0, att0, _ = stag(0)
c.close(f"{T}: growth 0 -> TWFE 1", tw0, 1.0, 1e-9)
c.close(f"{T}: growth 0 -> truth 1", att0, 1.0, 1e-12)
Y1, D1, tw1, att1, st1 = stag(1, True)
c.close(f"{T}: growth 1, never-treated on -> truth 3.00", att1, 3.00, 1e-12)
c.close(f"{T}: growth 1, never-treated on -> TWFE 'about 1.79'", tw1, 1.79, 0.005)
_, _, tw1n, att1n, _ = stag(1, False)
c.close(f"{T}: growth 1, never-treated off -> TWFE 'about 0.2'", tw1n, 0.2, 0.005)
cross = optimize.brentq(lambda g: stag(g, False)[2], 0.5, 2)
c.close(f"{T}: never-treated off -> TWFE crosses zero at growth 1.25", cross, 1.25, 1e-6)
ok_b = True
for nev in (True, False):
    for g in np.arange(0, 2.0001, 0.25):
        Y, D, tw, att, st = stag(g, nev)
        dec = bacon(Y, st)
        ok_b &= abs(sum(s for s, _, _ in dec) - 1) < 1e-9 and abs(sum(s * v for s, v, _ in dec) - tw) < 1e-9
        ok_b &= all(s > 0 for s, _, _ in dec)
c.true(f"{T}: Goodman-Bacon: TWFE = positively weighted average of all 2x2s (both toggles, growth 0..2)", ok_b)
# readout branches over the slider grid
ok_r, hurts_seen = True, []
for nev in (True, False):
    for g in np.round(np.arange(0, 2.0001, 0.05), 2):
        _, _, tw, att, _ = stag(g, nev)
        if tw < -0.005:
            hurts_seen.append((nev, g))
        elif abs(tw - att) < 0.005:
            ok_r &= g == 0                       # "Constant effects" only when growth is 0
        else:
            ok_r &= tw < att                     # "TWFE undershoots" must really undershoot
c.true(f"{T}: readouts true on the whole grid ('constant' only at 0, 'undershoots' always below truth)", ok_r)
c.true(f"{T}: 'hurts' readout appears only with never-treated off and growth > 1.25",
       all((not nev) and g > 1.25 for nev, g in hurts_seen) and len(hurts_seen) > 0)
# modern estimators: with a never-treated cohort, ATT(g,t) against it recovers the truth exactly
P8 = np.arange(8)
cs_cells = []
for i, s in enumerate(st1[:2]):
    for t in range(s - 1, 8):
        cs_cells.append((Y1[i, t] - Y1[i, s - 2]) - (Y1[2, t] - Y1[2, s - 2]))
c.close(f"{T}: Callaway-Sant'Anna (never-treated controls) recovers the truth 3.00", float(np.mean(cs_cells)), 3.00, 1e-12)
# without never-treated: only early cohort, periods 3-5, has a not-yet-treated control
Y1n = stag(1, False)[0]
cs_nyt = [(Y1n[0, t] - Y1n[0, 1]) - (Y1n[1, t] - Y1n[1, 1]) for t in (2, 3, 4)]
c.close(f"{T}: never-treated off: identifiable ATT(early, 3..5) average = 1 + g", float(np.mean(cs_nyt)), 2.0, 1e-12)
c.true(f"{T}: DECK WRONG (notes): with never-treated off no estimator recovers the 3.00 truth "
       "(no untreated unit in periods 6-8); notes must not say CS/SA 'would recover the truth here'",
       "Callaway–Sant'Anna or Sun–Abraham would recover the truth here" not in DECK,
       f"CS/SA identify only ATT(early, 3..5), mean {np.mean(cs_nyt):.2f}, vs truth {att1n:.2f}")

# =====================================================================================
# Instrumental variables
# =====================================================================================
T = "Who does IV tell us about? Compliers"
c.close(f"{T}: illustration -$400 / 0.20 = -$2,000", -400 / 0.20, -2000, 1e-9)
rs = np.random.default_rng(21)
n = 1_000_000


def fair_coin_within_type(typ):
    """Z = fair coin, balanced exactly within each type ("each type equally common in both arms")."""
    Zs = np.zeros(len(typ), int)
    for t in np.unique(typ):
        idx = np.flatnonzero(typ == t)
        Zs[rs.permutation(idx)[: len(idx) // 2]] = 1
    return Zs


typ = rs.choice(3, size=n, p=[0.15, 0.20, 0.65])   # AT, C, NT
Z = fair_coin_within_type(typ)
eff = np.select([typ == 0, typ == 1, typ == 2], [3.0, -2.0, 1.0])
Y0 = 30 + np.select([typ == 0, typ == 1, typ == 2], [4.0, 0.0, -1.0]) + rs.normal(0, 3, n)
Tz = np.where(typ == 0, 1, np.where(typ == 1, Z, 0))
Yo = Y0 + eff * Tz
wald = (Yo[Z == 1].mean() - Yo[Z == 0].mean()) / (Tz[Z == 1].mean() - Tz[Z == 0].mean())
c.close(f"{T}: Theorem 16: Wald ratio = LATE for compliers (MC, heterogeneous effects; SE ~0.03)", wald, -2.0, 0.12)
c.true(f"{T}: ... which differs from the ATE here", abs(wald - eff.mean()) > 1, f"ATE {eff.mean():.2f}")
# with defiers (monotonicity fails) the ratio is not the compliers' effect
typ = rs.choice(4, size=n, p=[0.15, 0.20, 0.60, 0.05])
Z = fair_coin_within_type(typ)
eff = np.select([typ == 0, typ == 1, typ == 2, typ == 3], [3.0, -2.0, 1.0, 4.0])
Tz = np.select([typ == 0, typ == 1, typ == 2, typ == 3], [np.ones(n), Z, np.zeros(n), 1 - Z]).astype(int)
Yo = 30 + rs.normal(0, 3, n) + eff * Tz
wald_d = (Yo[Z == 1].mean() - Yo[Z == 0].mean()) / (Tz[Z == 1].mean() - Tz[Z == 0].mean())
c.close(f"{T}: with 5% defiers the Wald ratio = (0.2(-2) - 0.05(4))/0.15 = -4, nobody's effect", wald_d, -4.0, 0.15)

T = "Why the ratio isolates the compliers"
c.close(f"{T}: numerator 0.20 x (-2000)", 0.20 * -2000, -400, 1e-9)

T = "Instrumental variables, live: divide by the compliers"


def iv_pop(cc, G, tau, ex):
    a, base = 0.15, 30
    d = -0.5 if ex else 0
    types = [(a, 1, 1, base + G), (cc, 0, 1, base), (1 - a - cc, 0, 0, base)]
    s = dict(t1=0, y1=0, t0=0, y0=0, z1=0, z0=0, tz1=0, tz0=0)
    for p, t0, t1, m in types:
        for z in (0, 1):
            w = p / 2
            t = t1 if z else t0
            y = m + tau * t + d * z
            if t:
                s["t1"] += w; s["y1"] += w * y
            else:
                s["t0"] += w; s["y0"] += w * y
            if z:
                s["z1"] += w * y; s["tz1"] += w * t
            else:
                s["z0"] += w * y; s["tz0"] += w * t
    itt, fs = (s["z1"] - s["z0"]) * 2, (s["tz1"] - s["tz0"]) * 2
    return s["y1"] / s["t1"] - s["y0"] / s["t0"], itt, fs, itt / fs


nv, itt, fs, wd = iv_pop(0.2, 4, -2, False)
c.close(f"{T}: defaults: numerator -0.40 ($k)", itt, -0.40, 1e-9)
c.close(f"{T}: defaults: denominator 0.20", fs, 0.20, 1e-9)
c.close(f"{T}: defaults: IV -2.00", wd, -2.00, 1e-9)
c.close(f"{T}: defaults: naive +0.40", nv, 0.40, 1e-9)
mx = 0.0
for cc in np.arange(0.02, 0.6001, 0.01):
    for G in np.arange(0, 10.001, 0.5):
        for tau in np.arange(-5, 5.001, 0.5):
            for ex in (False, True):
                _, _, fs_, wd_ = iv_pop(cc, G, tau, ex)
                mx = max(mx, abs(wd_ - (tau + (-0.5 if ex else 0) / cc)), abs(fs_ - cc))
c.true(f"{T}: IV = tau - 0.5/c (exclusion off: = tau) and denominator = c over every slider setting",
       mx < 1e-9, f"max error {mx:.1e}")
# DECK WRONG (NIT): with head start 0 the naive comparison is unbiased, yet the readout says it is biased
nv0 = iv_pop(0.2, 0, -2, False)[0]
ro = DECK[DECK.find("Denominator (share moved by the draft)"):]
ro = ro[:ro.find("</div>`")]
c.true(f"{T}: DECK WRONG (NIT): readout '✓ The naive comparison is biased by the volunteers' head start' "
       "must not show when the head start is 0", abs(nv0 - (-2)) < 1e-9 and "ivG" in ro,
       f"at head start 0 naive = {nv0:.2f} = truth")

T = "Instrumental variables with real samples: weak instruments"


def iv_samples(n, cc, ex=False, draw=0):
    a, G, tau, sig, base = 0.15, 4, -2, 3, 30
    d = -0.5 if ex else 0
    U = m32_stream(3933 + 7919 * draw, 500 * (2 * n + 4) + 1000)
    pos, est, F = 0, [], []
    for _ in range(500):
        blk = U[pos:pos + 2 * n]
        pos += 2 * n
        u, z = blk[0::2], (blk[1::2] < 0.5).astype(int)
        at = u < a
        ti = (at | ((z == 1) & (u < a + cc))).astype(int)
        y = base + G * at + tau * ti + d * z
        m = [int((z == 0).sum()), int((z == 1).sum())]
        if not m[0] or not m[1]:
            continue
        t = [int(ti[z == 0].sum()), int(ti[z == 1].sum())]
        ys = [float(y[z == 0].sum()), float(y[z == 1].sum())]
        for zz in (0, 1):
            u1 = U[pos]; pos += 1
            while u1 == 0:
                u1 = U[pos]; pos += 1
            ys[zz] += sig * math.sqrt(m[zz]) * math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * U[pos])
            pos += 1
        q1, q0 = t[1] / m[1], t[0] / m[0]
        f_ = q1 - q0
        se2 = q1 * (1 - q1) / m[1] + q0 * (1 - q0) / m[0]
        with np.errstate(divide="ignore"):
            est.append(np.float64(ys[1] / m[1] - ys[0] / m[0]) / np.float64(f_))
        F.append(f_ * f_ / se2 if se2 > 0 else 0)
    est = np.array(est)
    naive = (a * (base + G + tau + d / 2) + cc / 2 * (base + tau + d)) / (a + cc / 2) \
        - (cc / 2 * base + (1 - a - cc) * (base + d / 2)) / (1 - a - cc / 2)
    return dict(med=np.quantile(est, 0.5), q05=np.quantile(est, 0.05), q95=np.quantile(est, 0.95),
                fMed=float(np.median(F)), off=float(np.mean((est < -12) | (est > 8))), naive=naive, target=tau + d / cc)


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    r20 = iv_samples(1000, 0.2)
    r10 = iv_samples(1000, 0.1)
    r03 = iv_samples(1000, 0.03)
    r03h = iv_samples(500, 0.03)
    rex = iv_samples(1000, 0.2, ex=True)
c.close(f"{T}: defaults: middle 90% lower end 'roughly -4'", r20["q05"], -4, 0.5)
c.close(f"{T}: defaults: middle 90% upper end 'roughly 0'", r20["q95"], 0, 0.5)
c.close(f"{T}: defaults: median ~ truth -2", r20["med"], -2, 0.1)
c.close(f"{T}: defaults: median first-stage F 'about 57'", r20["fMed"], 57, 1.0)
# independent truth: delta-method SD of the Wald ratio = 2 sqrt(Var eps) / (c sqrt n), Var eps = G^2 a(1-a) + sigma^2
sd_as = 2 * math.sqrt(16 * 0.15 * 0.85 + 9) / (0.2 * math.sqrt(1000))
c.close(f"{T}: defaults: 90% width vs asymptotic 2*1.645*SD", r20["q95"] - r20["q05"], 2 * 1.645 * sd_as, 0.25)
lam = 0.2 ** 2 / ((0.35 * 0.65 + 0.15 * 0.85) / 500)
c.close(f"{T}: defaults: median F vs noncentral chi2(1, lambda) median", r20["fMed"], stats.ncx2.median(1, lam), 2.0)
c.close(f"{T}: complier share 0.1: F 'about 16'", r10["fMed"], 16, 0.6)
c.close(f"{T}: complier share 0.1: spread 'roughly doubles'", (r10["q95"] - r10["q05"]) / (r20["q95"] - r20["q05"]), 2.0, 0.2)
c.close(f"{T}: complier share 0.03: 'about a quarter' off the chart", r03["off"], 0.25, 0.05)
c.true(f"{T}: complier share 0.03: F 'below 2'", r03["fMed"] < 2, f"F = {r03['fMed']:.2f}")
c.close(f"{T}: complier share 0.03: median 'around -1'", r03["med"], -1, 0.25)
c.close(f"{T}: complier share 0.03, n = 500: median 'near 0'", r03h["med"], 0, 0.3)
c.close(f"{T}: naive population value at c = 0.03", r03["naive"], 1.636, 0.001)
c.close(f"{T}: exclusion fails (c = 0.2): histogram centred on -2 - 0.5/0.2 = -4.5", rex["med"], rex["target"], 0.15)
c.true(f"{T}: readouts at these settings: strong at 0.2 and 0.1 (F >= 10), weak at 0.03",
       r20["fMed"] >= 10 and r10["fMed"] >= 10 and r03["fMed"] < 10)
# independent MC (numpy RNG, 4000 studies): weak-IV median slides toward the naive value
rs = np.random.default_rng(7)
R, n_, cc = 4000, 1000, 0.03
u = rs.uniform(size=(R, n_))
z = rs.integers(0, 2, (R, n_))
ti = (u < 0.15) | ((z == 1) & (u < 0.15 + cc))
y = 30 + 4 * (u < 0.15) - 2 * ti + rs.normal(0, 3, (R, n_))
num = (y * z).sum(1) / z.sum(1) - (y * (1 - z)).sum(1) / (1 - z).sum(1)
den = (ti * z).sum(1) / z.sum(1) - (ti * (1 - z)).sum(1) / (1 - z).sum(1)
with np.errstate(divide="ignore", invalid="ignore"):
    med_mc = float(np.median(num / den))
c.close(f"{T}: independent MC (4000 studies) confirms weak-IV median ~ -1 at c = 0.03", med_mc, -1, 0.3)

T = "Instrumental variables in practice"
# with one binary instrument and no controls, 2SLS = Wald ratio
rs = np.random.default_rng(3)
n = 5000
Z = rs.integers(0, 2, n).astype(float)
Tt = ((rs.uniform(size=n) < 0.15) | ((Z == 1) & (rs.uniform(size=n) < 0.3))).astype(float)
Yv = 1 - 2 * Tt + rs.normal(0, 1, n)
X1 = np.column_stack([np.ones(n), Z])
that = X1 @ np.linalg.lstsq(X1, Tt, rcond=None)[0]
b2 = np.linalg.lstsq(np.column_stack([np.ones(n), that]), Yv, rcond=None)[0][1]
wr = (Yv[Z == 1].mean() - Yv[Z == 0].mean()) / (Tt[Z == 1].mean() - Tt[Z == 0].mean())
c.close(f"{T}: 2SLS with one binary instrument = Wald ratio", b2, wr, 1e-9)

# =====================================================================================
T = "RDD live: choosing the bandwidth"
rng = mulberry32(219)
rd = []
for _ in range(600):
    x = 2 * rng() - 1
    yt = 0.4 + 0.9 * x + 1.5 * x ** 3 + 0.5 * (x >= 0)
    rd.append((x, yt, yt + 0.25 * randn(rng)))
rd = np.array(rd)


def rd_side(h, sgn, col):
    x = rd[:, 0]
    m = ((x >= 0) == (sgn > 0)) & (np.abs(x) < h)
    x, v = x[m], rd[m, col]
    w = 1 - np.abs(x) / h
    sw, sx, sy, sxx, sxy = w.sum(), (w * x).sum(), (w * v).sum(), (w * x * x).sum(), (w * x * v).sum()
    sw2, sw2x, sw2xx = (w * w).sum(), (w * w * x).sum(), (w * w * x * x).sum()
    det = sw * sxx - sx * sx
    bb = (sw * sxy - sx * sy) / det
    aa = (sy - bb * sx) / sw
    var_a = 0.25 ** 2 * (sxx * sxx * sw2 - 2 * sxx * sx * sw2x + sx * sx * sw2xx) / det ** 2
    return aa, bb, int(m.sum()), var_a, x, w


def rd_fit(h):
    L, R_ = rd_side(h, -1, 2), rd_side(h, 1, 2)
    bias = (rd_side(h, 1, 1)[0] - rd_side(h, -1, 1)[0]) - 0.5
    return R_[0] - L[0], (0 if abs(bias) < 0.0005 else bias), math.sqrt(L[3] + R_[3]), L[2] + R_[2]


tau3, bias3, sd3, k3 = rd_fit(0.3)
c.close(f"{T}: h = 0.3: estimate 0.494", tau3, 0.494, 0.0005)
c.close(f"{T}: h = 0.3: bias 'about -0.008'", bias3, -0.008, 0.0005)
c.close(f"{T}: h = 0.3: noise SD 'about 0.08'", sd3, 0.08, 0.005)
tau1, bias1, sd1, k1 = rd_fit(1.0)
c.close(f"{T}: h = 1: all 600 points used", k1, 600, 0)
c.close(f"{T}: h = 1: noise SD 'falls to 0.05'", sd1, 0.05, 0.005)
c.close(f"{T}: h = 1: estimate 0.19", tau1, 0.19, 0.005)
c.close(f"{T}: h = 1: bias -0.32", bias1, -0.32, 0.005)
tau6, bias6, sd6, k6 = rd_fit(0.06)
c.close(f"{T}: h = 0.06: 38 points used", k6, 38, 0)
c.close(f"{T}: h = 0.06: noise SD 0.18", sd6, 0.18, 0.005)
c.close(f"{T}: h = 0.06: estimate 0.16", tau6, 0.16, 0.005)
c.true(f"{T}: h = 0.06: bias 'essentially zero' (shown as 0.000)", bias6 == 0)
# independent: varA formula = sandwich variance of the WLS intercept
aa, bb, kk, var_a, xs, ws = rd_side(0.3, 1, 2)
Xm = np.column_stack([np.ones(len(xs)), xs])
Ainv = np.linalg.inv(Xm.T @ (Xm * ws[:, None]))
c.close(f"{T}: deck's intercept variance = WLS sandwich 0.25^2 (X'WX)^-1 X'W^2X (X'WX)^-1",
        var_a, (0.25 ** 2 * Ainv @ (Xm.T @ (Xm * (ws ** 2)[:, None])) @ Ainv)[0, 0], 1e-12)
# independent: population bias of a triangular-kernel local line on a uniform design is -0.30 h^3 (2 x 1.5 x -0.1)
c.close(f"{T}: h = 1 sample bias vs population bias -0.30", bias1, -0.30, 0.03)
# readout branches
branches = {}
for i in range(5, 101):
    h = i / 100
    _, bias, sd, _ = rd_fit(h)
    br = "wide" if abs(bias) > sd else ("narrow" if sd > 0.12 else "ok")
    branches.setdefault(br, []).append(h)
    if br == "narrow":
        assert abs(bias) < 0.005, h
c.true(f"{T}: readouts: 'narrow' only below h = 0.15 (with |bias| < 0.005), 'wide' only from h = 0.6",
       max(branches["narrow"]) < 0.15 and min(branches["wide"]) >= 0.6 and min(branches["ok"]) >= 0.15)
# independent MC: RMSE-optimal bandwidth "around 0.4-0.5"
rs = np.random.default_rng(2)
hs = np.round(np.arange(0.1, 1.0001, 0.05), 2)
R = 1500
X = rs.uniform(-1, 1, (R, 600))
Yr = 0.4 + 0.9 * X + 1.5 * X ** 3 + 0.5 * (X >= 0) + 0.25 * rs.standard_normal((R, 600))
rmse = []
for h in hs:
    ests = 0
    for sgn in (1, -1):
        m = ((X >= 0) == (sgn > 0)) & (np.abs(X) < h)
        w = np.where(m, 1 - np.abs(X) / h, 0)
        sw, sx, sy = w.sum(1), (w * X).sum(1), (w * Yr).sum(1)
        sxx, sxy = (w * X * X).sum(1), (w * X * Yr).sum(1)
        bb = (sw * sxy - sx * sy) / (sw * sxx - sx * sx)
        ests = ests + sgn * (sy - bb * sx) / sw
    rmse.append(math.sqrt(np.mean((ests - 0.5) ** 2)))
h_opt = hs[int(np.argmin(rmse))]
c.true(f"{T}: MC (1500 samples): RMSE smallest 'around h = 0.4-0.5'", 0.4 <= h_opt <= 0.5, f"argmin h = {h_opt}")
hh = np.linspace(0.1, 1, 100001)
c.close(f"{T}: analytic MSE 0.09 h^6 + 0.002/h minimised near 0.45", hh[np.argmin(0.09 * hh ** 6 + 0.002 / hh)], 0.45, 0.01)

# =====================================================================================
T = "Synthetic control: a data-driven doppelgänger"
c.close(f"{T}: smallest placebo p-value with 38 donors, 1/39", 1 / 39, 0.026, 0.0005)
c.true(f"{T}: DECK WRONG (NIT): ADH's pre-period is 1970-1988 (Prop 99 in force Jan 1989), so the sum runs over yr <= 1988",
       r"\sum_{\text{yr} < 1988}" not in DECK, "objective currently sums over yr < 1988, dropping 1988")

T = "Synthetic control, live: build the doppelgänger"
rng = mulberry32(4073)
T0, TT = 10, 16
spec = [("A", 125, -0.3), ("B", 110, -3.5), ("C", 160, -2.0), ("D", 90, 2.0), ("E", 100, -1.5), ("F", 175, -4.0)]
Dn = np.array([[lev + sl * t + randn(rng) for t in range(TT)] for _, lev, sl in spec])
wTrue = np.array([0.5, 0.3, 0, 0, 0.2, 0])
effect = [0 if t < T0 else -1.5 * (t - T0 + 1) for t in range(TT)]
treated = np.array([wTrue @ Dn[:, t] + 0.6 * randn(rng) + effect[t] for t in range(TT)])
true_eff = float(np.mean(effect[T0:]))


def sc_fit_deck(y, Dm):
    J = len(Dm)
    best, best_sse = None, np.inf
    for mask in range(1, 1 << J):
        S = [j for j in range(J) if mask >> j & 1]
        k = len(S)
        A = np.zeros((k + 1, k + 1))
        bv = np.zeros(k + 1)
        for p in range(k):
            for q in range(k):
                A[p, q] = 2 * Dm[S[p], :T0] @ Dm[S[q], :T0]
            bv[p] = 2 * Dm[S[p], :T0] @ y[:T0]
            A[p, k] = A[k, p] = 1
        bv[k] = 1
        try:
            sol = np.linalg.solve(A, bv)[:k]
        except np.linalg.LinAlgError:
            continue
        if not (np.all(np.isfinite(sol)) and np.all(sol >= -1e-9)):
            continue
        w = np.zeros(J)
        w[S] = np.maximum(0, sol)
        sse = np.sum((y[:T0] - w @ Dm[:, :T0]) ** 2)
        if sse < best_sse:
            best, best_sse = w, sse
    return best / best.sum()


def sc_fit_ref(y, Dm):
    J = len(Dm)
    r = optimize.minimize(lambda w: np.sum((y[:T0] - w @ Dm[:, :T0]) ** 2), np.ones(J) / J, method="SLSQP",
                          bounds=[(0, 1)] * J, constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},),
                          options={"ftol": 1e-14, "maxiter": 1000})
    return r.x


def rmspe(y, b, f, t):
    return math.sqrt(np.mean((y[f:t] - b[f:t]) ** 2))


c.close(f"{T}: true average effect over years 11-16", true_eff, -5.25, 1e-12)
c.true(f"{T}: all series inside the y-domain [50, 180]", Dn.min() > 50 and Dn.max() < 180 and 50 < treated.min() and treated.max() < 180,
       f"donors {Dn.min():.1f}..{Dn.max():.1f}")
syn_eq = np.ones(6) / 6 @ Dn
c.close(f"{T}: equal weights: pre-program miss 'about 11 packs'", rmspe(treated, syn_eq, 0, T0), 11, 0.5)
c.close(f"{T}: equal weights: 'effect' 'about -16'", float(np.mean((treated - syn_eq)[T0:])), -16, 0.3)
c.close(f"{T}: equal weights: 'three times the truth'", float(np.mean((treated - syn_eq)[T0:])) / true_eff, 3, 0.1)
w_opt = sc_fit_deck(treated, Dn)
w_ref = sc_fit_ref(treated, Dn)
c.close(f"{T}: Optimize = exact simplex least squares (max |w - SLSQP w|)", float(np.max(np.abs(w_opt - w_ref))), 0, 1e-4)
c.true(f"{T}: Optimize weights are on the simplex", bool(np.all(w_opt >= 0)) and abs(w_opt.sum() - 1) < 1e-12)
syn_opt = w_opt @ Dn
c.close(f"{T}: Optimize: pre-program miss 'about 0.3'", rmspe(treated, syn_opt, 0, T0), 0.3, 0.05)
c.close(f"{T}: Optimize: estimated effect 'about -5.0'", float(np.mean((treated - syn_opt)[T0:])), -5.0, 0.1)
c.true(f"{T}: Optimize finds weights different from the generating ones, with a better pre-fit",
       np.max(np.abs(w_opt - wTrue)) > 0.1 and rmspe(treated, syn_opt, 0, T0) < rmspe(treated, wTrue @ Dn, 0, T0),
       f"w = {np.round(w_opt, 2).tolist()}")
units = [("Our state", treated, Dn)] + [(spec[j][0], Dn[j], np.delete(Dn, j, 0)) for j in range(6)]
ratios, pre_miss = [], {}
for name, yv, Ds in units:
    bb = sc_fit_deck(yv, Ds) @ Ds
    ratios.append(rmspe(yv, bb, T0, TT) / rmspe(yv, bb, 0, T0))
    pre_miss[name] = rmspe(yv, bb, 0, T0)
rank = 1 + sum(r >= ratios[0] for r in ratios[1:])
c.close(f"{T}: placebo: our state ranks 1 of 7", rank, 1, 0)
c.close(f"{T}: placebo: p-value 1/7 ~ 0.14", rank / 7, 0.14, 0.003)
worst2 = sorted(pre_miss, key=pre_miss.get)[-2:]
c.true(f"{T}: placebo: worst pre-fits are the extreme donors (D: only rising state, F: highest)",
       set(worst2) == {"D", "F"}, f"pre-RMSPE {({k: round(v, 1) for k, v in pre_miss.items()})}")

# =====================================================================================
# Casebook internal arithmetic
# =====================================================================================
T = "Colombia: vouchers by lottery, scholarships by cutoff"
c.close(f"{T}: PACES first stage 0.90 - 0.24", 0.90 - 0.24, 0.66, 1e-12)
c.close(f"{T}: PACES 10 / 0.66 'about 15'", 10 / 0.66, 15, 0.2)
c.true(f"{T}: Ser Pilo Paga 56.5-86.5 % rounds to '57-87 %'", round(56.5 + 1e-9) == 57 and round(86.5 + 1e-9) == 87)
T = "Paying poor families to send children to school"
c.close(f"{T}: PROGRESA 314 + 181 villages", 314 + 181, 495, 0)
T = "UK health policy: smoking bans and the sugar levy"
c.close(f"{T}: 3,235 -> 2,684 is a 17 % fall", 100 * (3235 - 2684) / 3235, 17, 0.1)
c.close(f"{T}: rough DiD -17 - (-4)", -17 - (-4), -13, 0)
c.close(f"{T}: same DiD on the ratio scale, 0.83/0.96 - 1 (%)", 100 * (0.83 / 0.96 - 1), -13.5, 0.1)
c.close(f"{T}: Helena 40 -> 24 (%)", 100 * (24 - 40) / 40, -40, 0)
c.close(f"{T}: SDIL 1.6 pp = 8 % implies a ~20 % baseline (plausible for year-6 girls)", 1.6 / 0.08, 20, 0.01)
T = "France: when helping some people hurts others"
c.close(f"{T}: +1.7 pp = +11 % implies a ~15 % baseline stable-job rate", 1.7 / 0.11, 15.5, 0.1)
T = "Germany: a birthday cutoff, a minimum wage, and reunification"
c.close(f"{T}: minimum wage 26.6 % - 20.6 %", 26.6 - 20.6, 6, 1e-9)
c.close(f"{T}: 'about 1,800 births a day' (~675k births a year)", 675_000 / 365, 1800, 100)
c.close(f"{T}: reunification 1,600 = 8 % implies ~US$20,000 GDP per head in 1990", 1600 / 0.08, 20000, 1)
T = "Bond markets and AI"
c.close(f"{T}: ECB 2.19 bn = 25 % implies ~8.8 bn baseline issuance", 2.19 / 0.25, 8.76, 0.01)

# =====================================================================================
T = "Two cutoffs, two edges: Ser Pilo Paga in 3D (rdd2 scene)"
m = re.search(r"const SC = ([\d.]+), WC = ([\d.]+)", SCENES)
m2 = re.search(r"eligible\(s, w\) \? ([\d.]+) \+ ([\d.]+) \* Math\.min\(1, Math\.max\(0, \(WC - w\) / (\d+)\)\)", SCENES)
m3 = re.search(r"expit\((-?[\d.]+) \+ ([\d.]+) \* \(s - SC\) \+ ([\d.]+) \* \(w - WC\)\)", SCENES)
c.true(f"{T}: constants parsed from assets/three-scenes.js", bool(m and m2 and m3))
SCc, WCc = float(m.group(1)), float(m.group(2))
e0, e1, span = float(m2.group(1)), float(m2.group(2)), float(m2.group(3))
b0, bs, bw_ = (float(g) for g in m3.groups())


def P_enrol(s, w):
    base = 1 / (1 + math.exp(-(b0 + bs * (s - SCc) + bw_ * (w - WCc))))
    eff_ = (e0 + e1 * min(1, max(0, (WCc - w) / span))) if (s >= SCc and w < WCc) else 0
    return min(0.98, base + eff_)


ws_ = np.linspace(WCc - 40, WCc - 1e-9, 4001)          # plotted SISBEN range on the eligible side: 17.21..57.21
exam_jumps = [P_enrol(SCc, w) - P_enrol(SCc - 1e-6, w) for w in ws_]
c.close(f"{T}: average jump along the exam edge (SISBEN 17.21..57.21) = +19 pp", 100 * float(np.mean(exam_jumps)), 19, 0.05)
sis_jumps = [P_enrol(s, WCc - 1e-6) - P_enrol(s, WCc) for s in np.linspace(SCc, 370, 601)]
c.true(f"{T}: jump along the SISBEN edge = +13 pp at every exam score 310..370",
       max(abs(100 * j - 13) for j in sis_jumps) < 0.01)
c.true(f"{T}: no jump where only one condition holds (exam >= 310 but SISBEN above the line, and vice versa)",
       abs(P_enrol(SCc, 70) - P_enrol(SCc - 1e-6, 70)) < 1e-4 and abs(P_enrol(300, WCc - 1e-6) - P_enrol(300, WCc)) < 1e-4)
c.true(f"{T}: the 0.98 cap never binds on the plotted surface",
       max(P_enrol(s, w) for s in np.linspace(250, 370, 121) for w in np.linspace(17.21, 97.21, 81)) < 0.98)
c.close(f"{T}: default exam walk (SISBEN 47.6) shows +16 pp", 100 * (P_enrol(SCc, 97.21 - 80 * 0.62) - P_enrol(SCc - 1e-6, 97.21 - 80 * 0.62)), 16, 0.5)
c.true(f"{T}: status box quotes +19 pp and +13 pp", "<b>+19 pp</b>" in SCENES and "<b>+13 pp</b>" in SCENES)

# Review fixes: E-value derivation arithmetic and RDD "numbers first"
c.close("Where the E-value comes from: 1.97^2", 1.97 ** 2, 3.88, 0.005)
c.close("Where the E-value comes from: 2*1.97 - 1", 2 * 1.97 - 1, 2.94, 1e-9)
c.close("Where the E-value comes from: E^2/(2E-1) recovers RR", 1.97 ** 2 / (2 * 1.97 - 1), 1.32, 0.005)
c.true("Where the E-value comes from: slide quotes 3.88 / 2.94 = 1.32", "= 3.88 / 2.94 = 1.32" in DECK)
c.close("RDD idea: illustrative jump 3.20 - 2.90", 3.20 - 2.90, 0.30, 1e-9)
c.true("RDD idea: slide quotes 2.90, 3.20, 0.30", "average a **2.90**" in DECK and "average **3.20**" in DECK and "**0.30** grade points" in DECK)
c.done()
