#!/usr/bin/env python3
"""Regression suite for Section 4 of index.en.qmd, "Classical Estimation".

Re-derives every number on the slides, readouts and speaker notes (regression
adjustment, FWL, regression weights vs ATE/ATT, g-computation, propensity score,
IPW, ESS, Hajek/ATT weights, matching, AIPW and double robustness, the estimator
lab, classical SE/CI and the coverage simulation), replays the seeded {ojs}
simulations bit for bit (the vectorized mulberry32 below is checked against
deckjs.mulberry32, and the lab/overlap/matching ports were cross-checked against
the deck's own JS in node), and tests the readout messages against the numbers
the simulations actually produce.

Checks that encode a correction to the deck are marked "DECK FIX NEEDED" in a
comment: they fail until the deck is fixed. Where a readout's message logic is
mirrored here (deck_*_message), update the mirror when the deck's logic changes.

Run:  cd verify && python3 04_classical_estimation.py     (numpy + scipy, ~30 s)
"""
import math
import os
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import norm

from deckjs import Checker, logit_fit, mulberry32, pnorm, qnorm

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "..", "index.en.qmd"), encoding="utf-8") as fh:
    DECK = fh.read()

C = Checker("04 Classical Estimation (index.en.qmd)")


# ----------------------------------------------------------------------------
# Vectorized mulberry32 (mulberry32 is a counter-based hash: state k is
# seed + k * 0x6D2B79F5, so the whole stream can be built at once).
# ----------------------------------------------------------------------------
def m32_stream(seed, count):
    k = np.arange(1, count + 1, dtype=np.uint64)
    a = ((np.uint64(seed & 0xFFFFFFFF) + k * np.uint64(0x6D2B79F5)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    with np.errstate(over="ignore"):
        t = (a ^ (a >> np.uint32(15))) * (a | np.uint32(1))
        t = (t + (t ^ (t >> np.uint32(7))) * (t | np.uint32(61))) ^ t
        out = t ^ (t >> np.uint32(14))
    return out.astype(np.float64) / 4294967296.0


def bm(u, v):
    """Box-Muller exactly as the deck's randn (u must be > 0; asserted by callers)."""
    return np.sqrt(-2 * np.log(u)) * np.cos(2 * np.pi * v)


def expit(z):
    return 1 / (1 + np.exp(-z))


ok = True
for seed in (7, 8, 42, 99, 1000, 2026):
    r = mulberry32(seed)
    ok &= np.array_equal(np.array([r() for _ in range(3000)]), m32_stream(seed, 3000))
C.true("[helpers] vectorized mulberry32 stream == deckjs.mulberry32 (seeds 7, 8, 42, 99, 1000, 2026)", ok)


def pp(x):
    return 100 * x


# ============================================================================
# 1. Kidney stones (Charig et al. 1986): A small 81/87, A large 192/263,
#    B small 234/270, B large 55/80.
# ============================================================================
S = dict(As=81, Al=192, Bs=234, Bl=55)
M = dict(As=87, Al=263, Bs=270, Bl=80)
rate = {k: S[k] / M[k] for k in S}
N = 700
p_s, p_l = 357 / N, 343 / N
tau_s, tau_l = rate["As"] - rate["Bs"], rate["Al"] - rate["Bl"]
ATE = p_s * tau_s + p_l * tau_l
e_s, e_l = 87 / 357, 263 / 343

# individual-level data: T (1 = A), L (1 = large stone), Y (1 = success)
T_, L_, Y_ = [], [], []
for (t, l, k) in [(1, 0, "As"), (1, 1, "Al"), (0, 0, "Bs"), (0, 1, "Bl")]:
    T_ += [t] * M[k]
    L_ += [l] * M[k]
    Y_ += [1] * S[k] + [0] * (M[k] - S[k])
T_, L_, Y_ = np.array(T_, float), np.array(L_, float), np.array(Y_, float)
ONE = np.ones(N)

C.close("[Regression adjustment · notes] cell rate A small (%)", pp(rate["As"]), 93.1, 0.05)
C.close("[Regression adjustment · notes] cell rate A large (%)", pp(rate["Al"]), 73.0, 0.05)
C.close("[Regression adjustment · notes] cell rate B small (%)", pp(rate["Bs"]), 86.7, 0.05)
C.close("[Regression adjustment · notes] cell rate B large (%)", pp(rate["Bl"]), 68.75, 1e-9)
X_sat = np.column_stack([ONE, T_, L_, T_ * L_])
fit_sat = np.linalg.lstsq(X_sat, Y_, rcond=None)[0]
C.close("[Regression adjustment · notes] saturated LPM reproduces the cell rates (max abs error)",
        np.max(np.abs(X_sat @ fit_sat - np.where(T_ == 1, np.where(L_ == 1, rate["Al"], rate["As"]),
                                                   np.where(L_ == 1, rate["Bl"], rate["Bs"])))), 0, 1e-12)

beta_reg = np.linalg.lstsq(np.column_stack([ONE, T_, L_]), Y_, rcond=None)[0][1]
C.close("[Regression adjustment] OLS of success on T + large-stone dummy, beta_T (pp)", pp(beta_reg), 5.38, 0.005)
C.close("[g-computation] tau(small) (pp)", pp(tau_s), 6.44, 0.005)
C.close("[g-computation] tau(large) (pp)", pp(tau_l), 4.25, 0.005)
C.close("[g-computation] P(small) = 357/700", p_s, 0.51, 0.005)
C.close("[g-computation] mu1 averaged over all 700 (%)", pp(p_s * rate["As"] + p_l * rate["Al"]), 83.3, 0.05)
C.close("[g-computation] mu0 averaged over all 700 (%)", pp(p_s * rate["Bs"] + p_l * rate["Bl"]), 77.9, 0.05)
C.close("[g-computation] ATE by standardization (pp)", pp(ATE), 5.37, 0.005)
g_int = np.mean(fit_sat[1] + fit_sat[3] * L_)
C.close("[g-computation] lm(Y ~ T * X) predict-both-arms code gives the ATE (pp)", pp(g_int), pp(ATE), 1e-9)
C.close("[Classical inference · notes] naive difference A - B (pp)", pp(273 / 350 - 289 / 350), -4.6, 0.05)

# --- regression weights (Angrist 1998) ---
w_s, w_l = p_s * e_s * (1 - e_s), p_l * e_l * (1 - e_l)
C.close("[When the coefficient is not the ATE · notes] raw weight small = 0.51*0.244*0.756", w_s, 0.094, 0.0005)
C.close("[When the coefficient is not the ATE · notes] raw weight large = 0.49*0.767*0.233", w_l, 0.088, 0.0005)
C.close("[When the coefficient is not the ATE] normalized regression weight on small stones", w_s / (w_s + w_l), 0.52, 0.005)
C.close("[When the coefficient is not the ATE] Angrist weighted average == in-sample OLS beta_T (pp)",
        pp((w_s * tau_s + w_l * tau_l) / (w_s + w_l)), pp(beta_reg), 1e-9)
w_l98 = p_l * 0.98 * 0.02
C.close("[When the coefficient is not the ATE] e(large)=0.98: normalized weight on large stones",
        w_l98 / (w_s + w_l98), 0.09, 0.005)
C.close("[When the coefficient is not the ATE] e(large)=0.98: beta_T (pp)",
        pp((w_s * tau_s + w_l98 * tau_l) / (w_s + w_l98)), 6.2, 0.05)


def es_re(es, el):
    """Port of the esRe cell (sliders e(small), e(large))."""
    e = dict(s=es, l=el)
    p = dict(s=p_s, l=p_l)
    tau = dict(s=pp(tau_s), l=pp(tau_l))
    rules = {"ATE": lambda x: p[x], "ATT": lambda x: p[x] * e[x], "Reg": lambda x: p[x] * e[x] * (1 - e[x])}
    out = {}
    for k, w in rules.items():
        ws = w("s") / (w("s") + w("l"))
        out[k] = ws * tau["s"] + (1 - ws) * tau["l"]
    return out


r0 = es_re(0.24, 0.77)
C.close("[Regression vs ATE vs ATT · notes] sliders 0.24/0.77: regression beta", r0["Reg"], 5.38, 0.005)
C.close("[Regression vs ATE vs ATT · notes] sliders 0.24/0.77: ATE", r0["ATE"], 5.37, 0.005)
C.close("[Regression vs ATE vs ATT · notes] sliders 0.24/0.77: ATT", r0["ATT"], 4.79, 0.005)
r1 = es_re(0.24, 0.98)
C.close("[Regression vs ATE vs ATT · notes] e(large)=0.98: beta jumps to 6.2", r1["Reg"], 6.2, 0.05)
C.true("[Regression vs ATE vs ATT · notes] e(large)=0.98: ATT moves toward 4.25, ATE unchanged",
       r1["ATT"] < r0["ATT"] and abs(r1["ATE"] - r0["ATE"]) < 1e-12, f"ATT {r0['ATT']:.3f} -> {r1['ATT']:.3f}")
r2 = es_re(0.5, 0.5)
C.true("[Regression vs ATE vs ATT · notes] both e = 0.5: all three agree at 5.37",
       max(abs(v - 5.367) for v in r2.values()) < 0.001, str({k: round(v, 3) for k, v in r2.items()}))

# --- propensity score and IPW by hand ---
C.close("[The propensity score] e(small) = 87/357", e_s, 0.24, 0.005)
C.close("[The propensity score] e(large) = 263/343", e_l, 0.77, 0.005)
C.close("[The propensity score] large-stone patients 'three times as likely' to get A", e_l / e_s, 3, 0.2)
wts = dict(As=1 / e_s, Al=1 / e_l, Bs=1 / (1 - e_s), Bl=1 / (1 - e_l))
for k, want in dict(As=4.10, Al=1.30, Bs=1.32, Bl=4.29).items():
    C.close(f"[IPW by hand] weight {k}", wts[k], want, 0.005)
for k, want in dict(As=357, Al=343, Bs=357, Bl=343).items():
    C.close(f"[IPW by hand] weighted count {k}", M[k] * wts[k], want, 1e-9)
C.close("[IPW by hand] 81 x 357/87", 81 * wts["As"], 332.4, 0.05)
C.close("[IPW by hand] 192 x 343/263", 192 * wts["Al"], 250.4, 0.05)
C.close("[IPW by hand · notes] 234 x 357/270", 234 * wts["Bs"], 309.4, 0.05)
C.close("[IPW by hand · notes] 55 x 343/80", 55 * wts["Bl"], 235.8, 0.05)
ipw_A = (81 * wts["As"] + 192 * wts["Al"]) / N
ipw_B = (234 * wts["Bs"] + 55 * wts["Bl"]) / N
C.close("[IPW by hand] weighted success rate A (%)", pp(ipw_A), 83.3, 0.05)
C.close("[IPW by hand] weighted success rate B (%)", pp(ipw_B), 77.9, 0.05)
C.close("[IPW by hand · notes] with rounded weights 4.10/1.30 the A rate is 83.1 (%)", pp((81 * 4.10 + 192 * 1.30) / N), 83.1, 0.05)
C.close("[IPW by hand] IPW = standardization (pp)", pp(ipw_A - ipw_B), pp(ATE), 1e-9)
C.close("[IPW, live] unweighted A success (%)", pp(273 / 350), 78.0, 0.05)
C.close("[IPW, live] unweighted B success (%)", pp(289 / 350), 82.6, 0.05)

e_i = np.where(L_ == 1, e_l, e_s)
lf = logit_fit(np.column_stack([ONE, L_]), T_)
C.close("[In code: IPW and AIPW · notes] glm(T ~ L) fitted e reproduces the cell frequencies (max abs error)",
        np.max(np.abs(expit(lf[0] + lf[1] * L_) - e_i)), 0, 1e-8)
ht = np.mean(T_ * Y_ / e_i) - np.mean((1 - T_) * Y_ / (1 - e_i))
w1, w0 = T_ / e_i, (1 - T_) / (1 - e_i)
hajek = np.sum(w1 * Y_) / np.sum(w1) - np.sum(w0 * Y_) / np.sum(w0)
C.close("[Inverse probability weighting in general] Horvitz-Thompson IPW (pp)", pp(ht), 5.37, 0.005)
C.close("[Remedies · notes] Hajek IPW equals Horvitz-Thompson on the kidney stones (pp)", pp(hajek), pp(ht), 1e-9)
C.true("[Inverse probability weighting in general] weights sum to 700 in each arm",
       abs(w1.sum() - 700) < 1e-9 and abs(w0.sum() - 700) < 1e-9)
wall = np.where(T_ == 1, w1, w0)
C.close("[When weights explode] kidney stones: largest weight", wall.max(), 4.29, 0.005)
C.close("[When weights explode] kidney stones: ESS", wall.sum() ** 2 / (wall ** 2).sum(), 508, 0.5)

# --- ATT weights and matching ---
C.close("[Remedies · notes] ATT odds weight B-small", e_s / (1 - e_s), 0.32, 0.005)
C.close("[Remedies · notes] ATT odds weight B-large", e_l / (1 - e_l), 3.29, 0.005)
C.true("[Remedies · notes] odds weights turn B's 270/80 into A's 87/263",
       abs(270 * e_s / (1 - e_s) - 87) < 1e-9 and abs(80 * e_l / (1 - e_l) - 263) < 1e-9)
ATT = (87 * tau_s + 263 * tau_l) / 350
C.close("[Matching: find each treated unit a twin] exact matching on size gives the ATT (pp)", pp(ATT), 4.8, 0.05)
C.close("[Matching] A's case mix, share small", 87 / 350, 0.25, 0.005)
C.close("[Matching] exact ATT vs the slide's rounded arithmetic 0.25 x 6.4 + 0.75 x 4.3", pp(ATT), 0.25 * 6.4 + 0.75 * 4.3, 0.05)

# --- AIPW on the kidney stones (wrong, flat outcome model) ---
m1f, m0f = 273 / 350, 289 / 350
C.close("[AIPW on the kidney stones] A residual, small stones: 81 - 87 x 0.780", 81 - 87 * m1f, 13.14, 0.005)
C.close("[AIPW on the kidney stones] A residual, large stones: 192 - 263 x 0.780", 192 - 263 * m1f, -13.14, 0.005)
C.close("[AIPW on the kidney stones · notes] B residual, small: 234 - 270 x 0.826", 234 - 270 * m0f, 11.06, 0.005)
C.close("[AIPW on the kidney stones · notes] B residual, large: 55 - 80 x 0.826", 55 - 80 * m0f, -11.06, 0.005)
cA = ((81 - 87 * m1f) * wts["As"] + (192 - 263 * m1f) * wts["Al"]) / N
cB = ((234 - 270 * m0f) * wts["Bs"] + (55 - 80 * m0f) * wts["Bl"]) / N
C.close("[AIPW on the kidney stones] A correction (pp)", pp(cA), 5.3, 0.05)
C.close("[AIPW on the kidney stones] B correction (pp)", pp(cB), -4.7, 0.05)
C.close("[AIPW on the kidney stones] model error averaged over everyone 0.51(93.1-78.0)+0.49(73.0-78.0)",
        pp(p_s * (rate["As"] - m1f) + p_l * (rate["Al"] - m1f)), pp(cA), 1e-9)
C.close("[AIPW on the kidney stones] AIPW arm A (%)", pp(m1f + cA), 83.3, 0.05)
C.close("[AIPW on the kidney stones] AIPW arm B (%)", pp(m0f + cB), 77.9, 0.05)
C.close("[AIPW on the kidney stones] AIPW with the wrong outcome model (pp)", pp(m1f + cA - m0f - cB), pp(ATE), 1e-9)
C.close("[AIPW on the kidney stones] g-computation part = naive (pp)", pp(m1f - m0f), -4.6, 0.05)


def es_aipw(m1, m0, e_right):
    """Port of the esAipw cell. m1, m0: dicts s/l of predicted success rates."""
    cells = dict(s=dict(n1=87, S1=81, n0=270, S0=234), l=dict(n1=263, S1=192, n0=80, S0=55))
    eh = dict(s=87 / 357, l=263 / 343) if e_right else dict(s=0.5, l=0.5)
    g = cA_ = cB_ = b1 = b0 = ate = 0.0
    for x in ("s", "l"):
        k = cells[x]
        nx = k["n1"] + k["n0"]
        p, e, mu1, mu0 = nx / N, k["n1"] / nx, k["S1"] / k["n1"], k["S0"] / k["n0"]
        ate += p * (mu1 - mu0)
        g += p * (m1[x] - m0[x])
        cA_ += (k["S1"] - k["n1"] * m1[x]) / eh[x] / N
        cB_ += (k["S0"] - k["n0"] * m0[x]) / (1 - eh[x]) / N
        b1 += p * (mu1 - m1[x]) * (e - eh[x]) / eh[x]
        b0 += p * (mu0 - m0[x]) * (eh[x] - e) / (1 - eh[x])
    return dict(g=pp(g), cA=pp(cA_), cB=pp(cB_), tot=pp(g + cA_ - cB_), ate=pp(ate), b1=pp(b1), b0=pp(b0))


flat1, flat0 = dict(s=m1f, l=m1f), dict(s=m0f, l=m0f)
tru1, tru0 = dict(s=rate["As"], l=rate["Al"]), dict(s=rate["Bs"], l=rate["Bl"])
a = es_aipw(flat1, flat0, True)
C.close("[AIPW, live · notes] (1) flat mu, right e: g-computation bar", a["g"], -4.6, 0.05)
C.close("[AIPW, live · notes] (1) flat mu, right e: A correction bar", a["cA"], 5.3, 0.05)
C.close("[AIPW, live · notes] (1) flat mu, right e: B correction bar (shown as -cB)", -a["cB"], 4.7, 0.05)
C.close("[AIPW, live · notes] (1) flat mu, right e: AIPW", a["tot"], 5.37, 0.005)
a = es_aipw(flat1, flat0, False)
C.close("[AIPW, live · notes] (2) flat mu, wrong e: AIPW", a["tot"], -4.6, 0.05)
C.close("[AIPW, live · notes] (2) flat mu, wrong e: bias", a["tot"] - a["ate"], -9.9, 0.05)
C.close("[AIPW, live · notes] (2) product formula, A part", a["b1"], -5.25, 0.005)
C.close("[AIPW, live · notes] (2) product formula, B part", a["b0"], 4.68, 0.005)
C.close("[AIPW, live] (2) product formula A part - B part == bias (exact in sample)", a["b1"] - a["b0"], a["tot"] - a["ate"], 1e-9)
a = es_aipw(tru1, tru0, False)
C.close("[AIPW, live · notes] (3) true mu, wrong e: AIPW", a["tot"], pp(ATE), 1e-9)
rng_ = np.random.default_rng(1)
worst_r = worst_w = 0.0
for _ in range(500):
    m1 = dict(s=rng_.uniform(), l=rng_.uniform())
    m0 = dict(s=rng_.uniform(), l=rng_.uniform())
    ar, aw = es_aipw(m1, m0, True), es_aipw(m1, m0, False)
    worst_r = max(worst_r, abs(ar["tot"] - ar["ate"]))
    worst_w = max(worst_w, abs((aw["tot"] - aw["ate"]) - (aw["b1"] - aw["b0"])))
C.close("[AIPW, live] readout 'e right: any mu gives +5.37' (max |bias| over 500 random mu)", worst_r, 0, 1e-9)
C.close("[AIPW, live] readout 'product formula = the same bias' (max gap, 500 random mu, wrong e)", worst_w, 0, 1e-9)

# --- standard error and confidence interval ---
mu1_i = np.where(L_ == 1, rate["Al"], rate["As"])
mu0_i = np.where(L_ == 1, rate["Bl"], rate["Bs"])
psi = mu1_i - mu0_i + T_ * (Y_ - mu1_i) / e_i - (1 - T_) * (Y_ - mu0_i) / (1 - e_i)
se_aipw = psi.std(ddof=1) / math.sqrt(N)
C.close("[Doubly robust estimation (AIPW): the idea] AIPW on the kidney stones (pp)", pp(psi.mean()), 5.37, 0.005)
C.close("[Classical inference] SE = sd(psi_i)/sqrt(n) (pp)", pp(se_aipw), 3.36, 0.005)
C.close("[Classical inference] 1.96 x SE (pp)", 1.96 * pp(se_aipw), 6.59, 0.005)
lo, hi = pp(psi.mean() - 1.96 * se_aipw), pp(psi.mean() + 1.96 * se_aipw)
C.close("[Classical inference] 95% CI lower end (pp)", lo, -1.2, 0.05)
C.close("[Classical inference] 95% CI upper end (pp)", hi, 12.0, 0.05)
C.close("[Classical inference · notes] upper end before rounding = 11.955", hi, 11.955, 0.0005)
# code/kidney_stones.R: delta method, P(size) held fixed
v = {k: rate[k] * (1 - rate[k]) / M[k] for k in rate}
se_d = math.sqrt(p_s ** 2 * (v["As"] + v["Bs"]) + p_l ** 2 * (v["Al"] + v["Bl"]))
C.close("[Classical inference · notes] kidney_stones.R delta-method SE (pp)", pp(se_d), 3.359, 0.0005)
ci_r = ATE + np.array([-1, 1]) * norm.ppf(0.975) * se_d
C.true("[Classical inference · notes] kidney_stones.R prints 95% CI [-1.2 pp, +11.9 pp]",
       "%+.1f" % pp(ci_r[0]) == "-1.2" and "%+.1f" % pp(ci_r[1]) == "+11.9",
       "%+.1f, %+.1f" % (pp(ci_r[0]), pp(ci_r[1])))


# ============================================================================
# 2. Independent checks of the theory on the slides
# ============================================================================
# Angrist (1998): with a dummy for every value of X, beta_T -> sum P(x) e(1-e) tau / sum P(x) e(1-e).
P3, E3, TAU3, MU03 = np.array([0.2, 0.5, 0.3]), np.array([0.1, 0.5, 0.9]), np.array([1.0, 2.0, 5.0]), np.array([0.0, 1.0, 3.0])
rows, wts3, ys = [], [], []
for x in range(3):
    for t in (0, 1):
        d = [0, 0, 0]
        d[x] = 1
        rows.append([t] + d)
        wts3.append(P3[x] * (E3[x] if t else 1 - E3[x]))
        ys.append(MU03[x] + t * TAU3[x])
rows, wts3, ys = np.array(rows, float), np.array(wts3), np.array(ys)
beta_pop = np.linalg.solve(rows.T @ (rows * wts3[:, None]), rows.T @ (wts3 * ys))[0]
wA = P3 * E3 * (1 - E3)
C.close("[When the coefficient is not the ATE] population OLS (3 strata) == Angrist variance-weighted formula",
        beta_pop, (wA * TAU3).sum() / wA.sum(), 1e-12)
C.true("[When the coefficient is not the ATE] ... and differs from the ATE and the ATT",
       abs(beta_pop - (P3 * TAU3).sum()) > 0.3 and abs(beta_pop - (P3 * E3 * TAU3).sum() / (P3 * E3).sum()) > 0.3,
       f"beta {beta_pop:.3f}, ATE {(P3 * TAU3).sum():.3f}, ATT {(P3 * E3 * TAU3).sum() / (P3 * E3).sum():.3f}")

# FWL
rg = np.random.default_rng(11)
n = 400
Xf = rg.standard_normal((n, 2))
Tf = (rg.random(n) < expit(Xf @ [0.8, -0.5])).astype(float)
Yf = 1 + 2 * Tf + Xf @ [1.0, 1.5] + rg.standard_normal(n)
Z = np.column_stack([np.ones(n), Xf])
ry = Yf - Z @ np.linalg.lstsq(Z, Yf, rcond=None)[0]
rt = Tf - Z @ np.linalg.lstsq(Z, Tf, rcond=None)[0]
C.close("[Under the hood: Frisch-Waugh-Lovell] slope of resid(Y) on resid(T) == coefficient on T",
        np.dot(rt, ry) / np.dot(rt, rt), np.linalg.lstsq(np.column_stack([Z, Tf]), Yf, rcond=None)[0][3], 1e-10)

# IPW unbiased with the true e; AIPW product-of-errors formula (fixed nuisance functions)
NBIG, g = 2_000_000, 1.0
x1, x2 = rg.standard_normal(NBIG), rg.standard_normal(NBIG)
e_true = expit(g * (0.7 * x1 + 0.9 * x2))
Tb = (rg.random(NBIG) < e_true).astype(float)
Yb = 1 + 2 * Tb + x1 + 1.5 * x2 + rg.standard_normal(NBIG)
ht_terms = Tb * Yb / e_true - (1 - Tb) * Yb / (1 - e_true)
C.close("[Why IPW is unbiased] Horvitz-Thompson with the true e: E[estimate] = ATE = 2 (2e6 draws)",
        ht_terms.mean(), 2.0, 4 * ht_terms.std() / math.sqrt(NBIG))
mu1b, mu0b = 3 + x1 + 1.5 * x2, 1 + x1 + 1.5 * x2
for lab, m1h, m0h, eh in [("both wrong", 3 + x1, 1 + x1, expit(g * 0.7 * x1)),
                          ("only mu wrong", 3 + x1, 1 + x1, e_true),
                          ("only e wrong", mu1b, mu0b, expit(g * 0.7 * x1))]:
    ps_ = m1h - m0h + Tb * (Yb - m1h) / eh - (1 - Tb) * (Yb - m0h) / (1 - eh)
    prod = np.mean((mu1b - m1h) * (e_true - eh) / eh) - np.mean((mu0b - m0h) * (eh - e_true) / (1 - eh))
    C.close(f"[Double robustness] E[AIPW] - ATE == product-of-errors formula ({lab})",
            ps_.mean() - 2, prod, 4 * ps_.std() / math.sqrt(NBIG))
del x1, x2, e_true, Tb, Yb, ht_terms, mu1b, mu0b, ps_

# Matching treated units to their nearest control estimates the ATT, not the ATE (matching DGP, large n)
n = 20000
x1, x2 = rg.standard_normal(n), rg.standard_normal(n)
tm = rg.random(n) < expit(1.5 * (0.7 * x1 + 0.9 * x2))
taum = 2 + x1
ym = 1 + tm * taum + x1 + 1.5 * x2 + 0.5 * rg.standard_normal(n)
Xm = np.column_stack([x1, x2])
_, j = cKDTree(Xm[~tm]).query(Xm[tm])
att_hat = np.mean(ym[tm] - ym[~tm][j])
C.close("[Matching: find each treated unit a twin] 1-NN matching (n=20000) recovers the ATT", att_hat, taum[tm].mean(), 0.08)
C.true("[Matching: find each treated unit a twin] ... which differs from the ATE (= 2)", abs(att_hat - 2) > 0.2, f"{att_hat:.3f}")

# 95% coverage: the deck's z-interval with sigma = 1 known has exact coverage
for lev in (0.8, 0.9, 0.95, 0.99):
    z = qnorm(1 - (1 - lev) / 2)
    C.close(f"[What does 95% confidence mean?] coverage of m +- z/sqrt(25) at level {lev}", 2 * norm.cdf(z) - 1, lev, 2e-7)


def ci_count(draw, lev=0.95):
    z = qnorm(1 - (1 - lev) / 2)
    s = m32_stream(1000 + draw, 2500).reshape(50, 25, 2)
    assert (s[..., 0] > 0).all()
    m = (2 + bm(s[..., 0], s[..., 1])).mean(1)
    return int(np.sum((m - z / 5 <= 2) & (2 <= m + z / 5)))


C.true("[What does 95% confidence mean?] first ten button presses show 49 47 46 45 47 48 48 49 48 50 of 50",
       [ci_count(d) for d in range(10)] == [49, 47, 46, 45, 47, 48, 48, 49, 48, 50])
C.close("[What does 95% confidence mean? · notes] count fluctuates around 47.5 (mean over 2000 presses)",
        float(np.mean([ci_count(d) for d in range(2000)])), 47.5, 0.1)


# ============================================================================
# 3. Seeded simulations replayed exactly
# ============================================================================
# --- When weights explode (esOverlap): seed 7, n = 1000 ---
def es_overlap(gam, n=1000):
    s = m32_stream(7, n * 5).reshape(n, 5)
    assert (s[:, 0] > 0).all() and (s[:, 2] > 0).all()
    x1, x2 = bm(s[:, 0], s[:, 1]), bm(s[:, 2], s[:, 3])
    t = (s[:, 4] < expit(gam * (0.7 * x1 + 0.9 * x2))).astype(float)
    R = np.column_stack([np.ones(n), x1, x2])
    e = expit(R @ logit_fit(R, t))
    w = np.where(t == 1, 1 / e, 1 / (1 - e))
    return dict(ess=w.sum() ** 2 / (w ** 2).sum(), wmax=w.max(), ext=int(((e < 0.05) | (e > 0.95)).sum()))


o = es_overlap(0.0)
C.close("[When weights explode · notes] gamma=0: largest weight about 2.4", o["wmax"], 2.4, 0.05)
C.true("[When weights explode · notes] gamma=0: ESS essentially the full 1000", o["ess"] > 990, f"{o['ess']:.1f}")
o = es_overlap(1.2)
C.close("[When weights explode · notes] gamma=1.2: largest weight about 39", o["wmax"], 39, 0.5)
C.close("[When weights explode · notes] gamma=1.2: ESS about 540", o["ess"], 540, 1)
C.true("[When weights explode] gamma=1.2 readout band is 'Overlap is thinning' (0.5 < ESS/n <= 0.85)", 0.5 < o["ess"] / 1000 <= 0.85)
o = es_overlap(3.0)
C.close("[When weights explode · notes] gamma=3: about 360 units with e-hat < 0.05 or > 0.95", o["ext"], 360, 5)
C.true("[When weights explode · notes] gamma=3: largest weight exceeds 100", o["wmax"] > 100, f"{o['wmax']:.1f}")
C.true("[When weights explode · notes] gamma=3: ESS below 150", o["ess"] < 150, f"{o['ess']:.1f}")

# --- Seeing overlap: the propensity surface in 3D (assets/three-scenes.js, propensityScene) ---
s = m32_stream(2026, 300 * 5).reshape(300, 5)
px1, px2, pu = bm(s[:, 0], s[:, 1]), bm(s[:, 2], s[:, 3]), s[:, 4]


def prop3d(gam):
    e = expit(gam * (px1 + 0.6 * px2))
    w = np.where(pu < e, 1 / e, 1 / (1 - e))
    return w, w.sum() ** 2 / (w ** 2).sum()


w, ess = prop3d(0.0)
C.true("[Seeing overlap: propensity 3D · notes] gamma=0: every weight is 2 and ESS = 300",
       np.allclose(w, 2) and abs(ess - 300) < 1e-9)
w, ess = prop3d(1.0)
C.close("[Seeing overlap: propensity 3D · notes] gamma=1: max weight around 20", w.max(), 20, 2)
C.close("[Seeing overlap: propensity 3D · notes] gamma=1: ESS near half of 300", ess, 150, 20)

# --- Adjusting, seen in 3D (adjustScene): seed 42, n = 600 ---
s = m32_stream(42, 600 * 5).reshape(600, 5)
ax, azt, azy = s[:, 0], bm(s[:, 1], s[:, 2]), bm(s[:, 3], s[:, 4])


def ols1(cols, y):
    return np.linalg.lstsq(np.column_stack([np.ones(len(y))] + cols), y, rcond=None)[0]


def adjust(sv):
    t = 0.5 + sv * (ax - 0.5) + 0.2 * azt
    return t, 1 + t - 2.5 * ax + 0.18 * azy


at, ay = adjust(1.0)
C.close("[Adjusting, seen in 3D · notes] shadow slope (Y on T alone), default s=1", ols1([at], ay)[1], -0.71, 0.005)
C.close("[Adjusting, seen in 3D · notes] plane Y ~ T + X: beta_T", ols1([at, ax], ay)[1], 1.01, 0.005)
msk = np.abs(ax - 0.5) <= 0.05
C.close("[Adjusting, seen in 3D · notes] slice at X=0.5: about 50 patients", msk.sum(), 50, 5)
C.close("[Adjusting, seen in 3D · notes] slice at X=0.5: slope about +0.9", ols1([at[msk]], ay[msk])[1], 0.9, 0.01)
slopes = [ols1([at[m]], ay[m])[1] for m in (np.abs(ax - x0) <= 0.05 for x0 in np.round(np.arange(0.1, 0.9001, 0.01), 2))]
C.close("[Adjusting, seen in 3D · notes] slice slope moves by about +-0.1 across the X slider (SD)", float(np.std(slopes)), 0.1, 0.03)
t0, y0 = adjust(0.0)
C.close("[Adjusting, seen in 3D · notes] s=0: shadow slope about +0.86", ols1([t0], y0)[1], 0.86, 0.005)
ok = all(0 < ols1([adjust(sv)[0]], adjust(sv)[1])[1] < 1 for sv in (0.05, 0.1, 0.15))
C.true("[Adjusting, seen in 3D] readout 'shadow understates the effect' is true whenever shown (s = 0.05-0.15)", ok)


# --- Matching, live (esMatch): seed 8, n = 120 ---
s = m32_stream(8, 120 * 7).reshape(120, 7)
assert (s[:, 0] > 0).all() and (s[:, 2] > 0).all() and (s[:, 5] > 0).all()
MX1, MX2, MU, ME = bm(s[:, 0], s[:, 1]), bm(s[:, 2], s[:, 3]), s[:, 4], bm(s[:, 5], s[:, 6])


def es_match(gam, calv=3.0, repl=True):
    t = MU < expit(gam * (0.7 * MX1 + 0.9 * MX2))
    tau = 2 + MX1
    y = 1 + t * tau + MX1 + 1.5 * MX2 + 0.5 * ME
    tr, co = np.where(t)[0], np.where(~t)[0]
    cal = math.inf if calv >= 3 else calv
    uses, pairs, dropped, none_left = {}, [], [], 0
    for i in tr:
        best, bd = None, math.inf
        for c in co:
            if not repl and c in uses:
                continue
            d = math.hypot(MX1[i] - MX1[c], MX2[i] - MX2[c])
            if d < bd:
                bd, best = d, c
        if best is not None and bd <= cal:
            pairs.append((i, best, bd))
            uses[best] = uses.get(best, 0) + 1
        else:
            dropped.append(i)
            none_left += best is None
    V = dict(x1=MX1, x2=MX2)
    sdp = {k: math.sqrt((np.var(V[k][tr], ddof=1) + np.var(V[k][co], ddof=1)) / 2) for k in V}
    mt = np.array([p[0] for p in pairs], int)
    mc = np.array([p[1] for p in pairs], int)

    def smd(k, A, B):
        return (V[k][A].mean() - V[k][B].mean()) / sdp[k] if len(A) else float("nan")

    return dict(ntr=len(tr), nd=len(dropped), none_left=none_left, cal=cal,
                smdB=(smd("x1", tr, co), smd("x2", tr, co)), smdA=(smd("x1", mt, mc), smd("x2", mt, mc)),
                att=np.mean(y[mt] - y[mc]) if len(mt) else float("nan"), att_true=tau[tr].mean(),
                att_kept=tau[mt].mean() if len(mt) else float("nan"),
                maxuse=max([0] + list(uses.values())),
                mean_dist=float(np.mean([p[2] for p in pairs])) if pairs else float("nan"))


def deck_match_message(m, repl, gam):
    """Mirror of the deck's matching readout logic (update if the deck changes)."""
    nd = m["nd"]
    if nd > 0 and m["cal"] < math.inf and m["none_left"] < nd:
        return "caliper"
    if not repl:
        return "norepl" if gam >= 0.2 else "norepl_mild"
    if gam < 0.05:
        return "noconf"
    return "kept_imbalanced" if maxabs(m["smdA"]) > 0.1 else "kept_good"


def maxabs(v):
    return max(abs(v[0]), abs(v[1]))


m = es_match(1.5)
C.close("[Matching, live · notes] (2) default: treated units", m["ntr"], 68, 0)
C.close("[Matching, live · notes] (2) SMD X1 before", m["smdB"][0], 0.6, 0.05)
C.close("[Matching, live · notes] (2) SMD X2 before", m["smdB"][1], 1.1, 0.05)
C.close("[Matching, live · notes] (2) max |SMD| after, 'about 0.1'", maxabs(m["smdA"]), 0.1, 0.05)
C.close("[Matching, live · notes] (2) ATT estimate", m["att"], 2.52, 0.005)
C.close("[Matching, live · notes] (2) true ATT", m["att_true"], 2.31, 0.005)
m = es_match(1.5, 3, False)
C.close("[Matching, live · notes] (3) no replacement: SMD X2 'back near 1'", m["smdA"][1], 1.0, 0.15)
C.close("[Matching, live · notes] (3) no replacement: estimate 'about 4'", m["att"], 4.0, 0.1)
C.close("[Matching, live · notes] (3) no replacement: treated with no control left", m["none_left"], 16, 0)
m = es_match(1.5, 0.5, True)
C.close("[Matching, live · notes] (4) caliper 0.5: dropped", m["nd"], 15, 0)
C.close("[Matching, live · notes] (4) caliper 0.5: max |SMD| after, 'about 0.05'", maxabs(m["smdA"]), 0.05, 0.01)
C.close("[Matching, live · notes] (4) caliper 0.5: estimate", m["att"], 2.10, 0.005)
C.close("[Matching, live · notes] (4) caliper 0.5: true effect among the matched", m["att_kept"], 2.10, 0.005)
m = es_match(0.0)
C.true("[Matching, live · notes] (1) gamma=0: SMDs near 0 before matching", maxabs(m["smdB"]) < 0.1,
       "%.3f, %.3f" % m["smdB"])

# Readout claims, checked where they are displayed.
# Fixed: at gamma < 0.2 with replacement off the readout now says balance and the estimate barely change.
m = es_match(0.0, 3, False)
assert deck_match_message(m, False, 0.0) == "norepl_mild"
C.true("[Matching, live] readout 'with little confounding ... barely change' true at gamma=0, no replacement",
       maxabs(m["smdA"]) < 0.1 and abs(m["att"] - m["att_true"]) < 0.1,
       "max|SMD| after %.3f, estimate %.3f vs ATT %.3f" % (maxabs(m["smdA"]), m["att"], m["att_true"]))
m = es_match(1.5, 3, False)
assert deck_match_message(m, False, 1.5) == "norepl"
C.true("[Matching, live] readout 'balance worsens and the estimate drifts' true at gamma=1.5, no replacement",
       maxabs(m["smdA"]) > 0.1 and abs(m["att"] - m["att_true"]) > 0.1)
# Fixed: the caliper message now says "balance usually improves" (a wide caliper at gamma = 1.5 can leave
# max|SMD| slightly worse than no caliper: 0.127 -> up to 0.148).
base = maxabs(es_match(1.5)["smdA"])
worse = []
for cal in np.round(np.arange(0.1, 2.951, 0.05), 2):
    m = es_match(1.5, cal, True)
    if deck_match_message(m, True, 1.5) == "caliper" and maxabs(m["smdA"]) > base + 1e-12:
        worse.append(float(cal))
# Fixed wording: "the remaining pairs are closer (and balance usually improves)": check the pairs really are closer
closer, d0 = [], es_match(1.5)["mean_dist"]
for cal in np.round(np.arange(0.1, 2.951, 0.05), 2):
    m = es_match(1.5, cal, True)
    if deck_match_message(m, True, 1.5) == "caliper":
        closer.append(m["mean_dist"] <= d0 + 1e-12)
C.true("[Matching, live] readout 'the remaining pairs are closer' true for every caliper shown (gamma=1.5)",
       closer and all(closer), f"{sum(closer)} of {len(closer)}")
C.true("[Matching, live] readout 'balance usually improves' with a caliper: improves for most calipers (gamma=1.5)",
       len(worse) < 0.5 * len(closer), f"worse at {len(worse)} of {len(closer)} calipers: {worse}")
# Fixed: "some imbalance and bias remain" is now shown only when some matched |SMD| exceeds 0.1.
bad = [gm for gm in (0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0)
       if (deck_match_message(es_match(gm), True, gm) == "kept_imbalanced") != (maxabs(es_match(gm)["smdA"]) > 0.1)]
C.true("[Matching, live] readout 'some imbalance ... remain' shown exactly when some |SMD| after > 0.1 (replacement, no caliper)",
       not bad, f"mismatch at gamma {bad}")


# --- Lab: which estimator survives? (labRes): seed 99, 60 replicates ---
R = 60
_draws = {}


def lab_draws(n):
    if n not in _draws:
        s = m32_stream(99, R * n * 7).reshape(R, n, 7)
        assert (s[..., 0] > 0).all() and (s[..., 2] > 0).all() and (s[..., 5] > 0).all()
        _draws[n] = (bm(s[..., 0], s[..., 1]), bm(s[..., 2], s[..., 3]), s[..., 4], bm(s[..., 5], s[..., 6]))
    return _draws[n]


def batch_logit(X, y, iters=10, tol=1e-6):
    """deck logitFit (IRLS from 0, mu clipped to [1e-6, 1-1e-6], stop when max |change| < 1e-6), batched."""
    beta = np.zeros((X.shape[0], X.shape[2]))
    active = np.ones(X.shape[0], bool)
    for _ in range(iters):
        if not active.any():
            break
        eta = np.einsum("rnp,rp->rn", X, beta)
        mu = np.clip(expit(eta), 1e-6, 1 - 1e-6)
        w = mu * (1 - mu)
        z = eta + (y - mu) / w
        nxt = np.linalg.solve(np.einsum("rnp,rn,rnq->rpq", X, w, X), np.einsum("rnp,rn->rp", X, w * z)[..., None])[..., 0]
        delta = np.abs(nxt - beta).max(1)
        beta = np.where(active[:, None], nxt, beta)
        active &= delta >= tol
    return beta


def lab(gam, n, bad_e, bad_mu, draws=None, clip=(0.005, 0.995), true_e=False, se=False):
    x1, x2, u, eps = lab_draws(n) if draws is None else draws
    T = (u < expit(gam * (0.7 * x1 + 0.9 * x2))).astype(float)
    Y = 1 + 2 * T + x1 + 1.5 * x2 + eps
    one = np.ones_like(x1)
    XE = np.stack([one, x1] if bad_e else [one, x1, x2], -1)
    X1 = np.stack([one, one, x1] if bad_mu else [one, one, x1, x2], -1)
    X0 = np.stack([one, 0 * one, x1] if bad_mu else [one, 0 * one, x1, x2], -1)
    XM = np.where(T[..., None] == 1, X1, X0)
    bE = batch_logit(XE, T)
    bMu = np.linalg.solve(np.einsum("rnp,rnq->rpq", XM, XM), np.einsum("rnp,rn->rp", XM, Y)[..., None])[..., 0]
    e = expit(gam * (0.7 * x1 + 0.9 * x2)) if true_e else expit(np.einsum("rnp,rp->rn", XE, bE))
    if clip:
        e = np.clip(e, *clip)
    mu1, mu0 = np.einsum("rnp,rp->rn", X1, bMu), np.einsum("rnp,rp->rn", X0, bMu)
    n1 = T.sum(1)
    psi = mu1 - mu0 + T * (Y - mu1) / e - (1 - T) * (Y - mu0) / (1 - e)
    est = {"Naive": (T * Y).sum(1) / n1 - ((1 - T) * Y).sum(1) / (n - n1),
           "Regression": bMu[:, 1],
           "IPW": (T * Y / e).sum(1) / (T / e).sum(1) - ((1 - T) * Y / (1 - e)).sum(1) / ((1 - T) / (1 - e)).sum(1),
           "AIPW": psi.mean(1)}
    if se:
        return est["AIPW"], psi.std(1, ddof=1) / math.sqrt(n)
    return {k: (v.mean() - 2, v.std(ddof=1)) for k, v in est.items()}


def deck_lab_message(gam, bad_e, bad_mu, t=None):
    """Mirror of the deck's lab readout logic (update if the deck changes)."""
    if gam < 0.05:
        return "noconf"
    if bad_e and bad_mu:
        return "bothwrong"
    if bad_e:
        return "badE"
    if bad_mu:
        return "badMu_poor" if gam >= 2 else "badMu"
    if gam >= 2:
        return "right_poor"
    return "right" if t is not None and t["IPW"][1] > 1.15 * max(t["Regression"][1], t["AIPW"][1]) else "right_mild"


# Exact replay of what the browser shows at the default settings (cross-checked against the deck JS in node).
tab = lab(1.2, 500, False, False)
for k, (b, sd) in dict(Naive=(1.8029, 0.1673), Regression=(-0.0220, 0.0823), IPW=(-0.0060, 0.1931), AIPW=(-0.0294, 0.0966)).items():
    C.close(f"[Lab: which estimator survives?] default (gamma 1.2, n 500) {k} bias as displayed", tab[k][0], b, 5e-5)
    C.close(f"[Lab: which estimator survives?] default (gamma 1.2, n 500) {k} SD as displayed", tab[k][1], sd, 5e-5)
C.true("[Double robustness · notes] 'in the lab, linear regression is slightly tighter' than AIPW (default)",
       tab["Regression"][1] < tab["AIPW"][1])

# Every readout claim, over a grid of slider settings.
fails = {}


def claim(name, cond, where):
    fails.setdefault(name, [])
    if not cond:
        fails[name].append(where)


adj = ("Regression", "IPW", "AIPW")
for n in (200, 500, 1000, 2000):
    for gam in (0.0, 0.3, 0.6, 1.2, 1.9, 2.0, 2.5):
        for bad_e in (False, True):
            for bad_mu in (False, True):
                t = lab(gam, n, bad_e, bad_mu)
                mcse = {k: t[k][1] / math.sqrt(R) for k in t}
                cen = {k: abs(t[k][0]) < 3 * mcse[k] for k in t}
                biased = {k: abs(t[k][0]) > 3 * mcse[k] for k in t}
                shown = {k: round(t[k][1], 2) for k in t}           # the readout prints SD with 2 decimals
                where = f"n={n} gamma={gam} SD " + " ".join(f"{k} {t[k][1]:.3f}" for k in t)
                msg = deck_lab_message(gam, bad_e, bad_mu, t)
                if msg == "noconf":
                    claim("gamma=0: every method is centered on 2", all(cen.values()), where)
                elif msg == "bothwrong":
                    claim("both wrong: AIPW is biased", biased["AIPW"], where)
                elif msg == "badE":
                    claim("e wrong: IPW is biased", biased["IPW"], where)
                    claim("e wrong: AIPW stays centered on 2", cen["AIPW"], where)
                elif msg == "badMu":
                    claim("mu wrong (gamma<2): regression biased, AIPW centered on 2", biased["Regression"] and cen["AIPW"], where)
                elif msg == "badMu_poor":
                    claim("mu wrong (gamma>=2): AIPW roughly centered (|bias| < 0.3) but noisier than regression",
                          abs(t["AIPW"][0]) < 0.3 and t["AIPW"][1] > t["Regression"][1], where)
                elif msg == "right_poor":
                    claim("both right (gamma>=2): IPW is the noisiest, regression and AIPW cope much better",
                          t["IPW"][1] > 1.3 * max(t["Regression"][1], t["AIPW"][1]), where)
                    claim("both right (gamma>=2): IPW only 'slightly biased' (|bias| < 0.5)", abs(t["IPW"][0]) < 0.5, where)
                elif msg == "right":
                    claim("both right (gamma<2): every adjusted estimator centered on 2", all(cen[k] for k in adj), where)
                    # Fixed: "IPW is the noisiest" is now shown only when IPW's SD exceeds the others' by 15 %
                    claim("both right (gamma<2): readout 'IPW is the noisiest' visible in the printed SDs",
                          shown["IPW"] > max(shown["Regression"], shown["AIPW"]), where)
                else:
                    claim("both right, mild confounding: every adjusted estimator centered on 2", all(cen[k] for k in adj), where)
                    claim("both right, mild confounding: 'almost the same spread' (IPW within 15 % of the tightest... of the others)",
                          t["IPW"][1] <= 1.15 * max(t["Regression"][1], t["AIPW"][1]), where)
for name, bad in fails.items():
    C.true(f"[Lab: which estimator survives?] readout claim holds on the grid: {name}", not bad,
           ("fails at " + "; ".join(bad[:3]) + (f" (+{len(bad) - 3} more)" if len(bad) > 3 else "")) if bad else "")

# Lab notes: why is IPW biased at gamma = 2.5?  Independent Monte Carlo (numpy RNG, 2000 replicates).
rgl = np.random.default_rng(2024)


def mc_draws(reps, n):
    return (rgl.standard_normal((reps, n)), rgl.standard_normal((reps, n)), rgl.random((reps, n)), rgl.standard_normal((reps, n)))


D500 = mc_draws(2000, 500)
bias_clip = lab(2.5, 500, False, False, draws=D500)["IPW"][0]
bias_true_noclip = lab(2.5, 500, False, False, draws=D500, clip=None, true_e=True)["IPW"][0]
C.true("[Lab · notes] IPW (Hajek) at gamma=2.5, n=500 is biased upward with the deck's clipping",
       bias_clip > 0.15, f"bias {bias_clip:.3f}")
C.true("[Lab · notes] ... and stays biased with the TRUE e and no clipping (so clipping is not the main cause)",
       bias_true_noclip > 0.6 * bias_clip, f"true e, no clip: {bias_true_noclip:.3f} vs deck's {bias_clip:.3f}")
# DECK FIX NEEDED (WARNING): the lab notes attribute IPW's bias to the clipping alone.
C.true("[Lab · notes] notes no longer say IPW is biased 'because the weights are clipped'",
       "slightly biased here because the weights are clipped" not in DECK)

# In-code / AIPW notes: sd(psi)/sqrt(n) "treats e-hat and mu-hat as fixed, which is fine asymptotically for AIPW".
D2000 = mc_draws(500, 2000)
est, se_ = lab(1.2, 2000, False, False, draws=D2000, se=True)
ratio_ok = se_.mean() / est.std(ddof=1)
est, se_ = lab(1.2, 2000, False, True, draws=D2000, se=True)
ratio_mu = se_.mean() / est.std(ddof=1)
cover_mu = np.mean(np.abs(est - 2) <= 1.96 * se_)
C.close("[In code: IPW and AIPW · notes] sd(psi)/sqrt(n) matches the true SD when both models are right (ratio)", ratio_ok, 1.0, 0.1)
C.true("[In code: IPW and AIPW · notes] ... but not when the outcome model is wrong (SE too large, coverage ~99%)",
       ratio_mu > 1.2 and cover_mu > 0.98, f"SE/SD ratio {ratio_mu:.2f}, coverage {cover_mu:.3f}")
# DECK FIX NEEDED (WARNING): the plug-in SE needs both models right (or cross-fitting + DML rate conditions).
C.true("[In code: IPW and AIPW · notes] notes state the condition for the plug-in AIPW SE",
       "which is fine asymptotically for AIPW." not in DECK)

# ---------------------------------------------------------------------------
# "Two models, two ways to fail", the regression catch box and the ATT weights box (core path)
# ---------------------------------------------------------------------------
cells = {("A", "s"): (81, 87), ("A", "l"): (192, 263), ("B", "s"): (234, 270), ("B", "l"): (55, 80)}
n_x = {"s": 357, "l": 343}
mu = {k: v[0] / v[1] for k, v in cells.items()}
e_x = {x: cells[("A", x)][1] / n_x[x] for x in "sl"}
ate = sum(n_x[x] / 700 * (mu[("A", x)] - mu[("B", x)]) for x in "sl")
# g-computation with mu-hat ignoring stone size: each arm's overall rate for everyone
g_wrong = 273 / 350 - 289 / 350
# Horvitz-Thompson IPW with e-hat = 0.5 for everyone
ipw_wrong = sum(2 * cells[("A", x)][0] for x in "sl") / 700 - sum(2 * cells[("B", x)][0] for x in "sl") / 700
# IPW with the right e-hat
ipw_right = sum(cells[("A", x)][0] / e_x[x] for x in "sl") / 700 - sum(cells[("B", x)][0] / (1 - e_x[x]) for x in "sl") / 700
TM = "[Two models, two ways to fail]"
C.close(f"{TM} g-computation, mu-hat ignores stone size (pp)", 100 * g_wrong, -4.6, 0.05)
C.close(f"{TM} IPW, e-hat = 0.5 for everyone (pp)", 100 * ipw_wrong, -4.6, 0.05)
C.close(f"{TM} both with the right model (pp)", 100 * ate, 5.4, 0.05)
C.close(f"{TM} IPW with the right e-hat equals standardization", ipw_right, ate, 1e-12)
C.true(f"{TM} table on the slide", "| g-computation | $\\hat\\mu_t$, here **ignoring** stone size | +5.4 pp | **−4.6 pp** |" in DECK
       and "| IPW | $\\hat e$, here **0.5 for everyone** | +5.4 pp | **−4.6 pp** |" in DECK)
# Regression catch: 98 % of large stones get A
tau = {x: mu[("A", x)] - mu[("B", x)] for x in "sl"}
def beta(es, el):
    w = {"s": 0.51 * es * (1 - es), "l": 0.49 * el * (1 - el)}
    return (w["s"] * tau["s"] + w["l"] * tau["l"]) / (w["s"] + w["l"])
C.close("[Regression adjustment · catch box] 98 % of large stones on A: beta_T (pp)", 100 * beta(e_x["s"], 0.98), 6.2, 0.05)
C.true("[Regression adjustment · catch box] quotes 5.38 vs 5.37 and 6.2", "regression 5.38, ATE 5.37 pp" in DECK and "regression would give **6.2** while the ATE stays 5.4" in DECK)
# ATT weights
odds = {x: e_x[x] / (1 - e_x[x]) for x in "sl"}
C.close("[Remedies · ATT box] B-small odds weight", odds["s"], 0.32, 0.005)
C.close("[Remedies · ATT box] B-large odds weight", odds["l"], 3.29, 0.005)
C.close("[Remedies · ATT box] reweighted B small count", 270 * odds["s"], 87, 1e-9)
C.close("[Remedies · ATT box] reweighted B large count", 80 * odds["l"], 263, 1e-9)
att = sum(cells[("A", x)][1] / 350 * tau[x] for x in "sl")
C.close("[Remedies · ATT box] ATT (pp)", 100 * att, 4.8, 0.05)


C.done()
