"""Regression suite: Bayesian Causal Inference + Comparison and Takeaways (index.en.qmd),
the shared OJS helpers, and code/inferencia_causal.R.

Run:  cd verify && python3 06_bayesian_synthesis.py      (Python 3.9+, numpy, scipy)

What it does
  * re-derives every number these sections quote, from the Charig et al. (1986) counts:
    exact Beta posteriors (grid convolution, error ~1e-5) and >= 10^6-draw Monte Carlo;
  * re-runs every live widget with a faithful port of its JavaScript (same mulberry32 stream,
    same Marsaglia-Tsang sampler) and checks what the readout shows against the exact value;
  * tests the helpers in the last {ojs} cell (pnorm, qnorm, solveLin/olsFit, logitFit);
  * optionally runs the two base-R companion scripts if Rscript is on PATH.

Checks written against the CORRECT value that fail while the deck still says otherwise are
marked "FAILS UNTIL FIXED" in a comment. Labels start with the slide title.
"""
import math
import os
import re
import shutil
import subprocess
import time

import numpy as np
from scipy import integrate, optimize, signal, stats

from deckjs import Checker, expit, logit_fit, mulberry32, ols_fit, pnorm, qnorm, randn

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DECK = open(os.path.join(ROOT, "index.en.qmd"), encoding="utf-8").read()
NP = np.random.default_rng(20261213)
c = Checker("06 Bayesian causal inference + synthesis + helpers")


def fx(x, d=1):
    """What JavaScript's toFixed(d) shows (ties are measure-zero here; like JS, -0.04 shows as -0.0)."""
    return f"{x:.{d}f}"


def slide(title):
    """Text of the slide whose '## ' heading starts with title (up to the next slide or section heading;
    '# ' lines without a {#id} are code comments, not headings)."""
    m = re.search(r"^## " + re.escape(title) + r".*?(?=^## |^# [^\n]*\{#|\Z)", DECK, flags=re.S | re.M)
    return m.group(0) if m else ""


# ---------------------------------------------------------------------------------------------
# Data: Charig et al. (1986). order: A-small, A-large, B-small, B-large
# ---------------------------------------------------------------------------------------------
SUCC = np.array([81, 192, 234, 55])
TOT = np.array([87, 263, 270, 80])
FAIL = TOT - SUCC
N, N_SMALL, N_LARGE = 700, 357, 343
P_S, P_L = 315 / 357, 247 / 343            # pooled success rate within each stone size


def post_params(a=0.0):
    """Beta posterior (alpha, beta) per cell under the deck's skeptical prior
    Beta(1 + a*pbar, 1 + a*(1 - pbar)) with pbar = pooled rate of that stone size; a = 0 is flat."""
    pbar = np.array([P_S, P_L, P_S, P_L])
    return 1 + a * pbar + SUCC, 1 + a * (1 - pbar) + FAIL


# ---------------------------------------------------------------------------------------------
# Exact posterior of tau = pi*(thAs - thBs) + (1 - pi)*(thAl - thBl) by grid convolution
# ---------------------------------------------------------------------------------------------
H = 1e-4
EDGES = np.linspace(0, 1, int(round(1 / H)) + 1)


def _mass(a, b):
    m = np.diff(stats.beta.cdf(EDGES, a, b))
    return m / m.sum()


def _diff(a1, b1, a2, b2):
    """Point masses of theta1 - theta2 on the grid j*H (j = -(M-1)..M-1)."""
    m = signal.fftconvolve(_mass(a1, b1), _mass(a2, b2)[::-1])
    m = np.clip(m, 0, None)
    m /= m.sum()
    d = (np.arange(m.size) - (EDGES.size - 2)) * H
    return d, m


class ExactTau:
    def __init__(self, a=0.0, fixed_mix=None, J=64):
        al, be = post_params(a)
        dS, mS = _diff(al[0], be[0], al[2], be[2])
        dL, mL = _diff(al[1], be[1], al[3], be[3])
        keep = mS > 1e-14
        self.dS, self.mS = dS[keep], mS[keep]
        self.xL, self.FL = dL + H / 2, np.cumsum(mL)        # each mass spread over its cell
        if fixed_mix is None:
            self.pis = stats.beta.ppf((np.arange(J) + 0.5) / J, 358, 344)
        else:
            self.pis = np.array([fixed_mix])
        mu = al / (al + be)
        var = al * be / ((al + be) ** 2 * (al + be + 1))
        Epi = 358 / 702 if fixed_mix is None else fixed_mix
        Epi2 = (358 * 359) / (702 * 703) if fixed_mix is None else fixed_mix ** 2
        ES, EL = mu[0] - mu[2], mu[1] - mu[3]
        VS, VL = var[0] + var[2], var[1] + var[3]
        self.mean = Epi * ES + (1 - Epi) * EL
        E2 = Epi2 * (VS + ES ** 2) + 2 * (Epi - Epi2) * ES * EL + (1 - 2 * Epi + Epi2) * (VL + EL ** 2)
        self.sd = math.sqrt(E2 - self.mean ** 2)
        self.sdS, self.sdL, self.ES, self.EL = math.sqrt(VS), math.sqrt(VL), ES, EL

    def cdf(self, t):
        tot = 0.0
        for p in self.pis:
            z = (t - p * self.dS) / (1 - p)
            tot += np.dot(self.mS, np.interp(z, self.xL, self.FL, left=0.0, right=1.0))
        return tot / self.pis.size

    def q(self, p):
        return optimize.brentq(lambda t: self.cdf(t) - p, -0.5, 0.5, xtol=1e-9)


# =============================================================================================
print("\n-- Warm-up: the kidney stones, the Bayesian way")
al, be = post_params(0)
c.true("Warm-up: theta_A,small | D ~ Beta(82, 7)", (al[0], be[0]) == (82, 7))
c.true("Warm-up: pi_small | D ~ Beta(358, 344)", (1 + N_SMALL, 1 + N_LARGE) == (358, 344))
c.close("Warm-up notes: pi_small posterior mean 0.51", round(358 / 702, 2), 0.51, 1e-9)
sd_pi = math.sqrt(358 * 344 / (702 ** 2 * 703))
c.close("Warm-up notes: pi_small posterior SD 0.02", round(sd_pi, 2), 0.02, 1e-9)
c.close("Warm-up: 357/700 = 0.51", round(N_SMALL / N, 2), 0.51, 1e-9)

# =============================================================================================
print("\n-- Warm-up: the results (flat prior; exact grid integration)")
EX0 = ExactTau(0)
lo0, hi0 = 100 * EX0.q(0.025), 100 * EX0.q(0.975)
P0_0 = 1 - EX0.cdf(0.0)
P2_0 = 1 - EX0.cdf(0.02)
ROPE0 = EX0.cdf(0.02) - EX0.cdf(-0.02)
c.close("Warm-up results: posterior mean +5.1 pp (exact 5.150)", round(100 * EX0.mean, 1), 5.1, 1e-9)
c.close("Warm-up results: 95% CrI lower -1.4", round(lo0, 1), -1.4, 1e-9)
c.close("Warm-up results: 95% CrI upper 11.8", round(hi0, 1), 11.8, 1e-9)
c.close("Warm-up results: P(tau > 0 | D) = 0.94 (exact 0.938)", round(P0_0, 2), 0.94, 1e-9)
c.close("Recap notes: adjusted P(A better | D) = 0.938", P0_0, 0.938, 0.0006)
# unadjusted: Beta(274, 78) for A vs Beta(290, 62) for B, exact 1-D integral
pu, _ = integrate.quad(lambda x: stats.beta.pdf(x, 274, 78) * stats.beta.cdf(x, 290, 62), 0, 1,
                       points=[0.7, 0.78, 0.82, 0.9], limit=200)
c.close("Warm-up results: unadjusted P(A better | D) = 0.06 (exact 0.0647)", round(pu, 2), 0.06, 1e-9)
c.close("Recap notes: unadjusted P(B better | D) = 1 - 0.065 = 0.935", 1 - pu, 0.935, 0.001)
c.true("Recap: both 0.94s are rounding coincidences (0.935 and 0.938 both round to 0.94)",
       round(1 - pu, 2) == round(P0_0, 2) == 0.94 and abs((1 - pu) - P0_0) > 0.002)
# Why 5.1, not 5.4: plugging the posterior means into the formula gives the whole shift
mu0 = al / (al + be)
plug = 100 * (0.51 * (mu0[0] - mu0[2]) + 0.49 * (mu0[1] - mu0[3]))
c.close("Warm-up results: 5.4 -> 5.1 is entirely the Beta(1,1) pull (plug-in of posterior means)",
        plug, 100 * EX0.mean, 0.01)
pull = np.abs(mu0 - SUCC / TOT)
c.true("Warm-up results: the pull is largest in A-small (87) and B-large (80)",
       set(np.argsort(pull)[-2:]) == {0, 3}, f"pulls (pp) {np.round(100 * pull, 2)}")
# The pulls are uneven: the small-stone gap shrinks, the large-stone gap widens (slide and notes)
gs_raw, gl_raw = 100 * (SUCC[0] / TOT[0] - SUCC[2] / TOT[2]), 100 * (SUCC[1] / TOT[1] - SUCC[3] / TOT[3])
gs_post, gl_post = 100 * (mu0[0] - mu0[2]), 100 * (mu0[1] - mu0[3])
c.close("Warm-up results (notes): small-stone gap 6.44 -> 5.74 pp", round(gs_raw, 2), 6.44, 1e-9)
c.close("Warm-up results (notes): small-stone gap after the pull 5.74", round(gs_post, 2), 5.74, 1e-9)
c.close("Warm-up results (notes): large-stone gap 4.25 -> 4.54 pp", round(gl_raw, 2), 4.25, 1e-9)
c.close("Warm-up results (notes): large-stone gap after the pull 4.54", round(gl_post, 2), 4.54, 1e-9)
c.true("Warm-up results: slide rounding 6.4 -> 5.7 and 4.3 -> 4.5",
       (round(gs_raw, 1), round(gs_post, 1), round(gl_raw, 1), round(gl_post, 1)) == (6.4, 5.7, 4.3, 4.5))
c.true("Warm-up results: the flat prior shrinks the small-stone gap but widens the large-stone gap",
       gs_post < gs_raw and gl_post > gl_raw)
c.close("Warm-up results (notes): A-small drops about 1 point (0.97)", 100 * pull[0], 0.97, 0.01)
c.close("Warm-up results (notes): B-large drops about half a point (0.46)", 100 * pull[3], 0.46, 0.01)
c.close("Warm-up results (notes): net 0.51 x 5.74 + 0.49 x 4.54 = 5.15", 358 / 702 * gs_post + 344 / 702 * gl_post, 5.15, 0.005)
_wr = slide("Warm-up: the results")
c.true("Warm-up results: slide explains the uneven pulls (no 'shrinks every effect' reading)",
       "**shrinks** the small-stone gap (6.4 → 5.7 pp)" in _wr and "**widens** the large one (4.3 → 4.5)" in _wr)
# Warm-up: 'Beta(1, 1) acts like one imaginary success and one imaginary failure: mean (s + 1)/(n + 2)'
c.true("Warm-up: Beta(1 + s, 1 + f) posterior mean equals (s + 1)/(n + 2) in all four cells",
       np.allclose(mu0, (SUCC + 1) / (TOT + 2)))
c.close("Warm-up results (notes): A-small posterior mean 82/89 = 92.1 %", round(100 * mu0[0], 1), 92.1, 1e-9)
c.close("Warm-up results (notes): A-small raw rate 81/87 = 93.1 %", round(100 * SUCC[0] / TOT[0], 1), 93.1, 1e-9)
c.close("Warm-up results (notes): 6 % of the posterior lies below 0", round(100 * (1 - P0_0)), 6, 1e-9)
c.true("Warm-up results (notes): that 6 % exceeds the 2.5 % the interval leaves out below", 1 - P0_0 > 0.025)
c.true("Warm-up: slide states the pseudo-count reading of the flat prior",
       "one imaginary success and one imaginary failure" in slide("Warm-up: the kidney stones, the Bayesian way"))
# >= 10^6-draw Monte Carlo cross-check of the exact grid (the deck's R recipe, numpy RNG)
K = 2_000_000
th = np.column_stack([NP.beta(al[k], be[k], K) for k in range(4)])
pis = NP.beta(358, 344, K)
tau = 100 * (pis * (th[:, 0] - th[:, 2]) + (1 - pis) * (th[:, 1] - th[:, 3]))
c.close("Warm-up results: MC (2e6) mean agrees with exact", tau.mean(), 100 * EX0.mean, 0.01)
c.close("Warm-up results: MC (2e6) P(tau>0) agrees with exact", np.mean(tau > 0), P0_0, 0.0012)
qq = np.quantile(tau, [0.025, 0.975])
c.close("Warm-up results: MC (2e6) CrI lower agrees with exact", qq[0], lo0, 0.03)
c.close("Warm-up results: MC (2e6) CrI upper agrees with exact", qq[1], hi0, 0.03)
del th, pis, tau

# =============================================================================================
print("\n-- Classical numbers restated in the Bayesian and synthesis sections")
rate = SUCC / TOT
ps_, pl_ = N_SMALL / N, N_LARGE / N
ate = ps_ * (rate[0] - rate[2]) + pl_ * (rate[1] - rate[3])
c.close("Classical versus Bayesian: standardized ATE +5.4 pp", round(100 * ate, 1), 5.4, 1e-9)
naive = (SUCC[0] + SUCC[1]) / 350 - (SUCC[2] + SUCC[3]) / 350
c.close("Whole story: naive, B looks 4.6 pp better", round(100 * naive, 1), -4.6, 1e-9)
# IPW with cell-frequency propensities = standardization exactly
e_s, e_l = TOT[0] / N_SMALL, TOT[1] / N_LARGE
ipw = (SUCC[0] / e_s + SUCC[1] / e_l) / N - (SUCC[2] / (1 - e_s) + SUCC[3] / (1 - e_l)) / N
c.close("Whole story: standardization = IPW exactly", ipw, ate, 1e-12)
c.close("Rubin's view / appendix: e(small) = 0.24", round(e_s, 2), 0.24, 1e-9)
c.close("Rubin's view / appendix: e(large) = 0.77", round(e_l, 2), 0.77, 1e-9)
c.close("Appendix: mu_1(small) = 0.93", round(rate[0], 2), 0.93, 1e-9)
c.close("Appendix: Ybar_1 = 0.78", round((SUCC[0] + SUCC[1]) / 350, 2), 0.78, 1e-9)
# AIPW standard error sd(psi_i)/sqrt(n), saturated models (what the deck's CI uses)
psi = []
for k, (t, small) in enumerate([(1, 1), (1, 0), (0, 1), (0, 0)]):
    m1, m0 = (rate[0], rate[2]) if small else (rate[1], rate[3])
    e = e_s if small else e_l
    for y in [1] * SUCC[k] + [0] * FAIL[k]:
        psi.append(m1 - m0 + (t * (y - m1) / e) - ((1 - t) * (y - m0) / (1 - e)))
psi = np.array(psi)
se_aipw = psi.std(ddof=1) / math.sqrt(N)
c.close("Classical versus Bayesian: AIPW SE 3.36 pp", round(100 * se_aipw, 2), 3.36, 1e-9)
c.close("Classical versus Bayesian: 95% CI lower -1.2", round(100 * (ate - 1.96 * se_aipw), 1), -1.2, 1e-9)
c.close("Classical versus Bayesian: 95% CI upper 12.0 (11.955 with the AIPW SE)",
        round(100 * (ate + 1.96 * se_aipw), 1), 12.0, 1e-9)
v = rate * (1 - rate) / TOT
se_delta = math.sqrt(ps_ ** 2 * (v[0] + v[2]) + pl_ ** 2 * (v[1] + v[3]))
c.close("Prior x likelihood notes: delta-method SE 3.36", round(100 * se_delta, 2), 3.36, 1e-9)
up_delta = 100 * (ate + stats.norm.ppf(0.975) * se_delta)
print(f"      info: fixed-share delta-method upper limit = {up_delta:.4f} (prints as 11.9 in code/kidney_stones.R)")
fA, fB = 1 - (ps_ * rate[0] + pl_ * rate[1]), 1 - (ps_ * rate[2] + pl_ * rate[3])
rr = fB / fA
c.close("Whole story: B's failure risk is 1.32 x A's", round(rr, 2), 1.32, 1e-9)
c.close("Whole story: E-value 1.97", round(rr + math.sqrt(rr * (rr - 1)), 2), 1.97, 1e-9)
rrs = (1 - fA) / (1 - fB)
c.close("Whole story notes: E-value on the success scale 1.34", round(rrs + math.sqrt(rrs * (rrs - 1)), 2), 1.34, 1e-9)


# =============================================================================================
# Faithful port of the deck's sampler (byRgamma / byRbeta)
# =============================================================================================
_M = 0xFFFFFFFF


def fast_mulberry32(seed):
    """Same bits as deckjs.mulberry32 (checked below), in unsigned arithmetic: ~10x faster."""
    a = seed & _M

    def rng():
        nonlocal a
        a = (a + 0x6D2B79F5) & _M
        t = ((a ^ (a >> 15)) * (1 | a)) & _M
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & _M)) & _M) ^ t
        return ((t ^ (t >> 14)) & _M) / 4294967296
    return rng


def fast_randn(rng):
    """deckjs.randn (Box-Muller, as the deck)."""
    u = 0.0
    while u == 0.0:
        u = rng()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * rng())


_ok = True
for _seed in (0, 7, 2024, 3000, 4315, 5000, 2 ** 31 + 5):
    _r1, _r2 = mulberry32(_seed), fast_mulberry32(_seed)
    _ok &= all(_r1() == _r2() for _ in range(3000))
c.true("Port: fast_mulberry32 reproduces deckjs.mulberry32 bit for bit (7 seeds x 3000 draws)", _ok)
mulberry32 = fast_mulberry32          # noqa: F811  (all widget ports below use the fast version)
randn = fast_randn                    # noqa: F811


def by_rgamma(rng, k):
    """Marsaglia-Tsang (2000), exactly as the deck; valid for shape k >= 1."""
    d = k - 1 / 3
    cc = 1 / math.sqrt(9 * d)
    while True:
        while True:
            x = randn(rng)
            v = 1 + cc * x
            if v > 0:
                break
        v = v * v * v
        u = rng()
        if u < 1 - 0.0331 * x ** 4:
            return d * v
        if u == 0 or math.log(u) < 0.5 * x * x + d * (1 - v + math.log(v)):
            return d * v


def by_rbeta(rng, a, b):
    g = by_rgamma(rng, a)
    return g / (g + by_rgamma(rng, b))


def js_stats(draws):
    s = sorted(draws)
    S = len(s)
    return dict(mean=sum(s) / S, lo=s[int(0.025 * (S - 1))], hi=s[int(0.975 * (S - 1))],
                pPos=sum(1 for x in draws if x > 0) / S, p2=sum(1 for x in draws if x > 2) / S)


print("\n-- Bayesian kidney stones, live: the sampler itself")
rng = mulberry32(12345)
xs = np.array([by_rbeta(rng, 82, 7) for _ in range(20000)])
c.true("Live widget: byRbeta(82, 7) matches Beta(82, 7) (KS, 2e4 draws)",
       stats.kstest(xs, "beta", args=(82, 7)).pvalue > 1e-3)
xs = np.array([by_rbeta(rng, 56, 26) for _ in range(20000)])
c.true("Live widget: byRbeta(56, 26) matches Beta(56, 26) (KS, 2e4 draws)",
       stats.kstest(xs, "beta", args=(56, 26)).pvalue > 1e-3)
gs = np.array([by_rgamma(rng, 7.0) for _ in range(20000)])
c.true("Live widget: byRgamma at the smallest shape used (7) matches Gamma(7) (KS)",
       stats.kstest(gs, "gamma", args=(7.0,)).pvalue > 1e-3)
al500, be500 = post_params(500)
c.true("Live widget: every Gamma shape used is >= 1 (Marsaglia-Tsang needs k >= 1; min is 7)",
       min(post_params(0)[1].min(), al500.min(), be500.min(), 78, 62, 344) >= 7)


def by_draws(a, adj, seed=29, S=50000):
    """byDraws, line for line."""
    rng = mulberry32(seed)
    out = [0.0] * S
    for s in range(S):
        if adj:
            As = by_rbeta(rng, 1 + a * P_S + 81, 1 + a * (1 - P_S) + 6)
            Bs = by_rbeta(rng, 1 + a * P_S + 234, 1 + a * (1 - P_S) + 36)
            Al = by_rbeta(rng, 1 + a * P_L + 192, 1 + a * (1 - P_L) + 71)
            Bl = by_rbeta(rng, 1 + a * P_L + 55, 1 + a * (1 - P_L) + 25)
            pS = by_rbeta(rng, 1 + 357, 1 + 343)
            out[s] = 100 * (pS * (As - Bs) + (1 - pS) * (Al - Bl))
        else:
            p = 562 / 700
            out[s] = 100 * (by_rbeta(rng, 1 + a * p + 273, 1 + a * (1 - p) + 77)
                            - by_rbeta(rng, 1 + a * p + 289, 1 + a * (1 - p) + 61))
    return out


# exact values of the skeptical-prior posteriors
EXA = {a: ExactTau(a) for a in (0, 50, 100, 200, 500)}
EXA[0] = EX0
EXQ = {}
for a, ex in EXA.items():
    EXQ[a] = dict(mean=100 * ex.mean, lo=100 * ex.q(0.025), hi=100 * ex.q(0.975),
                  p0=1 - ex.cdf(0.0), p2=1 - ex.cdf(0.02), sd=100 * ex.sd)

print("\n-- Bayesian kidney stones, live (port of byDraws, seed 29, 50 000 draws)")
W = {}
for a, adj in [(0, True), (100, True), (500, True), (0, False), (500, False)]:
    W[(a, adj)] = js_stats(by_draws(a, adj))
w0 = W[(0, True)]
c.close("Live widget port fidelity: seed 2024, a = 0 mean equals node's 5.1679047377",
        js_stats(by_draws(0, True, seed=2024))["mean"], 5.167904737691785, 1e-9)
for a in (0, 100, 500):
    w, ex = W[(a, True)], EXQ[a]
    se_m = ex["sd"] / math.sqrt(50000)
    c.close(f"Live widget a = {a}: on-screen mean within 3 MC SE of exact {ex['mean']:.3f}", w["mean"], ex["mean"], 3 * se_m)
    for key in ("pPos", "p2"):
        exv = ex["p0" if key == "pPos" else "p2"]
        c.close(f"Live widget a = {a}: on-screen {key} within 3 MC SE of exact {exv:.4f}", w[key], exv,
                3 * math.sqrt(exv * (1 - exv) / 50000))
    print(f"      on screen a={a}: mean {fx(w['mean'])}, CrI [{fx(w['lo'])}, {fx(w['hi'])}] width {fx(w['hi'] - w['lo'])}, "
          f"P0 {fx(w['pPos'], 2)}, P2 {fx(w['p2'], 2)}")
c.close("Live widget a = 0 unadjusted: on-screen P(tau > 0) shows 0.06", round(W[(0, False)]["pPos"], 2), 0.06, 1e-9)
# numbers in the notes (exact values, rounded as quoted)
notes = {0: (5.1, 0.94, 0.83, 13.2), 100: (2.7, 0.87, 0.62, 9.7), 500: (1.0, 0.75, 0.26, 5.9)}
for a, (m, p0, p2, wd) in notes.items():
    ex = EXQ[a]
    c.close(f"Live widget notes a = {a}: mean {m}", round(ex["mean"], 1), m, 1e-9)
    c.close(f"Live widget notes a = {a}: P(tau > 0) {p0}", round(ex["p0"], 2), p0, 1e-9)
    c.close(f"Live widget notes a = {a}: P(tau > 2 pp) {p2}", round(ex["p2"], 2), p2, 1e-9)
    c.close(f"Live widget notes a = {a}: interval width {wd}", round(ex["hi"] - ex["lo"], 1), wd, 1e-9)
for a, (m, p0, p2, wd) in notes.items():   # the seed is chosen so the screen shows the notes' numbers
    w = W[(a, True)]
    c.true(f"Live widget a = {a}: on-screen readout matches the notes (seed 29)",
           (fx(w["mean"]), fx(w["pPos"], 2), fx(w["p2"], 2), fx(w["hi"] - w["lo"])) == (fx(m), fx(p0, 2), fx(p2, 2), fx(wd)),
           f'{fx(w["mean"])}, {fx(w["pPos"], 2)}, {fx(w["p2"], 2)}, width {fx(w["hi"] - w["lo"])}')
c.close("Live widget notes: R check a = 0 gives 5.15", round(EXQ[0]["mean"], 2), 5.15, 1e-9)
c.close("Live widget notes: R check a = 100 gives 2.73", round(EXQ[100]["mean"], 2), 2.73, 1e-9)
c.close("Live widget notes: R check a = 500 gives 1.03", round(EXQ[500]["mean"], 2), 1.03, 1e-9)
# readout logic, swept over the slider (exact): narrower posterior, falling mean, P(tau>0) stays > 0.75
sweep = [(a, ExactTau(a, J=16)) for a in range(0, 501, 10)]
means = [e.mean for _, e in sweep]
sds = [e.sd for _, e in sweep]
p0s = [1 - e.cdf(0.0) for _, e in sweep]
p2s = [1 - e.cdf(0.02) for _, e in sweep]
c.true("Live widget readout: mean, SD, P(tau>0), P(tau>2) all fall monotonically in a (0..500)",
       all(np.diff(means) < 0) and all(np.diff(sds) < 0) and all(np.diff(p0s) < 0) and all(np.diff(p2s) < 0))
c.true("Live widget readout 'mass stays mostly right of 0': P(tau > 0) >= 0.75 for every a",
       min(p0s) >= 0.75, f"min {min(p0s):.4f}")
c.true("Live widget readout 'P(tau > 0) falls far more slowly than the mean': relative fall of mean > 2x that of P(tau>0)",
       all((1 - means[i] / means[0]) > 2 * (1 - p0s[i] / p0s[0]) for i in range(1, len(sweep))))
c.true("Live widget notes 'mean and spread both shrink, the mean faster': mean/SD falls monotonically in a",
       all(np.diff(np.array(means) / np.array(sds)) < 0))
c.true("Live widget readout no longer claims the direction is 'robust'",
       "The <i>direction</i> is robust" not in DECK and "much less sensitive to the prior than the <i>size</i>" in DECK)
# Readout branches: a <= 20 'mild ... shrinks a little'; 20 < a < 100 'moderate: tau shrinks noticeably,
# P(tau > 0) only a little'; a >= 100 'strong ... the mean shrinks a lot'
_fall = {a: 1 - e.mean / sweep[0][1].mean for a, e in sweep}
_pfall = {a: (1 - sweep[0][1].cdf(0.0)) - (1 - e.cdf(0.0)) for a, e in sweep}
c.true("Live widget readout 'mild skeptic ... shrinks a little': mean falls under a fifth for a <= 20",
       all(_fall[a] < 0.2 for a in _fall if 0 < a <= 20), str({a: round(_fall[a], 3) for a in (10, 20)}))
c.true("Live widget readout 'moderate skeptic: tau shrinks noticeably, P(tau > 0) only a little' for 20 < a < 100",
       all(0.15 < _fall[a] < 0.5 and _pfall[a] < 0.07 for a in _fall if 20 < a < 100),
       str({a: (round(_fall[a], 3), round(_pfall[a], 3)) for a in (30, 90)}))
c.true("Live widget readout 'strong skeptic ... the mean shrinks a lot' for a >= 100 (at least 45 %)",
       all(_fall[a] >= 0.45 for a in _fall if a >= 100), f"a=100: {_fall[100]:.3f}")
c.true("Live widget readout: with Adjust off the labels say 'crude A − B (not τ)', not τ",
       'Posterior mean of ${byAdj ? "τ" : "the crude A − B (not τ)"}' in DECK and 'byAD < 100 ? "A moderate skeptic' in DECK)
print(f"      info: 'mild skeptic ... shrinks a little' boundary a = 50: mean {100 * means[5]:.2f} pp = "
      f"{means[5] / means[0]:.0%} of flat; P(tau>2) {p2s[5]:.2f}")
pu500 = W[(500, False)]["pPos"]
print(f"      info: unadjusted readout 'confidently picks B' at a = 500: on-screen P(tau>0) = {pu500:.2f}")
# Beta(a, a) prior centered at 50% can reverse the effect (notes)
a5 = 500
mm = (SUCC + a5) / (TOT + 2 * a5)
tau_half = 0.51 * (mm[0] - mm[2]) + 0.49 * (mm[1] - mm[3])
c.true("Live widget notes: a Beta(a, a) prior can create a spurious effect (sign flips at a = 500)", tau_half < 0,
       f"tau = {100 * tau_half:.2f} pp")

# >= 10^6-draw MC cross-check of the exact skeptical posteriors
for a in (100, 500):
    alq, beq = post_params(a)
    K = 1_000_000
    th = [NP.beta(alq[k], beq[k], K) for k in range(4)]
    pp = NP.beta(358, 344, K)
    t = 100 * (pp * (th[0] - th[2]) + (1 - pp) * (th[1] - th[3]))
    c.close(f"Live widget a = {a}: MC (1e6) P(tau>2) agrees with exact", np.mean(t > 2), EXQ[a]["p2"], 0.0015)
    c.close(f"Live widget a = {a}: MC (1e6) mean agrees with exact", t.mean(), EXQ[a]["mean"], 0.008)

# =============================================================================================
print("\n-- Why the direction survives: the joint posterior")
EXF = {a: ExactTau(a, fixed_mix=357 / 700) for a in (0, 100, 500)}
for a, r in zip((0, 100, 500), (1.5, 1.1, 0.7)):
    c.close(f"Joint posterior notes a = {a}: mean/SD about {r}", round(EXF[a].mean / EXF[a].sd, 1), r, 1e-9)
    c.close(f"Joint posterior notes a = {a}: Phi(mean/SD) ~ P(tau>0)", pnorm(EXF[a].mean / EXF[a].sd),
            1 - EXF[a].cdf(0.0), 0.006)
c.close("Joint posterior notes: SD of Delta_small 3.5 pp", round(100 * EXF[0].sdS, 1), 3.5, 1e-9)
c.close("Joint posterior notes: SD of Delta_large 5.8 pp", round(100 * EXF[0].sdL, 1), 5.8, 1e-9)
c.close("Joint posterior notes: fixed mix P(tau>0) = 0.938", round(1 - EXF[0].cdf(0.0), 3), 0.938, 1e-9)
c.close("Joint posterior notes: drawn pi_small P(tau>0) = 0.938", round(P0_0, 3), 0.938, 1e-9)
c.close("Joint posterior: arrow starts at the flat-prior center x = 5.7", round(100 * EXF[0].ES, 1), 5.7, 1e-9)
c.close("Joint posterior: arrow starts at the flat-prior center y = 4.5", round(100 * EXF[0].EL, 1), 4.5, 1e-9)
# line tau = 0 drawn from (-10, 10*357/343) to (20, -20*357/343)
on_line = [(357 / 700) * x + (343 / 700) * y for x, y in [(-10, 10 * 357 / 343), (20, -20 * 357 / 343)]]
c.true("Joint posterior: the drawn line is tau = 0", max(map(abs, on_line)) < 1e-12)


def by_joint(a, base=3000, n=1500):
    out = []
    for i in range(n):
        rng = mulberry32(base + i)
        As = by_rbeta(rng, 1 + a * P_S + 81, 1 + a * (1 - P_S) + 6)
        Bs = by_rbeta(rng, 1 + a * P_S + 234, 1 + a * (1 - P_S) + 36)
        Al = by_rbeta(rng, 1 + a * P_L + 192, 1 + a * (1 - P_L) + 71)
        Bl = by_rbeta(rng, 1 + a * P_L + 55, 1 + a * (1 - P_L) + 25)
        out.append((357 / 700) * 100 * (As - Bs) + (343 / 700) * 100 * (Al - Bl))
    t = np.array(out)
    return t.mean(), t.std(ddof=1), np.mean(t > 0)


for a, p0 in zip((0, 100, 500), (0.94, 0.87, 0.75)):
    m, s, p = by_joint(a)
    c.close(f"Joint posterior widget a = {a}: orange share shows {p0}", round(p, 2), p0, 1e-9)
    c.close(f"Joint posterior widget a = {a}: mean/SD within MC error of exact", m / s, EXF[a].mean / EXF[a].sd, 0.06)
    print(f"      on screen a={a}: mean {fx(m)} pp, SD {fx(s)}, mean/SD {fx(m / s, 2)}, share {fx(p, 2)}")

# =============================================================================================
print("\n-- Impute the ? cells, draw by draw")


def by_imp_draw(k):
    rng = mulberry32(5000 + k)
    th = [by_rbeta(rng, 82, 7), by_rbeta(rng, 193, 72), by_rbeta(rng, 235, 37), by_rbeta(rng, 56, 26)]
    pi = by_rbeta(rng, 358, 344)

    def binom(n_, p_):
        cnt = 0
        for _ in range(n_):
            if rng() < p_:
                cnt += 1
        return cnt
    As0, Al0, Bs1, Bl1 = binom(87, th[2]), binom(263, th[3]), binom(270, th[0]), binom(80, th[1])
    y1, y0 = 81 + 192 + Bs1 + Bl1, As0 + Al0 + 234 + 55
    return 100 * (y1 - y0) / 700, 100 * (pi * (th[0] - th[2]) + (1 - pi) * (th[1] - th[3]))


imp = [by_imp_draw(k) for k in range(4000)]
for nd in (2000, 4000):
    sa = js_stats([d[0] for d in imp[:nd]])
    po = js_stats([d[1] for d in imp[:nd]])
    print(f"      on screen after {nd} draws: sample ATE {fx(sa['mean'])} [{fx(sa['lo'])}, {fx(sa['hi'])}], "
          f"population ATE {fx(po['mean'])} [{fx(po['lo'])}, {fx(po['hi'])}]")
sa4 = js_stats([d[0] for d in imp])
c.close("Impute notes (4000 draws): sample ATE about +5.2", round(sa4["mean"], 1), 5.2, 1e-9)
c.close("Impute notes (4000 draws): sample ATE interval lower 0.0", round(sa4["lo"], 1), 0.0, 1e-9)
c.close("Impute notes (4000 draws): sample ATE interval upper 10.4", round(sa4["hi"], 1), 10.4, 1e-9)
# posteriors by 1e6-draw Monte Carlo
K = 1_000_000
tAs, tAl, tBs, tBl = (NP.beta(82, 7, K), NP.beta(193, 72, K), NP.beta(235, 37, K), NP.beta(56, 26, K))
piK = NP.beta(358, 344, K)
pate = 100 * (piK * (tAs - tBs) + (1 - piK) * (tAl - tBl))
csate = 100 * ((357 / 700) * (tAs - tBs) + (343 / 700) * (tAl - tBl))


def sate_from(Bs1, Bl1, As0, Al0):
    return 100 * ((273 + Bs1 + Bl1) - (As0 + Al0 + 289)) / 700


sate = sate_from(NP.binomial(270, tAs), NP.binomial(80, tAl), NP.binomial(87, tBs), NP.binomial(263, tBl))
qs, qp, qc = (np.quantile(x, [0.025, 0.975]) for x in (sate, pate, csate))
c.close("Impute notes: exact sample-ATE posterior mean +5.2", round(sate.mean(), 1), 5.2, 1e-9)
c.close("Impute notes: exact sample-ATE interval lower 0.0", round(qs[0], 1), 0.0, 0.1)
c.close("Impute notes: exact sample-ATE interval upper 10.4", round(qs[1], 1), 10.4, 1e-9)
c.close("Impute notes: exact population-ATE mean +5.1 (= warm-up, exact 5.150)", round(100 * EX0.mean, 1), 5.1, 1e-9)
c.close("Impute notes: MC (1e6) population-ATE mean agrees with exact", pate.mean(), 100 * EX0.mean, 0.012)
c.close("Impute notes: exact population-ATE interval upper 11.8", round(qp[1], 1), 11.8, 1e-9)
c.true("Bayesian g-computation footnote: width sample ATE < conditional (this slide) <= population",
       (qs[1] - qs[0]) < (qc[1] - qc[0]) <= (qp[1] - qp[0]) + 0.02,
       f"widths {qs[1] - qs[0]:.2f}, {qc[1] - qc[0]:.2f}, {qp[1] - qp[0]:.2f}")


def coupled(nsucc, nfail, p_other, p_own, upper):
    """Impute the other-arm outcome under the Frechet upper (comonotone) or lower bound coupling."""
    if upper:
        p11 = np.minimum(p_other, p_own) / p_own
        p10 = np.maximum(p_other - p_own, 0) / (1 - p_own)
    else:
        p11 = np.maximum(p_other + p_own - 1, 0) / p_own
        p10 = np.minimum(p_other, 1 - p_own) / (1 - p_own)
    return NP.binomial(nsucc, p11) + NP.binomial(nfail, p10)


sate_hi = sate_from(coupled(234, 36, tAs, tBs, True), coupled(55, 25, tAl, tBl, True),
                    coupled(81, 6, tBs, tAs, True), coupled(192, 71, tBl, tAl, True))
sate_lo = sate_from(coupled(234, 36, tAs, tBs, False), coupled(55, 25, tAl, tBl, False),
                    coupled(81, 6, tBs, tAs, False), coupled(192, 71, tBl, tAl, False))
q_hi, q_lo = np.quantile(sate_hi, [0.025, 0.975]), np.quantile(sate_lo, [0.025, 0.975])
shift = sate.mean() - sate_hi.mean()
print(f"      info: sample ATE under Y(0),Y(1) comonotone: mean {sate_hi.mean():.2f}, width {q_hi[1] - q_hi[0]:.2f}; "
      f"countermonotone: mean {sate_lo.mean():.2f}, width {q_lo[1] - q_lo[0]:.2f}; independent: "
      f"{sate.mean():.2f}, {qs[1] - qs[0]:.2f}")
c.true("Impute notes: the dependence assumption barely moves the mean (< 0.3 pp) but changes the width",
       abs(shift) < 0.3 and (q_hi[1] - q_hi[0]) - (q_lo[1] - q_lo[0]) > 2)
# FAILS UNTIL FIXED: the deeper slide's notes say the sample ATE's mean "does not depend" on the
# Y(0)-Y(1) dependence; it does (here by up to ~0.2 pp), and the width moves by ~20 %.
c.true("The posterior of an effect is a simulation (notes): no claim that the SATE mean 'does not depend' on the "
       "Y(0)-Y(1) dependence", "mean does not depend on that choice" not in DECK,
       f"comonotone coupling shifts the mean by {shift:+.2f} pp")
del tAs, tAl, tBs, tBl, piK, pate, csate, sate, sate_hi, sate_lo

# =============================================================================================
print("\n-- The Bayesian outcome model / Bayesian g-computation / In code (conjugate formulas)")
# scalar precision weighting = matrix formula with one column
rs = np.random.default_rng(1)
y = rs.normal(3, 2, 40)
sig2, b0, s0 = 4.0, 0.0, 1.5
m_scalar = ((40 / sig2) * y.mean() + b0 / s0 ** 2) / (40 / sig2 + 1 / s0 ** 2)
F1 = np.ones((40, 1))
V1 = np.linalg.inv(F1.T @ F1 / sig2 + np.eye(1) / s0 ** 2)
m_mat = (V1 @ (F1.T @ y / sig2 + np.array([b0]) / s0 ** 2))[0]
c.close("Bayesian outcome model: scalar precision-weighted mean = matrix formula", m_scalar, m_mat, 1e-12)
# matrix posterior = ridge solution; draws Z chol(V) + m have covariance V (the base-R tab)
n = 2000
X1, X2 = rs.normal(size=n), rs.normal(size=n)
Tt = (rs.random(n) < 1 / (1 + np.exp(-(0.8 * X1 + 1.0 * X2)))).astype(float)
Y = 1 + X1 + 1.5 * X2 + 2 * Tt + rs.normal(size=n)
F = np.column_stack([np.ones(n), Tt, X1, X2, Tt * X1, Tt * X2])
s2 = np.sum((Y - F @ np.linalg.lstsq(F, Y, rcond=None)[0]) ** 2) / (n - F.shape[1])
Sig0inv = np.eye(6) / 25
V = np.linalg.inv(F.T @ F / s2 + Sig0inv)
m = V @ (F.T @ Y / s2)
ridge = np.linalg.solve(F.T @ F + s2 * Sig0inv, F.T @ Y)
c.close("Bayesian outcome model notes: m = V F'y / sigma^2 equals the ridge solution", np.max(np.abs(m - ridge)), 0, 1e-10)
R = np.linalg.cholesky(V).T                        # R's chol(): upper triangular, R'R = V
Bd = rs.standard_normal((200_000, 6)) @ R + m
c.true("In code (R base): Z %*% chol(V) + m has covariance V",
       np.max(np.abs(np.cov(Bd.T) - V)) < 0.02 * np.max(np.abs(V)))
F1m = F.copy(); F1m[:, 1] = 1; F1m[:, 4] = X1; F1m[:, 5] = X2
F0m = F.copy(); F0m[:, 1] = 0; F0m[:, 4] = 0; F0m[:, 5] = 0
dif = (F1m - F0m).mean(axis=0)
tau_g = Bd @ dif
c.close("Bayesian g-computation: posterior mean of tau = plug-in g-computation at m", tau_g.mean(), dif @ m, 0.005)
c.close("In code (PyMC): mean of mu1 - mu0 = bT + g . mean(X)", dif @ m, m[1] + m[4:] @ np.array([X1.mean(), X2.mean()]), 1e-12)
c.true("Bayesian g-computation: 95% CrI covers the true ATE = 2", np.quantile(tau_g, 0.025) < 2 < np.quantile(tau_g, 0.975))
# Bayesian bootstrap weights: normalized Exp(1) = Dirichlet(1, ..., 1)
g = rs.exponential(size=(200_000, 5))
wdir = g / g.sum(axis=1, keepdims=True)
c.close("Propensity scores in a Bayesian analysis: normalized rexp has Dirichlet(1) variance (n-1)/(n^2(n+1))",
        wdir[:, 0].var(), 4 / (25 * 6), 0.001)

# =============================================================================================
print("\n-- How much did your choices matter? / Prior sensitivity as a curve")
c.close("Choices slide: a = 100 shrinks 5.1 -> 2.7", round(EXQ[100]["mean"], 1), 2.7, 1e-9)
c.close("Choices slide: P(tau > 0) 0.94 -> 0.87", round(EXQ[100]["p0"], 2), 0.87, 1e-9)
curve_notes = {0: (5.1, 0.94, 0.83), 100: (2.7, 0.87, 0.62), 200: (1.9, 0.82, 0.48), 500: (1.0, 0.75, 0.26)}
for a, (m_, p0, p2) in curve_notes.items():
    ex = EXQ[a]
    c.close(f"Prior sensitivity curve notes a = {a}: mean {m_}", round(ex["mean"], 1), m_, 1e-9)
    c.close(f"Prior sensitivity curve notes a = {a}: P(tau>0) {p0}", round(ex["p0"], 2), p0, 1e-9)
    c.close(f"Prior sensitivity curve notes a = {a}: P(tau>2) {p2}", round(ex["p2"], 2), p2, 1e-9)


def by_curve_point(a, seed=23, S=10000):
    rng = mulberry32(seed)
    tot = n0 = n2 = 0
    for _ in range(S):
        As = by_rbeta(rng, 1 + a * P_S + 81, 1 + a * (1 - P_S) + 6)
        Bs = by_rbeta(rng, 1 + a * P_S + 234, 1 + a * (1 - P_S) + 36)
        Al = by_rbeta(rng, 1 + a * P_L + 192, 1 + a * (1 - P_L) + 71)
        Bl = by_rbeta(rng, 1 + a * P_L + 55, 1 + a * (1 - P_L) + 25)
        p = by_rbeta(rng, 358, 344)
        t = 100 * (p * (As - Bs) + (1 - p) * (Al - Bl))
        tot += t; n0 += t > 0; n2 += t > 2
    return tot / S, n0 / S, n2 / S


for a in (0, 100, 200, 500):
    m_, p0, p2 = by_curve_point(a)
    ex = EXQ[a]
    c.close(f"Prior sensitivity curve widget a = {a}: P(tau>2) within 3 MC SE", p2, ex["p2"], 3 * math.sqrt(ex["p2"] * (1 - ex["p2"]) / 1e4))
    c.close(f"Prior sensitivity curve widget a = {a}: mean within 3 MC SE", m_, ex["mean"], 3 * ex["sd"] / 100)
    print(f"      on screen a={a}: mean {fx(m_)}, P0 {fx(p0, 2)}, P2 {fx(p2, 2)}")
    want = {0: (5.1, 0.94, 0.83), 100: (2.7, 0.87, 0.62), 200: (1.9, 0.82, 0.48), 500: (1.0, 0.75, 0.26)}[a]
    c.true(f"Prior sensitivity curve widget a = {a}: on-screen values match the notes (seed 23)",
           (fx(m_), fx(p0, 2), fx(p2, 2)) == (fx(want[0]), fx(want[1], 2), fx(want[2], 2)), f"{fx(m_)}, {fx(p0, 2)}, {fx(p2, 2)}")

# =============================================================================================
print("\n-- Decisions with the causal posterior (flat prior, exact)")
c.close("Decisions: P(tau > 0 | D) = 0.94", round(P0_0, 2), 0.94, 1e-9)
c.close("Decisions: P(tau > 2 pp | D) = 0.83", round(P2_0, 2), 0.83, 1e-9)
c.close("Decisions: ROPE P(|tau| < 2 pp | D) = 0.16", round(ROPE0, 2), 0.16, 1e-9)
c.close("Decisions notes: linear-utility threshold = posterior mean 5.1", round(100 * EX0.mean, 1), 5.1, 1e-9)

# =============================================================================================
print("\n-- Prior x likelihood -> decision (normal-normal widget, deck pnorm)")


def bpost(m0, s0_, hat, se, delta):
    p = 1 / s0_ ** 2 + 1 / se ** 2
    mm_ = (m0 / s0_ ** 2 + hat / se ** 2) / p
    s = math.sqrt(1 / p)
    return dict(m=mm_, s=s, pPos=1 - pnorm(-mm_ / s), pDelta=1 - pnorm((delta - mm_) / s),
                pRope=pnorm((delta - mm_) / s) - pnorm((-delta - mm_) / s), lo=mm_ - 1.96 * s, hi=mm_ + 1.96 * s)


d0 = bpost(0, 10, 5.4, 3.4, 2)
c.close("Prior x likelihood notes: default posterior mean 4.8", round(d0["m"], 1), 4.8, 1e-9)
c.close("Prior x likelihood notes: default posterior SD 3.2", round(d0["s"], 1), 3.2, 1e-9)
c.close("Prior x likelihood notes: default P(tau > 0) 0.93", round(d0["pPos"], 2), 0.93, 1e-9)
c.close("Prior x likelihood notes: default P(tau > 2) 0.81", round(d0["pDelta"], 2), 0.81, 1e-9)
c.close("Prior x likelihood notes: default ROPE 0.17", round(d0["pRope"], 2), 0.17, 1e-9)
c.close("Prior x likelihood notes: shrink factor 100/(100+3.4^2) = 0.90", round(100 / (100 + 3.4 ** 2), 2), 0.90, 1e-9)
d1 = bpost(0, 2, 5.4, 3.4, 2)
c.close("Prior x likelihood notes: prior SD 2 -> mean 1.4", round(d1["m"], 1), 1.4, 1e-9)
c.close("Prior x likelihood notes: prior SD 2 -> P(tau > 2) 0.36", round(d1["pDelta"], 2), 0.36, 1e-9)
d2 = bpost(0, 10, 5.4, 1, 2)
c.close("Prior x likelihood notes: SE 1 -> N(5.3, ...)", round(d2["m"], 1), 5.3, 1e-9)
c.close("Prior x likelihood notes: SE 1 -> SD 1.0", round(d2["s"], 1), 1.0, 1e-9)
c.true("Prior x likelihood notes: SE 1 -> P(tau > 0) essentially 1", d2["pPos"] > 0.999999)
c.close("Prior x likelihood notes: (3.4/1)^2 ~ 12x the patients", round(3.4 ** 2), 12, 1e-9)
d3 = bpost(0, 10, 5.4, 3.4, 5)
c.close("Prior x likelihood notes: delta = 5 -> P(tau > delta) 0.48", round(d3["pDelta"], 2), 0.48, 1e-9)
c.close("Prior x likelihood caption: flat prior gives back 5.4", bpost(0, 1e6, 5.4, 3.4, 2)["m"], 5.4, 1e-6)
# sweep the sliders: deck pnorm-based probabilities vs scipy, ROPE + tails = 1
worst = 0.0
for m0 in np.arange(-10, 10.01, 2.5):
    for s0_ in (0.5, 2, 10, 30):
        for hat in (-10, 0, 5.4, 15):
            for se in (0.5, 3.4, 10):
                for dl in (0, 2, 10):
                    r = bpost(m0, s0_, hat, se, dl)
                    worst = max(worst, abs(r["pPos"] - stats.norm.sf(0, r["m"], r["s"])),
                                abs(r["pDelta"] - stats.norm.sf(dl, r["m"], r["s"])),
                                abs(r["pRope"] - (stats.norm.cdf(dl, r["m"], r["s"]) - stats.norm.cdf(-dl, r["m"], r["s"]))))
c.true("Prior x likelihood: readout probabilities match scipy over the slider grid (< 2e-7)", worst < 2e-7, f"worst {worst:.1e}")

# =============================================================================================
print("\n-- More data fixes noise, not bias (frailty widget)")


def sy(logn, gap):
    n_ = round(10 ** logn)
    m_ = 5 - 20 * gap
    s = 3.4 * math.sqrt(700 / n_)
    return n_, m_, s, m_ - 1.96 * s, m_ + 1.96 * s, 1 - pnorm(-m_ / s)


s700 = (-1 - 1.96 * 3.4, -1 + 1.96 * 3.4)
c.true("Frailty notes: n = 700, g = 0.3 -> [-7.7, 5.7]", (fx(s700[0]), fx(s700[1])) == ("-7.7", "5.7"))
nD, *_, loD, hiD, _ = sy(2.85, 0.3)
print(f"      info: the slider cannot reach n = 700; its default is n = {nD}, which shows [{fx(loD)}, {fx(hiD)}]")
_, _, _, lo4, hi4, _ = sy(4, 0.3)
c.true("Frailty notes: n = 10 000 -> [-2.8, 0.8], misses +5", (fx(lo4), fx(hi4)) == ("-2.8", "0.8") and hi4 < 5)
_, _, _, lo6, hi6, p06 = sy(6, 0.3)
c.true("Frailty notes: n = 10^6 -> [-1.2, -0.8], P(tau>0) ~ 0", (fx(lo6), fx(hi6)) == ("-1.2", "-0.8") and p06 < 1e-9)
ok = True
for gi in range(11):
    gap = gi * 0.05
    for li in range(81):
        n_, m_, s, lo, hi, _ = sy(2 + 0.05 * li, gap)
        covers = lo <= 5 <= hi
        if gap == 0 and not covers:
            ok = False
        if gap > 0 and m_ == 5:
            ok = False
c.true("Frailty readout: with g = 0 every interval covers +5; with g > 0 the center is off", ok)
# the bias formula -20 g needs the frailty gap WITHIN each stone size (and an additive U effect)
P_small = 0.51


def adjusted_bias(u_A, u_B, effect_u=-20.0):
    """Standardized (adjusted for stone size) estimate minus truth, U additive on the pp scale."""
    return sum(px * effect_u * (u_A[x] - u_B[x]) for x, px in (("s", P_small), ("l", 1 - P_small)))


c.close("Frailty: bias = -20 g when the gap g holds within each stone size",
        adjusted_bias({"s": 0.4, "l": 0.6}, {"s": 0.1, "l": 0.3}), -20 * 0.3, 1e-12)
# counterexample: frailty differs between arms only through stone size (no within-size gap)
uA, uB = {"s": 0.2, "l": 0.6}, {"s": 0.2, "l": 0.6}
marg_gap = (87 * uA["s"] + 263 * uA["l"]) / 350 - (270 * uB["s"] + 87 * 0 + 80 * uB["l"]) / 350
c.true("Frailty: a marginal gap with no within-size gap gives zero adjusted bias (so the condition matters)",
       abs(adjusted_bias(uA, uB)) < 1e-12 and marg_gap > 0.1, f"marginal gap {marg_gap:.2f}")
# FAILS UNTIL FIXED: the slide's story must say the gap g holds within each stone size.
c.true("More data fixes noise (slide text): the frailty gap is stated 'within each stone size'",
       "within each stone size" in slide("More data fixes noise, not bias"))

# =============================================================================================
print("\n-- Conclusions / References / Appendix")
concl = slide("Conclusions")
c.true("Conclusions: slide found", bool(concl))
# FAILS UNTIL FIXED: code/kidney_stones.R uses the fixed-share delta-method SE (upper 11.9498 -> 11.9),
# not the deck's AIPW SE (11.955 -> 12.0), and computes no P(tau>2), ROPE, skeptical prior, E-value.
c.true("Conclusions: no claim that kidney_stones.R reproduces 'every' kidney-stone number while it prints 11.9",
       not ("reproduces every kidney-stone number" in concl and fx(up_delta) != "12.0"),
       f"kidney_stones.R upper limit {up_delta:.4f}")
refs = slide("References II")
# FAILS UNTIL FIXED (NIT): works cited on the Bayesian slides are missing from the reference list.
c.true("References II: Robins & Ritov (1997), cited on 'Propensity scores in a Bayesian analysis'",
       "Ritov" in refs)
c.true("References II: Hill & Su (2013), cited on the BART slide", "Su, Y" in refs or "Hill, J. L. and Su" in refs
       or "Hill, J. and Su" in refs)
app2 = slide("Appendix: notation for designs and Bayes")
c.true("Appendix II: slide found", bool(app2))
# FAILS UNTIL FIXED (NIT): Rubin's slide says theta = the four success rates AND the stone-size mix.
theta_row = next((ln for ln in app2.splitlines() if ln.startswith("| $\\theta$")), "")
c.true("Appendix II: theta row matches Rubin's slide (includes the stone-size mix)",
       "mix" in theta_row or "pi_{" in theta_row, theta_row)

# =============================================================================================
print("\n-- Shared helpers (last {ojs} cell)")
z = np.linspace(-10, 10, 40001)
err = np.max(np.abs(np.array([pnorm(v) for v in z]) - stats.norm.cdf(z)))
c.true("pnorm: Abramowitz-Stegun 26.2.17 abs error < 7.5e-8 on [-10, 10]", err < 7.5e-8, f"max {err:.2e}")
c.close("pnorm(0) = 0.5", pnorm(0.0), 0.5, 1e-8)
c.close("pnorm(1.96) = 0.975", pnorm(1.96), stats.norm.cdf(1.96), 1e-7)
for p in (0.8, 0.9, 0.95, 0.975, 0.995):
    c.close(f"qnorm({p}) vs scipy (ci widget levels)", qnorm(p), stats.norm.ppf(p), 3e-6)
c.true("qnorm: deep tails are only as good as pnorm's absolute error (p = 1e-6 off by ~2.5e-4; unused)",
       abs(qnorm(1e-6) - stats.norm.ppf(1e-6)) < 1e-3)


def solve_lin(A, b):
    """Port of solveLin: Gauss-Jordan with partial pivoting."""
    n_ = len(b)
    M = [list(r) + [b[i]] for i, r in enumerate(A)]
    for col in range(n_):
        p = col
        for r in range(col + 1, n_):
            if abs(M[r][col]) > abs(M[p][col]):
                p = r
        M[col], M[p] = M[p], M[col]
        for r in range(n_):
            if r != col:
                f = M[r][col] / M[col][col]
                for k in range(col, n_ + 1):
                    M[r][k] -= f * M[col][k]
    return [M[i][n_] / M[i][i] for i in range(n_)]


rs = np.random.default_rng(7)
A = rs.normal(size=(6, 6)); bb = rs.normal(size=6)
A[0, 0] = 1e-12                                       # forces a pivot swap
c.close("solveLin vs numpy (needs pivoting)", np.max(np.abs(np.array(solve_lin(A.tolist(), bb.tolist())) - np.linalg.solve(A, bb))), 0, 1e-9)
Xo = np.column_stack([np.ones(300), rs.normal(size=(300, 3))]); yo = Xo @ [1, 2, -1, 0.5] + rs.normal(size=300)
wo = rs.uniform(0.2, 3, 300)
Aw = (Xo.T * wo) @ Xo; bw = (Xo.T * wo) @ yo
c.close("olsFit (weighted normal equations via solveLin) vs numpy lstsq",
        np.max(np.abs(np.array(solve_lin(Aw.tolist(), bw.tolist())) - np.linalg.lstsq(Xo * np.sqrt(wo)[:, None], yo * np.sqrt(wo), rcond=None)[0])), 0, 1e-9)


def ref_logit(X, y):
    X = np.asarray(X, float); y = np.asarray(y, float)
    r = optimize.minimize(lambda b: np.sum(np.logaddexp(0, X @ b) - y * (X @ b)), np.zeros(X.shape[1]),
                          jac=lambda b: X.T @ (expit_v(X @ b) - y),
                          hess=lambda b: X.T @ (X * (expit_v(X @ b) * (1 - expit_v(X @ b)))[:, None]),
                          method="trust-exact", options={"gtol": 1e-12})
    return r.x


def expit_v(x):
    return 1 / (1 + np.exp(-x))


worst = 0.0
for gam in (0.0, 1.2, 2.0, 3.0):            # "When weights explode" widget: seed 7, n = 1000, gamma in [0, 3]
    rng = mulberry32(7); rows, Ts = [], []
    for i in range(1000):
        x1, x2 = randn(rng), randn(rng)
        Ts.append(1 if rng() < expit(gam * (0.7 * x1 + 0.9 * x2)) else 0)
        rows.append([1, x1, x2])
    worst = max(worst, np.max(np.abs(logit_fit(rows, Ts) - ref_logit(rows, Ts))))
c.true("logitFit (10 IRLS steps) reaches the MLE on the overlap widget's data, gamma 0..3", worst < 1e-6, f"worst {worst:.1e}")
rng = mulberry32(99); worst = 0.0
for r_ in range(15):                        # lab widget, worst corner: n = 200, gamma = 2.5
    rows, Ts = [], []
    for i in range(200):
        x1, x2 = randn(rng), randn(rng)
        t_ = 1 if rng() < expit(2.5 * (0.7 * x1 + 0.9 * x2)) else 0
        randn(rng)                           # the outcome draw, to keep the stream aligned
        rows.append([1, x1, x2]); Ts.append(t_)
    worst = max(worst, np.max(np.abs(logit_fit(rows, Ts) - ref_logit(rows, Ts))))
c.true("logitFit reaches the MLE on the lab widget's hardest setting (n = 200, gamma = 2.5)", worst < 1e-5, f"worst {worst:.1e}")

# =============================================================================================
print("\n-- Companion R scripts (skipped if Rscript is not on PATH)")
if shutil.which("Rscript"):
    out = subprocess.run(["Rscript", os.path.join(ROOT, "code", "inferencia_causal.R")], capture_output=True, text=True,
                         cwd=ROOT, timeout=120).stdout
    est = {m.group(1).strip(): float(m.group(2)) for m in re.finditer(r"^\s*(.+?)\s+(-?\d+\.\d+)\s*$", out, flags=re.M)}
    adj = ["MCO", "FWL", "g-computación", "IPW (HT)", "IPW (Hajek)", "AIPW", "Emparejamiento (ATT)",
           "Bayes g-comp (media post.)", "Bootstrap bayesiano IPW"]
    c.true("inferencia_causal.R: every adjusted estimator within 0.1 of the true ATE 2",
           all(abs(est.get(k, 99) - 2) < 0.1 for k in adj), str({k: est.get(k) for k in adj}))
    sesgo = float(re.search(r"Sesgo de selección.*?(-?\d+\.\d+)", out).group(1))
    c.close("inferencia_causal.R: naive = ATT (= 2) + selection bias", est["Diferencia ingenua"] - sesgo, 2.0, 0.002)
    lo_, hi_ = map(float, re.search(r"Bayes: IC creíble 95% = \[(-?[\d.]+), (-?[\d.]+)\]", out).groups())
    c.true("inferencia_causal.R: Bayesian credible interval covers 2", lo_ < 2 < hi_)
    lo_, hi_ = map(float, re.search(r"AIPW: IC 95% = \[(-?[\d.]+), (-?[\d.]+)\]", out).groups())
    c.true("inferencia_causal.R: AIPW interval covers 2", lo_ < 2 < hi_)
    out2 = subprocess.run(["Rscript", os.path.join(ROOT, "code", "kidney_stones.R")], capture_output=True, text=True,
                          cwd=ROOT, timeout=120).stdout
    c.true("kidney_stones.R: Bayesian line prints +5.1 pp, [-1.4, +11.8], P = 0.94",
           "+5.1 pp" in out2 and "[-1.4 pp, +11.8 pp]" in out2 and re.search(r"P\(ATE > 0 \| data\):\s+0.94", out2) is not None)
else:
    print("SKIP  Rscript not found")

print(f"\nruntime {time.time() - T0:.1f} s")
# Live widget, Adjust off: legend, fill and ariaLabel name the crude difference, not tau
_hist = DECK[DECK.find('Plot.rectY(byDraws'):DECK.find('Plot.rectY(byDraws') + 400]
c.true("Bayesian kidney stones, live: with Adjust off the legend says 'crude', not tau",
       'byAdj ? ["τ ≤ 0: B better", "τ > 0: A better"] : ["crude ≤ 0: B looks better", "crude > 0: A looks better"]' in DECK
       and '(byAdj ? "τ > 0: A better" : "crude > 0: A looks better")' in _hist
       and '${byAdj ? "the effect τ" : "the crude A − B difference, which is not τ,"}' in DECK)
c.done()
