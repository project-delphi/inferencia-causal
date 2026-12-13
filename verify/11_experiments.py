"""Regression suite for the three optional experiment-design slides of Section 2 (fragment "experiments"):
"Before you randomize: power, and buying precision", "Don't peek: checking every day inflates false positives"
and "When units interfere: SUTVA in networks and markets".

Run:  cd verify && python3 11_experiments.py            (Python 3.9, numpy, scipy; about 30 s)
Before the slides are integrated into index.en.qmd, point EXP_FRAGMENT at the fragment file.

A. Power slide: a port of poExPow reproduces the readout at the defaults and at the rho values the notes
   quote (and equals the browser cell's output, run under node); scipy re-derives power, n for 80 % and the
   MDE; a 20 000-trial simulation of a coin-flip kidney-stone trial (plain and Lin-adjusted) confirms the
   power formula and the 1 - rho^2 rule; the kidney-stone facts behind the defaults (B's rate 78 %, A's
   benefit 5.4 pp, rho ~ 0.24, a ~6 % variance cut) are recomputed from Charig's table. Readout branches mirrored.
B. Peeking slide: a bit-for-bit port of poExPeek (vectorized mulberry32, same Box-Muller pairing) reproduces the
   browser's false-positive counts; recursive numerical integration (Armitage-style) gives the exact rates; the
   Pocock and O'Brien-Fleming constants hard-coded in the cell give 5 % (integration and an independent
   200 000-walk Monte Carlo); the simulation agrees with the exact rates; every readout and note number.
C. Marketplace slide: a bit-for-bit port of poExMkt (deckjs.mulberry32) reproduces the browser's estimates; the
   exact expectations are re-derived another way (scipy hypergeometric means; a 400 000-market Monte Carlo);
   readout branches mirrored; the notes' numbers checked.
D. Real-world numbers: arithmetic against the sources' own tables (read in full, cited below).
The cells' JavaScript was also run under node over the whole range of every control (no non-finite values;
each update under 150 ms CPU: power < 5 ms, peeking precompute ~100 ms once, market <= 18 ms).
"""
import math
import os
import re
import sys
import time
import warnings

import numpy as np
from scipy.optimize import brentq
from scipy.signal import fftconvolve
from scipy.stats import binom, hypergeom, norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from deckjs import Checker, mulberry32, pnorm, qnorm  # noqa: E402

T0 = time.time()
ck = Checker("11 Experiments (Section 2, optional: power and CUPED, peeking, interference)")
T1, T2, T3 = "[Before you randomize]", "[Don't peek, live]", "[When units interfere, live]"
DECK = os.path.join(HERE, "..", "index.en.qmd")
FRAG = os.environ.get("EXP_FRAGMENT", "")
TITLE = "## Before you randomize: power, and buying precision"
with open(DECK, encoding="utf-8") as fh:
    src = fh.read()
if TITLE not in src and FRAG:
    with open(FRAG, encoding="utf-8") as fh:
        src = fh.read()                       # before integration: read the fragment itself
start = src.find(TITLE)
ck.true(f"{T1} slides found (deck, or EXP_FRAGMENT before integration)", start >= 0)
if start < 0:
    ck.done()
end = src.find("\n## When we cannot randomize", start)
block = src[start:end if end > 0 else len(src)]
parts = re.split(r"\n## ", block)
ck.true(f"{T1} the three slides are in order", len(parts) >= 3 and parts[1].startswith("Don't peek")
        and parts[2].startswith("When units interfere"))
flat = lambda s: re.sub(r"\s+", " ", s)                         # noqa: E731
s_pow, s_peek, s_mkt = (flat(p) for p in parts[:3])


def quoted(tag, s, where):
    """The deck prints the string s in the given slide (body, cell code or notes)."""
    ck.true(f"{tag} deck quotes '{s}'", s in where)


# =============================================================================================================
# A. Power and covariate adjustment
# =============================================================================================================
Z, ZB = 1.959964, 0.841621
quoted(T1, "z = 1.959964, zb = 0.841621", s_pow)
ck.close(f"{T1} z_0.975 in the cell", norm.ppf(0.975), Z, 1e-6)
ck.close(f"{T1} z_0.80 in the cell", norm.ppf(0.80), ZB, 1e-6)


def pow_cell(n, d_pp, p0, rho):
    """Port of the poExPow cell (deck pnorm)."""
    d, k = d_pp / 100, 1 - rho * rho

    def sd(m):
        p1 = min(0.999, p0 + m)
        return math.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / 2)

    sig = sd(d)

    def power(nn, f):
        se = sig * math.sqrt(2 * f / nn)
        return pnorm(d / se - Z) + pnorm(-d / se - Z)

    def need(f):
        return math.ceil((Z + ZB) ** 2 * 2 * sig * sig * f / (d * d))

    def mde(f):
        m = d
        for _ in range(60):
            m = (Z + ZB) * sd(m) * math.sqrt(2 * f / n)
        return m

    return dict(sig=sig, k=k, pw=power(n, 1), pwA=power(n, k), n80=need(1), n80A=need(k), mde=mde(1), mdeA=mde(k))


def pow_msgs(P, rho):
    """Mirror of the readout's two messages."""
    pw = ("under" if P["pw"] < 0.5 else "well" if P["pw"] >= 0.8 else "below80")
    rh = ("cuped" if rho >= 0.6 else "stone" if 0.15 <= rho <= 0.35 else "none" if rho < 0.15 else "saves")
    return pw, rh


# browser cell output at n = 350, delta = 5, p0 = 0.78 (node run of the fragment's cell): pw, pwA, n80, n80A, mde, mdeA
NODE_POW = {0.24: (0.3871278804643731, 0.4065148430081254, 982, 926, 0.08083731774268947, 0.07868311083873833),
            0.5: (0.3871278804643731, 0.4887219604967203, 982, 737, 0.08083731774268947, 0.07085539726630646),
            0.7: (0.3871278804643731, 0.6489272862391708, 982, 501, 0.08083731774268947, 0.059210122735543345),
            0.9: (0.3871278804643731, 0.9697867447518366, 982, 187, 0.08083731774268947, 0.03698951758893163)}
for rho, ref in NODE_POW.items():
    P = pow_cell(350, 5, 0.78, rho)
    got = (P["pw"], P["pwA"], P["n80"], P["n80A"], P["mde"], P["mdeA"])
    ck.true(f"{T1} port of poExPow = browser cell at rho = {rho}", all(abs(a - b) < 1e-9 for a, b in zip(got, ref)))

for s in ("value: 350", "value: 5,", "value: 0.78", "value: 0.24"):
    quoted(T1 + " defaults", s, s_pow)
P = pow_cell(350, 5, 0.78, 0.24)
ck.close(f"{T1} readout: power at the defaults, plain 39 %", round(100 * P["pw"]), 39, 0)
ck.close(f"{T1} readout: adjusted for stone size (rho 0.24) 41 %", round(100 * P["pwA"]), 41, 0)
ck.close(f"{T1} readout: n for 80 % power 982", P["n80"], 982, 0)
ck.close(f"{T1} readout: adjusted 926", P["n80A"], 926, 0)
ck.close(f"{T1} readout: MDE at n = 350, 8.1 pp", round(100 * P["mde"], 1), 8.1, 0)
ck.close(f"{T1} readout: adjusted MDE 7.9 pp", round(100 * P["mdeA"], 1), 7.9, 0)
ck.true(f"{T1} readout at the defaults: 'Underpowered' and the stone-size message", pow_msgs(P, 0.24) == ("under", "stone"))
ck.close(f"{T1} block: sigma = sqrt(p(1-p)) ~ 0.4 at the defaults", P["sig"], 0.40, 0.01)
ck.close(f"{T1} block: 2.8 = z_0.975 + z_0.80", norm.ppf(0.975) + norm.ppf(0.8), 2.8, 0.005)
ck.close(f"{T1} block: 'needs 0.84 more' (z_0.80)", round(norm.ppf(0.8), 2), 0.84, 0)
for s in ("power is only 39 %", "982 patients per arm", "80 % of the time is 8.1 pp", "39 % to 41 %",
          "982 to 926", "halves, to 501", "rho = 0.5 needs 0.75 n", "rho = 0.9 needs 0.19 n", "about 6 % (rho about 0.24)",
          "88 % for small stones and 72 % for large", "close to A's +5.4 pp", "B's success rate 78 %", "20 000-trial"):
    quoted(T1 + " notes", s, s_pow)
P5, P7, P9 = (pow_cell(350, 5, 0.78, r) for r in (0.5, 0.7, 0.9))
ck.close(f"{T1} notes: rho = 0.7 halves n for 80 % (982 -> 501)", P7["n80A"], 501, 0)
ck.close(f"{T1} notes: rho = 0.5 -> 0.75 n", 1 - 0.5 ** 2, 0.75, 0)
ck.close(f"{T1} notes: rho = 0.9 -> 0.19 n", round(1 - 0.9 ** 2, 2), 0.19, 0)
ck.true(f"{T1} readout at rho = 0.5 says 'saves 25 %'", pow_msgs(P5, 0.5)[1] == "saves" and round(100 * (1 - P5["k"])) == 25)
ck.true(f"{T1} readout at rho >= 0.6: CUPED message; at 0.9 adjusted power >= 80 %",
        pow_msgs(P7, 0.7)[1] == "cuped" and P9["pwA"] >= 0.8)
# grid over every control: finite, monotone, and the plot's dots inside its log axis [10, 1e5]
ok, inside = True, True
for n in (20, 100, 350, 1000, 5000, 20000):
    for dpp in (1, 2.5, 5, 7.5, 10):
        for p0 in (0.1, 0.3, 0.5, 0.78, 0.9):
            for rho in (0, 0.24, 0.5, 0.9):
                Q_ = pow_cell(n, dpp, p0, rho)
                ok &= all(math.isfinite(v) for v in Q_.values()) and Q_["pwA"] >= Q_["pw"] - 1e-12 and Q_["n80A"] <= Q_["n80"]
                inside &= 10 <= Q_["n80A"] and Q_["n80"] <= 1e5
ck.true(f"{T1} every control setting: finite; adjustment never lowers power or raises n", ok)
ck.true(f"{T1} every control setting: n-for-80 % dots fall inside the plot's axis (10 to 100,000)", inside)

# independent: scipy normal cdf (the deck's pnorm is Abramowitz-Stegun), closed-form n, root-found MDE
p0, p1 = 0.78, 0.83
se = math.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / 350)
za = norm.ppf(0.975)
ck.close(f"{T1} scipy: power at the defaults", norm.cdf(0.05 / se - za) + norm.cdf(-0.05 / se - za), P["pw"], 1e-6)
ck.close(f"{T1} scipy: n for 80 % power", math.ceil((za + norm.ppf(0.8)) ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / 0.05 ** 2), 982, 0)
fm = lambda m: norm.cdf(m / math.sqrt((p0 * (1 - p0) + (p0 + m) * (1 - p0 - m)) / 350) - za) - 0.8   # noqa: E731
ck.close(f"{T1} scipy: MDE = effect found 80 % of the time (root-found, pp)", 100 * brentq(fm, 0.01, 0.2), 100 * P["mde"], 0.05)

# kidney-stone facts (Charig 1986: A = open surgery, B = PCNL; small stones A 81/87, B 234/270; large A 192/263, B 55/80)
nS, nL = 87 + 270, 263 + 80
ck.close(f"{T1} notes: success with small stones 88 %", round(100 * (81 + 234) / nS), 88, 0)
ck.close(f"{T1} notes: success with large stones 72 %", round(100 * (192 + 55) / nL), 72, 0)
w = np.array([nS, nL]) / 700
pA = np.array([81 / 87, 192 / 263])
pB = np.array([234 / 270, 55 / 80])
doA, doB = w @ pA, w @ pB
ck.close(f"{T1} default: B's success rate if everyone got it, do(B) = 78 %", round(100 * doB), 78, 0)
ck.close(f"{T1} default delta = 5 pp is close to A's adjusted benefit +5.4 pp", round(100 * (doA - doB), 1), 5.4, 0)
v_plain = doA * (1 - doA) + doB * (1 - doB)
v_adj = w @ (pA * (1 - pA) + pB * (1 - pB))
cut = 1 - v_adj / v_plain
ck.close(f"{T1} readout/notes: adjusting for stone size cuts the variance ~6 %", round(100 * cut), 6, 0)
ck.close(f"{T1} default rho = 0.24 is stone size's equivalent rho", math.sqrt(cut), 0.24, 0.005)

# 20 000 simulated coin-flip trials of these patients, 350 per arm: difference in means vs Lin's estimator
rng = np.random.default_rng(20131)
R, n = 20000, 350
ns1, ns0 = rng.binomial(n, w[0], R), rng.binomial(n, w[0], R)              # small stones in each arm
y1s, y1l = rng.binomial(ns1, pA[0]), rng.binomial(n - ns1, pA[1])
y0s, y0l = rng.binomial(ns0, pB[0]), rng.binomial(n - ns0, pB[1])
m1, m0 = (y1s + y1l) / n, (y0s + y0l) / n
tau = m1 - m0
rej_plain = np.mean(np.abs(tau / np.sqrt(m1 * (1 - m1) / (n - 1) + m0 * (1 - m0) / (n - 1))) >= Z)
# Lin with one binary covariate is saturated: stratum differences weighted by the pooled stratum shares;
# its HC2 variance is the post-stratified one, sum of w^2 (s1^2/n1 + s0^2/n0)
ws = (ns1 + ns0) / (2 * n)
cells = [(y1s, ns1, y0s, ns0, ws), (y1l, n - ns1, y0l, n - ns0, 1 - ws)]
tau_lin = sum(wx * (a / na - b / nb) for a, na, b, nb, wx in cells)
v_lin = sum(wx ** 2 * ((a / na) * (1 - a / na) / (na - 1) + (b / nb) * (1 - b / nb) / (nb - 1)) for a, na, b, nb, wx in cells)
rej_lin = np.mean(np.abs(tau_lin / np.sqrt(v_lin)) >= Z)
d_true = doA - doB
mc = math.sqrt(0.25 / R)
ck.close(f"{T1} simulation: plain power = formula", rej_plain, norm.cdf(d_true / math.sqrt(v_plain / n) - Z), 4 * mc)
ck.close(f"{T1} simulation: Lin-adjusted power = formula with variance x (1 - rho^2)", rej_lin,
         norm.cdf(d_true / math.sqrt(v_plain * (1 - cut) / n) - Z), 4 * mc)
ck.close(f"{T1} simulation: Var(Lin) / Var(difference in means) = 1 - rho^2", np.var(tau_lin) / np.var(tau), 1 - cut, 0.02)
ck.close(f"{T1} simulation: both unbiased (mean of Lin estimate = 5.4 pp)", 100 * tau_lin.mean(), 100 * d_true, 0.05)
# CUPED (Deng, Xu, Kohavi & Walker 2013, WSDM: 123-132, read in full): "can reduce variance by about 50%,
# effectively achieving the same statistical power with only half of the users, or half the duration";
# Var(cv) = Var(plain)(1 - rho^2) (their eq. 4); queries/user with a 2-week pre-period: ~50 %; revenue/user < 5 %.
quoted(T1, "can reduce variance by about 50%, effectively achieving the same statistical power with only half of the users", s_pow)
ck.close(f"{T1} a 50 % variance cut means rho ~ 0.7 (the CUPED message starts at 0.6)", math.sqrt(0.5), 0.71, 0.005)
quoted(T1 + " notes", "under 5 %", s_pow)

# =============================================================================================================
# B. Peeking
# =============================================================================================================
M32 = np.uint64(0xFFFFFFFF)


def mulberry32_vec(seed, count):
    """The deck's mulberry32 stream, vectorized: its state is a counter, so draw j depends on seed + j only."""
    j = np.arange(1, count + 1, dtype=np.uint64)
    a = (np.uint64(seed) + j * np.uint64(0x6D2B79F5)) & M32
    t = ((a ^ (a >> np.uint64(15))) * (np.uint64(1) | a)) & M32
    t = ((t + (((t ^ (t >> np.uint64(7))) * (np.uint64(61) | t)) & M32)) & M32) ^ t
    return ((t ^ (t >> np.uint64(14))) & M32).astype(np.float64) / 4294967296.0


ref = mulberry32(1969)
ck.true(f"{T2} vectorized mulberry32 = deckjs.mulberry32 (first 20 000 draws)",
        np.array_equal(mulberry32_vec(1969, 20000), np.array([ref() for _ in range(20000)])))

quoted(T2, "const N = 300, M = 4000, KMAX = 50, SHOW = 40, rng = mulberry32(1969)", s_peek)
POC = [float(v) for v in re.search(r"const POC = \[([^\]]*)\]", s_peek).group(1).split(",")]
OBF = [float(v) for v in re.search(r"const OBF = \[([^\]]*)\]", s_peek).group(1).split(",")]
ck.true(f"{T2} cell holds 50 Pocock and 50 O'Brien-Fleming constants", len(POC) == 50 and len(OBF) == 50)
N, MT, KMAX = 300, 4000, 50


def looks(K):
    return [int(math.floor(k * N / K + 0.5)) for k in range(1, K + 1)]   # JS Math.round


U = mulberry32_vec(1969, MT * N)
u, v = U[0::2], U[1::2]
ck.true(f"{T2} no zero uniform in the Box-Muller stream (so the pairing never shifts)", bool(np.all(u > 0)))
r_, th = np.sqrt(-2 * np.log(u)), 2 * np.pi * v
g = np.empty(MT * N)
g[0::2], g[1::2] = r_ * np.cos(th), r_ * np.sin(th)                        # cos first, then the spare sin
S = np.hstack([np.zeros((MT, 1)), np.cumsum(g.reshape(MT, N), axis=1)])
Zs = np.abs(S) / np.sqrt(np.maximum(np.arange(N + 1), 1))
bonf = [None] + [qnorm(1 - 0.025 / K) for K in range(1, KMAX + 1)]
hits = np.zeros((4, KMAX + 1), int)
for K in range(1, KMAX + 1):
    lk = looks(K)
    zmax, smax = Zs[:, lk].max(axis=1), np.abs(S[:, lk]).max(axis=1)
    hits[0, K] = np.sum(zmax >= 1.96)
    hits[1, K] = np.sum(zmax >= bonf[K])
    hits[2, K] = np.sum(zmax >= POC[K - 1])
    hits[3, K] = np.sum(smax >= OBF[K - 1] * math.sqrt(N))
# the browser cell's counts (node run of poExPeek), [5 % every look, Bonferroni, Pocock, O'Brien-Fleming]
NODE_HITS = {1: [212, 212, 212, 212], 2: [341, 172, 209, 214], 5: [587, 125, 195, 210], 10: [771, 102, 196, 200],
             20: [985, 77, 190, 202], 50: [1266, 53, 185, 205]}
ck.true(f"{T2} port of poExPeek = browser cell (counts at 1, 2, 5, 10, 20, 50 looks, all 4 rules)",
        all(list(hits[:, K]) == c for K, c in NODE_HITS.items()), str({K: list(hits[:, K]) for K in NODE_HITS}))
NODE_STOPS = {1: 1, 2: 2, 5: 2, 10: 4, 20: 8, 50: 10}
stops = {K: int(np.sum(Zs[:40, looks(K)].max(axis=1) >= 1.96)) for K in NODE_STOPS}
ck.true(f"{T2} readout 'x of the 40 tests drawn stopped' = browser", stops == NODE_STOPS, str(stops))
ck.true(f"{T2} the 40 drawn paths stay inside the plot's z axis [-5, 5] at every look",
        float(np.max(Zs[:40, 1:])) < 5, f"max |z| = {np.max(Zs[:40, 1:]):.2f}")
ck.true(f"{T2} false-positive plot: every rate inside its axis [0, 35 %]", hits.max() / MT < 0.35)


def cross_prob(t, bW, drift=0.0, h=0.003, L=8.0):
    """P(|W(t_k)| >= bW[k] for some look k), W Brownian motion with the given drift (recursive numerical
    integration; the grid cell holding the boundary is weighted by its inside fraction, error O(h^2))."""
    x = np.arange(-L, L + h / 2, h)
    prev, f = 0.0, None
    for k, tk in enumerate(t):
        dt = tk - prev
        sd = math.sqrt(dt)
        if f is None:
            f = norm.pdf(x, loc=drift * dt, scale=sd)
        else:
            m = int(math.ceil((8 * sd + abs(drift) * dt) / h))
            f = fftconvolve(f, norm.pdf(np.arange(-m, m + 1) * h, loc=drift * dt, scale=sd) * h, mode="same")
        f = f * np.clip((bW[k] - np.abs(x)) / h + 0.5, 0.0, 1.0)
        prev = tk
    return 1 - f.sum() * h


def exact(K, rule, equal=False, drift=0.0):
    """Exact crossing probability for rule 0..3 on the slide's look schedule (or equally spaced looks)."""
    t = np.arange(1, K + 1) / K if equal else np.array(looks(K)) / N
    if rule == 3:
        return cross_prob(t, np.full(K, OBF[K - 1]), drift)   # |z| >= C sqrt(N/n)  <=>  |W(t)| >= C
    c = [1.96, bonf[K], POC[K - 1]][rule]
    return cross_prob(t, c * np.sqrt(t), drift)


ck.close(f"{T2} integration accuracy: one look gives 5 %", exact(1, 0, True), 0.05, 2e-5)
for K, want in [(2, 8.3), (5, 14.2), (10, 19.3), (20, 24.8), (50, 32.0)]:
    ck.close(f"{T2} notes: exact rate with {K} looks at 5 % = {want} %", round(100 * exact(K, 0, True), 1), want, 0)
quoted(T2 + " notes", "5 % with one look, 8.3 % with 2, 14.2 % with 5, 19.3 % with 10, 24.8 % with 20, 32.0 % with 50", s_peek)
ck.true(f"{T2} exact rate rises with every extra look (1 to 50)",
        all(exact(K + 1, 0, True) > exact(K, 0, True) for K in range(1, 50, 7)))
ck.close(f"{T2} notes: Bonferroni at 20 looks, exact 1.9 %", round(100 * exact(20, 1, True), 1), 1.9, 0)
quoted(T2 + " notes", "1.9 % at 20 looks, exact calculation", s_peek)
ck.true(f"{T2} readout 'safe': Bonferroni stays at or below 5 % for every number of looks",
        all(exact(K, 1) <= 0.05 + 1e-6 for K in range(1, KMAX + 1)))
dev_p = max(abs(exact(K, 2, True) - 0.05) for K in range(2, KMAX + 1))
dev_o = max(abs(exact(K, 3, True) - 0.05) for K in range(2, KMAX + 1))
ck.close(f"{T2} Pocock constants give exactly 5 % (max error over 2..50 equally spaced looks)", dev_p, 0, 2e-5)
ck.close(f"{T2} O'Brien-Fleming constants give exactly 5 % (max error over 2..50 looks)", dev_o, 0, 2e-5)
dev_s = max(abs(exact(K, r) - 0.05) for K in range(2, KMAX + 1) for r in (2, 3))
ck.close(f"{T2} on the slide's rounded schedule (looks after round(300k/K) users) still 5 % (max error)", dev_s, 0, 1e-3)
mrng = np.random.default_rng(1977)
se_mc = math.sqrt(0.05 * 0.95 / 200000)
for K in (2, 5, 10, 20, 50):
    W = np.cumsum(mrng.standard_normal((200000, K)), axis=1)
    zk = np.abs(W) / np.sqrt(np.arange(1, K + 1))
    ck.close(f"{T2} 200 000-walk Monte Carlo: Pocock, {K} looks = 5 %", np.mean(zk.max(axis=1) >= POC[K - 1]), 0.05, 4 * se_mc)
    ck.close(f"{T2} 200 000-walk Monte Carlo: O'Brien-Fleming, {K} looks = 5 %",
             np.mean(np.abs(W).max(axis=1) >= OBF[K - 1] * math.sqrt(K)), 0.05, 4 * se_mc)
    if K == 20:
        ck.close(f"{T2} 200 000-walk Monte Carlo: naive, 20 looks = exact", np.mean(zk.max(axis=1) >= 1.96),
                 exact(20, 0, True), 4 * math.sqrt(0.25 * 0.75 / 200000))
zdev = 0.0
for K in (1, 2, 3, 5, 7, 10, 13, 20, 30, 50):
    for r in range(4):
        e = exact(K, r)
        zdev = max(zdev, abs(hits[r, K] / MT - e) / math.sqrt(e * (1 - e) / MT))
ck.true(f"{T2} simulated rates within 4 Monte Carlo SE of exact (10 look counts x 4 rules)", zdev < 4, f"max |z| = {zdev:.2f}")
pct = lambda h: f"{100 * h / MT:.1f} %"                                  # noqa: E731  (JS toFixed(1) on the same double)
sim = ", ".join(pct(hits[0, K]) for K in (1, 5, 10, 20)) + " and " + pct(hits[0, 50])
quoted(T2 + " notes", f"The simulation shows {sim} for 1, 5, 10, 20 and 50 looks", s_peek)
ck.close(f"{T2} notes: Monte Carlo SE at 5 % is 0.34 pp", round(100 * math.sqrt(0.05 * 0.95 / MT), 2), 0.34, 0)
ck.close(f"{T2} notes: Monte Carlo SE at 25 % is 0.7 pp", round(100 * math.sqrt(0.25 * 0.75 / MT), 1), 0.7, 0)
quoted(T2 + " notes", "Monte Carlo standard error 0.34 pp at 5 %, 0.7 pp at 25 %", s_peek)
ck.true(f"{T2} readout with 1 look: 'about 5 %' (simulated 5.3 %)", abs(hits[0, 1] / MT - 0.05) < 0.01)
# readout and notes numbers for the boundaries
ck.close(f"{T2} readout: Bonferroni line for 20 looks |z| >= 3.02", round(bonf[20], 2), 3.02, 0)
ck.close(f"{T2} readout/notes: Pocock line for 20 looks 2.67", round(POC[19], 2), 2.67, 0)
ck.close(f"{T2} notes: Pocock's nominal p at each of 20 looks ~ 0.0075", round(2 * (1 - norm.cdf(POC[19])), 4), 0.0075, 0)
quoted(T2 + " notes", "|z| at least 2.67 for 20 looks, a nominal p of about 0.0075", s_peek)
ck.close(f"{T2} readout: O'Brien-Fleming, 20 looks: first look |z| >= 9.5", round(OBF[19] * math.sqrt(N / looks(20)[0]), 1), 9.5, 0)
ck.close(f"{T2} readout/notes: O'Brien-Fleming, last of 20 looks 2.13", round(OBF[19], 2), 2.13, 0)
quoted(T2 + " notes", "2.13 at the last of 20 looks", s_peek)
for K, p_, o_ in [(2, 2.178, 1.977), (5, 2.413, 2.040), (10, 2.555, 2.087)]:
    ck.close(f"{T2} notes: Pocock constant, {K} looks = {p_}", round(POC[K - 1], 3), p_, 0)
    ck.close(f"{T2} notes: O'Brien-Fleming constant, {K} looks = {o_}", round(OBF[K - 1], 3), o_, 0)
quoted(T2 + " notes", "Pocock: 2.178 for 2 looks, 2.413 for 5, 2.555 for 10; O'Brien–Fleming: 1.977, 2.040, 2.087", s_peek)
# "5 % overall, and little power lost": a real effect that a single final test finds 80 % of the time
theta = norm.ppf(0.975) + norm.ppf(0.8)
pw_fix, pw_obf, pw_poc = exact(1, 0, True, theta), exact(20, 3, True, theta), exact(20, 2, True, theta)
ck.close(f"{T2} power check: drift for 80 % with one look", pw_fix, 0.80, 0.001)
ck.true(f"{T2} readout 'little power lost' / notes: with 20 looks O'Brien-Fleming keeps 78 % power, Pocock 66 %",
        (round(100 * pw_obf), round(100 * pw_poc)) == (78, 66), f"OBF {pw_obf:.3f}, Pocock {pw_poc:.3f}, single look {pw_fix:.3f}")
quoted(T2 + " notes", "still found 78 % of the time; with Pocock's line, 66 %", s_peek)

# =============================================================================================================
# C. Marketplace interference
# =============================================================================================================
quoted(T3, "const B = 100, M = 20, R = 100, Q = [0.25, 0.35], LIFT = 0.15, L = poExRooms, rng = mulberry32(2014)", s_mkt)
B_, MK, RR, Q, LIFT = 100, 20, 100, (0.25, 0.35), 0.15


def mkt_sim(L):
    """Port of poExMkt's simulation: same mulberry32 stream, same order of draws."""
    rng = mulberry32(2014)
    want = [0] * B_

    def market(nT):
        q0 = Q[1 if rng() < 0.5 else 0]
        q1 = q0 + LIFT
        D = 0
        for i in range(B_):
            if rng() < (q1 if i < nT else q0):
                want[D] = 1 if i < nT else 0
                D += 1
        if D > L:
            for j in range(L):
                r = j + int(math.floor(rng() * (D - j)))
                want[j], want[r] = want[r], want[j]
        k = min(D, L)
        bt = sum(want[:k])
        return bt, k - bt

    ab, cl = [], []
    for _ in range(RR):
        t = c = 0
        for _m in range(MK):
            a, b = market(B_ // 2)
            t += a
            c += b
        ab.append(100 * (t - c) / (MK * B_ / 2))
        t = c = 0
        for m in range(MK):
            a, b = market(B_ if m < MK // 2 else 0)
            if m < MK // 2:
                t += a
            else:
                c += b
        cl.append(100 * (t - c) / (MK / 2 * B_))
    return np.array(ab), np.array(cl)


def mkt_exact(L):
    """Another route to the expectations: scipy binomial pmfs and hypergeometric means (which of the a + b buyers
    who want a room get the L rooms), averaged over busy and quiet markets."""
    d = np.arange(B_ + 1)
    a, b = np.meshgrid(np.arange(B_ // 2 + 1), np.arange(B_ // 2 + 1), indexing="ij")
    tot = a + b
    none = alln = tr = co = 0.0
    for q0 in Q:
        q1 = q0 + LIFT
        none += 0.5 * np.sum(binom.pmf(d, B_, q0) * np.minimum(d, L)) / B_
        alln += 0.5 * np.sum(binom.pmf(d, B_, q1) * np.minimum(d, L)) / B_
        p = binom.pmf(a, B_ // 2, q1) * binom.pmf(b, B_ // 2, q0)
        full = tot > L
        with np.errstate(all="ignore"), warnings.catch_warnings():   # scipy also computes unused higher moments
            warnings.simplefilter("ignore")
            et = np.where(full, hypergeom.mean(np.maximum(tot, 1), a, np.minimum(L, np.maximum(tot, 1))), a)
        ec = np.where(full, L - et, b)
        tr += 0.5 * np.sum(p * et) / (B_ / 2)
        co += 0.5 * np.sum(p * ec) / (B_ / 2)
    return dict(gte=100 * (alln - none), direct=100 * (tr - co), spill=100 * (co - none))


# browser cell output (node run of poExMkt): gte, direct, spill, mean and SD of the buyer- and market-level estimates
NODE_MKT = {20: (0.1212, 8.2225, -3.9916, 8.165, 1.9241, 0.141, 0.2323),
            30: (2.7975, 12.1172, -3.6692, 12.336, 2.0424, 2.829, 1.1967),
            40: (9.1903, 14.4172, -1.2976, 14.459, 2.2577, 9.61, 2.2638),
            50: (13.9863, 14.9808, -0.0567, 15.434, 2.3429, 14.227, 2.9268),
            55: (14.7929, 14.9989, -0.0037, 15.02, 2.1292, 15.037, 3.2242),
            60: (14.9795, 15.0, -0.0001, 15.34, 2.1091, 15.0, 2.9136),
            70: (15.0, 15.0, 0.0, 14.75, 1.9939, 15.028, 2.8599)}
res = {}
for L, nd in NODE_MKT.items():
    ab, cl = mkt_sim(L)
    E = mkt_exact(L)
    res[L] = dict(ab=ab, cl=cl, **E)
    got = (E["gte"], E["direct"], E["spill"], ab.mean(), ab.std(ddof=1), cl.mean(), cl.std(ddof=1))
    ck.true(f"{T3} port + exact expectations = browser cell, {L} rooms", all(abs(x - y) < 6e-5 for x, y in zip(got, nd)),
            " ".join(f"{x:.4f}" for x in got))

# independent Monte Carlo at 30 rooms: 400 000 simulated markets per quantity (numpy)
mrng = np.random.default_rng(42)
nm, L = 400000, 30
q0 = np.where(mrng.random(nm) < 0.5, 0.35, 0.25)
gte_mc = 100 * (np.minimum(mrng.binomial(B_, q0 + LIFT), L).mean() - np.minimum(mrng.binomial(B_, q0), L).mean()) / B_
q0 = np.where(mrng.random(nm) < 0.5, 0.35, 0.25)
D1, D0 = mrng.binomial(50, q0 + LIFT), mrng.binomial(50, q0)
k = np.minimum(D1 + D0, L)
bt = mrng.hypergeometric(D1, D0, k)
ck.close(f"{T3} 400 000-market Monte Carlo: global effect at 30 rooms", gte_mc, res[30]["gte"], 0.06)
ck.close(f"{T3} 400 000-market Monte Carlo: direct effect at 30 rooms", 100 * (bt.mean() - (k - bt).mean()) / 50, res[30]["direct"], 0.12)
ck.close(f"{T3} 400 000-market Monte Carlo: spillover at 30 rooms",
         100 * ((k - bt).mean() / 50 - np.minimum(mrng.binomial(B_, q0), L).mean() / B_), res[30]["spill"], 0.12)


def mkt_msg(r):
    """Mirror of the readout's message."""
    bias = r["direct"] - r["gte"]
    return "warn" if bias > 2 else "mild" if bias > 0.3 else "ok"


fmt = lambda v: "0.0 pp" if abs(v) < 0.05 else ("+" if v > 0 else "−") + f"{abs(v):.1f} pp"   # noqa: E731
r30 = res[30]
quoted(T3, "value: 30", s_mkt)
quoted(T3 + " Predict first", "30 rooms per 100 buyers; a discount adds 15 points", s_mkt)
ck.true(f"{T3} readout at 30 rooms: global +2.8, buyers +12.3 (SD 2.0), markets +2.8 (SD 1.2), spillover -3.7",
        (fmt(r30["gte"]), fmt(r30["ab"].mean()), f"{r30['ab'].std(ddof=1):.1f}", fmt(r30["cl"].mean()),
         f"{r30['cl'].std(ddof=1):.1f}", fmt(r30["spill"])) == ("+2.8 pp", "+12.3 pp", "2.0", "+2.8 pp", "1.2", "−3.7 pp"))
ck.true(f"{T3} readout at 30 rooms: the 'direct effect, not what a rollout adds' warning", mkt_msg(r30) == "warn")
for s in ("global effect is +2.8 pp", "direct effect, +12.1 pp", "lose 3.7 pp", "centred on +2.8 pp",
          "global +9.2, direct +14.4", "agree at +15 pp", "SD about 2.9 pp against 2.0 pp", "From about 55 rooms up"):
    quoted(T3 + " notes", s, s_mkt)
ck.close(f"{T3} notes: direct effect at 30 rooms +12.1 pp", round(r30["direct"], 1), 12.1, 0)
ck.true(f"{T3} notes: direct effect more than four times the global effect", r30["direct"] / r30["gte"] > 4)
ck.true(f"{T3} notes: 'tightly clustered around the wrong value': every buyer-level estimate exceeds every market-level one",
        r30["ab"].min() > r30["cl"].max())
ck.true(f"{T3} notes: 40 rooms, global +9.2 and direct +14.4",
        (round(res[40]["gte"], 1), round(res[40]["direct"], 1)) == (9.2, 14.4))
ck.true(f"{T3} readout: warning at 20-40 rooms, the milder 'overstates by about x pp' at 50, agreement from 55",
        [mkt_msg(res[L]) for L in (20, 30, 40, 50, 55, 60, 70)] == ["warn"] * 3 + ["mild"] + ["ok"] * 3)
ck.true(f"{T3} 'both designs agree' from 55 rooms: both average within 0.5 pp of +15 pp",
        all(abs(res[L][x].mean() - 15) < 0.5 for L in (55, 60, 70) for x in ("ab", "cl")))
ck.true(f"{T3} notes: with rooms to spare the market-level spread is about 2.9 pp against 2.0 pp (the noisier design)",
        all(2.8 <= res[L]["cl"].std(ddof=1) <= 3.3 and 1.9 <= res[L]["ab"].std(ddof=1) <= 2.2
            and res[L]["cl"].std(ddof=1) > res[L]["ab"].std(ddof=1) for L in (55, 60, 70)))
ck.true(f"{T3} notes: at tight supply the market-level spread is the smaller one (20 and 30 rooms)",
        all(res[L]["cl"].std(ddof=1) < res[L]["ab"].std(ddof=1) for L in (20, 30)))
ck.true(f"{T3} market-level average = global effect, buyer-level average = direct effect (every L, within 3 SE)",
        all(abs(res[L]["cl"].mean() - res[L]["gte"]) < 3 * res[L]["cl"].std(ddof=1) / 10
            and abs(res[L]["ab"].mean() - res[L]["direct"]) < 3 * res[L]["ab"].std(ddof=1) / 10 for L in res))
ck.true(f"{T3} plot axis [-2, 25] holds every simulated estimate",
        all(-2 < x.min() and x.max() < 25 for L in res for x in (res[L]["ab"], res[L]["cl"])))

# =============================================================================================================
# D. Real-world numbers
# =============================================================================================================
# Blake & Coey (2014), ACM EC '14: 567-582 (author copy, read in full). "Bid Item Ending Soon" emails, 4 weeks in
# July-August 2013, 4.9 million US users. Table III: test minus control revenue 0.74 % (SE 0.29). Table IV:
# auction-level coefficient 0.127 (not significant) per test bidder; 2.79 test-or-control bidders per auction, so the
# auction-level effect is at most 2.79 x 0.127 ~ 0.35 %, an overstatement "by a factor of over two". Control users in
# auctions with test users: -1.331 %.
# Table I (stylized second-price auction): no email, A bids 99, B 100, B wins at 99; email to A only, A bids 101 and
# wins at 100. Test-minus-control revenue 100 - 0; true effect on total revenue 100 - 99 = 1.
second_price = lambda bids: (max(bids, key=bids.get), sorted(bids.values())[-2])   # noqa: E731
w0, p0_ = second_price({"A": 99, "B": 100})
w1, p1_ = second_price({"A": 101, "B": 100})
ck.true(f"{T3} notes: two-bidder example: B wins at 99; with the email A wins at 100; test - control = 100, total +1",
        (w0, p0_, w1, p1_) == ("B", 99, "A", 100) and (p1_ - 0, p1_ - p0_) == (100, 1))
quoted(T3 + " notes", "B bids 100 and A 99, so B wins at 99; if the email makes A bid 101, A wins at 100", s_mkt)
ck.close(f"{T3} eBay: 1.40 + 1.39 = 2.79 test and control bidders per auction", 1.40 + 1.39, 2.79, 1e-9)
ck.close(f"{T3} eBay: auction-level effect 2.79 x 0.127 = 0.35 %", round(2.79 * 0.127, 2), 0.35, 0)
ck.true(f"{T3} eBay: the user-level 0.74 % is over twice the auction-level 0.35 %", 0.74 / (2.79 * 0.127) > 2)
for s in ("+0.74 %", "+0.35 %", "0.74 % above control (SE 0.29)", "2.79 × 0.127 ≈ 0.35 %", "about 1.3 % less",
          "4.9 million"):
    quoted(T3, s, s_mkt)
# Holtz, Lobel, Lobel, Liskovich & Aral (2025), Management Science 71(1): 390-406 (read in full). March 2019 pricing
# meta-experiment: listing-level (Bernoulli) randomization -0.345 bookings per listing, cluster randomization -0.277;
# "at least 20%" of the naive estimate is interference bias (19.76 % from the unrounded estimates).
ck.close(f"{T3} Airbnb: (0.345 - 0.277) / 0.345 ~ 20 % of the naive estimate", 100 * (0.345 - 0.277) / 0.345, 19.76, 0.1)
for s in ("−0.345 bookings per listing", "−0.277", "~20 % of the naive estimate", "19.76 %", "at least 20%"):
    quoted(T3, s, s_mkt)
# Hudgens & Halloran (2008), JASA 103(482): 832-842 (PMC2600548, read), Table 1 (from Ali et al. 2005, Lancet 366:
# 44-49): placebo recipients, bari coverage < 28 %: 20 cases among 2,852 = 7.01 per 1,000; > 50 %: 9 among 6,082,
# printed as 1.47 per 1,000 (9/6,082 = 1.4798, truncated). Sec. 5.2: "baris were not randomly assigned to particular
# levels of vaccine coverage in the actual trial" (hence "observational" in the notes).
ck.close(f"{T3} cholera: placebo, coverage < 28 %: 7.01 per 1,000", 1000 * 20 / 2852, 7.01, 0.005)
ck.close(f"{T3} cholera: placebo, coverage > 50 %: 1.47 per 1,000 (as printed: 9/6,082 truncated)", math.floor(1e5 * 9 / 6082) / 100, 1.47, 1e-9)
quoted(T3 + " notes", "coverage was not randomized there, so this spillover estimate is observational", s_mkt)
quoted(T3 + " notes", "1.47 cases per 1,000, against 7.01", s_mkt)

print(f"({time.time() - T0:.0f} s)")
ck.done()
