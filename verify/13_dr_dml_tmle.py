#!/usr/bin/env python3
"""Regression suite for the doubly robust / double ML / TMLE additions to Section 4 (fragment "dr-ml").

Slides covered: "Why AIPW forgives: the bias is a product of two errors", "Orthogonality and cross-fitting, live",
"TMLE: target the outcome model, then plug in", "TMLE on the kidney stones, live" and "In code: double ML and TMLE".

What is checked, and against what independent truth:

* Why AIPW forgives (OJS esDrPop, esDrCtl): the deck's grid computation is ported line by line and compared with
  scipy quadrature of each estimator's definition (regression, Hajek IPW, AIPW computed from the estimator, not from
  the product formula) and with a 4-million-unit Monte Carlo. Zero bias on both axes, corners at 100 %, every
  percentage in the readout and notes (formatted as the browser's toFixed does), the halving ratios, the
  Cauchy-Schwarz bound of the notes, and a mirror of the readout's branching on the whole slider grid.
* Orthogonality and cross-fitting, live (esDrDataF, esDrResF): a loop port of the browser code reproduces the
  browser's estimates (run under node) to 1e-9; a vectorized port (numpy mulberry32 stream, searchsorted kNN) equals
  the loop port and is used for 20 "New 100 datasets" seeds x 10 values of k. Checked: every number of the notes,
  each readout message in every state where it shows, the attenuation formula (1 - 1/k)/(1 - 1/25), the naive
  estimator = fixed point of real backfitting, the cancellation when both learners share k, the cross-fitted naive
  estimator, Monte Carlo error, and that no estimate is clipped by the plot.
* TMLE (esDrTm, esDrEps): H, epsilon-hat by IRLS on the 700 patients and by root-finding, the updated cells,
  +5.37 pp = standardization, plug-in + correction = +5.37 for every epsilon, the saturated model's epsilon-hat = 0,
  every number of the notes, the two-epsilon version against the R package tmle's output (run separately), the
  influence-function and AIPW standard errors, the readout's direction messages, and the "past 100 %" claim.
* In code: the API calls on the slide are present as run (DoubleML 1.0.3 in R, doubleml 0.11.5 in Python,
  tmle 2.1.1); their outputs are recorded below, not re-run (they need R and doubleml).

Before the slides are integrated into index.en.qmd, point DR_ML_FRAGMENT at the fragment file.
Run: cd verify && python3 13_dr_dml_tmle.py      (Python 3.9, numpy, scipy; about 20 s)
"""
import math
import os
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from scipy import integrate, optimize, stats
from scipy.special import expit, logit

from deckjs import Checker, mulberry32, randn

HERE = os.path.dirname(os.path.abspath(__file__))
DECK = os.path.join(HERE, "..", "index.en.qmd")
FRAG = os.environ.get("DR_ML_FRAGMENT", "")
c = Checker("13 Double robustness, double ML and TMLE (Section 4)")
S1 = "Why AIPW forgives"
S2 = "Orthogonality and cross-fitting, live"
S3 = "TMLE: target the outcome model, then plug in"
S4 = "TMLE on the kidney stones, live"
S5 = "In code: double ML and TMLE"

with open(DECK, encoding="utf-8") as fh:
    src = fh.read()
if "esDrPop" not in src and FRAG and os.path.exists(FRAG):
    with open(FRAG, encoding="utf-8") as fh:
        src = fh.read()                       # before integration: read the fragment itself
HAVE_SRC = "esDrPop" in src
c.true("[Setup] slides found (deck, or DR_ML_FRAGMENT before integration)", HAVE_SRC)


def has(label, *snips):
    missing = [s for s in snips if s not in src]
    c.true(label, HAVE_SRC and not missing, "missing: " + " | ".join(missing) if missing else "")


def js_fixed(v, d):
    """JavaScript Number.prototype.toFixed: exact binary value, ties away from zero."""
    q = Decimal(float(v)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    return ("-" if q < 0 else "") + f"{abs(q):.{d}f}"


def zfmt(v, minus="−"):
    """Readouts of slides 2 and 4: no sign on a value that rounds to 0.00."""
    return ("" if abs(v) < 0.005 else "+" if v > 0 else minus) + js_fixed(abs(v), 2)


# =================================================================================================
# 1. Why AIPW forgives. Truth: X ~ N(0, 1), e(x) = expit(x), mu_t(x) = t + x (tau = 1).
#    mu-hat_t(x) = mu_t(x) - a (x - E[X | T = t]),   e-hat(x) = expit((1 - b) x)
# =================================================================================================
S = f"[{S1}]"
has(f"{S} the code computes the model checked here", "for (let k = -800; k <= 800; k++)", "w.push(Math.exp(-x * x / 2))",
    "expit((1 - b) * x)", "a * (x - c1) / eh + a * (x - c0) / (1 - eh)", "p < 9.95 ? p.toFixed(1) : p.toFixed(0)")

# (a) line-by-line port of esDrPop
xs = np.arange(-800, 801) / 100
w = np.exp(-xs * xs / 2)
w = w / w.sum()
e = expit(xs)
c1 = np.sum(w * xs * e) / np.sum(w * e)
c0 = np.sum(w * xs * (1 - e)) / np.sum(w * (1 - e))
naive = c1 - c0


def reg_p(a):
    return a * (c1 - c0)


def ipw_p(b):
    eh = expit((1 - b) * xs)
    return (np.sum(w * e * (1 + xs) / eh) / np.sum(w * e / eh)
            - np.sum(w * (1 - e) * xs / (1 - eh)) / np.sum(w * (1 - e) / (1 - eh)) - 1)


def aipw_p(a, b):
    eh = expit((1 - b) * xs)
    return np.sum(w * (e - eh) * (a * (xs - c1) / eh + a * (xs - c0) / (1 - eh)))


def pc(v):
    p = 100 * v / naive
    return js_fixed(p, 1) if p < 9.95 else js_fixed(p, 0)


# (b) independent: scipy quadrature of each estimator's population limit, from its definition
phi = stats.norm.pdf


def E(f):
    return integrate.quad(lambda x: f(x) * phi(x), -12, 12, limit=200, epsabs=1e-13, epsrel=1e-12)[0]


C1 = E(lambda x: x * expit(x)) / E(expit)
C0 = E(lambda x: x * (1 - expit(x))) / E(lambda x: 1 - expit(x))
NAIVE = E(lambda x: expit(x) * (1 + x)) / E(expit) - E(lambda x: (1 - expit(x)) * x) / E(lambda x: 1 - expit(x)) - 1


def models(a, b):
    return (lambda x: 1 + x - a * (x - C1)), (lambda x: x - a * (x - C0)), (lambda x: expit((1 - b) * x))


def reg_q(a, b):
    m1, m0, _ = models(a, b)
    return E(lambda x: m1(x) - m0(x)) - 1


def ipw_q(a, b):
    _, _, eh = models(a, b)
    return (E(lambda x: expit(x) * (1 + x) / eh(x)) / E(lambda x: expit(x) / eh(x))
            - E(lambda x: (1 - expit(x)) * x / (1 - eh(x))) / E(lambda x: (1 - expit(x)) / (1 - eh(x))) - 1)


def aipw_q(a, b):
    """E[mu1h + T (Y - mu1h)/eh - mu0h - (1 - T)(Y - mu0h)/(1 - eh)] - tau, with E over T and Y given X done first."""
    m1, m0, eh = models(a, b)
    return E(lambda x: m1(x) + expit(x) * (1 + x - m1(x)) / eh(x) - m0(x) - (1 - expit(x)) * (x - m0(x)) / (1 - eh(x))) - 1


c.close(f"{S} E[X | T = 1] (quadrature)", C1, 0.413, 0.0005)
c.close(f"{S} E[X | T = 0] (quadrature)", C0, -0.413, 0.0005)
c.close(f"{S} no-adjustment bias 0.83 (quadrature)", NAIVE, 0.83, 0.005)
c.close(f"{S} port: no-adjustment bias = quadrature", naive, NAIVE, 1e-9)
worst = 0.0
for a, b in [(0.5, 0.5), (0.25, 0.25), (1, 1), (0.3, 0.8), (0.9, 0.2), (0.6, 0.6), (1, 0.5), (0.5, 1)]:
    worst = max(worst, abs(reg_p(a) - reg_q(a, b)), abs(ipw_p(b) - ipw_q(a, b)), abs(aipw_p(a, b) - aipw_q(a, b)))
c.close(f"{S} port = quadrature for regression, Hajek IPW and AIPW (AIPW from its definition, not the product "
        f"formula), 8 (a, b) points: max abs diff", worst, 0, 1e-8)

# (c) Monte Carlo, 4 million units, same imposed models
rng = np.random.default_rng(13)
NMC = 4_000_000
X = rng.standard_normal(NMC)
T = (rng.random(NMC) < expit(X)).astype(float)
Y = T + X + rng.standard_normal(NMC)
mc_ok, mc_txt = True, []
for a, b in [(0.5, 0.5), (1.0, 1.0), (0.8, 0.3)]:
    m1, m0, eh = 1 + X - a * (X - C1), X - a * (X - C0), expit((1 - b) * X)
    psi = m1 - m0 + T * (Y - m1) / eh - (1 - T) * (Y - m0) / (1 - eh)
    se = psi.std() / math.sqrt(NMC)
    w1, w0 = T / eh, (1 - T) / (1 - eh)
    haj = np.sum(w1 * Y) / np.sum(w1) - np.sum(w0 * Y) / np.sum(w0) - 1
    rg = np.mean(m1 - m0) - 1
    mc_ok &= abs(psi.mean() - 1 - aipw_q(a, b)) < 4 * se and abs(haj - ipw_q(a, b)) < 0.01 and abs(rg - reg_q(a, b)) < 0.003
    mc_txt.append(f"({a}, {b}): AIPW {psi.mean() - 1:+.4f} vs {aipw_q(a, b):+.4f} (MC SE {se:.4f})")
del X, T, Y
c.true(f"{S} 4-million-unit Monte Carlo agrees with the population biases (AIPW within 4 MC SE)", mc_ok, "; ".join(mc_txt))

# (d) shapes and corners
zero_axes = max(max(abs(aipw_p(0, b)) for b in np.linspace(0, 1, 21)), max(abs(aipw_p(a, 0)) for a in np.linspace(0, 1, 21)))
c.close(f"{S} AIPW has no bias on either axis (a = 0 or b = 0): max |bias|", zero_axes, 0, 1e-12)
c.close(f"{S} regression's bias depends on a only (b = 0.9 vs b = 0.1)", reg_q(0.4, 0.9), reg_q(0.4, 0.1), 1e-10)
c.close(f"{S} IPW's bias depends on b only (a = 0.9 vs a = 0.1)", ipw_q(0.9, 0.4), ipw_q(0.1, 0.4), 1e-10)
c.close(f"{S} corner a = b = 1: all three keep 100 % (max abs deviation, %)",
        max(abs(100 * v / naive - 100) for v in (reg_p(1), ipw_p(1), aipw_p(1, 1))), 0, 1e-9)
grid = [100 * v / naive for j in range(21) for i in range(21) for v in (reg_p(i / 20), ipw_p(j / 20), aipw_p(i / 20, j / 20))]
c.true(f"{S} every heatmap cell lies in the colour domain [0, 100] %", min(grid) > -1e-9 and max(grid) < 100 + 1e-9,
       f"{min(grid):.3g} to {max(grid):.6g}")

# (e) numbers in the notes and readout (browser formatting)
for (a, b), want in [((0.5, 0.5), ("50", "53", "27")), ((0.25, 0.25), ("25", "28", "7.7")), ((0.125, 0.125), ("13", "15", "2.0")),
                     ((0.6, 0.6), ("60", "62", "38")), ((0.3, 0.3), ("30", "33", "11"))]:
    got = (pc(reg_p(a)), pc(ipw_p(b)), pc(aipw_p(a, b)))
    c.true(f"[{S1} · readout] a = b = {a}: regression / IPW / AIPW = {' / '.join(want)} %", got == want, f"got {got}")
c.close(f"[{S1} · notes] halving both errors divides AIPW's bias by 3.6 (from a = b = 0.5)",
        round(aipw_p(0.5, 0.5) / aipw_p(0.25, 0.25), 1), 3.6, 1e-9)
lim = [aipw_p(b, b) / aipw_p(b / 2, b / 2) for b in (2e-2, 2e-3, 2e-4)]
c.true(f"[{S1} · notes] ... and tends to 4 for small errors (b = 0.02, 0.002, 0.0002: gap to 4 shrinks tenfold)",
       all(x_ < y_ < 4 for x_, y_ in zip(lim, lim[1:])) and 4 - lim[-1] < 0.001, ", ".join(f"{v:.5f}" for v in lim))
has(f"[{S1} · notes] the numbers checked above are the ones quoted",
    "regression keeps 50 %, IPW (Hájek) 53 %, AIPW 27 % (a × b = 25 %)",
    "regression's bias halves (50 → 25 %), AIPW's drops to about a quarter (27 → 7.7 %, a factor of 3.6 here; exactly 4 in the limit of small errors)",
    "regression 25 → 12.5 % (the readout rounds it to 13 %), AIPW 7.7 → 2.0 %", "regression 60 → 30 %, AIPW 38 → 11 %",
    "0.413 − (−0.413) = 0.83", "between 1 and 1.42 times a × b", "(a above 0.85)")
c.close(f"[{S1}] slide: 'the difference in means is 1.83 instead of 1' (tau + no-adjustment bias)", 1 + NAIVE, 1.83, 0.005)
has(f"[{S1}] slide: baseline stated", "the difference in means is 1.83 instead of 1, a bias of 0.83")
ratio = np.array([aipw_p(1, b) / naive / b for b in np.arange(1, 1001) / 1000])
c.true(f"[{S1} · notes] AIPW keeps between 1 and 1.42 times a × b (all b in (0, 1]; AIPW is linear in a)",
       ratio.min() > 0.9999 and ratio.max() < 1.42, f"{ratio.min():.4f} to {ratio.max():.4f}")
a_star = np.array([ipw_p(b) / aipw_p(1, b) for b in np.arange(1, 1000) / 1000])   # AIPW >= IPW iff a >= a_star(b)
c.true(f"[{S1} · notes] AIPW does worse than IPW alone only when a > 0.85", a_star.min() > 0.85, f"min a* = {a_star.min():.4f}")
c.close(f"[{S1} · notes] b = 1 (e-hat = 0.5): AIPW = regression exactly", aipw_p(0.37, 1), reg_p(0.37), 1e-12)

# (f) Cauchy-Schwarz bound of the notes, with X truncated to |x| <= 4 so that delta > 0
mask = np.abs(xs) <= 4
wt, xt, et = w[mask] / w[mask].sum(), xs[mask], e[mask]


def rms(v):
    return math.sqrt(np.sum(wt * v * v))


cs_ok = True
for a, b in [(0.5, 0.5), (1, 0.3), (0.2, 0.9), (0.9, 0.9)]:
    eh = expit((1 - b) * xt)
    d1, d0 = a * (xt - c1), a * (xt - c0)
    bias = np.sum(wt * (et - eh) * (d1 / eh + d0 / (1 - eh)))
    delta = min(eh.min(), (1 - eh).min())
    cs_ok &= abs(bias) <= rms(et - eh) * (rms(d1) + rms(d0)) / delta
c.true(f"[{S1} · notes] |bias| <= (1/delta) ||e-hat - e|| (||mu-hat_1 - mu_1|| + ||mu-hat_0 - mu_0||)", cs_ok)


# (g) mirror of the readout's branching (esDrCtl: sliders step 0.01; "n x 16" halves both)
def s1_msg(a, b, prev):
    r, i, d = reg_p(a), ipw_p(b), aipw_p(a, b)
    if a == 0 and b == 0:
        return "both right"
    if a == 0:
        return "mu right"
    if b == 0:
        return "e right"
    if prev:
        return "halved"
    if a == 1 and b == 1:
        return "both useless"
    if b == 1:
        return "e = 0.5"
    return "beats both" if d < min(r, i) else "no better than IPW"


has(f"[{S1} · readout] the branches mirrored here", "const msg = a === 0 && b === 0 ?", ": a === 0 ?", ": b === 0 ?", ": prev ?",
    ": a === 1 && b === 1 ?", ": b === 1 ?", "(d < Math.min(r, i)", "falls to about a quarter", "roughly the product a × b",
    "AIPW does no better than IPW alone", "so AIPW = regression")
seen, bad = {}, []
vals = [i / 100 for i in range(101)]
for a in vals:
    for b in vals:
        m = s1_msg(a, b, None)
        seen[m] = seen.get(m, 0) + 1
        r, i, d = reg_p(a), ipw_p(b), aipw_p(a, b)
        ok = {"both right": lambda: max(abs(r), abs(i), abs(d)) < 1e-12,
              "mu right": lambda: abs(d) < 1e-12 and i > 0,               # "IPW ... does" have bias
              "e right": lambda: abs(d) < 1e-12 and r > 0,
              "both useless": lambda: abs(d / naive - 1) < 1e-9,          # "as biased as no adjustment"
              "e = 0.5": lambda: abs(d - r) < 1e-12,
              "beats both": lambda: 0.9999 < d / naive / (a * b) < 1.42,  # "roughly the product a x b"
              "no better than IPW": lambda: d >= i and a > 0.85}[m]()
        if not ok:
            bad.append((a, b, m))
        if m not in ("both right", "mu right", "e right"):                 # press "n x 16" from here
            m2 = s1_msg(a / 2, b / 2, (a, b))
            q = aipw_p(a, b) / aipw_p(a / 2, b / 2)
            if m2 != "halved" or abs(reg_p(a) / reg_p(a / 2) - 2) > 1e-12 or not 3.5 <= q <= 4.0 + 1e-9:
                bad.append((a, b, "halving", round(q, 3)))
c.true(f"[{S1} · readout] every message is true wherever it shows (101 x 101 slider states, and 'n x 16' from each)",
       not bad, f"{len(bad)} bad, e.g. {bad[:3]}")
c.true(f"[{S1} · readout] all seven slider messages are reachable", len(seen) == 7, str(seen))
c.true(f"[{S1} · readout] 'no better than IPW alone' is rare (a near 1 only)",
       0 < seen.get("no better than IPW", 0) < 0.15 * 101 * 101, str(seen.get("no better than IPW", 0)))

# =================================================================================================
# 2. Orthogonality and cross-fitting, live: partially linear model, k-nearest-neighbour learners
# =================================================================================================
S = f"[{S2}]"
KS = [2, 3, 5, 8, 12, 20, 30, 50, 80, 120]
R_REPS, N2, FOLDS, KT, SEED0 = 100, 400, 5, 25, 20261213
has(f"{S} the code simulates the design checked here", "const R = 100, n = 400, K = 5, kT = 25, rng = mulberry32(seed);",
    "esDrKs = [2, 3, 5, 8, 12, 20, 30, 50, 80, 120]", "const x = -2 + 4 * rng(), t = Math.cos(2 * x) + 0.5 * randn(rng);",
    "raw.push({x, t, y: t + 1.5 * Math.cos(2 * x) + x + randn(rng), f: i % K});",
    "while (l + k < m && xtr[l + k] - x < x - xtr[l]) l++;", "esDrData = esDrDataF(20261213 + esDrSeed)", 'step="1" value="5"',
    "truth: 2.5 * Math.cos(2 * x) + x")
c.close(f"{S} the dashed truth E[Y | X] = E[T | X] + g(X) = 2.5 cos 2X + X (at X = 0.7)",
        math.cos(1.4) + 1.5 * math.cos(1.4) + 0.7, 2.5 * math.cos(1.4) + 0.7, 1e-15)


def gen_loop(seed):
    """Same draws, in the same order, as esDrDataF (deckjs mulberry32/randn = the browser stream)."""
    rng_ = mulberry32(seed)
    reps = []
    for _ in range(R_REPS):
        raw = []
        for i in range(N2):
            x = -2 + 4 * rng_()
            t = math.cos(2 * x) + 0.5 * randn(rng_)
            raw.append((x, t, t + 1.5 * math.cos(2 * x) + x + randn(rng_), i % FOLDS))
        raw.sort(key=lambda d: d[0])                     # stable, like JS Array.sort
        arr = np.array(raw)
        reps.append((arr[:, 0].copy(), arr[:, 1].copy(), arr[:, 2].copy(), arr[:, 3].astype(int)))
    return reps


def stream(seed, count):
    """mulberry32 vectorized: its state is a counter, so output i depends only on seed + i * 0x6D2B79F5."""
    i = np.arange(1, count + 1, dtype=np.uint64)
    a = ((np.uint64(seed & 0xFFFFFFFF) + i * np.uint64(0x6D2B79F5)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    t = (a ^ (a >> np.uint32(15))) * (a | np.uint32(1))
    t = (t + (t ^ (t >> np.uint32(7))) * (t | np.uint32(61))) ^ t
    return (t ^ (t >> np.uint32(14))).astype(np.float64) / 4294967296


def gen_vec(seed):
    u = stream(seed, R_REPS * N2 * 5).reshape(R_REPS, N2, 5)          # x, then two uniforms per normal, twice
    assert (u[:, :, 1] > 0).all() and (u[:, :, 3] > 0).all()           # randn would redraw a 0 (never happens)
    x = -2 + 4 * u[:, :, 0]
    t = np.cos(2 * x) + 0.5 * np.sqrt(-2 * np.log(u[:, :, 1])) * np.cos(2 * np.pi * u[:, :, 2])
    y = t + 1.5 * np.cos(2 * x) + x + np.sqrt(-2 * np.log(u[:, :, 3])) * np.cos(2 * np.pi * u[:, :, 4])
    o = np.argsort(x, axis=1, kind="stable")
    f = np.take_along_axis(np.tile(np.arange(N2) % FOLDS, (R_REPS, 1)), o, 1)
    x, t, y = (np.take_along_axis(v, o, 1) for v in (x, t, y))
    return [(x[r], t[r], y[r], f[r]) for r in range(R_REPS)]


def prefix(v):
    out = [0.0]
    for x in v:
        out.append(out[-1] + x)
    return out


def knn_loop(xtr, cs, xq, k):
    m, l, out = len(xtr), 0, []
    for x in xq:
        while l + k < m and xtr[l + k] - x < x - xtr[l]:
            l += 1
        out.append((cs[l + k] - cs[l]) / k)
    return out


def knn_vec(xtr, ytr, xq, k, window=False):
    """First window whose midpoint is >= the query (what the two-pointer loop finds); checked against knn_loop."""
    m = len(xtr)
    cs = np.concatenate([[0.0], np.cumsum(ytr)])
    l = np.minimum(np.searchsorted(xtr[:m - k] + xtr[k:], 2 * xq, side="left"), m - k)
    return l if window else (cs[l + k] - cs[l]) / k


def est_loop(rep, k):
    x, t, y, f = (list(v) for v in rep)
    csT, csY = prefix(t), prefix(y)
    mIn, SY, ST = knn_loop(x, csT, x, KT), knn_loop(x, csY, x, k), knn_loop(x, csT, x, k)
    mCf, lCf = [0.0] * N2, [0.0] * N2
    for g in range(FOLDS):
        tr, te = [i for i in range(N2) if f[i] != g], [i for i in range(N2) if f[i] == g]
        xtr, xte = [x[i] for i in tr], [x[i] for i in te]
        for i, v in zip(te, knn_loop(xtr, prefix([t[i] for i in tr]), xte, KT)):
            mCf[i] = v
        for i, v in zip(te, knn_loop(xtr, prefix([y[i] for i in tr]), xte, k)):
            lCf[i] = v
    nn = nd = i1 = i2 = c1_ = c2_ = 0.0
    for i in range(N2):
        a_, b_ = t[i] - mIn[i], t[i] - mCf[i]
        nn += t[i] * (y[i] - SY[i]); nd += t[i] * (t[i] - ST[i])
        i1 += a_ * (y[i] - SY[i]); i2 += a_ * a_
        c1_ += b_ * (y[i] - lCf[i]); c2_ += b_ * b_
    return nn / nd, i1 / i2, c1_ / c2_


def est_vec(rep, k, kt=KT, naive_cf=False):
    x, t, y, f = rep
    mIn, SY, ST = knn_vec(x, t, x, kt), knn_vec(x, y, x, k), knn_vec(x, t, x, k)
    mCf, lCf, sCf = np.empty(N2), np.empty(N2), np.empty(N2)
    for g in range(FOLDS):
        tr, te = f != g, f == g
        mCf[te] = knn_vec(x[tr], t[tr], x[te], kt)
        lCf[te] = knn_vec(x[tr], y[tr], x[te], k)
        sCf[te] = knn_vec(x[tr], t[tr], x[te], k)
    if naive_cf:
        return t @ (y - lCf) / (t @ (t - sCf))
    a_, b_ = t - mIn, t - mCf
    return np.array([t @ (y - SY) / (t @ (t - ST)), a_ @ (y - SY) / (a_ @ a_), b_ @ (y - lCf) / (b_ @ b_)])


# browser output (the fragment's esDrDataF/esDrResF run under node), default datasets (seed 20261213):
# mean over the 100 datasets, estimate in dataset 1, estimate in dataset 100; naive, no splitting, cross-fitted
JS_REF = {
    2: [(1.024427952589796, 0.9462553525585519, 1.0120486523604093), (0.5290034586407331, 0.42786018290661665, 0.511033634427866),
        (1.0051909177629055, 0.8653789616611478, 0.9768376481400894)],
    20: [(1.0184647619533211, 0.940486085400669, 1.048455056199941), (1.0045325733494388, 0.9187694632488542, 1.0372757416235996),
         (1.0193822829542583, 0.8885078485786465, 1.0308851762740814)],
    120: [(1.5050625510805933, 1.4220087260872354, 1.4850058725386452), (1.0220337868990979, 0.9268728750155362, 1.0574246839075838),
          (0.9965177095569534, 0.8729277735307284, 1.015036073922737)],
}
data0 = gen_loop(SEED0)
diff = 0.0
for k, ref in JS_REF.items():
    est = np.array([est_loop(rep, k) for rep in data0])
    for j in range(3):
        diff = max(diff, abs(est[:, j].mean() - ref[j][0]), abs(est[0, j] - ref[j][1]), abs(est[-1, j] - ref[j][2]))
c.close(f"{S} loop port reproduces the browser's estimates (k = 2, 20, 120; max abs diff)", diff, 0, 1e-9)
vdata0 = gen_vec(SEED0)
c.close(f"{S} vectorized data generator = loop port (default seed; max abs diff)",
        max(np.abs(p - q).max() for ra, rb in zip(data0, vdata0) for p, q in zip(ra, rb)), 0, 1e-12)
diff = max(np.abs(np.array(est_loop(rep, k)) - est_vec(rep, k)).max() for k in (2, 5, 20, 120) for rep in data0[:15])
c.close(f"{S} vectorized kNN estimators = loop port (15 datasets, 4 values of k)", diff, 0, 1e-10)
x0 = data0[0][0]
idx = np.arange(N2)
c.true(f"[{S2} · readout] in-sample, unit i is always inside its own k-window (so its fit contains Y_i / k)",
       all(np.all((knn_vec(x0, x0, x0, k, True) <= idx) & (idx < knn_vec(x0, x0, x0, k, True) + k)) for k in KS))

rep = data0[3]
bf = 0.0
for k in (2, 20, 120):
    tau = 0.0
    for _ in range(400):
        tau = rep[1] @ (rep[2] - knn_vec(rep[0], rep[2] - tau * rep[1], rep[0], k)) / (rep[1] @ rep[1])
    bf = max(bf, abs(tau - est_vec(rep, k)[0]))
c.close(f"[{S2} · notes] naive closed form = limit of real backfitting iterations (k = 2, 20, 120)", bf, 0, 1e-9)

# all 20 "New 100 datasets" presses (seed 20261213 + 0..19) x 10 values of k
datas = [vdata0] + [gen_vec(SEED0 + s) for s in range(1, 20)]
EST = {k: np.array([[est_vec(r, k) for r in d] for d in datas]) for k in KS}      # [seed, dataset, estimator]
B = {k: EST[k].mean(1) - 1 for k in KS}
SD = {k: EST[k].std(1, ddof=1) for k in KS}

want = {20: ("+0.02 (0.11)", "0.00 (0.10)", "+0.02 (0.10)"), 120: ("+0.51 (0.09)", "+0.02 (0.11)", "0.00 (0.10)"),
        2: ("+0.02 (0.18)", "−0.47 (0.07)", "+0.01 (0.12)")}
for k, w3 in want.items():
    got = tuple(f"{zfmt(B[k][0, j])} ({js_fixed(SD[k][0, j], 2)})" for j in range(3))
    c.true(f"[{S2} · notes] default datasets, k = {k}: naive / no splitting / cross-fitted = {' / '.join(w3)}", got == w3, f"got {got}")
got = (zfmt(B[80][0, 0]), zfmt(B[3][0, 1]), zfmt(B[5][0, 1]))
c.true(f"[{S2} · notes] k = 80 naive +0.22; no splitting k = 3 −0.29, k = 5 −0.15", got == ("+0.22", "−0.29", "−0.15"), str(got))
has(f"[{S2} · notes] the numbers checked here are the ones quoted",
    "k = 20: naive +0.02 (0.11), no splitting 0.00 (0.10), cross-fitted +0.02 (0.10)",
    "k = 120: naive +0.51 (0.09), no splitting +0.02 (0.11), cross-fitted 0.00 (0.10)", "k = 80: naive +0.22",
    "k = 2: naive +0.02 (0.18), no splitting −0.47 (0.07), cross-fitted +0.01 (0.12)", "k = 3: −0.29; k = 5: −0.15",
    "between 0.07 and 0.2", "uncertain by 0.01 to 0.02", "above +0.17 at k ≥ 80",
    "below −0.1 at k ≤ 5 (and still negative, about −0.09, at k = 8)", "within ±0.07 for k from 12 to 30",
    "within ±0.04 everywhere", "0.52 at k = 2 (bias −0.48), 0.69 at k = 3, 0.83 at k = 5", "(about +0.7)")

# claims of the notes over 20 seeds
c.true(f"[{S2} · notes] naive bias above +0.17 at k >= 80 (20 seeds)", min(B[k][:, 0].min() for k in (80, 120)) > 0.17,
       f"min {min(B[k][:, 0].min() for k in (80, 120)):+.3f}")
c.true(f"[{S2} · notes] no-splitting bias below -0.1 at k <= 5 (20 seeds)", max(B[k][:, 1].max() for k in (2, 3, 5)) < -0.1,
       f"max {max(B[k][:, 1].max() for k in (2, 3, 5)):+.3f}")
c.true(f"[{S2} · notes] no-splitting bias at k = 8 negative, about -0.09 (20 seeds)",
       B[8][:, 1].max() < 0 and round(B[8][:, 1].mean(), 2) == -0.09, f"mean {B[8][:, 1].mean():+.3f}, max {B[8][:, 1].max():+.3f}")
c.true(f"[{S2} · notes] all three within +-0.07 for 12 <= k <= 30 (20 seeds)", max(np.abs(B[k]).max() for k in (12, 20, 30)) < 0.07,
       f"max {max(np.abs(B[k]).max() for k in (12, 20, 30)):.3f}")
c.true(f"[{S2} · notes] cross-fitted bias within +-0.04 at every k (20 seeds)", max(np.abs(B[k][:, 2]).max() for k in KS) < 0.04,
       f"max {max(np.abs(B[k][:, 2]).max() for k in KS):.3f}")
sds = np.array([SD[k] for k in KS])                                          # [k, seed, estimator]
big = np.unravel_index(sds.mean(1).argmax(), sds.mean(1).shape)
c.true(f"[{S2} · notes] box SDs between 0.07 and 0.2 (largest: naive at k = 2), so MC error of each bias 0.01 to 0.02",
       sds.min() > 0.065 and sds.max() < 0.21 and big == (0, 0),
       f"SD {sds.min():.3f} to {sds.max():.3f}; MC error {sds.min() / 10:.3f} to {sds.max() / 10:.3f}")
for k, w_ in ((2, 0.52), (3, 0.69), (5, 0.83)):
    pred = (1 - 1 / k) / (1 - 1 / KT)
    c.close(f"[{S2} · notes] attenuation (1 - 1/k)/(1 - 1/25) at k = {k} = {w_}", round(pred, 2), w_, 1e-9)
    c.close(f"[{S2} · notes] ... matches the no-splitting slope pooled over 2000 datasets (k = {k})", B[k][:, 1].mean() + 1, pred, 0.03)
c.close(f"[{S2} · notes] k = 2: bias -0.48 predicted", round((1 - 1 / 2) / (1 - 1 / KT) - 1, 2), -0.48, 1e-9)
same = {k: np.mean([np.mean([est_vec(r, k, kt=k)[1] for r in d]) - 1 for d in datas[:5]]) for k in (2, 3, 5)}
c.true(f"[{S2} · notes] caveat: if the treatment learner shares k, the no-splitting bias vanishes (|bias| < 0.03 at k = 2, 3, 5)",
       all(abs(v) < 0.03 for v in same.values()), str({k: round(v, 3) for k, v in same.items()}))
ncf = np.mean([np.mean([est_vec(r, 120, naive_cf=True) for r in d]) - 1 for d in datas[:5]])
c.true(f"[{S2} · notes] cross-fitted naive estimator at k = 120: bias about +0.7, larger than in-sample (+0.5)",
       round(ncf, 1) == 0.7 and ncf > B[120][:5, 0].mean(), f"{ncf:+.3f}")

# readout mirror: each message where it shows (k <= 8, 12..30, >= 50), on all 20 seeds
has(f"[{S2} · readout] the branches mirrored here", "const msg = k <= 8 ? `<b>Memorizing.</b>",
    ": k <= 30 ? \"<b>Moderate flexibility.</b>", "<b>Over-smoothing.</b>")
c.true(f"[{S2} · readout] 'Memorizing' (k <= 8): no-splitting pulled toward 0, cross-fitted fine (|bias| < 0.04), 20 seeds",
       all(B[k][:, 1].max() < 0 and np.abs(B[k][:, 2]).max() < 0.04 for k in (2, 3, 5, 8)))
c.true(f"[{S2} · readout] 'Moderate' (12 <= k <= 30): all three close to 1 (|bias| < 0.07), 20 seeds",
       max(np.abs(B[k]).max() for k in (12, 20, 30)) < 0.07)
mono_ns = all(B[KS[j]][:, 1].mean() < B[KS[j + 1]][:, 1].mean() for j in range(0, 5))
mono_nv = all(B[KS[j]][:, 0].mean() < B[KS[j + 1]][:, 0].mean() for j in range(4, 9))
c.true(f"[{S2} · readout] 'Moderate': left, no-splitting drifts down; right, naive drifts up (pooled means monotone)",
       mono_ns and mono_nv)
c.true(f"[{S2} · readout] 'Over-smoothing' (k >= 50): naive biased up (> +0.05), both orthogonal |bias| < 0.04, 20 seeds",
       all(B[k][:, 0].min() > 0.05 and np.abs(B[k][:, 1:]).max() < 0.04 for k in (50, 80, 120)),
       f"naive min {min(B[k][:, 0].min() for k in (50, 80, 120)):+.3f}")
allest = np.concatenate([EST[k].ravel() for k in KS])
c.true(f"{S} box plot: no estimate clipped by the x domain [0.2, 1.8] (20 seeds x 10 k x 300 estimates)",
       allest.min() > 0.2 and allest.max() < 1.8, f"{allest.min():.3f} to {allest.max():.3f}")

# =================================================================================================
# 3-4. TMLE on the kidney stones
# =================================================================================================
S = f"[{S4}]"
cells = [(1, "s", 87, 81), (1, "l", 263, 192), (0, "s", 270, 234), (0, "l", 80, 55)]     # arm, size, n, successes
ehat = {"s": 87 / 357, "l": 263 / 343}
px = {"s": 357 / 700, "l": 343 / 700}
has(f"{S} the code's data and models are the ones checked here",
    '{arm: 1, x: "s", n: 87, s: 81}, {arm: 1, x: "l", n: 263, s: 192}, {arm: 0, x: "s", n: 270, s: 234}, {arm: 0, x: "l", n: 80, s: 55}',
    "e = {s: 87 / 357, l: 263 / 343}, px = {s: 357 / 700, l: 343 / 700}", "273 / 350 : 289 / 350", 'min="-0.1" max="0.3" step="0.002"',
    "y: {domain: [-25, 30]")
H = [1 / ehat[x] if arm else -1 / (1 - ehat[x]) for arm, x, _, _ in cells]
flat = [273 / 350 if arm else 289 / 350 for arm, *_ in cells]
sat = [s / n for *_, n, s in cells]
c.true(f"{S} setup line: mu-hat 78.0 % / 82.6 %, naive −4.6 pp, e-hat 0.244 / 0.767",
       (js_fixed(100 * flat[0], 1), js_fixed(100 * flat[2], 1), js_fixed(100 * (flat[0] - flat[2]), 1), js_fixed(ehat["s"], 3),
        js_fixed(ehat["l"], 3)) == ("78.0", "82.6", "-4.6", "0.244", "0.767"))
has(f"{S} setup line as checked", r"$\hat\mu_1 = 78.0\,\%$, $\hat\mu_0 = 82.6\,\%$", "the naive **−4.6 pp**",
    r"$\hat e = 0.244$ (small), $0.767$ (large)")


def at(q0, eps):
    q = [expit(logit(v) + eps * h) for v, h in zip(q0, H)]
    tau = sum((1 if cl[0] else -1) * px[cl[1]] * v for cl, v in zip(cells, q))
    corr = sum(h * (cl[3] - cl[2] * v) for cl, h, v in zip(cells, H, q)) / 700
    return q, 100 * tau, 100 * corr


def score(eps, q0):
    return sum(h * (cl[3] - cl[2] * expit(logit(v) + eps * h)) for cl, h, v in zip(cells, H, q0))


def fit_js(q0):                                   # the deck's 30 Newton steps (Fit button)
    eps = 0.0
    for _ in range(30):
        g = hh = 0.0
        for cl, h, v in zip(cells, H, q0):
            q = expit(logit(v) + eps * h)
            g += h * (cl[3] - cl[2] * q)
            hh += cl[2] * h * h * q * (1 - q)
        eps += g / hh
    return eps


eps_root = optimize.brentq(score, -1, 1, args=(flat,), xtol=1e-15)
Yi = np.concatenate([np.r_[np.ones(s), np.zeros(n - s)] for *_, n, s in cells])
Ti = np.concatenate([np.full(n, arm, float) for arm, _, n, _ in cells])
Li = np.concatenate([np.full(n, 1.0 if x == "l" else 0.0) for _, x, n, _ in cells])
Hi = np.concatenate([np.full(n, h) for (_, _, n, _), h in zip(cells, H)])
Oi = np.concatenate([np.full(n, logit(v)) for (_, _, n, _), v in zip(cells, flat)])
eps_irls = 0.0
for _ in range(50):                               # logistic regression of Y on H, offset, no intercept, on 700 patients
    mu = expit(Oi + eps_irls * Hi)
    eps_irls += Hi @ (Yi - mu) / ((Hi * Hi) @ (mu * (1 - mu)))
c.close(f"{S} epsilon-hat by IRLS on the 700 patients = root of the score equation", eps_irls, eps_root, 1e-10)
c.close(f"{S} the deck's Newton steps (Fit button) = root", fit_js(flat), eps_root, 1e-12)
c.close(f"{S} epsilon-hat = 0.114 (notes 0.1141)", round(eps_root, 4), 0.1141, 1e-9)
q, tau, corr = at(flat, eps_root)
std = 100 * sum(px[x] * (sat[j] - sat[j + 2]) for j, x in enumerate("sl"))
c.true(f"{S} table: H = +4.10 / +1.30 / −1.32 / −4.29", [js_fixed(h, 2) for h in H] == ["4.10", "1.30", "-1.32", "-4.29"])
c.true(f"{S} table: mu* at epsilon-hat = 84.99 / 80.45 / 80.29 / 74.39 %, observed 93.1 / 73.0 / 86.7 / 68.75 %",
       [js_fixed(100 * v, 2) for v in q] == ["84.99", "80.45", "80.29", "74.39"]
       and [js_fixed(100 * v, 1) for v in sat[:3]] == ["93.1", "73.0", "86.7"] and 100 * sat[3] == 68.75)
has(f"{S} table as checked", "| A, small | $+4.10$ | 78.0 % | 93.1 % |", "| A, large | $+1.30$ | 78.0 % | 73.0 % |",
    "| B, small | $-1.32$ | 82.6 % | 86.7 % |", "| B, large | $-4.29$ | 82.6 % | 68.75 % |", r"$\hat\varepsilon = 0.114$",
    "84.99 % (A, small), 80.45 % (A, large), 80.29 % (B, small), 74.39 % (B, large)",
    r"0.51 \times (84.99 - 80.29) + 0.49 \times (80.45 - 74.39)$ = **+5.37 pp**")
c.close(f"{S} TMLE plug-in at epsilon-hat = standardized ATE (pp)", tau, std, 1e-9)
c.close(f"{S} standardized ATE = +5.37 pp", round(std, 2), 5.37, 1e-9)
c.close(f"{S} the slide's arithmetic with the table's rounded mu* also gives +5.37",
        round(0.51 * (84.99 - 80.29) + 0.49 * (80.45 - 74.39), 2), 5.37, 1e-9)
c.close(f"{S} 0.51 and 0.49 are the stone-size shares 357/700 and 343/700", abs(px["s"] - 0.51) + abs(px["l"] - 0.49), 0, 1e-12)
c.close(f"{S} AIPW correction at epsilon-hat", corr, 0, 1e-9)
inv = max(abs(sum(at(m, ee)[1:]) - std) for m in (flat, sat) for ee in np.linspace(-0.1, 0.3, 201))
c.close(f"{S} plug-in + correction = +5.37 for every epsilon, both initial models (the flat green line; max deviation)", inv, 0, 1e-9)
c.close(f"{S} saturated model: score at epsilon = 0 is 0, so epsilon-hat = 0 (TMLE = standardization)", fit_js(sat), 0, 1e-12)
curves = [v for m in (flat, sat) for ee in np.arange(-0.1, 0.3001, 0.004) for v in at(m, ee)[1:]]
c.true(f"{S} plot: every curve inside the y domain [-25, 30] pp", min(curves) > -25 and max(curves) < 30,
       f"{min(curves):.1f} to {max(curves):.1f}")

# readout mirror
has(f"[{S4} · readout] the branches mirrored here", "const hit = Math.abs(r.corr) < 0.01;",
    "gives the naive −4.6 pp; the correction it would need is +9.9 pp", "Move ε up.", "Move ε down.")
c.true(f"[{S4} · readout] at epsilon = 0 (flat model): plug-in −4.6 pp, correction +9.9 pp",
       (js_fixed(at(flat, 0)[1], 1), js_fixed(at(flat, 0)[2], 1)) == ("-4.6", "9.9"))
mirror_ok = True
slider = np.round(np.arange(-0.1, 0.3001, 0.002), 3)
for m in (flat, sat):
    cs_ = [at(m, ee)[2] for ee in slider]
    mirror_ok &= all(x_ > y_ for x_, y_ in zip(cs_, cs_[1:]))            # correction falls as epsilon grows
    eh_ = eps_root if m is flat else 0.0
    for ee, cr in zip(slider, cs_):
        if abs(cr) >= 0.01:                                              # 'up' / 'down' messages point to epsilon-hat
            mirror_ok &= (cr > 0) == (ee < eh_)
c.true(f"[{S4} · readout] 'move epsilon up' / 'overshoot, move down' point toward epsilon-hat at every slider position", mirror_ok)
c.true(f"[{S4} · readout] 'correction zero' shows after Fit (|correction| < 0.01 pp), for both models",
       abs(at(flat, fit_js(flat))[2]) < 0.01 and abs(at(sat, fit_js(sat))[2]) < 0.01)

# notes
for ee, want_ in ((0.0, ("−4.57", "+9.94")), (0.10, ("+4.13", "+1.24")), (0.15, ("+8.51", "−3.14"))):
    _, t_, c_ = at(flat, ee)
    c.true(f"[{S4} · notes] epsilon = {ee}: plug-in {want_[0]}, correction {want_[1]}", (zfmt(t_), zfmt(c_)) == want_, f"{t_:+.3f}, {c_:+.3f}")
armA, armB = 100 * (px["s"] * q[0] + px["l"] * q[1]), 100 * (px["s"] * q[2] + px["l"] * q[3])
stdA, stdB = 100 * (px["s"] * sat[0] + px["l"] * sat[1]), 100 * (px["s"] * sat[2] + px["l"] * sat[3])
c.true(f"[{S4} · notes] one-epsilon arm means 82.8 / 77.4 %, standardized 83.3 / 77.9 %",
       [js_fixed(v, 1) for v in (armA, armB, stdA, stdB)] == ["82.8", "77.4", "83.3", "77.9"])
c.true(f"[{S4} · notes] H = 357/87 = 4.10, 343/263 = 1.30, −357/270 = −1.32, −343/80 = −4.29",
       [js_fixed(v, 2) for v in (357 / 87, 343 / 263, -357 / 270, -343 / 80)] == [js_fixed(h, 2) for h in H])
has(f"[{S4} · notes] the numbers checked here are the ones quoted", "357/87 = 4.10", "343/263 = 1.30", "−357/270 = −1.32", "−343/80 = −4.29",
    "epsilon-hat = 0.1141", "78.0 → 84.99 %", "78.0 → 80.45 %", "82.6 → 74.39 %", "82.6 → 80.29 %", "0.51 × 4.70 + 0.49 × 6.06 = +5.37 pp",
    "At epsilon = 0 the plug-in is −4.57 and the correction +9.94; at 0.10, +4.13 and +1.24; at 0.15, +8.51 and −3.14",
    "82.8 % and 77.4 %", "83.3 % and 77.9 %", "EY1 = 0.833, EY0 = 0.779, ATE = 0.0537",
    "3.42 pp for TMLE (tmle package) and 3.53 pp for AIPW, against 3.36 pp")
c.true(f"[{S4} · notes] 4.70 and 6.06 are the differences of the table's mu*",
       (js_fixed(100 * (q[0] - q[2]), 2), js_fixed(100 * (q[1] - q[3]), 2)) == ("4.70", "6.06"))

# two clever covariates, one per arm, as the R package tmle does (H1 = T/e, H0 = (1 - T)/(1 - e))
H1 = [1 / ehat[x] if arm else 0.0 for arm, x, _, _ in cells]
H0 = [0.0 if arm else 1 / (1 - ehat[x]) for arm, x, _, _ in cells]


def score2(par):
    s1 = s0 = 0.0
    for cl, v, h1, h0 in zip(cells, flat, H1, H0):
        r = cl[3] - cl[2] * expit(logit(v) + par[0] * h1 + par[1] * h0)
        s1 += h1 * r
        s0 += h0 * r
    return [s1, s0]


e1, e0 = optimize.fsolve(score2, [0.1, -0.1], xtol=1e-13)
c.close(f"[{S4} · notes] two-epsilon TMLE: epsilon for H1 = tmle package's 0.1276529", e1, 0.1276529, 2e-6)
c.close(f"[{S4} · notes] two-epsilon TMLE: epsilon for H0 = tmle package's -0.1044068", e0, -0.1044068, 2e-6)
Q1 = {x: expit(logit(273 / 350) + e1 / ehat[x]) for x in "sl"}
Q0 = {x: expit(logit(289 / 350) + e0 / (1 - ehat[x])) for x in "sl"}
EY1, EY0 = sum(px[x] * Q1[x] for x in "sl"), sum(px[x] * Q0[x] for x in "sl")
c.true(f"[{S4} · notes] two-epsilon EY1 = 0.833, EY0 = 0.779 (the standardized arm means), ATE = 0.0537",
       (js_fixed(EY1, 3), js_fixed(EY0, 3), js_fixed(EY1 - EY0, 4)) == ("0.833", "0.779", "0.0537")
       and abs(100 * EY1 - stdA) < 1e-6 and abs(100 * EY0 - stdB) < 1e-6)
ei = np.where(Li == 1, ehat["l"], ehat["s"])
q1i, q0i = np.where(Li == 1, Q1["l"], Q1["s"]), np.where(Li == 1, Q0["l"], Q0["s"])
ic = (Ti / ei - (1 - Ti) / (1 - ei)) * (Yi - np.where(Ti == 1, q1i, q0i)) + q1i - q0i - (EY1 - EY0)
c.close(f"[{S4} · notes] TMLE influence-function SE = 3.42 pp (tmle package: 3.417)", 100 * ic.std(ddof=1) / math.sqrt(700), 3.417, 0.0005)
for lab, m1, m0, want_ in [("right (saturated)", np.where(Li == 1, 192 / 263, 81 / 87), np.where(Li == 1, 55 / 80, 234 / 270), "3.36"),
                           ("wrong (ignores size)", np.full(700, 273 / 350), np.full(700, 289 / 350), "3.53")]:
    psi = m1 - m0 + Ti * (Yi - m1) / ei - (1 - Ti) * (Yi - m0) / (1 - ei)
    c.true(f"[{S4} · notes] AIPW with the {lab} outcome model: +5.37 pp, SE {want_} pp",
           abs(100 * psi.mean() - std) < 1e-9 and js_fixed(100 * psi.std(ddof=1) / math.sqrt(700), 2) == want_)

# "What the plug-in buys": AIPW's arm mean can pass 100 % with a near-0 e-hat; TMLE's cannot
S = f"[{S3}]"
eiB = np.where(Li == 1, 263 / 343, 0.02)              # a badly underestimated propensity for A on small stones
aipw_A = np.mean(273 / 350 + Ti * (Yi - 273 / 350) / eiB)
HB = np.where(Ti == 1, 1 / eiB, -1 / (1 - eiB))
epsB = 0.0
for _ in range(100):
    mu = expit(Oi + epsB * HB)
    epsB += HB @ (Yi - mu) / ((HB * HB) @ (mu * (1 - mu)))
tmle_A = np.mean(expit(logit(273 / 350) + epsB / eiB))
c.true(f"{S} with e-hat = 0.02 for A on small stones, AIPW's arm-A success rate passes 100 %; TMLE's stays a probability",
       aipw_A > 1 and 0 < tmle_A < 1, f"AIPW {100 * aipw_A:.1f} %, TMLE {100 * tmle_A:.1f} %")
c.true(f"{S} the TMLE score equation is the AIPW correction (zero at epsilon-hat)",
       abs(score(eps_root, flat)) < 1e-9 and abs(at(flat, eps_root)[2]) < 1e-9)

# =================================================================================================
# 5. In code: the calls on the slide, as run
# =================================================================================================
S = f"[{S5}]"
has(f"{S} R DoubleML calls as run (DoubleML 1.0.3)", 'DoubleMLData$new(d, y_col = "Y", d_cols = "T", x_cols = c("X1", "X2"))',
    "DoubleMLPLR$new(dml_data,", 'ml_l = lrn("regr.ranger", min.node.size = 20)', 'ml_m = lrn("regr.ranger", min.node.size = 20)',
    "DoubleMLIRM$new(dml_data,", 'ml_g = lrn("regr.ranger", min.node.size = 20)', 'ml_m = lrn("classif.ranger", min.node.size = 20)',
    "plr$fit(); plr$summary()", "irm$fit(); irm$summary(); irm$confint()")
has(f"{S} Python doubleml calls as run (doubleml 0.11.5)", 'dml.DoubleMLData(df, y_col="Y", d_cols="T", x_cols=["X1", "X2"])',
    "dml.DoubleMLPLR(data, ml_l=RandomForestRegressor(min_samples_leaf=20)", "ml_m=RandomForestRegressor(min_samples_leaf=20), n_folds=5)",
    "dml.DoubleMLIRM(data, ml_g=RandomForestRegressor(min_samples_leaf=20)", "ml_m=RandomForestClassifier(min_samples_leaf=20), n_folds=5)",
    "print(model.summary)")
has(f"{S} R tmle call as run (tmle 2.1.1)", 'fit <- tmle(Y = d$Y, A = d$T, W = d[, c("X1", "X2")],', 'family = "binomial",',
    'Q.SL.library = c("SL.glm", "SL.ranger")', 'g.SL.library = c("SL.glm", "SL.ranger")', 'fit$estimates$ATE[c("psi", "CI", "pvalue")]')
has(f"[{S5} · notes] recorded outputs quoted", "leaves of 1 gave SE 0.27, leaves of 20 gave SE 0.065", "returns ATE = 0.0537, SE 3.42 pp",
    "DoubleML 1.0.3 in R, doubleml 0.11.5 in Python, tmle 2.1.1")
print("   recorded from separate runs (they need R / doubleml, so they are not re-run here):")
print("   tmle 2.1.1, kidney stones, Qform = 'Y ~ A', g1W = 87/357 or 263/343, cvQinit = FALSE:")
print("     ATE 0.05367122 (SE 0.03416949), EY1 0.83255, EY0 0.77887, epsilon (H0W, H1W) = (-0.1044068, 0.1276529)")
print("   doubleml 0.11.5, Lab-like DGP, n = 2000, IRM with random forests: SE 0.272 (leaves of 1) vs 0.065 (leaves of 20)")
c.done()
