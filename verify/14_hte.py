"""Heterogeneous effects (Section 4, fragment "hte"): every number on the five slides and in their notes.

Run:  cd verify && python3 14_hte.py             (Python 3.9, numpy, scipy; ~20 s)
Before the slides are integrated into index.en.qmd, point HTE_FRAGMENT at the fragment file.

Slides:
  1. "Who benefits? Is the difference real?" + "Will it work in another hospital?" (OJS esHxQ, esHxTr): the kidney-stone CATEs and their SEs,
     the ATE as their weighted average, the transported effect and its CI for every slider value (port of esHxTr,
     checked against an independent parametric bootstrap), the readout's branches, and the "is the gap real?" box.
  2. "Estimating tau(x), live: S-, T- and DR-learners" (esHxLib, esHxSim): a bit-exact port of the simulation
     (mulberry32 stream, P-splines, 5-fold cross-fitted AIPW terms) reproduces every number in the notes at the
     default seed; fresh samples (numpy RNG, 60 per setting) check each claim the readout and notes make;
     the design constants are checked analytically (shares treated, best straight line through tau(x)).
  3. "Causal forests and testing heterogeneity": forking paths 1 - 0.95^20, and the Athey & Wager (2019) numbers
     as transcribed (each estimate / SE pair reproduces the printed p-value).
  4. "From tau(x) to a decision": a port of esHxPol (values of treat-all, tau-hat > kappa, the learned threshold
     rule and the oracle) reproduces the notes; fresh samples check the claims across settings.
  5. "In code: heterogeneous effects": the truths quoted for the simulated dataset (sample ATE, best-line slope).
The widget JavaScript was also run under node for every control value (216 learner runs x 31 costs; identical to
this port to 1e-12; slowest update under 50 ms).
"""
import math
import os
import re
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # small matrices: threading only slows numpy down
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy import integrate, optimize, stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from deckjs import Checker, logit_fit, mulberry32, randn  # noqa: E402

ck = Checker("14 hte (Section 4: heterogeneous effects, transport, meta-learners, causal forests, policy)")
T1, T2, T3, T4, T5 = ("[Who benefits?]", "[Meta-learners, live]", "[Causal forests]", "[From tau(x) to a decision]",
                      "[In code: heterogeneous effects]")
N1, N2, N3, N4, N5 = (t[:-1] + " · notes]" for t in (T1, T2, T3, T4, T5))
DECK = os.path.join(HERE, "..", "index.en.qmd")
FRAG = os.environ.get("HTE_FRAGMENT", "")
TITLE = "## Who benefits? Is the difference real?"
with open(DECK, encoding="utf-8") as fh:
    src = fh.read()
if TITLE not in src and FRAG:
    with open(FRAG, encoding="utf-8") as fh:
        src = fh.read()                       # before integration: read the fragment itself
start = src.find(TITLE)
ck.true(f"{T1} slides found (deck, or HTE_FRAGMENT before integration)", start >= 0)
if start < 0:
    ck.done()
ends = [i for i in (src.find("## Recap: Classical estimation", start), src.find("## When treatment changes over time", start)) if i > 0]
block = src[start:min(ends) if ends else len(src)]
slides = re.split(r"\n## ", block)[:6]
ck.true(f"{T1} the six slides are in order",
        len(slides) == 6 and slides[1].startswith("Will it work in another hospital?")
        and slides[2].startswith("Estimating $\\tau(x)$, live") and slides[3].startswith("Causal forests and testing")
        and slides[4].startswith("From $\\tau(x)$ to a decision") and slides[5].startswith("In code: heterogeneous effects"))
slides = [slides[0] + "\n## " + slides[1]] + slides[2:]   # "Who benefits?" and "Will it work…?" are checked as one unit
body, notes = [], []
for s in slides:
    k = s.find("::: {.notes}")
    body.append(s[:k] if k >= 0 else s)
    notes.append(s[k:] if k >= 0 else "")
for t, n in zip((T1, T2, T3, T4, T5), notes):
    ck.true(f"{t} slide has a notes block", n.startswith("::: {.notes}"))
# the merged first unit: body = both slides' bodies, notes = both notes blocks
_a, _b = slides[0].split("\n## Will it work in another hospital?")
_ka, _kb = _a.find("::: {.notes}"), _b.find("::: {.notes}")
ck.true(f"{T1} both slides have a notes block", _ka >= 0 and _kb >= 0)
body[0] = _a[:_ka] + "\n## Will it work in another hospital?" + _b[:_kb]
notes[0] = _a[_ka:] + "\n" + _b[_kb:]


def quoted(tag, s, where):
    ck.true(f"{tag} deck quotes '{s}'", s in where)


def sg(v, d=1):
    """Signed number as the slides write it: + or Unicode minus, d decimals."""
    t = f"{abs(v):.{d}f}"
    return ("−" if v < 0 and float(t) != 0 else "+") + t


def js_round(v):
    return math.floor(v + 0.5)


# =============================================================================================
# 1. Who benefits? Is the difference real? / Will it work in another hospital?
# =============================================================================================
print("\n-- Slide 1: CATEs, transport, the gap")
A = {"s": (81, 87), "l": (192, 263)}
B = {"s": (234, 270), "l": (55, 80)}
p = {(arm, x): c[0] / c[1] for arm, d in (("A", A), ("B", B)) for x, c in d.items()}
tS, tL = p["A", "s"] - p["B", "s"], p["A", "l"] - p["B", "l"]
sS = math.sqrt(p["A", "s"] * (1 - p["A", "s"]) / 87 + p["B", "s"] * (1 - p["B", "s"]) / 270)
sL = math.sqrt(p["A", "l"] * (1 - p["A", "l"]) / 263 + p["B", "l"] * (1 - p["B", "l"]) / 80)
pS, pL = 357 / 700, 343 / 700
ate = pS * tS + pL * tL
ck.close(f"{T1} tau(small) = +6.44 pp", 100 * tS, 6.44, 0.005)
ck.close(f"{T1} tau(large) = +4.25 pp", 100 * tL, 4.25, 0.005)
ck.close(f"{T1} SE(small) = 3.41 pp", 100 * sS, 3.41, 0.005)
ck.close(f"{T1} SE(large) = 5.86 pp", 100 * sL, 5.86, 0.005)
ck.close(f"{T1} our mix: 51 % small", 100 * pS, 51, 0.5)
ck.close(f"{T1} ATE = 0.51 x 6.4 + 0.49 x 4.3 = +5.37 pp", 100 * ate, 5.37, 0.005)
ck.close(f"{T1} the rounded line 0.51 x 6.4 + 0.49 x 4.3 also gives 5.4", 0.51 * 6.4 + 0.49 * 4.3, 5.4, 0.05)
for s_ in ["81/87 = 93.1 %", "234/270 = 86.7 %", "192/263 = 73.0 %", "55/80 = 68.75 %", "**+6.4** (3.4) pp", "**+4.3** (5.9) pp",
           "0.51 \\times 6.4 + 0.49 \\times 4.3 = +5.4"]:
    quoted(T1, s_, body[0])
for v, s_ in [(100 * p["A", "s"], "93.1"), (100 * p["B", "s"], "86.7"), (100 * p["A", "l"], "73.0"), (100 * sS, "3.4"), (100 * sL, "5.9")]:
    ck.true(f"{T1} table entry {s_} is the rounded value", f"{v:.1f}" == s_, f"{v:.4f}")
for s_ in ["93.10 − 86.67 = +6.44 pp", "73.00 − 68.75 = +4.25 pp", "3.41 pp for small stones and 5.86 pp", "0.51 × 6.44 + 0.49 × 4.25 = 5.37 pp"]:
    quoted(N1, s_, notes[0])
ck.true(f"{N1} 93.10, 86.67, 73.00 are the rounded rates",
        f"{100 * p['A', 's']:.2f}" == "93.10" and f"{100 * p['B', 's']:.2f}" == "86.67" and f"{100 * p['A', 'l']:.2f}" == "73.00")

# port of esHxTr (q = share of large stones, known)
def tr_at(q):
    est = (1 - q) * tS + q * tL
    se = math.sqrt((1 - q) ** 2 * sS ** 2 + q ** 2 * sL ** 2)
    return 100 * est, 100 * (est - 1.96 * se), 100 * (est + 1.96 * se), 100 * se


for frag in ["const sS = Math.sqrt(pA.s * (1 - pA.s) / 87 + pB.s * (1 - pB.s) / 270)",
             "const sL = Math.sqrt(pA.l * (1 - pA.l) / 263 + pB.l * (1 - pB.l) / 80)",
             "const est = (1 - q) * tS + q * tL, se = Math.sqrt((1 - q) ** 2 * sS ** 2 + q ** 2 * sL ** 2)",
             "lo: 100 * (est - 1.96 * se), hi: 100 * (est + 1.96 * se)",
             'Inputs.range([0, 100], {value: 49, step: 1']:
    quoted(f"{T1} port matches the cell:", frag, body[0])
# independent truth: parametric bootstrap of the four binomial cells, target share fixed
rng = np.random.default_rng(14)
R = 400_000
draws = {k: rng.binomial(n_, p[k], R) / n_ for k, n_ in ((("A", "s"), 87), (("B", "s"), 270), (("A", "l"), 263), (("B", "l"), 80))}
dS, dL = draws["A", "s"] - draws["B", "s"], draws["A", "l"] - draws["B", "l"]
for q in (0.0, 0.2, 0.49, 0.8, 1.0):
    sd_boot = 100 * np.std((1 - q) * dS + q * dL)
    ck.close(f"{T1} SE of the transported effect at {q:.0%} large (bootstrap check)", tr_at(q)[3], sd_boot, 0.03)
cases = {49: (5.4, -1.2, 11.9), 80: (4.7, -4.6, 14.0), 100: (4.3, -7.2, 15.7), 0: (6.4, -0.3, 13.1), 20: (6.0, 0.2, 11.8)}
labels = {49: "49 % (ours)", 80: "80 %", 100: "100 % (all large)", 0: "0 % (all small)", 20: "20 %"}
for q, (e_, lo_, hi_) in cases.items():
    est, lo, hi, _ = tr_at(q / 100)
    ck.true(f"{N1} {q} % large: {sg(e_)} [{sg(lo_)}, {sg(hi_)}]",
            (sg(est), sg(lo), sg(hi)) == (sg(e_), sg(lo_), sg(hi_)), f"{est:.3f} [{lo:.3f}, {hi:.3f}]")
    lo_s = f"{lo_:.1f}".replace("-", "−")
    quoted(N1, f"{labels[q]} {sg(e_)} [{lo_s}, {hi_:.1f}]", notes[0])
qmin = sS ** 2 / (sS ** 2 + sL ** 2)
ck.close(f"{N1} narrowest at about 25 % large", 100 * qmin, 25, 0.5)
ck.close(f"{N1} narrowest half-width ±5.8 pp", tr_at(qmin)[3] * 1.96, 5.8, 0.05)
excl = [q for q in range(101) if tr_at(q / 100)[1] > 0]
ck.true(f"{N1} the interval excludes zero for shares from 7 % to 29 %", excl == list(range(7, 30)), f"{excl[0]}..{excl[-1]}")
quoted(N1, "it excludes zero for shares from 7 % to 29 %", notes[0])
widths = [2 * 1.96 * tr_at(q / 100)[3] for q in range(101)]
ck.true(f"{T1} ariaLabel: interval 12 to 23 pp wide", round(min(widths)) == 12 and round(max(widths)) == 23,
        f"{min(widths):.2f}..{max(widths):.2f}")
quoted(T1, "the interval is 12 to 23 pp wide", body[0])
# readout branches (mirror)
ck.true(f"{T1} readout: 'the interval widens' is true for every q > 50",
        all(tr_at(q / 100)[3] > tr_at(0.49)[3] for q in range(51, 101)))
ck.true(f"{T1} readout below 49 %: 'the interval is narrowest near 25 % large'", abs(100 * qmin - 25) < 1, f"{100 * qmin:.1f}")
quoted(T1, "The interval is narrowest near 25 % large", body[0])
ck.true(f"{T1} readout: 'the interval excludes 0' shows only at 7-29 %, where small stones are most of the mix",
        all(q < 50 for q in excl), f"{excl[0]}..{excl[-1]}")
ck.true(f"{T1} readout: 'clears 0 because averaging two independent estimates cancels some noise': "
        "neither CATE's own interval excludes 0 at 0 % or 100 % large, yet the blend's does near the narrowest mix",
        tr_at(0.0)[1] < 0 and tr_at(1.0)[1] < 0 and round(100 * qmin) in excl, f"qmin {100 * qmin:.1f}, excl {excl[0]}..{excl[-1]}")
quoted(T1, "The interval clears 0 because averaging two independent estimates cancels some noise. That is fair for a hospital named in advance, not for a share picked because its interval clears 0.", body[0])
ck.true(f"{T1} readout: 'only 80 large-stone patients got B'", B["l"][1] == 80)
ck.true(f"{T1} readout: the estimate moves less (6.4 → 4.3) than its own uncertainty (smallest half-width)",
        100 * (tS - tL) < 1.96 * min(tr_at(q / 100)[3] for q in range(101)))
ck.true(f"{T1} readout at 49 %: 'our ATE' (5.37 to 1 decimal)", sg(tr_at(0.49)[0]) == sg(100 * ate))
quoted(T1, "Whatever the mix, the estimate stays between +4.3 and +6.4 pp, a smaller move than its own uncertainty.", body[0])
# the gap
gap, sgap = tS - tL, math.sqrt(sS ** 2 + sL ** 2)
z = gap / sgap
pval = 2 * stats.norm.sf(z)
ck.close(f"{T1} gap 2.2 pp", 100 * gap, 2.2, 0.05)
ck.close(f"{T1} SE of the gap 6.8 pp", 100 * sgap, 6.8, 0.05)
ck.close(f"{T1} z = 0.32", z, 0.32, 0.005)
ck.close(f"{T1} p = 0.75", pval, 0.75, 0.005)
ck.close(f"{T1} gap SE vs bootstrap", 100 * sgap, 100 * np.std(dS - dL), 0.03)
power_mult = ((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * sgap / gap) ** 2
ck.true(f"{T1} 'about 75 times' as many patients for 80 % power", 74.5 <= power_mult < 76.5, f"{power_mult:.1f}")
ck.close(f"{N1} about 53 000 patients", 700 * power_mult, 53000, 500)
ck.close(f"{N1} SE must shrink to 0.78 pp", 100 * gap / 2.80, 0.78, 0.005)
ck.close(f"{N1} (6.78 / 0.78)² ≈ 75.7", (6.78 / 0.78) ** 2, 75.7, 0.2)
for s_ in ["standard error $\\sqrt{3.4^2 + 5.9^2} = 6.8$ pp, so $z = 0.32$ ($p = 0.75$)", "about **75 times**"]:
    quoted(T1, s_, body[0])
for s_ in ["2.18 pp with standard error sqrt(3.41² + 5.86²) = 6.78 pp, z = 0.32, two-sided p = 0.75",
           "[−11.1, +15.5] pp", "2.18 / 2.80 = 0.78 pp", "(6.78 / 0.78)² ≈ 75.7", "about 53 000 patients"]:
    quoted(N1, s_, notes[0])
lo_g, hi_g = 100 * (gap - 1.96 * sgap), 100 * (gap + 1.96 * sgap)
ck.true(f"{N1} gap CI [−11.1, +15.5]", (sg(lo_g), sg(hi_g)) == ("−11.1", "+15.5"), f"[{lo_g:.3f}, {hi_g:.3f}]")
ck.close(f"{N1} 2.18 / 2.80 uses z(0.975) + z(0.8) = 2.80", stats.norm.ppf(0.975) + stats.norm.ppf(0.8), 2.80, 0.005)

# =============================================================================================
# 2. Meta-learners, live: bit-exact port of esHxLib
# =============================================================================================
print("\n-- Slide 2: meta-learners")
L_, R_, NS = -2.0, 2.0, 20
K = NS + 3
H = (R_ - L_) / NS
GAM, CLIP, FOLDS = 1.25, 0.01, 5
ALPHA = {"10%": -2.922, "25%": -1.564, "50%": 0.0}
LAM = {"medium": 30.0, "flexible": 0.3}
for frag in ["const L = -2, R = 2, NS = 20, K = NS + 3, H = (R - L) / NS, GAM = 1.25, CLIP = 0.01, FOLDS = 5;",
             'const ALPHA = {"10%": -2.922, "25%": -1.564, "50%": 0};', "const LAM = {medium: 30, flexible: 0.3};",
             "const tau = x => 2 / (1 + Math.exp(-2 * x)) - 0.5, mu0 = x => 0.6 * x * x;",
             "x[i] = L + (R - L) * rng();", "t[i] = rng() < expit(a + GAM * x[i]) ? 1 : 0;",
             "y[i] = mu0(x[i]) + t[i] * tau(x[i]) + randn(rng);",
             "const cS = fit(x, y, all, smooth, t), sConst = cS[cS.length - 1];",
             "const tr = all.filter(i => i % FOLDS !== k);",
             "const be = logitFit(tr.map(i => [1, x[i]]), tr.map(i => t[i]));",
             "psi[i] = p1 - p0 + t[i] * (y[i] - p1) / e - (1 - t[i]) * (y[i] - p0) / (1 - e);",
             "const cD = fit(x, psi, all, smooth);", "for (let r = 0; r < p; r++) A[r][r] += 1e-8;",
             "esHxSim = esHxLib.simulate(esHxND, esHxShare, esHxSmooth, 159 + 1000 * esHxNew)",
             'Inputs.range([500, 4000], {value: 1000, step: 500', 'Inputs.radio(["10%", "25%", "50%"], {value: "25%"',
             'Inputs.radio(["stiff", "medium", "flexible"], {value: "medium"']:
    quoted(f"{T2} port matches the cell:", frag, body[1])


def tau_f(x):
    return 2 / (1 + np.exp(-2 * np.asarray(x, float))) - 0.5


D2 = np.diff(np.eye(K), 2, axis=0)
PEN = D2.T @ D2
GRID = np.array([L_ + k * (R_ - L_) / 80 for k in range(81)])


def design(x, smooth):
    x = np.asarray(x, float)
    if smooth == "stiff":
        return np.column_stack([np.ones(len(x)), x])
    u = (np.minimum(np.maximum(x, L_), R_ - 1e-9) - L_) / H
    j = np.floor(u).astype(int)
    t = u - j
    B_ = np.zeros((len(x), K))
    r = np.arange(len(x))
    for k, b in enumerate([(1 - t) ** 3 / 6, (3 * t ** 3 - 6 * t ** 2 + 4) / 6, (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) / 6, t ** 3 / 6]):
        B_[r, j + k] = b
    return B_


def fit(x, y, smooth, z=None):
    B_ = design(x, smooth)
    if z is not None:
        B_ = np.column_stack([B_, z])
    A_ = B_.T @ B_
    if smooth != "stiff":
        A_[:K, :K] += LAM[smooth] * PEN
    A_ += 1e-8 * np.eye(B_.shape[1])
    return np.linalg.solve(A_, B_.T @ np.asarray(y, float))


def pred(c, x, smooth):
    return design(np.atleast_1d(x), smooth) @ c[:(2 if smooth == "stiff" else K)]


def draw_deck(n, share, seed):
    rng_ = mulberry32(seed)
    a = ALPHA[share]
    x, t, y = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        x[i] = L_ + (R_ - L_) * rng_()
        t[i] = 1.0 if rng_() < 1 / (1 + math.exp(-(a + GAM * x[i]))) else 0.0
        y[i] = 0.6 * x[i] ** 2 + t[i] * (2 / (1 + math.exp(-2 * x[i])) - 0.5) + randn(rng_)
    return x, t, y


def draw_np(n, share, seed):
    g = np.random.default_rng(seed)
    x = g.uniform(L_, R_, n)
    t = (g.uniform(size=n) < 1 / (1 + np.exp(-(ALPHA[share] + GAM * x)))).astype(float)
    return x, t, 0.6 * x ** 2 + t * tau_f(x) + g.normal(size=n)


def learners(x, t, y, smooth):
    n = len(x)
    idx = np.arange(n)
    cS = fit(x, y, smooth, z=t)
    c1, c0 = fit(x[t == 1], y[t == 1], smooth), fit(x[t == 0], y[t == 0], smooth)
    psi, maxw = np.zeros(n), 0.0
    for k in range(FOLDS):
        tr = idx % FOLDS != k
        te = ~tr
        m1 = fit(x[tr & (t == 1)], y[tr & (t == 1)], smooth)
        m0 = fit(x[tr & (t == 0)], y[tr & (t == 0)], smooth)
        be = logit_fit(np.column_stack([np.ones(tr.sum()), x[tr]]), t[tr])
        e = np.clip(1 / (1 + np.exp(-(be[0] + be[1] * x[te]))), CLIP, 1 - CLIP)
        maxw = max(maxw, float(np.max(1 / e)))
        p1, p0 = pred(m1, x[te], smooth), pred(m0, x[te], smooth)
        psi[te] = p1 - p0 + t[te] * (y[te] - p1) / e - (1 - t[te]) * (y[te] - p0) / (1 - e)
    cD = fit(x, psi, smooth)
    tg = tau_f(GRID)
    cur = {"S": np.full(len(GRID), cS[-1]), "T": pred(c1, GRID, smooth) - pred(c0, GRID, smooth), "DR": pred(cD, GRID, smooth)}

    def rm(k, m=None):
        m = np.ones(len(GRID), bool) if m is None else m
        return float(np.sqrt(np.mean((cur[k][m] - tg[m]) ** 2)))

    left, right = GRID <= -1, GRID >= 1
    out = dict(err={"S": rm("S"), "T": rm("T"), "DR": rm("DR"), "Tleft": rm("T", left), "Tright": rm("T", right),
                    "DRleft": rm("DR", left), "DRright": rm("DR", right)},
               sconst=float(cS[-1]), psi=psi, tauDR=pred(cD, x, smooth), tau=tau_f(x), x=x, maxw=maxw,
               n1=int(t.sum()), n1left=int(((t == 1) & (x < -1)).sum()))
    if smooth == "stiff":
        out.update(slopeT=float(c1[1] - c0[1]), slopeDR=float(cD[1]))
    return out


def readout2(o, smooth, share):
    """Mirror of the slide-2 readout's branching: returns the branch name."""
    e = o["err"]
    if smooth == "stiff":
        return "stiff-closer" if abs(o["slopeDR"] - 0.61) < abs(o["slopeT"] - 0.61) else "stiff-small"
    if share != "50%":
        return "left-wrong" if max(e["Tleft"], e["DRleft"]) > max(e["Tright"], e["DRright"]) else "left-lucky"
    return "balanced-follow" if e["T"] < e["S"] and e["DR"] < e["S"] else "balanced-noisy"


# design constants, analytically
def share_treated(a):
    return integrate.quad(lambda x: 1 / (1 + math.exp(-(a + GAM * x))), -2, 2)[0] / 4


for s_, a in ALPHA.items():
    ck.close(f"{T2} intercept {a} makes {s_} treated", 100 * share_treated(a), float(s_[:-1]), 0.01)
xq = np.linspace(-2, 2, 400001)
tq = tau_f(xq)
blp = np.cov(xq, tq, bias=True)[0, 1] / np.var(xq)
ck.close(f"{T2} best straight line through tau(x) has slope 0.61", blp, 0.61, 0.005)
ck.close(f"{T2} average effect over X is 0.5", tq.mean(), 0.5, 1e-6)
ck.close(f"{N2} tau(-2) = −0.46 (mild harm)", float(tau_f(-2)), -0.46, 0.005)
ck.close(f"{N2} tau(2) = +1.46", float(tau_f(2)), 1.46, 0.005)
x0 = optimize.brentq(lambda v: float(tau_f(v)), -2, 2)
ck.close(f"{T4} tau(x) < 0 for X < −0.55", x0, -0.55, 0.005)
quoted(T4, "τ(x) < 0 for X < −0.55", body[3])
w25 = (lambda e: e * (1 - e))(1 / (1 + np.exp(-(ALPHA["25%"] + GAM * xq))))
ow25 = float(np.sum(w25 * tq) / np.sum(w25))
ck.close(f"{N2} S-learner targets the overlap-weighted average, about 0.93 at 25 % treated", ow25, 0.93, 0.005)

# default seed, every number in the notes
runs = {}
for args in [("25%", "medium", 1000), ("10%", "medium", 1000), ("25%", "stiff", 1000), ("25%", "medium", 4000), ("50%", "medium", 1000)]:
    xx, tt, yy = draw_deck(args[2], args[0], 159)
    runs[args] = learners(xx, tt, yy, args[1])
d0 = runs["25%", "medium", 1000]
for k, v in {"S": 0.89, "T": 0.26, "DR": 0.28}.items():
    ck.close(f"{N2} default error {k} = {v}", d0["err"][k], v, 0.005)
ck.close(f"{N2} S-learner's number 1.02", d0["sconst"], 1.02, 0.005)
ck.true(f"{T2} default readout shows the 'curves go wrong on the left' branch", readout2(d0, "medium", "25%") == "left-wrong")
d10 = runs["10%", "medium", 1000]
ck.true(f"{N2} 10 %: only 2 of the 102 treated have X < −1", (d10["n1left"], d10["n1"]) == (2, 102), f"{d10['n1left']} of {d10['n1']}")
for k, v in {"T": 0.59, "DR": 0.60, "Tleft": 1.08, "DRleft": 1.05, "Tright": 0.22, "DRright": 0.27}.items():
    ck.close(f"{N2} 10 %: error {k} = {v}", d10["err"][k], v, 0.005)
ck.close(f"{N2} 10 %: weights 1/e-hat reach 100", d10["maxw"], 100, 1e-6)
ck.true(f"{T2} 10 % readout branch: curves go wrong on the left", readout2(d10, "medium", "10%") == "left-wrong")
dst = runs["25%", "stiff", 1000]
ck.close(f"{N2} stiff: T-learner slope 1.31", dst["slopeT"], 1.31, 0.005)
ck.close(f"{N2} stiff: DR-learner slope 0.61", dst["slopeDR"], 0.61, 0.005)
ck.close(f"{N2} stiff: error T 0.84", dst["err"]["T"], 0.84, 0.005)
ck.close(f"{N2} stiff: error DR 0.22", dst["err"]["DR"], 0.22, 0.005)
ck.true(f"{T2} stiff readout branch: DR 'pulls it back'", readout2(dst, "stiff", "25%") == "stiff-closer")
d4k = runs["25%", "medium", 4000]
for k, v in {"T": 0.16, "DR": 0.17, "S": 0.86}.items():
    ck.close(f"{N2} n = 4000: error {k} = {v}", d4k["err"][k], v, 0.005)
d50 = runs["50%", "medium", 1000]
for k, v in {"T": 0.24, "DR": 0.19, "S": 0.73}.items():
    ck.close(f"{N2} 50 % treated: error {k} = {v}", d50["err"][k], v, 0.005)
ck.true(f"{T2} 50 % readout branch: both follow the curve", readout2(d50, "medium", "50%") == "balanced-follow")
for s_ in ["errors S 0.89, T 0.26, DR 0.28", "S-learner's number 1.02", "only 2 of the 102 treated patients have X < −1",
           "errors T 0.59, DR 0.60", "T 1.08 and DR 1.05 for X < −1, against 0.22 and 0.27 for X > 1", "reach 100 there",
           "slope 1.31 against 0.61", "the DR-learner's has 0.61; errors T 0.84, DR 0.22", "T 0.16, DR 0.17, but S stays at 0.86",
           "T 0.24, DR 0.19, S 0.73", "from −0.46 (mild harm at low X) to +1.46", "about 0.93 in large samples"]:
    quoted(N2, s_, notes[1])
quoted(T2, "the best straight line through τ(x) has 0.61", body[1])
# plain-language glosses and the Predict-first prompt
for s_ in ["**Predict first:** at only **10 %** treated, where along $X$ will T and DR go wrong? Why?",
           "(1) **10 %** treated: were you right?", "($\\hat f$: a smooth curve)",
           "not the ATE, but weighted toward $e(x)$ near 0.5 (*Regression vs ATE vs ATT*)",
           "With models fitted *without* $i$ (cross-fitting)", "a penalty on wiggliness",
           "(the average effect is 0.50)"]:
    quoted(T2, s_, body[1])
for s_ in ["The answer is low X, where treated patients are rare", "predicted at T = 1 minus T = 0",
           "the DR-learner averages them locally, by regressing them on X", "tau(x) = 2 expit(2x) − 0.5"]:
    quoted(N2, s_, notes[1])
ck.true(f"{T2} Predict first comes before the plot, Try this after it",
        body[1].find("**Predict first:**") < body[1].find("esHxSim = ") < body[1].find("**Try this:**"))
# 'favours patients whose chance of treatment is near 50 %': the S-learner's target is the e(1 - e)-weighted average of
# tau(x). At 10 % and 25 % treated those weights sit at high X (tau large); at 50 % they are symmetric (target = 0.5).
for s_ in ("10%", "25%", "50%"):
    e_ = 1 / (1 + np.exp(-(ALPHA[s_] + GAM * xq)))
    w_ = e_ * (1 - e_)
    xbar, ow_ = float(np.sum(w_ * xq) / np.sum(w_)), float(np.sum(w_ * tq) / np.sum(w_))
    if s_ == "50%":
        ck.close(f"{T2} 50 %: overlap weights symmetric, so the S-learner's target is the ATE 0.5", ow_, 0.5, 1e-6)
    else:
        ck.true(f"{T2} {s_}: overlap weights centred at high X (mean X {xbar:.2f}), target {ow_:.2f} > ATE 0.5",
                xbar > 0.3 and ow_ > 0.6)
# Predict-first answer: treated patients are rare at low X (10 % treated: about 2 % of the treated have X < -1 in the population)
pt_ = 1 / (1 + np.exp(-(ALPHA["10%"] + GAM * xq)))
ck.true(f"{N2} 10 %: under 5 % of the treated have X < −1 (population)", float(np.sum(pt_[xq < -1]) / np.sum(pt_)) < 0.05,
        f"{np.sum(pt_[xq < -1]) / np.sum(pt_):.3f}")

# fresh samples: the claims of the readout and the notes, 60 per setting
print("   (fresh samples: 3 shares x 3 smoothers x 3 sizes x 60 seeds)")
NSEED = 60
fresh = {}
for share in ("10%", "25%", "50%"):
    for sm in ("stiff", "medium", "flexible"):
        for n in (500, 1000, 4000):
            fresh[share, sm, n] = [learners(*draw_np(n, share, 7000 + s), sm) for s in range(NSEED)]


def frac(key, f):
    return float(np.mean([f(o) for o in fresh[key]]))


steep = min(frac((sh, "stiff", n), lambda o: o["slopeT"] > blp + 0.1) for sh in ("10%", "25%", "50%") for n in (500, 1000, 4000))
ck.true(f"{N2} stiff: the T-learner's slope exceeded 0.71 in every fresh sample", steep == 1.0, f"min share {steep:.2f}")
quoted(N2, "the stiff T-learner's slope exceeded 0.71", notes[1])
left = min(frac((sh, sm, n), lambda o: max(o["err"]["Tleft"], o["err"]["DRleft"]) > max(o["err"]["Tright"], o["err"]["DRright"]))
           for sh in ("10%", "25%") for sm in ("medium", "flexible") for n in (500, 1000, 4000))
ck.true(f"{N2} rare treatment, bending smoother: worse error on the left in at least 90 % of samples", left >= 0.90, f"min {left:.2f}")
quoted(N2, "in at least 90 % of samples whenever treatment was rare", notes[1])
tbeats = min(frac((sh, sm, n), lambda o: o["err"]["T"] < o["err"]["DR"]) for sh in ("10%", "25%", "50%")
             for sm in ("medium", "flexible") for n in (500, 1000, 4000))
ck.true(f"{N2} medium/flexible: the T-learner had the smaller error in at least three quarters of fresh samples", tbeats >= 0.75, f"min {tbeats:.2f}")
quoted(N2, "in at least three quarters of fresh samples in every setting", notes[1])
dr_stiff = min(frac((sh, "stiff", n), lambda o: o["err"]["DR"] < o["err"]["T"]) for sh in ("25%", "50%") for n in (1000, 4000))
ck.true(f"{N2} stiff, n >= 1000, 25-50 % treated: DR beats T in at least 85 % of samples (its 'bias protection')", dr_stiff >= 0.85,
        f"min {dr_stiff:.2f}")
s_flat = [np.median([o["err"]["S"] for o in fresh[sh, sm, n]]) for sh in ("10%", "25%", "50%") for sm in ("medium", "flexible") for n in (500, 4000)]
ck.true(f"{T2} 'whose error does not shrink': the S-learner's error stays above 0.7 at every n", min(s_flat) > 0.7, f"min median {min(s_flat):.2f}")
shrink = [np.median([o["err"]["S"] for o in fresh[sh, "medium", 4000]]) / np.median([o["err"]["S"] for o in fresh[sh, "medium", 500]]) for sh in ("10%", "25%", "50%")]
ck.true(f"{T2} ... while 8x the data leaves it within 5 % of its n = 500 value (T and DR shrink)", all(0.95 < r < 1.05 for r in shrink),
        ", ".join(f"{r:.3f}" for r in shrink))
tshr = [np.median([o["err"][k] for o in fresh[sh, "medium", 4000]]) / np.median([o["err"][k] for o in fresh[sh, "medium", 500]]) for sh in ("10%", "25%", "50%") for k in ("T", "DR")]
ck.true(f"{T2} ... and T and DR errors shrink by at least a third from n = 500 to 4000", max(tshr) < 2 / 3, ", ".join(f"{r:.2f}" for r in tshr))
bal = min(frac(("50%", "medium", n), lambda o: o["err"]["T"] < o["err"]["S"] and o["err"]["DR"] < o["err"]["S"]) for n in (500, 1000, 4000))
ck.true(f"{T2} 50 % + medium: T and DR beat S in every fresh sample (the readout's usual branch)", bal == 1.0, f"min {bal:.2f}")
big = [learners(*draw_np(4000, "25%", 9000 + s), "medium")["sconst"] for s in range(40)]
ck.close(f"{N2} S-learner's number is about 0.93 in large samples (mean of 40 samples, n = 4000)", float(np.mean(big)), ow25, 0.04)

# =============================================================================================
# 3. Causal forests and testing heterogeneity
# =============================================================================================
print("\n-- Slide 3: causal forests")
fp = 1 - 0.95 ** 20
ck.close(f"{T3} forking paths: 1 − 0.95^20 = 64 %", 100 * fp, 64, 0.5)
quoted(T3, "is 64 %", body[2])
quoted(N3, "1 − 0.95^20 = 0.64", notes[2])
# Athey & Wager (2019), arXiv:1902.07409 (grf output printed in the paper): transcription checks
AW = dict(n=10391, schools=76, ate=0.247, ate_half=0.040, cal=0.321932, cal_se=0.306738, cal_p=0.294,
          nc=0.634163, nc_se=0.132700, nc_p=1.786e-06, var_ratio=5.82, x1_p=0.00349)
ck.close(f"{N3} clustered calibration: 0.32 / 0.31 gives the printed p = 0.29", 2 * stats.norm.sf(AW["cal"] / AW["cal_se"]), AW["cal_p"], 0.002)
ck.true(f"{N3} unclustered: 0.63 / 0.13 gives p of order 2 x 10^-6",
        1e-6 < 2 * stats.norm.sf(AW["nc"] / AW["nc_se"]) < 3e-6, f"{2 * stats.norm.sf(AW['nc'] / AW['nc_se']):.2e}")
for s_, v, d in [("0.32", AW["cal"], 2), ("0.31", AW["cal_se"], 2), ("0.63", AW["nc"], 2), ("0.13", AW["nc_se"], 2), ("0.29", AW["cal_p"], 2)]:
    ck.true(f"{T3} rounded source number {s_}", f"{v:.{d}f}" == s_)
for s_ in ["10 391 students in 76 schools", "ATE 0.25 (95 % CI ± 0.04)", "**0.32** (SE 0.31, $p = 0.29$)",
           "**0.63** (SE 0.13, $p \\approx 2 \\times 10^{-6}$)"]:
    quoted(T3, s_, body[2])
for s_ in ["0.247 ± 0.040 (95 % CI)", "0.32 with SE 0.31, p = 0.29", "0.63, SE 0.13, p = 1.8 × 10⁻⁶", "5.8 times as variable", "(p = 0.003)"]:
    quoted(N3, s_, notes[2])
ck.true(f"{N3} 5.82 rounds to 5.8; 0.00349 to 0.003; 1.786e-6 to 1.8e-6",
        f"{AW['var_ratio']:.1f}" == "5.8" and f"{AW['x1_p']:.3f}" == "0.003" and f"{AW['nc_p'] * 1e6:.1f}" == "1.8")
ck.true(f"{T3} realdata line cites the source", "Athey & Wager (2019), *Observational Studies* 5(2)" in body[2])

# =============================================================================================
# 4. From tau(x) to a decision: port of esHxPol
# =============================================================================================
print("\n-- Slide 4: policy")
for frag in ["byX.forEach((d, i) => { g += d.psi - c; if (g > best) { best = g; k = i + 1; } });",
             "const rule = d => d.x >= s, hat = d => d.tauDR > c, orc = d => d.tau > c;",
             "Inputs.range([0, 1.5], {value: 0.5, step: 0.05"]:
    quoted(f"{T4} port matches the cell:", frag, body[3])
# the policy slide reuses esHxSim; the meta-learner slide is two slides back (slide order checked above)
quoted(T4, "*Estimating τ(x), live*, two slides back", body[3])
ck.true(f"{T4} no stale 'previous slide' pointer (the slide before is the causal-forest slide)",
        "previous slide" not in body[3] + notes[3])
ck.true(f"{N5} 'previous slide' in the code notes means the policy slide, which comes right before it",
        "the previous slide's learned rule" in notes[4] and "previous slide's DR-learner" not in notes[4])


def policy(o, c):
    x, tau, n = o["x"], o["tau"], len(o["x"])
    order = np.argsort(-x, kind="stable")
    g = np.concatenate([[0.0], np.cumsum(o["psi"][order] - c)])
    k = int(np.argmax(g))                       # first maximum, as the strict ">" in the cell
    treat = np.zeros(n, bool)
    treat[order[:k]] = True
    return dict(ate=float(tau.mean()), all=float(tau.mean() - c), hat=float(np.mean((tau - c) * (o["tauDR"] > c))),
                qhat=float(np.mean(o["tauDR"] > c)), rule=float(np.mean((tau - c) * treat)), qrule=k / n,
                s=float(x[order[k - 1]]) if k > 0 else math.inf, orc=float(np.mean(np.maximum(tau - c, 0))), qorc=float(np.mean(tau > c)))


def pc(v):
    return f"{js_round(100 * v)} %"


pol = {c: policy(d0, c) for c in (0.0, 0.5, 1.0)}
ck.close(f"{N4} the sample's average effect is 0.49", pol[0.5]["ate"], 0.49, 0.005)
P5 = pol[0.5]
ck.true(f"{N4} kappa = 0.5: everyone −0.01; tau-hat rule +0.27 (66 %); 'X ≥ −0.62' +0.28 (65 %); best +0.32 (50 %)",
        (sg(P5["all"], 2), sg(P5["hat"], 2), pc(P5["qhat"]), f"{P5['s']:.2f}", sg(P5["rule"], 2), pc(P5["qrule"]), sg(P5["orc"], 2), pc(P5["qorc"]))
        == ("−0.01", "+0.27", "66 %", "-0.62", "+0.28", "65 %", "+0.32", "50 %"),
        f"{P5['all']:.4f} {P5['hat']:.4f} {P5['qhat']:.3f} {P5['s']:.4f} {P5['rule']:.4f} {P5['qrule']:.3f} {P5['orc']:.4f} {P5['qorc']:.3f}")
P0, P1 = pol[0.0], pol[1.0]
ck.true(f"{N4} kappa = 0: everyone +0.49, tau-hat rule +0.59, learned rule +0.59, best +0.60",
        (sg(P0["all"], 2), sg(P0["hat"], 2), sg(P0["rule"], 2), sg(P0["orc"], 2)) == ("+0.49", "+0.59", "+0.59", "+0.60"))
ck.true(f"{N4} kappa = 1: everyone −0.51, tau-hat rule +0.10, 'X ≥ 0.50' +0.11, best +0.11",
        (sg(P1["all"], 2), sg(P1["hat"], 2), f"{P1['s']:.2f}", sg(P1["rule"], 2), sg(P1["orc"], 2)) == ("−0.51", "+0.10", "0.50", "+0.11", "+0.11"))
for s_ in ["the sample's average effect is 0.49", "treat everyone −0.01; treat if tau-hat > kappa +0.27 (66 % treated); learned rule \"treat if X ≥ −0.62\" +0.28 (65 %); best possible +0.32 (50 %)",
           "everyone +0.49, tau-hat rule +0.59, learned rule +0.59, best +0.60", "everyone −0.51, tau-hat rule +0.10, learned rule \"X ≥ 0.50\" +0.11, best +0.11",
           "(X < −0.55)"]:
    quoted(N4, s_, notes[3])
# identity behind the TOC remark: curve - random line = q * (effect among the top q - average effect)
o_ = d0
ordr = np.argsort(-o_["tauDR"], kind="stable")
for q in (0.2, 0.5, 0.8):
    k = int(q * len(ordr))
    cur = np.sum(o_["tau"][ordr[:k]] - 0.5) / len(ordr)
    toc = q * (np.mean(o_["tau"][ordr[:k]]) - np.mean(o_["tau"]))
    ck.close(f"{N4} uplift curve minus random line = q x TOC(q) at q = {q}", cur - q * (np.mean(o_["tau"]) - 0.5), toc, 1e-12)
# readout branches, mirrored, on every fresh sample and cost
costs = np.round(np.arange(0, 1.5001, 0.05), 2)
viol = {"targeting pays more": 0, "no longer pays": 0}
shown = {"pays-more": 0, "everyone-beats": 0, "still-gains": 0, "few": 0}
for key, os_ in fresh.items():
    for o in os_[:20]:
        for c in costs:
            P = policy(o, c)
            if P["orc"] < max(P["hat"], P["rule"], P["all"], 0) - 1e-12:
                viol["targeting pays more"] += 1
            if P["all"] > 0.005:
                shown["pays-more" if P["hat"] > P["all"] else "everyone-beats"] += 1
            elif P["hat"] > 0 and P["rule"] > 0:
                shown["still-gains"] += 1
                if not P["ate"] <= c + 0.005:
                    viol["no longer pays"] += 1
            else:
                shown["few"] += 1
ck.true(f"{T4} the 'best possible' dot is never beaten (oracle >= every rule, in every sample and cost)", viol["targeting pays more"] == 0)
ck.true(f"{T4} 'no longer pays' appears only when the average effect does not cover kappa", viol["no longer pays"] == 0)
ck.true(f"{T4} every readout branch occurs somewhere in the explored settings", all(v > 0 for v in shown.values()), str(shown))
# claims in the notes, across settings
beat = {}
for key, os_ in fresh.items():
    beat[key] = min(float(np.mean([policy(o, c)["hat"] > policy(o, c)["all"] for o in os_])) for c in (0.5, 0.75, 1.0, 1.25))
mf = min(v for (sh, sm, n), v in beat.items() if sm != "stiff")
st = min(v for (sh, sm, n), v in beat.items() if sm == "stiff")
ck.true(f"{N4} kappa >= average effect: tau-hat rule beats treating everyone in at least 95 % of samples with medium/flexible", mf >= 0.95, f"min {mf:.2f}")
quoted(N4, "in at least 95 % of samples with medium or flexible smoothers", notes[3])
ck.true(f"{N4} ... and in at least 75 % of samples with a stiff smoother", st >= 0.75, f"min {st:.2f}")
quoted(N4, "in at least 75 % of samples with a stiff smoother", notes[3])
lose, rbeat = [], []
for n in (500, 1000):
    for c in (1.0, 1.25):
        P_ = [policy(o, c) for o in fresh["10%", "flexible", n]]
        lose.append(float(np.mean([P["hat"] < 0 for P in P_])))
        rbeat.append(float(np.mean([P["rule"] > P["hat"] for P in P_])))
ck.true(f"{N4} 10 % treated, flexible, n = 500/1000, kappa 1-1.25: the tau-hat rule loses money in more than half of the samples",
        min(lose) > 0.5, ", ".join(f"{v:.2f}" for v in lose))
ck.true(f"{N4} ... and the learned rule beats it in at least three samples out of four", min(rbeat) >= 0.75, ", ".join(f"{v:.2f}" for v in rbeat))
quoted(N4, "loses money in more than half of the samples at kappa = 1 to 1.25, and the simple learned rule beats it in at least three samples out of four", notes[3])

# =============================================================================================
# 5. In code: the truths for the simulated dataset quoted in the notes
# =============================================================================================
print("\n-- Slide 5: code")
g = np.random.default_rng(2026)          # the dataset we ran the code on
Xc = g.uniform(-2, 2, (2000, 5))
ec = 1 / (1 + np.exp(-(ALPHA["25%"] + GAM * Xc[:, 0])))
Tc = (g.uniform(size=2000) < ec).astype(int)
tc = tau_f(Xc[:, 0])
ck.close(f"{N5} true average effect 0.51 in that sample", float(tc.mean()), 0.51, 0.005)
ck.close(f"{N5} 25 % treated in that sample", 100 * Tc.mean(), 25, 1.5)
ck.true(f"{N5} smallest true propensity about 0.02 (grf warns about overlap)", 0.015 < ec.min() < 0.025, f"{ec.min():.4f}")
quoted(N5, "the smallest true one is 0.02 here", notes[4])
for s_ in ["true average effect 0.51 in the sample", "near 0.61, the slope of the best straight line through tau(x)"]:
    quoted(N5, s_, notes[4])
for s_ in ["causal_forest(X, Y, W, num.trees = 2000)", "test_calibration(cf)", "best_linear_projection(cf, A = X[, \"X1\", drop = FALSE])",
           "rank_average_treatment_effect(cf_b, predict(cf_a, X[-half, ])$predictions)", "double_robust_scores(cf)",
           "policy_tree(X, G, depth = 2)", "CausalForestDML(", "discrete_treatment=True, n_estimators=2000, cv=5",
           "cf.effect_interval(X, alpha=0.05)", "cf.ate_, cf.ate_stderr_", "DRLearner(model_propensity="]:
    quoted(T5, s_, body[4])

ck.done()
