#!/usr/bin/env python3
"""Regression suite for the capstone and take-home slides of Section 7 (Comparison and Takeaways) of index.en.qmd.

Slides: "Your turn: you are the analyst", "You are the analyst: estimate, interval, stress test", "You are the
analyst: reveal the truth" (the decision studio, OJS prefix syAn), and "Take-home 1 · LaLonde, by hand",
"Take-home 2 · Does quitting smoking make you gain weight?", "Take-home 3 · Write the target trial first",
"Take-home 4–5 · Choose the design; write the report". Before the slides are integrated into index.en.qmd,
point CAPSTONE_FRAGMENT at the fragment file.

What is checked:
  1. The studio's engine (syAnLib) is ported here: the simulation bit for bit (deckjs mulberry32/randn, same draws
     in the same order), the estimators (logistic Newton fit, clipping, trimming, separate least-squares fits per
     arm, regression/IPW/AIPW for the ATE and ATT, the AIPW per-student SD), the bootstrap (the same multinomial
     resampling stream, 3 warm-started Newton steps) and the reveal's decomposition. The engine's constants in
     the deck text must match the port. (The port was also compared once with the deck's JS run under node: in all
     2,304 (version, set, trim, estimand, estimator) states on the default sample, the estimates, the count outside
     [0.05, 0.95], the largest weight and every reveal number agree to < 1e-10; the bootstrap SEs agree to < 1e-13
     in the 20 states compared. The JS also ran without exceptions or non-finite numbers in all 4,608 states,
     verdicts included.)
  2. The truth: the ATE analytically and the ATT by Gauss-Hermite quadrature (Stein's lemma), each confirmed by a
     2,000,000-draw Monte Carlo of the potential outcomes; the deck's constants ate/att must match.
  3. Roles: each variable's role is derived from the simulation's equations and must match the stage-2 roles,
     and each "why" text must name the matching path.
  4. Every state the controls allow (3 versions x 64 sets x 2 overlap calls x 2 estimands x 3 estimators), on
     the browser's 20,000-student population and on an independent 60,000-student numpy population: each claim
     the feedback makes is checked where it is shown.
  5. Every number in the notes and answer sketches, at the default sample (draw 0).
  6. The take-home numbers, recomputed from data/lalonde.csv and data/nhefs.csv, and the NHEFS numbers against
     Hernan & Robins, What If (version of 19 Aug 2026), sections 12.1-12.3 and 13.3, read in the book.
  7. The deck text: each quoted number, no <select>, an ariaLabel on every Plot, notes on every slide.

Run: cd verify && python3 17_capstone.py      (Python 3.9, numpy, scipy; about 20 s)
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # small matrices: threading only slows numpy down
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import csv  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from deckjs import Checker, mulberry32, randn  # noqa: E402

T_START = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
c = Checker("17 Capstone: you are the analyst; take-home exercises")

TITLES = ["## Your turn: you are the analyst", "## You are the analyst: estimate, interval, stress test",
          "## You are the analyst: reveal the truth", "## Take-home 1 · LaLonde, by hand",
          "## Take-home 2 · Does quitting smoking make you gain weight?", "## Take-home 3 · Write the target trial first",
          "## Take-home 4–5 · Choose the design; write the report"]
NAMES = [t[3:] for t in TITLES]
lab = lambda k, tag="": f"[{NAMES[k]}{' · ' + tag if tag else ''}]"          # noqa: E731

# =============================================================================================================
# 0. The slides: from the deck, or from the fragment before integration
# =============================================================================================================
DECK = os.path.join(HERE, "..", "index.en.qmd")
FRAG = os.environ.get("CAPSTONE_FRAGMENT", "")
with open(DECK, encoding="utf-8") as fh:
    src = fh.read()
if TITLES[0] not in src and FRAG:
    with open(FRAG, encoding="utf-8") as fh:
        src = fh.read()                       # before integration: read the fragment itself
pos = [src.find(t) for t in TITLES]
found = all(p >= 0 for p in pos) and pos == sorted(pos)
c.true(f"{lab(0)} the seven slides are in the deck, in order (or CAPSTONE_FRAGMENT before integration)", found)
if not found:
    c.done()
ends = pos[1:] + [min(x for x in (src.find("\n## ", pos[-1] + 3), src.find("\n# ", pos[-1] + 3), len(src)) if x > 0)]
slides = [src[a:b] for a, b in zip(pos, ends)]
body = [s[:s.find("::: {.notes}")] for s in slides]
notes = [s[s.find("::: {.notes}"):] for s in slides]
flat = lambda s: re.sub(r"\s+", " ", s)                                     # noqa: E731
body, notes = [flat(b) for b in body], [flat(n) for n in notes]
c.true(f"{lab(0)} every slide has speaker notes", all("::: {.notes}" in s for s in slides))
studio = "".join(slides[:3])
m_lib = re.search(r"syAnLib = \{(.*?)\n```", studio, re.S)
c.true(f"{lab(2)} the engine cell syAnLib is present", m_lib is not None)
LIB = m_lib.group(1) if m_lib else ""

MINUS = "−"
sg = lambda v, d=1: (MINUS if round(v, d) < 0 else "+") + f"{abs(v):.{d}f}"   # noqa: E731  like the deck's f()
usd = lambda v: (MINUS if round(v) < 0 else "") + f"${abs(round(v)):,}"      # noqa: E731


def has(label, s, where):
    c.true(f"{label} deck says '{s}'", s in where)


# =============================================================================================================
# 1. Port of syAnLib
# =============================================================================================================
BASE = dict(rho=0.6, y0=62, bG=5, bP=3, sig=5.5, c0=-1, cT=0.6, cY=1.2, hs=2.5)
SCEN = [
    dict(key="A", title="Calculus", ask="ATE", ate=5.0, att=6.44, bound=(0.4, 2),
         roles=["conf", "conf", "prog", "inst", "med", "coll"],
         p=dict(BASE, a0=-0.45, aG=-0.9, aP=-0.5, aI=0, aD=-0.9, aH=0, aU=0.3, pT=0, hT=2, hpre=False, ppost=False,
                bI=8, bD=0, bH=1.2, bU=1.2, tau=2.6, kap=-3)),
    dict(key="B", title="Statistics", ask="ATT", ate=5.0, att=6.22, bound=(0.4, 2),
         roles=["conf", "med", "conf", "inst", "conf", "coll"],
         p=dict(BASE, a0=-0.7, aG=-0.9, aP=0, aI=0.9, aD=-0.9, aH=0.2, aU=0.3, pT=0.8, hT=0, hpre=True, ppost=True,
                bI=6, bD=0, bH=1.2, bU=1.2, tau=2.6, kap=-3.5)),
    dict(key="C", title="Commuters", ask="ATE", ate=1.5, att=2.24, bound=(1, 5),
         roles=["conf", "conf", "prog", "conf", "med", "coll"],
         p=dict(BASE, a0=-0.3, aG=-0.5, aP=-0.4, aI=0, aD=-0.8, aH=0, aU=0.9, pT=0, hT=1, hpre=False, ppost=False,
                bI=8, bD=-2.5, bH=1.2, bU=3, tau=0.3, kap=-2.5)),
]
SHORT = ["GPA", "placement test", "instructor", "distance", "study hours", "internship offer"]
seed_sample = lambda s, k: 2026 + 100 * s + 7 * k                           # noqa: E731
seed_pop = lambda s: 9001 + s                                               # noqa: E731
seed_boot = lambda s, k: 31337 + 100 * s + 7 * k                            # noqa: E731
best = lambda s: [j for j, r in enumerate(s["roles"]) if r in ("conf", "prog")]   # noqa: E731
EST = ["reg", "ipw", "aipw"]


def jsnum(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    return repr(v)


A0 = lab(2, "engine")
has(A0, "const base = {" + ", ".join(f"{k}: {jsnum(v)}" for k, v in BASE.items()) + "};", LIB)
for s in SCEN:
    p = s["p"]
    has(A0, f'{{key: "{s["key"]}", title: "{s["title"]}", ask: "{s["ask"]}", ate: {jsnum(s["ate"])}, att: {jsnum(s["att"])}, '
            f'bound: {{d: {jsnum(s["bound"][0])}, b: {jsnum(s["bound"][1])}}},', LIB)
    has(A0, "roles: [" + ", ".join(f'"{r}"' for r in s["roles"]) + "],", LIB)
    k1 = ["a0", "aG", "aP", "aI", "aD", "aH", "aU", "pT", "hT", "hpre", "ppost"]
    k2 = ["bI", "bD", "bH", "bU", "tau", "kap"]
    has(A0, "p: {...base, " + ", ".join(f"{k}: {jsnum(p[k])}" for k in k1) + ",", LIB)
    has(A0, ", ".join(f"{k}: {jsnum(p[k])}" for k in k2) + "}}", LIB)
for s_ in ["sample: (s, k) => 2026 + 100 * s + 7 * k", "pop: s => 9001 + s", "boot: (s, k) => 31337 + 100 * s + 7 * k",
           'r === "conf" || r === "prog"', "Math.min(0.995, Math.max(0.005, expit(eta)))", "ext = v < 0.05 || v > 0.95",
           "analyze(d, set, trim, [d.Y], w, start, 3)", "if (!(mx > 1e-7)) break;", "logit(Z, p, n, T, w, start, maxIt = 25)",
           "const fragile = (s, est) => est > 0 && s.bound.d * s.bound.b >= est;", "w[Math.floor(r() * n)] += 1",
           "const u = randn(r), g = randn(r), ep = randn(r), ins = r() < 0.5 ? 1 : 0, dz = randn(r), eh = randn(r);",
           "const t = r() < expit(eta) ? 1 : 0;", "p.sig * randn(r);", "r() < expit(p.c0 + p.cT * t + p.cY * (y - 65) / 10)",
           "choices = lyn - bst.out[1][s.ask].aipw", "motivation = s.p.bU * dU",
           "wider = you.out[0].sd[q] / la.out[0].sd[q] - 1"]:
    has(A0, s_, LIB)
for s_ in ["syAnLib.gen(syAnLib.scen[syAnScen], 2000, syAnLib.seeds.sample(syAnScen, syAnDraw))",
           "syAnLib.gen(syAnLib.scen[syAnScen], 20000, syAnLib.seeds.pop(syAnScen))",
           "syAnQ, 200, syAnLib.seeds.boot(syAnScen, syAnDraw), a.beta)", "pct < 2 ?", "pct < 8 ?",
           "Math.abs(r.choices) >= 0.5 ?", "Math.abs(r.choices) >= 0.15 ?", "r.spread < 0.25 ?", "Math.abs(r.bias) > 1.96 * o.se[o.m]",
           "o.nExt > 0.05", "Math.abs(v.delta) >= 0.15", "Math.abs(r.dt) >= 0.15", "Math.abs(r.choices) < 0.15 ?",
           'Math.round(100 * v.wider) >= 1 ?', '"; after trimming, no wider interval"',
           "even with infinite data: more students would not fix that.",
           "Your choices add no noticeable bias: with infinite data your method would land on the truth plus the motivation bias.",
           "const est = r.a.out[0][syAnQ][m], se = r.se[m]", "est - 1.96 * se"]:
    has(lab(1, "cells"), s_, studio)


def gen(s, n, seed):
    """Exact port of syAnLib.gen: same draws, same order."""
    p = s["p"]
    r = mulberry32(seed)
    q = math.sqrt(1 - p["rho"] ** 2)
    X = np.zeros((n, 6))
    T, Y, Yn, U = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    ex = lambda x: 1 / (1 + math.exp(-x))                                    # noqa: E731
    for i in range(n):
        u = randn(r); g = randn(r); ep = randn(r); ins = 1 if r() < 0.5 else 0; dz = randn(r); eh = randn(r)  # noqa: E702
        ppre = p["rho"] * g + q * ep
        hpre = p["hs"] * eh if p["hpre"] else 0
        eta = (p["a0"] + p["aG"] * g + p["aP"] * (0 if p["ppost"] else ppre) + p["aI"] * ins + p["aD"] * dz
               + p["aH"] * hpre + p["aU"] * u)
        t = 1 if r() < ex(eta) else 0
        pp = ppre + p["pT"] * t if p["ppost"] else ppre
        h = hpre if p["hpre"] else p["hT"] * t + p["hs"] * eh
        yn = (p["y0"] + p["bG"] * g + p["bP"] * pp + p["bI"] * ins + p["bD"] * dz + p["bH"] * h
              + t * (p["tau"] + p["kap"] * g) + p["sig"] * randn(r))
        y = yn + p["bU"] * u
        cc = 1 if r() < ex(p["c0"] + p["cT"] * t + p["cY"] * (y - 65) / 10) else 0
        X[i] = (g, pp, ins, dz, h, cc)
        T[i], Y[i], Yn[i], U[i] = t, y, yn, u
    return dict(n=n, X=X, T=T, Y=Y, Yn=Yn, U=U)


def gen_np(s, n, rng, potential=False):
    """The same model with numpy's RNG (independent populations); optionally both potential outcomes."""
    p = s["p"]
    q = math.sqrt(1 - p["rho"] ** 2)
    u, g, ep = rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal(n)
    ins = (rng.random(n) < 0.5).astype(float)
    dz, eh = rng.standard_normal(n), rng.standard_normal(n)
    ppre = p["rho"] * g + q * ep
    hpre = p["hs"] * eh if p["hpre"] else 0 * eh
    eta = (p["a0"] + p["aG"] * g + p["aP"] * (0 if p["ppost"] else ppre) + p["aI"] * ins + p["aD"] * dz
           + p["aH"] * hpre + p["aU"] * u)
    t = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    noise = p["sig"] * rng.standard_normal(n)

    def yn_of(tt):
        pp = ppre + p["pT"] * tt if p["ppost"] else ppre
        h = hpre if p["hpre"] else p["hT"] * tt + p["hs"] * eh
        return pp, h, (p["y0"] + p["bG"] * g + p["bP"] * pp + p["bI"] * ins + p["bD"] * dz + p["bH"] * h
                       + tt * (p["tau"] + p["kap"] * g) + noise)
    if potential:
        return dict(T=t, Y1=yn_of(1.0)[2] + p["bU"] * u, Y0=yn_of(0.0)[2] + p["bU"] * u, G=g)
    pp, h, yn = yn_of(t)
    y = yn + p["bU"] * u
    cc = (rng.random(n) < 1 / (1 + np.exp(-(p["c0"] + p["cT"] * t + p["cY"] * (y - 65) / 10)))).astype(float)
    return dict(n=n, X=np.column_stack([g, pp, ins, dz, h, cc]), T=t, Y=y, Yn=yn, U=u)


def logit(Z, T, w, start=None, max_it=25):
    beta = np.zeros(Z.shape[1]) if start is None else start.copy()
    for _ in range(max_it):
        m = 1 / (1 + np.exp(-(Z @ beta)))
        step = np.linalg.solve(Z.T @ (Z * (w * m * (1 - m))[:, None]), Z.T @ (w * (T - m)))
        beta = beta + step
        if not (np.max(np.abs(step)) > 1e-7):
            break
    return beta


def analyze(d, S, trim, ys, w=None, start=None, max_it=25):
    """Port of syAnLib.analyze."""
    n, T = d["n"], d["T"]
    unweighted = w is None
    w = np.ones(n) if w is None else w
    Z = np.column_stack([np.ones(n)] + [d["X"][:, j] for j in S])
    beta = logit(Z, T, w, start, max_it)
    e = np.clip(1 / (1 + np.exp(-(Z @ beta))), 0.005, 0.995)
    ext = (e < 0.05) | (e > 0.95)
    keep = ~ext if trim else np.ones(n, bool)
    wk = w * keep
    ipw_w = np.where(T == 1, 1 / e, 1 / (1 - e))
    w_max = float(ipw_w[keep].max())
    A1, A0_ = Z.T @ (Z * (wk * T)[:, None]), Z.T @ (Z * (wk * (1 - T))[:, None])
    out = []
    for k, y in enumerate(ys):
        m1 = Z @ np.linalg.solve(A1, Z.T @ (wk * T * y))
        m0 = Z @ np.linalg.solve(A0_, Z.T @ (wk * (1 - T) * y))
        o = e / (1 - e)
        sw, sw1 = wk.sum(), (wk * T).sum()
        psi = m1 - m0 + np.where(T == 1, (y - m1) / e, -(y - m0) / (1 - e))
        phi = np.where(T == 1, y - m0, -o * (y - m0))
        r = {"ATE": {"reg": np.sum(wk * (m1 - m0)) / sw,
                     "ipw": np.sum(wk * T * y / e) / np.sum(wk * T / e)
                     - np.sum(wk * (1 - T) * y / (1 - e)) / np.sum(wk * (1 - T) / (1 - e)),
                     "aipw": np.sum(wk * psi) / sw},
             "ATT": {"reg": np.sum(wk * T * (m1 - m0)) / sw1,
                     "ipw": np.sum(wk * T * y) / sw1 - np.sum(wk * (1 - T) * o * y) / np.sum(wk * (1 - T) * o),
                     "aipw": np.sum(wk * phi) / sw1}}
        if k == 0 and unweighted:
            p1 = sw1 / sw
            r["sd"] = {"ATE": math.sqrt(np.mean((psi[keep] - r["ATE"]["aipw"]) ** 2)),
                       "ATT": math.sqrt(np.mean(((phi[keep] - T[keep] * r["ATT"]["aipw"]) / p1) ** 2))}
        out.append(r)
    return dict(beta=beta, e=e, keep=keep, n_ext=int(ext.sum()), w_max=w_max, out=out)


def boot(d, S, trim, est, B, seed, start):
    """Port of syAnLib.boot: the same resampling stream."""
    r = mulberry32(seed)
    n = d["n"]
    draws = {k: [] for k in EST}
    for _ in range(B):
        w = np.bincount([math.floor(r() * n) for _ in range(n)], minlength=n).astype(float)
        o = analyze(d, S, trim, [d["Y"]], w, start, 3)["out"][0][est]
        for k in EST:
            draws[k].append(o[k])
    return {k: float(np.std(v, ddof=1)) for k, v in draws.items()}


def mask_of(S):
    return sum(1 << j for j in S)


def set_of(mask):
    return [j for j in range(6) if mask >> j & 1]


def grade(role, pick):
    """Mirror of syAnLib.grade: the mark only."""
    if role == "conf":
        return "good" if pick else "bad"
    if role == "prog":
        return "good" if pick else "ok"
    if role == "inst":
        return "ok" if pick else "good"
    return "bad" if pick else "good"


class Pop:
    """All 128 analyses of one population (the browser's memo), with ys = [Y, Yn, U]."""

    def __init__(self, s, d):
        self.s, self.d, self.A = s, d, {}

    def L(self, mask, trim):
        if (mask, trim) not in self.A:
            self.A[mask, trim] = analyze(self.d, set_of(mask), trim, [self.d["Y"], self.d["Yn"], self.d["U"]])
        return self.A[mask, trim]


def reveal(P, q, mask, trim, m, est=None, se=None):
    """Port of syAnLib.reveal (with c.all = true: every variable's flip)."""
    s = P.s
    truth = s["ate"] if s["ask"] == "ATE" else s["att"]
    you, bst = P.L(mask, trim), P.L(mask_of(best(s)), False)
    lyn, dU = you["out"][1][q][m], you["out"][2][q][m]
    choices = lyn - bst["out"][1][s["ask"]]["aipw"]
    motivation = s["p"]["bU"] * dU
    var = []
    for j, role in enumerate(s["roles"]):
        pick = bool(mask >> j & 1)
        la = P.L(mask ^ (1 << j), trim)
        var.append(dict(j=j, role=role, pick=pick, mark=grade(role, pick), delta=lyn - la["out"][1][q][m],
                        wider=you["out"][0]["sd"][q] / la["out"][0]["sd"][q] - 1,
                        dU=(dU, la["out"][2][q][m])))
    ests = [you["out"][1][q][k] for k in EST]
    r = dict(truth=truth, choices=choices, motivation=motivation, dU=dU, lyn=lyn, vars=var,
             dq=0.0 if q == s["ask"] else lyn - you["out"][1][s["ask"]][m], spread=max(ests) - min(ests),
             dt=lyn - P.L(mask, not trim)["out"][1][q][m] if trim else 0.0)
    if est is not None:
        r.update(noise=est - truth - choices - motivation, lo=est - 1.96 * se, hi=est + 1.96 * se,
                 bias=choices + motivation, fragile=est > 0 and s["bound"][0] * s["bound"][1] >= est)
        r["covers"] = r["lo"] <= truth <= r["hi"]
    return r


# =============================================================================================================
# 2. The truth: analytic ATE, quadrature ATT, Monte Carlo
# =============================================================================================================
def truth_quad(s):
    """ATE = tau + indirect effect; ATT = ATE + kap E[G | T = 1], E[G | T=1] by Stein's lemma and Gauss-Hermite."""
    p = s["p"]
    q = math.sqrt(1 - p["rho"] ** 2)
    cG = p["aG"] + (0 if p["ppost"] else p["aP"] * p["rho"])                # eta's loading on G
    v = (cG ** 2 + (0 if p["ppost"] else (p["aP"] * q) ** 2) + p["aD"] ** 2
         + ((p["aH"] * p["hs"]) ** 2 if p["hpre"] else 0) + p["aU"] ** 2)     # variance of eta's Gaussian part
    x, wq = np.polynomial.hermite_e.hermegauss(200)
    wq = wq / wq.sum()
    num = den = 0.0
    for ins in (0, 1):
        f = 1 / (1 + np.exp(-(p["a0"] + p["aI"] * ins + math.sqrt(v) * x)))
        den += 0.5 * np.sum(wq * f)                                         # P(T = 1)
        num += 0.5 * cG * np.sum(wq * f * (1 - f))                         # E[G 1{T=1}] = cG E[expit'(eta)]
    ind = (0 if p["hpre"] else p["bH"] * p["hT"]) + (p["bP"] * p["pT"] if p["ppost"] else 0)
    ate = p["tau"] + ind
    return ate, ate + p["kap"] * num / den, den


T1 = lab(0, "notes")
for si, s in enumerate(SCEN):
    ate, att, pt = truth_quad(s)
    mc = gen_np(s, 2_000_000, np.random.default_rng(100 + si), potential=True)
    dlt = mc["Y1"] - mc["Y0"]
    c.close(f"{lab(0)} version {s['key']}: Monte Carlo ATE (2M draws) = analytic", dlt.mean(), ate, 0.01)
    c.close(f"{lab(0)} version {s['key']}: Monte Carlo ATT (2M draws) = quadrature", dlt[mc["T"] == 1].mean(), att, 0.02)
    c.close(f"{lab(0)} version {s['key']}: deck's constant ate", s["ate"], ate, 1e-9)
    c.close(f"{lab(0)} version {s['key']}: deck's constant att (2 dp)", s["att"], att, 0.005)
    c.true(f"{lab(0)} version {s['key']}: ATT > ATE because weaker students (low GPA) sign up more and gain more",
           att > ate and s["p"]["kap"] < 0 and mc["G"][mc["T"] == 1].mean() < 0)
for s_ in ["true value +5.0 points; the ATT is +6.4", "so the ATT (+6.2; the ATE is +5.0)", "so the ATE (+1.5)"]:
    has(T1, s_, notes[0])

# =============================================================================================================
# 3. Roles from the equations, and the stage-2 texts
# =============================================================================================================
for s in SCEN:
    p = s["p"]
    derived = ["conf" if p["aG"] and p["bG"] else "?",
               ("med" if p["pT"] and p["bP"] else "?") if p["ppost"] else ("conf" if p["aP"] and p["bP"] else "?"),
               "conf" if p["aI"] and p["bI"] else ("prog" if p["bI"] and not p["aI"] else "?"),
               "conf" if p["aD"] and p["bD"] else ("inst" if p["aD"] and not p["bD"] else "?"),
               ("conf" if p["aH"] and p["bH"] else "?") if p["hpre"] else ("med" if p["hT"] and p["bH"] else "?"),
               "coll" if p["cT"] > 0 and p["cY"] > 0 else "?"]               # the offer enters nothing else
    c.true(f"{lab(0)} version {s['key']}: roles derived from the equations = the deck's roles", derived == s["roles"],
           f"{derived} vs {s['roles']}")
    blk = LIB[LIB.find(f'{{key: "{s["key"]}"'):]
    blk = blk[:blk.find("survey:")]
    why = re.findall(r'"((?:[^"\\]|\\.)*)"', blk[blk.find("why: ["):])
    keyw = {"conf": "back door", "prog": "affects only Y", "inst": "affects only T", "med": "→ Y", "coll": "← Y"}
    c.true(f"{lab(0)} version {s['key']}: each 'why' names the path of its role",
           len(why) == 6 and all(keyw[r] in w for r, w in zip(s["roles"], why)), str(why))
    c.true(f"{lab(0)} version {s['key']}: mediators' and colliders' texts start from T",
           all(w.startswith(("tutoring", "it was measured after T", "the centre"))
               for r, w in zip(s["roles"], why) if r in ("med", "coll")))
for s_ in ['["good", "Confounder: adjust", "adjusting closes it"]', '["bad", "Confounder left out", "the back door stays open"]',
           '["ok", "No bias, but noisier", "adjusting would have narrowed the interval"]',
           '["ok", "No bias of its own, but noisier and it slightly amplifies motivation\'s bias: better left out", "adjusting throws away useful variation in T and makes the leftover bias from motivation a little larger"]',
           '["bad", "Mediator: must not adjust", "adjusting blocks part of the effect you want"]',
           '["bad", "Collider: must not adjust", "adjusting opens a non-causal path between T and Y"]']:
    has(f"{lab(0)} grade", s_, LIB)

# =============================================================================================================
# 4. Default samples, browser populations, independent populations
# =============================================================================================================
SAMPLE = [gen(s, 2000, seed_sample(si, 0)) for si, s in enumerate(SCEN)]
POP = [Pop(s, gen(s, 20000, seed_pop(si))) for si, s in enumerate(SCEN)]
BIG = [Pop(s, gen_np(s, 60000, np.random.default_rng(7 + si))) for si, s in enumerate(SCEN)]
for P in POP + BIG:
    for mask in range(64):
        for trim in (False, True):
            P.L(mask, trim)
A4 = lab(2, "all states")
n_states = n_inst = n_inst_narrow = 0
msg_n = [0, 0, 0]
fail = {k: [] for k in ["med", "coll", "conf", "amp", "amp_big", "inst_w", "prog_w", "spread", "msg", "msg_sign",
                        "prog_nobias", "inst_nobias", "msg_small"]}
for si, s in enumerate(SCEN):
    P, Bg = POP[si], BIG[si]
    for mask in range(64):
        for trim in (False, True):
            for q in ("ATE", "ATT"):
                for m in EST:
                    n_states += 1
                    r, rb = reveal(P, q, mask, trim, m), reveal(Bg, q, mask, trim, m)
                    st = (s["key"], mask, trim, q, m)
                    for v, vb in zip(r["vars"], rb["vars"]):
                        if v["role"] == "med" and v["pick"] and not (v["delta"] < -0.15 and vb["delta"] < -0.15):
                            fail["med"].append(st)
                        if v["role"] == "coll" and v["pick"] and not (v["delta"] < 0 and vb["delta"] < 0):
                            fail["coll"].append(st)
                        if v["role"] == "conf" and not v["pick"] and not (abs(v["delta"]) >= 0.15 and abs(vb["delta"]) >= 0.15):
                            fail["conf"].append(st)
                        if v["role"] == "inst" and v["pick"]:
                            n_inst += 1
                            if not abs(v["dU"][0]) > abs(v["dU"][1]):
                                fail["amp"].append(st)
                            if not abs(vb["dU"][0]) > abs(vb["dU"][1]):
                                fail["amp_big"].append(st)
                            if not round(100 * v["wider"]) >= 1:
                                n_inst_narrow += 1
                                if not trim:
                                    fail["inst_w"].append(st)  # the card says "after trimming, no wider interval"

                        if v["role"] == "prog" and not v["pick"] and not round(100 * v["wider"]) >= 1:
                            fail["prog_w"].append(st)
                    # every other decision right: a variable that affects only Y (out) or only T (in) adds no bias
                    others_ok = all(grade(rl, bool(mask >> j & 1)) != "bad" for j, rl in enumerate(s["roles"]))
                    if others_ok and not trim:
                        for v in rb["vars"]:
                            if v["role"] in ("prog", "inst") and v["mark"] == "ok" and abs(v["delta"]) >= 0.15:
                                fail["prog_nobias" if v["role"] == "prog" else "inst_nobias"].append(st)
                    if not r["spread"] < 0.5:
                        fail["spread"].append(st)
                    # the headline message, checked on the independent population (the browser's 20,000 students
                    # are themselves a sample: for IPW with extreme weights their answer is off by up to ~0.5)
                    ac, bc = abs(r["choices"]), rb["choices"]
                    if ac < 0.15:
                        msg_n[0] += 1
                        if not abs(bc) < 0.3:
                            fail["msg"].append(st)
                    elif ac < 0.5:
                        msg_n[1] += 1
                        if not (abs(bc) < 0.8 and abs(bc - r["choices"]) < 0.4):
                            fail["msg_small"].append(st)
                    else:
                        msg_n[2] += 1
                        if not (np.sign(bc) == np.sign(r["choices"]) and abs(bc - r["choices"]) < 0.6):
                            fail["msg_sign"].append(st)
c.true(f"{A4} {n_states} states (3 versions × 64 sets × 2 overlap calls × 2 estimands × 3 estimators)", n_states == 2304)
desc = {"med": "a mediator in the set always lowers the answer (by more than 0.15), on both populations",
        "coll": "a collider in the set always lowers the answer, on both populations",
        "conf": "leaving out a confounder always moves the answer by at least 0.15, on both populations",
        "amp_big": "adding the variable that affects only T always enlarges the motivation bias ('a little larger'), 60,000 students",
        "inst_w": "… and without trimming always widens the interval (the card's '% wider' is at least 1 %)",
        "prog_w": "leaving out the variable that affects only Y always widens the interval (at least 1 %)",
        "prog_nobias": "with every other call right, leaving out the Y-only variable moves the answer < 0.15 (60,000 students)",
        "inst_nobias": "with every other call right, adding the T-only variable moves the answer < 0.15 (60,000 students)",
        "spread": "the three estimators land within 0.5 of each other on infinite data, for every set ('mostly sets the width')",
        "msg": "'no noticeable bias' (|choices| < 0.15) holds on the independent population (|choices| < 0.3)",
        "msg_small": "'a small bias, about X' (0.15 to 0.5): on the independent population |choices| < 0.8, within 0.4 of X",
        "msg_sign": "'moved the answer by X' (≥ 0.5): same sign, within 0.6, on the independent population"}
for k, d_ in desc.items():
    c.true(f"{A4} {d_}", not fail[k], f"{len(fail[k])} failures, e.g. {fail[k][:3]}")
c.true(f"{A4} each of the three headline messages occurs", min(msg_n) > 0, str(msg_n))
c.true(f"{A4} … and on the browser's 20,000 students in at least 99 % of states", len(fail["amp"]) <= 0.01 * n_inst,
       f"{n_inst - len(fail['amp'])} of {n_inst}")
c.true(f"{A4} the 'after trimming, no wider interval' message is needed in some trimmed states only", 0 < n_inst_narrow,
       f"{n_inst_narrow} states")

# Best choices recover truth + motivation, all three estimators, both populations
A5 = lab(2, "best choices")
for si, s in enumerate(SCEN):
    for P, nm in ((POP[si], "20,000"), (BIG[si], "60,000")):
        a = P.L(mask_of(best(s)), False)
        sd = a["out"][0]["sd"][s["ask"]]
        tr = s["ate"] if s["ask"] == "ATE" else s["att"]
        for m in EST:
            z = (a["out"][1][s["ask"]][m] - tr) / (sd / math.sqrt(P.d["n"]))
            c.true(f"{A5} version {s['key']}, {m}, {nm} students: the outcome part (no motivation) recovers the truth "
                   f"{tr} within 3 SE", abs(z) < 3, f"z = {z:.2f}")
        r = reveal(P, s["ask"], mask_of(best(s)), False, "aipw")
        c.true(f"{A5} version {s['key']}, {nm} students: the best set's three estimators agree within 0.25 (card's ✓)",
               r["spread"] < 0.25, f"spread {r['spread']:.3f}")
    rb = reveal(BIG[si], s["ask"], mask_of(best(s)), False, "aipw")
    c.true(f"{lab(1, 'notes')} version {s['key']}: the survey box contains the true strength of motivation "
           f"({s['p']['bU']} points per SD, {rb['dU']:.2f} SD gap after adjustment)",
           s["p"]["bU"] <= s["bound"][1] and 0 < rb["dU"] <= s["bound"][0])
    c.close(f"{lab(1, 'notes')} version {s['key']}: motivation bias = (points per SD) × (SD gap after adjustment), exactly",
            rb["motivation"], s["p"]["bU"] * rb["dU"], 1e-12)

# =============================================================================================================
# 5. Default-sample numbers: slides and notes
# =============================================================================================================
N1, N2, N3 = lab(0, "notes"), lab(1, "notes"), lab(2, "notes")
gaps = []
for si, s in enumerate(SCEN):
    d = SAMPLE[si]
    gap = d["Y"][d["T"] == 1].mean() - d["Y"][d["T"] == 0].mean()
    gaps.append(gap)
    c.true(f"{N1} version {s['key']}: raw gap is positive (the story says 'points more')", gap > 0)
has(N1, f"The raw gap at the default sample is only {sg(gaps[0])} points", notes[0])
has(N1, f"Raw gap at the default sample: {sg(gaps[1])}.", notes[0])
has(N1, f"Raw gap: {sg(gaps[2])}.", notes[0])
c.true(f"{N1} version A: the raw gap is far below the truth (weaker students signed up)", gaps[0] < SCEN[0]["ate"] - 3)

dA = SAMPLE[0]
bA = best(SCEN[0])
ext0 = 100 * analyze(dA, bA, False, [dA["Y"]])["n_ext"] / 2000
ext1 = 100 * analyze(dA, sorted(bA + [3]), False, [dA["Y"]])["n_ext"] / 2000
c.true(f"{N2} version A, best set: fewer than 1 % outside [0.05, 0.95]", ext0 < 1, f"{ext0:.2f} %")
c.true(f"{N2} version A, best set + distance: about 4 %", 3.5 <= ext1 < 4.5, f"{ext1:.2f} %")
has(N2, "fewer than 1 % of students fall outside [0.05, 0.95]", notes[1])
has(N2, "that rises to about 4 %", notes[1])

# Overlap readout: mirror of the three messages on the default samples, all 64 sets
cats = {}
for si, s in enumerate(SCEN):
    for mask in range(64):
        pct = 100 * analyze(SAMPLE[si], set_of(mask), False, [SAMPLE[si]["Y"]])["n_ext"] / 2000
        cats.setdefault("good" if pct < 2 else "some" if pct < 8 else "poor", []).append((s["key"], mask))
c.true(f"{lab(1)} overlap readout: each of its three messages occurs on some default sample", len(cats) == 3,
       ", ".join(f"{k}: {len(v)}" for k, v in cats.items()))
c.true(f"{lab(1)} overlap readout: the best sets of A and C get 'Overlap is good'",
       ("A", mask_of(best(SCEN[0]))) in cats["good"] and ("C", mask_of(best(SCEN[2]))) in cats["good"])
for s_ in ["Overlap is good: almost every student has comparable students in the other group.",
           "Some students were almost certain to sign up, or not to: their weights are large.",
           "Overlap is poor: some students have no comparable counterpart."]:
    has(lab(1), s_, body[1] + slides[1])

# Version A, the quoted states (AIPW, ATE, no trimming, draw 0)
def quoted_state(si, S, q="ATE", m="aipw", trim=False, want_boot=True):
    d = SAMPLE[si]
    a = analyze(d, S, trim, [d["Y"]])
    se = boot(d, S, trim, q, 200, seed_boot(si, 0), a["beta"]) if want_boot else None
    est = a["out"][0][q][m]
    return a, se, est, reveal(POP[si], q, mask_of(S), trim, m, est, se[m] if se else 0.0)


aB, seB, estB, rB = quoted_state(0, bA)
fmt_ci = lambda r: f"[{sg(r['lo'])}, {sg(r['hi'])}]"                       # noqa: E731
has(N2, f"gives an ATE of {sg(estB)} points, 95 % interval {fmt_ci(rB)}", notes[1])
has(N2, f"almost equally wide (bootstrap SEs {min(seB.values()):.2f} to {max(seB.values()):.2f})", notes[1])
has(N3, f"Best set: estimate {sg(estB)} {fmt_ci(rB)} covers the truth {sg(rB['truth'])}; motivation {sg(rB['motivation'])}, "
        f"choices {abs(rB['choices']):.1f}.", notes[2])
c.true(f"{N3} version A best: the interval covers the truth", rB["covers"])
c.close(f"{N3} version A best: the three parts add up to the estimate", rB["truth"] + rB["motivation"] + rB["choices"] + rB["noise"],
        estB, 1e-9)
c.true(f"{N2} versions A and B, best choices: robust (0.4 × 2 = 0.8 points cannot erase the estimate)", not rB["fragile"])
aF, seF, estF, rF = quoted_state(0, list(range(6)))
vH, vC, vD = rF["vars"][4], rF["vars"][5], rF["vars"][3]
has(N3, f"Adjust for everything: {sg(estF)}, the interval misses", notes[2])
c.true(f"{N3} version A, all six: the interval misses", not rF["covers"], fmt_ci(rF))
has(N3, f"study hours (mediator) moves the answer by {sg(vH['delta'])} and the internship offer (collider) by {sg(vC['delta'])}",
    notes[2])
has(N3, f"distance only widens the interval by about {round(100 * vD['wider'])} %", notes[2])
c.true(f"{N3} version A, all six: distance adds no bias of its own (|shift| < 0.15, so the card says only 'wider')",
       abs(vD["delta"]) < 0.15, f"{vD['delta']:.3f}")
aE, _, estE, rE = quoted_state(0, [], want_boot=False)
has(N3, f"Adjust for nothing: {sg(estE)}, choices {sg(rE['choices'])}.", notes[2])
rQ = reveal(POP[0], "ATT", mask_of(bA), False, "aipw")
has(N3, f"Choosing the ATT for the dean's question adds {sg(rQ['dq'])}.", notes[2])
s1 = SCEN[1]
aBB, seBB, estBB, rBB = quoted_state(1, best(s1), q="ATT")
c.true(f"{N2} version B, best choices: robust", not rBB["fragile"], f"estimate {estBB:.2f}")
aC, seC, estC, rC = quoted_state(2, best(SCEN[2]))
has(N3, f"Version C with the best choices: {sg(estC)} {fmt_ci(rC)} against a truth of {sg(rC['truth'])}", notes[2])
has(N3, f"almost all of it motivation ({sg(rC['motivation'])})", notes[2])
c.true(f"{N3} version C best: the interval misses the truth and the verdict is fragile", not rC["covers"] and rC["fragile"])
c.true(f"{N3} version C best: motivation is most of the error", abs(rC["motivation"]) > 0.6 * abs(estC - rC["truth"]))
has(N2, "(strongest case 0.4 × 2 = 0.8 points)", notes[1])
has(N2, f"(1 × 5 = 5 points) lies beyond the curve for an estimate near {sg(estC)}", notes[1])
c.true(f"{N2} version C: 1 × 5 ≥ |estimate| (fragile); A: 0.8 < |estimate| (robust)", 5 >= abs(estC) and 0.8 < abs(estB))
# scorecard, stage 3: trimming is a "~" when the question is the ATE (it changes whose effect is estimated)
has(lab(2), 'line("ok", `<b>Trimmed</b>', body[2])
has(lab(2), ". The question was about ${word[s.ask]}, so trimming traded part of it for smaller weights", body[2])
has(lab(1), "trimming changes whose effect you estimate", body[1])
# negative estimates: motivation only pushes estimates up, so it cannot erase one (no curve, verdict 'robust')
rNeg = reveal(POP[2], "ATE", mask_of(best(SCEN[2])), False, "aipw", est=-0.2, se=0.3)
rPos = reveal(POP[2], "ATE", mask_of(best(SCEN[2])), False, "aipw", est=0.2, se=0.3)
c.true(f"{lab(2)} verdict: a negative estimate is never 'fragile'; a small positive one is (version C)",
       rNeg["fragile"] is False and rPos["fragile"] is True)
has(lab(2), "Motivation pushes estimates up and cannot erase a negative one", body[2])
has(lab(1), "est = raw > 0 ? raw : null;", body[1])
H5 = lab(6)
has(H5, f"scores would be {abs(estC):.1f} points higher had every student been tutored rather than none (95 % CI {rC['lo']:.1f} to {rC['hi']:.1f})", body[6])
print(f"   take-home 5: estimate {estC:.4f}, gap that erases it at 5 points per SD = {abs(estC) / 5:.4f} SD")
c.true(f"{H5} 'about 0.8 SD more motivation, at 5 points per SD, would erase it' (|estimate| / 5 rounds to 0.8)",
       round(abs(estC) / 5, 1) == 0.8, f"{abs(estC) / 5:.3f}")
has(H5, "about 0.8 SD more motivation among the tutored, at 5 points per SD, would erase it", body[6])
has(H5, "the survey allows up to 1 SD × 5 = 5 points", body[6])
has(H5, f"(The truth was {sg(rC['truth'])}.)", body[6])
has(lab(6, "notes"), f"estimate {sg(estC)} [{sg(rC['lo'])}, {sg(rC['hi'])}] with the best choices, when the truth is {sg(rC['truth'])}",
    notes[6])

# =============================================================================================================
# 6a. Take-home 1: LaLonde, from data/lalonde.csv (as code/take_home.R)
# =============================================================================================================
def irls(Z, y, it=60):
    """Logistic MLE by Newton's method on standardized columns (fitted values do not depend on the scaling)."""
    mu_, sd_ = Z[:, 1:].mean(0), Z[:, 1:].std(0)
    Zs = np.column_stack([np.ones(len(y)), (Z[:, 1:] - mu_) / sd_])
    b = np.zeros(Zs.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-(Zs @ b)))
        step = np.linalg.solve(Zs.T @ (Zs * (p * (1 - p))[:, None]) + 1e-12 * np.eye(len(b)), Zs.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return 1 / (1 + np.exp(-(Zs @ b)))


with open(os.path.join(HERE, "..", "data", "lalonde.csv")) as fh:
    rows = list(csv.DictReader(fh))
LS = np.array([r["sample"] for r in rows])
LD = {k: np.array([float(r[k]) for r in rows]) for k in
      ["treat", "age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75", "re78"]}
LD["u74"], LD["u75"] = (LD["re74"] == 0) * 1.0, (LD["re75"] == 0) * 1.0
LD["age2"], LD["educ2"] = LD["age"] ** 2, LD["educ"] ** 2
DEMO = ["age", "educ", "black", "hisp", "married", "nodegree"]
SETS = {"demographics": DEMO, "plus_earnings": DEMO + ["re74", "re75"],
        "flexible": ["age", "age2", "educ", "educ2", "black", "hisp", "married", "nodegree", "re74", "re75", "u74", "u75"]}
OBS = LS != "nsw_control"


def ll_att(idx, cols, y="re78"):
    Z = np.column_stack([np.ones(idx.sum())] + [LD[k][idx] for k in cols])
    t, yy = LD["treat"][idx], LD[y][idx]
    e = irls(Z, t)
    b0 = np.linalg.lstsq(Z[t == 0], yy[t == 0], rcond=None)[0]
    m0 = Z @ b0
    o = e / (1 - e)
    tt, cc = t == 1, t == 0
    return dict(reg=np.mean(yy[tt] - m0[tt]), ipw=yy[tt].mean() - np.sum(o[cc] * yy[cc]) / o[cc].sum(),
                aipw=(np.sum(yy[tt] - m0[tt]) - np.sum(o[cc] * (yy[cc] - m0[cc]))) / tt.sum(), e=e)


def support(idx, cols):
    e = irls(np.column_stack([np.ones(idx.sum())] + [LD[k][idx] for k in cols]), LD["treat"][idx])
    t = LD["treat"][idx] == 1
    keep = t | (e >= e[t].min())
    out = idx.copy()
    out[np.where(idx)[0][~keep]] = False
    return out


H1, H1N = lab(3), lab(3, "notes")
tr, nc, ps = LS == "nsw_treated", LS == "nsw_control", LS == "psid"
bench = LD["re78"][tr].mean() - LD["re78"][nc].mean()
c.close(f"{H1} experimental benchmark ($)", bench, 1794, 0.5)
naive = LD["re78"][tr].mean() - LD["re78"][ps].mean()
c.close(f"{H1} naive difference ($)", naive, -15205, 0.5)
pl_bench = LD["re75"][tr].mean() - LD["re75"][nc].mean()
c.close(f"{H1} placebo benchmark: trainees minus randomized controls, 1975 earnings ($)", pl_bench, 265, 0.5)
res = {}
for nm, cols in SETS.items():
    res[nm, False] = ll_att(OBS, cols)
    sup = support(OBS, cols)
    res[nm, True] = ll_att(sup, cols)
    res[nm, "n"] = int((sup & ps).sum())
e_pe = res["plus_earnings", False]["e"]
t_obs = LD["treat"][OBS] == 1
n_low_c, n_low_t = int((e_pe[~t_obs] < 0.01).sum()), int((e_pe[t_obs] < 0.01).sum())
c.true(f"{H1} 1,952 of the 2,490 PSID men have ê < 0.01 (5 of 185 trainees)", (n_low_c, n_low_t) == (1952, 5),
       f"{n_low_c}, {n_low_t}")
c.true(f"{H1} the common-support rule keeps 1,160 PSID men", res["plus_earnings", "n"] == 1160, str(res["plus_earnings", "n"]))
dem = [res["demographics", False][k] for k in EST]
pe, pes = res["plus_earnings", False], res["plus_earnings", True]
fx = [res["flexible", False][k] for k in EST]
pl = ["age", "educ", "black", "hisp", "married", "nodegree", "re74", "u74"]
plo, pls = ll_att(OBS, pl, "re75"), ll_att(support(OBS, pl), pl, "re75")
quotes = {f"Naive: {usd(naive)}": body[3], f"Demographics alone: {usd(max(dem))} to {usd(min(dem))}": body[3],
          f"{usd(pe['reg'])} (regression), {usd(pe['ipw'])} (IPW), {usd(pe['aipw'])} (AIPW)": body[3],
          f"{n_low_c:,} of the 2,490 PSID men have $\\hat e < 0.01$": body[3],
          f"({res['plus_earnings', 'n']:,} left; all trainees kept, so still the ATT): {usd(pes['reg'])}, {usd(pes['ipw'])}, {usd(pes['aipw'])}": body[3],
          f"the placebo fails**: {usd(max(max(plo[k], pls[k]) for k in EST))} to {usd(min(min(plo[k], pls[k]) for k in EST))}, not +{usd(pl_bench)}": body[3],
          f"The lottery says **+{usd(pl_bench)}**": body[3], f"Trainees vs the 260: **+{usd(bench)}**": body[3],
          f"between {usd(min(dem))} (regression) and {usd(max(dem))} (AIPW)": notes[3],
          f"Adding 1974 and 1975 earnings: {usd(pe['reg'])} regression, {usd(pe['ipw'])} IPW, {usd(pe['aipw'])} AIPW": notes[3],
          f"{n_low_c:,} of 2,490 PSID men have an estimated propensity below 0.01 (and {n_low_t} of the 185 trainees)": notes[3],
          f"leaves {res['plus_earnings', 'n']:,} and brings the three estimators together: {usd(pes['reg'])}, {usd(pes['ipw'])}, {usd(pes['aipw'])}": notes[3],
          f"gives {usd(min(fx))} to {usd(max(fx))} on the full sample": notes[3],
          f"find {usd(plo['reg'])}, {usd(plo['ipw'])} and {usd(plo['aipw'])} on all PSID men, and {usd(pls['reg'])}, {usd(pls['ipw'])} and {usd(pls['aipw'])} with the overlap rule": notes[3],
          f"differed by {usd(pl_bench)} in 1975": notes[3],
          f"(mean 1975 earnings {usd(LD['re75'][tr].mean())} against {usd(LD['re75'][ps].mean())})": notes[3]}
for s_, where in quotes.items():
    has(H1 if where is body[3] else H1N, s_, where)
# Imbens & Xu (2025), JEP 39(4), introduction: "once overlap is ensured, various modern methods yield similar
# estimates ... For the LaLonde datasets, placebo estimates generally do not support the unconfoundedness assumption."
has(H1N, '"generally do not support the unconfoundedness assumption"', notes[3])
c.true(f"{H1} the placebo fails for every estimator, with and without the overlap rule (all below −$1,000)",
       max(plo[k] for k in EST) < -1000 and max(pls[k] for k in EST) < -1000)
c.true(f"{H1} demographics alone: all three estimates negative; with earnings: all positive",
       max(dem) < 0 and min(pe[k] for k in EST) > 0)
# Bootstrap, as take_home.R: resample trainees and PSID men separately, redo the rule, AIPW; 500 resamples
rng = np.random.default_rng(2026)
it_, ic_ = np.where(OBS & tr)[0], np.where(OBS & ps)[0]
cols = SETS["plus_earnings"]
bs = []
saved = {k: v.copy() for k, v in LD.items()}
for _ in range(500):
    ii = np.concatenate([rng.choice(it_, it_.size), rng.choice(ic_, ic_.size)])
    for k in saved:
        LD[k] = saved[k][ii]
    allv = np.ones(ii.size, bool)
    bs.append(ll_att(support(allv, cols), cols)["aipw"])
LD = saved
lo_, hi_ = pes["aipw"] - 1.96 * np.std(bs, ddof=1), pes["aipw"] + 1.96 * np.std(bs, ddof=1)
c.close(f"{H1} bootstrap CI, lower end (R: $307; another 500 resamples agree within $250)", lo_, 307, 250)
c.close(f"{H1} bootstrap CI, upper end (R: $3,798)", hi_, 3798, 250)
has(H1, "AIPW 95 % CI [$307, $3,798]", body[3])

# =============================================================================================================
# 6b. Take-home 2: NHEFS, from data/nhefs.csv, against What If
# =============================================================================================================
with open(os.path.join(HERE, "..", "data", "nhefs.csv")) as fh:
    nrows = list(csv.DictReader(fh))
fl = lambda v: float(v) if v != "" else np.nan                              # noqa: E731
NH = {k: np.array([fl(r[k]) for r in nrows]) for k in nrows[0]}
H2, H2N = lab(4), lab(4, "notes")
cen = ~np.isnan(NH["wt82_71"])
c.true(f"{H2} 1,629 smokers; 1,566 with a 1982 weight", (len(nrows), int(cen.sum())) == (1629, 1566))


def confounders(idx):
    """The book's model: sex, race, age, age², education (factor), intensity, intensity², years, years²,
    exercise (factor), active (factor), wt71, wt71²."""
    g = lambda k: NH[k][idx]                                                 # noqa: E731
    cols = [g("sex"), g("race"), g("age"), g("age") ** 2]
    cols += [(g("education") == v) * 1.0 for v in (2, 3, 4, 5)]
    cols += [g("smokeintensity"), g("smokeintensity") ** 2, g("smokeyrs"), g("smokeyrs") ** 2]
    cols += [(g("exercise") == v) * 1.0 for v in (1, 2)] + [(g("active") == v) * 1.0 for v in (1, 2)]
    cols += [g("wt71"), g("wt71") ** 2]
    return np.column_stack(cols)


A_, Y_ = NH["qsmk"][cen], NH["wt82_71"][cen]
m1, m0 = Y_[A_ == 1].mean(), Y_[A_ == 0].mean()
se_c = math.sqrt(np.var(Y_[A_ == 1], ddof=1) / (A_ == 1).sum() + np.var(Y_[A_ == 0], ddof=1) / (A_ == 0).sum())
sp = math.sqrt(((A_ == 1).sum() - 1) * np.var(Y_[A_ == 1], ddof=1) + ((A_ == 0).sum() - 1) * np.var(Y_[A_ == 0], ddof=1))
se_pool = sp / math.sqrt(len(Y_) - 2) * math.sqrt(1 / (A_ == 1).sum() + 1 / (A_ == 0).sum())
tq = stats.t.ppf(0.975, len(Y_) - 2)
# What If §12.1: "E[Y|A=1] = 4.5 kg ... E[Y|A=0] = 2.0 kg ... 2.5 (95% confidence interval from 1.7 to 3.4)"
for got, want, nm in [(m1, 4.5, "quitters' mean gain"), (m0, 2.0, "non-quitters' mean gain"), (m1 - m0, 2.5, "crude difference"),
                      (m1 - m0 - tq * se_pool, 1.7, "crude CI lower"), (m1 - m0 + tq * se_pool, 3.4, "crude CI upper")]:
    c.close(f"{H2} {nm} (kg), What If §12.1", round(got, 1), want, 1e-9)
age1, age0 = NH["age"][cen][A_ == 1].mean(), NH["age"][cen][A_ == 0].mean()
c.true(f"{H2N} quitters were older: 46 against 43 years (What If Table 12.1: 46.2 vs 42.8)",
       (round(age1), round(age0)) == (46, 43) and (round(age1, 1), round(age0, 1)) == (46.2, 42.8))
c.true(f"{H2} older people gained less weight (negative correlation of age and weight change)",
       np.corrcoef(NH["age"][cen], Y_)[0, 1] < 0)
Xc = confounders(cen)
Zc = np.column_stack([np.ones(len(Y_)), Xc])
e_nh = irls(Zc, A_)
w = np.where(A_ == 1, 1 / e_nh, 1 / (1 - e_nh))
swt = np.where(A_ == 1, A_.mean() / e_nh, (1 - A_.mean()) / (1 - e_nh))
# What If §12.2: weights "range from 1.05 to 16.7, and their mean is 2.00"; §12.3: stabilized "0.33 to 4.30"
c.close(f"{H2} smallest IP weight, §12.2", round(w.min(), 2), 1.05, 1e-9)
c.close(f"{H2} largest IP weight, §12.2", round(w.max(), 1), 16.7, 1e-9)
c.close(f"{H2} mean IP weight, §12.2", round(w.mean(), 2), 2.00, 1e-9)
c.close(f"{H2N} stabilized weights: smallest, §12.3", round(swt.min(), 2), 0.33, 1e-9)
c.close(f"{H2N} stabilized weights: largest, §12.3", round(swt.max(), 2), 4.30, 1e-9)
c.close(f"{H2N} stabilized weights: mean", round(swt.mean(), 2), 1.00, 1e-9)


def wls_hc0(X, y, wt):
    B_ = np.linalg.inv(X.T @ (X * wt[:, None]))
    b = B_ @ (X.T @ (wt * y))
    r = y - X @ b
    V = B_ @ (X.T @ (X * ((wt * r) ** 2)[:, None])) @ B_
    return b[1], math.sqrt(V[1, 1])


Xa = np.column_stack([np.ones(len(Y_)), A_])
b_ipw, se_ipw = wls_hc0(Xa, Y_, w)
# What If §12.2: "θ1 = 3.4 ... 95% confidence interval from 2.4 to 4.5"
for got, want, nm in [(b_ipw, 3.4, "IP weighted effect"), (b_ipw - 1.959964 * se_ipw, 2.4, "robust CI lower"),
                      (b_ipw + 1.959964 * se_ipw, 4.5, "robust CI upper")]:
    c.close(f"{H2} {nm} (kg), §12.2", round(got, 1), want, 1e-9)
# Standardization, What If §13.3: means 5.18 and 1.66, effect 3.5 (95 % CI 2.6, 4.5)
alln = np.ones(len(nrows), bool)
Xall = confounders(alln)


def std_effect(idx_rows):
    Xr, Ar, Yr = Xall[idx_rows], NH["qsmk"][idx_rows], NH["wt82_71"][idx_rows]
    ok = ~np.isnan(Yr)
    D = lambda a: np.column_stack([np.ones(len(Ar)), a, a * Xr[:, 8], Xr])   # noqa: E731  col 8 = smokeintensity
    b = np.linalg.lstsq(D(Ar)[ok], Yr[ok], rcond=None)[0]
    return (D(np.ones(len(Ar))) @ b).mean(), (D(np.zeros(len(Ar))) @ b).mean()


s1_, s0_ = std_effect(np.arange(len(nrows)))
c.close(f"{H2} standardized mean, everyone quits (kg), §13.3", round(s1_, 2), 5.18, 1e-9)
c.close(f"{H2} standardized mean, nobody quits (kg), §13.3", round(s0_, 2), 1.66, 1e-9)
c.close(f"{H2} standardized effect (kg), §13.3", round(s1_ - s0_, 1), 3.5, 1e-9)
rng = np.random.default_rng(1)
bsn = [np.subtract(*std_effect(rng.integers(0, len(nrows), len(nrows)))) for _ in range(1000)]
sdb = np.std(bsn, ddof=1)
c.close(f"{H2} standardization bootstrap CI, lower (book 2.6)", s1_ - s0_ - 1.96 * sdb, 2.6, 0.1)
c.close(f"{H2} standardization bootstrap CI, upper (book 4.5)", s1_ - s0_ + 1.96 * sdb, 4.5, 0.1)


def ols_coef(extra_cols, idx=cen):
    X = np.column_stack([np.ones(idx.sum()), NH["qsmk"][idx], confounders(idx)] + [NH[k][idx] for k in extra_cols])
    return np.linalg.lstsq(X, NH["wt82_71"][idx], rcond=None)[0][1]


c.close(f"{H2N} outcome regression with the 9 confounders (kg)", round(ols_coef([]), 1), 3.5, 1e-9)
c.close(f"{H2} adding 1982 weight wt82 forces the effect to 0.0 kg", ols_coef(["wt82"]), 0.0, 1e-6)
c.close(f"{H2N} adding smkintensity82_71: 3.5 kg either way", round(ols_coef(["smkintensity82_71"]), 1), 3.5, 1e-9)
qq = cen & (NH["qsmk"] == 1)
c.close(f"{H2N} quitters: smkintensity82_71 = −smokeintensity exactly",
        np.max(np.abs(NH["smkintensity82_71"][qq] + NH["smokeintensity"][qq])), 0, 0)
hp = cen & ~np.isnan(NH["price82"])
c.true(f"{H2N} 1,476 with a price", int(hp.sum()) == 1476)
for extra, nm in [([], "without"), (["price82"], "with")]:
    Xp = np.column_stack([np.ones(hp.sum()), confounders(hp)] + [NH[k][hp] for k in extra])
    ep = irls(Xp, NH["qsmk"][hp])
    wp = np.where(NH["qsmk"][hp] == 1, 1 / ep, 1 / (1 - ep))
    bp, _ = wls_hc0(np.column_stack([np.ones(hp.sum()), NH["qsmk"][hp]]), NH["wt82_71"][hp], wp)
    c.close(f"{H2N} IPW on the 1,476, {nm} price82 (kg)", round(bp, 1), 3.5, 1e-9)
for s_ in ["adjusting for it gives exactly **0.0 kg**", "IP weighting: **3.4 kg**, 95 % CI [2.4, 4.5] (weights 1.05 to 16.7, mean 2.00)",
           "Standardization: 5.18 − 1.66 = **3.5 kg**, bootstrap CI [2.6, 4.5]", "Adjusting *raised* the crude 2.5",
           "Quitters gained 4.5 kg on average, the others 2.0: a crude difference of **2.5 kg**", "1,629 adult smokers"]:
    has(H2, s_, body[4])
for s_ in ["crude 2.5 kg [1.7, 3.4]", "nonstabilized weights from 1.05 to 16.7 with mean 2.00, stabilized 0.33 to 4.30 with mean 1.00",
           "standardized means 5.18 and 1.66 kg, difference 3.5", "(3.5 kg on the 1,476 with a price either way)",
           "quitters were older (46 against 43 years on average)", "uses 1,566 smokers with a 1982 weight", "all 1,629 for standardization"]:
    has(H2N, s_, notes[4])
c.true(f"{H2N} the corrected claim 'four years older' is gone", "four years older" not in slides[4])

# =============================================================================================================
# 6c. Take-home 3 and 4: wording that carries a claim
# =============================================================================================================
for s_ in ["Fine Point 12.1", "*American Journal of Epidemiology* 183(8)", "**Time zero**", "| **Eligibility** |"]:
    has(lab(5), s_, body[5])
has(lab(6), "The effect of *winning* (ITT) ÷ (0.70 − 0.10)", body[6])
c.close(f"{lab(6, 'notes')} first stage 0.70 − 0.10 = 0.60", 0.70 - 0.10, 0.6, 1e-12)
has(lab(6, "notes"), "the LATE is the ITT divided by 0.6", notes[6])

# =============================================================================================================
# 7. Deck text: widgets
# =============================================================================================================
c.true(f"{lab(0)} no <select> in the studio", "<select" not in studio)
c.true(f"{lab(0)} every Plot has an ariaLabel", studio.count("Plot.plot(") == studio.count("ariaLabel:") == 3)
c.true(f"{lab(0)} only syAn-prefixed names are defined",
       all(n.startswith("syAn") for n in re.findall(r"^(?:viewof )?([A-Za-z_]\w*) = ", studio, re.M)))
c.true(f"{lab(0)} Predict-first prompts on slides 1 and 3", "**Predict first:**" in body[0] and "**Predict first:**" in body[2])
c.true(f"{lab(3)} case slides have a Roles line in the answer", all("**Roles.**" in body[k] for k in (3, 4)))
print(f"   ({time.time() - T_START:.0f} s)")
c.done()
