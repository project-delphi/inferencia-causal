"""g-methods slides (Section 4, fragment "g-methods"): every number on the three slides and in their notes.

Run:  cd verify && python3 15_g_methods.py             (Python 3.9, numpy, scipy; ~16 s)
Before the slides are integrated into index.en.qmd, point GM_FRAGMENT at the fragment file.

1. The model behind "g-formula and IPW over time, live": a port of esGmModel gives the population value of each
   estimator (naive always-vs-never, adjust-for-L standardization, g-formula, IPW). It is checked on every slider
   state (3,042) against an independent derivation from the joint law of (U, T1, L, T2) and the do-intervention,
   and against a 2-million-patient Monte Carlo at the default and every suggested setting.
2. The readout: a mirror of its branching. Each "is right", "is too low", "is only slightly low", "mediator",
   "collider" and "IPW's dots spread more" message is checked in every state where it appears.
3. The dots: a port of esGmRun that makes the same draws in the same order (mulberry32 seed 2000, 40 studies of
   1,000 patients) reproduces the SDs and largest weights in the notes. Every patient uses exactly six draws, so
   the same stream also drives a vectorized run over all 3,042 states, which checks the dots-based claims
   (g-formula and IPW centred on the truth; the "IPW spreads more" clause) everywhere.
4. The by-hand numbers in the notes, Hernán & Robins' Table 20.1 (What If), the MACS and HIV-CAUSAL numbers.
5. Slide 3's R and Python code, run on one simulated study, reproduce the port's g-formula and IPW estimates
   (only if Rscript, or a python3 with scikit-learn, is on the PATH; otherwise skipped and reported).
The widget's JavaScript (the fragment's own cells) was also run under node: population values on all 3,042 states
agree with this port to 4e-15 and every dot at the six noted settings to 2e-13; one update takes about 15 ms.
"""
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from deckjs import Checker, expit, mulberry32, randn  # noqa: E402

ck = Checker("15 g-methods (Section 4: treatment-confounder feedback, g-formula and IPW over time)")
T1, T2, T3 = "[Treatment over time]", "[g-methods, live]", "[The g-methods family]"
N1, N2, N3 = (t[:-1] + " · notes]" for t in (T1, T2, T3))
DECK = os.path.join(HERE, "..", "index.en.qmd")
FRAG = os.environ.get("GM_FRAGMENT", "")
TITLE = "## When treatment changes over time: treatment–confounder feedback"
with open(DECK, encoding="utf-8") as fh:
    src = fh.read()
if TITLE not in src and FRAG:
    with open(FRAG, encoding="utf-8") as fh:
        src = fh.read()                       # before integration: read the fragment itself
start = src.find(TITLE)
ck.true(f"{T1} slides found (deck, or GM_FRAGMENT before integration)", start >= 0)
if start < 0:
    ck.done()
end = src.find("## Recap: Classical estimation", start)
block = src[start:end if end > 0 else len(src)]
s1, s2, s3 = re.split(r"\n## ", block)[:3]
ck.true(f"{T1} the three slides are in order",
        s2.startswith("g-formula and IPW over time, live") and s3.startswith("The g-methods family"))
notes = {k: v[v.find("::: {.notes}"):] for k, v in (("s1", s1), ("s2", s2), ("s3", s3))}
for k, v in (("s1", s1), ("s2", s2), ("s3", s3)):
    ck.true(f"[{k}] slide has a notes block", "::: {.notes}" in v)


def quoted(tag, s, where):
    ck.true(f"{tag} deck quotes '{s}'", s in where)


def sgn(v, d=1):
    """A number as the notes write it: Unicode minus, d decimals."""
    t = f"{abs(v):.{d}f}"
    return ("−" if v < 0 and float(t) != 0 else "") + t


# =============================================================================================
# 0. The port must match the deck's code
# =============================================================================================
for frag in ["expit(1 - a * t1 + g * (2 * u - 1))", "expit(b * (2 * l - 1))",
             "50 - 20 * g * u + (works ? 4 * t1 + 4 * t2 - 15 * l : 0)",
             "esGmRun = (m, R = 40, n = 1000, seed = 2000)",
             "const u = rng() < 0.5 ? 1 : 0, t1 = rng() < 0.5 ? 1 : 0;",
             "const l = rng() < m.pL(t1, u) ? 1 : 0, t2 = rng() < m.pT2(l) ? 1 : 0;",
             "S[k] += m.mY(u, t1, l, t2) + 10 * randn(rng);",
             "const x = [1, t1, l, t1 * l, t2]", "const adj = c[1] + c[4] + c[3] * qAll;",
             "const gf = c[1] + c[4] + c[2] * (q[1] - q[0]) + c[3] * q[1];",
             "const x = [1, t1, l]", "for (let it = 0; it < 30; it++)",
             "return 1 / ((t1 ? p1 : 1 - p1) * (t2 ? e : 1 - e));",
             "b >= 2 && sI > 1.15 * sG", "Math.abs(v - m.truth) < 0.5",
             "Inputs.range([lo, hi], {value, step: 0.25, label})",
             "esGmM = esGmModel(esGmAD, esGmBD, esGmGD, esGmWorks)", "esGmS = esGmRun(esGmM)"]:
    ck.true(f"{T2} port matches deck code: {frag[:60]}", frag in s2)
# the readout's messages, as mirrored in section 2 (edit both together)
for msg in ["every method is right", "is right: with the doctors' rule at 0, the visit-2 drug is a coin flip.",
            "doctors treat low CD4, and low-CD4 patients do worse anyway (confounding)",
            "is right: the visit-1 drug does not move CD4, so L is a plain confounder.",
            "it hides the benefit that runs through CD4 (mediator) and makes visit-1 patients look frailer (collider)",
            "at equal CD4, patients treated at visit 1 are frailer (collider)",
            '"it hides the benefit that runs through CD4 (mediator)"', "a small bias at these settings",
            "is too low by", "The <b>g-formula</b> and <b>IPW</b> are right",
            "the rare patients who defied the doctors' rule count as up to ${Math.round(esGmS.wmax)} each",
            "**Predict first:** which rows will sit on the true effect, 0?",
            "why is *adjust for L* short?", "which row is fixed?", "whose dots spread?"]:
    ck.true(f"{T2} readout / prompt text mirrored here: '{msg[:58]}'", msg in s2)
sl = re.findall(r'viewof esGm(\w) = esGmSlider\(([\d.]+), ([\d.]+), ([\d.]+), "([^"]+)"\)', s2)
ck.true(f"{T2} three sliders: protects CD4 0-3 (2), doctors 0-3 (1.5), frailty 0-2 (1.5)",
        [(k, float(lo), float(hi), float(v)) for k, lo, hi, v, _ in sl]
        == [("A", 0, 3, 2), ("B", 0, 3, 1.5), ("G", 0, 2, 1.5)], str(sl))
ck.true(f"{T2} drug-works toggle starts off", 'Inputs.toggle({label: "The drug works", value: false})' in s2)
A_GRID = np.arange(0, 3.0001, 0.25)
B_GRID = np.arange(0, 3.0001, 0.25)
G_GRID = np.arange(0, 2.0001, 0.25)
STATES = [(a, b, g, w) for a in A_GRID for b in B_GRID for g in G_GRID for w in (False, True)]
ck.true(f"{T2} 13 x 13 x 9 x 2 = 3,042 slider states", len(STATES) == 3042)
DEFAULT = (2.0, 1.5, 1.5, False)


# =============================================================================================
# 1. Population values: port of esGmModel, and an independent derivation
# =============================================================================================
def model(a, b, g, works):
    """Port of esGmModel (same formulas, same order of operations)."""
    pL = lambda t1, u: expit(1 - a * t1 + g * (2 * u - 1))
    pT2 = lambda l: expit(b * (2 * l - 1))
    mY = lambda u, t1, l, t2: 50 - 20 * g * u + ((4 * t1 + 4 * t2 - 15 * l) if works else 0)
    P, M = {}, {}
    for t1 in (0, 1):
        for l in (0, 1):
            for t2 in (0, 1):
                p = s = 0.0
                for u in (0, 1):
                    q = 0.25 * (pL(t1, u) if l else 1 - pL(t1, u)) * (pT2(l) if t2 else 1 - pT2(l))
                    p += q
                    s += q * mY(u, t1, l, t2)
                P[t1, l, t2], M[t1, l, t2] = p, s / p
    pLt = lambda l, t1: 2 * (P[t1, l, 0] + P[t1, l, 1])
    pLall = lambda l: (pLt(l, 0) + pLt(l, 1)) / 2

    def arm(t1, t2, w):
        sw = sy = 0.0
        for l in (0, 1):
            v = P[t1, l, t2] * w(l)
            sw += v
            sy += v * M[t1, l, t2]
        return sy / sw

    po = lambda t1, t2: sum(0.5 * (pL(t1, u) * mY(u, t1, 1, t2) + (1 - pL(t1, u)) * mY(u, t1, 0, t2)) for u in (0, 1))
    return dict(pL=pL, pT2=pT2, mY=mY, P=P, M=M, pLt=pLt, pLall=pLall,
                truth=po(1, 1) - po(0, 0),
                naive=arm(1, 1, lambda l: 1) - arm(0, 0, lambda l: 1),
                adj=sum((M[1, l, 1] - M[0, l, 0]) * pLall(l) for l in (0, 1)),
                gf=sum(M[1, l, 1] * pLt(l, 1) - M[0, l, 0] * pLt(l, 0) for l in (0, 1)),
                ipw=arm(1, 1, lambda l: 1 / (0.5 * pT2(l))) - arm(0, 0, lambda l: 1 / (0.5 * (1 - pT2(l)))))


def independent(a, b, g, works):
    """Same quantities from the joint array p[u, t1, l, t2] and the structural equations (numpy)."""
    u, t1, l, t2 = np.meshgrid([0, 1], [0, 1], [0, 1], [0, 1], indexing="ij")
    pl1 = 1 / (1 + np.exp(-(1 - a * t1 + g * (2 * u - 1))))
    pt21 = 1 / (1 + np.exp(-b * (2 * l - 1)))
    joint = 0.5 * 0.5 * np.where(l == 1, pl1, 1 - pl1) * np.where(t2 == 1, pt21, 1 - pt21)
    ey = 50 - 20 * g * u + (4 * t1 + 4 * t2 - 15 * l if works else 0 * u)
    cond = lambda mask: (joint * ey * mask).sum() / (joint * mask).sum()
    # truth: intervene on both treatments; L keeps its own mechanism given the set T1 and U
    do = lambda s1, s2: sum(0.5 * sum(
        (pl if lv else 1 - pl) * (50 - 20 * g * uv + ((4 * s1 + 4 * s2 - 15 * lv) if works else 0))
        for lv in (0, 1) for pl in [1 / (1 + math.exp(-(1 - a * s1 + g * (2 * uv - 1))))]) for uv in (0, 1))
    truth = do(1, 1) - do(0, 0)
    naive = cond((t1 == 1) & (t2 == 1)) - cond((t1 == 0) & (t2 == 0))
    pl_marg = [(joint * (l == lv)).sum() for lv in (0, 1)]
    pl_t1 = [[(joint * (l == lv) * (t1 == tv)).sum() / (joint * (t1 == tv)).sum() for lv in (0, 1)] for tv in (0, 1)]
    mu = {(tv, lv, sv): cond((t1 == tv) & (l == lv) & (t2 == sv)) for tv in (0, 1) for lv in (0, 1) for sv in (0, 1)}
    adj = sum((mu[1, lv, 1] - mu[0, lv, 0]) * pl_marg[lv] for lv in (0, 1))
    gf = sum(mu[1, lv, 1] * pl_t1[1][lv] - mu[0, lv, 0] * pl_t1[0][lv] for lv in (0, 1))
    # IPW: Horvitz-Thompson means with the true weights 1 / [P(T1) P(T2 | L)] (no normalization needed)
    w = 1 / (0.5 * np.where(t2 == 1, pt21, 1 - pt21))
    ht = lambda s1, s2: (joint * w * ey * ((t1 == s1) & (t2 == s2))).sum()
    ipw = ht(1, 1) - ht(0, 0)
    return dict(truth=truth, naive=naive, adj=adj, gf=gf, ipw=ipw, mu=mu, pl_t1=pl_t1)


POP = {s: model(*s) for s in STATES}
dev = {k: 0.0 for k in ("truth", "naive", "adj", "gf", "ipw")}
for s in STATES:
    ind = independent(*s)
    for k in dev:
        dev[k] = max(dev[k], abs(POP[s][k] - ind[k]))
for k, v in dev.items():
    ck.true(f"{T2} port of esGmModel = independent derivation for '{k}' on all 3,042 states", v < 1e-9, f"max diff {v:.1e}")
gfgap = max(abs(POP[s]["gf"] - POP[s]["truth"]) for s in STATES)
ipgap = max(abs(POP[s]["ipw"] - POP[s]["truth"]) for s in STATES)
ck.true(f"{T2} g-formula = truth on every state", gfgap < 1e-9, f"max |gf - truth| {gfgap:.1e}")
ck.true(f"{T2} IPW = truth on every state", ipgap < 1e-9, f"max |ipw - truth| {ipgap:.1e}")
fin = all(math.isfinite(POP[s][k]) for s in STATES for k in dev)
ck.true(f"{T2} every population value is finite", fin)
# Notes: with the drug working, truth = 8 + 15 x [P(L=1 | do T1=0) - P(L=1 | do T1=1)] (frailty cancels)
gap8 = max(abs(POP[s]["truth"] - (8 + 15 * 0.5 * sum(POP[s]["pL"](0, u) - POP[s]["pL"](1, u) for u in (0, 1))))
           for s in STATES if s[3])
ck.true(f"{N2} drug on: true effect = 8 + 15 x (drop in P(low CD4)) on every state", gap8 < 1e-9, f"{gap8:.1e}")
zero = max(abs(POP[s]["truth"]) for s in STATES if not s[3])
ck.true(f"{T2} drug off: true effect is 0 on every state (Predict first: 'true effect 0')", zero < 1e-12)


# =============================================================================================
# 2. The readout: mirror of its branching, checked in every state where each message appears
# =============================================================================================
def readout(a, b, g, w):
    """Which messages the readout shows (keys), as in the deck's cell; dots-based clause handled in section 3."""
    m = POP[a, b, g, w]
    if g == 0 and not w:
        return {"all right"}
    out = set()
    out.add("naive right" if b == 0 else ("naive slight" if abs(m["naive"] - m["truth"]) < 0.5 else "naive low"))
    if a == 0:
        out.add("adj right")
    else:
        out.add("adj slight" if abs(m["adj"] - m["truth"]) < 0.5 else "adj low")
        out.add("adj med+col" if g > 0 and w else ("adj col" if g > 0 else "adj med"))
    out.add("g right")
    return out


def frail_given(m, t1, l):
    """P(U = 1 | T1 = t1, L = l)."""
    p1, p0 = m["pL"](t1, 1), m["pL"](t1, 0)
    return (p1 if l else 1 - p1) / ((p1 if l else 1 - p1) + (p0 if l else 1 - p0))


seen, bad = {}, {}
for s in STATES:
    a, b, g, w = s
    m = POP[s]
    tr = m["truth"]
    for key in readout(*s):
        seen[key] = seen.get(key, 0) + 1
        ok = True
        if key == "all right":
            ok = all(abs(m[k]) < 1e-9 for k in ("truth", "naive", "adj", "gf", "ipw"))
        elif key == "naive right":
            ok = abs(m["naive"] - tr) < 1e-9 and abs(m["pT2"](0) - 0.5) < 1e-12 and abs(m["pT2"](1) - 0.5) < 1e-12
        elif key in ("naive low", "naive slight"):
            # "doctors give the visit-2 drug to patients with low CD4, who do worse anyway"
            worse = all(m["M"][t1, 1, t2] < m["M"][t1, 0, t2] for t1 in (0, 1) for t2 in (0, 1))
            ok = m["naive"] < tr and m["pT2"](1) > m["pT2"](0) and worse
            ok = ok and ((tr - m["naive"] >= 0.5) == (key == "naive low"))
            if key == "naive slight":
                ok = ok and tr - m["naive"] >= 0.005          # never prints "(−0.00)"
        elif key == "adj right":
            ok = abs(m["adj"] - tr) < 1e-9
        elif key in ("adj low", "adj slight"):
            ok = m["adj"] < tr and ((tr - m["adj"] >= 0.5) == (key == "adj low"))
            if key == "adj slight":
                ok = ok and tr - m["adj"] >= 0.005
        elif key in ("adj med+col", "adj col", "adj med"):
            # split the bias into the part from frailty (collider) and the part from the drug's effect (mediator):
            # the adj estimand is linear in E[Y | U, T1, L, T2], whose two terms are 50 - 20gU and the drug's effect
            off = POP[a, b, g, False]
            col = off["adj"] - off["truth"]
            med = (m["adj"] - m["truth"]) - col
            frailer = all(frail_given(m, 1, l) > frail_given(m, 0, l) for l in (0, 1))
            if key == "adj med+col":
                ok = col < 0 and med < 0 and frailer
            elif key == "adj col":
                ok = col < 0 and abs(med) < 1e-9 and frailer
            else:
                ok = med < 0 and abs(col) < 1e-12
        elif key == "g right":
            ok = abs(m["gf"] - tr) < 1e-9 and abs(m["ipw"] - tr) < 1e-9
        if not ok:
            bad.setdefault(key, []).append(s)
for key in ["all right", "naive right", "naive low", "naive slight", "adj right", "adj low", "adj slight",
            "adj med+col", "adj col", "adj med", "g right"]:
    ck.true(f"{T2} readout '{key}' is true in all {seen.get(key, 0)} states where it appears",
            seen.get(key, 0) > 0 and key not in bad, str(bad.get(key, [])[:3]))
# structural conditions quoted in the notes and the fragment header
nz = [s for s in STATES if not (s[2] == 0 and not s[3])]
ck.true(f"{N2} naive is unbiased iff doctors' rule = 0 (when frailty or the drug is on)",
        all((abs(POP[s]["naive"] - POP[s]["truth"]) < 1e-9) == (s[1] == 0) for s in nz))
ck.true(f"{N2} adjust-for-L is unbiased iff protects CD4 = 0 (when frailty or the drug is on)",
        all((abs(POP[s]["adj"] - POP[s]["truth"]) < 1e-9) == (s[0] == 0) for s in nz))
ck.true(f"{N2} adjust-for-L at frailty 0, drug on = 8 exactly (the two direct effects), any a and b",
        all(abs(POP[s]["adj"] - 8) < 1e-9 for s in STATES if s[2] == 0 and s[3]))


# =============================================================================================
# 3. The dots: exact port of esGmRun, and the same stream vectorized over every state
# =============================================================================================
def solve_lin(A, b):
    """Port of the deck's solveLin (Gauss-Jordan, partial pivoting), same order of operations."""
    n = len(b)
    M = [list(r) + [b[i]] for i, r in enumerate(A)]
    for c in range(n):
        p = c
        for r in range(c + 1, n):
            if abs(M[r][c]) > abs(M[p][c]):
                p = r
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [r[n] / r[i] for i, r in enumerate(M)]


CELLS = [(t1, l, t2) for t1 in (0, 1) for l in (0, 1) for t2 in (0, 1)]       # d3.cross order
cid = lambda t1, l, t2: 4 * t1 + 2 * l + t2


def fit_cells(N, S, n, keep_w=False):
    """Everything esGmRun does after the patients are drawn (one study), same operations, same order."""
    def cnt(f):
        s = 0
        for c in CELLS:
            if f(*c):
                s += N[cid(*c)]
        return s

    def tot(f):
        s = 0.0
        for c in CELLS:
            if f(*c):
                s += S[cid(*c)]
        return s

    naive = tot(lambda t1, l, t2: t1 and t2) / cnt(lambda t1, l, t2: t1 and t2) \
        - tot(lambda t1, l, t2: not t1 and not t2) / cnt(lambda t1, l, t2: not t1 and not t2)
    A = [[0.0] * 5 for _ in range(5)]
    bv = [0.0] * 5
    for t1, l, t2 in CELLS:
        x, k = [1, t1, l, t1 * l, t2], cid(t1, l, t2)
        for j in range(5):
            bv[j] += x[j] * S[k]
            for h in range(5):
                A[j][h] += N[k] * x[j] * x[h]
    c = solve_lin(A, bv)
    q = [cnt(lambda t1, l, t2, t=t: t1 == t and l) / cnt(lambda t1, l, t2, t=t: t1 == t) for t in (0, 1)]
    q_all = cnt(lambda t1, l, t2: l) / n
    adj = c[1] + c[4] + c[3] * q_all
    gf = c[1] + c[4] + c[2] * (q[1] - q[0]) + c[3] * q[1]
    d = [0.0, 0.0, 0.0]
    for _ in range(30):
        H = [[0.0] * 3 for _ in range(3)]
        gr = [0.0] * 3
        for t1 in (0, 1):
            for l in (0, 1):
                x, nn = [1, t1, l], N[cid(t1, l, 0)] + N[cid(t1, l, 1)]
                p = expit(d[0] + d[1] * t1 + d[2] * l)
                for j in range(3):
                    gr[j] += x[j] * (N[cid(t1, l, 1)] - nn * p)
                    for h in range(3):
                        H[j][h] += nn * p * (1 - p) * x[j] * x[h]
        step = solve_lin(H, gr)
        d = [v + step[j] for j, v in enumerate(d)]
        if max(abs(v) for v in step) < 1e-10:
            break
    p1 = cnt(lambda t1, l, t2: t1) / n

    def w(t1, l, t2):
        e = expit(d[0] + d[1] * t1 + d[2] * l)
        return 1 / ((p1 if t1 else 1 - p1) * (e if t2 else 1 - e))

    wmax, wcell = max((w(*c), c) for c in CELLS if N[cid(*c)] > 0)
    hajek = lambda t1, t2: (w(t1, 0, t2) * S[cid(t1, 0, t2)] + w(t1, 1, t2) * S[cid(t1, 1, t2)]) \
        / (w(t1, 0, t2) * N[cid(t1, 0, t2)] + w(t1, 1, t2) * N[cid(t1, 1, t2)])
    out = dict(naive=naive, adj=adj, gf=gf, ipw=hajek(1, 1) - hajek(0, 0), wmax=wmax, wcell=wcell, d=d, p1=p1)
    if keep_w:
        out["w"] = w
    return out


def run(m, R=40, n=1000, seed=2000, keep=False):
    """Port of esGmRun: same draws in the same order (u, t1, l, t2, then randn's two uniforms), same arithmetic."""
    rng = mulberry32(seed)
    studies, patients = [], []
    for r in range(R):
        N, S = [0] * 8, [0.0] * 8
        for _ in range(n):
            u = 1 if rng() < 0.5 else 0
            t1 = 1 if rng() < 0.5 else 0
            l = 1 if rng() < m["pL"](t1, u) else 0
            t2 = 1 if rng() < m["pT2"](l) else 0
            k = cid(t1, l, t2)
            y = m["mY"](u, t1, l, t2) + 10 * randn(rng)
            N[k] += 1
            S[k] += y
            if keep and r == 0:
                patients.append((t1, l, t2, y))
        studies.append(fit_cells(N, S, n, keep_w=keep and r == 0))
    return studies, patients


def deviation(v):
    """d3.deviation: sample SD (n - 1)."""
    return float(np.std(np.asarray(v, float), ddof=1))


def summary(studies):
    est = {k: [s[k] for s in studies] for k in ("naive", "adj", "gf", "ipw")}
    return dict(sd={k: deviation(v) for k, v in est.items()}, mean={k: float(np.mean(v)) for k, v in est.items()},
                wmax=max(s["wmax"] for s in studies))


SETTINGS = {"default": DEFAULT, "try1 drug on": (2.0, 1.5, 0.0, True), "try1 frailty back": (2.0, 1.5, 1.5, True),
            "try2 protects 0": (0.0, 1.5, 1.5, False), "try2 doctors 0": (2.0, 0.0, 1.5, False),
            "try3 doctors 3": (2.0, 3.0, 1.5, False)}
EXACT = {}
for name, st in SETTINGS.items():
    st_studies, st_pat = run(POP[st], keep=(name == "default"))
    EXACT[name] = (st_studies, summary(st_studies), st_pat)

# The stream: every patient uses exactly 6 draws unless randn's first uniform is exactly 0 (never, checked here)
rng = mulberry32(2000)
STREAM = np.array([rng() for _ in range(40 * 1000 * 6)]).reshape(40, 1000, 6)
ck.true(f"{T2} each patient uses exactly six draws (no zero uniform in randn), so one stream serves every state",
        bool((STREAM[:, :, 4] > 0).all()))
Z = np.sqrt(-2 * np.log(STREAM[:, :, 4])) * np.cos(2 * np.pi * STREAM[:, :, 5])
UU = (STREAM[:, :, 0] < 0.5).astype(int)
TT1 = (STREAM[:, :, 1] < 0.5).astype(int)


CX = np.array(CELLS, float)                                   # rows (t1, l, t2), in cell-id order
XO = np.column_stack([np.ones(8), CX[:, 0], CX[:, 1], CX[:, 0] * CX[:, 1], CX[:, 2]])   # Y ~ T1 * L + T2
GRP = np.array([[1, t1, l] for t1 in (0, 1) for l in (0, 1)], float)                    # T2 ~ T1 + L groups


def fit_batch(N, S, n=1000):
    """The same fits as fit_cells, for all studies at once (numpy; equal to fit_cells to ~1e-12)."""
    N, S = np.asarray(N, float), np.asarray(S, float)
    cell = lambda t1, l, t2: 4 * t1 + 2 * l + t2
    naive = (S[:, 5] + S[:, 7]) / (N[:, 5] + N[:, 7]) - (S[:, 0] + S[:, 2]) / (N[:, 0] + N[:, 2])
    A = np.einsum("rk,kj,kh->rjh", N, XO, XO)
    c = np.linalg.solve(A, (S @ XO)[:, :, None])[:, :, 0]
    q = [(N[:, 4 * t + 2] + N[:, 4 * t + 3]) / N[:, 4 * t:4 * t + 4].sum(1) for t in (0, 1)]
    q_all = N[:, [2, 3, 6, 7]].sum(1) / n
    adj = c[:, 1] + c[:, 4] + c[:, 3] * q_all
    gf = c[:, 1] + c[:, 4] + c[:, 2] * (q[1] - q[0]) + c[:, 3] * q[1]
    nn = np.stack([N[:, 2 * g] + N[:, 2 * g + 1] for g in range(4)], 1)       # groups (t1, l) = 00, 01, 10, 11
    n1 = np.stack([N[:, 2 * g + 1] for g in range(4)], 1)
    d = np.zeros((len(N), 3))
    for _ in range(30):
        p = 1 / (1 + np.exp(-(d @ GRP.T)))
        gr = (n1 - nn * p) @ GRP
        H = np.einsum("rg,gj,gh->rjh", nn * p * (1 - p), GRP, GRP)
        step = np.linalg.solve(H, gr[:, :, None])[:, :, 0]
        d = d + step
        if np.abs(step).max() < 1e-10:
            break
    p1 = N[:, 4:].sum(1) / n
    e = 1 / (1 + np.exp(-(d @ GRP.T)))                                         # P(T2 = 1 | group)
    ecell = e[:, (2 * CX[:, 0] + CX[:, 1]).astype(int)]
    w = 1 / (np.where(CX[:, 0] == 1, p1[:, None], 1 - p1[:, None]) * np.where(CX[:, 2] == 1, ecell, 1 - ecell))
    wn = np.where(N > 0, w, -np.inf)
    hajek = lambda t1, t2: ((w * S)[:, [cell(t1, 0, t2), cell(t1, 1, t2)]].sum(1)
                            / (w * N)[:, [cell(t1, 0, t2), cell(t1, 1, t2)]].sum(1))
    return dict(naive=naive, adj=adj, gf=gf, ipw=hajek(1, 1) - hajek(0, 0), wmax=wn.max(1),
                wcell=[CELLS[i] for i in wn.argmax(1)])


def run_vec(a, b, g, works):
    """esGmRun on the same stream, vectorized over patients and studies."""
    pl = 1 / (1 + np.exp(-(1 - a * TT1 + g * (2 * UU - 1))))
    l = (STREAM[:, :, 2] < pl).astype(int)
    t2 = (STREAM[:, :, 3] < 1 / (1 + np.exp(-b * (2 * l - 1)))).astype(int)
    y = 50 - 20 * g * UU + ((4 * TT1 + 4 * t2 - 15 * l) if works else 0) + 10 * Z
    k = (4 * TT1 + 2 * l + t2 + 8 * np.arange(40)[:, None]).ravel()
    N = np.bincount(k, minlength=320).reshape(40, 8)
    S = np.bincount(k, weights=y.ravel(), minlength=320).reshape(40, 8)
    fb = fit_batch(N, S)
    studies = [{key: (fb[key][r] if key == "wcell" else float(fb[key][r])) for key in fb} for r in range(40)]
    against = float(np.mean(np.where(l == 1, t2 == 0, t2 == 1)))
    return studies, against


vec_dev = 0.0
for name, st in SETTINGS.items():
    vs, _ = run_vec(*st)
    for s_ex, s_v in zip(EXACT[name][0], vs):
        for key in ("naive", "adj", "gf", "ipw", "wmax"):
            vec_dev = max(vec_dev, abs(s_ex[key] - s_v[key]))
ck.true(f"{T2} vectorized run = sequential port at the six noted settings", vec_dev < 1e-9, f"max diff {vec_dev:.1e}")

# Over all 3,042 states: finite dots, centred g-formula and IPW dots, and the IPW clause (shown when the doctors'
# rule is >= 2 and IPW's SD > 1.15 x the g-formula's): "the rare patients who defied the doctors' rule count as up
# to W each". W is the largest weight by construction; check that it belongs to a patient against
# the rule (L = 1 untreated or L = 0 treated at visit 2) and that such patients are rare.
shown = n_fin = 0
clause_bad = []
worst_center = 0.0
for s in STATES:
    vs, against = run_vec(*s)
    sm = summary(vs)
    vals = [v[k] for v in vs for k in ("naive", "adj", "gf", "ipw", "wmax")]
    n_fin += all(math.isfinite(v) for v in vals)
    for k in ("gf", "ipw"):        # mean of the 40 dots within 3 standard errors of the truth
        worst_center = max(worst_center, abs(sm["mean"][k] - POP[s]["truth"]) / (sm["sd"][k] / math.sqrt(40)))
    if s[1] >= 2 and sm["sd"]["ipw"] > 1.15 * sm["sd"]["gf"] and not (s[2] == 0 and not s[3]):
        shown += 1
        top = max(vs, key=lambda v: v["wmax"])
        if not (top["wcell"][1] != top["wcell"][2] and against <= 0.14):
            clause_bad.append((s, top["wcell"], against))
ck.true(f"{T2} every dot and weight is finite on all 3,042 states", n_fin == 3042)
ck.true(f"{T2} g-formula and IPW dots are centred on the truth on every state (mean within 3 SE)",
        worst_center < 3, f"worst {worst_center:.2f} SE")
ck.true(f"{T2} IPW clause (shown in {shown} states): the largest weight is a patient against the doctors' rule, "
        "and such patients are rare (<= 14 %)", shown > 0 and not clause_bad, str(clause_bad[:3]))

# ---- the numbers in the notes ----------------------------------------------------------------
P0 = POP[DEFAULT]
sd0, wm0 = EXACT["default"][1]["sd"], EXACT["default"][1]["wmax"]
quoted(N2, f"the truth is 0. Naive {sgn(P0['naive'])} (dots SD {sd0['naive']:.1f})", notes["s2"])
quoted(N2, f"Adjust for L {sgn(P0['adj'])} (SD {sd0['adj']:.1f})", notes["s2"])
strata = [P0["M"][1, l, 1] - P0["M"][0, l, 0] for l in (0, 1)]
ck.close(f"{N2} default: adjust for L is the same in both CD4 strata", strata[0], strata[1], 1e-9)
quoted(N2, f"it is {sgn(strata[0])} in both CD4 strata", notes["s2"])
quoted(N2, f"g-formula {sgn(P0['gf'])} (SD {sd0['gf']:.1f}) and IPW {sgn(P0['ipw'])} (SD {sd0['ipw']:.1f})",
       notes["s2"])
quoted(N2, f"Largest IPW weight in the 40 studies: about {round(wm0)}", notes["s2"])
# by hand: always treat = mu(1,0,1) x P(L=0 | T1=1) + mu(1,1,1) x P(L=1 | T1=1)
mu, pl1, pl0 = P0["M"], P0["pLt"](1, 1), P0["pLt"](1, 0)
quoted(N2, f"always treat = {mu[1, 0, 1]:.1f} × {1 - pl1:.3f} + {mu[1, 1, 1]:.1f} × {pl1:.3f} = "
       f"{mu[1, 0, 1] * (1 - pl1) + mu[1, 1, 1] * pl1:.1f}", notes["s2"])
quoted(N2, f"Never treat = {mu[0, 0, 0]:.1f} × {1 - pl0:.3f} + {mu[0, 1, 0]:.1f} × {pl0:.3f} = "
       f"{mu[0, 0, 0] * (1 - pl0) + mu[0, 1, 0] * pl0:.1f}", notes["s2"])
ck.close(f"{N2} by hand with the rounded numbers: always treat", 41.3 * 0.651 + 23.3 * 0.349, 35.0, 0.05)
ck.close(f"{N2} by hand with the rounded numbers: never treat", 46.7 * 0.349 + 28.7 * 0.651, 35.0, 0.05)
st_always = sum(mu[1, l, 1] * P0["pLall"](l) for l in (0, 1))
st_never = sum(mu[0, l, 0] * P0["pLall"](l) for l in (0, 1))
ck.close(f"{N2} default: P(L = 1) = 0.5 (everyone's mix 0.5 / 0.5)", P0["pLall"](1), 0.5, 1e-12)
quoted(N2, f"gives {st_always:.1f} versus {st_never:.1f}: the {sgn(st_always - st_never)}", notes["s2"])
ck.close(f"{N2} standardization difference = the adjust-for-L tick", st_always - st_never, P0["adj"], 1e-9)

S1, S1b = POP[SETTINGS["try1 drug on"]], POP[SETTINGS["try1 frailty back"]]
quoted(N2, f"truth +{S1['truth']:.1f}; naive +{S1['naive']:.1f}; adjust for L +{S1['adj']:.1f}", notes["s2"])
quoted(N2, f"missing the {S1['truth'] - S1['adj']:.1f} points that work through CD4", notes["s2"])
quoted(N2, f"g-formula and IPW +{S1['gf']:.1f}", notes["s2"])
quoted(N2, f"truth +{S1b['truth']:.1f}, naive {sgn(S1b['naive'])}, adjust +{S1b['adj']:.1f}", notes["s2"])
quoted(N2, f"g-formula and IPW +{S1b['ipw']:.1f}", notes["s2"])
S2a, S2b = POP[SETTINGS["try2 protects 0"]], POP[SETTINGS["try2 doctors 0"]]
quoted(N2, f"adjust for L is exactly right ({sgn(S2a['adj'])})", notes["s2"])
quoted(N2, f"naive is still {sgn(S2a['naive'])}", notes["s2"])
quoted(N2, f"adjust for L stays at {sgn(S2b['adj'])}", notes["s2"])
ck.close(f"{N2} doctors' rule 0: naive is right", S2b["naive"], 0.0, 1e-9)
S3 = POP[SETTINGS["try3 doctors 3"]]
sd3, wm3 = EXACT["try3 doctors 3"][1]["sd"], EXACT["try3 doctors 3"][1]["wmax"]
quoted(N2, f"naive {sgn(S3['naive'])}; adjust {sgn(S3['adj'])}", notes["s2"])
quoted(N2, f"SD about {sd3['ipw']:.1f} against {sd3['gf']:.1f} for the g-formula", notes["s2"])
quoted(N2, f"the largest weight reaches about {round(wm3)}", notes["s2"])
ck.true(f"{T2} 'Try this' 3: the IPW clause is shown at doctors' rule 3 (SD ratio > 1.15)",
        sd3["ipw"] > 1.15 * sd3["gf"], f"{sd3['ipw']:.2f} vs {sd3['gf']:.2f}")
ck.true(f"{T2} default: the IPW clause is not shown (doctors' rule 1.5 < 2)", DEFAULT[1] < 2)
for name in SETTINGS:
    sm = EXACT[name][1]
    print(f"      {name:18s} SD naive {sm['sd']['naive']:.2f} adj {sm['sd']['adj']:.2f} gf {sm['sd']['gf']:.2f} "
          f"ipw {sm['sd']['ipw']:.2f}  largest weight {sm['wmax']:.1f}")

# Stabilized weights give the same estimate here (numerator P(T1) P(T2 | T1) is constant within each arm)
studies0, _, pat0 = EXACT["default"]
t1a, la, t2a, ya = (np.array(v, float) for v in zip(*pat0))
e = 1 / (1 + np.exp(-(studies0[0]["d"][0] + studies0[0]["d"][1] * t1a + studies0[0]["d"][2] * la)))
p1hat = t1a.mean()
w_u = 1 / (np.where(t1a == 1, p1hat, 1 - p1hat) * np.where(t2a == 1, e, 1 - e))
num = np.array([np.mean(t2a[t1a == v]) for v in (0, 1)])[t1a.astype(int)]
w_s = w_u * np.where(t1a == 1, p1hat, 1 - p1hat) * np.where(t2a == 1, num, 1 - num)
haj = lambda w, s1, s2: np.average(ya[(t1a == s1) & (t2a == s2)], weights=w[(t1a == s1) & (t2a == s2)])
ck.close(f"{N2} stabilized weights give the same IPW estimate (study 1 at default)",
         haj(w_s, 1, 1) - haj(w_s, 0, 0), haj(w_u, 1, 1) - haj(w_u, 0, 0), 1e-9)
ck.close(f"{T2} per-patient weights reproduce the port's IPW dot (study 1 at default)",
         haj(w_u, 1, 1) - haj(w_u, 0, 0), studies0[0]["ipw"], 1e-9)


# =============================================================================================
# 4. Independent truth by Monte Carlo (2 million patients per setting, potential outcomes simulated directly)
# =============================================================================================
def monte_carlo(a, b, g, works, K=2_000_000, seed=15):
    gen = np.random.default_rng(seed)
    u = gen.random(K) < 0.5
    t1 = gen.random(K) < 0.5
    v = gen.random(K)                                     # one uniform drives L under every T1: coupled L(0), L(1)
    lt = lambda s: v < 1 / (1 + np.exp(-(1 - a * s + g * (2 * u - 1))))
    l = np.where(t1, lt(1), lt(0))
    t2 = gen.random(K) < 1 / (1 + np.exp(-b * (2 * l - 1)))
    noise = 10 * gen.standard_normal(K)
    yf = lambda s1, ll, s2: 50 - 20 * g * u + ((4 * s1 + 4 * s2 - 15 * ll) if works else 0) + noise
    y = yf(t1, l, t2)
    y11, y00 = yf(1, lt(1), 1), yf(0, lt(0), 0)
    batches = np.array_split(np.arange(K), 20)
    out = {k: [] for k in ("truth", "naive", "adj", "gf", "ipw")}
    for idx in batches:
        T1b, Lb, T2b, Yb = t1[idx], l[idx], t2[idx], y[idx]
        cm = lambda s1, ll, s2: Yb[(T1b == s1) & (Lb == ll) & (T2b == s2)].mean()
        out["truth"].append(y11[idx].mean() - y00[idx].mean())
        out["naive"].append(Yb[T1b & T2b].mean() - Yb[~T1b & ~T2b].mean())
        pl = Lb.mean()
        out["adj"].append(sum((cm(1, ll, 1) - cm(0, ll, 0)) * (pl if ll else 1 - pl) for ll in (0, 1)))
        q = [Lb[T1b == s].mean() for s in (0, 1)]
        out["gf"].append(sum(cm(1, ll, 1) * (q[1] if ll else 1 - q[1]) - cm(0, ll, 0) * (q[0] if ll else 1 - q[0])
                             for ll in (0, 1)))
        pt = 1 / (1 + np.exp(-b * (2 * Lb - 1)))
        w = 1 / (0.5 * np.where(T2b, pt, 1 - pt))
        hj = lambda s1, s2: np.average(Yb[(T1b == s1) & (T2b == s2)], weights=w[(T1b == s1) & (T2b == s2)])
        out["ipw"].append(hj(1, 1) - hj(0, 0))
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(len(v)))) for k, v in out.items()}


for name, st in SETTINGS.items():
    mc = monte_carlo(*st)
    for k in ("truth", "naive", "adj", "gf", "ipw"):
        est, se = mc[k]
        ck.true(f"{T2} Monte Carlo ({name}): {k} {est:+.3f} matches the exact {POP[st][k]:+.3f}",
                abs(est - POP[st][k]) < 4 * se + 1e-3, f"SE {se:.3f}")


# =============================================================================================
# 5. Slide 1: the real data and the worked example in the notes
# =============================================================================================
# Hernán, Brumback & Robins (2000), Epidemiology 11(5): 561-570 (read in full). Multicenter AIDS Cohort Study:
# 2,178 men, visits every 6 months, follow-up to visit 21 (Oct 1994); 1,296 started zidovudine, 750 died.
# Table 1: unadjusted RR 3.55 (2.95-4.27); only baseline covariates 2.32 (1.92-2.81); stabilized-weight MSM
# 0.74 (valid conservative CI 0.57-0.96). Discussion: standard time-dependent Cox model 0.4 (95% CI 0.3-0.5),
# no causal interpretation. Weights at 24 months: unstabilized 1.06 (1/0.939) to 500 (1/0.002), stabilized
# 0.14-6.67. "all four methods are precisely equivalent" with saturated models.
MACS = {"crude": (3.55, 2.95, 4.27), "baseline": (2.32, 1.92, 2.81), "msm": (0.74, 0.57, 0.96)}
for k, (est, lo, hi) in MACS.items():
    ck.close(f"{T1} MACS {k}: CI symmetric on the log scale around {est}", math.sqrt(lo * hi), est, 0.01)
quoted(T1, "2,178 men seen every 6 months", s1)
quoted(T1, "crude **3.6** · adjusted for baseline **2.3** · usual regression adjusted for current CD4 **0.4** · IPW weighting (a g-method, below) **0.7**", s1)
quoted(T1, "0.7: MSM by IPW (CI 0.6–1.0)", s1)
ck.true(f"{T1} rounding: 3.55 -> 3.6, 2.32 -> 2.3, 0.74 -> 0.7, 0.57-0.96 -> 0.6-1.0",
        (f"{3.55 + 1e-9:.1f}", f"{2.32:.1f}", f"{0.74:.1f}", f"{0.57:.1f}", f"{0.96:.1f}")
        == ("3.6", "2.3", "0.7", "0.6", "1.0"))
for s in ["crude rate ratio 3.6, 95 % CI 3.0–4.3", "gave 2.3 (1.9–2.8)", "gave 0.4 (0.3–0.5)",
          "gave 0.7 (conservative 95 % CI 0.6–1.0)"]:
    quoted(N1, s, notes["s1"])
quoted(N2, "ranged from 1.06 to 500", notes["s2"])
quoted(N2, "narrowed this to 0.14–6.67", notes["s2"])
ck.close(f"{N2} MACS weights: 1/0.939 = 1.06", 1 / 0.939, 1.06, 0.005)
ck.close(f"{N2} MACS weights: 1/0.002 = 500", 1 / 0.002, 500, 1e-9)
# Hernán & Robins, What If (2020 draft read), Table 20.1: a sequentially randomized trial, sharp null true.
# rows: (N, A0, L1, A1, mean Y)
T201 = [(2400, 0, 0, 0, 84), (1600, 0, 0, 1, 84), (2400, 0, 1, 0, 52), (9600, 0, 1, 1, 52),
        (4800, 1, 0, 0, 76), (3200, 1, 0, 1, 76), (1600, 1, 1, 0, 44), (6400, 1, 1, 1, 44)]
ck.true(f"{N1} What If Table 20.1 has 32,000 patients", sum(r[0] for r in T201) == 32000)
cm201 = lambda a0, a1: sum(r[0] * r[4] for r in T201 if r[1] == a0 and r[3] == a1) / \
    sum(r[0] for r in T201 if r[1] == a0 and r[3] == a1)
mean201 = {(r[1], r[2], r[3]): r[4] for r in T201}
pl201 = lambda a0: sum(r[0] for r in T201 if r[1] == a0 and r[2] == 1) / sum(r[0] for r in T201 if r[1] == a0)
g201 = lambda a: sum(mean201[a, l, a] * (pl201(a) if l else 1 - pl201(a)) for l in (0, 1))
ck.close(f"{N1} Table 20.1: always vs never treated patients", cm201(1, 1) - cm201(0, 0), -13.3, 0.05)
ck.true(f"{N1} Table 20.1: -8 in both CD4 strata",
        all(mean201[1, l, 1] - mean201[0, l, 0] == -8 for l in (0, 1)))
ck.true(f"{N1} Table 20.1: g-formula gives 60 for both strategies", abs(g201(1) - 60) < 1e-9 and abs(g201(0) - 60) < 1e-9)
quoted(N1, "32,000 patients", notes["s1"])
quoted(N1, "gives −13.3, stratifying on CD4 gives −8 in both strata, and the g-formula gives 60 for both", notes["s1"])
quoted(N2, "−8 in both strata of their 32,000-patient table", notes["s2"])


# =============================================================================================
# 6. Slide 3: HIV-CAUSAL, and the R and Python code
# =============================================================================================
# HIV-CAUSAL Collaboration (2011), Ann Intern Med 154(8): 509-515 (abstract and full text read): 20,971
# HIV-infected, therapy-naive persons with baseline CD4 >= 500, in cohorts from Europe and the US Veterans Health
# Administration; 8,392 whose CD4 fell into 200-499 were analysed. Versus starting at 500: mortality HR 1.01
# (0.84-1.22) at 350 and 1.20 (0.97-1.48) at 200; AIDS or death 1.38 (1.23-1.56) and 1.90 (1.67-2.15).
HC = {"death 350": (1.01, 0.84, 1.22), "death 200": (1.20, 0.97, 1.48),
      "aids 350": (1.38, 1.23, 1.56), "aids 200": (1.90, 1.67, 2.15)}
for k, (est, lo, hi) in HC.items():
    ck.close(f"{T3} HIV-CAUSAL {k}: CI symmetric on the log scale around {est}", math.sqrt(lo * hi), est, 0.015)
quoted(T3, "death hazard ratio **1.01** (0.84–1.22); AIDS or death **1.38** (1.23–1.56)", s3)
quoted(T3, "8,392 of 20,971 therapy-naive people", s3)
for s in ["1.01 (0.84–1.22) for 350 and 1.20 (0.97–1.48) for 200", "1.38 (1.23–1.56) and 1.90 (1.67–2.15)"]:
    quoted(N3, s, notes["s3"])

# Run the displayed code on study 1 of the default setting; it must reproduce the port's dot for that study
r_code = re.search(r"```r\n(.*?)```", s3, re.S)
py_code = re.search(r"```python\n(.*?)```", s3, re.S)
ck.true(f"{T3} slide has R and Python code", bool(r_code and py_code))
want_gf, want_ipw = studies0[0]["gf"], studies0[0]["ipw"]
with tempfile.TemporaryDirectory() as tmp:
    csv = os.path.join(tmp, "d.csv")
    with open(csv, "w") as fh:
        fh.write("T1,L,T2,Y\n" + "".join(f"{t1},{l},{t2},{y!r}\n" for t1, l, t2, y in pat0))
    if shutil.which("Rscript"):
        rfile = os.path.join(tmp, "g.R")
        with open(rfile, "w") as fh:
            fh.write(f'options(digits = 15)\nd <- read.csv("{csv}")\n' + r_code.group(1))
        out = subprocess.run(["Rscript", rfile], capture_output=True, text=True, timeout=60)
        nums = [float(x) for x in re.findall(r"\[1\]\s+(-?[\d.e+-]+)", out.stdout)]
        ok = len(nums) == 2
        ck.true(f"{T3} R code runs and prints two numbers", ok, out.stderr[-300:] if not ok else "")
        if ok:
            ck.close(f"{T3} R code: g-formula = port's dot (study 1, default)", nums[0], want_gf, 1e-8)
            ck.close(f"{T3} R code: IPW MSM = port's dot (study 1, default)", nums[1], want_ipw, 1e-6)
    else:
        print("SKIP  R code: Rscript not found")
    has_sk = shutil.which("python3") and subprocess.run(
        ["python3", "-c", "import sklearn"], capture_output=True).returncode == 0
    if has_sk:
        pfile = os.path.join(tmp, "g.py")
        with open(pfile, "w") as fh:
            fh.write(f'import numpy as np\nT1, L, T2, Y = np.loadtxt("{csv}", delimiter=",", skiprows=1).T\n'
                     "import warnings; warnings.filterwarnings('ignore')\n"
                     + py_code.group(1))
        out = subprocess.run(["python3", pfile], capture_output=True, text=True, timeout=60)
        nums = [float(x) for x in out.stdout.split()]
        ok = len(nums) == 2
        ck.true(f"{T3} Python code runs and prints two numbers", ok, (out.stdout + out.stderr)[-300:] if not ok else "")
        if ok:
            ck.close(f"{T3} Python code: g-formula = port's dot (study 1, default)", nums[0], want_gf, 1e-8)
            ck.close(f"{T3} Python code: IPW = port's dot (study 1, default; lbfgs tolerance)", nums[1], want_ipw, 1e-3)
    else:
        print("SKIP  Python code: scikit-learn not found")
quoted(N3, "both print the same numbers as the widget's dots", notes["s3"])

ck.done()
