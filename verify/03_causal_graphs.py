#!/usr/bin/env python3
"""Regression suite for Section 3 of index.en.qmd: Causal Graphs and Structural Models.

Re-derives every number, simulation readout and d-separation verdict of the section
(SCMs, graph surgery, seeing vs doing, chain/fork/collider, collider bias, obesity
paradox, d-separation, backdoor/frontdoor, good and bad controls, adjust-or-not quiz,
path explorer, do-calculus, counterfactuals), plus the statistical content of the
three.js `dag` and `adjust` scenes (assets/three-scenes.js).

Truth comes from independent sources: exact arithmetic on the Charig (1986) counts,
exact enumeration of discrete SCMs (with and without do()), population covariance
algebra of linear-Gaussian SEMs, two independent d-separation algorithms
(moralised ancestral graph; Bayes-ball reachability) and large-sample Monte Carlo.
Seeded simulations are reproduced bit for bit with deckjs.mulberry32/randn.

The path explorer's JavaScript (grPePaths/grPeJudge/grPeAnalyze) is ported line by
line below (pe_*); the port was checked against the deck's own JS run under node for
every conditioning set of every explorer graph (identical verdicts, path lists and
path types). The explorer graphs themselves are parsed from the deck, so the
exhaustive test follows any edit to them.

Checks that FAIL mark places where the deck is wrong; each is written against the
correct value and commented "DECK BUG".

Run: cd verify && python3 03_causal_graphs.py      (Python 3.9, numpy, scipy)
"""
import itertools
import math
import os
import re

import numpy as np
from scipy.stats import norm

from deckjs import Checker, mulberry32, randn

HERE = os.path.dirname(os.path.abspath(__file__))
DECK = os.path.join(HERE, "..", "index.en.qmd")
c = Checker("03 Causal graphs and structural models")
with open(DECK, encoding="utf-8") as fh:
    deck_text = fh.read()
with open(os.path.join(HERE, "..", "assets", "three-scenes.js"), encoding="utf-8") as fh:
    scenes_js = fh.read()


def slide(title):
    """Text of the slide whose '## ' heading starts with title, up to the next '## ' heading."""
    k = deck_text.find("\n## " + title)
    if k < 0:
        return ""
    e = deck_text.find("\n## ", k + 4)
    return deck_text[k:e if e > 0 else len(deck_text)]


# ---------------------------------------------------------------------------
# Kidney stones (Charig et al. 1986): successes / patients
# ---------------------------------------------------------------------------
A_S, A_L, B_S, B_L = (81, 87), (192, 263), (234, 270), (55, 80)
r = lambda k: k[0] / k[1]
nS, nL = A_S[1] + B_S[1], A_L[1] + B_L[1]          # 357, 343
N = nS + nL                                        # 700
nA, nB = A_S[1] + A_L[1], B_S[1] + B_L[1]          # 350, 350
seeA = (A_S[0] + A_L[0]) / nA
seeB = (B_S[0] + B_L[0]) / nB
doA = nS / N * r(A_S) + nL / N * r(A_L)
doB = nS / N * r(B_S) + nL / N * r(B_L)

S = "Where the 'doing' formula comes from"
c.close(f"{S}: seeing A = P(Y=1|T=1) (%)", 100 * seeA, 78.0, 0.05)
c.close(f"{S}: doing A = sum_x P(x) P(y|A,x) (%)", 100 * doA, 83.3, 0.05)
c.close(f"{S}: doing A - doing B (pp)", 100 * (doA - doB), 5.4, 0.05)
c.close(f"{S} notes: 0.25*93.1 + 0.75*73.0 (rounded terms)", 0.25 * 93.1 + 0.75 * 73.0, 78.0, 0.05)
c.close(f"{S} notes: 0.51*93.1 + 0.49*73.0 (rounded terms)", 0.51 * 93.1 + 0.49 * 73.0, 83.3, 0.05)
c.close(f"{S} notes: A's case mix, share small", 100 * A_S[1] / nA, 25, 0.6)
c.close(f"{S} notes: population mix, share small", 100 * nS / N, 51, 0.5)

# Seeing vs doing widget: reproduce each readout string exactly as the JS builds it.
S = "Cut the arrow, watch the weights change"


def js_fixed(x, d):
    """Number.prototype.toFixed for the values used here (none sit on a .5 tie)."""
    return f"{x:.{d}f}"


def sd_widget(cut, armA):
    rr = (r(A_S), r(A_L)) if armA else (r(B_S), r(B_L))
    if cut:
        w = (nS / N, nL / N)
    else:
        w = (A_S[1] / nA, A_L[1] / nA) if armA else (B_S[1] / nB, B_L[1] / nB)
    res = w[0] * rr[0] + w[1] * rr[1]
    return w, rr, res


# Decimals the readout uses for the weights (parsed, so the check passes once the deck is fixed).
m_dec = re.search(r"<b>\$\{sd\.w\.s\.toFixed\((\d)\)\}</b>", deck_text)
wdec = int(m_dec.group(1)) if m_dec else 2
for cut in (False, True):
    for armA in (True, False):
        w, rr, res = sd_widget(cut, armA)
        lab = f"{'doing' if cut else 'seeing'} {'A' if armA else 'B'}"
        truth = (doA if armA else doB) if cut else (seeA if armA else seeB)
        c.close(f"{S}: readout total, {lab} (%)", float(js_fixed(100 * res, 1)), round(100 * truth, 1), 1e-9)
        # The readout prints "w_s x r_s% + w_l x r_l% = total". A student re-adding the printed
        # (rounded) terms should land on the printed total. DECK BUG (NIT) for seeing-B:
        # 0.77 x 86.67% + 0.23 x 68.75% = 82.55%, printed as 82.6%. Fix: print weights with
        # toFixed(3) (0.771 x 86.67% + 0.229 x 68.75% = 82.57%).
        shown = float(js_fixed(w[0], wdec)) * float(js_fixed(100 * rr[0], 2)) + \
            float(js_fixed(w[1], wdec)) * float(js_fixed(100 * rr[1], 2))
        c.true(f"{S}: printed rounded terms add up to the printed total, {lab}",
               js_fixed(shown, 1) == js_fixed(100 * res, 1),
               f"{js_fixed(w[0], wdec)} x {float(js_fixed(100 * rr[0], 2)):g}% + {js_fixed(w[1], wdec)} x "
               f"{float(js_fixed(100 * rr[1], 2)):g}% = {shown:.3f}% vs printed {js_fixed(100 * res, 1)}%")
c.close(f"{S}: 'A - B in this world' doing (pp)", 100 * (doA - doB), 5.4, 0.05)
c.close(f"{S}: 'A - B in this world' seeing (pp)", 100 * (seeA - seeB), -4.6, 0.05)

S = "Putting it together: T, do(T=t), Y(t)"
c.close(f"{S}: P(Y=1|T=1) (%)", 100 * seeA, 78.0, 0.05)
c.close(f"{S}: P(Y=1|do(T=1)) (%)", 100 * doA, 83.3, 0.05)
c.close(f"{S}: doing for B (%)", 100 * doB, 77.9, 0.05)
c.close(f"{S}: ATE (pp)", 100 * (doA - doB), 5.4, 0.05)
c.close(f"{S}: share of Y(1) column unseen under do(T=1) (deck: 'mostly unseen')",
        nB / N, 0.5, 1e-12)   # exactly half here; see NIT in the review
S = "The backdoor adjustment formula / Recap"
c.close(f"{S}: backdoor adjustment with X = stone size (pp)", 100 * (doA - doB), 5.4, 0.05)
c.true(f"{S}: positivity holds in all four stone-size x treatment cells",
       min(A_S[1], A_L[1], B_S[1], B_L[1]) > 0)


# ---------------------------------------------------------------------------
# Graph utilities (independent of the deck's JS)
# ---------------------------------------------------------------------------
def parents(E, v):
    return {a for a, b in E if b == v}


def children(E, v):
    return {b for a, b in E if a == v}


def ancestors(E, vs):
    """Ancestors of the set vs, including vs itself."""
    out, stack = set(vs), list(vs)
    while stack:
        u = stack.pop()
        for p in parents(E, u):
            if p not in out:
                out.add(p)
                stack.append(p)
    return out


def descendants(E, v):
    """Strict descendants of v."""
    out, stack = set(), [v]
    while stack:
        u = stack.pop()
        for ch in children(E, u):
            if ch not in out:
                out.add(ch)
                stack.append(ch)
    return out


def dsep_moral(E, x, y, Z):
    """d-separation via the moralised ancestral graph (Lauritzen et al. 1990)."""
    Z = set(Z)
    keep = ancestors(E, {x, y} | Z)
    adj = {v: set() for v in keep}
    for a, b in E:
        if a in keep and b in keep:
            adj[a].add(b)
            adj[b].add(a)
    for v in keep:
        ps = [p for p in parents(E, v) if p in keep]
        for p, q in itertools.combinations(ps, 2):
            adj[p].add(q)
            adj[q].add(p)
    seen, stack = {x}, [x]
    while stack:
        u = stack.pop()
        if u == y:
            return False
        for w in adj[u]:
            if w not in seen and w not in Z:
                seen.add(w)
                stack.append(w)
    return True


def dsep_bayesball(E, x, y, Z):
    """d-separation via reachability (Koller & Friedman 2009, Algorithm 3.1)."""
    Z = set(Z)
    anZ = ancestors(E, Z)
    visited, reach = set(), set()
    todo = [(x, "up")]
    while todo:
        v, d = todo.pop()
        if (v, d) in visited:
            continue
        visited.add((v, d))
        if v not in Z:
            reach.add(v)
        if d == "up" and v not in Z:
            todo += [(p, "up") for p in parents(E, v)]
            todo += [(ch, "down") for ch in children(E, v)]
        elif d == "down":
            if v not in Z:
                todo += [(ch, "down") for ch in children(E, v)]
            if v in anZ:
                todo += [(p, "up") for p in parents(E, v)]
    return y not in reach


def simple_paths(E, a, b):
    """All simple paths a..b in the skeleton, by brute force over node orderings."""
    nodes = sorted({u for e in E for u in e} - {a, b})
    skel = {frozenset(e) for e in E}
    out = []
    for k in range(len(nodes) + 1):
        for mid in itertools.permutations(nodes, k):
            p = (a,) + mid + (b,)
            if all(frozenset(p[i:i + 2]) in skel for i in range(len(p) - 1)):
                out.append(list(p))
    return out


def path_open(E, p, Z):
    """Is the path open given Z? (definition on the d-separation slide)"""
    Es, anZ = set(map(tuple, E)), ancestors(E, set(Z))
    for i in range(1, len(p) - 1):
        collider = (p[i - 1], p[i]) in Es and (p[i + 1], p[i]) in Es
        if collider and p[i] not in anZ:     # neither V nor a descendant of V in Z
            return False
        if not collider and p[i] in Z:
            return False
    return True


def path_type(E, p):
    Es = set(map(tuple, E))
    if (p[1], p[0]) in Es:
        return "back door"
    if all((p[i], p[i + 1]) in Es for i in range(len(p) - 1)):
        return "causal"
    return "non-causal"


def backdoor_ok(E, t, y, Z):
    """Pearl's backdoor criterion, checked as: Z has no descendant of t, and t _||_ y | Z
    in the graph with t's outgoing arrows removed (an equivalent, path-free formulation)."""
    if set(Z) & descendants(E, t):
        return False
    E_under = [(a, b) for a, b in E if a != t]
    return dsep_moral(E_under, t, y, Z)


# Sanity: the two d-separation algorithms agree on every pair/set of random DAGs.
rng_g = np.random.default_rng(2026)
agree, tot = 0, 0
for g in range(40):
    V = [f"v{i}" for i in range(6)]
    Eg = [(V[i], V[j]) for i in range(6) for j in range(i + 1, 6) if rng_g.random() < 0.4]
    for x, y in itertools.combinations(V, 2):
        rest = [v for v in V if v not in (x, y)]
        for k in range(len(rest) + 1):
            for Z in itertools.combinations(rest, k):
                tot += 1
                m = dsep_moral(Eg, x, y, Z)
                agree += m == dsep_bayesball(Eg, x, y, Z) == (not any(path_open(Eg, p, Z) for p in simple_paths(Eg, x, y)))
c.true("(tooling) moralisation, Bayes-ball and path enumeration agree on 40 random 6-node DAGs",
       agree == tot, f"{agree}/{tot} queries")


# ---------------------------------------------------------------------------
# Exact discrete SCMs (binary variables, enumeration) for do() checks
# ---------------------------------------------------------------------------
class BinSCM:
    def __init__(self, order, E, seed, lo=0.1, hi=0.9):
        self.order, self.E = list(order), list(E)
        self.pa = {v: sorted(parents(E, v), key=self.order.index) for v in self.order}
        rg = np.random.default_rng(seed)
        self.p1 = {v: rg.uniform(lo, hi, size=2 ** len(self.pa[v])) for v in self.order}
        self.states = np.array(list(itertools.product((0, 1), repeat=len(self.order))))
        self.idx = {v: i for i, v in enumerate(self.order)}

    def joint(self, do=None):
        do = do or {}
        st, pr = self.states, np.ones(len(self.states))
        for v in self.order:
            col = st[:, self.idx[v]]
            if v in do:
                pr = pr * (col == do[v])
                continue
            key = np.zeros(len(st), int)
            for p in self.pa[v]:
                key = key * 2 + st[:, self.idx[p]]
            p1 = self.p1[v][key]
            pr = pr * np.where(col == 1, p1, 1 - p1)
        return pr

    def prob(self, event, given=None, do=None):
        pr, st = self.joint(do), self.states
        m_g = np.ones(len(st), bool)
        for v, val in (given or {}).items():
            m_g &= st[:, self.idx[v]] == val
        m_e = m_g.copy()
        for v, val in event.items():
            m_e &= st[:, self.idx[v]] == val
        return pr[m_e].sum() / pr[m_g].sum()


S = "Interventions are graph surgery / doing formula"
m = BinSCM(["X", "T", "Y"], [("X", "T"), ("X", "Y"), ("T", "Y")], seed=1)
errs, gaps = [], []
for t in (0, 1):
    truth = m.prob({"Y": 1}, do={"T": t})
    trunc = sum(m.prob({"X": x}) * m.prob({"Y": 1}, {"T": t, "X": x}) for x in (0, 1))
    seeing = sum(m.prob({"X": x}, {"T": t}) * m.prob({"Y": 1}, {"T": t, "X": x}) for x in (0, 1))
    errs.append(abs(truth - trunc))
    gaps.append(abs(truth - seeing))
    for x in (0, 1):   # truncated factorization, joint form
        errs.append(abs(m.prob({"X": x, "Y": 1}, do={"T": t}) - m.prob({"X": x}) * m.prob({"Y": 1}, {"T": t, "X": x})))
c.true(f"{S}: P(x,y|do(t)) = P(x)P(y|t,x) and P(y|do(t)) = sum_x P(x)P(y|t,x) (exact SCM)", max(errs) < 1e-12,
       f"max error {max(errs):.1e}")
c.true(f"{S}: seeing weights P(x|t) differ from doing in the same SCM", min(gaps) > 1e-3, f"min gap {min(gaps):.3f}")

S = "Putting it together: T, do(T=t), Y(t)"
# Y(t) = f_Y(t, X, U_Y): build an explicit functional SCM and compare P(Y(1)=1) with P(Y=1|do(T=1)).
rg = np.random.default_rng(7)
n_big = 400_000
Xs = rg.random(n_big) < 0.51
UT, UY = rg.random(n_big), rg.random(n_big)
f_T = lambda x, u: (u < np.where(x, 0.24, 0.77)).astype(int)       # small stones get A less often
f_Y = lambda t, x, u: (u < np.where(x, np.where(t == 1, 0.93, 0.87), np.where(t == 1, 0.73, 0.69))).astype(int)
Tobs = f_T(Xs, UT)
Y1 = f_Y(np.ones(n_big, int), Xs, UY)
Yobs = f_Y(Tobs, Xs, UY)
c.true(f"{S}: consistency, observed Y equals Y(T) for every unit", np.all(Yobs[Tobs == 1] == Y1[Tobs == 1]))
c.close(f"{S}: P(Y(1)=1) equals the do-formula sum_x P(x)P(Y=1|T=1,x)",
        Y1.mean(), sum(np.mean(Xs == x) * Yobs[(Tobs == 1) & (Xs == x)].mean() for x in (True, False)), 0.005)


# ---------------------------------------------------------------------------
# Chain / fork / collider and collider bias
# ---------------------------------------------------------------------------
def sem_cov(order, B, omega):
    """Covariance of a linear SEM v = B v + e, B[i, j] = coefficient of order[j] in order[i]."""
    n = len(order)
    A = np.linalg.inv(np.eye(n) - B)
    return A @ np.diag(omega) @ A.T, A


def sem(order, coefs, omega=None):
    ix = {v: i for i, v in enumerate(order)}
    B = np.zeros((len(order), len(order)))
    for (a, b), w in coefs.items():
        B[ix[b], ix[a]] = w
    V, A = sem_cov(order, B, np.ones(len(order)) if omega is None else np.asarray(omega, float))
    return V, A, ix


def pcorr(V, ix, a, b, Z=()):
    idx = [ix[a], ix[b]] + [ix[z] for z in Z]
    P = np.linalg.inv(V[np.ix_(idx, idx)])
    return -P[0, 1] / math.sqrt(P[0, 0] * P[1, 1])


def ols_coef(V, ix, y, regs):
    idx = [ix[v] for v in regs]
    return np.linalg.solve(V[np.ix_(idx, idx)], V[idx, ix[y]])


S = "Three building blocks: chain, fork, collider"
for name, coefs, mid, assoc in [("chain", {("T", "M"): 1, ("M", "Y"): 1}, "M", True),
                                ("fork", {("X", "T"): 1, ("X", "Y"): 1}, "X", True),
                                ("collider", {("T", "C"): 1, ("Y", "C"): 1}, "C", False)]:
    order = ["X", "T", "M", "Y", "C"] if name != "collider" else ["T", "Y", "C"]
    V, _, ix = sem(order, coefs)
    r0, r1 = pcorr(V, ix, "T", "Y"), pcorr(V, ix, "T", "Y", [mid])
    c.true(f"{S}: {name}: associated = {assoc}, after conditioning on {mid} = {not assoc}",
           (abs(r0) > 0.1) == assoc and (abs(r1) > 0.1) == (not assoc), f"corr {r0:+.3f} -> {r1:+.3f}")

S = "Chain, fork, collider, live"


def dsep_live(kind):
    rng, n, rows = mulberry32(5), 1200, []
    for _ in range(n):
        if kind == "Chain":
            T = randn(rng); mid = T + randn(rng); Y = mid + randn(rng)
        elif kind == "Fork":
            mid = randn(rng); T = mid + randn(rng); Y = mid + randn(rng)
        else:
            T = randn(rng); Y = randn(rng); mid = T + Y + 0.5 * randn(rng)
        rows.append((T, mid, Y))
    a = np.array(rows)
    sd = math.sqrt(np.sum(a[:, 1] ** 2) / n)
    sel = np.abs(a[:, 1]) < 0.2 * sd
    corr = lambda b: np.corrcoef(b[:, 0], b[:, 2])[0, 1]
    return corr(a), corr(a[sel]), int(sel.sum())


# (got, deck-readout value from the seeded run, checked against node; population value)
pop = {"Chain": (1 / math.sqrt(3), 0.0), "Fork": (0.5, 0.0), "Collider": (0.0, -0.8)}
seeded = {"Chain": (0.60, 0.00), "Fork": (0.49, -0.04), "Collider": (0.01, -0.80)}
for kind in ("Chain", "Fork", "Collider"):
    all_, sel_, nsel = dsep_live(kind)
    c.close(f"{S}: {kind} corr(T,Y) all data (seeded readout)", round(all_, 2), seeded[kind][0], 1e-9)
    c.close(f"{S}: {kind} corr(T,Y) in the slice (seeded readout, n={nsel})", round(sel_, 2), seeded[kind][1], 1e-9)
    c.close(f"{S}: {kind} population corr(T,Y) (analytic)", all_, pop[kind][0], 0.06)
# Population corr(T,Y | C=c) in the collider DGP: Var(T|C) = 1 - 1/2.25, Cov = -1/2.25.
c.close(f"{S}: collider, exact corr(T,Y | C) = -(1/2.25)/(1-1/2.25)", -(1 / 2.25) / (1 - 1 / 2.25), -0.8, 1e-12)
_, s_ch, _ = dsep_live("Chain")
_, s_fk, _ = dsep_live("Fork")
a_co, s_co, _ = dsep_live("Collider")
c.true(f"{S}: readouts' words hold ('vanishes' |r|<0.1 for chain/fork; collider 'no correlation' then 'strong')",
       abs(s_ch) < 0.1 and abs(s_fk) < 0.1 and abs(a_co) < 0.05 and s_co < -0.5)

S = "Collider bias: selection creates association"
rng = mulberry32(11)
berk = []
for _ in range(900):
    t_ = randn(rng); l_ = randn(rng)
    berk.append((t_, l_))
berk = np.array(berk)
fam = berk.sum(1) > 1.5
r_all = np.corrcoef(berk[:, 0], berk[:, 1])[0, 1]
r_fam = np.corrcoef(berk[fam, 0], berk[fam, 1])[0, 1]
c.close(f"{S}: corr(talent, looks), everyone (seeded readout)", round(r_all, 2), 0.01, 1e-9)
c.close(f"{S}: corr(talent, looks), famous only (seeded readout, n={fam.sum()})", round(r_fam, 2), -0.56, 1e-9)
c.true(f"{S}: toggled readout says 'Negative' and the famous-only corr is negative", r_fam < 0)
# Population value: with S = T + L ~ N(0,2), corr among S > 1.5 is (v-2)/(v+2), v = Var(S | S > 1.5).

a_ = 1.5 / math.sqrt(2)
lam = norm.pdf(a_) / norm.sf(a_)
v_ = 2 * (1 + a_ * lam - lam ** 2)
c.close(f"{S}: population corr among the famous (analytic; seeded draw is in its 4 % tail)",
        r_fam, (v_ - 2) / (v_ + 2), 0.15)
c.true(f"{S} notes: 132 famous", int(fam.sum()) == 132, str(fam.sum()))
c.close(f"{S} notes: population corr among the famous about -0.68", round((v_ - 2) / (v_ + 2), 2), -0.68, 1e-9)
c.true(f"{S} notes: 'this seed's draw is on the mild side' (|seeded| < |population|)", abs(r_fam) < abs((v_ - 2) / (v_ + 2)))
c.true(f"{S}: notes, not the slide, carry the readout numbers 0.01 and -0.56",
       "corr 0.01 for everyone, −0.56 among the 132 famous" in deck_text)
c.true(f"{S}: notes 'navy line through everyone is flat' (|slope| < 0.05)",
       abs(np.polyfit(berk[:, 0], berk[:, 1], 1)[0]) < 0.05)

S = "Collider bias in real data: the obesity paradox"
c.close(f"{S}: CI 0.68-0.91 is log-symmetric around RR 0.79", math.sqrt(0.68 * 0.91), 0.79, 0.01)
# Quiz feedback: 'the same reversal appears even if obesity is harmful for everyone'.
# Exact example: obesity O raises heart disease H and death D for everyone; U raises both.
pO, pU = 0.3, 0.2
pH = lambda o, u: 0.05 + 0.15 * o + 0.6 * u
pD = lambda o, h, u: 0.05 + 0.03 * o + 0.10 * h + 0.40 * u
def death_rate(o, h=None):
    num = den = 0.0
    for u in (0, 1):
        for hh in (0, 1):
            if h is not None and hh != h:
                continue
            w = (pU if u else 1 - pU) * (pH(o, u) if hh else 1 - pH(o, u))
            num += w * pD(o, hh, u)
            den += w
    return num / den
rr_all, rr_hd = death_rate(1) / death_rate(0), death_rate(1, 1) / death_rate(0, 1)
c.true(f"{S}: obesity harmful for everyone, yet RR < 1 among heart patients (collider stratification)",
       rr_all > 1 and rr_hd < 1, f"RR all {rr_all:.2f}, RR | heart disease {rr_hd:.2f}")
# 'Mediator only' feedback: if obesity harms everyone and nothing else causes both heart disease and death,
# restricting to heart patients (or to people without it) leaves RR >= 1. 2000 random harmful models, exact.
med_rng, med_ok = np.random.default_rng(3871), True
for _ in range(2000):
    # death risk p[o, h, u]: any table, with interactions, that never falls when o or h goes from 0 to 1 (harm everywhere)
    p_ = np.zeros((2, 2, 2))
    p_[0, 0] = med_rng.uniform(0, 1, 2)
    p_[0, 1] = p_[0, 0] + med_rng.uniform(0, 1, 2) * (1 - p_[0, 0])
    p_[1, 0] = p_[0, 0] + med_rng.uniform(0, 1, 2) * (1 - p_[0, 0])
    p_[1, 1] = np.maximum(p_[0, 1], p_[1, 0]) + med_rng.uniform(0, 1, 2) * (1 - np.maximum(p_[0, 1], p_[1, 0]))
    pu_ = med_rng.uniform(0.05, 0.95)
    h0 = med_rng.uniform(0, 0.5)
    pH_ = (h0, h0 + med_rng.uniform(0, 0.5))          # obesity raises heart disease; U does not (mediator only)
    def d_rate(o, h):                                  # U independent of obesity and of heart disease
        return (1 - pu_) * p_[o, h, 0] + pu_ * p_[o, h, 1]
    med_ok &= d_rate(1, 1) >= d_rate(0, 1) - 1e-12 and d_rate(1, 0) >= d_rate(0, 0) - 1e-12
    all_ = lambda o: pH_[o] * d_rate(o, 1) + (1 - pH_[o]) * d_rate(o, 0)
    med_ok &= all_(1) >= all_(0) - 1e-12
c.true(f"{S}: quiz 'mediator only' feedback: with no U -> heart disease arrow and no protective route, harm stays harm within each stratum", med_ok)
# ... but a protective direct route can flip the sign within a stratum even when the total effect is harmful (Berkeley-style):
p_flip = np.array([[[0.10, 0.10], [0.50, 0.50]], [[0.05, 0.05], [0.45, 0.45]]])   # p[o, h, u]: direct route protects
pHf = (0.1, 0.6)
tot = [pHf[o] * p_flip[o, 1, 0] + (1 - pHf[o]) * p_flip[o, 0, 0] for o in (0, 1)]
c.true(f"{S}: feedback says 'could look protective only if one of those routes protects': with a protective direct route, RR | H < 1 while total RR > 1",
       tot[1] > tot[0] and p_flip[1, 1, 0] < p_flip[0, 1, 0], f"total {tot[1] / tot[0]:.2f}, within H=1 {p_flip[1, 1, 0] / p_flip[0, 1, 0]:.2f}")
op_sl = slide("Collider bias in real data: the obesity paradox")
c.true(f"{S}: quiz has four options, the correct one is the collider, and the hint no longer gives it away",
       op_sl.count('"Confounder: it causes obesity and death, so adjust for it"') == 2
       and 'quiz(opQ, "Collider: restricting to it links obesity to other causes of death"' in op_sl
       and '"Mediator only: restricting to it hides part of obesity\'s harm"' in op_sl
       and "Do any of them also affect death?" not in op_sl and "draw every arrow *into* heart disease" in op_sl)
c.true(f"{S}: U, its arrows and the link are hidden until the quiz is answered",
       "const shown = opQ !== null;" in op_sl and op_sl.count('visibility="${shown ? "visible" : "hidden"}"') == 1)
# U must not cause obesity (else it is a confounder, not part of the collider story): no 'diet history' in U
c.true(f"{S}: U's examples do not cause weight ('diet history' gone; diet named as a confounder)",
       "diet history" not in deck_text and "they don't change weight (unlike diet, a confounder)" in deck_text)
c.true(f"{S}: answer answers the cardiologists' question; adjusting for the unmeasured U is only in the notes, as an 'if'",
       "Should heart patients gain weight? That is about change *after* diagnosis" in op_sl and "causal only if $X$ holds every confounder" in op_sl and "adjusting for $U$" not in op_sl
       and "adjusting for U, if it were measured, would close" in op_sl)


c.true("d-separation: Theorem 7 keeps the condition that S contains neither variable",
       "If a set $S$ not containing $T$ or $Y$ d-separates them in graph $G$" in slide("d-separation: reading independence off the graph"))


# ---------------------------------------------------------------------------
# d-separation by hand (quiz graph)
# ---------------------------------------------------------------------------
QUIZ = [("X", "T"), ("X", "Y"), ("T", "M"), ("M", "Y"), ("T", "C"), ("Y", "C"), ("Z", "T"), ("W", "Y"), ("T", "Y")]
S = "d-separation by hand: list every path"
paths = simple_paths(QUIZ, "T", "Y")
want = {("T", "Y"): ["open"] * 3, ("T", "M", "Y"): ["open"] * 3,
        ("T", "X", "Y"): ["open", "blocked", "blocked"], ("T", "C", "Y"): ["blocked", "blocked", "open"]}
c.true(f"{S}: exactly the four paths in the table", {tuple(p) for p in paths} == set(want), str(paths))
for p, cells in want.items():
    got = ["open" if path_open(QUIZ, list(p), Z) else "blocked" for Z in ([], ["X"], ["X", "C"])]
    c.true(f"{S}: row {'-'.join(p)} for S = {{}}, {{X}}, {{X,C}}", got == cells, f"{got}")
c.true(f"{S}: T and Y never d-separated (any S of observed non-endpoints)",
       not any(dsep_moral(QUIZ, "T", "Y", Z) for k in range(6) for Z in itertools.combinations("XMCZW", k)))


# ---------------------------------------------------------------------------
# Backdoor criterion, good/bad controls, the adjust-or-not quiz
# ---------------------------------------------------------------------------
S = "The backdoor criterion"
KID = [("X", "T"), ("X", "Y"), ("T", "Y")]
c.true(f"{S}: kidney stones, only back door is T<-X->Y and S={{X}} satisfies the criterion",
       [p for p in simple_paths(KID, "T", "Y") if path_type(KID, p) == "back door"] == [["T", "X", "Y"]]
       and backdoor_ok(KID, "T", "Y", ["X"]) and not backdoor_ok(KID, "T", "Y", []))

S = "Check your understanding: adjust or not?"
cand = ["X", "M", "C", "Z", "W"]
valid = [set(Z) for k in range(6) for Z in itertools.combinations(cand, k) if backdoor_ok(QUIZ, "T", "Y", Z)]
c.true(f"{S}: valid backdoor sets are exactly {{X}}, {{X,W}}, {{X,Z}}, {{X,Z,W}}",
       sorted(map(sorted, valid)) == sorted(map(sorted, [{"X"}, {"X", "W"}, {"X", "Z"}, {"X", "Z", "W"}])),
       str(sorted(map(sorted, valid))))
key = {v: "Must adjust" if all(v in Z for Z in valid) else "Must not adjust" if not any(v in Z for Z in valid)
       else "Optional" for v in cand}
deck_key = {"X": "Must adjust", "M": "Must not adjust", "C": "Must not adjust", "W": "Optional", "Z": "Optional"}
for v in cand:
    c.true(f"{S}: answer key for {v} is '{deck_key[v]}'", key[v] == deck_key[v], f"graph says '{key[v]}'")
# The quiz also marks "Must not adjust" as correct for Z (items[4][4]). DECK BUG (WARNING):
# {X, Z} satisfies the backdoor criterion, so adjusting for Z is never forbidden by the graph;
# only "Optional" should be accepted. Fix: drop the 5th element "Must not adjust" from Z's item.
m_z = re.search(r'\["Z", grQZ, "([^"]+)", "[^"]*"(?:, "([^"]+)")?\]', deck_text)
deck_accepts_must_not_for_Z = bool(m_z and m_z.group(2) == "Must not adjust")
c.true(f"{S}: quiz accepts only answers the graph supports (Z: 'Must not adjust' should be marked wrong)",
       not (deck_accepts_must_not_for_Z and key["Z"] != "Must not adjust"))

S2 = "Five columns: which go in the regression?"
cnt = {k: sum(1 for v in cand if key[v] == k) for k in ("Must adjust", "Must not adjust", "Optional")}
c.true(f"{S2}: the vote box's promise (two bias, one required, two optional) matches the graph's answer key",
       cnt == {"Must adjust": 1, "Must not adjust": 2, "Optional": 2}
       and "**two** of these five would bias the estimate, **one** is required, and **two** are optional" in deck_text, str(cnt))
c.true(f"{S2}: the five columns are the quiz graph's X, Z, W, M, C (severity, doctor on call, gene, blood pressure, came back)",
       all(f"| {w} |" in deck_text for w in ("severity", "doctor on call", "gene", "blood pressure", "came back")))

# Population check in a linear-Gaussian SEM on the quiz graph (no sampling): beta_T from OLS of
# Y on T and S equals the total effect iff S is a valid adjustment set.
order = ["Z", "W", "X", "T", "M", "C", "Y"]
coefs = {("X", "T"): 0.8, ("X", "Y"): 0.7, ("T", "M"): 0.9, ("M", "Y"): 0.6, ("T", "C"): 0.7,
         ("Y", "C"): 0.8, ("Z", "T"): 0.9, ("W", "Y"): 1.1, ("T", "Y"): 0.5}
V, A, ix = sem(order, coefs)
total = A[ix["Y"], ix["T"]]
ok = True
for k in range(6):
    for Z in itertools.combinations(cand, k):
        bias = ols_coef(V, ix, "Y", ["T", *Z])[0] - total
        ok &= (abs(bias) < 1e-10) == (set(Z) in valid)
c.true(f"{S}: linear SEM, beta_T unbiased for the total effect iff S is a valid set (all 32 S)", ok)
# Variance: Var(beta_T) is proportional to residual variance of Y over residual variance of T.
def avar(Z):
    regs = ["T", *Z]
    b = ols_coef(V, ix, "Y", regs)
    idx = [ix[v] for v in regs]
    s2 = V[ix["Y"], ix["Y"]] - b @ V[idx, ix["Y"]]
    return s2 * np.linalg.inv(V[np.ix_(idx, idx)])[0, 0]
c.true(f"{S} notes: W shrinks the SE, Z inflates it", avar(["X", "W"]) < avar(["X"]) < avar(["X", "Z"]),
       f"rel. var {avar(['X','W']):.3f} < {avar(['X']):.3f} < {avar(['X','Z']):.3f}")

S = "Good controls and bad controls"
# Mediator: adjusting returns only the direct effect.
c.true(f"{S}: mediator row, adjusting for M leaves only the direct effect",
       abs(ols_coef(V, ix, "Y", ["T", "X", "M"])[0] - coefs[("T", "Y")]) < 1e-10)
# M-bias: T <- U1 -> C <- U2 -> Y, T has no effect.
Vm, _, im = sem(["U1", "U2", "C", "T", "Y"], {("U1", "T"): 1, ("U1", "C"): 1, ("U2", "C"): 1, ("U2", "Y"): 1})
b_no, b_c = ols_coef(Vm, im, "Y", ["T"])[0], ols_coef(Vm, im, "Y", ["T", "C"])[0]
c.true(f"{S}: M-bias row, unadjusted beta_T = 0, adjusting for C biases it", abs(b_no) < 1e-12 and abs(b_c) > 0.05,
       f"{b_no:+.3f} vs {b_c:+.3f}")
# Bias amplification by a cause of T only, with leftover unmeasured confounding U.
Va, Aa, ia = sem(["Z", "U", "T", "Y"], {("Z", "T"): 1.0, ("U", "T"): 0.6, ("U", "Y"): 0.6, ("T", "Y"): 0.5})
bias0 = ols_coef(Va, ia, "Y", ["T"])[0] - 0.5
biasZ = ols_coef(Va, ia, "Y", ["T", "Z"])[0] - 0.5
c.true(f"{S}: cause-of-T-only row, adjusting for Z makes leftover confounding bias larger",
       abs(biasZ) > abs(bias0) > 0, f"bias {bias0:+.3f} -> {biasZ:+.3f}")
Va0, _, _ = sem(["Z", "U", "T", "Y"], {("Z", "T"): 1.0, ("T", "Y"): 0.5})
c.true(f"{S}: ...and with no U, adjusting for Z adds no bias", abs(ols_coef(Va0, ia, "Y", ["T", "Z"])[0] - 0.5) < 1e-12)


# ---------------------------------------------------------------------------
# Path explorer: faithful port of the deck's JS, tested exhaustively
# ---------------------------------------------------------------------------
def pe_has(E, a, b):
    return any(u == a and v == b for u, v in E)


def pe_paths(E, a, b):
    nb = {}
    for u, v in E:
        nb.setdefault(u, []).append(v)
        nb.setdefault(v, []).append(u)
    out = []

    def walk(p):
        last = p[-1]
        if last == b:
            out.append(list(p))
            return
        for n_ in nb.get(last, []):
            if n_ not in p:
                p.append(n_)
                walk(p)
                p.pop()
    walk([a])
    return sorted(out, key=len)   # Array.prototype.sort is stable (ES2019), as is sorted()


def pe_desc(E, v):
    seen, stack = set(), [v]
    while stack:
        u = stack.pop()
        for a, b in E:
            if a == u and b not in seen:
                seen.add(b)
                stack.append(b)
    return seen


def pe_judge(E, path, S_):
    steps = []
    for i in range(1, len(path) - 1):
        v = path[i]
        inP, inN = pe_has(E, path[i - 1], v), pe_has(E, path[i + 1], v)
        if inP and inN:
            d = [w for w in pe_desc(E, v) if w in S_]
            steps.append({"v": v, "col": True, "pass": v in S_ or bool(d)})
        else:
            steps.append({"v": v, "col": False, "pass": v not in S_})
    is_open = all(s["pass"] for s in steps)
    typ = "back door" if pe_has(E, path[1], path[0]) else \
        "causal" if all(i == 0 or pe_has(E, path[i - 1], v) for i, v in enumerate(path)) else "non-causal"
    return {"path": path, "type": typ, "open": is_open, "steps": steps}


def pe_analyze(E, S_, a="T", b="Y"):
    ps = [pe_judge(E, p, S_) for p in pe_paths(E, a, b)]
    descT = pe_desc(E, a)
    badS = [v for v in S_ if v in descT]
    openBack = [p for p in ps if p["type"] == "back door" and p["open"]]
    return {"paths": ps, "dsep": all(not p["open"] for p in ps), "badS": badS,
            "backdoor": not badS and not openBack}


def parse_explorer_graphs(text):
    i = text.index("grPeGraphs = ({")
    j = text.index("viewof grPe = {", i)
    block = text[i:j]
    out = {}
    for m_ in re.finditer(r"\n\s+(\w+): \{name: \"([^\"]+)\",\s*\n\s+pos: \{([^}]*)\}.*?edges: (\[\[.*?\]\]), latent: (\[[^\]]*\])",
                          block, re.S):
        key, name, pos, edges, latent = m_.groups()
        nodes = re.findall(r"(\w+): \[", pos)
        E = [tuple(e) for e in eval(edges)]
        out[key] = {"name": name, "nodes": nodes, "E": E, "latent": eval(latent)}
    return out


S = "Path explorer: run d-separation yourself"
G = parse_explorer_graphs(deck_text)
expected = {
    "quiz": (QUIZ, []),
    "mbias": ([("U1", "T"), ("U1", "C"), ("U2", "C"), ("U2", "Y")], ["U1", "U2"]),
    "desc": ([("X", "T"), ("X", "Y"), ("T", "C"), ("Y", "C"), ("C", "D")], []),
    "scene": ([("X", "T"), ("X", "Y"), ("U", "T"), ("U", "Y"), ("T", "M"), ("M", "Y")], ["U"]),
}
c.true(f"{S}: explorer graphs parsed from the deck match the graphs reviewed",
       {k: (g["E"], g["latent"]) for k, g in G.items()} == {k: (list(e), l) for k, (e, l) in expected.items()},
       ", ".join(G))
n_q = 0
for key_, g in G.items():
    E = g["E"]
    clickable = [v for v in g["nodes"] if v not in g["latent"] and v not in ("T", "Y")]
    mism = []
    for k in range(len(clickable) + 1):
        for Z in itertools.combinations(clickable, k):
            Zs = set(Z)
            Apy = pe_analyze(E, Zs)
            n_q += 1
            truth_dsep = dsep_moral(E, "T", "Y", Zs)
            truth_bd = backdoor_ok(E, "T", "Y", Zs)
            if Apy["dsep"] != truth_dsep or truth_dsep != dsep_bayesball(E, "T", "Y", Zs):
                mism.append(("dsep", Z))
            if Apy["backdoor"] != truth_bd:
                mism.append(("backdoor", Z))
            if sorted(map(tuple, (p["path"] for p in Apy["paths"]))) != sorted(map(tuple, simple_paths(E, "T", "Y"))):
                mism.append(("paths", Z))
            for p in Apy["paths"]:
                if p["open"] != path_open(E, p["path"], Zs) or p["type"] != path_type(E, p["path"]):
                    mism.append(("path", Z, p["path"]))
            if sorted(Apy["badS"]) != sorted(Zs & descendants(E, "T")):
                mism.append(("badS", Z))

    c.true(f"{S}: '{g['name']}' graph, every S over {clickable}: paths, open/blocked, path type, "
           f"d-separation and backdoor verdicts match independent algorithms", not mism, str(mism[:3]))

# Claims in the slide, its readout and its notes
A_ = lambda key_, Z: pe_analyze(G[key_]["E"], set(Z))
qa = [set(Z) for k in range(6) for Z in itertools.combinations("XMCZW", k) if A_("quiz", Z)["backdoor"]]
c.true(f"{S}: 'find the smallest S' on the quiz graph has the unique answer {{X}}",
       min(map(len, qa)) == 1 and [Z for Z in qa if len(Z) == 1] == [{"X"}])
xc = A_("quiz", "XC")
c.true(f"{S} notes: quiz, adding C opens T->C<-Y and puts a descendant of T in S",
       any(p["path"] == ["T", "C", "Y"] and p["open"] for p in xc["paths"]) and xc["badS"] == ["C"])
xm = A_("quiz", "XM")
c.true(f"{S} notes: quiz, swapping C for M blocks T->M->Y (part of the effect) and fails rule (i)",
       any(p["path"] == ["T", "M", "Y"] and not p["open"] for p in xm["paths"]) and xm["badS"] == ["M"])
c.true(f"{S} notes: M-bias, S={{}} d-separates (naive comparison fine); S={{C}} opens the U1-U2 path",
       A_("mbias", "")["dsep"] and A_("mbias", "")["backdoor"] and not A_("mbias", "C")["dsep"]
       and not A_("mbias", "C")["backdoor"])
c.true(f"{S} notes: collider+descendant, S={{X}} works; S={{X,D}} opens T->C<-Y via the descendant",
       A_("desc", "X")["dsep"] and not A_("desc", "XD")["dsep"]
       and any(p["path"] == ["T", "C", "Y"] and p["open"] for p in A_("desc", "XD")["paths"]))
c.true(f"{S} notes: hidden U + mediator, no S meets the backdoor criterion",
       not any(A_("scene", Z)["backdoor"] for Z in ["", "X", "M", "XM"]))
c.true(f"{S}: graphs whose note says 'T has no effect on Y' have no directed T->Y path",
       all(not any(path_type(G[k]["E"], p) == "causal" for p in simple_paths(G[k]["E"], "T", "Y")) for k in ("mbias", "desc")))


# ---------------------------------------------------------------------------
# Frontdoor, the 3-D DAG scene, the dagitty claims
# ---------------------------------------------------------------------------
FD = [("U", "T"), ("U", "Y"), ("T", "M"), ("M", "Y")]
SC3 = expected["scene"][0]
S = "The frontdoor criterion: the idea"
c.true(f"{S}: step 1, the only back door T<-U->Y<-M is blocked at the collider Y",
       [p for p in simple_paths(FD, "T", "M") if path_type(FD, p) == "back door"] == [["T", "U", "Y", "M"]]
       and backdoor_ok(FD, "T", "M", []))
c.true(f"{S}: step 2, {{T}} blocks the back door M<-T<-U->Y", backdoor_ok(FD, "M", "Y", ["T"]))
c.true(f"{S}: no backdoor set for (T,Y) among observed {{M}}",
       not backdoor_ok(FD, "T", "Y", []) and not backdoor_ok(FD, "T", "Y", ["M"]))
S = "The frontdoor formula"


def frontdoor(m, t):
    return sum(m.prob({"M": mm}, {"T": t}) *
               sum(m.prob({"Y": 1}, {"M": mm, "T": tp}) * m.prob({"T": tp}) for tp in (0, 1))
               for mm in (0, 1))


errs, s1, s2, bd_gap = [], [], [], []
for seed in range(20):
    for order_, E_ in ((["U", "T", "M", "Y"], FD), (["X", "U", "T", "M", "Y"], SC3)):
        m = BinSCM(order_, E_, seed=100 + seed, lo=0.05, hi=0.95)
        for t in (0, 1):
            truth = m.prob({"Y": 1}, do={"T": t})
            errs.append(abs(frontdoor(m, t) - truth))
            s1.append(abs(m.prob({"M": 1}, do={"T": t}) - m.prob({"M": 1}, {"T": t})))
            s2.append(abs(m.prob({"Y": 1}, do={"M": t}) -
                          sum(m.prob({"Y": 1}, {"M": t, "T": tp}) * m.prob({"T": tp}) for tp in (0, 1))))
            if "X" in order_:
                bdx = sum(m.prob({"X": x}) * m.prob({"Y": 1}, {"T": t, "X": x}) for x in (0, 1))
                bd_gap.append(abs(bdx - truth))
c.true(f"{S}: formula equals P(y|do(t)) exactly (40 random SCMs, smoking graph and the 3-D graph)",
       max(errs) < 1e-12, f"max error {max(errs):.1e}")
c.true(f"{S}: step 1 P(m|do(t)) = P(m|t) and step 2 P(y|do(m)) = sum_t' P(y|m,t')P(t') exactly",
       max(s1) < 1e-12 and max(s2) < 1e-12)
c.true(f"{S} notes: in the 3-D graph, adjusting for X alone does not identify the effect (U open)",
       np.median(bd_gap) > 1e-3, f"median |bias| {np.median(bd_gap):.3f}")

S = "Back doors in 3D (dag scene)"
# Status box logic in assets/three-scenes.js: bd1 = !doT && !adjX; bd2 = !doT; causal = !adjM.
ok3 = True
for doT, adjX, adjM in itertools.product((False, True), repeat=3):
    Eg = [(a, b) for a, b in SC3 if not (doT and b == "T")]
    Z = {v for v, on in (("X", adjX), ("M", adjM)) if on}
    have = {tuple(p): path_open(Eg, p, Z) for p in simple_paths(Eg, "T", "Y")}
    truth = (have.get(("T", "X", "Y"), False), have.get(("T", "U", "Y"), False), have.get(("T", "M", "Y"), False))
    ok3 &= truth == (not doT and not adjX, not doT, not adjM)
c.true(f"{S}: status box open/blocked flags match d-separation for all 8 button states", ok3)
m_e = re.search(r"function dagScene.*?const E = (\[\[.*?\]\]);", scenes_js, re.S)
c.true(f"{S}: scene edges in three-scenes.js equal the explorer's 'Hidden U + mediator' graph",
       bool(m_e) and sorted(tuple(e) for e in eval(m_e.group(1))) == sorted(SC3))
c.true(f"{S}: exactly three T-Y paths (two back doors, one causal through M), as the caption says",
       sorted(map(tuple, simple_paths(SC3, "T", "Y"))) == [("T", "M", "Y"), ("T", "U", "Y"), ("T", "X", "Y")])
fd3 = (all(p[1] == "M" for p in simple_paths(SC3, "T", "Y") if path_type(SC3, p) == "causal")
       and backdoor_ok(SC3, "T", "M", []) and backdoor_ok(SC3, "M", "Y", ["T"]))
c.true(f"{S} / frontdoor notes: the 3-D graph meets frontdoor conditions (i)-(iii) with M", fd3)

S = "In code: identification from the DAG"
c.true(f"{S}: adjustmentSets(T -> Y) is empty (no observed set works)",
       not any(backdoor_ok(SC3, "T", "Y", Z) for k in range(3) for Z in itertools.combinations(["X", "M"], k)))
mins = [set(Z) for k in range(3) for Z in itertools.combinations(["X", "T"], k) if backdoor_ok(SC3, "M", "Y", Z)]
c.true(f"{S}: minimal adjustment set for M -> Y is {{T}}", min(mins, key=len) == {"T"} and
       all(len(Z) > 1 or Z == {"T"} for Z in mins), str(mins))
# Implied independencies among observed variables: for every non-adjacent observed pair, is
# there an observed separating set?
obsV = ["X", "T", "M", "Y"]
skel = {frozenset(e) for e in SC3}
implied = []
for a, b in itertools.combinations(obsV, 2):
    if frozenset((a, b)) in skel:
        continue
    rest = [v for v in obsV if v not in (a, b)]
    seps = [set(Z) for k in range(len(rest) + 1) for Z in itertools.combinations(rest, k) if dsep_moral(SC3, a, b, Z)]
    if seps:
        implied.append((a, b, min(seps, key=len)))
c.true(f"{S}: the only testable implication among observed variables is M _||_ X | T",
       implied == [("X", "M", {"T"})], str(implied))


# ---------------------------------------------------------------------------
# do-calculus: the three rules exactly as stated on the slide, on random DAGs
# ---------------------------------------------------------------------------
S = "do-calculus"
rg = np.random.default_rng(31)
applied = {1: 0, 2: 0, 3: 0}
viol = {1: 0, 2: 0, 3: 0}
for g in range(25):
    V_ = [f"v{i}" for i in range(5)]
    Eg = [(V_[i], V_[j]) for i in range(5) for j in range(i + 1, 5) if rg.random() < 0.5]
    m = BinSCM(V_, Eg, seed=500 + g, lo=0.15, hi=0.85)
    for y_, t_, z_ in itertools.permutations(V_, 3):
        others = [v for v in V_ if v not in (y_, t_, z_)]
        for kW in range(2):
            for W in itertools.combinations(others, kW):
                W = list(W)
                Ebar = [(a, b) for a, b in Eg if b != t_]                         # G_{bar T}
                cond = [t_] + W
                # Rule 1
                if dsep_moral(Ebar, y_, z_, cond):
                    applied[1] += 1
                    for tv, zv, *wv in itertools.product((0, 1), repeat=2 + len(W)):
                        wd = dict(zip(W, wv))
                        lhs = m.prob({y_: 1}, {z_: zv, **wd}, do={t_: tv})
                        rhs = m.prob({y_: 1}, wd, do={t_: tv})
                        viol[1] += abs(lhs - rhs) > 1e-10
                # Rule 2
                E2 = [(a, b) for a, b in Ebar if a != z_]                          # G_{bar T, underline Z}
                if dsep_moral(E2, y_, z_, cond):
                    applied[2] += 1
                    for tv, zv, *wv in itertools.product((0, 1), repeat=2 + len(W)):
                        wd = dict(zip(W, wv))
                        lhs = m.prob({y_: 1}, wd, do={t_: tv, z_: zv})
                        rhs = m.prob({y_: 1}, {z_: zv, **wd}, do={t_: tv})
                        viol[2] += abs(lhs - rhs) > 1e-10
                # Rule 3: Z(W) = Z-nodes that are not ancestors of any W-node in G_{bar T}
                zw = [] if (W and z_ in ancestors(Ebar, set(W))) else [z_]
                E3 = [(a, b) for a, b in Ebar if b not in zw]
                if dsep_moral(E3, y_, z_, cond):
                    applied[3] += 1
                    for tv, zv, *wv in itertools.product((0, 1), repeat=2 + len(W)):
                        wd = dict(zip(W, wv))
                        lhs = m.prob({y_: 1}, wd, do={t_: tv, z_: zv})
                        rhs = m.prob({y_: 1}, wd, do={t_: tv})
                        viol[3] += abs(lhs - rhs) > 1e-10
for k_ in (1, 2, 3):
    c.true(f"{S}: rule {k_} as stated holds whenever its graph condition holds (25 random 5-node SCMs)",
           viol[k_] == 0 and applied[k_] > 50, f"applied {applied[k_]} times, {viol[k_]} violations")


# ---------------------------------------------------------------------------
# Counterfactuals
# ---------------------------------------------------------------------------
S = "Counterfactuals in an SCM"
U_ = 1 - 0                       # abduction: U_Y = Y - T with T = 0, Y = 1
c.close(f"{S}: Y := T + U_Y, observed T=0, Y=1 -> Y_i(1)", 1 + U_, 2, 0)
c.close(f"{S}: ... and tau_i = Y_i(1) - Y_i(0) = 2 - 1", (1 + U_) - (0 + U_), 1, 0)
cf_ok, u_after = True, []
for f, y1_after in ((lambda t, u: u, 0), (lambda t, u: t ^ u, 1)):
    for t in (0, 1):
        p_do = sum(0.5 * f(t, u) for u in (0, 1))
        cf_ok &= abs(p_do - 0.5) < 1e-12
    us = [u for u in (0, 1) if f(0, u) == 0]          # abduction from T = 0, Y = 0 (failed on B)
    u_after += us
    cf_ok &= len(us) == 1 and f(1, us[0]) == y1_after
c.true(f"{S}: Y:=U_Y and Y:=T xor U_Y agree on P(Y=1|do(t)) = 0.5 but give Y(1) = 0 vs 1 after T=0, Y=0", cf_ok)
c.true(f"{S}: after T=0, Y=0, abduction gives U_Y = 0 in both models", u_after == [0, 0], str(u_after))
cf_sl = slide("Counterfactuals in an SCM")
for s_ in ["$Y := T + U_Y$. We observed $T = 0,\\ Y = 1$", "this unit's $Y_i(1) = 2$", "its effect is $\\tau_i = 1$", "**failed on B** ($T = 0,\\ Y = 0$, so $U_Y = 0$ in both models)",
           "The first model says no, $Y_i(1) = 0$; the second says yes, $Y_i(1) = 1 \\oplus 0 = 1$"]:
    c.true(f"{S}: slide says '{s_}'", s_ in cf_sl)
# Footnote: from the experiment, P(Y(1)=1) = P(Y(0)=1) = 0.5. The share of B's failures that A would have saved,
# P(Y(1)=1 | Y(0)=0) = P(Y(1)=1, Y(0)=0) / P(Y(0)=0), ranges over [0, 1] across joint laws with these margins;
# monotonicity (Y(1) >= Y(0)) forces it to 0, the value of Y := U_Y; XOR (Y(1) = 1 - Y(0)) violates monotonicity and gives 1.
ps_vals = []
for q in np.linspace(0, 0.5, 51):                 # q = P(Y(1)=1, Y(0)=0); margins 0.5/0.5 fix the rest
    joint = {(1, 0): q, (0, 1): q, (1, 1): 0.5 - q, (0, 0): 0.5 - q}
    ps_vals.append(joint[1, 0] / (joint[1, 0] + joint[0, 0]))
c.true(f"{S} footnote: without monotonicity the experiment allows any value from 0 to 1", min(ps_vals) == 0 and abs(max(ps_vals) - 1) < 1e-12)
mono = [v_ for q, v_ in zip(np.linspace(0, 0.5, 51), ps_vals) if q == 0]   # monotone: no (Y(1)=0, Y(0)=1) units, so q = 0
c.true(f"{S} footnote: monotonicity gives 0; the XOR model (A harms those B cures) breaks it",
       mono == [0.0] and any(f1 == 0 and f0 == 1 for f1, f0 in ((1 ^ u, 0 ^ u) for u in (0, 1))))
c.true(f"{S}: XOR in words: A cures exactly the patients B fails, and the reverse",
       all((1 ^ u) == 1 - u for u in (0, 1)) and "A cures exactly the patients B fails, and the reverse" in cf_sl)
c.true(f"{S} footnote: monotonicity + equal cure rates (0.5, 0.5) force Y(1) = Y(0) for everyone ('they cure the same patients')",
       "A and B cure equally often, so then they cure the same patients" in cf_sl and mono == [0.0])
c.true(f"{S} footnote text", "*Monotonicity* (A never harms anyone B would have cured) rules out the XOR model and pins it at 0" in cf_sl and "anywhere from 0 to 1" in cf_sl)
c.true(f"{S}: no bare U left in the worked examples (U_Y throughout)",
       "Y := T + U$" not in cf_sl and "Y := U$" not in cf_sl and "P(U)" not in cf_sl)


# ---------------------------------------------------------------------------
# Adjusting, seen in 3D (adjust scene, assets/three-scenes.js; notes in Classical Estimation)
# ---------------------------------------------------------------------------
S = "Adjusting, seen in 3D (adjust scene)"
rng = mulberry32(42)
base = []
for _ in range(600):
    x_ = rng()
    zt = randn(rng)
    zy = randn(rng)
    base.append((x_, zt, zy))
base = np.array(base)


def adjust_run(s, x0):
    x, zt, zy = base.T
    t = 0.5 + s * (x - 0.5) + 0.2 * zt
    y = 1 + 1 * t - 2.5 * x + 0.18 * zy
    naive = np.linalg.lstsq(np.c_[np.ones_like(t), t], y, rcond=None)[0][1]
    full = np.linalg.lstsq(np.c_[np.ones_like(t), t, x], y, rcond=None)[0][1]
    sl = np.abs(x - x0) <= 0.05
    slope = np.linalg.lstsq(np.c_[np.ones(sl.sum()), t[sl]], y[sl], rcond=None)[0][1] if sl.sum() > 5 else None
    return naive, full, slope, int(sl.sum())


nv, fu, sl_, ns = adjust_run(1.0, 0.5)
c.close(f"{S} notes: shadow slope Y on T alone, default s=1", nv, -0.71, 0.005)
c.close(f"{S} notes: slice slope at X=0.5", sl_, 0.90, 0.005)
c.true(f"{S} notes: 'about 50 patients' in a slice (X=0.5)", 45 <= ns <= 65, f"{ns} patients")
c.close(f"{S} notes: plane beta_T", fu, 1.01, 0.005)
sl_all = np.array([adjust_run(1.0, xi / 100)[2] for xi in range(10, 91)])
c.close(f"{S} notes: slice slope 'moves by about +-0.1 from slice to slice' (SD over the X slider)",
        sl_all.std(), 0.1, 0.03)
c.close(f"{S} notes: shadow slope at s=0", adjust_run(0.0, 0.5)[0], 0.86, 0.005)
VX = 1 / 12
c.close(f"{S}: population shadow slope at s=1, 1 - 2.5 Var(X)/(Var(X)+0.04)", 1 - 2.5 * VX / (VX + 0.04), -0.71, 0.03)
c.close(f"{S}: population slice slope, 1 - 2.5 (0.01/12)/(0.01/12+0.04) (notes: 'pulls it down a little')",
        1 - 2.5 * (0.01 / 12) / (0.01 / 12 + 0.04), 0.95, 0.005)
# Status-box verdicts over the whole slider grid (s in 0..1.2 step .05, X in 0.10..0.90 step .01).
v_ok, worst = True, None
for si in range(25):
    s_ = round(si * 0.05, 2)
    for xi in range(10, 91):
        nv, fu, sl_, ns = adjust_run(s_, xi / 100)
        if s_ >= 0.05 and nv < 0:      # "Inside a slice of X it slopes up"
            v_ok &= sl_ is not None and sl_ > 0
        if s_ >= 0.05 and nv >= 0:     # "The shadow understates the effect"
            v_ok &= nv < 1
        v_ok &= abs(fu - 1.012) < 0.001
c.true(f"{S}: status-box verdicts true at every slider position; plane beta_T = +1.01 for every s", v_ok)

c.true("Backdoor: d-separation gloss restates rule (ii) only and keeps rule (i)", "Rule (ii) in d-separation terms" in deck_text and "that test alone would accept a mediator" in deck_text)
c.true("do-calculus: backdoor derivation splits rules (ii) and (i)", "backdoor criterion's rule (ii)" in deck_text and "that is rule (i)." in deck_text)
c.done()
