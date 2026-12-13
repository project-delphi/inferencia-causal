#!/usr/bin/env python3
"""Regression suite for the Section 3 additions on mediation and causal discovery (fragment "graphs-plus").

Slides covered: "Direct and indirect effects: Berkeley's real question", "Direct and indirect effects on the
real numbers", "Where do graphs come from? Learning structure from data", "The PC algorithm, live" and
"Breaking the symmetry, and the wider family".

What is checked, and against what independent truth:

* Berkeley: the six-department counts (R's UCBAdmissions, embedded below) reproduce every percentage of the
  Foundations table and the counts in the widget; every mediation number on the slides, readouts and notes
  (TE, CDE per department, E[Y(1, M(0))], E[Y(0, M(1))], both NDE + NIE splits, the all-applicants mix);
  the mediation formula equals the cross-world definition in an SCM that meets its assumptions (exact
  enumeration); it is biased when department and admission share a cause; and an M-Y confounder affected by
  T makes the NDE non-identified (two SCMs, same observed law, different NDE).
* Markov equivalence: the four three-node fingerprints by two independent d-separation algorithms; same
  skeleton + v-structures <=> same d-separations; the kidney-stone triangle has no testable independence.
* Kidney stones: the likelihood-ratio tests quoted in the notes, and PC on the 700 patients (G-tests) really
  reports treatment -> size <- success.
* PC: the deck's grCdPC/grCdTest/... are ported line by line (pc_*). (a) With a d-separation oracle, the
  port returns exactly the CPDAG computed by brute force (all DAGs with the same skeleton and v-structures)
  on 300 random DAGs with 5-7 nodes. (b) The SEM of the slide has unit variances and the partial correlation
  quoted. (c) Fisher-z: the port's partial correlations and p-values equal an independent computation
  (residual regression + scipy) for every pair and conditioning set. (d) Every number of the notes for the
  default sample (seed 65) and the frequencies over 400 "New sample" seeds. (e) A mirror of the readout's
  branching: each message is reached, and its claim is true in every state where it shows (7 n x 4 alpha x
  40 seeds); Diet -> BP really is the weakest edge.
  The port was also checked against the deck's own JavaScript run under node on 7 n x 4 alpha x 25 seeds
  (identical outputs); see the fragment's notes.
* LiNGAM widget: the dependence scores at the default seed, their population values (0 and 3/7 by exact
  moments, plus Monte Carlo), the claims about 200 resamples, and both readout messages.
* Mediation readout: the claims in the words of each of its three messages.

Run: cd verify && python3 12_mediation_discovery.py      (Python 3.9, numpy, scipy)
"""
import itertools
import math
import os
import re

import numpy as np
from scipy.stats import chi2, norm

from deckjs import Checker, mulberry32, pnorm, randn

HERE = os.path.dirname(os.path.abspath(__file__))
DECK = os.path.join(HERE, "..", "index.en.qmd")
FRAG = os.environ.get("GRAPHS_PLUS_FRAGMENT", "")
c = Checker("12 Mediation and causal discovery (Section 3, optional + core slides)")
# slide titles, for the check labels
MED = "Direct and indirect effects on the real numbers"
WD = "Where do graphs come from? Learning structure from data"
PC = "The PC algorithm, live"
LG = "Breaking the symmetry, and the wider family"

with open(DECK, encoding="utf-8") as fh:
    deck_text = fh.read()
src = deck_text
if "grCdPC" not in src and FRAG and os.path.exists(FRAG):
    with open(FRAG, encoding="utf-8") as fh:
        src = fh.read()                       # before integration: read the fragment itself
HAVE_SRC = "grCdPC" in src
c.true("[Setup] slides found (deck, or GRAPHS_PLUS_FRAGMENT before integration)", HAVE_SRC)


def pct(x):
    return 100 * x


# ---------------------------------------------------------------------------
# 1. Berkeley 1973, six largest departments: R's UCBAdmissions (admitted, applied)
#    > ftable(UCBAdmissions, row.vars = c("Dept", "Gender"))
# ---------------------------------------------------------------------------
MEN = [(512, 825), (353, 560), (120, 325), (138, 417), (53, 191), (22, 373)]
WOM = [(89, 108), (17, 25), (202, 593), (131, 375), (94, 393), (24, 341)]
S = f"[{MED}] data"
nm_, nw_ = np.array([b for _, b in MEN]), np.array([b for _, b in WOM])
rm, rw = np.array([a / b for a, b in MEN]), np.array([a / b for a, b in WOM])
pm, pw = nm_ / nm_.sum(), nw_ / nw_.sum()
c.close(f"{S}: men applied", nm_.sum(), 2691, 0)
c.close(f"{S}: women applied", nw_.sum(), 1835, 0)

# the Foundations table (deck) must match these counts
rows = re.findall(r"^\| D(\d) \| (\d+) \| \**([\d.]+) %\** \| (\d+) \| \**([\d.]+) %\** \|$", deck_text, re.M)
c.true(f"{S}: Foundations table has six department rows", len(rows) == 6, f"found {len(rows)}")
for d, mapp, madm, wapp, wadm in rows:
    k = int(d) - 1
    ok = (int(mapp) == MEN[k][1] and int(wapp) == WOM[k][1] and abs(pct(rm[k]) - float(madm)) < 0.05
          and abs(pct(rw[k]) - float(wadm)) < 0.05)
    c.true(f"{S}: Foundations row D{d} matches UCBAdmissions", ok)

# the widget's counts
m = re.search(r"men: (\[\[.*?\]\]),.*?\n\s*women: (\[\[.*?\]\])", src, re.S)
if m:
    c.true(f"{S}: widget counts (grMdData) = UCBAdmissions",
           [tuple(x) for x in eval(m.group(1))] == MEN and [tuple(x) for x in eval(m.group(2))] == WOM)
else:
    c.true(f"{S}: widget counts (grMdData) found", False)

# ---------------------------------------------------------------------------
# 2. Mediation numbers (slides, readouts, notes)
# ---------------------------------------------------------------------------
S = f"[{MED}]"
y00, y11 = (rm * pm).sum(), (rw * pw).sum()       # men's, women's actual admission rates
y10, y01 = (rw * pm).sum(), (rm * pw).sum()       # E[Y(1, M(0))], E[Y(0, M(1))] by the mediation formula
TE = pct(y11 - y00)
c.close(f"{S}: men's admission rate (%)", pct(y00), 44.5, 0.05)
c.close(f"{S}: women's admission rate (%)", pct(y11), 30.4, 0.05)
c.close(f"{S}: total effect (pp)", TE, -14.2, 0.05)
for k, want in enumerate([20.3, 5.0, -2.9, 1.8, -3.8, 1.1]):
    c.close(f"{S}: CDE D{k + 1} (pp)", pct(rw[k] - rm[k]), want, 0.05)
c.true(f"{S}: women do better in 4 of 6 departments", int((rw > rm).sum()) == 4)
z = (rw - rm) / np.sqrt(rw * (1 - rw) / nw_ + rm * (1 - rm) / nm_)
c.true(f"{S}: 'no department judged women's files clearly more harshly': both negative gaps have |z| < 1.96",
       all(abs(z[k]) < 1.96 for k in range(6) if rw[k] < rm[k]), f"z = {np.round(z, 2)}")
c.close(f"{S}: E[Y(1, M(0))], women's rates in men's mix (%)", pct(y10), 51.6, 0.05)
c.close(f"{S}: NDE, men's choices as reference (pp)", pct(y10 - y00), 7.1, 0.05)
c.close(f"{S}: NIE, judged as women's files (pp)", pct(y11 - y10), -21.3, 0.05)
c.close(f"{S}: E[Y(0, M(1))], men's rates in women's mix (%)", pct(y01), 30.2, 0.05)
c.close(f"{S}: NDE, women's choices as reference (pp)", pct(y11 - y01), 0.1, 0.05)
c.close(f"{S}: NIE, judged as men's files (pp)", pct(y01 - y00), -14.3, 0.05)
c.close(f"{S}: both splits add up to TE", pct(y10 - y00) + pct(y11 - y10) - (pct(y11 - y01) + pct(y01 - y00)), 0, 1e-12)
c.close(f"{S}: NDE = CDEs averaged over men's mix", pct(((rw - rm) * pm).sum()), pct(y10 - y00), 1e-12)
c.close(f"{S}: D1 share of men's applications (%)", pct(pm[0]), 31, 0.5)
c.close(f"{S}: D1 share of women's applications (%)", pct(pw[0]), 6, 0.5)
pall = (nm_ + nw_) / (nm_ + nw_).sum()
c.close(f"{S}: all-applicants mix, men (%) (Foundations)", pct((rm * pall).sum()), 38.7, 0.05)
c.close(f"{S}: all-applicants mix, women (%) (Foundations)", pct((rw * pall).sum()), 43.0, 0.05)
c.close(f"{S}: all-applicants mix, difference (pp)", pct(((rw - rm) * pall).sum()), 4.3, 0.05)

# readout mirror: the widget has three deterministic states; check the words of each message
R_ = f"[{MED} · readout]"
cde = pct(rw - rm)
c.true(f"{R_} 'CDE by department': the range quoted runs from D5 (smallest) to D1 (largest)",
       int(np.argmin(cde)) == 4 and int(np.argmax(cde)) == 0, f"CDE = {np.round(cde, 1)}")
c.true(f"{R_} 'CDE by department': 'four gaps favour women'", int((cde > 0).sum()) == 4, f"CDE = {np.round(cde, 1)}")
c.true(f"{R_} 'CDE by department': 'the two against them are under 4 pp' (D3 and D5)",
       list(np.where(cde < 0)[0]) == [2, 4] and bool((cde[cde < 0] > -4).all()), f"CDE = {np.round(cde, 1)}")
c.true(f"{R_} 'CDE by department': 'D1 ... rests on only 108 women'", int(nw_[0]) == 108, f"women in D1 = {nw_[0]}")
c.true(f"{R_} 'CDE by department': wording in the deck",
       "four gaps favour women, and the two against them are under 4 pp" in src and "rests on only 108 women" in src)
c.true(f"{R_} 'men's mix': women's files admitted more than men's", y10 > y00)
c.true(f"{R_} 'men's mix': 'all of the gap, and more, runs through department choice' (NIE < TE < 0)",
       pct(y11 - y10) < TE < 0)
c.true(f"{R_} 'women's mix': men's files 'about' women's rate (within 0.5 pp)", abs(pct(y01 - y11)) < 0.5)
c.true(f"{R_} 'women's mix': the NDE changed between the two splits", abs(pct(y10 - y00) - pct(y11 - y01)) > 1)

# 2b. The mediation formula equals the cross-world definition when its assumptions hold.
#     SCM: T ~ Bern(q); M := f(T, U_M); Y := g(T, M, U_Y), U_M and U_Y independent. Exact enumeration.
q = nw_.sum() / (nm_.sum() + nw_.sum())
PM = {0: pm, 1: pw}                                    # P(M(t) = m)
PY = {0: rm, 1: rw}                                    # P(Y(t, m) = 1)
true_y10 = sum(PM[0][mm] * PY[1][mm] for mm in range(6))   # E[Y(1, M(0))]: M from world 0, Y from world 1
# observed law: P(m | t) and P(y | t, m) computed from the joint, then the formula
joint = {(t, mm): (q if t else 1 - q) * PM[t][mm] for t in (0, 1) for mm in range(6)}
pm_t = {t: np.array([joint[(t, mm)] for mm in range(6)]) / sum(joint[(t, mm)] for mm in range(6)) for t in (0, 1)}
formula_y10 = sum(pm_t[0][mm] * PY[1][mm] for mm in range(6))
c.close(f"{S}: SCM meeting the assumptions: formula = cross-world E[Y(1, M(0))]", formula_y10, true_y10, 1e-12)

# 2c. Assumption (3) fails: an unmeasured U (preparation) drives department choice and admission.
#     Exact computation: the formula applied to the observed law is biased for the true NDE.
pu = 0.5
pM1 = lambda t, u: [0.15 + 0.5 * u - 0.1 * t, 0.85 - 0.5 * u + 0.1 * t]   # two departments: competitive (0), easy (1)
pY1 = lambda t, mm, u: [0.15, 0.6][mm] + 0.25 * u                       # no direct effect of T at all
NDE_true = sum((pu if u else 1 - pu) * pM1(0, u)[mm] * (pY1(1, mm, u) - pY1(0, mm, u))
               for u in (0, 1) for mm in (0, 1))
obs = {}
for t in (0, 1):
    for mm in (0, 1):
        pmu = [(pu if u else 1 - pu) * pM1(t, u)[mm] for u in (0, 1)]
        obs[(t, mm)] = (sum(pmu), sum(pmu[u] * pY1(t, mm, u) for u in (0, 1)) / sum(pmu))
pm_obs = {t: [obs[(t, mm)][0] for mm in (0, 1)] for t in (0, 1)}
NDE_formula = sum((obs[(1, mm)][1] - obs[(0, mm)][1]) * pm_obs[0][mm] for mm in (0, 1))
c.true(f"{S}: M-Y confounding breaks the formula (true NDE 0, formula {NDE_formula:+.3f})",
       abs(NDE_true) < 1e-12 and abs(NDE_formula) > 0.01)

# 2d. Assumption (4): an M-Y confounder L affected by T (undergraduate major), fully observed.
#     Two SCMs with the same observed law but different NDE: only the coupling of L(0) and L(1) differs.
P_L = {0: 0.3, 1: 0.6}
couplings = {"comonotone": {(1, 1): 0.3, (0, 1): 0.3, (0, 0): 0.4, (1, 0): 0.0},
             "antitone": {(1, 1): 0.0, (0, 1): 0.6, (0, 0): 0.1, (1, 0): 0.3}}
pMgivenL = lambda l: 0.2 + 0.6 * l                      # P(M = 1 | L)
pYgiven = lambda t, mm, l: 0.1 + 0.2 * t + 0.5 * mm * l  # P(Y = 1 | T, M, L)
nde = {}
for name, cp in couplings.items():
    assert abs(sum(v for (a, b), v in cp.items() if a == 1) - P_L[0]) < 1e-12
    assert abs(sum(v for (a, b), v in cp.items() if b == 1) - P_L[1]) < 1e-12
    e10 = sum(pr * sum((pMgivenL(l0) if mm else 1 - pMgivenL(l0)) * pYgiven(1, mm, l1) for mm in (0, 1))
              for (l0, l1), pr in cp.items())
    e00 = sum(pr * sum((pMgivenL(l0) if mm else 1 - pMgivenL(l0)) * pYgiven(0, mm, l0) for mm in (0, 1))
              for (l0, l1), pr in cp.items())
    nde[name] = e10 - e00
# observed law P(L, M, Y | T = t) depends only on the marginal P(L(t)), the same in both models
c.true(f"{S}: recanting witness: same observed law, NDE {nde['comonotone']:.2f} vs {nde['antitone']:.2f}",
       abs(nde["comonotone"] - nde["antitone"]) > 0.05)


# ---------------------------------------------------------------------------
# 3. d-separation, two independent algorithms, and Markov equivalence
# ---------------------------------------------------------------------------
def parents(E, v):
    return {a for a, b in E if b == v}


def ancestors(E, Vs):
    out, stack = set(Vs), list(Vs)
    while stack:
        v = stack.pop()
        for a in parents(E, v):
            if a not in out:
                out.add(a)
                stack.append(a)
    return out


def dsep_moral(E, x, y, Z):
    """Lauritzen: x, y d-separated by Z iff separated in the moralised ancestral graph after deleting Z."""
    A = ancestors(E, {x, y} | set(Z))
    und = {v: set() for v in A}
    for a, b in E:
        if a in A and b in A:
            und[a].add(b)
            und[b].add(a)
    for v in A:
        ps = [p for p in parents(E, v) if p in A]
        for p1, p2 in itertools.combinations(ps, 2):
            und[p1].add(p2)
            und[p2].add(p1)
    seen, stack = {x}, [x]
    while stack:
        v = stack.pop()
        for w in und[v]:
            if w in Z or w in seen:
                continue
            if w == y:
                return False
            seen.add(w)
            stack.append(w)
    return True


def dsep_paths(E, x, y, Z):
    """Path enumeration with the chain/fork/collider rule (the definition on the d-separation slide)."""
    nb = {}
    for a, b in E:
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)
    desc = lambda v: {b for b in ancestors([(q, p) for p, q in E], {v})}   # descendants incl. v
    edge = set(E)

    def walk(path):
        last = path[-1]
        if last == y:
            yield list(path)
            return
        for n in nb.get(last, ()):
            if n not in path:
                yield from walk(path + [n])

    for p in walk([x]):
        blocked = False
        for i in range(1, len(p) - 1):
            v = p[i]
            col = (p[i - 1], v) in edge and (p[i + 1], v) in edge
            if col and not (desc(v) & set(Z)):
                blocked = True
            if not col and v in Z:
                blocked = True
        if not blocked:
            return False
    return True


S = f"[{WD}] fingerprints"
graphs = {"chain A→B→C": [("A", "B"), ("B", "C")], "chain A←B←C": [("B", "A"), ("C", "B")],
          "fork A←B→C": [("B", "A"), ("B", "C")], "collider A→B←C": [("A", "B"), ("C", "B")]}
for name, E in graphs.items():
    for algo in (dsep_moral, dsep_paths):
        marg, cond = algo(E, "A", "C", set()), algo(E, "A", "C", {"B"})
        want = (True, False) if "collider" in name else (False, True)
        c.true(f"{S}: {name} [{algo.__name__}]: A⊥C {marg}, A⊥C|B {cond}", (marg, cond) == want)


def skeleton(E):
    return {frozenset(e) for e in E}


def vstructs(E):
    sk, out = skeleton(E), set()
    for v in {b for _, b in E}:
        ps = sorted(parents(E, v))
        for a, b in itertools.combinations(ps, 2):
            if frozenset((a, b)) not in sk:
                out.add((a, v, b))
    return out


def all_dseps(E, V):
    out = set()
    for x, y in itertools.combinations(sorted(V), 2):
        rest = [v for v in V if v not in (x, y)]
        for k in range(len(rest) + 1):
            for Z in itertools.combinations(rest, k):
                if dsep_moral(E, x, y, set(Z)):
                    out.add((x, y, Z))
    return out


V3 = ["A", "B", "C"]
three = list(graphs.values())[:3]
c.true(f"{S}: chains and fork: same skeleton, no v-structure, same d-separations",
       len({frozenset(skeleton(E)) for E in three}) == 1 and all(not vstructs(E) for E in three)
       and len({frozenset(all_dseps(E, V3)) for E in three}) == 1)
c.true(f"{S}: the collider differs from them", all_dseps(graphs["collider A→B←C"], V3) != all_dseps(three[0], V3))
tri = [E for E in ([(a, b), (a, cc), (b, cc)] for a, b, cc in itertools.permutations(["X", "T", "Y"]))]
c.true(f"{S}: kidney-stone triangle: 6 orderings, none implies any independence",
       len(tri) == 6 and all(not all_dseps(E, ["X", "T", "Y"]) for E in tri))

# ---------------------------------------------------------------------------
# 4. Kidney stones: the tests quoted, and what PC concludes from the 700 patients
# ---------------------------------------------------------------------------
S = f"[{WD} · kidney stones]"
cells = {(1, 0): (81, 87), (1, 1): (192, 263), (0, 0): (234, 270), (0, 1): (55, 80)}   # (T, X large): (succ, n)
rows = []
for (t, x), (s_, n_) in cells.items():
    rows += [(t, x, 1)] * s_ + [(t, x, 0)] * (n_ - s_)
KS = np.array(rows)                     # columns T (1 = A), X (1 = large), Y (1 = success)


def g_test(D, i, j, Sset):
    """Likelihood-ratio (G) test of column i independent of column j given columns Sset (all binary)."""
    G, df = 0.0, 0
    strata = [()] if not Sset else list(itertools.product((0, 1), repeat=len(Sset)))
    for s_ in strata:
        mask = np.all(D[:, list(Sset)] == np.array(s_), axis=1) if Sset else np.ones(len(D), bool)
        tab = np.array([[np.sum((D[mask, i] == a) & (D[mask, j] == b)) for b in (0, 1)] for a in (0, 1)], float)
        if tab.sum() == 0:
            continue
        e = np.outer(tab.sum(1), tab.sum(0)) / tab.sum()
        nz = tab > 0
        G += 2 * (tab[nz] * np.log(tab[nz] / e[nz])).sum()
        df += 1
    return chi2.sf(G, df)


c.close(f"{S}: A's success rate (%)", 100 * KS[KS[:, 0] == 1, 2].mean(), 78.0, 0.05)
c.close(f"{S}: B's success rate (%)", 100 * KS[KS[:, 0] == 0, 2].mean(), 82.6, 0.05)
c.close(f"{S}: treatment–success independence, p", g_test(KS, 0, 2, []), 0.13, 0.005)
c.close(f"{S}: … within stone sizes, p", g_test(KS, 0, 2, [1]), 0.18, 0.005)
c.true(f"{S}: size–treatment and size–success clearly dependent (p < 1e-6, with or without the third)",
       max(g_test(KS, 1, 0, []), g_test(KS, 1, 2, []), g_test(KS, 1, 0, [2]), g_test(KS, 1, 2, [0])) < 1e-6)


# ---------------------------------------------------------------------------
# 5. Line-by-line port of the deck's PC code (grCdSubsets, grCdPC, grCdCompare, grCdInv, grCdPcor, grCdTest)
# ---------------------------------------------------------------------------
def pc_subsets(arr, k):
    return [list(s) for s in itertools.combinations(arr, k)]     # lexicographic, as the JS recursion


def pc_run(indep, p):
    adj = [[i != j for j in range(p)] for i in range(p)]
    sep, removed, n_tests = {}, [], 0
    l = 0
    while True:
        nb = [[j for j in range(p) if adj[i][j]] for i in range(p)]
        more = False
        for i in range(p):
            for j in nb[i]:
                if not adj[i][j]:
                    continue
                cand = [k for k in nb[i] if k != j]
                if len(cand) < l:
                    continue
                more = True
                for Sset in pc_subsets(cand, l):
                    n_tests += 1
                    t = indep(i, j, Sset)
                    if t["indep"]:
                        adj[i][j] = adj[j][i] = False
                        sep[(i, j)] = sep[(j, i)] = Sset
                        removed.append(dict(i=min(i, j), j=max(i, j), S=Sset, p=t["p"], r=t.get("r")))
                        break
        if not more:
            break
        l += 1
    head = [[False] * p for _ in range(p)]
    vs = []
    for i in range(p):
        for j in range(i + 1, p):
            if adj[i][j]:
                continue
            for k in range(p):
                if adj[i][k] and adj[j][k] and k not in sep[(i, j)]:
                    head[i][k] = head[j][k] = True
                    vs.append((i, k, j))
    und = lambda a, b: adj[a][b] and not head[a][b] and not head[b][a]
    dr = lambda a, b: adj[a][b] and head[a][b] and not head[b][a]
    meek, changed = [], True
    while changed:
        changed = False
        for a in range(p):
            for b in range(p):
                if a == b or not und(a, b):
                    continue
                rule = 0
                for cc in range(p):
                    if not rule and cc != b and dr(cc, a) and not adj[cc][b]:
                        rule = 1
                for cc in range(p):
                    if not rule and dr(a, cc) and dr(cc, b):
                        rule = 2
                for cc in range(p):
                    for d in range(cc + 1, p):
                        if (not rule and not adj[cc][d] and und(a, cc) and und(a, d)
                                and dr(cc, b) and dr(d, b)):
                            rule = 3
                if rule:
                    head[a][b] = True
                    meek.append((a, b, rule))
                    changed = True
    return dict(adj=adj, head=head, sep=sep, removed=removed, vstruct=vs, meek=meek, n_tests=n_tests)


def pc_compare(L, true_edges, p):
    T = [[False] * p for _ in range(p)]
    for a, b in true_edges:
        T[a][b] = True
    out = []
    for i in range(p):
        for j in range(i + 1, p):
            inT, inL = T[i][j] or T[j][i], L["adj"][i][j]
            if not inT and not inL:
                continue
            a, b = (j, i) if T[j][i] else (i, j)
            if inT and not inL:
                kind = "missing"
            elif not inT:
                kind = "extra"
            elif L["head"][a][b] and L["head"][b][a]:
                kind = "conflict"
            elif not L["head"][a][b] and not L["head"][b][a]:
                kind = "open"
            else:
                kind = "right" if L["head"][a][b] else "reversed"
            out.append((a, b, kind))
    return out


def pc_inv(A):
    n = len(A)
    M = [list(r) + [float(i == j) for j in range(n)] for i, r in enumerate(A)]
    for col in range(n):
        q = col
        for r in range(col + 1, n):
            if abs(M[r][col]) > abs(M[q][col]):
                q = r
        M[col], M[q] = M[q], M[col]
        d = M[col][col]
        M[col] = [v / d for v in M[col]]
        for r in range(n):
            if r != col:
                f = M[r][col]
                if f:
                    M[r] = [M[r][k] - f * M[col][k] for k in range(2 * n)]
    return [r[n:] for r in M]


def pc_pcor(R, i, j, Sset):
    if not Sset:
        return R[i][j]
    idx = [i, j] + list(Sset)
    P = pc_inv([[R[a][b] for b in idx] for a in idx])
    return -P[0][1] / math.sqrt(P[0][0] * P[1][1])


def pc_test(R, n, i, j, Sset):
    r = max(-0.9999999, min(0.9999999, pc_pcor(R, i, j, Sset)))
    zz = 0.5 * math.log((1 + r) / (1 - r)) * math.sqrt(n - len(Sset) - 3)
    return dict(r=r, p=2 * (1 - pnorm(abs(zz))))


# 5a. Oracle test: with exact d-separation answers PC must return the CPDAG, found here by brute force.
def cpdag_bruteforce(E, p):
    sk = sorted(tuple(sorted(e)) for e in E)
    vs = vstructs(E)
    members = []
    for bits in itertools.product((0, 1), repeat=len(sk)):
        F = [(a, b) if bit == 0 else (b, a) for (a, b), bit in zip(sk, bits)]
        order, indeg = [], {v: 0 for v in range(p)}
        for a, b in F:
            indeg[b] += 1
        ready = [v for v in range(p) if indeg[v] == 0]
        while ready:
            v = ready.pop()
            order.append(v)
            for a, b in F:
                if a == v:
                    indeg[b] -= 1
                    if indeg[b] == 0:
                        ready.append(b)
        if len(order) == p and vstructs(F) == vs:
            members.append(set(F))
    directed = set.intersection(*members)
    return members, {(a, b) for a, b in directed}


S = f"[{PC}] oracle"
rng_np = np.random.default_rng(2026)
n_ok, n_graphs, n_dsep_checked = 0, 300, 0
r_counts = {1: 0, 2: 0, 3: 0}
for g in range(n_graphs):
    p = int(rng_np.integers(5, 8))
    perm = rng_np.permutation(p)
    dens = rng_np.uniform(0.25, 0.6)
    E = [(int(perm[a]), int(perm[b])) for a in range(p) for b in range(a + 1, p) if rng_np.random() < dens]
    L = pc_run(lambda i, j, Sset: dict(indep=dsep_moral(E, i, j, set(Sset)), p=1.0), p)
    for (_, _, rule) in L["meek"]:
        r_counts[rule] += 1
    members, directed = cpdag_bruteforce(E, p)
    skel_ok = all(L["adj"][a][b] == (frozenset((a, b)) in skeleton(E)) for a in range(p) for b in range(p) if a != b)
    dirs = {(a, b) for a in range(p) for b in range(p) if a != b and L["adj"][a][b] and L["head"][a][b]
            and not L["head"][b][a]}
    bidir = any(L["adj"][a][b] and L["head"][a][b] and L["head"][b][a] for a in range(p) for b in range(p) if a != b)
    if skel_ok and dirs == directed and not bidir:
        n_ok += 1
    if p == 5 and n_dsep_checked < 40:        # Verma-Pearl, checked directly: every member has the same d-separations
        V = list(range(p))
        ref = all_dseps(E, V)
        if not all(all_dseps(sorted(F), V) == ref for F in members):
            n_ok -= 1000
        n_dsep_checked += 1
c.true(f"{S}: PC with a d-separation oracle = brute-force CPDAG on {n_graphs} random DAGs (5–7 nodes)",
       n_ok == n_graphs, f"{n_ok}/{n_graphs}; Meek rule uses R1 {r_counts[1]}, R2 {r_counts[2]}, R3 {r_counts[3]}; "
                         f"{n_dsep_checked} classes also checked member by member")
c.true(f"{S}: all three Meek rules were exercised", min(r_counts.values()) > 0)

# 5b. The slide's SEM
S = f"[{PC}] SEM"
NAMES = ["Age", "Exercise", "Diet", "Weight", "Blood pressure"]
TRUE_E = [(0, 1), (1, 3), (2, 3), (3, 4), (2, 4)]
B = np.zeros((5, 5))
B[1, 0], B[3, 1], B[3, 2], B[4, 3], B[4, 2] = -0.6, -0.5, 0.5, 0.6, 0.2
noise = np.array([1, 0.64, 1, 0.5, 0.48])
IB = np.linalg.inv(np.eye(5) - B)
SIG = IB @ np.diag(noise) @ IB.T
c.close(f"{S}: all variances 1", np.abs(np.diag(SIG) - 1).max(), 0, 1e-12)


def pcor_pop(i, j, Sset):
    idx = [i, j] + list(Sset)
    P = np.linalg.inv(SIG[np.ix_(idx, idx)])
    return -P[0, 1] / math.sqrt(P[0, 0] * P[1, 1])


c.close(f"{S}: population partial corr Diet–BP | Weight ('about 0.24')", pcor_pop(2, 4, [3]), 0.24, 0.005)
_, cp_dir = cpdag_bruteforce(TRUE_E, 5)
c.true(f"{S}: the CPDAG orients 4 of 5 edges and leaves Age — Exercise open",
       cp_dir == {(1, 3), (2, 3), (3, 4), (2, 4)})
Lo = pc_run(lambda i, j, Sset: dict(indep=dsep_moral(TRUE_E, i, j, set(Sset)), p=1.0), 5)
c.true(f"{S}: oracle PC uses Meek R1 for Weight → BP and R2 for Diet → BP",
       sorted(Lo["meek"]) == sorted([(3, 4, 1), (2, 4, 2)]))
c.true(f"{S}: the code's SEM coefficients match the slide", HAVE_SRC and all(s_ in src for s_ in (
    "ex = -0.6 * age + 0.8 * randn(rng)", "w = -0.5 * ex + 0.5 * diet + Math.SQRT1_2 * randn(rng)",
    "bp = 0.6 * w + 0.2 * diet + Math.sqrt(0.48) * randn(rng)"))
       and "\\text{BP} = 0.6\\,\\text{Weight} + 0.2\\,\\text{Diet}" in src)


def sim_port(seed, N):
    """grCdSim, line by line (same random stream as the browser)."""
    rng = mulberry32(seed)
    X = np.empty((N, 5))
    for k in range(N):
        age = randn(rng)
        ex = -0.6 * age + 0.8 * randn(rng)
        diet = randn(rng)
        w = -0.5 * ex + 0.5 * diet + math.sqrt(0.5) * randn(rng)
        bp = 0.6 * w + 0.2 * diet + math.sqrt(0.48) * randn(rng)
        X[k] = (age, ex, diet, w, bp)
    return X


def corr_port(X, n):
    p = X.shape[1]
    m = [sum(X[k][a] / n for k in range(n)) for a in range(p)]
    C = [[0.0] * p for _ in range(p)]
    for k in range(n):
        for a in range(p):
            for b in range(a, p):
                C[a][b] += (X[k][a] - m[a]) * (X[k][b] - m[b])
    for a in range(p):
        for b in range(a, p):
            C[b][a] = C[a][b]
    return [[C[a][b] / math.sqrt(C[a][a] * C[b][b]) for b in range(p)] for a in range(p)]


def run_seed(X, n, alpha, R=None):
    R = corr_port(X, n) if R is None else R
    tests = []

    def indep(i, j, Sset):
        t = pc_test(R, n, i, j, Sset)
        tests.append(dict(i=i, j=j, S=Sset, **t))
        return dict(t, indep=t["p"] >= alpha)

    L = pc_run(indep, 5)
    return L, pc_compare(L, TRUE_E, 5), tests


X65 = sim_port(65, 2000)
big = sim_port(7, 2000)
c.close(f"{S}: seeded sample matches the SEM (max |corr − truth|, n = 2000)",
        np.abs(np.corrcoef(big.T) - SIG).max(), 0, 0.06)
Xmc = np.random.default_rng(1).standard_normal((400000, 5)) * np.sqrt(noise)
Xmc = Xmc @ IB.T
c.close(f"{S}: Monte Carlo (400k) of the SEM reproduces the analytic correlations",
        np.abs(np.corrcoef(Xmc.T) - SIG).max(), 0, 0.005)

# 5c. Fisher z: port vs an independent computation, every pair and conditioning set
S = f"[{PC}] Fisher z"
worst_r, worst_p = 0.0, 0.0
for n in (30, 50, 500, 2000):
    R = corr_port(X65, n)
    D = X65[:n]
    for i, j in itertools.combinations(range(5), 2):
        rest = [k for k in range(5) if k not in (i, j)]
        for k in range(4):
            for Sset in itertools.combinations(rest, k):
                Z = np.column_stack([np.ones(n)] + [D[:, s_] for s_ in Sset])
                ri = D[:, i] - Z @ np.linalg.lstsq(Z, D[:, i], rcond=None)[0]
                rj = D[:, j] - Z @ np.linalg.lstsq(Z, D[:, j], rcond=None)[0]
                r_ind = ri @ rj / math.sqrt((ri @ ri) * (rj @ rj))
                p_ind = 2 * norm.sf(abs(math.atanh(r_ind)) * math.sqrt(n - len(Sset) - 3))
                t = pc_test(R, n, i, j, list(Sset))
                worst_r, worst_p = max(worst_r, abs(t["r"] - r_ind)), max(worst_p, abs(t["p"] - p_ind))
c.close(f"{S}: partial correlations, port vs residual regression (max abs diff, 4 n × 80 tests)", worst_r, 0, 1e-9)
c.close(f"{S}: p-values, deck's pnorm vs scipy (max abs diff)", worst_p, 0, 1e-6)

# 5d. The notes' numbers for the default sample (seed 65)
S = f"[{PC} · notes] seed 65"
nm = lambda i: NAMES[i]
perfect = lambda cmp: all(k == ("open" if (a, b) == (0, 1) else "right") for a, b, k in cmp)
kinds = lambda cmp: {(nm(a), nm(b)): k for a, b, k in cmp}

L, cmp, _ = run_seed(X65, 500, 0.05)
c.true(f"{S}: n = 500, α = 0.05: everything the data can reveal", perfect(cmp))
c.close(f"{S}: n = 500, α = 0.05: number of tests", L["n_tests"], 48, 0)
seps = [(nm(d["i"]), nm(d["j"]), tuple(nm(k) for k in d["S"])) for d in L["removed"]]
c.true(f"{S}: separating sets as in the notes", seps == [
    ("Age", "Diet", ()), ("Exercise", "Diet", ()), ("Age", "Weight", ("Exercise",)),
    ("Age", "Blood pressure", ("Exercise",)), ("Exercise", "Blood pressure", ("Weight",))], str(seps))
c.true(f"{S}: … the first four are d-separations of the true graph, the last is not",
       [dsep_moral(TRUE_E, d["i"], d["j"], set(d["S"])) for d in L["removed"]] == [True] * 4 + [False])
c.close(f"{S}: … Exercise–BP | Weight: population partial correlation of the faint path", pcor_pop(1, 4, [3]), 0.08, 0.005)
L2000, _, _ = run_seed(X65, 2000, 0.05)
c.true(f"{S}: … at n = 2000 PC separates Exercise and BP by the exact set {{Diet, Weight}}",
       [d["S"] for d in L2000["removed"] if (d["i"], d["j"]) == (1, 4)] == [[2, 3]])
c.true(f"{S}: … oriented by one collider and Meek R1, R2",
       L["vstruct"] == [(1, 3, 2)] and L["meek"] == [(3, 4, 1), (2, 4, 2)])

L, cmp, _ = run_seed(X65, 50, 0.05)
k = kinds(cmp)
rec = [d for d in L["removed"] if (d["i"], d["j"]) == (2, 4)]
c.true(f"{S}: n = 50: only Diet → BP missed, the rest right",
       k[("Diet", "Blood pressure")] == "missing"
       and all(v == ("open" if e == ("Age", "Exercise") else "right") for e, v in k.items() if e != ("Diet", "Blood pressure")))
c.true(f"{S}: n = 50: removed by Diet ⊥ BP | {{Weight}}", len(rec) == 1 and rec[0]["S"] == [3])
c.close(f"{S}: n = 50: that partial correlation", rec[0]["r"], 0.225, 0.0005)
c.close(f"{S}: n = 50: that p-value", rec[0]["p"], 0.12, 0.0005)

L, cmp, _ = run_seed(X65, 30, 0.05)
k = kinds(cmp)
rec = [d for d in L["removed"] if (d["i"], d["j"]) == (0, 3)][0]
c.true(f"{S}: n = 30: Age ⊥ Weight accepted with nothing conditioned on", rec["S"] == [])
c.close(f"{S}: n = 30: its r", rec["r"], 0.34, 0.005)
c.close(f"{S}: n = 30: its p", rec["p"], 0.066, 0.0005)
c.true(f"{S}: n = 30: false collider at Exercise, Exercise–Weight flipped, both Diet edges lost",
       (0, 1, 3) in L["vstruct"] and k[("Exercise", "Weight")] == "reversed"
       and k[("Diet", "Weight")] == "missing" and k[("Diet", "Blood pressure")] == "missing", str(k))

L, cmp, tests = run_seed(X65, 1000, 0.2)
k = kinds(cmp)
c.true(f"{S}: n = 1000, α = 0.20: extra Age — Weight, Weight → BP flipped",
       k.get(("Age", "Weight")) == "extra" and k[("Weight", "Blood pressure")] == "reversed", str(k))
c.true(f"{S}: … every Age–Weight test had p < 0.20",
       max(t["p"] for t in tests if {t["i"], t["j"]} == {0, 3}) < 0.2)

# frequencies over the "New sample" seeds 65, 66, ..., 464 (same stream as the browser)
S = f"[{PC} · notes] 400 New-sample seeds"
grid = {(500, 0.05): [], (50, 0.05): [], (1000, 0.05): [], (1000, 0.2): []}
for s_ in range(65, 465):
    X = sim_port(s_, 1000)
    for (n, alpha) in grid:
        _, cmp, _ = run_seed(X, n, alpha, R=np.corrcoef(X[:n].T).tolist())
        grid[(n, alpha)].append(cmp)
frac = lambda key, f: np.mean([f(cmp) for cmp in grid[key]])
c.close(f"{S}: whole CPDAG right, n = 500, α = 0.05 (%)", 100 * frac((500, 0.05), perfect), 94, 0.5)
c.close(f"{S}: whole CPDAG right, n = 50: once in 400", 400 * frac((50, 0.05), perfect), 1, 1e-9)
c.close(f"{S}: n = 50 misses Diet → BP (%)",
        100 * frac((50, 0.05), lambda cmp: any((a, b, kk) == (2, 4, "missing") for a, b, kk in cmp)), 57, 0.5)
extra = lambda cmp: any(kk == "extra" for _, _, kk in cmp)
c.close(f"{S}: n = 1000, at least one extra edge, α = 0.05 (%)", 100 * frac((1000, 0.05), extra), 8, 0.5)
c.close(f"{S}: n = 1000, at least one extra edge, α = 0.20 (%)", 100 * frac((1000, 0.2), extra), 40, 0.5)

# 5d'. Readout mirror. The JS readout builds its messages in this order: "Missed a → b", "Extra edge",
#      "False collider at k", "Missed the collider at Weight", "A wrong arrow", or "Everything the data can
#      reveal". Mirror the branching and check the claim each message makes, in every state where it shows,
#      over all 7 n x 4 alpha buttons and the first 40 "New sample" seeds.
S = f"[{PC} · readout]"
Tt = lambda a, b: (a, b) in TRUE_E
Jj = lambda a, b: Tt(a, b) or Tt(b, a)


def pc_readout(L, cmp, tests, alpha):
    """Mirror of the readout cell: returns [(message kind, claim holds?)]."""
    out = []
    rem = {(d["i"], d["j"]): d for d in L["removed"]}
    for a, b, kk in cmp:
        if kk == "missing":       # "the test a ⊥ b | S gave p ≥ α"
            d = rem.get((min(a, b), max(a, b)))
            out.append(("missed edge", d is not None and d["p"] >= alpha and Tt(a, b)))
    for a, b, kk in cmp:
        if kk == "extra":         # "every test rejected independence (largest p < α)"
            ps = [t["p"] for t in tests if {t["i"], t["j"]} == {a, b}]
            out.append(("extra edge", bool(ps) and max(ps) < alpha and not Jj(a, b)))
    fc = 0
    for i, k, j in L["vstruct"]:
        if Jj(i, k) and Jj(j, k) and not (Tt(i, k) and Tt(j, k)):
            # "i ⊥ j | S was accepted without k, so PC drew i → k ← j"; not a true collider
            d = rem.get((min(i, j), max(i, j)))
            out.append(("false collider", d is not None and k not in d["S"] and d["p"] >= alpha
                        and L["head"][i][k] and L["head"][j][k]))
            fc += 1
    A = L["adj"]
    if A[1][3] and A[2][3] and not A[1][2] and (1, 3, 2) not in L["vstruct"]:
        d = rem.get((1, 2))       # "Exercise ⊥ Diet | S was accepted with Weight in the set"
        out.append(("missed collider", d is not None and 3 in d["S"] and d["p"] >= alpha))
    wrong = [(a, b) for a, b, kk in cmp if kk in ("reversed", "conflict")]
    if not fc and wrong:
        # "the wrong skeleton made a false collider, <list>[, and the orientation rules carried the error further]"
        fv = [v for v in L["vstruct"] if not (Tt(v[0], v[1]) and Tt(v[2], v[1]))]
        skel_wrong = any(kk in ("missing", "extra") for _, _, kk in cmp)
        out.append(("wrong arrow", skel_wrong and len(fv) > 0))
    perfect_ = all(kk == ("open" if (a, b) == (0, 1) else "right") for a, b, kk in cmp)
    if perfect_:                  # "the collider Exercise → Weight ← Diet, then Weight → BP (R1) and Diet → BP (R2)"
        out.append(("perfect", L["vstruct"] == [(1, 3, 2)] and L["meek"] == [(3, 4, 1), (2, 4, 2)]))
    elif not out and not wrong:
        out.append(("NO MESSAGE although the graph is not perfect", False))
    return out


seen, bad = {}, []
for s_ in range(65, 105):
    X = sim_port(s_, 2000)
    for n in (30, 50, 100, 200, 500, 1000, 2000):
        R = np.corrcoef(X[:n].T).tolist()
        for alpha in (0.01, 0.05, 0.1, 0.2):
            L, cmp, tests = run_seed(X, n, alpha, R=R)
            for kind, ok in pc_readout(L, cmp, tests, alpha):
                seen[kind] = seen.get(kind, 0) + 1
                if not ok:
                    bad.append((kind, s_, n, alpha))
for kind in ("missed edge", "extra edge", "false collider", "missed collider", "wrong arrow", "perfect"):
    c.true(f"{S}: '{kind}' message is reached and true in every state where it shows",
           seen.get(kind, 0) > 0 and not any(b[0] == kind for b in bad), f"shown {seen.get(kind, 0)} times")
c.true(f"{S}: every imperfect state gets at least one message", not any(b[0].startswith("NO MESSAGE") for b in bad),
       str([b for b in bad if b[0].startswith("NO MESSAGE")][:3]))
# "It is the weakest edge (partial correlation about 0.24)": Diet → BP has the smallest population partial
# correlation of the five true edges, whatever else is conditioned on
weakest = {e: min(abs(pcor_pop(min(e), max(e), list(Z))) for r_ in range(4)
                  for Z in itertools.combinations([v for v in range(5) if v not in e], r_)) for e in TRUE_E}
c.true(f"{S}: 'Diet → Blood pressure is the weakest edge'", min(weakest, key=weakest.get) == (2, 4),
       str({(nm(a), nm(b)): round(v, 3) for (a, b), v in weakest.items()}))

# 5e. PC on the kidney stones (G-tests on the 700 patients)
S = f"[{WD} · kidney stones]"
Lk = pc_run(lambda i, j, Sset: dict(indep=g_test(KS, i, j, Sset) >= 0.05, p=g_test(KS, i, j, Sset)), 3)
c.true(f"{S}: PC at α = 0.05 drops treatment–success and reports treatment → size ← success",
       not Lk["adj"][0][2] and Lk["vstruct"] == [(0, 1, 2)] and Lk["head"][0][1] and Lk["head"][2][1]
       and not Lk["head"][1][0] and not Lk["head"][1][2])

# ---------------------------------------------------------------------------
# 6. LiNGAM widget
# ---------------------------------------------------------------------------
S = f"[{LG} · notes]"


def lg_port(k, gauss, n=500):
    rng = mulberry32(5 + k)
    s3 = math.sqrt(3)
    draw = (lambda: randn(rng)) if gauss else (lambda: s3 * (2 * rng() - 1))
    A, Bv = [], []
    for _ in range(n):
        a = draw()
        e = draw()
        A.append(a)
        Bv.append(a + e)
    A, Bv = np.array(A), np.array(Bv)

    def fit(x, y):
        xc, yc = x - x.mean(), y - y.mean()
        b = (xc @ yc) / (xc @ xc)
        res = yc - b * xc
        dep = abs(np.corrcoef(xc ** 2, res ** 2)[0, 1])
        return dep, np.corrcoef(x, res)[0, 1]

    return fit(A, Bv), fit(Bv, A)


(fu, cu), (bu, cbu) = lg_port(0, False)
(fg, _), (bg, _) = lg_port(0, True)
c.close(f"{S}: default sample, uniform: score B on A", fu, 0.02, 0.005)
c.close(f"{S}: default sample, uniform: score A on B", bu, 0.41, 0.005)
c.close(f"{S}: default sample, Gaussian: score B on A", fg, 0.02, 0.005)
c.close(f"{S}: default sample, Gaussian: score A on B", bg, 0.02, 0.005)
c.close(f"{S}: plain correlations regressor–residual are 0 (max abs)", max(abs(cu), abs(cbu)), 0, 1e-12)
# population values: u, v iid with variance 1; wrong direction: corr((u+v)^2, (u-v)^2) = (2 m4 - 6) / (2 m4 + 2)
m4u = 9 / 5
c.close(f"{S}: population score, wrong direction, uniform = 3/7", (2 * m4u - 6) / (2 * m4u + 2) * -1, 3 / 7, 1e-12)
c.close(f"{S}: population score, wrong direction, Gaussian (m4 = 3)", (2 * 3 - 6) / (2 * 3 + 2), 0, 1e-12)
U = np.random.default_rng(3).uniform(-math.sqrt(3), math.sqrt(3), (2, 2_000_000))
Bm = U[0] + U[1]
res = U[0] - 0.5 * Bm
c.close(f"{S}: Monte Carlo of the wrong-direction score (uniform)", abs(np.corrcoef(Bm ** 2, res ** 2)[0, 1]), 3 / 7, 0.003)
uni = [lg_port(k, False) for k in range(200)]
gau = [lg_port(k, True) for k in range(200)]
gaps = [b[0] - f[0] for f, b in uni]
c.true(f"{S}: uniform: wrong direction scores higher in 200 of 200 samples, gap ≥ 0.23",
       min(gaps) > 0 and min(gaps) >= 0.225, f"min gap {min(gaps):.3f}")
lower = sum(f[0] < b[0] for f, b in gau)
c.close(f"{S}: Gaussian: true direction lower in 101 of 200 (a coin flip)", lower, 101, 0)
c.close(f"{S}: Gaussian: mean score, both directions ('around 0.04')",
        np.mean([f[0] for f, _ in gau] + [b[0] for _, b in gau]), 0.04, 0.005)
# readout mirror: Gaussian message "Both scores are near zero", uniform message "LiNGAM picks A → B"
gmax = max(max(f[0], b[0]) for f, b in gau)
umin = min(b[0] for _, b in uni)
c.true(f"[{LG} · readout] Gaussian: 'both scores are small, at the level of sampling noise': every Gaussian score "
       "(200 samples, both directions) is below every wrong-direction score with uniform noise",
       gmax < umin, f"Gaussian max {gmax:.3f}, uniform wrong-direction min {umin:.3f}")
c.true(f"[{LG} · readout] the Gaussian message's wording is in the slide", "Both scores are small, at the level of sampling noise" in src)
c.true(f"[{LG} · readout] uniform: 'LiNGAM picks A → B' (B on A scores lower) in all 200 samples",
       all(f[0] < b[0] for f, b in uni))

c.done()
