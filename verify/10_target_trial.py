"""Target trial emulation slides (Section 2, fragment "tte"): every number on the three slides and their notes.

Run:  cd verify && python3 10_target_trial.py            (Python 3.9, numpy, scipy; ~10 s)
Before the slides are integrated into index.en.qmd, point TTE_FRAGMENT at the fragment file.

1. Real-world numbers are copied from the primary sources (cited next to each block below, read in full where
   PMC has the author manuscript, otherwise the PubMed abstract). The suite checks that the deck quotes them
   exactly, that the forest plot's data match them, and that derived statements follow.
2. The immortal-time widget: a bit-exact port of poTtMake/poTtRun (mulberry32 seed 193, n = 4000) reproduces
   every rate and ratio the readout shows and the notes quote, and mirrors the readout's branching.
3. Independent truth: closed-form expectations (numerical integration) and a 2-million-patient Monte Carlo
   confirm the readout's claims: the naive ever-vs-never ratio falls steadily as the wait grows and equals the
   truth at wait 0; a harmful drug (x1.5) looks protective once the wait reaches 1 year; the time-split ratio
   equals the truth exactly (in expectation) at every setting.
The widget's JavaScript was also run under node on every slider value x both truths (outputs identical to this
port to 1e-12; each update well under 150 ms).
"""
import math
import os
import re
import sys

import numpy as np
from scipy import integrate

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from deckjs import Checker, mulberry32  # noqa: E402

ck = Checker("10 Target trial emulation (Section 2: target trial, immortal time bias, spot the flaw)")
T1, T2, T3 = "[Target trial emulation]", "[Immortal time bias, live]", "[Your turn: spot the flaw]"
DECK = os.path.join(HERE, "..", "index.en.qmd")
FRAG = os.environ.get("TTE_FRAGMENT", "")
TITLE = "## Target trial emulation: design the trial you wish you could run"
with open(DECK, encoding="utf-8") as fh:
    src = fh.read()
if TITLE not in src and FRAG:
    with open(FRAG, encoding="utf-8") as fh:
        src = fh.read()                       # before integration: read the fragment itself
start = src.find(TITLE)
ck.true(f"{T1} slides found (deck, or TTE_FRAGMENT before integration)", start >= 0)
if start < 0:
    ck.done()
end = src.find("## Recap: Potential outcomes", start)
block = src[start:end if end > 0 else len(src)]
s_tte, s_imm, s_quiz = re.split(r"\n## ", block)[:3]
ck.true(f"{T1} the three slides are in order", s_imm.startswith("Immortal time bias, live")
        and s_quiz.startswith("Your turn: spot the flaw in the design"))
notes = {k: v[v.find("::: {.notes}"):] for k, v in (("tte", s_tte), ("imm", s_imm), ("quiz", s_quiz))}


def quoted(tag, s, where):
    """The deck prints the string s (a number as written) in the given slide text."""
    ck.true(f"{tag} deck quotes '{s}'", s in where)


f2 = (lambda v: f"{v:.2f}")
f1 = (lambda v: f"{v:.1f}")

# =============================================================================================
# 1. Real-world numbers
# =============================================================================================
# Hernán, Alonso, Logan, ... Robins (2008), Epidemiology 19(6): 766-779 (PMC3731075, author manuscript, read
# in full). First-2-year CHD hazard ratios: Table 6 col (vi), which "corresponds almost exactly to the analytic
# approach used in the most recent NHS publication": 0.67 (0.54-0.85); Table 3, ITT emulation: 1.42 (0.92-2.20);
# Discussion, WHI: 1.68 (1.15-2.45). Whole follow-up: Table 3 0.96 (0.78-1.18), WHI "approximately 1.24".
# Table 6 col (i) (time zero moved to questionnaire return): 0.98; col (ii) current users: 0.77.
# Table 5 (per-protocol, IPW), first 2 years: 1.61 (0.97-2.66). Results: 34,575 eligible women, 1,035 CHD
# events; 8 "trials" at the 1984, ..., 1998 questionnaires. Methods: non-initiators' start of follow-up = the
# average month of initiation among initiators (hence "non-starters from the same months").
HT = {"old": (0.67, 0.54, 0.85), "emul": (1.42, 0.92, 2.20), "whi": (1.68, 1.15, 2.45)}
m = re.search(r"poTtHT = \[(.*?)\n\]", s_tte, re.S)
rows = re.findall(r"v: ([\d.]+), lo: ([\d.]+), hi: ([\d.]+)", m.group(1)) if m else []
ck.true(f"{T1} forest plot has three rows", len(rows) == 3)
for (k, want), got in zip(HT.items(), rows):
    ck.true(f"{T1} forest plot row '{k}' = {want} (Hernán 2008)", tuple(float(g) for g in got) == want, str(got))
ck.true(f"{T1} log axis [0.4, 3] contains every CI",
        0.4 < min(v[1] for v in HT.values()) and max(v[2] for v in HT.values()) < 3)
ck.true(f"{T1} old analysis: whole CI below 1; emulation and trial point estimates above 1",
        HT["old"][2] < 1 < HT["emul"][0] and HT["whi"][1] > 1)
# Manson et al. (2003), NEJM 349(6): 523-534 (abstract): 16,608 women, mean follow-up 5.2 years,
# HR 1.24 (nominal 95% CI 1.00-1.54; 0.97-1.60 adjusted for monitoring); year 1: 1.81 (1.09-3.01).
for s in ["34,575", "16,608", "HR 1.24 over 5.2 years", "8 emulated \"trials\""]:
    quoted(T1, s, s_tte)
for s in ["1.42 (0.92–2.20)", "1.68 (1.15–2.45)", "0.96 (0.78–1.18)", "0.67 (0.54–0.85)", "1,035",
          "1.61 (0.97–2.66)", "from 1.42 to 0.98", "took it to 0.77", "1.81 in the first year", "1.00–1.54",
          "16,608"]:
    quoted(f"{T1[:-1]} · notes]", s, notes["tte"])
# Hernán, Dahabreh, Dickerman & Swanson (2025), Ann Intern Med 178(3): 402-407 (PMC11936718, read in full):
# "the randomized assignment is the only necessary difference between a target trial and an analysis of
# observational data that emulates it"; "target trial emulation resolves problems related to incorrect design
# but not those related to data limitations". Hernán, Sauer et al. (2016), J Clin Epidemiol 79: 70-75
# (PMC5124536, read in full): time zero = "the time when the eligibility criteria are met and a treatment
# strategy is assigned"; emulation failure 1 = prevalent users; failure 4 = classical immortal time bias.
quoted(f"{T1[:-1]} · notes]", "only necessary difference", notes["tte"])
ck.true(f"{T1} slide states the time-zero rule (eligible + assigned, one moment)",
        "meets the eligibility criteria" in s_tte and "is assigned a strategy" in s_tte)

# Dickerman, García-Albéniz, Logan, Denaxas & Hernán (2019), Nat Med 25(10): 1601-1606 (PMC7076561, read in
# full): 733,804 UK adults; ">4 vs 0 years" of statin use over follow-up: cancer HR 0.22 (0.21-0.23);
# target-trial ITT 1.02 (0.99-1.05). Extended Data 7, by observed duration (months) >0-6, >6-12, >12-24,
# >24-48, >48: 1.00, 0.92, 0.88, 0.58, 0.22.
for s in ["733,804", "**0.22** (95 % CI 0.21–0.23)", "**1.02** (0.99–1.05)"]:
    quoted(T2, s, s_imm)
quoted(f"{T2[:-1]} · notes]", "1.00, 0.92, 0.88, 0.58 and 0.22", notes["imm"])
quoted(f"{T2[:-1]} · notes]", "HR 1.02", notes["imm"])

# Redelmeier & Singh (2001), Ann Intern Med 134(10): 955-962 (abstract): 762 nominees + 887 co-stars = 1,649
# performers; life expectancy 3.9 years longer for winners (79.7 vs 75.8); 28% lower death rate (95% CI 10%-42%).
# Sylvestre, Huszti & Hanley (2006), Ann Intern Med 145(5): 361-363 (abstract): avoiding immortal time,
# "the survival advantage was closer to 1 year and was not statistically significant".
# Jackson, Jackson, Nelson, Neuzil & Weiss (2006), Int J Epidemiol 35(2): 337-344 (abstract): 72,527 people
# aged >= 65, 8 years; RR of death vaccinated vs not 0.39 (0.33-0.47) before, 0.56 (0.52-0.61) during,
# 0.74 (0.67-0.80) after influenza season; adjusting for diagnosis codes moved estimates further from the null.
ck.true(f"{T3} Oscars: 762 + 887 = 1,649 performers", 762 + 887 == 1649)
ck.close(f"{T3} Oscars: 79.7 - 75.8 years", 79.7 - 75.8, 3.9, 1e-9)
for s in ["3.9 years", "closer to 1 year, not statistically significant"]:
    quoted(T3, s, s_quiz)
for s in ["1,649", "762 nominees and 887 co-stars", "79.7 versus 75.8", "28 %", "10 % to 42 %", "72,527",
          "0.39 (0.33–0.47)", "0.56 during it", "0.74 after it", "further from 1", "from 1.42 to 0.98"]:
    quoted(f"{T3[:-1]} · notes]", s, notes["quiz"])
ck.true(f"{T3} each answer is right once: time zero, prevalent users, unmeasured confounding",
        re.findall(r'quiz\(poTtQ\d, "([^"]+)"', s_quiz) == ["Immortal time", "Prevalent users", "Unmeasured confounding"])

# =============================================================================================
# 2. The widget: bit-exact port of poTtMake / poTtRun and of the readout
# =============================================================================================
LAM, L, SEED, N = 0.1, 5.0, 193, 4000
ck.true(f"{T2} deck uses seed 193 and n = 4000", "poTtMake(193, 4000)" in s_imm)
ck.true(f"{T2} deck uses lam = 0.1 and L = 5", "lam = 0.1, L = 5" in s_imm)
ck.true(f"{T2} slider runs 0 to 2.5 in steps of 0.25, default 1.5",
        "Inputs.range([0, 2.5], {value: 1.5, step: 0.25" in s_imm)


def make(seed, n):
    rng = mulberry32(seed)
    cand, u, e = [], [], []
    for _ in range(n):
        cand.append(1 if rng() < 0.5 else 0)
        u.append(rng())
        e.append(-math.log(1 - rng()))
    return cand, u, e


def run(base, W, h, lam=LAM, L=L):
    cand, u, e = base
    evD = evT = nvD = nvT = exD = exT = unD = unT = imm = 0.0
    n_ever = lost = 0
    ppl = []
    for i in range(len(cand)):
        s = 2 * W * u[i] if cand[i] else math.inf
        d = e[i] / lam if lam * s >= e[i] else s + (e[i] - lam * s) / (h * lam)
        x = min(d, L)
        died = 1 if d < L else 0
        ever = s < x
        if ever:
            evT += x; evD += died; n_ever += 1; imm += s; unT += s; exT += x - s; exD += died
        else:
            nvT += x; nvD += died; unT += x; unD += died
            if cand[i] and died:
                lost += 1
        ppl.append((cand[i], s, x, died, ever))
    return dict(naive=(evD / evT) / (nvD / nvT), split=(exD / exT) / (unD / unT),
                rEv=100 * evD / evT, rNv=100 * nvD / nvT, rEx=100 * exD / exT, rUn=100 * unD / unT,
                imm=imm / n_ever if n_ever else 0.0, n_ever=n_ever, lost=lost, ppl=ppl)


def readout(W, h, naive, r):
    """Mirror of the readout cell: which message is shown."""
    rr = r["naive"] if naive else r["split"]
    if W == 0:
        return "day-one", rr
    if not naive:
        return "split", rr
    if h > 1 and rr < 1:
        return "harmful-protective", rr
    return "immortal", rr


base = make(SEED, N)
GRID = [0.25 * k for k in range(11)]
sim = {(W, h): run(base, W, h) for W in GRID for h in (1.0, 1.5)}
d = sim[(1.5, 1.0)]
TN = f"{T2[:-1]} · notes]"
# default readout (wait 1.5, drug does nothing)
for label, got, want in [("ever-users' death rate", d["rEv"], 6.8), ("never-users' death rate", d["rNv"], 13.1),
                         ("naive ratio", d["naive"], 0.52), ("drug-time death rate", d["rEx"], 10.0),
                         ("no-drug-time death rate", d["rUn"], 10.0), ("split ratio", d["split"], 1.00),
                         ("immortal years per user", d["imm"], 1.4)]:
    ck.close(f"{T2} default: {label}", got, want, 0.05)
ck.true(f"{T2} default: 266 would-be users died before starting", d["lost"] == 266, str(d["lost"]))
for s in ["6.8 deaths per 100 person-years", "never-users 13.1", "ratio 0.52", "1.4 years of immortal time", "266",
          "10.0 versus 10.0, ratio 1.00", "both ratios are 0.99", "0.87 at a wait of 0.25 years", "0.61 at 1",
          "0.35 at 2.5", "naive 0.76", "split 1.52", "naive 0.91, split 1.46", "0.96 and 1.00", "1.46 and 1.52"]:
    quoted(TN, s, notes["imm"])
for (W, h), label, key, want in [((0.0, 1.0), "wait 0, naive", "naive", "0.99"),
                                 ((0.0, 1.0), "wait 0, split", "split", "0.99"),
                                 ((0.25, 1.0), "wait 0.25, naive", "naive", "0.87"),
                                 ((1.0, 1.0), "wait 1, naive", "naive", "0.61"),
                                 ((2.5, 1.0), "wait 2.5, naive", "naive", "0.35"),
                                 ((1.5, 1.5), "harmful, wait 1.5, naive", "naive", "0.76"),
                                 ((1.5, 1.5), "harmful, wait 1.5, split", "split", "1.52"),
                                 ((1.0, 1.5), "harmful, wait 1, naive", "naive", "0.91"),
                                 ((1.0, 1.5), "harmful, wait 1, split", "split", "1.46")]:
    ck.true(f"{TN} {label} = {want}", f2(sim[(W, h)][key]) == want, f2(sim[(W, h)][key]))
lo1 = min(sim[(W, 1.0)]["split"] for W in GRID[1:])
hi1 = max(sim[(W, 1.0)]["split"] for W in GRID[1:])
lo2 = min(sim[(W, 1.5)]["split"] for W in GRID[1:])
hi2 = max(sim[(W, 1.5)]["split"] for W in GRID[1:])
ck.true(f"{TN} no effect: split ratio between 0.96 and 1.00 over the slider", f2(lo1) == "0.96" and f2(hi1) == "1.00",
        f"{lo1:.3f}-{hi1:.3f}")
ck.true(f"{TN} harmful: split ratio between 1.46 and 1.52 over the slider", f2(lo2) == "1.46" and f2(hi2) == "1.52",
        f"{lo2:.3f}-{hi2:.3f}")

# readout mirror: every branch reachable, and each message true where it is shown
shown = {}
for (W, h), r in sim.items():
    for naive in (True, False):
        shown.setdefault(readout(W, h, naive, r)[0], []).append((W, h, naive, r))
ck.true(f"{T2} readout: all four messages reachable",
        set(shown) == {"day-one", "split", "harmful-protective", "immortal"}, str(sorted(shown)))
ck.true(f"{T2} readout 'day one: both analyses find the truth': |ratio - truth| < 0.03 for both",
        all(abs(r["naive"] - h) < 0.03 and abs(r["split"] - h) < 0.03 for W, h, _, r in shown["day-one"]))
ck.true(f"{T2} readout 'back near the truth; what is left is chance': |split - truth| < 0.06",
        all(abs(r["split"] - h) < 0.06 for W, h, _, r in shown["split"]))
ck.true(f"{T2} readout 'harmful drug looks protective': only with the harmful drug and naive ratio < 1",
        all(h == 1.5 and r["naive"] < 1 and naive for W, h, naive, r in shown["harmful-protective"]))
ck.true(f"{T2} readout 'immortal time': users really had immortal time and lost would-be users exist",
        all(r["imm"] > 0 and r["lost"] > 0 for W, h, _, r in shown["immortal"]))
ck.true(f"{T2} readout at the default says '1.4 years' and '266'", f1(d["imm"]) == "1.4" and d["lost"] == 266)
r = sim[(1.5, 1.5)]
ck.true(f"{T2} readout, harmful drug at wait 1.5: 'ever-users die 24 % less'", round(100 * (1 - r["naive"])) == 24)
ck.true(f"{T2} 'Try this' 3: harmful drug looks protective exactly for waits >= 1 year",
        [W for W in GRID if sim[(W, 1.5)]["naive"] < 1] == [W for W in GRID if W >= 1])
for h in (1.0, 1.5):
    seq = [sim[(W, h)]["naive"] for W in GRID]
    ck.true(f"{T2} 'Try this' 1: seeded naive ratio falls at every slider step (truth {h})",
            all(a > b for a, b in zip(seq, seq[1:])), " ".join(f2(v) for v in seq))

# the lifelines: 12 would-be users + 12 never-users at the default
ppl = d["ppl"]
rows24 = [p for p in ppl if p[0]][:12] + [p for p in ppl if not p[0]][:12]
ck.true(f"{T2} lifelines: >= 2 hollow circles (would-be users who died before their start)",
        sum(1 for p in rows24 if p[0] and not p[4] and p[3]) >= 2)
ck.true(f"{T2} lifelines: >= 3 users die after starting", sum(1 for p in rows24 if p[4] and p[3]) >= 3)
ck.true(f"{T2} lifelines: >= 3 immortal stretches longer than 2 years", sum(1 for p in rows24 if p[4] and p[1] > 2) >= 3)
ck.true(f"{T2} lifelines at wait 0: no immortal time", all(p[1] == 0 for p in run(base, 0.0, 1.0)["ppl"] if p[4]))


# =============================================================================================
# 3. Independent truth: closed-form expectations and a big Monte Carlo
# =============================================================================================
def expected(W, h, lam=LAM, L=L):
    """Expected deaths and person-time per patient (half are would-be users with start s ~ U(0, 2W)).

    Would-be user with start s: survives to s with prob exp(-lam s); then dies at rate h lam until L.
      ever-user part:  deaths exp(-lam s)(1 - exp(-h lam (L - s))), time exp(-lam s)(s + that / (h lam))
      died before s:   deaths 1 - exp(-lam s), time E[D; D < s] = (1 - exp(-lam s))/lam - s exp(-lam s)
    Never-starter: deaths 1 - exp(-lam L), time (1 - exp(-lam L))/lam.
    """
    def avg(f):
        return f(0.0) if W == 0 else integrate.quad(f, 0, 2 * W, epsabs=1e-13, epsrel=1e-12)[0] / (2 * W)
    q = 1 - math.exp(-lam * L)
    post = (lambda s: math.exp(-lam * s) * (1 - math.exp(-h * lam * (L - s))))
    ev_d = 0.5 * avg(post)
    ev_t = 0.5 * avg(lambda s: math.exp(-lam * s) * s + post(s) / (h * lam))
    nv_d = 0.5 * q + 0.5 * avg(lambda s: 1 - math.exp(-lam * s))
    nv_t = 0.5 * q / lam + 0.5 * avg(lambda s: (1 - math.exp(-lam * s)) / lam - s * math.exp(-lam * s))
    ex_t = 0.5 * avg(lambda s: post(s) / (h * lam))
    un_t = nv_t + 0.5 * avg(lambda s: s * math.exp(-lam * s))
    return (ev_d / ev_t) / (nv_d / nv_t), (ev_d / ex_t) / (nv_d / un_t)


TA = f"{T2[:-1]} · closed form]"
ana = {(W, h): expected(W, h) for W in GRID for h in (1.0, 1.5)}
for h in (1.0, 1.5):
    ck.close(f"{TA} wait 0: naive ratio = truth {h}", ana[(0.0, h)][0], h, 1e-9)
    ck.true(f"{TA} split ratio = truth {h} at every wait",
            all(abs(ana[(W, h)][1] - h) < 1e-9 for W in GRID), " ".join(f2(ana[(W, h)][1]) for W in GRID))
    seq = [ana[(W, h)][0] for W in GRID]
    ck.true(f"{TA} naive ratio strictly falls with the wait (truth {h})",
            all(a > b for a, b in zip(seq, seq[1:])), " ".join(f2(v) for v in seq))
ck.close(f"{TA} wait 2.5: naive ratio (notes 0.35)", ana[(2.5, 1.0)][0], 0.35, 0.006)
ck.close(f"{TA} wait 1.5: naive ratio (readout 0.52)", ana[(1.5, 1.0)][0], 0.52, 0.01)
ck.true(f"{TA} harmful drug: naive ratio < 1 at wait 1, > 1 at wait 0.75",
        ana[(1.0, 1.5)][0] < 1 < ana[(0.75, 1.5)][0], f"{ana[(0.75, 1.5)][0]:.3f}, {ana[(1.0, 1.5)][0]:.3f}")
worst_n = max(abs(sim[k]["naive"] - ana[k][0]) for k in sim)
worst_s = max(abs(sim[k]["split"] - ana[k][1]) for k in sim)
ck.true(f"{TA} the seeded cohort sits within sampling noise of the expectations at every setting",
        worst_n < 0.05 and worst_s < 0.06, f"max |diff| naive {worst_n:.3f}, split {worst_s:.3f}")


def monte_carlo(W, h, n=2_000_000, seed=1, lam=LAM, L=L):
    g = np.random.default_rng(seed)
    cand = g.random(n) < 0.5
    s = np.where(cand, 2 * W * g.random(n), np.inf)
    e = g.exponential(size=n)
    with np.errstate(invalid="ignore"):
        dth = np.where(lam * s >= e, e / lam, s + (e - lam * s) / (h * lam))
    x = np.minimum(dth, L)
    died = dth < L
    ever = s < x
    naive = (died[ever].sum() / x[ever].sum()) / (died[~ever].sum() / x[~ever].sum())
    ex_t = np.where(ever, x - s, 0).sum()
    un_t = np.where(ever, s, x).sum()
    split = ((died & ever).sum() / ex_t) / ((died & ~ever).sum() / un_t)
    return naive, split


TM = f"{T2[:-1]} · Monte Carlo]"
for W, h in [(0.0, 1.0), (1.5, 1.0), (2.5, 1.0), (1.0, 1.5), (1.5, 1.5)]:
    mn, ms = monte_carlo(W, h)
    ck.close(f"{TM} 2M patients, wait {W}, truth {h}: naive ratio vs closed form", mn, ana[(W, h)][0], 0.01)
    ck.close(f"{TM} 2M patients, wait {W}, truth {h}: split ratio vs truth", ms, h, 0.015)

ck.done()
