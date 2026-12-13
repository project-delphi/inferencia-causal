#!/usr/bin/env python3
"""Regression suite for the opening slides of index.en.qmd and the "Which estimator should you prefer?" slide.

Slides: "The objective", "Course outline", "Which method when? A map of the deck" (menu: Method map), "The data in
this deck" (The datasets), the dataset tags where each dataset first appears, and "Which estimator should you
prefer?" in Section 7 (Which estimator when).

What is checked:
  1. Every number on the data slide, recomputed: the kidney-stone cells (Charig et al. 1986), the Berkeley table
     (R's UCBAdmissions), and the row counts and age range of data/lalonde.csv and data/nhefs.csv.
  2. The kidney-stone outcome, as the primary source defines it. Charig et al. (1986), BMJ 292:879, abstract (read via
     Europe PMC, PMID 3083922): "Treatment was defined as successful if stones were eliminated or reduced to less than
     2 mm after three months." Of 1,052 patients, 350 had open surgery and 350 percutaneous nephrolithotomy, with 273
     (78 %) and 289 (83 %) successes.
  3. The structure the slides promise: the outline lists the seven sections in order with working links; every link
     on the method map resolves; the datasets are tagged 1 to 4 in the order they first appear, on the slides the data
     slide's "Where" row names; the outline's counts (8 published cases, 13 policy cases) match the deck.
  4. The method map's examples: each named case sits in Section 5's casebook (or Section 4/7 for the datasets) with
     the design the map puts it under.
  5. The estimator slide's numbers: standardization +5.4 pp (ATE) and +4.8 pp (ATT) on the kidney stones.

Run: cd verify && python3 18_opening.py      (Python 3.9, numpy; under a second)
"""
import csv
import os
import re

from deckjs import Checker

HERE = os.path.dirname(os.path.abspath(__file__))
C = Checker("18 Opening slides: objective, outline, method map, datasets; estimator choice")
with open(os.path.join(HERE, "..", "index.en.qmd"), encoding="utf-8") as fh:
    DECK = fh.read()


def slide(title_start):
    """Text of the one slide whose ## title starts with title_start (up to the next # or ## heading)."""
    hits = [m.start() for m in re.finditer(r"^## " + re.escape(title_start), DECK, flags=re.M)]
    assert len(hits) == 1, (title_start, len(hits))
    nxt = re.search(r"^#{1,2} ", DECK[hits[0] + 3:], flags=re.M)
    return DECK[hits[0]: hits[0] + 3 + nxt.start()] if nxt else DECK[hits[0]:]


def section_span(anchor):
    """(start, end) offsets of the # section with this id."""
    m = re.search(r"^# [^\n]*\{#" + re.escape(anchor) + r"[ }]", DECK, flags=re.M)
    nxt = re.search(r"^# [^\n]*\.section-title", DECK[m.end():], flags=re.M)
    return m.start(), (m.end() + nxt.start()) if nxt else len(DECK)


def has(label, text, *phrases):
    for ph in phrases:
        C.true(f"{label} text: {ph!r}", ph in text)


OBJ, OUT = "[Objective", "[Course outline"
MAP, DAT, EST = "[Method map", "[The datasets", "[Which estimator when"
s_obj, s_out = slide("The objective"), slide("Course outline")
s_map, s_dat = slide("Which method when?"), slide("The data in this deck")
s_est, s_kid = slide("Which estimator should you prefer?"), slide("Our running example: kidney stones")

# ---------------------------------------------------------------------------
# 1 · The order of the opening, and the objective
# ---------------------------------------------------------------------------
order = [m.group(1) for m in re.finditer(r"^## ([^{\n]*)", DECK[:DECK.index("# Foundations {")], flags=re.M)]
want = ["", "Why should you care?", "The objective", "Course outline", "The anatomy of a causal analysis",
        "The data in this deck", "Which method when? A map of the deck", "Our running example: kidney stones",
        "Small stones, large stones"]
C.true(f"{OBJ}] opening slides in order: title, motivation, objective, outline, anatomy, data, map, example",
       [t.strip() for t in order] == want, str([t.strip() for t in order]))
has(f"{OBJ}]", s_obj, "**Objective:** learn to estimate what a treatment *caused*, not just who did better")
C.true(f"{OBJ}] every slide before Foundations has speaker notes",
       all("::: {.notes}" in slide(t) for t in want[1:]))

# ---------------------------------------------------------------------------
# 2 · Course outline: seven sections, in order, each link resolves to its section
# ---------------------------------------------------------------------------
sections = re.findall(r"^# ([^{\n]+?) \{#([\w-]+) \.section-title", DECK, flags=re.M)
C.true(f"{OUT}] the deck has seven sections", len(sections) == 7, str(sections))
rows = re.findall(r"^\| \*\*(\d) · \[([^\]]+)\]\(#([\w-]+)\)\*\* \|", s_out, flags=re.M)
C.true(f"{OUT}] seven rows numbered 1-7", [int(r[0]) for r in rows] == list(range(1, 8)), str(rows))
C.true(f"{OUT}] rows link to the sections in deck order", [r[2] for r in rows] == [a for _, a in sections],
       f"{[r[2] for r in rows]} vs {[a for _, a in sections]}")
C.true(f"{OUT}] rows use the sections' own titles", [r[1] for r in rows] == [t_.strip() for t_, _ in sections],
       f"{[r[1] for r in rows]} vs {[t_ for t_, _ in sections]}")
fd0, fd1 = section_span("foundations")
n_cases = len(re.findall(r"^## Case \d · ", DECK[fd0:fd1], flags=re.M))
C.true(f"{OUT}] Foundations has 8 published cases", n_cases == 8 and "8 real cases from published studies" in s_out, str(n_cases))
cb = slide("Casebook: real programs")
n_policy = len(re.findall(r"^\| \d+ \| ", cb, flags=re.M))
C.true(f"{OUT}] the casebook lists 13 policy cases", n_policy == 13 and "13 policy cases" in s_out, str(n_policy))
C.true(f"{OUT}] notation appendix link resolves", "](#notation)" in s_out and "{#notation " in DECK)
kid_rows = [r for r in s_out.splitlines() if re.match(r"^\| \*\*\d · ", r)]
C.true(f"{OUT}] the Data column lists the kidney stones in every section (the data slide: 'every section')",
       len(kid_rows) == 7 and all("kidney stones" in r.split("|")[-2] for r in kid_rows))
for _, a_ in sections:
    s0, s1 = section_span(a_)
    C.true(f"{OUT}] the kidney stones really appear in section {a_}", "kidney" in DECK[s0:s1].lower())

# ---------------------------------------------------------------------------
# 3 · Method map: every link resolves; preference guidance present
# ---------------------------------------------------------------------------
ids = set(re.findall(r"\{#([\w-]+)[ }]", DECK))
links = set(re.findall(r'href="#([\w-]+)"', s_map)) | set(re.findall(r"\]\(#([\w-]+)\)", s_map))
C.true(f"{MAP}] map links resolve", links and links <= ids, f"missing {links - ids}")
C.true(f"{MAP}] the map links to the estimator slide", "which-estimator" in links)
C.true(f"{MAP}] the Synthesis map links back to the opening map", "](#method-map)" in slide("A map of the methods"))
has(f"{MAP}]", s_map, "Can you argue you recorded everything that pushed on both", "could have got either treatment",
    "did people take what they were assigned", "only <i>offers</i> the treatment",
    "before it both had moved in parallel", "nothing else jumps there", "Names in bold are labels for now",
    "Use the first yes you could defend to a skeptic", "Branches 2 and 3 are not ranked", "up to chance",
    "difference in differences", "instrumental variables", "regression discontinuity", "synthetic control",
    "<b>Bound the effect</b>: with no assumption beyond the data, a range, not a number")

# Branch 4's example: the Manski bounds on the kidney stones, from the cells (no assumption about the missing outcomes)
lo1, hi1 = 273 / 700, (273 + 350) / 700
lo0, hi0 = 289 / 700, (289 + 350) / 700
C.close(f"{MAP}] Manski lower bound, pp", 100 * (lo1 - hi0), -52, 0.5)
C.close(f"{MAP}] Manski upper bound, pp", 100 * (hi1 - lo0), 48, 0.5)
C.true(f"{MAP}] branch 4 example matches the Manski slide", "kidney stones: from −52 to +48 percentage points" in s_map
       and "[-0.52,\\ +0.48]" in slide("Manski bounds"))

# Each example sits with the design the map names (quiz answers and design lines in the casebook)
EX = [("Scotland's smoking ban", "Scotland", "csQ12, \"Scotland's change vs England's change\""),
      ("Germany's minimum wage", "minimum wage", "**Design:** a DiD"),
      ("Colombia's school-voucher lottery", "PACES", 'quiz(csQ1, "IV: winning is the instrument"'),
      ("<i>Ser Pilo Paga</i>", "Ser Pilo Paga", 'quiz(csQ2, "RDD at each cutoff"'),
      ("German reunification", "Reunification", "**Design:** synthetic control")]
dz0, dz1 = section_span("designs")
for shown, where, design in EX:
    C.true(f"{MAP}] example {shown!r} is on the map", shown in s_map)
    C.true(f"{MAP}] {where!r} is in Section 5 with its design", where in DECK[dz0:dz1] and design in DECK[dz0:dz1])

# ---------------------------------------------------------------------------
# 4 · The data slide: every number recomputed
# ---------------------------------------------------------------------------
# Kidney stones: Charig et al. (1986) cells (successes, patients); A = open surgery, B = keyhole
KS = {("A", "small"): (81, 87), ("A", "large"): (192, 263), ("B", "small"): (234, 270), ("B", "large"): (55, 80)}
n_all = sum(n for _, n in KS.values())
nA = sum(n for (t, _), (_, n) in KS.items() if t == "A")
yA = sum(y for (t, _), (y, _) in KS.items() if t == "A")
yB = sum(y for (t, _), (y, _) in KS.items() if t == "B")
C.true(f"{DAT}] kidney stones: 700 patients, 350 per treatment", (n_all, nA) == (700, 350))
C.true(f"{DAT}] Charig abstract: 273 (78 %) open, 289 (83 %) keyhole", (yA, yB) == (273, 289)
       and round(100 * yA / 350) == 78 and round(100 * yB / 350) == 83)
C.true(f"{DAT} · notes] 700 of the study's 1,052 patients: 350 + 350 + 328 ESWL + 24 both",
       350 + 350 + 328 + 24 == 1052 and "700 of the study's 1,052 patients" in s_dat)
SUCCESS = "three months later, the stone gone or only fragments under 2 mm (millimetres) left"
has(f"{DAT}]", s_dat, "| 700 patients |", SUCCESS, "stone size: under 2 cm, or 2 cm and over")
has("[Running example]", s_kid, "the stone was gone or only fragments under 2 *mm* were left")
C.true("[Running example · notes] cites the source of the definition",
       "stones eliminated or reduced to less than 2 mm after three months (Charig et al. 1986, abstract)" in s_kid)

# Berkeley: R's UCBAdmissions, six departments (men applied, men admitted, women applied, women admitted)
UCB = {"D1": (825, 512, 108, 89), "D2": (560, 353, 25, 17), "D3": (325, 120, 593, 202),
       "D4": (417, 138, 375, 131), "D5": (191, 53, 393, 94), "D6": (373, 22, 341, 24)}
n_ucb = sum(v[0] + v[2] for v in UCB.values())
C.true(f"{DAT}] Berkeley: 4,526 applicants to six departments", n_ucb == 4526 and len(UCB) == 6)
has(f"{DAT}]", s_dat, "4,526 applicants to the six largest graduate departments, fall 1973")
has("[Berkeley admissions]", slide("A real reversal: Berkeley admissions"), "admitted or not, for 4,526 applicants")

# NSW / LaLonde
with open(os.path.join(HERE, "..", "data", "lalonde.csv")) as fh:
    ll = list(csv.DictReader(fh))
cnt = {k: sum(r["sample"] == k for r in ll) for k in ("nsw_treated", "nsw_control", "psid")}
C.true(f"{DAT}] NSW: 185 trained, 260 controls, 2,490 PSID men",
       (cnt["nsw_treated"], cnt["nsw_control"], cnt["psid"]) == (185, 260, 2490), str(cnt))
C.true(f"{DAT}] NSW: 445 men in the lottery", cnt["nsw_treated"] + cnt["nsw_control"] == 445)
has(f"{DAT}]", s_dat, "445 men in a lottery for places (185 won, 260 lost); plus 2,490 men who never applied")

# NHEFS
with open(os.path.join(HERE, "..", "data", "nhefs.csv")) as fh:
    nh = list(csv.DictReader(fh))
ages = [float(r["age"]) for r in nh]
C.true(f"{DAT}] NHEFS: 1,629 smokers", len(nh) == 1629, str(len(nh)))
C.true(f"{DAT}] NHEFS: aged 25-74 at baseline", (min(ages), max(ages)) == (25, 74), f"{min(ages)}-{max(ages)}")
C.true(f"{DAT}] NHEFS: treatment is qsmk, outcome wt82_71", {"qsmk", "wt82_71"} <= set(nh[0]))
n82 = sum(r["wt82"] != "" for r in nh)
C.true(f"{DAT}] NHEFS: 1,566 weighed again in 1982", n82 == 1566, str(n82))
has(f"{DAT}]", s_dat, "1,629 smokers aged 25–74", "1,566 weighed again in 1982")
has("[Take-home 2]", slide("Take-home 2 ·"), "1,566 of them again in 1982")

# ---------------------------------------------------------------------------
# 5 · Dataset tags: numbered 1-4 in order of first appearance, where the "Where" row says
# ---------------------------------------------------------------------------
tags = [(m.start(), int(m.group(1)), m.group(2)) for m in re.finditer(r"\[Dataset (\d) · ([^·\]]+)", DECK)]
first = {}
for pos, k, name in tags:
    first.setdefault(k, (pos, name.strip()))
C.true(f"{DAT}] datasets tagged 1-4, first appearances in that order",
       sorted(first) == [1, 2, 3, 4] and [first[k][0] for k in (1, 2, 3, 4)] == sorted(first[k][0] for k in first))


def section_of(pos):
    return [a for _, a in sections if section_span(a)[0] <= pos < section_span(a)[1]]


C.true(f"{DAT}] dataset 1 tagged on the running-example slide (before Foundations)", first[1][0] < fd0)
C.true(f"{DAT}] dataset 2 (Berkeley) first tagged in Foundations", section_of(first[2][0]) == ["foundations"])
C.true(f"{DAT}] dataset 3 (NSW) first tagged in Classical estimation",
       section_of(first[3][0]) == ["classical-estimation"])
C.true(f"{DAT}] dataset 4 (NHEFS) first tagged in Synthesis", section_of(first[4][0]) == ["synthesis"])
gr0, gr1 = section_span("causal-graphs")
C.true(f"{DAT}] Berkeley returns in Causal graphs (Parts 1 and 3)", "Berkeley" in DECK[gr0:gr1])
C.true(f"{DAT}] NHEFS is in take-homes 2 and 3", "NHEFS" in slide("Take-home 2 ·") and "NHEFS" in slide("Take-home 3 ·"))
C.true(f"{DAT}] NSW is in take-home 1", "lalonde.csv" in slide("Take-home 1 ·"))

# ---------------------------------------------------------------------------
# 6 · Which estimator: the kidney-stone numbers it quotes
# ---------------------------------------------------------------------------
p1 = {x: KS[("A", x)][0] / KS[("A", x)][1] for x in ("small", "large")}
p0 = {x: KS[("B", x)][0] / KS[("B", x)][1] for x in ("small", "large")}
px = {x: (KS[("A", x)][1] + KS[("B", x)][1]) / 700 for x in ("small", "large")}
pxa = {x: KS[("A", x)][1] / 350 for x in ("small", "large")}
ate = 100 * sum(px[x] * (p1[x] - p0[x]) for x in px)
att = 100 * sum(pxa[x] * (p1[x] - p0[x]) for x in px)
C.close(f"{EST}] standardization ATE (pp)", ate, 5.4, 0.05)
C.close(f"{EST}] ATT, the target of matching (pp)", att, 4.8, 0.05)
has(f"{EST}]", s_est, "**+5.4 pp**", "+4.8", "**the default**")
has(f"{EST} · notes]", s_est, "from 740 to 2,369 dollars", "+5.1 pp against +5.4")
C.true(f"{EST} · notes] the LaLonde lessons slide says the same 740 to 2,369",
       "moves regression from $740 to $2,369" in slide("What LaLonde teaches"))

C.done()
