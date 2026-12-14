#!/usr/bin/env python3
"""Regression suite for the opening slides of index.en.qmd and the "Which estimator should you prefer?" slide.

Slides: "The objective", "Course outline", "Every method in this deck, on one map" (menu: Methods mind map), "Which
method when? A map of the deck" (menu: Method map), "The data in this deck" (The datasets), the dataset tags where
each dataset first appears, and "Which estimator should you prefer?" in Section 7 (Which estimator when).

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
  6. The honest conclusion on "The whole story on one slide": the E-value (1.97) recomputed, and the wording states
     its size rather than claiming a factor of that strength is enough.
  7. The mind map (fdMmData, parsed as JSON): every method points at a slide that exists, in the section it names,
     optional (.deeper) exactly when the map draws it small; Bayesian exactly when that slide is in Section 6; the
     counts the notes quote; the readout's branch for each filter (e.g. "no family of their own"); labels short
     enough for their column.

Run: cd verify && python3 18_opening.py      (Python 3.9, numpy; under a second)
"""
import csv
import json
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
        "The data in this deck", "Every method in this deck, on one map", "Which method when? A map of the deck",
        "Our running example: kidney stones", "Small stones, large stones"]
C.true(f"{OBJ}] opening slides in order: title, motivation, objective, outline, anatomy, data, mind map, map, example",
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
    body = re.sub(r"^::: \{\.notes\}\n.*?^:::$", "", DECK[s0:s1], flags=re.S | re.M)   # slides only, notes removed
    C.true(f"{OUT}] the kidney stones really appear on the slides of section {a_} (not only in notes)",
           "kidney stone" in body.lower() and "stone size" in body.lower())
# The outline's companion links (they were on the old Roadmap): each file exists and its folder is published
with open(os.path.join(HERE, "..", "_quarto.yml"), encoding="utf-8") as fh:
    QYML = fh.read()
for f_ in ("code/kidney_stones.R", "code/inferencia_causal.R", "original/Inferencia_causal_clasica_y_bayesiana.pdf"):
    C.true(f"{OUT}] links {f_}, which exists and is under resources",
           f"]({f_})" in s_out and os.path.isfile(os.path.join(HERE, "..", f_))
           and f"- {f_.split('/')[0]}/" in QYML)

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
    "without it both would have kept moving in parallel", "nothing else jumps there", "Names in bold are labels for now",
    "A yes to question 1 settles it", "**ask both 2 and 3**", "no ↓ (a yes? ask 3 as well)", "up to chance",
    "difference in differences", "instrumental variables", "regression discontinuity", "synthetic control",
    "<b>Bound the effect</b>: with no assumption beyond the data, a range, not a number (for an outcome with limits")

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
# the abstract: "328 extracorporeal shockwave lithotripsy (ESWL), and 24 both percutaneous nephrolithotomy and ESWL"
C.true(f"{DAT} · notes] the other 352 = 328 ESWL alone + 24 ESWL with PCNL",
       1052 - 700 == 328 + 24 == 352
       and "the other 352 had shock-wave lithotripsy, 24 of them combined with percutaneous nephrolithotomy" in s_dat)
C.true("[Running example · notes] the other 352, 24 of them combined",
       "other 352 patients had shock-wave lithotripsy, 24 of them combined with keyhole surgery" in s_kid)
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
has(f"{EST}]", s_est, "**+5.4 pp**", "+4.8", "**a sensible default**", "both models wrong, biased too")
has(f"{EST} · notes]", s_est, "from 740 to 2,369 dollars", "+5.1 pp against +5.4")
C.true(f"{EST} · notes] the LaLonde lessons slide says the same 740 to 2,369",
       "moves regression from $740 to $2,369" in slide("What LaLonde teaches"))

# 7 · "The whole story on one slide": the honest conclusion quotes the E-value's size, not a sufficient condition.
# Prevalence ratio 2 and failure risk ratio 2 reach the bias factor RR only when U is near-universal among B's
# patients (VanderWeele & Ding's bound is a maximum over prevalences), so the slide must not say they suffice.
STORY = "[The whole story · conclusion"
s_story = slide("The whole story on one slide")
fA = 1 - sum(px[x] * p1[x] for x in px)            # adjusted failure risk under A
fB = 1 - sum(px[x] * p0[x] for x in px)            # ... under B
rr = fB / fA
e_val = rr + (rr * (rr - 1)) ** 0.5
C.close(f"{STORY}] failure risk ratio B/A", rr, 1.32, 0.005)
C.close(f"{STORY}] E-value", e_val, 1.97, 0.005)
bf = lambda p_b, p_a, r: (1 + (r - 1) * p_b) / (1 + (r - 1) * p_a)   # bias factor of a binary U
C.true(f"{STORY}] 'twice as common, doubling the risk' is not enough at ordinary prevalences (20 % vs 40 %)",
       bf(0.4, 0.2, 2) < rr <= bf(1.0, 0.5, 2) + 0.01, f"{bf(0.4, 0.2, 2):.3f} < {rr:.3f}")
has(f"{STORY}]", s_story, "E-value 1.97", "the E-value, about 2, is modest",
    "would not have to be very strong to explain the gap away")
C.true(f"{STORY}] the sufficiency claim is gone", "doubling the risk of failure, could explain the gap away" not in s_story)

# ---------------------------------------------------------------------------
# 8 · The mind map ("Every method in this deck, on one map"): its data agree with the deck
# ---------------------------------------------------------------------------
MM = "[Methods mind map"
s_mm = slide("Every method in this deck, on one map")
mm_json = re.search(r"^fdMmData = \((\{.*?^\})\)", s_mm, flags=re.S | re.M)
C.true(f"{MM}] fdMmData is on the slide and parses as JSON", mm_json is not None)
MMD = json.loads(mm_json.group(1))
fams, meths, mlinks = MMD["families"], MMD["methods"], MMD["links"]
fam_ids, m_ids = [f_["id"] for f_ in fams], [m_["id"] for m_ in meths]
C.true(f"{MM}] family and method ids are unique", len(set(fam_ids)) == len(fams) and len(set(m_ids)) == len(meths))
C.true(f"{MM}] every method's family exists, and every family has a method",
       {m_["fam"] for m_ in meths} == set(fam_ids))
C.true(f"{MM}] methods are listed family by family (the layout stacks them in this order)",
       [m_["fam"] for m_ in meths] == sorted((m_["fam"] for m_ in meths), key=fam_ids.index))
C.true(f"{MM}] every link joins two methods on the map, with a reason",
       all(a_ in m_ids and b_ in m_ids and a_ != b_ and w_ for a_, b_, w_ in mlinks))
C.true(f"{MM}] schools are C, B or I; sides L or R", {m_["school"] for m_ in meths} <= {"C", "B", "I"}
       and {f_["side"] for f_ in fams} <= {"L", "R"})
# Each side's column must fit the 436-unit viewBox at the layout's spacing (25 per method, 11 between families)
for side in ("L", "R"):
    fs_ = [f_["id"] for f_ in fams if f_["side"] == side]
    n_ = sum(m_["fam"] in fs_ for m_ in meths)
    C.true(f"{MM}] side {side}: {n_} methods in {len(fs_)} families fit the map's height",
           (n_ - 1) * 25 + (len(fs_) - 1) * 11 <= 436 - 2 * 14, f"{(n_ - 1) * 25 + (len(fs_) - 1) * 11}")
C.true(f"{MM}] labels fit their ~197 px column (at most 28 characters with the ° of optional ones)",
       all(len(m_["label"]) + (not m_["core"]) <= 28 for m_ in meths),
       str([m_["label"] for m_ in meths if len(m_["label"]) + (not m_["core"]) > 28]))
C.true(f"{MM}] hub texts fit their box (name <= 20, problem <= 26 characters)",
       all(len(f_["name"]) <= 20 and len(f_["problem"]) <= 26 for f_ in fams))

SEC_IDS = [a_ for _, a_ in sections]
for m_ in meths:
    lbl = f"{MM}] {m_['label']}"
    heads = [h for h in re.finditer(r"^## (.*)$", DECK, flags=re.M) if h.group(1).startswith(m_["slide"])]
    C.true(f"{lbl}: its slide {m_['slide']!r} exists, once", len(heads) == 1, str(len(heads)))
    if len(heads) != 1:
        continue
    pos, head = heads[0].start(), heads[0].group(1)
    C.true(f"{lbl}: drawn {'big (core)' if m_['core'] else 'small (optional)'}, and its slide "
           f"{'is not' if m_['core'] else 'is'} .deeper", ("{" in head and ".deeper" in head.split("{", 1)[1]) != m_["core"])
    C.true(f"{lbl}: its slide is in Section {m_['sec']}", section_of(pos) == [SEC_IDS[m_["sec"] - 1]], str(section_of(pos)))
    C.true(f"{lbl}: Bayesian exactly when its slide is in Section 6 (Bayesian)",
           (m_["school"] == "B") == (section_of(pos) == ["bayesian"]))

# The counts the notes quote, and the readout's claims for each filter (the readout computes them from the same data)
n_m, n_f = len(meths), len(fams)
by_school = {k: [m_ for m_ in meths if m_["school"] == k] for k in "CBI"}
fams_with = {k: {m_["fam"] for m_ in by_school[k]} for k in "CBI"}
n_core = sum(m_["core"] for m_ in meths)
C.true(f"{MM}] 30 methods in 7 families", (n_m, n_f) == (30, 7), f"{n_m}, {n_f}")
C.true(f"{MM}] 16 classical, 6 Bayesian, 8 either school",
       tuple(len(by_school[k]) for k in "CBI") == (16, 6, 8), str({k: len(v) for k, v in by_school.items()}))
C.true(f"{MM}] 20 on the core path, 10 optional", (n_core, n_m - n_core) == (20, 10), str(n_core))
C.true(f"{MM}] classical methods sit in 6 families, all but stress tests",
       len(fams_with["C"]) == 6 and set(fam_ids) - fams_with["C"] == {"sens"})
C.true(f"{MM}] Bayesian methods sit in 4 families: adjustment, natural experiments, stress tests, beyond the average",
       fams_with["B"] == {"adj", "nat", "sens", "het"})
C.true(f"{MM}] assumption tools sit in 4 families", len(fams_with["I"]) == 4)
own_b = [f_ for f_ in fam_ids if all(m_["school"] == "B" for m_ in meths if m_["fam"] == f_)]
C.true(f"{MM} · readout] the Bayesian filter's 'no family of their own' branch is the one shown (no family is all "
       "Bayesian)", not own_b and len(fams_with["B"]) > 1, str(own_b))
has(f"{MM} · notes]", s_mm, "30 methods in 7 families; 16 classical, 6 Bayesian, 8 identification and design tools; "
    "20 on the core path, 10 optional", "the 6 orange nodes sit in 4 different families (adjustment, natural "
    "experiments, stress tests, beyond the average), and no family is orange throughout", "Press Classical: 16 methods in 6 families (all but "
    "stress tests)", "Press Either school: 8 tools in 4 families")
has(f"{MM} · readout]", s_mm, "with no family of their own", "Names are labels for now",
    "A family is set by the question you face", "doctors chose mostly by stone size, which also affects success: a "
    "<i>common cause</i> of <i>T</i> and <i>Y</i>. It was recorded. Which family computes the effect? Would a Bayesian "
    "analysis sit in another family?")
C.true(f"{MAP}] sensitivity to a missed cause is asked on branches 2 and 3, not after a coin or for bounds",
       "**on branches 2 and 3**, also ask how strong a missed cause would have to be" in s_map
       and "applies on branches 2 and 3" in s_map and "and ask how strong a missed cause" not in s_map)
# The prompt's answer, as the notes give it: the kidney stones are Adjustment, and a Bayesian version sits there too
adj_b = [m_["label"] for m_ in meths if m_["fam"] == "adj" and m_["school"] == "B"]
C.true(f"{MM} · notes] kidney stones = Adjustment (all common causes measured), which holds a Bayesian method",
       next(f_["problem"] for f_ in fams if f_["id"] == "adj") == "all common causes measured"
       and "Bayesian g-computation" in adj_b and "Bayesian g-computation is in the same family" in s_mm, str(adj_b))
manski = next(m_ for m_ in meths if m_["id"] == "manski")
C.true(f"{MM}] Manski bounds need an outcome with known limits (unbounded outcomes give infinite bounds)",
       "known limits" in manski["needs"])
C.true(f"{MM} · readout] no symbol the deck has not defined yet (τ, μ, e(x)) in the map's texts",
       not re.search(r"τ|μ<sub>|<i>e</i>\(", mm_json.group(1)) and "τ > 0" not in s_mm)
# The readout links each method to its section: the anchors it uses must be the seven sections, in order
anchors = re.search(r"const SEC = \[([^\]]+)\]", s_mm)
C.true(f"{MM} · readout] section anchors are the deck's seven sections in order",
       anchors and re.findall(r'"([\w-]+)"', anchors.group(1)) == SEC_IDS)
# The examples the notes use: AIPW links to regression, IPW and double ML / TMLE
aipw_nb = {b_ if a_ == "aipw" else a_ for a_, b_, _ in mlinks if "aipw" in (a_, b_)}
C.true(f"{MM} · notes] AIPW's dashed links go to regression, IPW and double ML/TMLE", aipw_nb == {"gcomp", "ipw", "dml"})
C.true(f"{MM}] the decision map's notes point back to the mind map", "the mind map on the previous slide shows both" in s_map)

C.done()
