#!/usr/bin/env python3
"""Regression suite for the seven optional slides on foundation models for tables, at the end of Section 3.

Slides (menu "Foundation models 1" to "7"): draw the SCM; generate rows; context and query; loss and backpropagation;
resample, then freeze; why it works; do(T = 1). They share one toy SCM: T := S xor U, Y := 1[2T - S + E > 0], with S, U
and E independent 0/1 draws. Where a probability matters, S and E are fair coins and P(U = 1) = 0.2.

What is checked:
  1. Structure: the seven slides follow the Causal graphs recap and precede Classical Estimation, in order; each is
     optional (.deeper) and has a menu title, a student action, a revealable answer and notes; the link to the
     backdoor formula resolves; every work cited has an entry on References XII.
  2. The arrows: each of the nine candidate arrows is marked right exactly when the tail changes the head's assignment.
  3. The rows: 000, 111, 100, 011, the sums behind them, and the worked row.
  4. The two rules: both fit the context, and they disagree on the query.
  5. The loss (0.290), the errors and slopes (against finite differences), and every update the widget can show.
  6. The resampled tables: a port of grTfTable, what the readout says about each SCM, and what the notes say.
  7. The "why it works" chart, exactly: the best network a kind of training could give is the posterior predictive
     under the SCMs it trained on. Every possible context is enumerated; a simulation from the raw SCMs agrees.
  8. do(T = 1) on row three, seeing against doing in the toy, and the kidney stones.
  9. The published numbers, as read in the sources (quotes beside the checks).

Run: cd verify && python3 19_foundation_models.py      (Python 3.9, numpy; a few seconds)
"""
import itertools as it
import math
import os
import re

import numpy as np

from deckjs import Checker, expit, mulberry32

HERE = os.path.dirname(os.path.abspath(__file__))
C = Checker("19 Foundation models for tables: a toy SCM, training by hand, do(T = 1)")
with open(os.path.join(HERE, "..", "index.en.qmd"), encoding="utf-8") as fh:
    DECK = fh.read()

SLIDES = [("Foundation models learn from SCMs: draw one", "draw the SCM"),
          ("Your turn: run the SCM, row by row", "generate rows"),
          ("Hide two outcomes: context and query rows", "context and query"),
          ("Score the guesses, then update the weights", "loss and backpropagation"),
          ("A new SCM for every table, then frozen weights", "resample, then freeze"),
          ("Why do simulated tables work on real ones?", "why it works"),
          (r"$\operatorname{do}(T = 1)$ on row three: doing, not predicting", "do(T = 1)")]


def slide(title):
    """(heading line, text before the notes, notes) of the one slide whose ## title starts with title."""
    hits = [m.start() for m in re.finditer(r"^## " + re.escape(title), DECK, flags=re.M)]
    assert len(hits) == 1, (title, len(hits))
    end = re.search(r"^#{1,2} ", DECK[hits[0] + 3:], flags=re.M)
    text = DECK[hits[0]: hits[0] + 3 + end.start()]
    head, _, rest = text.partition("\n")
    body, _, notes = rest.partition("::: {.notes}")
    return head, body, notes


HEAD, BODY, NOTES = zip(*(slide(t) for t, _ in SLIDES))
TAG = [f"[Foundation models {k + 1}: {m}" for k, (_, m) in enumerate(SLIDES)]


def has(k, where, *phrases):
    """The slide (or its notes) contains each phrase."""
    for ph in phrases:
        C.true(f"{TAG[k]}{' · notes' if where is NOTES else ''}] text: {ph!r}", ph in where[k])


# ---------------------------------------------------------------------------
# 1 · Structure
# ---------------------------------------------------------------------------
start = DECK.index("\n## Recap: Causal graphs")
block = DECK[start: DECK.index("\n# Classical Estimation {")]
order = [m.group(1) for m in re.finditer(r"^## ([^{\n]*(?:\{do\}[^{\n]*)?)", block, flags=re.M)]
C.true("[Section 3] recap, then the seven slides in order, then Classical Estimation",
       [o.strip() for o in order] == ["Recap: Causal graphs"] + [t for t, _ in SLIDES], str(order))
for k, (_, menu) in enumerate(SLIDES):
    C.true(f"{TAG[k]}] optional, styled, and named in the menu",
           all(w in HEAD[k] for w in (".smaller", ".deeper", ".grTf", f'data-menu-title="Foundation models {k + 1}: {menu}"')))
    C.true(f"{TAG[k]}] a student action", "Your turn" in BODY[k])
    n_open, n_close = BODY[k].count('<details class="answer"><summary>Show the answer</summary>'), BODY[k].count("</details>")
    C.true(f"{TAG[k]}] a revealable answer, closed properly", n_open == n_close == 1, f"{n_open} opened, {n_close} closed")
    C.true(f"{TAG[k]} · notes] speaker notes, marked optional", NOTES[k].strip().startswith("Optional") and len(NOTES[k]) > 800)
    C.true(f"{TAG[k]}] at least one interactive cell", "```{ojs}" in BODY[k])
C.true("[Recap: Causal graphs · notes] tells the presenter how to skip the seven slides",
       "Seven optional slides come first" in block and "press M and choose Classical Estimation" in block)
C.true(f"{TAG[6]}] the backdoor link resolves",
       "(#the-backdoor-adjustment-formula)" in BODY[6]
       and len(re.findall(r"^## The backdoor adjustment formula(?: \{(?![^}]*#)[^}]*\})?\s*$", DECK, flags=re.M)) == 1)
C.true(f"{TAG[6]} · notes] the counterfactual recipe it names is a slide", "\n## Counterfactuals in an SCM" in DECK
       and "Counterfactuals in an SCM" in NOTES[6])
refs = slide("References XII: foundation models for tables")[1]
CITED = [("Hollmann et al.", "Hollmann, N.", "2023", "arXiv:2207.01848"), ("Hollmann et al.", "Hollmann, N.", "2025", "*Nature*, 637"),
         ("Jeong et al.", "Jeong, M.", "2026", "arXiv:2612.08668"), ("Qu et al.", "Qu, J.", "2026", "arXiv:2602.11139"),
         ("Zhang et al.", "Zhang, X.", "2025", "arXiv:2510.21204"), ("Erickson et al.", "Erickson, N.", "2025", "arXiv:2506.16791"),
         ("Robertson et al.", "Robertson, J.", "2025", "arXiv:2506.06039"), ("Balazadeh et al.", "Balazadeh, V.", "2025", "arXiv:2506.07918")]
for short, first, year, ident in CITED:
    entry = [ln for ln in refs.splitlines() if ln.startswith("- " + first) and f"({year})" in ln and ident in ln]
    C.true(f"[References XII] {short} ({year}) has one entry, and a slide cites it",
           len(entry) == 1 and any(re.search(re.escape(short) + r"[^·\]]*" + year, b) for b in BODY))
C.true("[References XII] no entry goes uncited", sum(ln.startswith("- ") for ln in refs.splitlines()) == len(CITED))
C.true("[Appendix: notation] the new symbols are listed",
       r"| $\oplus$; $\mathbf{1}[\cdot]$" in DECK and "foundation-model slides only: severity (a confounder)" in DECK)

# ---------------------------------------------------------------------------
# 2 · The toy SCM and its arrows
# ---------------------------------------------------------------------------
f_T = lambda S, U: S ^ U
f_Y = lambda T, S, E: int(2 * T - S + E > 0)


def run(S, U, E, doT=None):
    """Port of grTfRun: (T, 2T - S + E, Y); doT replaces T's assignment."""
    T = f_T(S, U) if doT is None else doT
    return T, 2 * T - S + E, f_Y(T, S, E)


has(0, BODY, r"T := S \oplus U", r"Y := \mathbf{1}[\,2T - S + E > 0\,]",
    "const T = doT === null ? S ^ U : doT, score = 2 * T - S + E;", "Y: score > 0 ? 1 : 0",
    "grTfRows = [[0, 0, 0], [1, 0, 0], [1, 1, 1], [0, 1, 0]]")


def matters(f, args, v):
    """Does changing v, with the other arguments held, ever change f?"""
    if v not in args:
        return False
    j = args.index(v)
    return any(f(*x) != f(*(x[:j] + (1 - x[j],) + x[j + 1:])) for x in it.product((0, 1), repeat=len(args)))


EQ = {"T": (f_T, ("S", "U")), "Y": (f_Y, ("T", "S", "E"))}         # S, U and E have no assignment
cand = re.findall(r'\{a: "(\w)", b: "(\w)", ok: (true|false)', BODY[0])
C.true(f"{TAG[0]}] nine candidate arrows, no repeats", len(cand) == 9 == len({(a, b) for a, b, _ in cand}))
for a, b, ok in cand:
    truth = b in EQ and matters(*EQ[b], a)
    C.true(f"{TAG[0]}] {a} → {b} is marked {'right' if ok == 'true' else 'wrong'}", (ok == "true") == truth)
right = {(a, b) for a, b, ok in cand if ok == "true"}
C.true(f"{TAG[0]}] the five right arrows are all the arrows there are",
       right == {(v, h) for h, (f, args) in EQ.items() for v in "SUETY" if v != h and matters(f, args, v)} and len(right) == 5)
drawn = set(re.findall(r'\["(\w)", "(\w)"(?:, "effect")?\]', BODY[0].split('<details class="answer">')[1]))
C.true(f"{TAG[0]}] the answer draws the same five arrows", drawn == right, str(sorted(drawn)))
C.true(f"{TAG[0]}] S points into both T and Y: a confounder", {("S", "T"), ("S", "Y")} <= right)

# ---------------------------------------------------------------------------
# 3 · Four rows, by hand
# ---------------------------------------------------------------------------
DRAWS = [(0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 0)]
ROWS = [(S, run(S, U, E)[0], run(S, U, E)[2]) for S, U, E in DRAWS]
word = lambda r: "".join(map(str, r))
C.true(f"{TAG[1]}] rows written: 000, 111, 100, 011", [word(r) for r in ROWS] == ["000", "111", "100", "011"], str(ROWS))
answer = BODY[1].split('<details class="answer">')[1]
for i, (S, U, E) in enumerate(DRAWS):
    T, s, Y = run(S, U, E)
    row = (rf"| {i + 1} | $({S}, {U}, {E})$ | ${S} \oplus {U} = {T}$ | ${2 * T} - {S} + {E} = {s}$ | "
           rf"{'yes' if s > 0 else 'no'}: $Y := {Y}$ | **{S}{T}{Y}** |")
    C.true(f"{TAG[1]}] answer, row {i + 1}: sum {s}, written {S}{T}{Y}", row in answer)
C.true(f"{TAG[1]}] the worked row (1, 0, 1): T = 1, sum 2, written 111; not one of the four draws, and not a copy of its own draw",
       run(1, 0, 1) == (1, 2, 1) and (1, 0, 1) not in DRAWS and (1, *run(1, 0, 1)[::2]) != (1, 0, 1))
has(1, BODY, "draw (S, U, E) = (1, 0, 1)", r"1 \oplus 0 = 1", "2 - 1 + 1 = 2 > 0", "$(S, T, Y) = (1, 1, 1)$, or **111**",
    "All four rows written: 000, 111, 100, 011.", 'grTfPill("Check my rows"')
C.true(f"{TAG[1]} · notes] draws (1, 0, 1) and (1, 0, 0) write the same row", run(1, 0, 1)[::2] == run(1, 0, 0)[::2])
C.true(f"{TAG[1]} · notes] rows 1 and 3 have a sum of exactly 0", [run(*d)[1] for d in DRAWS] == [0, 1, 0, 2])
has(1, NOTES, "row 1 is 000, row 2 is 111, row 3 is 100, row 4 is 011", "S and E are fair coins and U is 1 for one patient in five")

# ---------------------------------------------------------------------------
# 4 · Context and query
# ---------------------------------------------------------------------------
CTX, QRY = ROWS[:2], ROWS[2:]
copies = {"T": lambda r: r[1], "S": lambda r: r[0]}
for v, f in copies.items():
    C.true(f"{TAG[2]}] “Y copies {v}” fits both context rows", all(f(r) == r[2] for r in CTX))
C.true(f"{TAG[2]}] on the query the rules say (0, 1) and (1, 0)", [tuple(copies[v](r) for r in QRY) for v in "TS"] == [(0, 1), (1, 0)])
C.true(f"{TAG[2]}] the truth is (0, 1), so “copies T” was right", tuple(r[2] for r in QRY) == (0, 1))
C.true(f"{TAG[2]} · notes] “copies T” is not the real equation: mild, untreated, E = 1 recovers", run(0, 0, 1) == (0, 1, 1))
has(2, BODY, "predict $(0, 1)$ and $(1, 0)$ for rows 3 and 4", "$Y_3 = 0$, $Y_4 = 1$", "TabPFNClassifier()", "tab_pfn(Y ~ S + T, data = context)",
    "no weight changes", "the 700 kidney-stone patients")

# ---------------------------------------------------------------------------
# 5 · The loss and backpropagation
# ---------------------------------------------------------------------------
has(3, BODY, "const W0 = [0, Math.log(0.2 / 0.8), Math.log(0.7 / 0.3)], X = [[1, 1, 0], [1, 0, 1]], y = [0, 1];",
    "(q - y[i]) / 2", "st.w = st.w.map((v, j) => v - g[j])", "loss: -(Math.log(1 - p[0]) + Math.log(p[1])) / 2")
X, y = np.array([[1.0, S, T] for S, T, _ in QRY]), np.array([r[2] for r in QRY], float)
C.true(f"{TAG[3]}] the widget's inputs and truths are rows 3 and 4", X.tolist() == [[1, 1, 0], [1, 0, 1]] and y.tolist() == [0, 1])
prob = lambda w: np.array([expit(v) for v in X @ w])


def loss(w):
    p = prob(w)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


w0 = np.array([0, math.log(.2 / .8), math.log(.7 / .3)])
C.close(f"{TAG[3]}] row 3 starts at probability", prob(w0)[0], .2, 1e-12)
C.close(f"{TAG[3]}] row 4 starts at probability", prob(w0)[1], .7, 1e-12)
C.close(f"{TAG[3]}] row 3 costs -ln 0.8", -math.log(1 - .2), .223, 5e-4)
C.close(f"{TAG[3]}] row 4 costs -ln 0.7", -math.log(.7), .357, 5e-4)
C.close(f"{TAG[3]}] mean cross-entropy", loss(w0), .290, 5e-4)
C.close(f"{TAG[3]}] the rounded costs also average to", (.223 + .357) / 2, .290, 1e-12)
C.close(f"{TAG[3]} · notes] a coin toss costs ln 2", math.log(2), .693, 5e-4)
C.close(f"{TAG[3]} · notes] the usual mistake, -ln 0.2", -math.log(.2), 1.609, 5e-4)
has(3, BODY, r"$-\ln 0.8 = 0.223$", r"$-\ln 0.7 = 0.357$", r"$(0.223 + 0.357)/2 = \mathbf{0.290}$")
err = (prob(w0) - y) / 2
grad = X.T @ err
h = 1e-6
numeric = np.array([(loss(w0 + h * d) - loss(w0 - h * d)) / (2 * h) for d in np.eye(3)])
for lab, got, want in zip(("row 3 sends back", "row 4 sends back"), err, (.100, -.150)):
    C.close(f"{TAG[3]} · notes] {lab}", got, want, 5e-4)
for lab, got, num, want in zip(("w0", "w_S", "w_T"), grad, numeric, (-.050, .100, -.150)):
    C.close(f"{TAG[3]} · notes] slope of {lab}", got, want, 5e-4)
    C.close(f"{TAG[3]}] slope of {lab} against a finite difference", num, got, 1e-8)
path = [w0]
for _ in range(500):
    path.append(path[-1] - X.T @ ((prob(path[-1]) - y) / 2))
P = np.array([prob(w) for w in path])
L = np.array([loss(w) for w in path])
for lab, got, want, tol in (("w0", path[1][0], .05, 5e-3), ("w_S", path[1][1], -1.49, 5e-3), ("w_T", path[1][2], 1.00, 5e-3),
                            ("row 3's probability", P[1][0], .192, 5e-4), ("row 4's probability", P[1][1], .740, 5e-4), ("loss", L[1], .257, 5e-4)):
    C.close(f"{TAG[3]} · notes] after one update, {lab}", got, want, tol)
for lab, got, want in (("row 3's probability", P[21][0], .074), ("row 4's probability", P[21][1], .925), ("loss", L[21], .077)):
    C.close(f"{TAG[3]} · notes] after 21 updates, {lab}", got, want, 5e-4)
C.true(f"{TAG[3]}] readout “moved both rows towards the truth”: true at every update",
       bool(np.all(np.diff(P[:, 0]) < 0) and np.all(np.diff(P[:, 1]) > 0) and np.all(np.diff(L) < 0)))
slope = lambda v: ("" if float(f"{abs(v):.3f}") == 0 else "−" if v < 0 else "+") + f"{abs(v):.3f}"
C.true(f"{TAG[3]}] no slope is ever printed as −0.000", all("−0.000" != slope(g) != "+0.000" for w in path for g in X.T @ ((prob(w) - y) / 2)))
C.true(f"{TAG[3]}] (b) row 3 wants w0 lower, row 4 wants it higher, and row 4's larger error wins", err[0] > 0 > err[1] and abs(err[1]) > abs(err[0]) and path[1][0] > 0)
C.true(f"{TAG[3]} · notes] w0's rise alone makes row 3 worse; the fall in w_S more than makes up for it",
       expit(path[1][0] + w0[1]) > P[0][0] > P[1][0])
C.true(f"{TAG[3]}] (b) the misses are 0.3 (row 4) and 0.2 (row 3); w0 rises by 0.15 - 0.10 = 0.05",
       np.allclose([.7 - 1, .2 - 0], [-.3, .2]) and np.allclose(err, [.1, -.15]) and abs((path[1][0] - path[0][0]) - (.15 - .10)) < 1e-12)
has(3, BODY, "it missed by 0.3, row 3 by 0.2. Halved, as the loss is a mean of two: $w_0$ rises by $0.15 - 0.10 = 0.05$", "halved because the loss averages two rows", "gradient descent (step size 1)")
has(3, NOTES, "+0.100 for row 3 and −0.150 for row 4", "w0 = 0.05, w_S = −1.49, w_T = 1.00", "0.192 and 0.740 and the loss is 0.257",
    "0.074 and 0.925 and the loss is 0.077", "made up for illustration")

# ---------------------------------------------------------------------------
# 6 · A new SCM for every table
# ---------------------------------------------------------------------------
has(4, BODY, 'const r = mulberry32(3471985 + n), rule = ["xor", "coin", "nxor"][Math.floor(3 * r())];',
    "const a = [2, 1, 0, -1, -2][Math.floor(5 * r())], b = [-2, -1, 0][Math.floor(3 * r())];",
    'const S = +(r() < 0.5), U = +(r() < (rule === "coin" ? 0.5 : 0.2)), E = +(r() < 0.5);',
    'const T = rule === "coin" ? U : rule === "xor" ? S ^ U : 1 - (S ^ U);', "Y: +(a * T + b * S + E > 0)")
RULES, AS, BS = ("xor", "coin", "nxor"), (2, 1, 0, -1, -2), (-2, -1, 0)
treat = {"xor": lambda S, U: S ^ U, "coin": lambda S, U: U, "nxor": lambda S, U: 1 - (S ^ U)}
P_U = {"xor": .2, "coin": .5, "nxor": .2}


def table(n):
    """Port of grTfTable: (rule, a, b, rows written)."""
    if n == 1:
        return "xor", 2, -1, ROWS
    r = mulberry32(3471985 + n)
    rule, a, b = RULES[int(3 * r())], AS[int(5 * r())], BS[int(3 * r())]
    rows = []
    for _ in range(4):
        S, U, E = int(r() < .5), int(r() < P_U[rule]), int(r() < .5)
        T = treat[rule](S, U)
        rows.append((S, T, int(a * T + b * S + E > 0)))
    return rule, a, b, rows


WANT = {2: ("coin", 2, -1, "011 011 111 000"), 3: ("xor", 0, -2, "000 011 110 001"), 4: ("nxor", 2, -1, "100 011 111 100"),
        5: ("coin", -2, -1, "100 100 010 110")}
for n, (rule, a, b, rows) in WANT.items():
    got = table(n)
    C.true(f"{TAG[4]} · notes] table {n}: {rule}, a = {a}, b = {b}, rows {rows}", got[:3] == (rule, a, b) and " ".join(map(word, got[3])) == rows,
           str(got))
t3 = table(3)[3]
C.true(f"{TAG[4]} · notes] table 3: “Y copies T” fits the context, then is wrong on both query rows",
       all(r[1] == r[2] for r in t3[:2]) and all(r[1] != r[2] for r in t3[2:]))
C.true(f"{TAG[4]} · notes] table 3's query rows: Y = 0 at S = T = 1, Y = 1 at S = T = 0", t3[2:] == [(1, 1, 0), (0, 0, 1)])
copy_fits = lambda rows: all(r[1] == r[2] for r in rows[:2])
copy_hits = lambda rows: sum(r[1] == r[2] for r in rows[2:])
C.true(f"{TAG[4]}] readout “Y copies T”: fits tables 1, 2 and 3, then gets 2, 2 and 0 of the 2 hidden outcomes",
       [(copy_fits(table(n)[3]), copy_hits(table(n)[3])) for n in (1, 2, 3)] == [(True, 2), (True, 2), (True, 0)])
C.true(f"{TAG[4]}] both versions of that readout turn up among the first tables", {copy_fits(table(n)[3]) for n in range(1, 10)} == {True, False})
has(4, BODY, "fits = c1.T === c1.Y && c2.T === c2.Y, hits = (q3.T === q3.Y) + (q4.T === q4.Y)", "already fails in rows 1 and 2")
has(4, NOTES, "The context rows are (S, T, Y) = 000 and 011", "Table 4: mild cases are treated and treatment helps",
    "Table 5: a coin toss, and treatment harms", "Y := 1[−2S + E > 0]", "no network runs in the page")
C.true(f"{TAG[4]}] forty different tables in a row draw every rule for T and every size of effect",
       {table(n)[0] for n in range(2, 42)} == set(RULES) and {table(n)[1] for n in range(2, 42)} == set(AS))
# What the readout says about an SCM, for every SCM it can draw
bits = lambda rule: [(S, U, E, .5 * (P_U[rule] if U else 1 - P_U[rule]) * .5) for S, U, E in it.product((0, 1), repeat=3)]
for rule in RULES:
    p1 = [sum(w for S, U, E, w in bits(rule) if S == s and treat[rule](S, U)) / .5 for s in (0, 1)]
    says = {"xor": p1[1] > .5 > p1[0], "nxor": p1[0] > .5 > p1[1], "coin": abs(p1[0] - p1[1]) < 1e-12}[rule]
    C.true(f"{TAG[4]}] readout on treatment for rule {rule}: P(T = 1) is {p1[0]:.1f} mild, {p1[1]:.1f} severe", says)
eff = lambda a, b: [int(a + b * S + E > 0) - int(b * S + E > 0) for S in (0, 1) for E in (0, 1)]       # Y(1) - Y(0), by (S, E)
C.true(f"{TAG[4]}] readout “helps / harms / does nothing” follows the sign of T's coefficient in all 15 equations for Y",
       all((min(e) >= 0 < max(e)) if a > 0 else (max(e) <= 0 > min(e)) if a < 0 else not any(e) for a in AS for b in BS for e in [eff(a, b)]))


def equation(a, b):
    """Port of the widget's text for 1[... > 0]."""
    term = lambda c, v: "" if c == 0 else ("−" if c < 0 else "+") + (str(abs(c)) if abs(c) > 1 else "") + v
    return re.sub(r"(?!^)([+−])", r" \1 ", re.sub(r"^\+", "", term(a, "T") + term(b, "S") + "+E"))


coefs = lambda text: {v: (-1 if sign == "−" else 1) * int(size or 1) for sign, size, v in re.findall(r"([+−]?) ?(\d?)([TSE])", text)}
C.true(f"{TAG[4]}] the equation printed is the one that is run, for all 15",
       all(coefs(equation(a, b)) == {v: c for v, c in (("T", a), ("S", b), ("E", 1)) if c} for a in AS for b in BS)
       and equation(2, -1) == "2T − S + E" and equation(0, -2) == "−2S + E", equation(2, -1))
STONES = {(0, 1): (81, 87), (1, 1): (192, 263), (0, 0): (234, 270), (1, 0): (55, 80)}          # (large stone, surgery A): Charig et al. (1986)
C.true(f"{TAG[4]} · notes] all eight (S, T, Y) combinations occur among the 700 kidney-stone patients",
       all(0 < s < n for s, n in STONES.values()) and sum(n for _, n in STONES.values()) == 700)
C.close(f"{TAG[4]} · notes] success rate, large stone and surgery B (%)", 100 * STONES[1, 0][0] / STONES[1, 0][1], 69, .5)
C.close(f"{TAG[4]} · notes] success rate, small stone and surgery A (%)", 100 * STONES[0, 1][0] / STONES[0, 1][1], 93, .5)
has(4, BODY, "Causilo 1.5 (Jeong et al., 2026, §2; graph redrawn from its Figure 1)", "TabPFN (Hollmann et al., 2023, §4.3; 2025)", "Frozen weights: its §4.",
    "**Our toy is simpler than the real thing.**", "Readouts", "Hidden nodes", "in-context learning")

# ---------------------------------------------------------------------------
# 7 · Why it works: exact accuracy of the best network each training could give
# ---------------------------------------------------------------------------
CELLS = list(it.product((0, 1), repeat=3))                  # (S, T, Y); cell 2x + y belongs to the input x = (S, T)


def law(rule, a, b):
    """P(S, T, Y) for one SCM, over CELLS."""
    p = dict.fromkeys(CELLS, 0.0)
    for S, U, E, w in bits(rule):
        T = treat[rule](S, U)
        p[S, T, int(a * T + b * S + E > 0)] += w
    return [p[c] for c in CELLS]


ALL45 = np.array([law(r, a, b) for r in RULES for a in AS for b in BS])
ONE = np.array([law("xor", 2, -1)])
COIN_Y = np.array([[(law(r, 0, 0)[2 * x] + law(r, 0, 0)[2 * x + 1]) * (q if yy else 1 - q) for x in range(4) for yy in (0, 1)]
                   for r in RULES for q in (.1, .3, .5, .7, .9)])                              # Y: a coin whose bias differs by table
C.true(f"{TAG[5]}] 45 SCMs: 3 rules for T, 5 effects of treatment, 3 of severity", len(ALL45) == 45 and np.allclose(ALL45.sum(1), 1))


def contexts(n):
    """Every multiset of n rows over the 8 cells, with its multinomial coefficient."""
    cnt = np.array([np.diff((-1,) + bars + (n + 7,)) - 1 for bars in it.combinations(range(n + 7), 7)])
    coef = np.array([math.factorial(n) / math.prod(math.factorial(int(m)) for m in row) for row in cnt])
    return cnt, coef


def answers(fam, cnt):
    """The best network's P(Y = 1 | x, context) for every context and input x: the average over fam, weighted by fit."""
    like = np.prod(fam[:, None, :] ** cnt[None], axis=2)                                       # SCM x context
    num, den = like.T @ fam[:, 1::2], like.T @ (fam[:, 0::2] + fam[:, 1::2])
    prior = fam[:, 1::2].sum(0) / (fam[:, 0::2] + fam[:, 1::2]).sum(0)
    return np.where(den > 0, num / np.where(den > 0, den, 1), prior)                           # a context it calls impossible: ignore it


def accuracy(train, test, n):
    """Share of hidden outcomes guessed right on new tables from test, after n context rows (ties count one half)."""
    cnt, coef = contexts(n)
    q = answers(train, cnt)
    say = np.where(q > .5 + 1e-9, 1.0, np.where(q < .5 - 1e-9, 0.0, .5))
    like = np.prod(test[:, None, :] ** cnt[None], axis=2) * coef / len(test)                   # P(SCM, context)
    return float(np.sum((like.T @ test[:, 1::2]) * say + (like.T @ test[:, 0::2]) * (1 - say)))


C.close(f"{TAG[5]}] the contexts' probabilities add up to 1 (8 rows)",
        float(np.sum(np.prod(ALL45[:, None, :] ** contexts(8)[0][None], axis=2) * contexts(8)[1]) / 45), 1, 1e-9)
grid = lambda key: [float(v) for v in re.search(key + r': \{b:.*?v: \[([\d., ]+)\]', BODY[5], flags=re.S).group(1).split(",")]
shown = {"all": grid("all"), "none": grid("none"),
         "one": [float(re.search(r"one: \{b:.*?d3\.range\(9\)\.map\(\(\) => ([\d.]+)\)", BODY[5], flags=re.S).group(1))] * 9}
exact = {k: [100 * accuracy(fam, ALL45, n) for n in range(9)] for k, fam in (("all", ALL45), ("one", ONE), ("none", COIN_Y))}
for k, name in (("all", "New SCM each time"), ("one", "One SCM only"), ("none", "Y is a coin")):
    for n in range(9):
        C.close(f"{TAG[5]}] {name}, {n} context rows (%)", exact[k][n], shown[k][n], .05 + 1e-9)
ceiling = 100 * float(np.mean(np.sum(np.maximum(ALL45[:, 0::2], ALL45[:, 1::2]), axis=1)))
C.close(f"{TAG[5]}] knowing each table's equations (%)", ceiling, 78.3, .05)
C.close(f"{TAG[5]} · notes] the one-SCM network on its own SCM (%)", 100 * accuracy(ONE, ONE, 4), 80, 1e-6)
C.true(f"{TAG[5]}] only the one-SCM network gains nothing from more context rows",
       max(exact["one"]) - min(exact["one"]) < 1e-9 and exact["all"][8] - exact["all"][0] > 14 and exact["none"][8] - exact["none"][0] > 19)
C.true(f"{TAG[5]}] each extra row helps the network trained on all 45", bool(np.all(np.diff(exact["all"]) > 0)))
C.true(f"{TAG[5]}] readouts: 63% to 78%, 53% throughout, 69% with 8 rows",
       [round(exact["all"][0]), round(exact["all"][8]), round(exact["one"][0]), round(exact["none"][8])] == [63, 78, 53, 69])
C.true(f"{TAG[5]} · notes] with 0, 2, 4 and 8 rows: 63, 73, 76, 78 and 50, 63, 67, 69",
       [[round(exact[k][n]) for n in (0, 2, 4, 8)] for k in ("all", "none")] == [[63, 73, 76, 78], [50, 63, 67, 69]])
for n in (1, 2, 5, 8):                                      # “it repeats whichever outcome is more common in the context”
    cnt, _ = contexts(n)
    lead = np.sign(cnt[:, 1::2].sum(1) - cnt[:, 0::2].sum(1))
    C.true(f"{TAG[5]}] Y is a coin, {n} rows: the best answer is always the commoner outcome",
           bool(np.all(np.sign(np.round(answers(COIN_Y, cnt) - .5, 9)) == lead[:, None])))
mine = np.zeros((1, 8), int)
for r in CTX:
    mine[0, CELLS.index(r)] += 1
q = answers(ALL45, mine)[0]
C.close(f"{TAG[5]}] after the students' two context rows, P(Y = 1) in row 3", q[2 * QRY[0][0] + QRY[0][1]], .28, 5e-3)
C.close(f"{TAG[5]}] after the students' two context rows, P(Y = 1) in row 4", q[2 * QRY[1][0] + QRY[1][1]], .94, 5e-3)
FAIR = np.array([law(r, 0, 0) for r in RULES])
C.true(f"{TAG[5]} · notes] if Y were the same fair coin in every table, that network would gain nothing either",
       all(abs(accuracy(FAIR, ALL45, n) - .5) < 1e-12 for n in (0, 1, 4, 8)))
# Slide 5's four patients: grTfAnswer averages over the 15 equations for Y; the 45-SCM network must give the same answers
has(4, BODY, "const p1 = (a, b, r) => d3.mean([0, 1], E => +(a * r.T + b * r.S + E > 0));",
    "d3.cross([2, 1, 0, -1, -2], [-2, -1, 0]).map(([a, b]) => ({p: p1(a, b, {S, T}), fit: context.reduce((f, r) => f * (r.Y ? p1(a, b, r) : 1 - p1(a, b, r)), 1)}));",
    "return d3.sum(eqs, d => d.fit * d.p) / d3.sum(eqs, d => d.fit);")
pat = [(int(s), int(tt), int(yy)) for s, tt, yy in re.findall(r"\{row: [12], S: (\d), T: (\d), Y: (\d)\}", BODY[4])]
ask = [(int(s), int(tt)) for s, tt in re.findall(r"\{row: [34], S: (\d), T: (\d)\}", BODY[4])]
C.true(f"{TAG[4]}] four patients: two context rows, two query rows", (len(pat), len(ask)) == (2, 2), str(pat + ask))


def answer(context, s, tt):
    """Port of grTfAnswer."""
    p1 = lambda a, b, S, T: .5 * sum(a * T + b * S + E > 0 for E in (0, 1))
    eqs = [(math.prod(p1(a, b, S, T) if yy else 1 - p1(a, b, S, T) for S, T, yy in context), p1(a, b, s, tt)) for a in AS for b in BS]
    return sum(f * p for f, p in eqs) / sum(f for f, _ in eqs)


flips = {}
for y1, y2 in it.product((1, 0), repeat=2):
    context = [(*pat[0][:2], y1), (*pat[1][:2], y2)]
    cnt = np.zeros((1, 8), int)
    for r in context:
        cnt[0, CELLS.index(r)] += 1
    flips[y1, y2] = [f"{answer(context, *x):.2f}" for x in ask]
    for x in ask:
        C.close(f"{TAG[4]}] outcomes {y1}, {y2}: the widget's answer for S = {x[0]}, T = {x[1]} is the 45-SCM network's", answer(context, *x),
                answers(ALL45, cnt)[0][2 * x[0] + x[1]], 1e-12)
C.true(f"{TAG[4]} · notes] answers for the patients' outcomes 11, 01, 00 and 10",
       pat[0][2] == pat[1][2] == 1 and [flips[k] for k in ((1, 1), (0, 1), (0, 0), (1, 0))] == [["0.26", "0.97"], ["0.04", "0.81"], ["0.16", "0.09"], ["0.50", "0.50"]], str(flips))
C.true(f"{TAG[4]}] every flip moves both answers, so “the answers move” is always true",
       all(flips[k][i] != flips[m][i] for k, m in (((1, 1), (0, 1)), ((0, 1), (0, 0)), ((0, 0), (1, 0)), ((1, 0), (1, 1))) for i in (0, 1)))
C.true(f"{TAG[4]} · notes] treated severe recovers, treated mild does not: possible only if a = b = 0",
       [(a, b) for a in AS for b in BS if a + b + 1 > 0 and a <= 0] == [(0, 0)])
C.true(f"{TAG[4]} · notes] both context patients fail: treatment harms is the likely story",
       (lambda fail: sum(f for a, f in fail if a < 0) / sum(f for _, f in fail))(
           [(a, math.prod(.5 * sum(a * T + b * S + E <= 0 for E in (0, 1)) for S, T, _ in pat)) for a in AS for b in BS]) > .8)
has(4, NOTES, "patients 3 and 4 get probabilities, 0.26 and 0.97", "the answers fall to 0.04 and 0.81", "they become 0.16 and 0.09", "both become 0.50",
    "large stone with surgery B and small stone with surgery A, are 69 % and 93 %")
C.close(f"{TAG[5]}] the widget's formula gives slide 6's row 3 too", answer(CTX, *QRY[0][:2]), .28, 5e-3)
C.close(f"{TAG[5]}] the widget's formula gives slide 6's row 4 too", answer(CTX, *QRY[1][:2]), .94, 5e-3)
C.true(f"{TAG[5]}] “experience broke the tie”: both answers lean to the truth", q[2] < .5 < q[1])
C.true(f"{TAG[5]} · notes] severity never helps recovery in the 45 SCMs", max(BS) == 0)
C.true(f"{TAG[5]} · notes] E is a fair coin that nobody can predict: the best score is below 100", ceiling < 100)
# Independent check: simulate tables from the raw equations; score the same three networks row by row
rng = np.random.default_rng(19)
N, n = 200_000, 4
r_, a_, b_ = rng.integers(3, size=N), np.array(AS)[rng.integers(5, size=N)], np.array(BS)[rng.integers(3, size=N)]
S = rng.random((N, n + 1)) < .5
U = rng.random((N, n + 1)) < np.where(r_ == 1, .5, .2)[:, None]
E = rng.random((N, n + 1)) < .5
T = np.where(r_[:, None] == 0, S ^ U, np.where(r_[:, None] == 1, U, ~(S ^ U)))
Y = a_[:, None] * T + b_[:, None] * S + E > 0
cell = 4 * S + 2 * T + 1 * Y
for k, name, fam in (("all", "New SCM each time", ALL45), ("one", "One SCM only", ONE), ("none", "Y is a coin", COIN_Y)):
    fit = np.prod(fam[:, cell[:, :n]], axis=2)                                                 # SCM x table
    x = cell[:, n] // 2
    num, den = np.sum(fit * fam[:, 2 * x + 1], 0), np.sum(fit * (fam[:, 2 * x] + fam[:, 2 * x + 1]), 0)
    base = np.sum(fam[:, 2 * x + 1], 0) / np.sum(fam[:, 2 * x] + fam[:, 2 * x + 1], 0)
    p = np.where(den > 0, num / np.where(den > 0, den, 1), base)
    got = np.where(abs(p - .5) < 1e-9, .5, (p > .5) == Y[:, n])
    C.close(f"{TAG[5]}] {name}, 4 rows: 200,000 simulated tables (%)", 100 * float(got.mean()), exact[k][4], .45)
has(5, BODY, "0.28 in row 3 and 0.94 in row 4", "63% with no context, 78% with 8 rows", "Right 53% of the time", "69% with 8 rows",
    "one on tables where $Y$ is a coin with a new bias each time", "calculated, for the best possible networks",
    "It learned how columns *go together*, not your table's causal graph.")
has(5, NOTES, "63 %, 73 %, 76 %, 78 %", "53 % throughout", "50 %, 63 %, 67 %, 69 %", "would score 78.3 %", "On its own SCM it does very well, 80 %",
    "0.28 for row 3 and 0.94 for row 4")

# ---------------------------------------------------------------------------
# 8 · do(T = 1) on row three
# ---------------------------------------------------------------------------
three = DRAWS[2]
C.true(f"{TAG[6]}] row three as it happened: 100, Y(0) = 0", ROWS[2] == (1, 0, 0) and run(*three, doT=0)[2] == 0)
C.true(f"{TAG[6]}] do(T = 1), same S and E: 2 - 1 + 1 = 2, so 111, Y(1) = 1", run(*three, doT=1) == (1, 2, 1))
C.true(f"{TAG[6]}] the friend's premise and conclusion hold: both rows with T = 1 recovered, and so does row three after do(T = 1)",
       all(r[2] == 1 for r in ROWS if r[1] == 1) and run(*three, doT=1)[2] == 1)
C.true(f"{TAG[6]}] of the two patients with T = 1, row 4 is mild (S = 0) and row 2 is severe like row three", [r[0] for r in ROWS if r[1] == 1] == [1, 0])
has(6, BODY, 'off = m === "cond" && r.T !== 1;', "Intervening rewrites a row and drops none.", "row 4 is mild")
has(6, BODY, "const D = grTfRun(1, 1, 1, 1);", "**Right conclusion, wrong reason.**", r"$Y := \mathbf{1}[2 - 1 + 1 > 0] = 1$", "100 becomes **111**",
    "$Y(0) = 0$, $Y(1) = 1$", "counterfactual (rung 3)", "**adjustment**", "surgery A gets 78.0 %, not 83.3 %", r"P(Y{=}1 \mid \operatorname{do}(t)) = \textstyle\sum_s P(Y{=}1 \mid t, s)\,P(s)")
C.true(f"{TAG[6]}] conditioning on T = 1 keeps rows 2 and 4 and drops row three", [i + 1 for i, r in enumerate(ROWS) if r[1] == 1] == [2, 4])
C.true(f"{TAG[6]} · notes] U no longer matters after do(T = 1), and in this row neither does E",
       {run(1, u, e, doT=1)[2] for u in (0, 1) for e in (0, 1)} == {1})
W = bits("xor")


def see(t, s=None):
    k = [(run(S, U, E)[2], w) for S, U, E, w in W if run(S, U, E)[0] == t and s in (None, S)]
    return sum(yy * w for yy, w in k) / sum(w for _, w in k)


do = lambda t: sum(run(S, U, E, doT=t)[2] * w for S, U, E, w in W)
adjust = lambda t: .5 * see(t, 0) + .5 * see(t, 1)
C.close(f"{TAG[6]} · notes] seeing T = 1", see(1), 1, 1e-12)
C.close(f"{TAG[6]} · notes] doing T = 1", do(1), 1, 1e-12)
C.close(f"{TAG[6]} · notes] seeing T = 0", see(0), .40, 1e-12)
C.close(f"{TAG[6]} · notes] doing T = 0", do(0), .25, 1e-12)
C.close(f"{TAG[6]} · notes] seeing says (points)", 100 * (see(1) - see(0)), 60, 1e-9)
C.close(f"{TAG[6]} · notes] doing says (points)", 100 * (do(1) - do(0)), 75, 1e-9)
for t in (0, 1):
    C.close(f"{TAG[6]}] the backdoor formula over S equals do(T = {t})", adjust(t), do(t), 1e-12)
C.true(f"{TAG[6]} · notes] the untreated: half of the mild recover, none of the severe; most are mild",
       (see(0, 0), see(0, 1)) == (.5, 0) and sum(w for S, U, E, w in W if S == 0 and run(S, U, E)[0] == 0) / .5 == .8)
seeA = 100 * (81 + 192) / (87 + 263)
doA = 100 * sum(STONES[s, 1][0] / STONES[s, 1][1] * (STONES[s, 0][1] + STONES[s, 1][1]) for s in (0, 1)) / 700
C.close(f"{TAG[6]} · notes] kidney stones, seeing surgery A (%)", seeA, 78.0, .05)
C.close(f"{TAG[6]} · notes] kidney stones, doing surgery A (%)", doA, 83.3, .05)
has(6, NOTES, "78.0 % (seeing) instead of 83.3 % (doing)", "P(Y = 1 | T = 0) = 0.40 but P(Y = 1 | do(T = 0)) = 0.25", "seeing says treatment adds 60 points and doing says 75")

# ---------------------------------------------------------------------------
# 9 · Published numbers, as read in the sources
# ---------------------------------------------------------------------------
# Causilo 1.5 (arXiv:2612.08668): "Pretrained entirely on synthetic tables"; §2, about 82 million tables for each model; classifier
# about 275 million weights; Eq. (1), mean cross-entropy over the query rows; §4, "without updating its pretrained weights".
has(2, BODY, "275 million in Causilo 1.5's classifier")
has(3, NOTES, "Eq. (1) of the Causilo 1.5 report", "about 275 million weights")
has(4, BODY, "Causilo 1.5 saw about 82 million tables")
has(4, NOTES, "each saw about 82 million synthetic tables", "predicts query targets from a labeled context without updating its pretrained weights",
    "h1 supplies two columns, x1 and x2; h2 supplies the target y; the root h0 supplies none")
# TabPFN, Nature 2025: "around 100 million synthetic datasets per model, each with a unique causal structure"; tables up to 10,000 rows
# and 500 columns; for larger tables and "highly non-smooth regression datasets", CatBoost, XGB or AutoGluon "are likely to outperform".
has(2, NOTES, "up to 10,000 rows and 500 columns")
has(4, NOTES, "around 100 million synthetic datasets per model", "each with a unique causal structure")
has(5, BODY, "about 100 million tables, none private [3]", "Beyond 10,000 rows, TabPFN's 2025 paper expects older methods (boosted decision trees) to win [3]")
# TabPFN 2023 (arXiv:2207.01848): §4.3, the quotation on the last slide; Appendix B.4, 0.771 (SCM prior) against 0.811 (random networks).
has(6, BODY, "We do not perform causal inference but solve the downstream prediction task directly")
has(5, NOTES, "0.771 with SCMs, 0.811 without")
# Mitra (arXiv:2510.21204), Table 6, 66 classification tables: cross-entropy 0.416 with SCMs alone; 0.473 to 0.523 with one of five
# tree generators alone; 0.396 for the best mixture.
C.true(f"{TAG[5]}] Mitra's losses on the slide are the notes' losses, rounded",
       [f"{v:.2f}" for v in (.416, .473, .523, .396)] == ["0.42", "0.47", "0.52", "0.40"])
has(5, BODY, "one design, 66 real tables: loss 0.42 if trained on SCM tables, 0.47 to 0.52 on tables written by random if–then rules (decision trees) [1]",
    "SCMs and trees mixed: loss 0.40 [1]")
has(5, NOTES, "Mean cross-entropy was 0.416 after SCM tables and between 0.473 and 0.523", "reached 0.396")
# TabICLv2 (arXiv:2602.11139), §7: "The prior yields the largest effect"; §8: "datasets with millions of samples remain challenging".
has(5, NOTES, "the prior yields the largest effect", "its authors still call millions of rows challenging")
# TabArena (arXiv:2506.16791): foundation models lead on small datasets; boosted trees are "still strong contenders".
has(5, NOTES, "boosted trees remain strong contenders overall", "that is the developers' own result")

C.done()
