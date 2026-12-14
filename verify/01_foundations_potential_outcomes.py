#!/usr/bin/env python3
"""Regression suite for index.en.qmd, part 1: title slides, Foundations, Potential Outcomes.

Re-derives every number quoted on these slides, in their readouts and speaker notes, and re-runs the
seeded {ojs} simulations with faithful ports (deckjs.mulberry32/randn give the browser's random stream
bit for bit). Where possible each deck number is also checked against an independent truth: exact
enumeration, a closed form, or a large numpy Monte Carlo.

Run:  cd verify && python3 01_foundations_potential_outcomes.py      (Python 3.9, numpy, scipy; ~15 s)

Every check is labelled with its slide title. "deck says" is the value printed on the slide; if a deck
value were wrong, the check would be written against the correct value and marked "DECK WRONG" in a
comment. As of this review no number in this part is wrong; text-only findings (wording, missing
conditions) are noted in comments next to the related checks and cannot be tested numerically.
"""
import itertools
import os
import math

import numpy as np
from scipy import stats

from deckjs import Checker, expit, mulberry32, randn

C = Checker("01 Foundations + Potential Outcomes (index.en.qmd, title to end of Section 2)")
DECK = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "index.en.qmd"), encoding="utf-8").read()
PP = 100.0  # proportions -> percentage points

# ---------------------------------------------------------------------------------------------
# Charig et al. (1986): successes / patients, by treatment (1 = A open, 0 = B keyhole) and size
# ---------------------------------------------------------------------------------------------
KS = {(1, "small"): (81, 87), (1, "large"): (192, 263), (0, "small"): (234, 270), (0, "large"): (55, 80)}
rate = {k: s / n for k, (s, n) in KS.items()}
n_arm = {t: KS[(t, "small")][1] + KS[(t, "large")][1] for t in (0, 1)}
s_arm = {t: KS[(t, "small")][0] + KS[(t, "large")][0] for t in (0, 1)}
n_size = {x: KS[(1, x)][1] + KS[(0, x)][1] for x in ("small", "large")}
N = 700
pS, pL = n_size["small"] / N, n_size["large"] / N
tau_x = {x: rate[(1, x)] - rate[(0, x)] for x in ("small", "large")}
std_A = pS * rate[(1, "small")] + pL * rate[(1, "large")]
std_B = pS * rate[(0, "small")] + pL * rate[(0, "large")]
ATE_ks = std_A - std_B

# --- Our running example: kidney stones / The problem as random variables --------------------
S = "Running example"
C.true(f"{S}: 700 patients, 350 per arm", sum(n_arm.values()) == 700 and n_arm[0] == n_arm[1] == 350)
C.true(f"{S}: A 273/350, B 289/350", s_arm[1] == 273 and s_arm[0] == 289)
C.close(f"{S}: A success rate 78.0 %", PP * s_arm[1] / 350, 78.0, 0.05)
C.close(f"{S}: B success rate 82.6 %", PP * s_arm[0] / 350, 82.6, 0.05)
C.close(f"{S}: 'B looks better by 4.6 percentage points'", PP * (s_arm[0] - s_arm[1]) / 350, 4.6, 0.05)
S = "Small stones, large stones"
C.true(f"{S}: 357 small, 343 large", n_size == {"small": 357, "large": 343})
S = "The problem as random variables"
C.close(f"{S}: P(X=large) = 343/700 = 49 %", PP * pL, 49.0, 0.5)
C.true(f"{S} (notes): every (X, T, Y) combination occurs in the data",
       all(0 < s < n for s, n in KS.values()))
S = "Each patient's story, as probabilities"
C.close(f"{S}: P(x) 51 % small", PP * pS, 51.0, 0.5)
C.close(f"{S}: P(T=1 | large) = 0.77", 263 / 343, 0.77, 0.005)
C.close(f"{S}: P(T=1 | small) = 0.24", 87 / 357, 0.24, 0.005)

# --- T = 1 versus do(T = 1)  /  Two worlds  /  What we actually see -------------------------
# The 8-patient table (patients 1..8). Same rows in Foundations and Section 2.
STONE8 = ["small"] * 4 + ["large"] * 4
Y1 = np.array([1, 1, 1, 1, 1, 0, 0, 1])
Y0 = np.array([1, 1, 1, 0, 0, 0, 0, 0])
T8 = np.array([0, 0, 0, 1, 1, 1, 1, 0])  # the doctors' choice
Yobs = np.where(T8 == 1, Y1, Y0)
S = "T = 1 versus do(T = 1)"
C.true(f"{S}: observed Y column = 1,1,1,1,1,0,0,0", list(Yobs) == [1, 1, 1, 1, 1, 0, 0, 0])
C.close(f"{S}: filter T=1 -> success 2/4 = 50 %", PP * Yobs[T8 == 1].mean(), 50.0, 1e-9)
C.true(f"{S}: filter keeps three large stones out of four",
       sum(1 for i in range(8) if T8[i] and STONE8[i] == "large") == 3)
C.true(f"{S} (notes): all four ? cells under do(T=1) are 1, so 6 of 8 = 75 %",
       list(Y1[T8 == 0]) == [1, 1, 1, 1] and Y1.mean() == 0.75)
S = "Two worlds for every patient"
tau8 = Y1 - Y0
C.close(f"{S}: mean Y(1) = 0.75", Y1.mean(), 0.75, 1e-12)
C.close(f"{S}: mean Y(0) = 0.375", Y0.mean(), 0.375, 1e-12)
C.close(f"{S}: ATE = 0.375", tau8.mean(), 0.375, 1e-12)
C.true(f"{S}: A rescues patients 4, 5 and 8 only", [i + 1 for i in range(8) if tau8[i] == 1] == [4, 5, 8]
       and tau8.min() == 0)
S = "What we actually see"
naive8 = Yobs[T8 == 1].mean() - Yobs[T8 == 0].mean()
C.close(f"{S}: naive A 2/4 = 50 %", Yobs[T8 == 1].mean(), 0.5, 1e-12)
C.close(f"{S}: naive B 3/4 = 75 %", Yobs[T8 == 0].mean(), 0.75, 1e-12)
C.close(f"{S}: naive difference -0.25", naive8, -0.25, 1e-12)

# --- Seeing versus doing, with all 700 patients (the 70-dot widget, fdDots) ------------------
SPEC = [  # [size, doctors' choice, dots, y1, y0] exactly as in the deck
    ("small", 1, 8, 1, 1), ("small", 1, 1, 0, 0),
    ("small", 0, 23, 1, 1), ("small", 0, 2, 1, 0), ("small", 0, 2, 0, 0),
    ("large", 1, 17, 1, 1), ("large", 1, 2, 1, 0), ("large", 1, 7, 0, 0),
    ("large", 0, 6, 1, 1), ("large", 0, 2, 0, 0)]
dots = []
for size, doc, n, y1, y0 in SPEC:
    for _ in range(n):
        dots.append({"id": len(dots), "size": size, "doc": doc, "y1": y1, "y0": y0})
rng = mulberry32(26)
for s in ("small", "large"):
    ids = [d["id"] for d in dots if d["size"] == s]
    for k in range(len(ids) - 1, 0, -1):
        j = math.floor(rng() * (k + 1))
        ids[k], ids[j] = ids[j], ids[k]
    half = math.floor(len(ids) / 2 + 0.5)  # JS Math.round
    for k, i in enumerate(ids):
        dots[i]["coin"] = 1 if k < half else 0


def fd_arm(d, m):
    return d["doc"] if m == "doc" else d["coin"] if m == "coin" else 1 if m == "do1" else 0


def fd_col(m, a):
    g = [d for d in dots if fd_arm(d, m) == a]
    y = sum(1 for d in g if (d["y1"] if a else d["y0"]))
    return y, len(g), sum(1 for d in g if d["size"] == "large")


S = "Seeing vs doing: 700 patients"
C.true(f"{S}: 70 dots, 36 small and 34 large (357 and 343 patients / 10)",
       len(dots) == 70 and sum(d["size"] == "small" for d in dots) == 36)
for (t, x), (succ, n) in KS.items():  # observed cells: table / 10, rounded (JS Math.round, so 5.5 -> 6)
    cell = [d for d in dots if d["doc"] == t and d["size"] == x]
    ys = sum(d["y1"] if t else d["y0"] for d in cell)
    C.true(f"{S}: observed dots for {'A' if t else 'B'}-{x} = round(table/10)",
           len(cell) == math.floor(n / 10 + 0.5) and ys == math.floor(succ / 10 + 0.5),
           f"{ys}/{len(cell)} dots vs {succ}/{n} patients")
for (t, x), (succ, n) in KS.items():  # what-if outcomes under the other arm
    cell = [d for d in dots if d["doc"] == 1 - t and d["size"] == x]
    whatif = sum(d["y1"] if t else d["y0"] for d in cell)
    exact = len(cell) * rate[(t, x)]
    # NIT (notes, "Rounding note"): the notes say the what-if outcomes use "the within-size success rates
    # rounded the same way". Three cells do; A's large-stone dots under B have 17, while 26 x 55/80 = 17.875
    # rounds to 18. Every cell is within one dot, which is what this check enforces.
    C.true(f"{S}: what-if {'A' if t else 'B'}-rate on {len(cell)} {x} dots within one dot of exact",
           abs(whatif - exact) < 1.0, f"{whatif} vs {exact:.3f}")
want = {("doc", 1): (27, 35, 26), ("doc", 0): (29, 35, 8), ("coin", 1): (29, 35, 17), ("coin", 0): (27, 35, 17),
        ("do1", 1): (58, 70, 34), ("do0", 0): (54, 70, 34)}
for (m, a), w in want.items():
    C.true(f"{S}: {m} column {'A' if a else 'B'} = {w[0]}/{w[1]} succeed, {w[2]} large", fd_col(m, a) == w,
           f"got {fd_col(m, a)}")
C.close(f"{S}: doctors' rule A 27/35 = 77.1 %", PP * 27 / 35, 77.1, 0.05)
C.close(f"{S}: doctors' rule B 29/35 = 82.9 %", PP * 29 / 35, 82.9, 0.05)
C.close(f"{S} (notes): A's column 26/35 large = 74 %", PP * 26 / 35, 74, 0.5)
C.close(f"{S} (notes): B's column 8/35 large = 23 %", PP * 8 / 35, 23, 0.5)
C.close(f"{S}: coin column 17/35 = 49 % large", PP * 17 / 35, 49, 0.5)
C.true(f"{S}: coin gives A to 18 of 36 small and 17 of 34 large dots",
       sum(d["coin"] for d in dots if d["size"] == "small") == 18
       and sum(d["coin"] for d in dots if d["size"] == "large") == 17)
C.true(f"{S} (notes): 35 red-ringed what-if dots under do(T=1)", sum(d["doc"] == 0 for d in dots) == 35)
C.close(f"{S} (notes): do(T=1) 58/70 = 82.9 %, exact 83.3 %", PP * std_A, 83.3, 0.05)
C.close(f"{S} (notes): do(T=0) 54/70 = 77.1 %, exact 77.9 %", PP * std_B, 77.9, 0.05)
# Independent: the spread of a blocked coin on these dots ("another flip would move each rate by a few points")
var_A = sum(h * p * (1 - p) * (Nn - h) / (Nn - 1) for h, p, Nn in ((18, 33 / 36, 36), (17, 25 / 34, 34)))
C.true(f"{S} (notes): another coin flip moves A's rate by a few points (SD 2-6 pp)",
       2 < PP * math.sqrt(var_A) / 35 < 6, f"SD {PP * math.sqrt(var_A) / 35:.1f} pp")

# --- Simpson's paradox: the full table --------------------------------------------------------
S = "Simpson's paradox"
for (t, x), v in {(1, "small"): 93.1, (1, "large"): 73.0, (0, "small"): 86.7, (0, "large"): 68.75}.items():
    C.close(f"{S}: {'A' if t else 'B'} {x} {v} %", PP * rate[(t, x)], v, 0.05 if v != 68.75 else 1e-9)
C.close(f"{S}: A - B small +6.4 pp", PP * tau_x["small"], 6.4, 0.05)
C.close(f"{S}: A - B large +4.3 pp", PP * tau_x["large"], 4.3, 0.05)
C.close(f"{S}: A - B all -4.6 pp", PP * (s_arm[1] - s_arm[0]) / 350, -4.6, 0.05)
C.close(f"{S}: large stones overall ~70 % success", PP * (192 + 55) / 343, 70, 3)
C.close(f"{S}: small stones overall ~90 % success", PP * (81 + 234) / 357, 90, 3)
C.close(f"{S}: P(X=large | T=1) = 0.75", 263 / 350, 0.75, 0.005)
C.close(f"{S}: P(X=large | T=0) = 0.23", 80 / 350, 0.23, 0.005)


# --- Simpson's paradox, live  /  Simpson as two lines ----------------------------------------
def line(t, w):
    return rate[(t, "small")] + w * (rate[(t, "large")] - rate[(t, "small")])


S = "Simpson's paradox, live"
C.close(f"{S}: both sliders 0.49 -> A 83.3 %", PP * line(1, 0.49), 83.3, 0.05)
C.close(f"{S}: both sliders 0.49 -> B 77.9 %", PP * line(0, 0.49), 77.9, 0.05)
C.true(f"{S}: A's share at 0.23 -> paradox gone", line(1, 0.23) > line(0, 80 / 350))
grid = np.linspace(0, 1, 1001)
ok = all(not (line(1, a) < line(0, b)) or a > b for a in grid[::10] for b in grid[::10])
C.true(f"{S}: readout 'Paradox ... because A got more of the hard cases' true whenever shown", ok)
S = "Simpson: two lines"
C.close(f"{S}: A(w) intercept 0.931", line(1, 0), 0.931, 0.0005)
C.close(f"{S}: A(w) slope -0.201", line(1, 1) - line(1, 0), -0.201, 0.0005)
C.close(f"{S}: B(w) intercept 0.867", line(0, 0), 0.867, 0.0005)
C.close(f"{S}: B(w) slope -0.179", line(0, 1) - line(0, 0), -0.179, 0.0005)
C.true(f"{S}: A's line above B's at every w ('never behind')", all(line(1, w) > line(0, w) for w in grid))
C.close(f"{S}: gap 6.4 pp at w=0", PP * (line(1, 0) - line(0, 0)), 6.4, 0.05)
C.close(f"{S}: gap 4.3 pp at w=1", PP * (line(1, 1) - line(0, 1)), 4.3, 0.05)
C.close(f"{S} (notes): A at its own mix 263/350 -> 78.0 %", PP * line(1, 263 / 350), 78.0, 0.05)
C.close(f"{S} (notes): B at its own mix 80/350 -> 82.6 %", PP * line(0, 80 / 350), 82.6, 0.05)
# NIT: the slide asks "Where exactly do they cross?" and the notes never say. A's dot meets B's
# (B at its real mix, 82.6 %) at w_A = 0.524.
w_cross = (line(1, 0) - line(0, 80 / 350)) / (line(1, 0) - line(1, 1))
C.close(f"{S}: A's dot passes B's at w_A = 0.52 (answer for the notes)", w_cross, 0.524, 0.001)

# --- Comparing like with like: standardization -----------------------------------------------
S = "Standardization"
C.close(f"{S}: A 83.3 %", PP * std_A, 83.3, 0.05)
C.close(f"{S}: B 77.9 %", PP * std_B, 77.9, 0.05)
C.close(f"{S}: A - B = +5.4 pp (code comment 0.054)", PP * ATE_ks, 5.4, 0.05)
seeA = (87 / 350) * rate[(1, "small")] + (263 / 350) * rate[(1, "large")]
C.close(f"{S}: seeing = sum_x P(x|T=1) P(Y=1|T=1,x) = 78.0 %", PP * seeA, 78.0, 0.05)
C.close(f"{S}: seeing formula reproduces 273/350 exactly", seeA, 273 / 350, 1e-12)
C.close(f"{S}: weights 0.25/0.75 in the seeing line", 87 / 350, 0.25, 0.005)

# --- Who decides T? / Who decides T: live (the dial) -----------------------------------------
S = "Who decides T? (notes)"
C.close(f"{S}: e(large) = 263/343 = 0.77", 263 / 343, 0.77, 0.005)
C.close(f"{S}: e(small) = 87/357 = 0.24", 87 / 357, 0.24, 0.005)


def wd(s):
    clip = lambda v: min(0.995, max(0.005, v))
    eS, eL = clip(0.5 + s * (87 / 357 - 0.5)), clip(0.5 + s * (263 / 343 - 0.5))
    lgA = pL * eL / (pL * eL + pS * eS)
    lgB = pL * (1 - eL) / (pL * (1 - eL) + pS * (1 - eS))
    sA = (1 - lgA) * rate[(1, "small")] + lgA * rate[(1, "large")]
    sB = (1 - lgB) * rate[(0, "small")] + lgB * rate[(0, "large")]
    return dict(eS=eS, eL=eL, lgA=lgA, lgB=lgB, see=sA - sB, do=std_A - std_B)


S = "Who decides T: live"
steps = [round(0.05 * i, 2) for i in range(37)]
C.true(f"{S}: 'Doing ... (never moves)' = +5.4 at every slider value",
       all(abs(PP * wd(s)["do"] - 5.37) < 0.01 for s in steps))
C.close(f"{S}: at 0 (coin) seeing = doing", PP * wd(0)["see"], PP * wd(0)["do"], 1e-9)
C.close(f"{S}: at 1 (real study) seeing -4.6 pp", PP * wd(1)["see"], -4.6, 0.05)
C.close(f"{S}: at 1 large among A 75 %", PP * wd(1)["lgA"], 75, 0.5)
C.close(f"{S}: at 1 large among B 23 %", PP * wd(1)["lgB"], 23, 0.5)
see = [wd(s)["see"] for s in steps]
C.true(f"{S}: 'the more stone size steers the choice, the further seeing drifts' (monotone)",
       all(b < a for a, b in zip(see, see[1:])))
C.close(f"{S} (notes): at 1.8, e(small) ~ 0.04", wd(1.8)["eS"], 0.04, 0.005)
C.close(f"{S} (notes): at 1.8, e(large) ~ 0.98", wd(1.8)["eL"], 0.98, 0.005)
# NIT: the positivity warning ("Almost no large stone got B and almost no small stone got A") shows from
# 1.6, where 7 % of large stones still get B (25 of 343) and 9 % of small stones get A (32 of 357).
C.true(f"{S}: at 1.8 only ~7 large-stone patients would get B ('a handful')", 343 * (1 - wd(1.8)["eL"]) < 8)

# --- Berkeley admissions, 1973 (UCBAdmissions, R's built-in data) -----------------------------
S = "Berkeley admissions"
UCB = {  # dept: (men applied, men admitted, women applied, women admitted)
    "D1": (825, 512, 108, 89), "D2": (560, 353, 25, 17), "D3": (325, 120, 593, 202),
    "D4": (417, 138, 375, 131), "D5": (191, 53, 393, 94), "D6": (373, 22, 341, 24)}
deck_rates = {"D1": (62.1, 82.4), "D2": (63.0, 68.0), "D3": (36.9, 34.1), "D4": (33.1, 34.9),
              "D5": (27.7, 23.9), "D6": (5.9, 7.0)}
for d, (ma, mad, fa, fad) in UCB.items():
    C.true(f"{S}: {d} rates {deck_rates[d]}", abs(PP * mad / ma - deck_rates[d][0]) < 0.05
           and abs(PP * fad / fa - deck_rates[d][1]) < 0.05)
mA = sum(v[0] for v in UCB.values()); fA = sum(v[2] for v in UCB.values())
C.true(f"{S}: 2691 men, 1835 women applied", (mA, fA) == (2691, 1835))
C.close(f"{S}: men 44.5 % overall", PP * sum(v[1] for v in UCB.values()) / mA, 44.5, 0.05)
C.close(f"{S}: women 30.4 % overall", PP * sum(v[3] for v in UCB.values()) / fA, 30.4, 0.05)
C.true(f"{S}: women as well or better in 4 of 6",
       sum(v[3] / v[2] >= v[1] / v[0] for v in UCB.values()) == 4)
C.true(f"{S}: the other two gaps under 4 points", all(PP * (v[1] / v[0] - v[3] / v[2]) < 4
                                                       for v in UCB.values() if v[3] / v[2] < v[1] / v[0]))
late = ("D3", "D4", "D5", "D6")
C.close(f"{S}: 93 % of women's applications to D3-D6 (1702/1835)", PP * sum(UCB[d][2] for d in late) / fA, 93, 0.5)
C.close(f"{S}: 49 % of men's (1306/2691)", PP * sum(UCB[d][0] for d in late) / mA, 49, 0.5)
C.true(f"{S} (notes): D1+D2: 133 women vs 1,385 men", (108 + 25, 825 + 560) == (133, 1385))
C.close(f"{S}: D1 admits about 2 in 3", (512 + 89) / 933, 2 / 3, 0.03)
C.close(f"{S}: D2 admits about 2 in 3", (353 + 17) / 585, 2 / 3, 0.04)
C.close(f"{S}: D6 admits about 1 in 16", 714 / 46, 16, 0.6)
tot = {d: v[0] + v[2] for d, v in UCB.items()}
wts = {d: tot[d] / sum(tot.values()) for d in UCB}
for d, w in zip(UCB, (20.6, 12.9, 20.3, 17.5, 12.9, 15.8)):
    C.close(f"{S} (notes): {d} weight {w} %", PP * wts[d], w, 0.05)
C.close(f"{S}: standardized men 38.7 %", PP * sum(wts[d] * UCB[d][1] / UCB[d][0] for d in UCB), 38.7, 0.05)
C.close(f"{S}: standardized women 43.0 %", PP * sum(wts[d] * UCB[d][3] / UCB[d][2] for d in UCB), 43.0, 0.05)

# --- Real-world cases: internal arithmetic only -----------------------------------------------
S = "Case 1 · smoking"
OR = (647 * 27) / (2 * 622)
C.close(f"{S}: odds ratio (647x27)/(2x622) = 14.0", OR, 14.0, 0.05)
C.close(f"{S} (notes): 2/649 = 0.3 % non-smokers among cases", PP * 2 / 649, 0.3, 0.05)
C.close(f"{S} (notes): 27/649 = 4.2 % among controls", PP * 27 / 649, 4.2, 0.05)
# Cornfield's condition: a binary U that fully explains an observed risk ratio RR needs
# P(U|T=1)/P(U|T=0) >= RR. Brute-force check over a grid of (prevalences, U->Y risk ratio).
worst = math.inf
for p0 in np.linspace(0.001, 0.11, 60):
    for ratio in np.linspace(1.0, 1 / p0, 80):
        p1 = min(1.0, ratio * p0)
        for g in (10.0, 100.0, 1e4):  # RR_UY, U does everything
            rr = (p1 * g + 1 - p1) / (p0 * g + 1 - p0)
            if rr >= 9:
                worst = min(worst, p1 / p0)
C.true(f"{S}: Cornfield — explaining RR 9 needs U at least 9x as common in smokers", worst >= 9 - 1e-9,
       f"smallest prevalence ratio found {worst:.2f}")
S = "Case 2 · search ads"
C.close(f"{S} (notes): 68 of 210 markets ~ 30 %", PP * 68 / 210, 30, 3)
C.close(f"{S}: ROI -63 % is the midpoint of (-124, -3)", (-124 - 3) / 2, -63, 0.6)
S = "Case 6 · weight"
C.close(f"{S}: HR 0.94 = 6 % lower death rate", PP * (1 - 0.94), 6, 1e-9)
S = "Case 8 · gilts"
C.close(f"{S} (notes): £12.1 bn + £7.2 bn = £19.3 bn", 12.1 + 7.2, 19.3, 1e-9)

# --- Causal estimands (8-patient table and kidney stones) ------------------------------------
S = "Causal estimands"
ATT8, ATC8 = tau8[T8 == 1].mean(), tau8[T8 == 0].mean()
C.close(f"{S}: ATT (8 patients) 0.50", ATT8, 0.5, 1e-12)
C.close(f"{S}: ATC (8 patients) 0.25", ATC8, 0.25, 1e-12)
C.close(f"{S}: CATE small 0.25", tau8[:4].mean(), 0.25, 1e-12)
C.close(f"{S}: CATE large 0.50", tau8[4:].mean(), 0.5, 1e-12)
C.close(f"{S}: ATE = 0.5 x 0.50 + 0.5 x 0.25 = 0.375", T8.mean() * ATT8 + (1 - T8.mean()) * ATC8, 0.375, 1e-12)
C.close(f"{S} (notes): risk ratio E[Y(1)]/E[Y(0)] = 2.0", Y1.mean() / Y0.mean(), 2.0, 1e-12)
ATT_ks = (87 / 350) * tau_x["small"] + (263 / 350) * tau_x["large"]
ATC_ks = (270 / 350) * tau_x["small"] + (80 / 350) * tau_x["large"]
C.close(f"{S}: kidney ATE +5.4 pp", PP * ATE_ks, 5.4, 0.05)
C.close(f"{S}: kidney ATT +4.8 pp", PP * ATT_ks, 4.8, 0.05)
C.close(f"{S}: kidney ATC +5.9 pp", PP * ATC_ks, 5.9, 0.05)
C.close(f"{S}: kidney CATE small +6.4, large +4.3 (sum)", PP * (tau_x["small"] + tau_x["large"]), 10.7, 0.1)
C.close(f"{S}: footnote 0.25x6.4 + 0.75x4.3 = 4.8", 0.25 * 6.4 + 0.75 * 4.3, 4.8, 0.05)
C.close(f"{S}: footnote 0.77x6.4 + 0.23x4.3 = 5.9", 0.77 * 6.4 + 0.23 * 4.3, 5.9, 0.05)
C.close(f"{S}: ATE = P(T=1) ATT + P(T=0) ATC (kidney)", 0.5 * ATT_ks + 0.5 * ATC_ks, ATE_ks, 1e-12)

# --- One table, many symbols (symInfo values) ------------------------------------------------
S = "Reading the symbols"
tr = T8 == 1
sym = {"Y5": (Yobs[4], 1), "Y5(1),Y5(0)": ((Y1[4], Y0[4]), (1, 0)), "tau5": (tau8[4], 1),
       "E[Y(1)]": (Y1.mean(), 0.75), "E[Y|T=1]": (Yobs[tr].mean(), 0.5), "E[Y(1)|T=1]": (Y1[tr].mean(), 0.5),
       "E[Y(0)|T=1]": (Y0[tr].mean(), 0.0), "ATE": (tau8.mean(), 0.375), "ATT": (tau8[tr].mean(), 0.5),
       "Naive": (naive8, -0.25)}
for k, (got, w) in sym.items():
    C.true(f"{S}: {k} = {w}", np.all(np.isclose(got, w)))

# --- The naive comparison = effect + selection bias -----------------------------------------
S = "Naive = effect + selection bias"
bias8 = Y0[tr].mean() - Y0[~tr].mean()
C.close(f"{S}: selection bias 0 - 0.75 = -0.75", bias8, -0.75, 1e-12)
C.close(f"{S}: naive -0.25 = ATT 0.5 + bias -0.75", ATT8 + bias8, naive8, 1e-12)
# The identity holds for any assignment of the 8 patients (consistency only)
ok = True
for a in itertools.product((0, 1), repeat=8):
    a = np.array(a)
    if 0 < a.sum() < 8:
        yo = np.where(a == 1, Y1, Y0)
        ok &= np.isclose(yo[a == 1].mean() - yo[a == 0].mean(),
                         tau8[a == 1].mean() + Y0[a == 1].mean() - Y0[a == 0].mean())
C.true(f"{S}: identity holds for all 254 non-trivial assignments", bool(ok))


# --- Selection bias, live (seeded port, mulberry32(42), n = 20000) ----------------------------
def sel_res(k, coin):
    rng = mulberry32(42)
    s1 = s0 = n1 = n0 = y01 = y00 = att = 0.0
    for _ in range(20000):
        x = randn(rng)
        t = (1 if rng() < 0.5 else 0) if coin else (1 if k * x + randn(rng) > 0 else 0)
        y0 = x + randn(rng)
        y1 = y0 + 1
        if t:
            n1 += 1; s1 += y1; y01 += y0; att += y1 - y0
        else:
            n0 += 1; s0 += y0; y00 += y0
    return s1 / n1 - s0 / n0, att / n1, y01 / n1 - y00 / n0


def sel_bias_exact(k):  # E[H | kH+eta>0] - E[H | kH+eta<0] = 2 rho sqrt(2/pi), rho = k / sqrt(1+k^2)
    return 2 * math.sqrt(2 / math.pi) * k / math.sqrt(1 + k * k)


S = "Selection bias, live"
deck_naive = {-2: -0.4246, -1: -0.1288, 0: 1.0154, 1: 2.1368, 2: 2.4314}  # regression values (node == port)
for k in (-2, -1, 0, 1, 2):
    nv, att, b = sel_res(k, False)
    C.close(f"{S}: k={k} ATT bar = 1 exactly", att, 1.0, 1e-9)
    C.close(f"{S}: k={k} naive = ATT + bias on the bars", nv, att + b, 1e-9)
    C.close(f"{S}: k={k} naive (seeded regression value)", nv, deck_naive[k], 1e-4)
    C.close(f"{S}: k={k} bias vs closed form 2*sqrt(2/pi)*k/sqrt(1+k^2)", b, sel_bias_exact(k), 0.04)
C.true(f"{S}: k=1 bias positive, naive overstates", sel_res(1, False)[2] > 0)
C.true(f"{S}: k=-1 bias negative, naive understates", sel_res(-1, False)[2] < 0)
nv, att, b = sel_res(1, True)
C.true(f"{S}: coin -> bias vanishes (|bias| < 0.01, bar shows 0.00)", abs(b) < 0.01, f"bias {b:.4f}")
rng_k = np.round(np.arange(-2, 2.0001, 0.05), 2)
# Readout poSelMsg: without the coin each unit draws x, eta, eps in the same order whatever k is, so one
# stream gives the seeded result at every slider value (checked against sel_res at k = +-1 below).
_rng = mulberry32(42)
_xs = np.array([[randn(_rng) for _ in range(3)] for _ in range(20000)])
def sel_vec(k):
    x, eta, eps = _xs[:, 0], _xs[:, 1], _xs[:, 2]
    t = k * x + eta > 0
    y0 = x + eps
    return (y0[t] + 1).mean() - y0[~t].mean(), y0[t].mean() - y0[~t].mean()
for kk in (-1, 1):
    C.close(f"{S}: vectorized stream matches the seeded port at k={kk}", sel_vec(kk)[1], sel_res(kk, False)[2], 1e-9)
def sel_msg(k, coin):
    nv, b = sel_vec(k)
    if coin: return "coin"
    if abs(k) < 0.025: return "zero"
    if b > 0: return "over"
    return "under-harmful" if nv < -0.005 else "under"
_msgs = {k: sel_msg(k, False) for k in rng_k}
C.true(f"{S} readout: 'healthier ... overstates' exactly when k > 0, 'sicker ... understates' when k < 0",
       all((m == "over") == (k > 0.025) and m.startswith("under") == (k < -0.025) for k, m in _msgs.items()))
C.true(f"{S} readout: at k = 0 the bias is under 0.05, so 'naive ≈ effect' holds", abs(sel_vec(0.0)[1]) < 0.05)
C.true(f"{S} readout: the coin message's 'bias about 0' holds", abs(sel_res(1, True)[2]) < 0.01)
_harm = sorted(k for k, m in _msgs.items() if m == "under-harmful")
C.true(f"{S} readout: 'looks harmful' appears from about k = -0.85 down (naive < 0), not at k = -0.5",
       _harm and max(_harm) <= -0.75 and _msgs[-0.5] == "under" and _msgs[-1.0] == "under-harmful", str(_harm[-3:]))
C.true(f"{S}: slide says 'Predict first' and no longer gives the sign away",
       "**Predict first:** at $k = 1$ the healthy get treated" in DECK and "bias **positive**, the naive difference overstates" not in DECK)
C.true(f"{S}: slider starts at k = 0, so the default readout is the k = 0 message, not the answer to the prediction",
       'viewof kSel = Inputs.range([-2, 2], {value: 0,' in DECK and sel_msg(0.0, False) == "zero")
C.close(f"{S} notes: default k = 0 gives naive about 1.0", round(1 + sel_vec(0.0)[1], 1), 1.0, 1e-9)
for kk, (nv_s, b_s) in {1: ("2.14", "+1.14"), -1: ("−0.13", "−1.13")}.items():
    nv_, b_ = sel_vec(kk)
    C.true(f"{S} notes: k = {kk} gives naive {nv_s}, bias {b_s}",
           f"{nv_:.2f}".replace("-", "−") == nv_s and f"{b_:+.2f}".replace("-", "−") == b_s, f"{nv_:.3f}, {b_:+.3f}")
C.true(f"{S} notes quote those numbers",
       "k = 1, naive 2.14 (bias +1.14, overstates); k = −1, naive −0.13 (bias −1.13:" in DECK)
C.true(f"{S}: all bars inside the x-axis domain [-2, 3] over the slider range",
       all(-2 < min(1 + sel_bias_exact(k), sel_bias_exact(k)) and 1 + sel_bias_exact(k) < 3 for k in rng_k))

# --- Be the doctor, then draw names from a hat (all 70 complete randomizations) ---------------
S = "Randomization, live"
draws = []
for A in itertools.combinations(range(8), 4):
    a = np.zeros(8, int); a[list(A)] = 1
    d = Y1[a == 1].mean() - Y0[a == 0].mean()
    big = int(a[4:].sum())
    draws.append((A, d, big))
vals = np.array([d for _, d, _ in draws])
C.true(f"{S}: 70 possible draws", len(draws) == 70)
C.close(f"{S}: average over all 70 draws exactly 0.375", float(vals.mean()), 0.375, 1e-12)
C.close(f"{S} (notes): range from -0.25", float(vals.min()), -0.25, 1e-12)
C.close(f"{S} (notes): range up to 1", float(vals.max()), 1.0, 1e-12)
worst = sorted(tuple(i + 1 for i in A) for A, d, _ in draws if abs(d + 0.25) < 1e-12)
C.true(f"{S}: 3 draws reach -0.25: 4-7, 4/6/7/8, 5-8 (doctors' choice among them)",
       worst == [(4, 5, 6, 7), (4, 6, 7, 8), (5, 6, 7, 8)], str(worst))
C.true(f"{S}: readout 'A got the hard cases ... tilted against A' (>=3 large) is always true",
       all(d < 0.375 for _, d, big in draws if big >= 3))
C.true(f"{S}: readout 'A got the easy cases ... in favour of A' (<=1 large) is always true",
       all(d > 0.375 for _, d, big in draws if big <= 1))
C.true(f"{S}: histogram bins (-1.125 + 0.25k) centre on every possible value",
       all(abs((v + 1.125) / 0.25 - round((v + 1.125) / 0.25)) > 0.4 for v in vals))
# The deck's flip(): Fisher-Yates with mulberry32(2026), first 4 of the permutation get A -> uniform over 70
rng = mulberry32(2026)
counts = {}
for _ in range(7000):
    idx = list(range(8))
    for k in range(7, 0, -1):
        j = math.floor(rng() * (k + 1)); idx[k], idx[j] = idx[j], idx[k]
    key = tuple(sorted(idx[:4])); counts[key] = counts.get(key, 0) + 1
chi2 = stats.chisquare(list(counts.values())).pvalue
C.true(f"{S}: the hat draw is uniform over the 70 splits (chi-square p > 0.001)",
       len(counts) == 70 and chi2 > 0.001, f"p = {chi2:.3f}")

# --- Why randomization works ------------------------------------------------------------------
S = "Why randomization works"
# WARNING (notes): "any known assignment probability works, and it can even depend on measured covariates
# (stratified or blocked designs)". True for identification, but then the plain difference in means is NOT
# the ATE: randomize within stone size with the doctors' own probabilities (0.24 small, 0.77 large) and the
# expected plain difference is still -4.6 pp; only comparing within strata and averaging gives +5.4 pp.
plain_blocked = s_arm[1] / 350 - s_arm[0] / 350  # same P(X | T) as the doctors' rule, same within-size rates
C.close(f"{S}: covariate-dependent coin, plain difference is still -4.6 pp (not the ATE)", PP * plain_blocked, -4.6, 0.05)
C.close(f"{S}: covariate-dependent coin, within-stratum comparison averaged = +5.4 pp", PP * ATE_ks, 5.4, 0.05)
# A coin with a constant probability (any p, e.g. 0.3) keeps E[naive] = ATE: exact enumeration on the 8 patients
p_c = 0.3
e_num = e_den = 0.0
for a in itertools.product((0, 1), repeat=8):
    a = np.array(a)
    if 0 < a.sum() < 8:
        pr = p_c ** a.sum() * (1 - p_c) ** (8 - a.sum())
        e_num += pr * (Y1[a == 1].mean() - Y0[a == 0].mean()); e_den += pr
C.close(f"{S}: Bernoulli(0.3) coin, E[naive | both arms non-empty] = ATE 0.375", e_num / e_den, 0.375, 1e-12)

# --- Analyzing a randomized experiment: Neyman's estimator and variance ----------------------
S = "Analyzing a randomized experiment"
S1, S0, St = Y1.var(ddof=1), Y0.var(ddof=1), tau8.var(ddof=1)
var_true = float(vals.var())  # exact randomization variance over the 70 equally likely draws
C.close(f"{S}: exact variance = S1^2/4 + S0^2/4 - S_tau^2/8 (Neyman 1923)", var_true, S1 / 4 + S0 / 4 - St / 8, 1e-12)
vhat = []
for A, d, _ in draws:
    a = np.zeros(8, int); a[list(A)] = 1
    vhat.append(Y1[a == 1].var(ddof=1) / 4 + Y0[a == 0].var(ddof=1) / 4)
C.close(f"{S}: E[V_hat] over the draws = S1^2/n1 + S0^2/n0", float(np.mean(vhat)), S1 / 4 + S0 / 4, 1e-12)
# NIT: "conservative (a little too large)". Here the excess is S_tau^2/n = 0.033, i.e. E[V_hat] = 0.121 vs
# 0.087 (38 % in variance, 18 % in SE). It is "never too small on average", not necessarily "a little".
C.true(f"{S}: V_hat is conservative on average (0.121 >= 0.087)", np.mean(vhat) >= var_true,
       f"E[V_hat] {np.mean(vhat):.4f}, true {var_true:.4f}")
# Independent: design-based coverage of tau_hat +- 1.96 sqrt(V_hat) in a heterogeneous finite population
g = np.random.default_rng(20261213)
n, n1 = 400, 200
Xf = g.normal(size=n)
y0f = Xf + g.normal(size=n)
y1f = y0f + 1 + 0.8 * Xf + 0.5 * g.normal(size=n)  # heterogeneous effects
sate = float(np.mean(y1f - y0f))
R = 4000
Tm = np.zeros((R, n), bool)
perm = np.argsort(g.random((R, n)), axis=1)[:, :n1]
np.put_along_axis(Tm, perm, True, axis=1)
Yo = np.where(Tm, y1f, y0f)
m1 = (Yo * Tm).sum(1) / n1; m0 = (Yo * ~Tm).sum(1) / (n - n1)
v1 = ((Yo - m1[:, None]) ** 2 * Tm).sum(1) / (n1 - 1); v0 = ((Yo - m0[:, None]) ** 2 * ~Tm).sum(1) / (n - n1 - 1)
th = m1 - m0; se = np.sqrt(v1 / n1 + v0 / (n - n1))
C.close(f"{S}: Neyman estimator unbiased for the ATE of these units (MC)", float(th.mean()), sate, 4 * th.std() / math.sqrt(R))
cover = float(np.mean(np.abs(th - sate) <= 1.96 * se))
C.true(f"{S}: 95 % CI covers at least ~95 % (conservative)", cover >= 0.94, f"coverage {cover:.3f}")
C.true(f"{S}: SE_hat on average >= true SD (conservative)", se.mean() >= th.std(), f"{se.mean():.4f} vs {th.std():.4f}")

# --- Two refinements: Fisher's test and Lin's adjustment -------------------------------------
S = "Fisher's test and Lin's adjustment"
# "It is exact, even with ten patients": with all C(10,5) = 252 reassignments enumerated, the size under the
# sharp null is at most alpha. (With random reshuffles, as in the code tab, it is a Monte Carlo approximation.)
g = np.random.default_rng(7)
y10 = g.normal(size=10)  # sharp null: Y(1) = Y(0) = y10
assign = [np.isin(np.arange(10), A) for A in itertools.combinations(range(10), 5)]
stat = np.array([abs(y10[a].mean() - y10[~a].mean()) for a in assign])
pvals = np.array([(stat >= s - 1e-12).mean() for s in stat])
for alpha in (0.05, 0.10):
    C.true(f"{S}: Fisher randomization test exact with 10 patients, P(p <= {alpha}) <= {alpha}",
           (pvals <= alpha).mean() <= alpha + 1e-12, f"size {(pvals <= alpha).mean():.4f}")


def hc2(Xd, y):
    XtX_inv = np.linalg.inv(Xd.T @ Xd)
    beta = XtX_inv @ Xd.T @ y
    e = y - Xd @ beta
    h = np.einsum("ij,jk,ik->i", Xd, XtX_inv, Xd)
    meat = (Xd * (e ** 2 / (1 - h))[:, None]).T @ Xd
    return beta, np.sqrt(np.diag(XtX_inv @ meat @ XtX_inv))


est_dm, est_lin, se_lin = [], [], []
Xc = Xf - Xf.mean()
for r in range(1500):
    t = Tm[r].astype(float); y = Yo[r]
    b, s = hc2(np.column_stack([np.ones(n), t, Xc, t * Xc]), y)
    est_lin.append(b[1]); se_lin.append(s[1]); est_dm.append(th[r])
est_lin, se_lin, est_dm = map(np.array, (est_lin, se_lin, est_dm))
C.close(f"{S}: Lin's coefficient on T targets the ATE (MC mean)", float(est_lin.mean()), sate,
        4 * est_lin.std() / math.sqrt(len(est_lin)) + 0.01)
C.true(f"{S}: Lin more precise than difference in means", est_lin.std() < est_dm.std(),
       f"SD {est_lin.std():.4f} vs {est_dm.std():.4f}")
C.true(f"{S}: HC2 SE not too small on average", se_lin.mean() >= 0.95 * est_lin.std(),
       f"{se_lin.mean():.4f} vs {est_lin.std():.4f}")

# --- What ignorability buys (the 8-patient check) --------------------------------------------
S = "Ignorability: a check"
sm, lg = np.arange(8) < 4, np.arange(8) >= 4
C.close(f"{S}: small-stone bias 0 - 1 = -1", Y0[sm & tr].mean() - Y0[sm & ~tr].mean(), -1, 1e-12)
C.close(f"{S}: within-small naive 1 - 1 = 0", Yobs[sm & tr].mean() - Yobs[sm & ~tr].mean(), 0, 1e-12)
C.close(f"{S}: within-large naive 1/3 - 0", Yobs[lg & tr].mean() - Yobs[lg & ~tr].mean(), 1 / 3, 1e-12)
std8 = 0.5 * 0 + 0.5 * (1 / 3)
C.close(f"{S}: standardizing gives 0.17", std8, 0.17, 0.005)
C.true(f"{S}: ... not the ATE 0.375", abs(std8 - tau8.mean()) > 0.2)
C.close(f"{S}: large stones pass the Y(0) check (0 vs 0)", Y0[lg & tr].mean() - Y0[lg & ~tr].mean(), 0, 1e-12)
C.true(f"{S}: ... but fail for Y(1) (1/3 vs 1)",
       np.isclose(Y1[lg & tr].mean(), 1 / 3) and Y1[lg & ~tr].mean() == 1)
C.close(f"{S} (notes): large: naive 1/3 = effect on A's patients 5-7", tau8[lg & tr].mean(), 1 / 3, 1e-12)
C.close(f"{S} (notes): small: naive 0 = effect on patient 4 (1) + bias (-1)", tau8[sm & tr].mean() - 1, 0, 1e-12)
C.true(f"{S}: example bullets now check both halves (small Y(0), large Y(1)) on the slide",
       "**Small stones, $Y(0)$:**" in DECK and "**Large stones, $Y(1)$:** A's patients 5–7 average $\\tfrac13$; B's patient 8 has 1." in DECK)
C.true(f"{S}: table puts Y(1) before Y(0), like every other 8-patient table",
       "| Patient | Stone | Got | $Y_i(1)$ | $Y_i(0)$ |" in DECK and "| Patient | Stone | Got | $Y_i(0)$ | $Y_i(1)$ |" not in DECK)
_rows = [(1, 1), (1, 1), (1, 1), (1, 0), (1, 0), (0, 0), (0, 0), (1, 0)]
C.true(f"{S}: table rows match the 8-patient Y(1), Y(0)", _rows == list(zip(Y1.tolist(), Y0.tolist())))

# --- Positivity / Identification ------------------------------------------------------------
S = "Positivity"
C.close(f"{S}: e(small) = 87/357 = 0.244", 87 / 357, 0.244, 0.0005)
C.close(f"{S}: e(large) = 263/343 = 0.767", 263 / 343, 0.767, 0.0005)
S = "Identification (Theorem 5)"
C.close(f"{S}: E_X[ E[Y|T=1,X] - E[Y|T=0,X] ] = +5.4 pp", PP * (pS * tau_x["small"] + pL * tau_x["large"]), 5.4, 0.05)
C.close(f"{S}: example 0.51x6.4 + 0.49x4.3 = 5.4", 0.51 * 6.4 + 0.49 * 4.3, 5.4, 0.05)
# Independent: build a population where ignorability given X holds by construction and check the theorem
g = np.random.default_rng(11)
M = 2_000_000
x = g.random(M) < pL
u = g.random(M)  # unrecorded noise independent of T given X
p1 = np.where(x, rate[(1, "large")], rate[(1, "small")]); p0 = np.where(x, rate[(0, "large")], rate[(0, "small")])
yy1, yy0 = u < p1, u < p0  # coupled potential outcomes
t = g.random(M) < np.where(x, 263 / 343, 87 / 357)
yo = np.where(t, yy1, yy0)
rhs = sum(np.mean(x == v) * (yo[t & (x == v)].mean() - yo[~t & (x == v)].mean()) for v in (False, True))
C.close(f"{S}: holds in a simulated population (MC, n = 2e6)", rhs, float(np.mean(yy1) - np.mean(yy0)), 0.003)

# --- Break ignorability, then positivity (poIgModel / poIgSample ports) ----------------------
FAIL = [[1 - 234 / 270, 1 - 55 / 80], [1 - 81 / 87, 1 - 192 / 263]]  # [t][x], x: 0 small, 1 large


def po_model(gamma, eL):
    pX, k = [357 / 700, 343 / 700], 0.6
    y = lambda t, x, u: 1 - FAIL[t][x] * ((1 + k) if u else (1 - k))
    eX = [87 / 357, eL]
    c = []
    for p in eX:
        lo, hi = -30.0, 30.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if 0.5 * (expit(mid + gamma) + expit(mid - gamma)) < p:
                lo = mid
            else:
                hi = mid
        c.append(lo)
    e = lambda x, u: 1.0 if eX[x] >= 0.9999 else expit(c[x] + (-gamma if u else gamma))
    cell = {}
    for x in (0, 1):
        for t in (0, 1):
            w = s0 = s1 = 0.0
            for u in (0, 1):
                pu = 0.5 * (e(x, u) if t else 1 - e(x, u)); w += pu; s0 += pu * y(0, x, u); s1 += pu * y(1, x, u)
            cell[(t, x)] = dict(w=w * pX[x], y0=s0 / w if w else math.nan, y1=s1 / w if w else math.nan)
    ate = sum(pX[x] * (y(1, x, 0) + y(1, x, 1) - y(0, x, 0) - y(0, x, 1)) / 2 for x in (0, 1))

    def m(t):
        w = s = 0.0
        for x in (0, 1):
            q = cell[(t, x)]
            if q["w"] > 0:
                w += q["w"]; s += q["w"] * (q["y1"] if t else q["y0"])
        return s / w

    std = pX[0] * (cell[(1, 0)]["y1"] - cell[(0, 0)]["y0"]) + pX[1] * (cell[(1, 1)]["y1"] - cell[(0, 1)]["y0"])
    bias = [cell[(1, x)]["y0"] - cell[(0, x)]["y0"] for x in (0, 1)]
    return dict(pX=pX, y=y, e=e, eX=eX, cell=cell, ate=ate, naive=m(1) - m(0), std=std, bias=bias)


def po_sample(mod, seed, n=700):
    rng = mulberry32(seed)
    Nc = [[0, 0], [0, 0]]; Sc = [[0, 0], [0, 0]]; nL = 0
    for _ in range(n):
        x = 1 if rng() < mod["pX"][1] else 0
        u = 1 if rng() < 0.5 else 0
        t = 1 if rng() < mod["e"](x, u) else 0
        Nc[t][x] += 1; Sc[t][x] += 1 if rng() < mod["y"](t, x, u) else 0; nL += x
    pl = nL / n
    if not all(v > 0 for r in Nc for v in r):
        return Nc, None
    return Nc, (1 - pl) * (Sc[1][0] / Nc[1][0] - Sc[0][0] / Nc[0][0]) + pl * (Sc[1][1] / Nc[1][1] - Sc[0][1] / Nc[0][1])


eL_of = lambda r: 263 / 343 + r * (1 - 263 / 343)
S = "Ignorability & positivity: live"
base = po_model(0, eL_of(0))
C.true(f"{S}: model failure risks average over U to the real ones (1.6 and 0.4 average to 1)",
       all(abs((base["y"](t, x, 0) + base["y"](t, x, 1)) / 2 - (1 - FAIL[t][x])) < 1e-12 for t in (0, 1) for x in (0, 1)))
C.true(f"{S}: no success probability outside [0, 1]",
       all(0 <= base["y"](t, x, u) <= 1 for t in (0, 1) for x in (0, 1) for u in (0, 1)))
C.close(f"{S}: start: naive -4.6 pp", PP * base["naive"], -4.57, 0.01)
C.close(f"{S}: start: standardized = true ATE +5.4", PP * base["std"], PP * base["ate"], 1e-9)
C.true(f"{S}: start: red bias bars at 0", max(abs(b) for b in base["bias"]) < 1e-12)
gam = [round(0.05 * i, 2) for i in range(51)]
mods = [po_model(gm, eL_of(0)) for gm in gam]
C.true(f"{S} (notes): true ATE is always +5.4 pp", all(abs(PP * md["ate"] - 5.367) < 0.001 for md in mods))
C.true(f"{S}: e(x) averaged over U stays eX for every frailty setting",
       all(abs(0.5 * (md["e"](x, 0) + md["e"](x, 1)) - md["eX"][x]) < 1e-9 for md in mods for x in (0, 1)))
C.true(f"{S}: raising frailty: standardized bar drifts up from green, monotonically",
       all(b["std"] > a["std"] for a, b in zip(mods, mods[1:])))
C.true(f"{S}: raising frailty: red bias bars grow (positive: A gets the robust)",
       all(b["bias"][x] > a["bias"][x] > -1e-12 for a, b in zip(mods, mods[1:]) for x in (0, 1)))
C.close(f"{S}: frailty 1.5 standardized (seeded regression value, node)", PP * po_model(1.5, eL_of(0))["std"], 18.0447, 1e-3)
rules = [round(0.01 * i, 2) for i in range(101)]
allm = [po_model(gm, eL_of(r)) for gm in gam[::5] for r in rules[::5]]
C.true(f"{S}: all bars inside the plot domains ([-12, 26] and [-2, 26] pp)",
       all(-12 < PP * v < 26 for md in allm for v in (md["naive"], md["std"], md["ate"]) if not math.isnan(v))
       and all(-2 < PP * b < 26 for md in allm for b in md["bias"] if not math.isnan(b)))
C.true(f"{S}: frailty 0: standardized unbiased in the population at every rule < 1",
       all(abs(po_model(0, eL_of(r))["std"] - base["ate"]) < 1e-12 for r in rules[:-1]))
end = po_model(0, eL_of(1))
C.true(f"{S}: rule 1: standardized undefined, no B-large cell", math.isnan(end["std"]) and end["cell"][(0, 1)]["w"] == 0)
C.close(f"{S} (notes): B-large cell ~80 patients at the real rule", 700 * base["cell"][(0, 1)]["w"], 80, 0.5)
C.close(f"{S} (notes): B-large cell 'a handful' (4) at 0.95", 700 * po_model(0, eL_of(0.95))["cell"][(0, 1)]["w"], 4, 0.5)
C.close(f"{S}: e(large) moves from 0.767", eL_of(0), 0.767, 0.0005)
# Independent check of the analytic cell means: simulate the same population with numpy (n = 2e6)
g = np.random.default_rng(3)
gm, M = 1.5, 2_000_000
md = po_model(gm, eL_of(0))
xs = (g.random(M) < 343 / 700).astype(int); us = (g.random(M) < 0.5).astype(int)
cs = np.array([math.log(md["e"](x, 0) / (1 - md["e"](x, 0))) - gm for x in (0, 1)])
ts = g.random(M) < 1 / (1 + np.exp(-(cs[xs] + np.where(us == 1, -gm, gm))))
fail = np.array(FAIL)
y0s = g.random(M) < 1 - fail[0][xs] * np.where(us == 1, 1.6, 0.4)
y1s = g.random(M) < 1 - fail[1][xs] * np.where(us == 1, 1.6, 0.4)
std_mc = sum(np.mean(xs == x) * (y1s[ts & (xs == x)].mean() - y0s[~ts & (xs == x)].mean()) for x in (0, 1))
C.close(f"{S}: frailty 1.5 standardized, independent MC", float(std_mc), md["std"], 0.003)
# Seeded studies: what the readout shows after one press of "20 more studies" (21 studies, seeds 7001-7021)
for r, sd_deck, undef in ((0, 3.8282, 0), (0.95, 10.7829, 1)):
    mdl = po_model(0, eL_of(r))
    ests = [po_sample(mdl, 7000 + s)[1] for s in range(1, 22)]
    okE = [e_ for e_ in ests if e_ is not None]
    C.close(f"{S}: rule {r}, 21 studies: SD (seeded regression value, node)", PP * float(np.std(okE, ddof=1)), sd_deck, 1e-3)
    C.true(f"{S}: rule {r}, 21 studies: {undef} undefined", len(ests) - len(okE) == undef)


# Independent: the long-run SD of the standardized estimate (numpy MC, 30k studies of 700)
def sd_std(eL, R=30000, n=700, seed=5):
    g = np.random.default_rng(seed)
    X = g.random((R, n)) < pL
    T = g.random((R, n)) < np.where(X, eL, 87 / 357)
    p = np.where(T, np.where(X, rate[(1, "large")], rate[(1, "small")]), np.where(X, rate[(0, "large")], rate[(0, "small")]))
    Y = g.random((R, n)) < p
    Nn = {(t, x): ((T == t) & (X == x)).sum(1) for t in (0, 1) for x in (0, 1)}
    Ss = {(t, x): (Y & (T == t) & (X == x)).sum(1) for t in (0, 1) for x in (0, 1)}
    ok_ = np.all([v > 0 for v in Nn.values()], axis=0)
    pl = X.mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        est = (1 - pl) * (Ss[1, 0] / Nn[1, 0] - Ss[0, 0] / Nn[0, 0]) + pl * (Ss[1, 1] / Nn[1, 1] - Ss[0, 1] / Nn[0, 1])
    return float(est[ok_].mean()), float(est[ok_].std(ddof=1))


m0_, sd0 = sd_std(eL_of(0))
m95, sd95 = sd_std(eL_of(0.95))
# Notes: "SD about 3 pp at the real rule, about 13 pp at strictness 0.95". Long-run truth: 3.4 and 13.1.
# (NIT: after one press of "20 more studies" the readout shows 3.8 and 10.8, see the seeded checks above.)
C.close(f"{S} (notes): SD about 3 pp at the real rule (long-run MC)", PP * sd0, 3, 0.6)
C.close(f"{S} (notes): SD about 13 pp at strictness 0.95 (long-run MC)", PP * sd95, 13, 1.0)
C.close(f"{S}: predict-first answer: at 0.95 still centred on the truth (MC mean)", PP * m95, PP * base["ate"], 0.4)

C.done()
