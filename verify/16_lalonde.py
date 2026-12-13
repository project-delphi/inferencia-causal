#!/usr/bin/env python3
"""Regression suite for the LaLonde slides of Section 4 (Classical Estimation) of index.en.qmd.

Slides: "Real data: can observational methods recover an experiment?" (menu: LaLonde: real data), "Your turn:
analyse LaLonde's data" (LaLonde: your analysis; the decision studio, OJS prefix esLl) and "What LaLonde teaches"
(LaLonde: lessons). Before the slides are integrated into index.en.qmd, point LALONDE_FRAGMENT at the fragment.

Data: data/lalonde.csv, the Dehejia-Wahba (1999) subsample of LaLonde's (1986) NSW men (185 enrollees,
260 randomized controls) plus the 2,490 PSID-1 comparison men; earnings in 1982 dollars.

What is checked:
  1. Every descriptive number and benchmark on the slides and in the notes (sample sizes, mean earnings,
     zero-earnings shares, the dip, experimental benchmark and its SEs, raw gaps, the placebo benchmark).
  2. The studio's engine (esLlRun) re-implemented here independently: logistic regression by Newton's
     method to convergence, least squares by numpy lstsq on the same set of independent columns, ATT
     weights, AIPW for the ATT, 1-NN matching on the log-odds of e-hat with ties averaged, the three
     overlap rules and the benchmark recomputed on the same enrollees. It is run for EVERY state the
     controls allow: 2 outcomes x (1024 or 256) covariate sets x 3 rules x 5 estimators (19,200 states).
     The port's numerics were compared with the deck's own JS run under node for all 3,840 (outcome,
     covariates, rule) triples: all five estimates, the benchmark, its SE and the ESS agree to < $0.01.
  3. Every readout message: its display condition is evaluated for every state, and the claim the
     message makes is checked to hold in every state where it is shown.
  4. Every number quoted on the slides and in the speaker notes for the suggested settings.
  5. An independent check of the propensity fit (scipy BFGS on the log-likelihood) for the full model.
  6. The deck text: each number above, as the slides print it, and the published numbers (read in the
     primary sources, cited where they are defined below) are present; the engine's constants match the port.

Run: cd verify && python3 16_lalonde.py      (Python 3.9, numpy, scipy; about 30 s)
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # small matrices: threading only slows numpy down
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import csv  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from deckjs import Checker  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
c = Checker("16 LaLonde: NSW benchmark, PSID comparison, decision studio")
L1, L2, L3 = "[LaLonde: real data", "[LaLonde: your analysis", "[LaLonde: lessons"
lab = lambda s, tag="": f"{s}{' · ' + tag if tag else ''}]"

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
with open(os.path.join(HERE, "..", "data", "lalonde.csv")) as fh:
    rows = list(csv.DictReader(fh))
S = np.array([r["sample"] for r in rows])
D = {k: np.array([float(r[k]) for r in rows]) for k in
     ["treat", "age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75", "re78"]}
D["u74"] = (D["re74"] == 0).astype(float)
D["u75"] = (D["re75"] == 0).astype(float)
TR, NC, PS = S == "nsw_treated", S == "nsw_control", S == "psid"
OBS = ~NC
ALL = ["age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75", "u74", "u75"]
DEM = ALL[:6]
EARN = {"re74", "re75", "u74", "u75"}
ESTS = ["diff", "reg", "ipw", "aipw", "match"]
RULES = ["none", "dw", "crump"]

A1 = lab(L1)
c.close(f"{A1} enrollees", TR.sum(), 185, 0)
c.close(f"{A1} randomized controls", NC.sum(), 260, 0)
c.close(f"{A1} PSID comparison men", PS.sum(), 2490, 0)
c.true(f"{A1} enrollees have treat = 1, everyone else 0", np.all(D["treat"][TR] == 1) and np.all(D["treat"][~TR] == 0))
table = {"enrollees": TR, "controls": NC, "PSID": PS}
want = {"enrollees": (2096, 1532, 6349), "controls": (2107, 1267, 4555), "PSID": (19429, 19063, 21554)}
for g, m in table.items():
    for k, w in zip(["re74", "re75", "re78"], want[g]):
        c.close(f"{A1} table: mean {k}, {g} ($)", D[k][m].mean(), w, 0.5)
zero = {"enrollees": (71, 60), "controls": (75, 68), "PSID": (9, 10)}
for g, m in table.items():
    for k, w in zip(["u74", "u75"], zero[g]):
        c.close(f"{A1} share with zero earnings, {k}, {g} (%)", 100 * D[k][m].mean(), w, 0.5)
dip = {g: 1 - D["re75"][m].mean() / D["re74"][m].mean() for g, m in table.items()}
c.true(f"{A1} the dip: enrollees' mean earnings fell 1974 -> 1975 by a quarter (-27 % in the notes)",
       abs(dip["enrollees"] - 0.25) < 0.03 and round(100 * dip["enrollees"]) == 27, f"{100 * dip['enrollees']:.1f} %")
c.true(f"{A1} the dip: the turned-away applicants' by 40 %", round(100 * dip["controls"]) == 40, f"{100 * dip['controls']:.1f} %")
c.true(f"{A1} the dip: the PSID men's barely moved (-2 % in the notes)", round(100 * dip["PSID"]) == 2, f"{100 * dip['PSID']:.1f} %")
c.true(f"{lab(L1, 'answer')} PSID men older and mostly married",
       D["age"][PS].mean() > D["age"][TR].mean() + 5 and D["married"][PS].mean() > 0.8 > 0.2 > D["married"][TR].mean(),
       f"age {D['age'][PS].mean():.1f} vs {D['age'][TR].mean():.1f}; married {D['married'][PS].mean():.2f} vs {D['married'][TR].mean():.2f}")
c.true(f"{lab(L1, 'notes')} the typical PSID man earned about 20,000 dollars in 1978 (median)",
       19000 < np.median(D["re78"][PS]) < 22000, f"median {np.median(D['re78'][PS]):.0f}")


def welch(y1, y0):
    return y1.mean() - y0.mean(), np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))


y = D["re78"]
bench, bse = welch(y[TR], y[NC])
naive = y[TR].mean() - y[PS].mean()
c.close(f"{A1} experimental benchmark ($)", bench, 1794, 0.5)
c.close(f"{A1} its SE, unequal variances ($)", bse, 671, 0.5)
n1, n0 = TR.sum(), NC.sum()
sp = np.sqrt(((n1 - 1) * y[TR].var(ddof=1) + (n0 - 1) * y[NC].var(ddof=1)) / (n1 + n0 - 2))
c.close(f"{lab(L1, 'notes')} pooled-variance SE = Dehejia-Wahba's 633 ($)", sp * np.sqrt(1 / n1 + 1 / n0), 633, 0.5)
c.close(f"{A1} band lower end ($)", bench - 1.96 * bse, 479, 0.5)
c.close(f"{A1} band upper end ($)", bench + 1.96 * bse, 3109, 0.5)
c.true(f"{lab(L1, 'notes')} 'the 95 % interval is roughly 500 to 3,100 dollars'",
       abs(bench - 1.96 * bse - 500) < 50 and abs(bench + 1.96 * bse - 3100) < 50)
c.close(f"{A1} raw gap, enrollees - PSID, 1978 ($)", naive, -15205, 0.5)
c.close(f"{lab(L1, 'notes')} '17,000 dollars of selection to remove' ($)", bench - naive, 17000, 5)
pb, pse = welch(D["re75"][TR], D["re75"][NC])
A2N = lab(L2, "notes")
c.close(f"{A2N} placebo: experimental 1975 difference ($)", pb, 265, 0.5)
c.close(f"{A2N} placebo: its SE ($)", pse, 305, 0.5)
c.close(f"{A2N} placebo: band lower end ($)", pb - 1.96 * pse, -333, 0.5)
c.close(f"{A2N} placebo: band upper end ($)", pb + 1.96 * pse, 863, 0.5)
c.true(f"{A2N} placebo: 'the green band is centred at +$265, not 0, by chance ... it still covers 0'", pb - 1.96 * pse < 0 < pb + 1.96 * pse)
c.close(f"{A2N} placebo: raw 1975 gap, enrollees - PSID ($)", D["re75"][TR].mean() - D["re75"][PS].mean(), -17531, 0.5)

# OLS with an additive treatment term (the classic one-coefficient regression), quoted in the notes
X_ols = np.column_stack([np.ones(len(S)), D["treat"], D["age"], D["age"] ** 2, D["educ"], D["black"], D["hisp"],
                         D["married"], D["nodegree"], D["re74"], D["re75"], D["u74"], D["u75"]])[OBS]
beta_T = np.linalg.lstsq(X_ols, y[OBS], rcond=None)[0][1]
c.close(f"{A2N} OLS beta_T, re78 on T + all ten covariates + age^2 (enrollees + PSID) ($)", beta_T, 67, 0.5)


# ---------------------------------------------------------------------------
# The studio engine, re-implemented (independent numerics, same definitions as esLlRun)
# ---------------------------------------------------------------------------
def design(cov):
    cols = [np.ones(len(S))]
    for v in cov:
        cols.append(D[v] / 1000 if v in ("re74", "re75") else D[v])
        if v == "age":
            cols.append((D["age"] - 25) ** 2 / 100)
    return np.column_stack(cols)


def newton_logit(X, t, tol=1e-12, it=100):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        mu = 1 / (1 + np.exp(-(X @ b)))
        step = np.linalg.solve(X.T @ (X * (mu * (1 - mu))[:, None]), X.T @ (t - mu))
        b += step
        if np.max(np.abs(step)) < tol:
            break
    return b


def ols_independent(X, yv):
    """Least squares on the columns that are not linear combinations of earlier ones (others get 0).
    Same rule as the deck: keep column j if its residual sum of squares on the kept columns exceeds
    1e-9 times its sum of squares."""
    use = []
    for j in range(X.shape[1]):
        ss = X[:, j] @ X[:, j]
        if use:
            A = X[:, use]
            res = X[:, j] - A @ np.linalg.lstsq(A, X[:, j], rcond=None)[0]
            left = res @ res
        else:
            left = ss
        if left > 1e-9 * ss:
            use.append(j)
    coef = np.zeros(X.shape[1])
    coef[use] = np.linalg.lstsq(X[:, use], yv, rcond=None)[0]
    return coef


FITS = {}


def ps_fit(cov):
    key = tuple(cov)
    if key not in FITS:
        X = design(cov)
        FITS[key] = (X, X @ newton_logit(X[OBS], D["treat"][OBS]))
    return FITS[key]


def engine(out, cov, rule):
    cov = [v for v in cov if not (out == "re75" and v in ("re75", "u75"))]
    X, eta = ps_fit(cov)
    e = 1 / (1 + np.exp(-eta))
    yv = D[out]
    emin, emax = eta[TR].min(), eta[TR].max()
    rule_on = rule if cov else "none"
    outside = PS & ((eta < emin) | (eta > emax))
    keep = ~outside if rule_on == "dw" else ((e >= 0.1) & (e <= 0.9)) if rule_on == "crump" else np.ones(len(S), bool)
    t, cc, k = TR & keep, PS & keep, NC & keep
    r = dict(out=out, cov=tuple(cov), rule=rule, rule_on=rule_on, nt=int(t.sum()), nc=int(cc.sum()), nk=int(k.sum()),
             n_out=int(outside.sum()), eta=eta, keep=keep)
    if min(r["nt"], r["nc"], r["nk"]) < 5:
        r["fail"] = True
        return r
    r["fail"] = False
    r["bench"], r["bse"] = welch(yv[t], yv[k])
    r["lo"], r["hi"] = r["bench"] - 1.96 * r["bse"], r["bench"] + 1.96 * r["bse"]
    g = ols_independent(X[cc], yv[cc])
    mu0 = X @ g
    w = e[cc] / (1 - e[cc])                                   # ATT weights: the odds of enrolling
    reg = np.mean(yv[t] - mu0[t])
    dd = np.abs(eta[t][:, None] - eta[cc][None, :])           # matching on the log-odds of e-hat
    dmin = dd.min(axis=1, keepdims=True)
    tie = dd <= dmin + 1e-9                                    # the deck's tie tolerance
    # robustness of the tie rule: every candidate is either an exact tie (within 1e-11) or more than 10x the
    # tolerance away (> 1e-8), so the ~1e-13 differences between this port's log-odds and the browser's cannot
    # change which twins are averaged
    gap = dd - dmin
    r["tie_clean"] = not bool(np.any((gap > 1e-11) & (gap <= 1e-8)))
    far = gap[gap > 1e-11]
    r["tie_margin"] = float(far.min()) if far.size else np.inf
    twin = (tie * yv[cc][None, :]).sum(1) / tie.sum(1)
    r["v"] = {"diff": yv[t].mean() - yv[cc].mean(), "reg": reg,
              "ipw": yv[t].mean() - np.sum(w * yv[cc]) / np.sum(w),
              "aipw": reg - np.sum(w * (yv[cc] - mu0[cc])) / np.sum(w),
              "match": np.mean(yv[t] - twin)}
    r["ess"] = np.sum(w) ** 2 / np.sum(w ** 2)
    r["yT"], r["yC"] = yv[t].mean(), yv[cc].mean()
    return r


STATES = []
for out in ["re78", "re75"]:
    avail = [v for v in ALL if not (out == "re75" and v in ("re75", "u75"))]
    for m in range(1 << len(avail)):
        cov = [v for j, v in enumerate(avail) if m >> j & 1]
        for rule in RULES:
            STATES.append(engine(out, cov, rule))
R78 = [r for r in STATES if r["out"] == "re78"]
R75 = [r for r in STATES if r["out"] == "re75"]
get = {(r["out"], r["cov"], r["rule"]): r for r in STATES}
inside = lambda r, est: r["lo"] <= r["v"][est] <= r["hi"]

A2E = lab(L2, "engine")
c.close(f"{A2E} (outcome, covariates, rule) triples", len(STATES), 3 * 1024 + 3 * 256, 0)
c.true(f"{A2E} no state leaves fewer than 5 enrollees, PSID men or randomized controls (the 'too few' branch never shows)",
       not any(r["fail"] for r in STATES))
c.true(f"{A2E} every estimate, benchmark and ESS is finite in every state",
       all(np.isfinite(list(r["v"].values()) + [r["bench"], r["bse"], r["ess"]]).all() for r in STATES))
allv = [v for r in STATES for v in r["v"].values()]
c.true(f"{A2E} every estimate fits the strip's fixed axis [-18,000, 8,000]", min(allv) > -18000 and max(allv) < 8000,
       f"range {min(allv):.0f} to {max(allv):.0f}")
c.true(f"{A2E} no covariates -> every estimator returns the raw gap",
       all(abs(r["v"][e] - r["v"]["diff"]) < 1e-6 for r in STATES if not r["cov"] for e in ESTS))
c.true(f"{A2E} the DW rule never drops an enrollee; the benchmark stays $1,794",
       all(r["nt"] == 185 and abs(r["bench"] - bench) < 1e-6 for r in STATES if r["rule_on"] == "dw" and r["out"] == "re78"))
c.true(f"{A2E} matching ties are unambiguous in every state (each candidate is an exact tie, or > 10x the 1e-9 tolerance away)",
       all(r["tie_clean"] for r in STATES),
       f"smallest non-tie gap {min(r['tie_margin'] for r in STATES):.1e}; "
       f"{sum(not r['tie_clean'] for r in STATES)} states inside the ambiguous zone")

# Independent check of the propensity fit: scipy BFGS on the negative log-likelihood, full model
Xf = design(ALL)[OBS]
tf = D["treat"][OBS]
nll = lambda b: np.sum(np.logaddexp(0, Xf @ b)) - tf @ (Xf @ b)
grad = lambda b: Xf.T @ (1 / (1 + np.exp(-(Xf @ b))) - tf)
bf = minimize(nll, np.zeros(Xf.shape[1]), jac=grad, method="BFGS", options={"gtol": 1e-8, "maxiter": 10000}).x
ef = 1 / (1 + np.exp(-(Xf @ bf)))
en = 1 / (1 + np.exp(-ps_fit(ALL)[1][OBS]))
c.true(f"{A2E} Newton and BFGS propensity fits agree (all ten covariates)", np.max(np.abs(ef - en)) < 1e-5,
       f"max |e diff| {np.max(np.abs(ef - en)):.1e}")

# ---------------------------------------------------------------------------
# Numbers quoted in the notes for the suggested settings
# ---------------------------------------------------------------------------


def q(out, cov, rule, est=None):
    r = get[(out, tuple(cov), rule)]
    return r if est is None else r["v"][est]


EARN4 = ["re74", "re75", "u74", "u75"]
PL8 = DEM + ["re74", "u74"]
QUOTED = [
    # (label, outcome, covariates, rule, estimator, value quoted)
    ("demographics only, regression", "re78", DEM, "none", "reg", -5125),
    ("demographics only, IPW", "re78", DEM, "none", "ipw", -4686),
    ("demographics only, AIPW", "re78", DEM, "none", "aipw", -4525),
    ("demographics only, matching", "re78", DEM, "none", "match", -5378),
    ("earnings history only, regression", "re78", EARN4, "none", "reg", 230),
    ("earnings history only, IPW", "re78", EARN4, "none", "ipw", 1787),
    ("earnings history only, AIPW", "re78", EARN4, "none", "aipw", 1796),
    ("earnings history only, matching", "re78", EARN4, "none", "match", 1132),
    ("earnings history only, DW rule, regression", "re78", EARN4, "dw", "reg", 859),
    ("all ten, regression", "re78", ALL, "none", "reg", 740),
    ("all ten, IPW", "re78", ALL, "none", "ipw", 2691),
    ("all ten, AIPW", "re78", ALL, "none", "aipw", 2799),
    ("all ten, matching", "re78", ALL, "none", "match", 1638),
    ("all ten, DW rule, regression", "re78", ALL, "dw", "reg", 2369),
    ("all ten, DW rule, IPW", "re78", ALL, "dw", "ipw", 2247),
    ("all ten, DW rule, AIPW", "re78", ALL, "dw", "aipw", 2638),
    ("all ten, DW rule, matching", "re78", ALL, "dw", "match", 1609),
    ("all ten, Crump rule, benchmark", "re78", ALL, "crump", None, 1125),
    ("all ten, Crump rule, regression", "re78", ALL, "crump", "reg", -181),
    ("all ten, Crump rule, IPW", "re78", ALL, "crump", "ipw", -1037),
    ("all ten, Crump rule, AIPW", "re78", ALL, "crump", "aipw", -1063),
    ("all ten, Crump rule, matching", "re78", ALL, "crump", "match", -263),
    ("placebo, all eight, regression", "re75", PL8, "none", "reg", -2568),
    ("placebo, all eight, IPW", "re75", PL8, "none", "ipw", -1580),
    ("placebo, all eight, AIPW", "re75", PL8, "none", "aipw", -1974),
    ("placebo, all eight, matching", "re75", PL8, "none", "match", -1729),
]
for lb, out, cov, rule, est, val in QUOTED:
    r = q(out, cov, rule)
    c.close(f"{A2N} {lb} ($)", r["bench"] if est is None else r["v"][est], val, 0.5)
dem4 = [q("re78", DEM, "none", e) / naive for e in ["reg", "ipw", "aipw", "match"]]
c.true(f"{A2N} demographics only: 'about a third of the raw gap remains, whichever estimator' (each leaves 28-36 %)",
       all(0.28 <= v <= 0.36 for v in dem4), ", ".join(f"{100 * v:.0f} %" for v in dem4))
r10, r10d, r10c = q("re78", ALL, "none"), q("re78", ALL, "dw"), q("re78", ALL, "crump")
c.close(f"{A2N} all ten, DW rule, difference in means ($)", r10d["v"]["diff"], -6565, 0.5)
c.close(f"{A2N} all ten, ESS of the ATT weights", r10["ess"], 10, 0.5)
c.close(f"{A2N} all ten, DW rule, ESS", r10d["ess"], 17, 0.5)
c.close(f"{A2N} all ten, PSID men outside the enrollees' range of e-hat", r10["n_out"], 1383, 0)
eta10 = r10["eta"]
below = PS & (eta10 < eta10[TR].min())
above = PS & (eta10 > eta10[TR].max())
w10 = np.exp(eta10)
c.close(f"{A2N} all ten, of them below the lowest enrollee's e-hat", int(below.sum()), 1382, 0)
c.close(f"{A2N} all ten, the one PSID man above every enrollee's e-hat", int(above.sum()), 1, 0)
share_above, share_below = w10[above].sum() / w10[PS].sum(), w10[below].sum() / w10[PS].sum()
c.close(f"{A2N} all ten, his share of all the ATT weight: 'a quarter'", share_above, 0.25, 0.01)
c.true(f"{A2N} all ten, his 1978 earnings are below the IPW-weighted PSID mean, so dropping him lowers IPW",
       D["re78"][above].max() < y[TR].mean() - r10["v"]["ipw"] and r10d["v"]["ipw"] < r10["v"]["ipw"])
c.close(f"{A2N} all ten, PSID men kept by the DW rule", r10d["nc"], 1107, 0)
c.close(f"{A2N} all ten, Crump rule keeps enrollees", r10c["nt"], 95, 0)
c.close(f"{A2N} all ten, Crump rule keeps PSID men", r10c["nc"], 117, 0)
c.close(f"{A2N} all ten, Crump rule keeps randomized controls", r10c["nk"], 116, 0)
c.close(f"{A2N} all ten, Crump rule, benchmark SE ($)", r10c["bse"], 921, 0.5)
c.close(f"{A2N} all ten, Crump rule, band lower end ($)", r10c["lo"], -679, 0.5)
c.close(f"{A2N} all ten, Crump rule, band upper end ($)", r10c["hi"], 2930, 0.5)
c.true(f"{A2N} all ten, no rule: regression, IPW, AIPW and matching all inside the band [479, 3,109]",
       all(inside(r10, e) for e in ["reg", "ipw", "aipw", "match"]))
c.true(f"{A2N} all ten, DW rule: all four adjusting estimators inside the band",
       all(inside(r10d, e) for e in ["reg", "ipw", "aipw", "match"]))
c.true(f"{A2N} all ten, Crump rule: regression and matching inside, IPW and AIPW below the band",
       inside(r10c, "reg") and inside(r10c, "match") and r10c["v"]["ipw"] < r10c["lo"] and r10c["v"]["aipw"] < r10c["lo"])
re4 = q("re78", EARN4, "none")
c.true(f"{A2N} earnings only: regression below the band; IPW, AIPW and matching inside",
       re4["v"]["reg"] < re4["lo"] and all(inside(re4, e) for e in ["ipw", "aipw", "match"]))
c.true(f"{A2N} earnings only: the DW rule pulls regression into the band", inside(q("re78", EARN4, "dw"), "reg"))
c.close(f"{A2N} earnings only: PSID men outside the enrollees' range", re4["n_out"], 785, 0)
pl8 = q("re75", PL8, "none")
c.true(f"{A2N} placebo, all eight: every adjusting estimator outside the band",
       not any(inside(pl8, e) for e in ["reg", "ipw", "aipw", "match"]))
c.close(f"{A2N} placebo, all eight, ESS", pl8["ess"], 17, 0.5)
c.close(f"{A2N} 'computed live from the 2,935 men'", len(S), 2935, 0)

# ---------------------------------------------------------------------------
# Readout messages: display condition -> claim, for every state
# ---------------------------------------------------------------------------
A2R = lab(L2, "readout")


def message(r, est):
    """Port of the readout's message choice (same order of conditions). Returns (message, zero clause shown)."""
    placebo = r["out"] == "re75"
    earn = bool(set(r["cov"]) & EARN)
    ins = inside(r, est)
    zero_out = placebo and not (r["lo"] < 0 < r["hi"])
    if not r["cov"]:
        return ("raw-placebo" if placebo else "raw"), False
    if est == "diff" and r["rule_on"] == "none":
        return "diff-ignores", False
    if placebo:
        return ("placebo-pass" if ins else "placebo-fail"), zero_out
    if not earn:
        return "no-earnings", False
    if ins:
        if est in ("ipw", "aipw") and r["ess"] < 30:
            return "inside-few-weights", False
        if r["rule_on"] == "crump":
            return "inside-crump", False
        return "inside", False
    if est == "reg" and r["rule_on"] == "none" and r["n_out"] > 0:
        return "reg-extrapolates", False
    if est == "match":
        return "match-noisy", False
    if r["rule_on"] == "crump":
        return "crump-miss", False
    return "miss", False


shown, zero_shown = {}, []
for r in STATES:
    for est in ESTS:
        msg, z = message(r, est)
        shown.setdefault(msg, []).append((r, est))
        if z:
            zero_shown.append((r, est))
c.true(f"{A2R} every message can appear", set(shown) == {"raw", "raw-placebo", "diff-ignores", "placebo-pass", "placebo-fail",
       "no-earnings", "inside-few-weights", "inside-crump", "inside", "reg-extrapolates", "match-noisy", "crump-miss", "miss"},
       ", ".join(f"{k}: {len(v)}" for k, v in sorted(shown.items())))
rr = [r for r, e in shown["raw"]]
c.true(f"{A2R} 'raw': estimate is the raw gap -15,205, PSID mean $21,554, enrollees $6,349",
       all(abs(r["v"]["diff"] + 15205) < 0.5 and abs(r["yC"] - 21554) < 0.5 and abs(r["yT"] - 6349) < 0.5 for r in rr))
c.true(f"{A2R} 'diff-ignores': shown only when the difference in means is the raw gap on everyone",
       all(abs(r["v"]["diff"] - (r["yT"] - r["yC"])) < 1e-9 and r["nc"] == 2490 and r["nt"] == 185 for r, e in shown["diff-ignores"]))
ne = [r["v"][e] for r, e in shown["no-earnings"]]
c.close(f"{A2R} 'no-earnings': highest estimate shown with this message, quoted as -$3,313 ($)", max(ne), -3313, 0.5)
c.true(f"{A2R} 'no-earnings': every such estimate is below the experiment's band",
       all(r["v"][e] < r["lo"] for r, e in shown["no-earnings"]))
c.true(f"{A2R} 'inside-few-weights': IPW or AIPW, ESS below 30 and inside the band",
       all(e in ("ipw", "aipw") and r["ess"] < 30 and inside(r, e) for r, e in shown["inside-few-weights"]))
c.true(f"{A2R} 'reg-extrapolates': regression on all 2,490 PSID men, outside the band, some of them outside the enrollees' range",
       all(e == "reg" and r["nc"] == 2490 and not inside(r, e) and r["n_out"] > 0 for r, e in shown["reg-extrapolates"]))
c.true(f"{A2R} 'crump-miss' and 'inside-crump': Crump trimming dropped at least one enrollee in every such state",
       all(r["nt"] < 185 for r, e in shown["crump-miss"] + shown["inside-crump"]))
c.true(f"{A2R} 'placebo-fail': the estimate is outside the experiment's placebo band",
       all(not inside(r, e) for r, e in shown["placebo-fail"]))
c.true(f"{A2R} 'placebo-pass': the estimate is inside the experiment's placebo band",
       all(inside(r, e) for r, e in shown["placebo-pass"]))
# The zero clause: "(Here, by chance, even the randomized groups differ: the experiment's band misses 0.)"
zstates = {(r["cov"], r["rule"]) for r in R75 if not (r["lo"] < 0 < r["hi"])}
c.true(f"{A2R} placebo band misses 0 only after Crump trimming (randomization balances the full groups)",
       all(r["rule_on"] == "crump" for r in R75 if not (r["lo"] < 0 < r["hi"])), f"{len(zstates)} (covariates, rule) states")
c.true(f"{A2R} untrimmed placebo band is always [-333, 863], which covers 0",
       all(abs(r["lo"] - (pb - 1.96 * pse)) < 1e-6 and abs(r["hi"] - (pb + 1.96 * pse)) < 1e-6
           for r in R75 if r["rule_on"] != "crump"))
c.true(f"{A2R} zero clause: shown with every pass/fail message whose band misses 0, never elsewhere",
       {(r["cov"], r["rule"]) for r, e in zero_shown} == zstates
       and all(message(r, e)[0] in ("placebo-pass", "placebo-fail") for r, e in zero_shown)
       and not any(message(r, e)[0] in ("raw-placebo", "diff-ignores") and not (r["lo"] < 0 < r["hi"])
                   for r in R75 for e in ESTS))

# ---------------------------------------------------------------------------
# Claims on "What LaLonde teaches" and in the notes
# ---------------------------------------------------------------------------
A3 = lab(L3)
noearn_all = [r["v"][e] for r in R78 if r["cov"] and not set(r["cov"]) & EARN for e in ESTS]
c.close(f"{A3} analyses without earnings history (63 demographic sets x 5 estimators x 3 rules)", len(noearn_all), 945, 0)
c.close(f"{A3} best of them ($)", max(noearn_all), -3313, 0.5)
full = [r for r in R78 if EARN <= set(r["cov"]) and r["rule"] == "none"]
c.close(f"{A3} covariate sets that include all four earnings variables", len(full), 64, 0)
c.close(f"{A3} of them, IPW inside the band", sum(inside(r, "ipw") for r in full), 64, 0)
c.close(f"{A3} of them, AIPW inside the band", sum(inside(r, "aipw") for r in full), 64, 0)
c.close(f"{lab(L3, 'notes')} of them, regression inside the band", sum(inside(r, "reg") for r in full), 40, 0)
full_dw = [r for r in R78 if EARN <= set(r["cov"]) and r["rule"] == "dw"]
c.close(f"{lab(L3, 'notes')} same 64 sets with the DW rule, regression inside", sum(inside(r, "reg") for r in full_dw), 55, 0)
ten = [q("re78", ALL, rule, e) for rule in ["none", "dw"] for e in ["reg", "ipw", "aipw", "match"]]
c.close(f"{A3} all ten, 8 analyses aimed at the full ATT, lowest ($)", min(ten), 740, 0.5)
c.close(f"{A3} all ten, 8 analyses aimed at the full ATT, highest ($)", max(ten), 2799, 0.5)
pl = [(r, e) for r in R75 if r["cov"] for e in ESTS]
c.close(f"{A3} placebo analyses with at least one covariate", len(pl), 255 * 3 * 5, 0)
c.true(f"{A3} placebo: IPW, AIPW and matching fail in every one of their 765 settings each",
       all(not inside(r, e) for r, e in pl if e in ("ipw", "aipw", "match")))
c.close(f"{lab(L3, 'notes')} placebo: regression passes in this many of 765", sum(inside(r, e) for r, e in pl if e == "reg"), 16, 0)
c.true(f"{lab(L3, 'notes')} placebo: every passing regression uses 1974 earnings history",
       all(set(r["cov"]) & {"re74", "u74"} for r, e in pl if e == "reg" and inside(r, e)))

# ---------------------------------------------------------------------------
# The deck text
# ---------------------------------------------------------------------------
# Published numbers, read in the primary sources:
#  LaLonde (1986), AER 76(4): 604-620. p. 605: the program guaranteed a job "for 9 to 18 months"; p. 617: "may contain
#    large and unknown biases"; Table 5 (men): experimental 886 (297 treated, 425 controls), non-experimental
#    estimates -15,578 to +1,714.
#  Dehejia & Wahba (1999), JASA 94(448): 1053-1062. p. 1058: 1,333 of 2,490 PSID units discarded; Table 3, PSID:
#    1,608 (1,571), 1,691 (2,209), 1,494, 1,473.
#  Smith & Todd (2005), J Econometrics 125(1-2): 305-353, abstract: "highly sensitive to both the set of variables
#    included in the scores and the particular analysis sample used in the estimation".
#  Imbens & Xu (2025), JEP 39(4): 173-202 (arXiv 2406.00827): trimming drops 105 of 185 treated; benchmark 306 (SE
#    986); estimates -2,038 to -1,429; placebo -4,347 to -1,914 vs experimental 265 (SE 305); "fail to recover the ATT".
#  Ashenfelter (1978), REStat 60(1): 47-57, p. 51: earnings of trainees "tend to fall, both absolutely and relative
#    to the comparison group, in the year prior to training".
DW_PSID = [1608, 1691, 1494, 1473]
c.true(f"{A3} Dehejia-Wahba's PSID estimates span $1,473 to $1,691", (min(DW_PSID), max(DW_PSID)) == (1473, 1691))

DECK = os.path.join(HERE, "..", "index.en.qmd")
FRAG = os.environ.get("LALONDE_FRAGMENT", "")
TITLES = ["## Real data: can observational methods recover an experiment?", "## Your turn: analyse LaLonde's data",
          "## What LaLonde teaches"]
with open(DECK, encoding="utf-8") as fh:
    src = fh.read()
if TITLES[0] not in src and FRAG:
    with open(FRAG, encoding="utf-8") as fh:
        src = fh.read()                       # before integration: read the fragment itself
src = src.replace("⁠", "")               # word joiners keep "−$" on one line; they are not part of the text
pos = [src.find(t) for t in TITLES]
found = all(p >= 0 for p in pos) and pos == sorted(pos)
c.true(f"{A1} the three slides are in the deck, in order (or LALONDE_FRAGMENT before integration)", found)
if not found:
    c.done()
end = src.find("\n## ", pos[2] + 3)
end2 = src.find("\n# ", pos[2] + 3)
end = min(x for x in (end, end2, len(src)) if x > 0)
slides = [src[pos[0]:pos[1]], src[pos[1]:pos[2]], src[pos[2]:end]]
body = [s[:s.find("::: {.notes}")] for s in slides]
notes = [s[s.find("::: {.notes}"):] for s in slides]
c.true(f"{A1} every slide has speaker notes", all("::: {.notes}" in s for s in slides))

MINUS = "−"
num = lambda v: (MINUS if round(v) < 0 else "") + f"{abs(round(v)):,}"
sgn = lambda v: (MINUS if round(v) < 0 else "+") + f"{abs(round(v)):,}"
usd = lambda v: (MINUS if round(v) < 0 else "") + f"${abs(round(v)):,}"


def has(label, s, where):
    c.true(f"{label} deck says '{s}'", s in where)


# Slide 1
A1N = lab(L1, "notes")
for s in [f"+{usd(bench)}", f"(SE {usd(bse)})", "185 men", "260 whom", "2,490 men", usd(naive), "9 to 18 months",
          "may contain large and unknown biases", "tend to fall … in the year prior to training",
          "fell by a quarter", "by 40 %", "$\\mathbb{E}[Y(0) \\mid T = 1]$"]:
    has(A1, s, body[0])
for g, m in table.items():
    for k in ["re74", "re75", "re78"]:
        has(f"{A1} table", f"| {num(D[k][m].mean())} |" if k != "re78" else f"| **{num(D[k][m].mean())}** |", body[0])
for g, m in table.items():
    for k in ["u74", "u75"]:
        has(A1, f"{round(100 * D[k][m].mean())} %", body[0]) if g != "controls" else None
for s in [f"{num(y[TR].mean())} − {num(y[NC].mean())} = {sgn(bench)}", f"{num(bse)},", f"report {num(sp * np.sqrt(1 / n1 + 1 / n0))},",
          f"({MINUS}{round(100 * dip['enrollees'])} %)", f"({MINUS}{round(100 * dip['PSID'])} %)", f"gap is {num(naive)}",
          "886 dollars", "297 enrollees, 425 controls", "typical PSID man earned about 20,000 dollars", f"{MINUS}15,578 to +1,714", "13 to 24 months"]:
    has(A1N, s, notes[0])
c.true(f"{A1N} corrected claim is gone: both NSW groups did not fall by a quarter", "Both NSW groups" not in slides[0])

# Slide 2
A2 = lab(L2)
has(A2, f"raw gap, {usd(naive)}", body[1])
for s in ['"Keep 0.1 ≤ ê ≤ 0.9"', "u.e >= 0.1 && u.e <= 0.9", "1.96 * res.bse", "d + 1e-9", "1e-9 * A[j][j]",
          "domain: [-18000, 8000]", "(u.x.age - 25) ** 2 / 100", "re74: r.re74 / 1000", "Math.exp(u.eta)", "r.ess < 30",
          "r.nOut > 0", f"no estimate gets above {usd(max(noearn_all))}", "the experiment's band misses 0",
          "ariaLabel:"]:
    has(f"{A2} code", s, body[1] + slides[1])
c.true(f"{A2} no <select> in the studio", "<select" not in slides[1])
c.true(f"{A2} every Plot has an ariaLabel", slides[1].count("Plot.plot(") == slides[1].count("ariaLabel:"))
for lb, out, cov, rule, est, val in QUOTED:
    r = q(out, cov, rule)
    v = r["bench"] if est is None else r["v"][est]
    has(f"{A2N} {lb}:", sgn(v) if out == "re78" else num(v), notes[1])
for s in [f"{num(naive)} (PSID men earned {num(y[PS].mean())}, enrollees {num(y[TR].mean())})",
          f"[{num(bench - 1.96 * bse)}, {num(bench + 1.96 * bse)}]", f"about {round(r10['ess'])} PSID men",
          f"({r10['n_out']:,} PSID men dropped, {r10d['nc']:,} kept)", f"ESS rises to {round(r10d['ess'])}",
          "carried a quarter of all the weight", "About a third of the raw gap remains",
          f"only {r10c['nt']} of 185 enrollees", f"{r10c['nc']} PSID men and {r10c['nk']} randomized controls",
          f"{sgn(r10c['bench'])} (SE {num(r10c['bse'])}, band {num(r10c['lo'])} to {num(r10c['hi'])})",
          f"{re4['n_out']} PSID men lie outside", f"experimental {num(pb)} (band {num(pb - 1.96 * pse)} to {num(pb + 1.96 * pse)})",
          f"β_T = {num(beta_T)} dollars", f"from the {len(S):,} men"]:
    has(A2N, s, notes[1])

# Slide 3
for s in [f"none of the {len(noearn_all)} analyses", f"gets above {usd(max(noearn_all))}", f"({len(full)} of {len(full)})",
          "dropped the 1,333", f"{usd(min(DW_PSID))} to {usd(max(DW_PSID))}", f"close to {usd(bench)}",
          f"regression from {usd(q('re78', ALL, 'none', 'reg'))} to {usd(q('re78', ALL, 'dw', 'reg'))}",
          f"give {usd(min(ten))} to {usd(max(ten))}", f"every one of their {len(pl) // 5} settings",
          "highly sensitive to both the set of variables included in the scores and the particular analysis sample",
          "fail to recover the ATT"]:
    has(A3, s, body[2])
A3N = lab(L3, "notes")
for s in [f"The {len(noearn_all)} = 63 non-empty sets", f"is {num(max(noearn_all))}", f"[{num(bench - 1.96 * bse)}, {num(bench + 1.96 * bse)}]",
          f"only for {sum(inside(r, 'reg') for r in full)} of the 64 ({sum(inside(r, 'reg') for r in full_dw)} with the DW rule)",
          "1,333 of 2,490 PSID-1 men", "1,608 (SE 1,571)", "1,691 (SE 2,209)", "1,494 and 1,473",
          f"drops {r10['n_out']:,} PSID men", f"the {int(below.sum()):,} men below every enrollee's ê (together {100 * share_below:.2f} % of the weight)",
          "who alone carried a quarter of the weight",
          f"{num(q('re78', ALL, 'none', 'ipw'))} to {num(q('re78', ALL, 'dw', 'ipw'))}",
          "105 of the 185", "306 (SE 986)", f"{MINUS}2,038 to {MINUS}1,429", f"{MINUS}4,347 to {MINUS}1,914",
          f"experimental {num(pb)} (SE {num(pse)})",
          f"regression passes in {sum(inside(r, e) for r, e in pl if e == 'reg')} of its {len(pl) // 5}"]:
    has(A3N, s, notes[2])

c.done()
