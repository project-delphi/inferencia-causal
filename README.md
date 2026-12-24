# Classical and Bayesian Causal Inference · Inferencia causal clásica y bayesiana

Interactive slide decks on causal inference, built with [Quarto](https://quarto.org) and reveal.js. They include live
simulations you can change, rotatable 3D scenes, and code in R and Python. Everything runs in the browser, with no
installation needed.

By **Jhonier Rangel and Ravi Kalia, PhD** · first presented on 14 November 2026.

| Edition | Written for | Open the deck | Source |
|:--|:--|:--|:--|
| **English** | Advanced undergraduates who are new to causal inference | [project-delphi.github.io/inferencia-causal/index.en.html](https://project-delphi.github.io/inferencia-causal/index.en.html) | [`index.en.qmd`](index.en.qmd) |
| **Español** | Formal treatment (the original talk) | [project-delphi.github.io/inferencia-causal](https://project-delphi.github.io/inferencia-causal/) | [`index.qmd`](index.qmd) |

The English edition is **not a literal translation**. It is a teaching adaptation of the Spanish talk. It covers the same
material, but it builds intuition before formalism, follows one running example throughout, and adds worked examples,
quizzes, recap slides, and speaker notes. The Spanish edition stays a faithful, formal version of the original slides
(PDF in [`original/`](original/)).

[English](#english) · [Español](#español)

---

## English

### The question

> Patients who got the treatment did better. Did the treatment *cause* that, or were those patients different to begin with?

Every method in the deck answers that question. Each one is one stage of the same pipeline:

**Question → Estimand → Identification → Estimation → Uncertainty**

Before Section 1, the deck states its objective, gives a course outline (the question each section answers and the
data it uses), introduces the four real datasets side by side (what the treatment is, what is measured, what was
recorded before treatment), draws every method in the deck as a clickable **mind map** (seven families, each named by
the problem it solves; colour for classical, Bayesian or either school; size for core or optional), and then a
**"Which method when?"** map: randomize if you can; otherwise adjust for recorded common causes, use a natural
experiment, or fall back on bounds, with examples from the deck for each branch.

| Section | What you learn |
|:--|:--|
| 1. Foundations | The problem as random variables; inputs, outputs and unobserved variables; seeing vs. doing (`T = 1` vs. `do(T = 1)`, and what decides `T`); Simpson's paradox on real data (kidney stones, Berkeley admissions); and eight real cases to practise naming T, Y, X and U (smoking, search ads, AI coding tools, start-up funding, microcredit, weight and exercise, ultra-processed food, the 2022 gilt crisis) |
| 2. Potential outcomes | Causal effects as comparisons of two worlds, Pearl's ladder of causation, ATE/ATT/CATE, selection bias, why randomization works, ignorability and positivity, identification vs. modelling assumptions, target trial emulation and immortal time bias; optional: power and CUPED, peeking, interference in marketplaces |
| 3. Causal graphs | DAGs and structural models, `do(·)` as graph surgery, how `do(T)` and potential outcomes `Y(t)` are the same idea, chains/forks/colliders, d-separation, the backdoor and frontdoor criteria, learning graphs from data (Markov equivalence); optional: direct and indirect effects on Berkeley's data, the PC algorithm live, and how SCMs write the tables that train foundation models for tabular data (TabPFN, Causilo): seven slides, worked by hand |
| 4. Classical estimation | Regression and g-computation, propensity scores, IPW, matching, doubly robust AIPW (why its bias is a product of two errors), a real-data test on LaLonde's job-training experiment, confidence intervals, who benefits and whether the effect transports, treatment–confounder feedback over time; optional: double/debiased ML with cross-fitting, TMLE, meta-learners, causal forests, policy learning, the g-formula and IPW over time |
| 5. When confounders are unobserved | Sensitivity analysis (E-values), negative controls, Manski bounds, difference-in-differences, instrumental variables (and Mendelian randomization), regression discontinuity, synthetic control, and a casebook of real programs in Colombia, the UK, France and Germany, plus ECB bond buying and an AI rollout |
| 6. Bayesian causal inference | Missing potential outcomes as unknowns, Bayesian g-computation, priors, BART, prior and posterior predictive checks, prior sensitivity, decisions from the posterior |
| 7. Synthesis | Classical vs. Bayesian, identification vs. estimation, a map of the methods, which estimator to prefer and when, a reusable workflow, a capstone decision studio (you make every call on a simulated study, then see the truth), take-home exercises on real data (`code/take_home.R`), common mistakes, the research frontier, where to go next |

**Prerequisites:** probability and conditional expectation, linear and logistic regression, confidence intervals, Bayes' rule.
No prior causal inference is assumed. Slides marked **Going deeper · optional** can be skipped on a first pass.

### The running example: kidney stones

The deck follows one dataset from start to finish: 700 kidney-stone patients treated with open surgery (A) or a keyhole
procedure (B) ([Charig et al., 1986](https://doi.org/10.1136/bmj.292.6524.879)). Overall, B looks better (83% vs. 78% success).
Yet A is better for small stones (under 2 cm) *and* for large stones (2 cm or more), because doctors gave A to the
harder cases: large stones. The deck resolves the paradox several ways, and every method agrees:

| Method | Effect of A vs. B |
|:--|:--|
| Naive comparison | −4.6 percentage points (B looks better) |
| Standardization by stone size | **+5.4 pp**, 95% CI [−1.2, +11.9] |
| Inverse probability weighting | **+5.4 pp** (identical) |
| Bayesian standardization | **+5.1 pp**, 95% credible interval [−1.4, +11.8], P(A better \| data) = 0.94 |

Reproduce these numbers with [`code/kidney_stones.R`](code/kidney_stones.R) (base R, about 70 lines).

### Interactive pieces

- **Live simulations** (Observable JS). Every one opens with a *predict first* prompt:
  - *Foundations:* seeing vs. doing with all 700 patients, and Simpson's paradox as bars and as two lines.
  - *Potential outcomes and graphs:* fill in the missing potential outcomes; selection bias; breaking ignorability,
    then positivity; immortal time bias; power and CUPED, peeking, and a marketplace with interference; a d-separation
    path explorer that lists every path and the rule that opens or blocks it; collider bias (Berkson's paradox);
    direct and indirect effects on Berkeley's data; the PC algorithm and a non-Gaussian twist on causal discovery;
    and a toy SCM to draw, run, score and intervene on, which shows how foundation models for tables are trained.
  - *Estimation:* propensity-score overlap and exploding weights, matching with calipers, regression vs. ATE vs. ATT
    weights, an AIPW calculator where you break one model and then both, AIPW's bias as a product of two errors,
    an estimator lab, a decision studio on LaLonde's real job-training data, cross-fitting and TMLE live,
    confidence-interval coverage, transporting the effect to another hospital, meta-learners and a treatment-rule
    cost slider, and the g-formula vs. IPW over time.
  - *Designs:* E-values, difference-in-differences with violated parallel trends, staggered adoption (watch two-way
    fixed effects flip sign), instrumental variables with weak instruments, regression-discontinuity bandwidth, and a
    synthetic-control builder with a placebo test.
  - *Bayesian:* the kidney stones with a skeptical prior, the joint posterior of the two stone-size effects, imputing
    the missing potential outcomes draw by draw, prior and posterior predictive checks, prior sensitivity, "more data
    fixes noise, not bias", and prior × likelihood → decision.
- **3D scenes** (three.js; drag to rotate): adjustment as slicing a 3D cloud (the 2-D scatter is its shadow), `do(T)`
  graph surgery with backdoor paths, the propensity surface and its IPW weights, and *Ser Pilo Paga*'s two
  eligibility cutoffs as two edges of one discontinuity.
- **Quizzes** ("check your understanding"): which assumption fails, whether to adjust for a variable, which design fits a scenario.
- **Real-world cases**: click a role (T, Y, X or U) for each variable in a published study, then reveal what went wrong and how the study fixed it. Every number comes from the cited paper.
- **Code** in R and Python: dagitty, DoWhy, MatchIt, marginaleffects, DoubleML, tmle, grf, policytree, EconML, did,
  fixest, rdrobust, EValue, sensemakr, brms, PyMC, bartCause, CausalImpact, tabpfn. These are snippets to read and adapt. You don't need any of these
  packages to view the deck.
- **Speaker notes** on every slide (press <kbd>S</kbd>).

Keys: <kbd>→</kbd>/<kbd>Space</kbd> next · <kbd>F</kbd> fullscreen · <kbd>M</kbd> menu (jump to any slide) ·
<kbd>S</kbd> speaker view · <kbd>Esc</kbd> overview.

### Run it locally

You need [Quarto](https://quarto.org/docs/get-started/). CI uses the latest 1.11.x; use the same version to check slide
heights, since 1.10 renders maths differently. Rendering needs neither R nor Python: the simulations run in the browser.

```bash
quarto preview index.en.qmd     # live-reloading English deck
quarto preview index.qmd        # Spanish deck
quarto render                   # both decks → _site/
tools/preview.sh                # render, check the output (and patch Quarto 1.10's quirks), serve on :8000
```

Optional companion scripts (base R only):

```bash
Rscript code/kidney_stones.R      # the running example (English comments)
Rscript code/lalonde.R            # the LaLonde lab's numbers from data/lalonde.csv (English comments)
Rscript code/take_home.R          # worked solutions to the take-home exercises (LaLonde, NHEFS), about 20 s
Rscript code/inferencia_causal.R  # OLS/FWL, g-computation, IPW, AIPW, matching, Bayesian g-computation,
                                  # Bayesian bootstrap on simulated data (Spanish comments)
```

`code/inferencia_causal.R` is a new implementation. It is not the original `inferencia_causal.R` mentioned in the PDF.

### Verification

Every estimator, simulation, uncertainty calculation and quoted number in the English deck is checked independently
by the Python suites in [`verify/`](verify/). They:

- reproduce the browser's seeded random numbers bit for bit;
- compare each result with an analytic value, exact enumeration or a large Monte Carlo;
- check that every live readout says something true in every state where it appears.

```bash
verify/run_all.sh                 # Python 3.9+ with numpy and scipy
```

CI runs the suites and renders both decks on every pull request. Every push to `main` that passes re-publishes the site
to GitHub Pages ([`.github/workflows/publish.yml`](.github/workflows/publish.yml)).

### Repository layout

```
index.en.qmd             English edition (teaching adaptation)
index.qmd                Spanish edition (formal, follows the original PDF)
assets/theme.scss        theme, including the teaching components (blocks, badges, pipeline, quizzes)
assets/three-scenes.js   3D scenes; the UI language follows each deck's lang attribute
assets/three-*.html      import map for three.js, the scene loader, keyboard and screen-reader helpers
code/                    runnable R scripts
data/                    real datasets used by the deck and scripts (sources in data/README.md)
verify/                  independent numerical checks of every slide (run_all.sh)
tools/                   local preview and slide-overflow check
original/                the original PDF of the talk
_quarto.yml              project config (renders both decks to _site/)
```

### Notes for editors

Conventions for both decks are in [`AGENTS.md`](AGENTS.md) and the topic files it links in
[`.claude/rules/`](.claude/rules/). They cover the shared Observable JS namespace and its per-section prefixes, the
teaching components, notation, accessibility, and how to verify a new number.

---

## Español

Presentación interactiva en [Quarto](https://quarto.org) / reveal.js de la charla
**«Inferencia causal clásica y bayesiana: identificación, estimación e incertidumbre»**
de **Jhonier Rangel y Ravi Kalia, PhD** (14 de noviembre de 2026).

**Presentación en vivo:** https://project-delphi.github.io/inferencia-causal/

### Qué incluye

- Todo el contenido de las diapositivas originales (PDF en [`original/`](original/)).
- **Simulaciones en vivo** con Observable JS: paradoja de Simpson, sesgo de selección, d-separación, laboratorio de
  estimadores (regresión / IPW / AIPW y doble robustez), RDD y ancho de banda, valor E, cobertura de intervalos de
  confianza y decisión bayesiana.
- **Escenas 3D con three.js**: red causal de portada, cirugía del grafo `do(T)` con caminos de puerta trasera, superficie
  del puntaje de propensión con pesos IPW y posterior conjugada normal en 3D.
- **Código en R y Python** (dagitty, DoWhy, MatchIt, DoubleML, grf, did, fixest, rdrobust, EValue, sensemakr, brms, PyMC,
  bartCause, CausalImpact).
- [`code/inferencia_causal.R`](code/inferencia_causal.R): script en R base, ejecutable, con MCO/FWL, g-computación, IPW,
  AIPW, emparejamiento, g-computación bayesiana y bootstrap bayesiano sobre datos simulados. Es una reimplementación
  nueva, no el archivo `inferencia_causal.R` original mencionado en el PDF.

La [edición en inglés](https://project-delphi.github.io/inferencia-causal/index.en.html) es una adaptación didáctica, no una
traducción literal. Está pensada para estudiantes avanzados de grado que se inician en la inferencia causal y sigue un
ejemplo de principio a fin (cálculos renales).

### Uso local

```bash
quarto preview index.qmd   # o: quarto render  → _site/index.html
Rscript code/inferencia_causal.R
```

Atajos: <kbd>→</kbd> avanzar, <kbd>F</kbd> pantalla completa, <kbd>M</kbd> menú, <kbd>S</kbd> vista del presentador,
<kbd>Esc</kbd> vista general. Las escenas 3D se rotan arrastrando con el ratón.

Cada `push` a `main` vuelve a publicar el sitio con GitHub Actions.
