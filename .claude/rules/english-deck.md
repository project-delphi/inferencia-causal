---
paths:
  - "index.en.qmd"
---

# English deck (`index.en.qmd`)

## Audience and voice

Advanced undergraduates who know probability, regression and Bayes' rule but are **new to causal inference**.
Clarity comes first: the author found an earlier, heavier version "didn't go down well".

- Lead with intuition and a concrete example (the kidney stones wherever possible). Formalism comes after.
- Gloss every formula in plain words right after it. Define each term and symbol before its first use.
- One idea per slide. Plain, direct English, with no hype words.
- Mark advanced material `{.deeper}` (it adds a "Going deeper · optional" badge). The core path must still make sense
  when every `{.deeper}` slide is skipped.
- Don't turn the deck into an encyclopaedia of methods. A new method enters only where it serves a stage of the
  pipeline **Question → Estimand → Identification → Estimation → Uncertainty**. Say which stage, and link it back to
  the kidney stones or an earlier slide.

## Structure

Before the first section, the opening runs: title, motivation, **The objective**, **Course outline** (one row per
section: the question it answers, what you learn, its data), the anatomy of an analysis, **The data in this deck** (the
four real datasets, one column each: source, rows, $T$, $Y$, $X$, the question, where used), **Every method in this
deck, on one map** (the clickable mind map, `#methods-mindmap`: families by the problem they solve, colour = classical,
Bayesian or either school, size = core or optional) and **Which method when?** (the decision map, `#method-map`).
OJS widgets in the opening use the `fd` prefix. Then seven `#` sections, each with `##` slides, a pipeline strip showing
its stage, and a `{.recap}` slide:

| Section | OJS prefix |
|:--|:--|
| Foundations | `fd` |
| Potential Outcomes | `po` |
| Causal Graphs and Structural Models | `gr` |
| Classical Estimation | `es` |
| When Confounders Are Unobserved (designs) | `dz` |
| Bayesian Causal Inference | `by` |
| Comparison and Takeaways (synthesis) | `sy` |

Section 3 goes on after its recap with seven optional slides on foundation models for tables (`grTf…`). They share one toy
SCM (`grTfRun`, `grTfRows`) and must stay in order; `verify/19_foundation_models.py` checks them.

When you add, move or remove a slide, also update:

- the Course outline slide (titles must match the section titles; `verify/18_opening.py` checks);
- the section's recap;
- the Anatomy slide, if the slide adds a method;
- the mind map's `fdMmData` and the decision map (opening), "A map of the methods" and "Which estimator should you
  prefer?" (Section 7), if it adds a method or a design. The mind map's notes quote its counts; `verify/18_opening.py`
  checks each node's slide, section, school and core/optional flag against the deck, and those counts;
- the data slide and a `[Dataset N · …]{.datatag}` on its first slide, if it adds a real dataset that students analyse
  (published cases keep their `.casetag`);
- the notation appendix, if it adds a symbol;
- the References slides, if it adds a citation;
- the README section table.

## Notation (one notation, everywhere)

| Concept | Write |
|:--|:--|
| Probability | `P` (not ℙ) |
| Expectation | `\mathbb{E}[·]` with brackets in maths (plain `E[·]` in notes and readouts) |
| Potential outcomes | `Y(t)` |
| A unit | subscript `i` |
| The arm | 1/0 subscripts (`μ_1(x)`, `μ_0(x)`) |
| Time | a superscript |
| Treatment, outcome, measured pre-treatment covariates, unmeasured | `T`, `Y`, `X`, `U` |
| ATE | `τ` |
| CATE | `τ(x)` |
| Regression coefficient | `β_T` |
| Propensity score | `e(x)` |
| Outcome model | `μ_t(x) = E[Y \| T = t, X = x]` |
| d-separation conditioning set | `S` |

- Where two notations mean the same thing (for example `do(T = 1)` and `Y(1)`), say so explicitly on the slide.
- Never introduce a second symbol for an existing idea.

## Slide anatomy

- `## Title {.smaller .deeper data-menu-title="Short title"}`. Long titles get a short `data-menu-title` for the
  slide menu.
- Use theme components rather than inline styles (see `assets.md`):
  - `.block` definitions, `.theorem`, `.alert` pitfalls, `.intuition` plain-language glosses, `.example`;
  - `.readout`;
  - `[…]{.realdata}` source lines;
  - `<details class="answer">` hidden answers.
- **Every slide has a `::: {.notes}` block.** It says what to say, what to ask the room, and, for a live widget, the
  numbers to expect at the default and the suggested settings.
- Live widgets follow `ojs.md`: a *Predict first / Try this* prompt, a `.readout` in words, and the numbers in the notes.
- Exercises should make students decide: which variable to adjust for, which design fits, which assumption fails,
  which prior is defensible. A quiz with an obvious answer teaches little.
- The canvas is 1280×720. With `{.smaller}`, a two-column slide holds one plot of about 300–360 px plus controls and a
  short readout in one column, and 8–10 short lines in the other. When in doubt, cut words, not font size.

## Real-world case slides

- Each case slide has:
  - a `{.casetag}` line;
  - a *Your turn* prompt;
  - a `roles([...])` sorter (Foundations) or `quiz()` radios (Section 5 casebook);
  - a `<details class="answer">`.
- The answer opens with a **Roles.** line that names concrete variables for T, Y, X and U.
- Each X must be settled before T. Otherwise it is a mediator: BMI and calories are typical traps.
- Every number comes from the primary source, read rather than recalled. Cite it in a `[…]{.realdata}` line.
- If you cannot verify a number, leave it out.

## Don't

- Don't carry edits into the Spanish deck (`index.qmd`) unless asked.
- Don't add `{r}`/`{python}` cells. Code in the deck is display-only, in `.panel-tabset`s.
