# AGENTS.md

This file provides guidance to coding agents working in this repository.

## What this is

Two Quarto/reveal.js slide decks on causal inference, published to GitHub Pages
(project-delphi.github.io/inferencia-causal). There is no application code, test suite, or linter. "Building" means
rendering the decks; "testing" means rendering without errors and checking the slides in a browser.

- `index.qmd`: **Spanish** edition. A formal, faithful version of the original talk (`original/*.pdf`). ~1.3k lines.
- `index.en.qmd`: **English** edition. A teaching adaptation for advanced undergraduates who are new to causal inference,
  **not** a translation. ~5.6k lines, much larger than the Spanish deck. It follows one running example (Charig 1986
  kidney stones) and adds quizzes, recaps, real-world cases and speaker notes on every slide.

Don't carry English edits into the Spanish deck (or the reverse) unless asked.

## Commands

```bash
quarto preview index.en.qmd     # live-reload one deck
quarto preview index.qmd
quarto render                   # both decks → _site/ (what CI runs)
quarto render index.en.qmd      # one deck only
Rscript code/kidney_stones.R    # optional companion scripts, base R only
Rscript code/inferencia_causal.R
```

Rendering needs neither R nor Python: every `{ojs}` cell runs in the browser, and the R/Python blocks in the decks are
display-only code (in `.panel-tabset`s), not executed (`execute: echo: false`, no `{r}`/`{python}` cells).

CI (`.github/workflows/publish.yml`) runs `quarto render` with the latest Quarto on every push to `main` and deploys
`_site/` to Pages. `_site/` and `.quarto/` are gitignored; never commit them.

### Local preview quirks (Quarto 1.10 locally; CI uses 1.11.x)

- The rendered page loads MathJax 4, which crashes the reveal math plugin locally ("reading 'Config'"), so slides never
  initialize. For a local check only, replace `mathjax@4/tex-chtml.js` with `mathjax@2.7.9/MathJax.js` in
  `_site/index.en.html`.
- Re-renders can leave `_site/index.en_files/libs` without `revealjs` and `quarto-ojs`; copy them from
  `_site/index_files/libs/`.
- OJS needs HTTP: `python3 -m http.server --directory _site`.
- After edits, check slides for overflow in the browser (1280×720 canvas). A quick scan from the console: step
  through `Reveal.getSlides()` with `Reveal.slide(h, v)` and flag any section whose `scrollHeight` exceeds about 735.
  If the page renders unstyled, the theme CSS hash in `_site/index.en.html` does not match `libs/revealjs`; render
  again rather than copying libs from the Spanish deck.

## Architecture

### Observable JS (the live simulations)

- **All `{ojs}` cells in one deck share a single namespace.** Defining a name twice breaks the whole page. In the English
  deck, new variables use a per-section prefix: `fd` (foundations), `po` (potential outcomes), `gr` (graphs),
  `es` (estimation), `dz` (designs), `by` (Bayesian), `sy` (synthesis).
- Shared helpers live in the **last `{ojs}` cell of each deck** (`//| output: false`): `mulberry32` (seeded RNG), `randn`,
  `expit`, `dnorm`/`pnorm`/`qnorm`, `solveLin`, `olsFit`, `logitFit`, `debounce`, and in the English deck `roles(...)`
  (T/Y/X/U click-sorter for case slides) and `quiz(answer, correct, feedback)`. OJS cells are reactive and
  order-independent, so helpers can be used anywhere in the deck.
- Simulations use seeded RNGs so numbers are reproducible across reloads.
- Interactive widgets use buttons rather than `<select>`, so the arrow keys keep moving between slides. A small
  script in `assets/three-body.html` blurs sliders, checkboxes and radios after a mouse interaction for the same
  reason.
- Widgets in the English deck follow one pattern: a **Predict first / Try this** prompt on the slide, a readout
  (`.readout`) that says in words what the student should notice, and speaker notes with the numbers to expect.

### three.js scenes

- `assets/three-header.html` holds the import map (three@0.160.0 from jsDelivr) and loads `assets/three-scenes.js` as a
  module; `_quarto.yml` lists that JS as a resource so it is copied to `_site/`.
- Slides place a scene with `::: {.three-stage data-three="dag|propensity|bayes|adjust|rdd2"}` or
  `::: {.three-bg data-three="hero"}`. `adjust` (the 3-D cloud behind "adjusting for X") and `rdd2` (Ser Pilo
  Paga's two cutoffs) are English-deck only; `bayes` is now used only by the Spanish deck. Add a 3-D scene only when
  the idea genuinely needs three dimensions; one- and two-dimensional ideas belong in OJS. `three-scenes.js` maps those names through `FACTORIES` and runs one render loop
  that only creates and draws a scene while its slide has the `present` class (all of them in `?print-pdf` mode). A
  failing scene is disposed and replaced by an error message without stopping the others.
- The scene UI is bilingual: `LANG` comes from the page's `lang` attribute, and on-screen strings go through
  `tr(english, spanish)`. Any new UI text needs both languages.

### Styling and teaching components (`assets/theme.scss`)

Slide markup relies on classes defined there: `.block` (definition, with `data-title`), `.block .theorem`,
`.block .alert` (pitfall), `.block .intuition` (plain-language gloss), `.block .example` (running example), `{.deeper}`
on a slide title ("Going deeper · optional" badge), `{.recap}`, the `.pipeline` strip, `.readout`, and the case-slide
classes (`.case`, `.casetag`, `.realdata`, `details.answer`, `.roles*`). Add new components to the theme rather than
as inline styles.

### English deck conventions

- Structure: seven `#` sections (Foundations → Potential Outcomes → Causal Graphs → Classical Estimation → When
  Confounders Are Unobserved → Bayesian → Comparison and Takeaways), with `##` slides. Every slide has a
  `::: {.notes}` block of speaker notes; long titles get a short `data-menu-title` for the slide menu.
- Audience comes first: lead with intuition and the kidney-stones example, gloss every formula in plain words, keep to
  one idea per slide, and mark advanced material `{.deeper}`.
- One notation throughout: `P` for probability, `E[·]` with brackets, `Y(t)` for potential outcomes, subscript `i` for a
  unit, 1/0 subscripts for the arm, time in a superscript, `β_T` for a regression coefficient (`τ` is the ATE), `S` for a
  d-separation conditioning set. Where two notations mean the same thing (e.g. `do(T=1)` and `Y(1)`), say so explicitly.
- Real-world case slides: a `{.casetag}` line, a "Your turn" prompt, a `roles([...])` sorter (Foundations) or `quiz()`
  radios (Section 5 casebook), and a `<details class="answer">` whose answer opens with a **Roles.** line naming
  concrete variables for T, Y, X and U. Each X must be settled before T (otherwise it is a mediator). Every number must
  be checked against the primary source and cited in a `[...]{.realdata}` line.
