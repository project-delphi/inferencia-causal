# AGENTS.md

Guidance for coding agents in this repository. Keep this file short: detailed conventions live in
[`.claude/rules/`](.claude/rules/). Read the rule file for the files you are editing; Claude Code loads them
automatically when it opens a matching file.

| Rule file | Read it when you edit |
|:--|:--|
| [`english-deck.md`](.claude/rules/english-deck.md) | `index.en.qmd`: audience, structure, notation, slide anatomy, case slides |
| [`spanish-deck.md`](.claude/rules/spanish-deck.md) | `index.qmd` |
| [`ojs.md`](.claude/rules/ojs.md) | any `{ojs}` cell in either deck: namespace, prefixes, helpers, widget pattern |
| [`verify.md`](.claude/rules/verify.md) | `verify/`, `data/`, or any number shown on a slide or in speaker notes |
| [`assets.md`](.claude/rules/assets.md) | `assets/`: theme components, three.js scenes, accessibility |

## What this is

Two Quarto/reveal.js slide decks on causal inference, published to GitHub Pages
(project-delphi.github.io/inferencia-causal). There is no application code.

- `index.qmd`: the **Spanish** edition, a formal and faithful version of the original talk (`original/*.pdf`).
- `index.en.qmd`: the **English** edition, a teaching adaptation for advanced undergraduates who are new to causal
  inference. It is **not** a translation and is several times longer: seven sections, one running example (Charig 1986
  kidney stones), live simulations, quizzes, real-world cases and speaker notes on every slide.

Don't carry English edits into the Spanish deck (or the reverse) unless asked.

## Commands

```bash
quarto preview index.en.qmd     # live-reload one deck (math is broken locally; see below)
quarto render                   # both decks → _site/ (what CI runs)
tools/preview.sh [deck.qmd]     # render, fix the local-preview quirks, serve _site/ on :8000
python3 tools/ojs-names.py      # list duplicate top-level OJS names (a duplicate breaks the whole deck)
verify/run_all.sh               # every numerical check (Python 3.9+, numpy, scipy); must pass
Rscript code/kidney_stones.R    # companion scripts, base R only
```

Rendering needs neither R nor Python: `{ojs}` cells run in the browser and the R/Python blocks in the decks are
display-only (`execute: echo: false`, no `{r}`/`{python}` cells).

**Local preview.** CI uses the latest Quarto 1.11.x, which loads MathJax 4. **Check slide heights with that version**
(`QUARTO=/path/to/quarto-1.11.x/bin/quarto tools/preview.sh`; the macOS tarball from the Quarto releases page runs
without installing). Quarto 1.10 is wrong for this: its MathJax 4 page stops the slides from starting, so
`tools/preview.sh` swaps in MathJax 2, which sets maths smaller than production does. A 1.10 re-render can also drop
`revealjs`/`quarto-ojs` from a deck's `libs/`; the script re-renders when it does. OJS needs HTTP, not `file://`.
The English deck keeps maths at the text's size (`assets/mathjax-config.html`); without it MathJax 4 scales maths up
13 % to match Source Sans 3's x-height and slides overflow.

**Slide overflow.** The canvas is 1280×720 and the footer starts at about 695 px. After any slide edit, open the deck
and run [`tools/overflow-check.js`](tools/overflow-check.js) in the console (or a browser tool's evaluate). It lists
every slide whose lowest visible element ends below 722 px, and any OJS cell showing an error. Fix each one: cut words,
move detail to the notes, split the slide, or add `{.smaller}`.

## Definition of done for a deck change

1. `quarto render` finishes without warnings about the deck.
2. `verify/run_all.sh` passes. New or changed numbers have checks (see `verify.md`).
3. No slide overflows, and the edited widgets respond in the browser.
4. English deck, substantive teaching edits: run the student-persona review
   ([`.claude/skills/student-review/SKILL.md`](.claude/skills/student-review/SKILL.md)) and fix its must-fixes.

The whole checklist is [`.claude/skills/check-deck/SKILL.md`](.claude/skills/check-deck/SKILL.md) (`/check-deck`
in Claude Code).

## Layout

```
index.en.qmd, index.qmd   the two decks
assets/                   theme.scss (teaching components), three-scenes.js (3-D scenes), three-*.html (loaders)
code/                     runnable companion scripts (R)
data/                     small real datasets the deck and scripts load (listed as resources in _quarto.yml)
verify/                   independent Python checks of every estimator, simulation and number (run_all.sh)
tools/                    preview.sh, overflow-check.js, ojs-names.py
original/                 PDF of the original talk
```

## CI and git

`.github/workflows/publish.yml` runs `verify/run_all.sh` and `quarto render` on every pull request and every push to
`main`. Pushes to `main` that pass both deploy `_site/` to Pages. `_site/` and `.quarto/` are gitignored: never
commit them. A new top-level file the deck loads at runtime (data, scripts) must be listed under `resources:` in
`_quarto.yml`, or it is missing from the site.
