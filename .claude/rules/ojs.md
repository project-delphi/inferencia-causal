---
paths:
  - "index.en.qmd"
  - "index.qmd"
---

# Observable JS cells

## Namespace

**All `{ojs}` cells in one deck share a single namespace. Defining a name twice breaks the whole page.**

- In the English deck every new top-level name starts with its section prefix: `fd`, `po`, `gr`, `es`, `dz`, `by`
  or `sy`.
- Inside a section, give a new widget a sub-prefix (`esDr…` for doubly robust, `grMd…` for mediation) so it cannot
  clash with its neighbours.
- Before adding a name, check that it is unused:

  ```bash
  grep -nE '^(viewof )?NAME\b|^NAME =' index.en.qmd
  ```

  `python3 tools/ojs-names.py [deck.qmd]` lists every top-level name and exits non-zero on a duplicate.

- Cells are reactive and order-independent, so a cell may use a name defined further down.

## Shared helpers

The helpers live in the **last `{ojs}` cell of each deck** (`//| output: false`). Use them; don't redefine them.

| Helper | What it does |
|:--|:--|
| `mulberry32(seed)` | seeded RNG |
| `randn(rng)` | standard normal draw |
| `expit` | logistic function |
| `dnorm`, `pnorm`, `qnorm` | normal density, CDF and quantile |
| `solveLin(A, b)` | solve a linear system |
| `olsFit(X, y, w?)` | weighted least squares; rows of arrays → coefficient array |
| `logitFit(X, y)` | logistic regression by IRLS |
| `debounce(viewof x)` | for sliders that drive heavy recomputation |

The English deck also has:

- `roles(items)`: the T/Y/X/U click-sorter for case slides;
- `sortInto(items, cats)`: sort items into named categories;
- `quiz(answer, correct, feedback)`: a radio quiz.

`d3`, `Plot`, `Inputs`, `html` and `htl` come from the Observable stdlib.

`verify/deckjs.py` ports `mulberry32`, `randn`, `expit`, `pnorm`, `qnorm`, `olsFit` and `logitFit` to Python. If you
change a helper, change the port too and run `verify/run_all.sh`.

## Widgets

- **Seeded RNGs only**, so numbers are the same on every reload and match the speaker notes. A "new sample" button may
  bump the seed.
- **Never use `<select>`.** It captures the arrow keys that move between slides. Use buttons, radios, toggles or
  ranges: `Inputs.radio`, `Inputs.toggle`, `Inputs.range`, `Inputs.button`, or a row of `.es-btn` pill buttons in an
  `html` cell whose `viewof` dispatches `input` events. `assets/three-body.html` blurs sliders and radios after a click
  for the same reason.
- **Pattern:**
  1. A *Predict first / Try this* prompt on the slide.
  2. A `.readout` that says in words what to notice. It changes with the state and is never wrong in any state it
     can reach.
  3. Speaker notes with the numbers to expect.
- **Accessibility:**
  - Give every `Plot.plot({...})` an `ariaLabel` (one sentence: what the chart shows).
  - Give hand-made `<svg>`s `role="img"` and an `aria-label`. An SVG whose parts are buttons (the opening mind map)
    is `role="group"` instead, since `role="img"` hides its children from screen readers.
  - Readouts are announced automatically (`assets/three-body.html` makes their cells `aria-live`).
- **Speed:** keep each update under about 150 ms. Students run the deck on laptops and phones. Precompute what you can.
- **Axes:** label every axis in words.
- **Plot colours:**

  | Colour | Hex | Use |
  |:--|:--|:--|
  | Navy | `#14213d` | |
  | Orange | `#c8742b` | treated / accent |
  | Green | `#2e8b57` | truth / correct |
  | Red | `#d1495b` | wrong / missed |
  | Blue | `#1f5f8b` | |
  | Grey | `#9aa3b5` | context only, never the only carrier of meaning |

  Text colours are darker; see `assets.md`.
- **Readout logic:** when a readout's message depends on state, mirror that logic in the section's verify suite so
  every message is checked in the states where it appears (see `verify.md`).
