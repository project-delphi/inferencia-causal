---
paths:
  - "verify/**"
  - "data/**"
  - "code/**"
---

# Verification suite (`verify/`)

Every estimator, simulation, uncertainty calculation and number in the English deck has an independent check.
`verify/run_all.sh` runs every `[0-9][0-9]_*.py` suite and exits non-zero if any check fails. CI runs it on every pull
request and push. It needs Python 3.9+ with numpy and scipy, nothing else. Run it from anywhere.

## What a suite does

For each slide it covers, a suite:

1. **Re-derives the numbers the deck quotes**, on the slide and in the speaker notes. For a simulation, it reproduces
   what the browser computes: `deckjs.py` ports `mulberry32`/`randn`, which match the browser stream bit for bit, and
   `expit`, `pnorm`, `qnorm`, `olsFit` and `logitFit`.
2. **Checks against an independent truth**: an analytic value, exact enumeration, scipy, or a large Monte Carlo.
3. **Mirrors each readout's branching logic** and checks that each message is true in the states where it appears.
   When you change a readout in the deck, change its mirror.
4. **Checks the deck text** where wording carries a claim: read `index.en.qmd` and assert that the quoted number or
   phrase is present, or that a corrected one is gone.

Use `Checker` from `deckjs.py`:

- `C.close(label, got, want, tol)`
- `C.true(label, cond, detail)`
- `C.done()` last, which prints `-- <suite>: n/n checks passed` and exits 1 on failure.

Start each label with the slide title in brackets, e.g. `[AIPW, live · notes]`. Keep a suite under about 60 s by
vectorizing with numpy where an exact port isn't needed.

## Numbering

| Range | Covers |
|:--|:--|
| `01`–`06` | the original deck, section by section |
| `02` | the fill-in, prior/posterior predictive and staggered exercises |
| `1X` | one suite per added module (target trial emulation, experiments, mediation/discovery, DML/TMLE, heterogeneous effects, g-methods, LaLonde, capstone, opening slides, foundation models for tables) |

Name a new suite `NN_topic.py`, and import only `deckjs`, numpy, scipy and the standard library.

## Real-world numbers

- Numbers from a published study are checked against the primary source, read rather than recalled. Cite it in the
  slide's `[…]{.realdata}` line.
- If a dataset is in `data/`, the suite recomputes the deck's numbers from it.

## `data/` and `code/`

- `data/` holds small real datasets the deck or the companion scripts load. Record where each file comes from
  (package, version, URL) in `data/README.md`. List `data/` under `resources:` in `_quarto.yml` so it is published.
- `code/` holds runnable companion scripts (base R where possible). Numbers they print should match the deck.
