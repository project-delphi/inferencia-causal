---
name: check-deck
description: Check a deck change end to end before calling it done - render, run the verify suite, open the deck in a browser and scan every slide for overflow and broken widgets. Use after editing index.en.qmd, index.qmd, assets/ or verify/, or when the user asks to test, check or preview the slides.
---

# Check a deck change

Run the steps in order and report each result. A step that fails is a result to report, not to hide.

## 1. Numbers

```bash
verify/run_all.sh
```

It must end with `All suites passed.` For a failure:

- If the deck changed a number or a readout, update the suite's mirror and re-run.
- If the deck is wrong, fix the deck.
- Never loosen a tolerance just to make a check pass.

## 2. Render

```bash
QUARTO=/path/to/quarto-1.11.x/bin/quarto NO_SERVE=1 tools/preview.sh index.en.qmd
python3 tools/ojs-names.py              # duplicate top-level OJS names break the whole deck
```

Use CI's Quarto version (the latest 1.11.x) so maths and fonts match production; with 1.10 the slide heights are
wrong (see AGENTS.md). Read the Quarto output for warnings that mention the deck, such as unresolved cross-references, unknown classes or
a duplicate OJS name.

## 3. Browser

Serve `_site/`, for example with `python3 -m http.server 8000 --directory _site` in the background. Open
`http://localhost:8000/index.en.html` with the available browser tools, then:

1. **Console.** Check for errors. An OJS error usually shows as a red cell on its slide. A duplicate top-level name
   breaks every cell in the deck.
2. **Overflow.** Wait for `document.fonts.ready` and `MathJax.startup.promise`, then run `tools/overflow-check.js`
   through the browser tool's evaluate (in ranges, `window.__overflowScan(0, 70)` and so on, if one call times out).
   It returns every slide whose content ends below 722 px, and any OJS error. Fix each one by cutting words, moving
   detail into the notes, splitting the slide, or adding `{.smaller}`. Re-render and check again.
3. **Edited widgets.** Visit each one and move each control through its range. The readout must stay true and the
   update must feel instant.
4. **Keyboard.** The arrow keys must still change slides after you click a control.

Close any tab you opened, and stop the server.

## 4. Report

Report what passed, what you fixed, and anything you could not check (no browser tool available, for example).
