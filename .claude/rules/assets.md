---
paths:
  - "assets/**"
---

# Assets: theme, 3-D scenes, accessibility

## Theme (`assets/theme.scss`)

Slides use the classes defined here. Add new components to the theme, not as inline styles, and prefix a widget's
classes with its OJS prefix (`.po-fill-…`).

| Class | Use |
|:--|:--|
| `.block` (with `data-title`) | definition |
| `.block .theorem` | theorem |
| `.block .alert` | pitfall |
| `.block .intuition` | plain-language gloss |
| `.block .example` | running example |
| `{.deeper}` on a slide title | "Going deeper · optional" badge |
| `{.recap}` | section recap |
| `.pipeline` | the pipeline strip |
| `.readout` | live-widget text |
| `.case`, `.casetag`, `.realdata`, `details.answer`, `.roles*` | real-world case slides |
| `.es-btns`, `.es-btn`, `.es-btn.on` | pill buttons |
| `.datatag` | "Dataset N · …" pill where one of the four real datasets first appears |
| `.intro-map`, `.intro-q`, `.intro-yes`, `.intro-a`, `.intro-eg`, `.intro-no`, `.intro-head` | the opening "Which method when?" map (`.span4` on a question and its "yes" spans four answers) |
| `.intro-data`, `.intro-badge` | the opening data table; an inline copy of the "Going deeper" badge |
| `.fd-mm`, `.fd-mm-map`, `.fd-mm-bar`, `.fd-mm-key`, `.fd-mm-node`, `.fd-mm-readout`, `.fd-mm-tag`, `.fd-mm-C/B/I` | the opening mind map (`viewof fdMm`); its SVG is `role="group"` because its nodes are buttons |
| `.grTf` on a slide title; `.grTf-tab`, `.grTf-key`, `.grTf-net`, … | the seven foundation-model slides at the end of Section 3: small context/query tables, compact reference tables, the weights panel |

**Colour contrast (WCAG AA):** text needs at least 4.5:1 against its background, and graphics that carry meaning at
least 3:1.

| Use | Colour | Contrast |
|:--|:--|:--|
| Accent text and links (`$accent-text`) | `#a95c16` | 4.76:1 |
| Red text | `#b8303f` | |
| Green text | `#24764a` | |

The lighter plot colours (`#c8742b`, `#d1495b`, `#2e8b57`) are for marks only, never for text. Keep the
`:focus-visible` outlines: keyboard users need them.

## three.js scenes (`assets/three-scenes.js`)

- **Loading.** `assets/three-header.html` holds the import map (three@0.160.0 from jsDelivr) and loads the scenes as
  a module. `_quarto.yml` lists `three-scenes.js` as a resource.
- **Placing a scene.** A slide uses `::: {.three-stage data-three="NAME"}` or `::: {.three-bg data-three="hero"}`.
  `FACTORIES` maps the names `hero`, `dag`, `propensity`, `bayes`, `adjust` and `rdd2` to scenes. `adjust` and `rdd2`
  are English-only; `bayes` is Spanish-only.
- **Render loop.** One loop builds and draws a scene only while its slide has the `present` class (all scenes in
  `?print-pdf`). A scene that throws is disposed and replaced by an error message; the others keep running.
- **When to add one.** Only when the idea genuinely needs three dimensions. One- and two-dimensional ideas belong in OJS.
- **Language.** The UI is bilingual: `LANG` comes from the page's `lang`, and every on-screen string goes through
  `tr(english, spanish)`.
- **Accessibility.**
  - Each scene has a bilingual entry in `DESCRIPTIONS`; the canvas gets `role="img"` and that `aria-label`.
  - Under `prefers-reduced-motion`, the `hero` and `dag` animations stand still and slide transitions are off
    (`three-body.html`).

## `assets/three-body.html`

This file holds small page-level scripts:

- it blurs sliders, checkboxes and radios after a mouse interaction, so the arrow keys keep changing slides;
- it makes OJS readout cells `aria-live="polite"`;
- it turns transitions off under reduced motion.
