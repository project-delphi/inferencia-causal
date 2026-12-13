// Find slides whose content runs past the bottom of the 1280×720 canvas.
// Render with the Quarto version CI uses (tools/preview.sh), open the deck, then paste this into the browser console
// or pass it to a browser tool's "evaluate". It visits every slide synchronously (so it also works in a background
// tab, where timers are throttled) and measures the lowest visible element, in canvas pixels.
// Not counted: speaker notes, MathJax's hidden assistive markup, and the inside of closed <details> answers (open the
// answers you care about first, or pass openAnswers = true). Content ending below about 695 px meets the footer;
// past 720 it is cut off.
// It also lists OJS cells that show an error.
// If the evaluate call times out on a long deck, call window.__overflowScan(from, to) on ranges of slides.
// window.__overflowScan(from, to, true) opens every <details> answer while it measures each slide.
(() => {
  const LIMIT = 722;
  const bottom = (s) => {
    const scale = Reveal.getScale(), top = s.getBoundingClientRect().top;
    let max = 0;
    for (const e of s.querySelectorAll("*")) {
      if (e.closest("mjx-assistive-mml, aside.notes, script, style")) continue;
      if (e.closest("details:not([open])") && !e.closest("summary") && e.tagName !== "DETAILS") continue;
      const r = e.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) continue;
      const cs = getComputedStyle(e);
      if (cs.visibility === "hidden" || cs.position === "fixed") continue;
      max = Math.max(max, (r.bottom - top) / scale);
    }
    return Math.round(max);
  };
  window.__overflowScan = (from = 0, to = Infinity, openAnswers = false) => {
    const overflow = [], errors = [];
    for (const s of Reveal.getSlides().slice(from, to)) {
      const { h, v } = Reveal.getIndices(s);
      Reveal.slide(h, v);
      const opened = openAnswers ? [...s.querySelectorAll("details:not([open])")] : [];
      opened.forEach(d => { d.open = true; });
      const title = (s.querySelector("h1, h2")?.textContent ?? "").trim().replace(/\s+/g, " ").slice(0, 70);
      const b = bottom(s);
      opened.forEach(d => { d.open = false; });
      if (b > LIMIT && !s.matches("#hero")) overflow.push({ h, v: v ?? 0, bottom: b, title });
      s.querySelectorAll(".observablehq--error").forEach(e => errors.push({ h, v: v ?? 0, title, error: e.textContent.slice(0, 140) }));
    }
    console.table(overflow);
    if (errors.length) console.table(errors);
    return { slides: Reveal.getSlides().length, overflow, errors };
  };
  return window.__overflowScan();
})();
