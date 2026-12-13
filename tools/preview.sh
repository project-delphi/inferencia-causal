#!/usr/bin/env bash
# Render the decks and serve _site/ for a local check in the browser.
#
#   tools/preview.sh                 render both decks, then serve on http://localhost:8000
#   tools/preview.sh index.en.qmd    render one deck only
#   NO_SERVE=1 tools/preview.sh      render and patch, but do not start a server
#   PORT=8123 tools/preview.sh       serve on another port
#   QUARTO=~/opt/quarto-1.11.9/bin/quarto tools/preview.sh   use another Quarto (e.g. CI's version)
#
# Use the Quarto version CI uses (the latest 1.11.x) whenever you check slide heights: it loads MathJax 4 and the
# theme exactly as the published site does. Older versions render maths and fonts differently, so a slide that
# fits locally can overflow in production.
# With Quarto 1.10 the script works around two quirks (1.11.x needs neither):
#   1. The page loads MathJax 4, which crashes reveal's math plugin, so the slides never start.
#      The script points the local copy at MathJax 2.7.9. Only files in _site/ change.
#   2. A re-render can leave a deck's libs/ without revealjs or quarto-ojs, or reference a theme
#      CSS file that is not there. The script checks for both and renders once more if needed.
# OJS cells need HTTP (not file://), hence the server.
set -euo pipefail
cd "$(dirname "$0")/.."

targets=("$@")
q=${QUARTO:-quarto}
render() { if [ ${#targets[@]} -eq 0 ]; then "$q" render; else for t in "${targets[@]}"; do "$q" render "$t"; done; fi; }

# Decks to check: the ones rendered, or both.
decks=()
if [ ${#targets[@]} -eq 0 ]; then decks=(index index.en); else for t in "${targets[@]}"; do decks+=("${t%.qmd}"); done; fi

broken() {
  local d html css missing=()
  for d in "${decks[@]}"; do
    html="_site/$d.html"
    [ -f "$html" ] || { missing+=("$html"); continue; }
    for lib in revealjs quarto-ojs; do [ -d "_site/${d}_files/libs/$lib" ] || missing+=("_site/${d}_files/libs/$lib"); done
    css=$(grep -o 'quarto-[a-f0-9]*\.css' "$html" | head -1 || true)
    if [ -n "$css" ] && [ ! -f "_site/${d}_files/libs/revealjs/dist/theme/$css" ]; then missing+=("$css"); fi
  done
  [ ${#missing[@]} -gt 0 ] && { printf 'missing: %s\n' "${missing[@]}" >&2; return 0; }
  return 1
}

render
if broken; then echo "Rendering again to restore missing files…" >&2; render; fi
if broken; then echo "Still missing files after a second render; delete _site/ and try again." >&2; exit 1; fi

case "$("$q" --version)" in
  1.10.*)
    for d in "${decks[@]}"; do
      sed -i.bak 's#mathjax@4/tex-chtml\.js#mathjax@2.7.9/MathJax.js#' "_site/$d.html" && rm -f "_site/$d.html.bak"
    done
    echo "Patched MathJax 4 → 2.7.9 in _site/ (local Quarto 1.10 only)."
    echo "WARNING: slide heights here differ from production (MathJax 2, not 4). Check overflow with Quarto 1.11.x." >&2 ;;
esac

[ "${NO_SERVE:-}" = 1 ] && exit 0
port=${PORT:-8000}
echo "Serving _site/ at http://localhost:$port/index.en.html (Ctrl-C to stop)"
exec python3 -m http.server "$port" --directory _site
