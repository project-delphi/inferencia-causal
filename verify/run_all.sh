#!/usr/bin/env bash
# Run every verification suite in this folder; exit non-zero if any check fails.
# Usage: cd verify && ./run_all.sh        (Python 3.9+ with numpy and scipy)
set -u
cd "$(dirname "$0")"
failed=()
logs=$(mktemp -d "${TMPDIR:-/tmp}/verify.XXXXXX")   # one log folder per run, so concurrent runs cannot mix logs
for f in [0-9][0-9]_*.py; do
  start=$(date +%s)
  if python3 "$f" > "$logs/${f%.py}.log" 2>&1; then status=ok; else status=FAILED; failed+=("$f"); fi
  summary=$(grep -E '^-- ' "$logs/${f%.py}.log" | tail -1)
  printf '%-48s %-7s %4ss  %s\n' "$f" "$status" "$(( $(date +%s) - start ))" "$summary"
done
if [ ${#failed[@]} -gt 0 ]; then
  echo; for f in "${failed[@]}"; do echo "== $f"; grep -E '^(FAIL|Traceback|  File|[A-Za-z]*Error)' "$logs/${f%.py}.log" | head -20; done
  echo; echo "Full logs: $logs"
  exit 1
fi
rm -rf "$logs"
echo "All suites passed."
