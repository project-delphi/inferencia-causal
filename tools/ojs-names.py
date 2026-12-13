#!/usr/bin/env python3
"""List top-level OJS cell names in a deck and report any defined twice (OJS fails at runtime on duplicates).
Usage: tools/ojs-names.py [index.en.qmd]"""
import re, sys, collections
path = sys.argv[1] if len(sys.argv) > 1 else "index.en.qmd"
lines = open(path).read().split("\n")
names, inside, depth = collections.defaultdict(list), False, 0
for i, l in enumerate(lines, 1):
    if re.match(r"^```\{ojs", l):
        inside, depth = True, 0
        continue
    if inside and l.startswith("```"):
        inside = False
        continue
    if not inside:
        continue
    if depth == 0:
        m = re.match(r"^(?:viewof\s+|mutable\s+)?([A-Za-z_$][\w$]*)\s*=(?!=)", l) or re.match(r"^(?:async\s+)?function\*?\s+([A-Za-z_$][\w$]*)", l)
        if m:
            names[m.group(1)].append(i)
    code = re.sub(r"`[^`]*`|\"[^\"]*\"|'[^']*'|//.*", "", l)
    depth += code.count("{") + code.count("(") + code.count("[") - code.count("}") - code.count(")") - code.count("]")
    depth = max(depth, 0)
dups = {k: v for k, v in names.items() if len(v) > 1}
print(f"{len(names)} top-level OJS names in {path}")
for k, v in sorted(dups.items()):
    print(f"DUPLICATE {k}: lines {v}")
sys.exit(1 if dups else 0)
