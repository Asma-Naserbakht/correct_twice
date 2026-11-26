#!/usr/bin/env python3
"""Fail if a result value was typed by hand into a section file.

Every measured quantity must reach the text through a macro from
generated/numbers.tex, so that regenerating the analysis regenerates the paper.
Design constants (grid points, budgets, figure widths, LaTeX options) are not
results and are allowed -- but only by explicit listing here, so that adding one
is a deliberate act rather than an oversight.

Usage: python check_no_hardcoded_numbers.py paper/sections
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

# Literals that are design choices or typography, not measurements.
ALLOWED = {
    # grid points and design constants, all fixed before any data was collected
    "0.01", "0.02", "0.03", "0.05", "0.075", "0.1", "0.10", "0.125",
    "0.15", "0.175", "0.2", "0.20", "1.0",
    # document version
    "1.0",
}

# Contexts in which a number is markup rather than prose.
SKIP_LINE = re.compile(
    r"\\(includegraphics|begin|end|cmidrule|multicolumn|hspace|vspace|setlength|"
    r"label|ref|cref|Cref|eqref|cite[a-z]*|input|usepackage|definecolor)\b|"
    r"^\s*%")

# The lookbehind must not exclude "-", or every negative number -- precisely the
# ones most likely to be a measured result -- passes the gate unchecked.
NUMBER = re.compile(r"(?<![A-Za-z0-9._])(-?\d+\.\d+)(?![0-9]*[A-Za-z])")


def main(root: str) -> int:
    bad = []
    for path in sorted(Path(root).glob("*.tex")):
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if SKIP_LINE.search(line):
                continue
            for m in NUMBER.finditer(line):
                if m.group(1).lstrip("-") not in ALLOWED:
                    bad.append(f"{path}:{i}: {m.group(1)}  in: {line.strip()[:88]}")
    if bad:
        print("Hand-typed numbers found in sections/. Move each to a macro in",
              "generated/numbers.tex, or add it to ALLOWED here with a reason:\n",
              file=sys.stderr)
        print("\n".join(bad), file=sys.stderr)
        return 1
    print(f"gate: no hand-typed result values in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "sections"))
