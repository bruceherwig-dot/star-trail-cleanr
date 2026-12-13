"""The tab bar style rules must be valid CSS.

Qt printed "Could not parse stylesheet of object QTabWidget" three times at every
launch (main window and Timelapse window): the second line of the tab rule is a
plain string, not an f-string, so its closing "}}" stayed a doubled bracket.
Qt cannot read that, so the line has to end with a single "}".
"""
import re
from pathlib import Path

REPO = Path(__file__).parent.parent
SRC = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")


def test_no_plain_string_ends_a_style_rule_with_a_doubled_bracket():
    bad = []
    for n, line in enumerate(SRC.splitlines(), 1):
        s = line.strip()
        # A plain (non f) string literal holding style text and ending "}}"
        if re.match(r'^"[^"]*;\s*\}\}"\s*$', s):
            bad.append((n, s))
    assert not bad, bad


def test_the_tab_rule_lines_are_matched_pairs():
    # Every tab rule line (main window and Star Trail & Timelapse window), whatever
    # its min-width: both are 120px since 2026-12-13, so find them by pattern.
    lines = re.findall(r"font-size: 19px; font-weight: bold; border: none; min-width: \d+px;[^\n]*",
                       SRC)
    assert len(lines) >= 2, "expected the main window's and the creator window's tab rule"
    for line in lines:
        assert line.rstrip().endswith('}"'), line
        assert not line.rstrip().endswith('}}"'), line
