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
    for marker in ("min-width: 200px;", "min-width: 120px;"):
        i = SRC.index("font-size: 19px; font-weight: bold; border: none; " + marker)
        line = SRC[i:SRC.index("\n", i)]
        assert line.rstrip().endswith('}"'), line
        assert not line.rstrip().endswith('}}"'), line
