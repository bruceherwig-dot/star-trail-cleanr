"""The TURBO and DEEP CLEAN lines each carry an "i" card (wording approved by Bruce, 2026-12-26)."""
from pathlib import Path

SRC = (Path(__file__).resolve().parent.parent / "star_trail_cleanr.py").read_text(encoding="utf-8")


def test_both_buttons_have_their_card():
    assert '"A quick and dirty approach that compares consecutive photos to remove airplane and "' in SRC
    assert '"Uses AI to identify airplane and satellite trails and fills them in with detail from "' in SRC
    assert "row.addWidget(_info_icon(info_text))" in SRC
