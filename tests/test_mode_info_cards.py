"""The TURBO and DEEP CLEAN lines each carry an "i" card (wording approved by Bruce, 2026-12-26)."""
from pathlib import Path

SRC = (Path(__file__).resolve().parent.parent / "star_trail_cleanr.py").read_text(encoding="utf-8")


def test_both_buttons_have_their_card():
    assert '"Compares each photo with the ones before and after it, and removes streaks that "' in SRC
    assert '"AI searches every photo for airplane and satellite trails and repairs them using "' in SRC
    assert "row.addWidget(_info_icon(info_text))" in SRC
