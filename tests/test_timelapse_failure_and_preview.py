"""A failed timelapse leaves no half-made video behind, and the preview picture
comes from the video named under it, not from the chosen photos (2026-12-30)."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _panel(folder, value):
    import cv2
    import numpy as np
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import star_trail_cleanr as S
    for i in range(3):
        cv2.imwrite(os.path.join(folder, f"IMG_{i:03d}.jpg"),
                    np.full((120, 160, 3), value, np.uint8))
    return S, S.TimelapsePanel(folder, None, None)


def test_a_failed_render_deletes_its_half_made_video():
    from PySide6.QtCore import QProcess
    with tempfile.TemporaryDirectory() as d:
        S, t = _panel(d, 0)
        t._out_path = os.path.join(d, "STC_timelapse_half.mp4")
        open(t._out_path, "wb").write(b"half a video")
        t._render_cancelled, t._out_tail = False, []
        real = S._log_app_error
        S._log_app_error = lambda *a, **k: None
        try:
            t._on_proc_finished(1, QProcess.NormalExit)
        finally:
            S._log_app_error = real
        assert not os.path.exists(t._out_path)


def test_the_preview_is_a_picture_from_the_video():
    import cv2
    import numpy as np
    with tempfile.TemporaryDirectory() as d:
        _, t = _panel(d, 0)                 # the photos are black
        video = os.path.join(d, "STC_timelapse_x.mp4")
        w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 24, (160, 120))
        for _i in range(5):
            w.write(np.full((120, 160, 3), 200, np.uint8))   # the video is bright
        w.release()
        t._play_path = video
        t._set_poster()
        assert t._poster.pixmap().toImage().pixelColor(
            t._poster.pixmap().width() // 8, t._poster.pixmap().height() // 8).red() > 150
