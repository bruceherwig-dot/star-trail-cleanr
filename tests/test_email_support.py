"""Email Support in Settings: the newest logs go with the note, and the person is
always told whether it sent (2026-12-30)."""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from modules import support_report as sr


def test_the_newest_log_of_each_kind_is_gathered():
    with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as app:
        for i, name in enumerate(("star_log_1.txt", "star_log_2.txt", "turbo_log_1.txt")):
            p = os.path.join(ws, name)
            open(p, "w").write(name)
            os.utime(p, (1000 + i, 1000 + i))
        sr.write_job_log(ws, "timelapse", "finished", ["line"])
        sr.write_job_log(ws, "startrail", "did not finish", [])
        open(os.path.join(app, "app_errors.log"), "w").write("x" * 400_000)
        logs = {l["name"].split("_log_")[0]: l for l in sr.gather_logs([ws], app_dir=app)}
        assert logs["star"]["name"] == "star_log_2.txt"
        assert {"turbo", "timelapse", "startrail", "app_errors.log"} <= set(logs)
        assert len(logs["app_errors.log"]["text"]) == 150_000      # only the end of a long one


def test_a_note_that_cannot_be_sent_is_not_reported_as_sent():
    real = sr.ENDPOINT, sr.usage_report._get_secret
    sr.ENDPOINT, sr.usage_report._get_secret = "http://127.0.0.1:9/none", lambda: "k"
    try:
        assert sr.send("a@b.co", "hello", {}, []) is False
    finally:
        sr.ENDPOINT, sr.usage_report._get_secret = real


def test_the_settings_box_checks_the_address_and_keeps_the_note_on_failure():
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    import star_trail_cleanr as S
    with tempfile.TemporaryDirectory() as d:
        real = S.SETTINGS, sr.send, sr.gather_logs
        S.SETTINGS = QSettings(os.path.join(d, "s.ini"), QSettings.IniFormat)
        sent = []
        sr.send = lambda *a: sent.append(a) or False
        sr.gather_logs = lambda folders: []
        try:
            w = S.MainWindow()
            assert w._support_section.isHidden() is (not w.EMAIL_SUPPORT_READY)
            w._support_note.setPlainText("It missed a trail")
            w._support_from.setText("not an address")
            w._send_support()
            assert not sent and "email address" in w._support_status.text()
            w._support_from.setText("a@b.co")
            w._send_support()
            end = time.time() + 5
            while not w._support_btn.isEnabled() and time.time() < end:
                app.processEvents()
                time.sleep(0.02)
            assert sent and "Your note is still here" in w._support_status.text()
            assert w._support_note.toPlainText() == "It missed a trail"
            w._on_support_sent(True)
            assert w._support_note.toPlainText() == "" and "Sent" in w._support_status.text()
        finally:
            S.SETTINGS, sr.send, sr.gather_logs = real
