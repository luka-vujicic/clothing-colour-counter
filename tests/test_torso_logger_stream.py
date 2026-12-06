import csv
from datetime import datetime

import numpy as np
import pytest

from colour_counter.logger import ColourVoteLogger
from colour_counter.report import format_table, load_counts, save_chart
from colour_counter.stream import LatestFrameStream
from colour_counter.torso import crop, torso_box


def person_keypoints(ls=(100, 100), rs=(200, 100), lh=(110, 300), rh=(190, 300)):
    kp = np.zeros((17, 2), np.float32)
    kp[5], kp[6], kp[11], kp[12] = ls, rs, lh, rh
    return kp


def test_torso_box_is_shrunk_inside_shoulders_and_hips():
    box = torso_box(person_keypoints(), (480, 640, 3))
    assert box == (120, 140, 180, 260)


def test_torso_box_rejects_missing_or_unsure_keypoints():
    assert torso_box(person_keypoints(ls=(0, 0)), (480, 640, 3)) is None
    conf = np.ones(17)
    conf[11] = 0.2
    assert torso_box(person_keypoints(), (480, 640, 3), conf) is None
    assert torso_box(person_keypoints(rs=(105, 100), rh=(112, 300), lh=(108, 300)), (480, 640, 3)) is None  # too thin
    assert torso_box(np.zeros((5, 2)), (480, 640, 3)) is None


def test_crop():
    frame = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3)
    assert crop(frame, (10, 20, 30, 50)).shape == (30, 20, 3)
    assert crop(frame, None) is None


def test_logger_counts_each_person_once(tmp_path):
    log = tmp_path / "log.csv"
    lg = ColourVoteLogger(log, required_votes=3, clock=lambda: datetime(2026, 1, 1, 12, 0))
    assert lg.trial_id == 1
    assert lg.update(7, "other") == ("analysing...", False)
    assert lg.update(7, "blue") == ("voting 1/3", False)
    lg.update(7, "green")
    assert lg.update(7, "blue") == ("blue", True)
    assert lg.update(7, "red") == ("blue", True)  # already counted
    for _ in range(3):
        lg.update(8, "red")
    assert lg.counts() == {"blue": 1, "red": 1}
    rows = list(csv.DictReader(log.open()))
    assert [r["shirt_color"] for r in rows] == ["blue", "red"]
    assert rows[0]["timestamp"] == "2026-01-01 12:00:00"
    # a new run continues the trial numbering
    assert ColourVoteLogger(log).trial_id == 2


def test_report(tmp_path):
    log = tmp_path / "log.csv"
    log.write_text("trial_id,timestamp,track_id,shirt_color\n1,t,1,blue\n1,t,2,black\n2,t,1,blue\n")
    per_trial = load_counts(log)
    assert per_trial[1]["blue"] == 1 and per_trial[2]["blue"] == 1
    table = format_table(per_trial)
    assert "all" in table and table.splitlines()[0].split() == ["trial", "black", "blue", "total"]
    save_chart(per_trial, tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 1000


def test_stream_reads_a_video_file_and_ends(tmp_path):
    import cv2

    path = str(tmp_path / "clip.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(5):
        out.write(np.full((48, 64, 3), i * 40, np.uint8))
    out.release()
    s = LatestFrameStream(path, realtime=False).start()
    frames = 0
    while True:
        ok, frame = s.read()
        if not ok:
            break
        frames += 1
    s.stop()
    assert frames == 5
    with pytest.raises(ConnectionError):
        LatestFrameStream(str(tmp_path / "missing.mp4"))
