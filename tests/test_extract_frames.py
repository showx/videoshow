import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "extract_frames.py"
spec = importlib.util.spec_from_file_location("extract_frames", SCRIPT)
extract_frames = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract_frames)


def test_sharp_frame_scores_higher_than_blurred_frame():
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    blurred = cv2.GaussianBlur(sharp, (31, 31), 0)

    assert extract_frames.sharpness(sharp) > extract_frames.sharpness(blurred)


def test_blurry_frames_are_dropped(tmp_path):
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    blank = np.zeros_like(sharp)
    writer = cv2.VideoWriter(str(tmp_path / "cam01.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
    for frame in (sharp, blank, sharp, blank, sharp, blank):
        writer.write(frame)
    writer.release()

    count, blurry = extract_frames.extract_video(
        tmp_path / "cam01.mp4", tmp_path / "frames", fps=30.0, max_frames=None, min_sharpness=100.0
    )

    assert (count, blurry) == (3, 3)
    assert sorted(p.name for p in (tmp_path / "frames").glob("*.jpg")) == [
        "cam01_000000.jpg",
        "cam01_000002.jpg",
        "cam01_000004.jpg",
    ]


def test_main_fails_when_the_source_has_no_videos(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["extract_frames.py", "--source", str(tmp_path)])
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(SystemExit) as exc:
        extract_frames.main()

    assert "没有视频文件" in str(exc.value)


def test_main_fails_with_a_clear_message_when_the_source_does_not_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["extract_frames.py", "--source", str(tmp_path / "missing.mp4")])

    with pytest.raises(SystemExit) as exc:
        extract_frames.main()

    assert "找不到视频文件或目录" in str(exc.value)
