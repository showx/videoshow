import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "split_dataset.py"
spec = importlib.util.spec_from_file_location("split_dataset", SCRIPT)
split_dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(split_dataset)


def test_video_id_is_prefix_before_underscore():
    assert split_dataset.video_id_of("cam01_000123") == "cam01"


def test_every_split_gets_at_least_one_video():
    splits = split_dataset.split_groups(["a", "b", "c"])
    assert all(len(videos) == 1 for videos in splits.values())


def test_split_is_reproducible_with_seed():
    groups = [f"video{i}" for i in range(20)]
    assert split_dataset.split_groups(groups, seed=7) == split_dataset.split_groups(groups, seed=7)
    assert split_dataset.split_groups(groups, seed=7) != split_dataset.split_groups(groups, seed=8)


def test_too_few_videos_is_rejected():
    with pytest.raises(ValueError):
        split_dataset.split_groups(["a", "b"])


def make_pool(pool: Path):
    (pool / "images").mkdir(parents=True)
    (pool / "labels").mkdir()
    for video_id in ("cam01", "cam02", "cam03"):
        for frame in range(4):
            (pool / "images" / f"{video_id}_{frame:06d}.jpg").write_bytes(b"image")
            # 只有 cam01 的第一帧有划痕
            label = "0 0.5 0.5 0.2 0.2\n" if (video_id, frame) == ("cam01", 0) else ""
            (pool / "labels" / f"{video_id}_{frame:06d}.txt").write_text(label)


def test_frames_of_one_video_never_span_two_splits(tmp_path, monkeypatch, capsys):
    pool, out = tmp_path / "pool", tmp_path / "dataset"
    make_pool(pool)
    config = tmp_path / "data.yaml"
    config.write_text("names: {0: scratch}\n")
    monkeypatch.setattr(sys, "argv", ["split_dataset.py", "--pool", str(pool), "--out", str(out),
                                      "--config", str(config)])

    split_dataset.main()

    for split_dir in ("images", "labels"):
        location_of_video = {}
        for file in (out / split_dir).glob("*/*.jpg"):
            location_of_video.setdefault(file.name.split("_")[0], set()).add(file.parent.name)
        assert all(len(splits) == 1 for splits in location_of_video.values())
        assert {f.parent.name for f in (out / split_dir).glob("*/*")} == {"train", "val", "test"}

    assert sum(1 for _ in (out / "images").glob("*/*.jpg")) == 12
    output = capsys.readouterr().out
    assert "警告" in output  # 划痕只出现在 cam01 中，其余两个数据集没有该类别


def test_missing_label_file_is_reported(tmp_path, monkeypatch):
    pool, out = tmp_path / "pool", tmp_path / "dataset"
    make_pool(pool)
    (pool / "labels" / "cam01_000000.txt").unlink()
    monkeypatch.setattr(sys, "argv", ["split_dataset.py", "--pool", str(pool), "--out", str(out)])

    with pytest.raises(SystemExit, match="缺少标注文件"):
        split_dataset.main()
