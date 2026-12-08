import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_labels.py"
spec = importlib.util.spec_from_file_location("check_labels", SCRIPT)
check_labels = importlib.util.module_from_spec(spec)
sys.modules["check_labels"] = check_labels  # 脚本里的 dataclass 需要能通过 sys.modules 找到所在模块
spec.loader.exec_module(check_labels)

NAMES = {0: "scratch", 1: "damage", 2: "missing_part"}


def add(pool: Path, stem: str, label: str | None = "", size=(100, 50)):
    (pool / "images").mkdir(parents=True, exist_ok=True)
    (pool / "labels").mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((size[1], size[0], 3), dtype=np.uint8)).save(pool / "images" / f"{stem}.jpg")
    if label is not None:
        (pool / "labels" / f"{stem}.txt").write_text(label)


def test_clean_pool_passes_and_summarizes(tmp_path):
    for video_id in ("cam01", "cam02", "cam03"):
        add(tmp_path, f"{video_id}_000000", "0 0.5 0.5 0.2 0.2\n")
    add(tmp_path, "cam03_000001")

    report = check_labels.check_pool(tmp_path, NAMES)
    assert report.ok
    assert "图片 4 张，来自 3 段视频；标注框 3 个；无缺陷图片占 25.0%" in report.summary
    assert any("scratch 3 · damage 0 · missing_part 0" in s for s in report.summary)
    assert "图片尺寸: 100x50（4 张）" in report.summary
    assert report.warnings == ["类别 damage 没有任何标注", "类别 missing_part 没有任何标注"]


def test_broken_labels_are_reported_as_errors(tmp_path):
    add(tmp_path, "cam01_000000", "0 0.5 0.5 0.2\n")  # 字段不足
    add(tmp_path, "cam01_000001", "0 a b 0.2 0.2\n")  # 无法解析
    add(tmp_path, "cam01_000002", "7 0.5 0.5 0.2 0.2\n")  # 类别编号不在配置中
    add(tmp_path, "cam01_000003", "0.5 0.5 0.5 0.2 0.2\n")  # 类别编号必须是整数
    add(tmp_path, "cam01_000004", "0 1.5 0.5 0.2 0.2\n")  # 中心点超出 0~1
    add(tmp_path, "cam01_000005", "0 0.5 0.5 0 0.2\n")  # 宽度为 0
    add(tmp_path, "cam01_000006", None)  # 没有对应的标注文件
    add(tmp_path, "cam01_000007", "0 0.5 0.5 0.2 0.2\n")
    (tmp_path / "labels" / "cam01_000007.txt").write_bytes(b"\xff\xfe0 0.5 0.5 0.2 0.2")  # 不是 UTF-8
    (tmp_path / "images" / "cam01_000008.jpg").write_bytes(b"not an image")
    (tmp_path / "labels" / "cam01_000008.txt").write_text("")
    (tmp_path / "labels" / "orphan.txt").write_text("")

    report = check_labels.check_pool(tmp_path, NAMES)
    assert not report.ok
    reasons = " | ".join(report.errors)
    assert "第 1 行不足 5 个字段" in reasons
    assert "第 1 行无法解析" in reasons
    assert "类别编号 7 不在配置中" in reasons
    assert "第 1 行无法解析" in reasons
    assert "超出 0~1" in reasons
    assert "cam01_000006.jpg" in reasons
    assert "cam01_000007.txt" in reasons
    assert "cam01_000008.jpg" in reasons
    assert "标注文件没有对应的图片: orphan.txt" in reasons
    assert len(report.errors) == 10


def test_edge_overflow_tiny_boxes_and_few_videos_are_warnings(tmp_path):
    add(tmp_path, "cam01_000000", "0 0.9 0.5 0.3 0.2\n")  # 超出图片边缘
    add(tmp_path, "cam01_000001", "1 0.5 0.5 0.05 0.1\n")  # 100 像素宽的图片上只有 5 像素
    add(tmp_path, "cam01_000002", "2 0.5 0.5 0.2 0.2\n")  # 只出现在一段视频中

    report = check_labels.check_pool(tmp_path, NAMES)
    assert report.ok
    warnings = " | ".join(report.warnings)
    assert "1 个标注框超出图片边缘" in warnings
    assert "1 个标注框的边长不足 10 像素" in warnings
    assert "类别 missing_part 只出现在 1 段视频中" in warnings
    assert "类别 damage 没有任何标注" not in warnings


def test_mixed_image_sizes_are_summarized(tmp_path):
    add(tmp_path, "cam01_000000", size=(100, 50))
    add(tmp_path, "cam01_000001", size=(400, 400))

    report = check_labels.check_pool(tmp_path, NAMES)
    assert any("100x50（1 张），400x400（1 张）" in s for s in report.summary)
    assert any("图片尺寸相差超过 2 倍" in w for w in report.warnings)


def test_missing_label_directory_is_an_error(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "cam01_000000.jpg").write_bytes(b"image")

    report = check_labels.check_pool(tmp_path, NAMES)
    assert report.errors == [f"找不到标注目录: {tmp_path / 'labels'}"]


def test_main_exits_with_non_zero_code_on_errors(tmp_path, monkeypatch, capsys):
    add(tmp_path, "cam01_000000", "0 0.5 0.5 0.2 0.2\n")
    add(tmp_path, "cam01_000001", "bad\n")
    monkeypatch.setattr("sys.argv", ["check_labels.py", "--pool", str(tmp_path)])

    try:
        check_labels.main()
    except SystemExit as e:
        assert "发现 1 个错误" in str(e)
    else:
        raise AssertionError("有错误时应当退出")
    assert "错误: cam01_000001.txt 第 1 行不足 5 个字段" in capsys.readouterr().out
