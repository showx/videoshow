"""训练前检查标注数据，尽早发现会让训练失败或让评估结果失真的问题。

检查 <pool>/images 与 <pool>/labels（YOLO 格式，无缺陷的图片对应空文件）：
- 错误：缺少或多余的标注文件、无法读取的图片或标注、字段不足、类别编号不在配置中、坐标超出 0~1
- 警告：标注框超出图片边缘、边长过小、类别没有样本或只出现在少于 3 段视频中、图片尺寸不一致

有错误时退出码为 1，可以直接接在训练之前。
"""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
MIN_VIDEOS_PER_CLASS = 3  # 少于 3 段时，train/val/test 中至少有一个数据集没有该类别
TINY_BOX_PIXELS = 10
MAX_LISTED = 20


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def check_pool(pool: Path, names: dict[int, str]) -> Report:
    images_dir = pool / "images" if (pool / "images").is_dir() else pool
    labels_dir = pool / "labels"
    report = Report()
    errors, summary = report.errors, report.summary
    edge_overflow = 0
    tiny_boxes = 0

    if not labels_dir.is_dir():
        errors.append(f"找不到标注目录: {labels_dir}")
        return report
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        errors.append(f"{images_dir} 中没有图片")
        return report
    image_stems = {p.stem for p in images}
    for label in sorted(labels_dir.glob("*.txt")):
        if label.stem not in image_stems:
            errors.append(f"标注文件没有对应的图片: {label.name}")

    class_boxes: Counter = Counter()
    videos_with_class: dict[int, set[str]] = defaultdict(set)
    sizes: Counter = Counter()
    box_count = 0
    negative_images = 0
    checked = 0
    for image in images:
        label = labels_dir / f"{image.stem}.txt"
        if not label.is_file():
            errors.append(f"图片缺少标注文件: {image.name}（无缺陷的图片也需要一个空的 txt 文件）")
            continue
        try:
            with Image.open(image) as img:
                width, height = img.size
        except OSError as e:
            errors.append(f"图片无法读取: {image.name}（{e}）")
            continue
        try:
            text = label.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            errors.append(f"标注文件无法读取: {label.name}（{e}）")
            continue
        checked += 1
        sizes[f"{width}x{height}"] += 1
        video_id = image.stem.split("_", 1)[0]

        for number, line in enumerate(text.splitlines(), 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 5:
                errors.append(f"{label.name} 第 {number} 行不足 5 个字段: {line}")
                continue
            try:
                cls = int(parts[0])
                x, y, w, h = (float(v) for v in parts[1:5])
            except ValueError:
                errors.append(f"{label.name} 第 {number} 行无法解析: {line}")
                continue
            if cls not in names:
                errors.append(f"{label.name} 第 {number} 行的类别编号 {cls} 不在配置中")
                continue
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(w) and math.isfinite(h)):
                errors.append(f"{label.name} 第 {number} 行的坐标不是有效数字: {line}")
                continue
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                errors.append(f"{label.name} 第 {number} 行的中心点或宽高超出 0~1: {line}")
                continue
            # 中心点和宽高合法时，框最多越出一半宽高；容许 1% 的取整误差
            if x - w / 2 < -0.01 or y - h / 2 < -0.01 or x + w / 2 > 1.01 or y + h / 2 > 1.01:
                edge_overflow += 1
            if w * width < TINY_BOX_PIXELS or h * height < TINY_BOX_PIXELS:
                tiny_boxes += 1
            box_count += 1
            class_boxes[cls] += 1
            videos_with_class[cls].add(video_id)
        if not text.strip():
            negative_images += 1

    videos = {p.stem.split("_", 1)[0] for p in images}
    negative_ratio = negative_images / checked if checked else 0
    summary.append(f"图片 {checked} 张，来自 {len(videos)} 段视频；标注框 {box_count} 个；"
                   f"无缺陷图片占 {negative_ratio:.1%}")
    summary.append("各类标注框: " + " · ".join(f"{name} {class_boxes[cls]}" for cls, name in names.items()))
    summary.append("图片尺寸: " + "，".join(f"{size}（{count} 张）" for size, count in sizes.most_common()))

    if edge_overflow:
        report.warnings.append(f"{edge_overflow} 个标注框超出图片边缘，训练时会被截断")
    if tiny_boxes:
        report.warnings.append(f"{tiny_boxes} 个标注框的边长不足 {TINY_BOX_PIXELS} 像素，"
                               "缩小到训练尺寸后可能难以检出")
    for cls, name in names.items():
        if not class_boxes[cls]:
            report.warnings.append(f"类别 {name} 没有任何标注")
        elif len(videos_with_class[cls]) < MIN_VIDEOS_PER_CLASS:
            report.warnings.append(f"类别 {name} 只出现在 {len(videos_with_class[cls])} 段视频中，"
                                   f"少于 {MIN_VIDEOS_PER_CLASS} 段时划分数据集后会有某个数据集缺少该类别")
    areas = [int(size.split("x")[0]) * int(size.split("x")[1]) for size in sizes]
    if len(sizes) > 1 and max(areas) > 2 * min(areas):
        report.warnings.append("图片尺寸相差超过 2 倍，小图上的缺陷缩小到训练尺寸后可能无法辨认")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="训练前检查标注数据")
    parser.add_argument("--pool", type=Path, default=Path("data/pool"), help="标注好的数据目录")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"), help="类别配置")
    args = parser.parse_args()
    names = yaml.safe_load(args.config.read_text(encoding="utf-8"))["names"]

    report = check_pool(args.pool, names)
    for line in report.summary:
        print(line)
    for kind, lines in (("警告", report.warnings), ("错误", report.errors)):
        for line in lines[:MAX_LISTED]:
            print(f"{kind}: {line}")
        if len(lines) > MAX_LISTED:
            print(f"{kind}: 其余 {len(lines) - MAX_LISTED} 条省略")
    if not report.ok:
        raise SystemExit(f"发现 {len(report.errors)} 个错误，请修正后再划分数据集和训练")
    print("检查通过")


if __name__ == "__main__":
    main()
