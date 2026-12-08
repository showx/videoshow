"""把标注好的数据按视频分组划分为 train/val/test。

输入目录结构（标注文件为 YOLO 格式，与图片同名；无缺陷的图片对应空文件）：
    <pool>/images/<video_id>_<帧序号>.jpg
    <pool>/labels/<video_id>_<帧序号>.txt

同一 video_id 的所有帧只会进入同一个数据集，避免同一段视频的画面同时出现在训练集和验证集，
导致评估结果虚高。
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLIT_RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}


def video_id_of(stem: str) -> str:
    return stem.split("_", 1)[0]


def split_groups(group_ids, ratios=SPLIT_RATIOS, seed=0) -> dict[str, list[str]]:
    ids = sorted(group_ids)
    random.Random(seed).shuffle(ids)
    n = len(ids)
    if n < len(ratios):
        raise ValueError(f"至少需要 {len(ratios)} 段视频，当前只有 {n} 段")

    n_train = max(1, round(n * ratios["train"]))
    n_val = max(1, round(n * ratios["val"]))
    if n_train + n_val >= n:  # 保证 test 至少有一段视频
        n_train = n - n_val - 1
    return {"train": ids[:n_train], "val": ids[n_train : n_train + n_val], "test": ids[n_train + n_val :]}


def main() -> None:
    parser = argparse.ArgumentParser(description="按视频分组划分数据集")
    parser.add_argument("--pool", type=Path, default=Path("data/pool"), help="标注好的数据目录")
    parser.add_argument("--out", type=Path, default=Path("data/dataset"), help="输出的数据集目录")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"), help="类别配置")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    images_dir, labels_dir = args.pool / "images", args.pool / "labels"
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    missing = [p.name for p in images if not (labels_dir / f"{p.stem}.txt").is_file()]
    if missing:
        raise SystemExit(
            f"有 {len(missing)} 张图片缺少标注文件，例如 {missing[:3]}。无缺陷的图片也需要一个空的 txt 文件。"
        )

    groups: dict[str, list[Path]] = {}
    for image in images:
        groups.setdefault(video_id_of(image.stem), []).append(image)
    splits = split_groups(groups, seed=args.seed)
    names = yaml.safe_load(args.config.read_text(encoding="utf-8"))["names"]

    # 旧的划分结果会导致重复样本，先清掉
    shutil.rmtree(args.out / "images", ignore_errors=True)
    shutil.rmtree(args.out / "labels", ignore_errors=True)

    distribution: dict[str, Counter] = {}
    for split, video_ids in splits.items():
        counts: Counter = Counter()
        for video_id in video_ids:
            for image in groups[video_id]:
                label = labels_dir / f"{image.stem}.txt"
                (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
                (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)
                shutil.copy2(image, args.out / "images" / split / image.name)
                shutil.copy2(label, args.out / "labels" / split / label.name)

                classes = [int(line.split()[0]) for line in label.read_text().splitlines() if line.strip()]
                counts.update(names[c] for c in classes)
                if not classes:
                    counts["<无缺陷>"] += 1
        distribution[split] = counts
        print(
            f"{split}: {len(video_ids)} 段视频，{sum(len(groups[v]) for v in video_ids)} 张图片，"
            f"缺陷分布 {dict(counts)}"
        )

    for split in ("val", "test"):
        absent = [c for c in names.values() if not distribution[split][c]]
        if absent:
            print(f"警告: {split} 中没有以下类别的样本，无法评估这些类别: {absent}")
    print(f"数据集已生成: {args.out.resolve()}")


if __name__ == "__main__":
    main()
