"""训练缺陷检测模型。"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


def resolve_data_yaml(data_yaml: Path) -> Path:
    """把 data.yaml 里的相对路径转成绝对路径，并在数据集目录下生成可直接使用的 data.yaml。"""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = (data_yaml.parent / cfg["path"]).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"数据集目录不存在: {root}。请先运行 scripts/split_dataset.py 生成数据集。")
    cfg["path"] = str(root)
    resolved = root / "data.yaml"
    resolved.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="训练缺陷检测模型")
    parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"), help="数据集配置")
    parser.add_argument("--model", default="yolo11n.pt", help="预训练权重")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--name", default="defect", help="本次训练的名称，结果保存在 models/runs/<name>")
    args = parser.parse_args()

    data = resolve_data_yaml(args.data)
    model = YOLO(args.model)
    # 相对路径会被 Ultralytics 放到它自己的 runs 目录下，这里用绝对路径固定到项目的 models/runs
    project = Path(__file__).resolve().parents[2] / "models" / "runs"
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(project),
        name=args.name,
    )
    print(f"训练完成，最优权重: {model.trainer.best}")


if __name__ == "__main__":
    main()
