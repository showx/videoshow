"""在测试集上评估模型，按类别输出漏检率和误检率。"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from videoshow.train import resolve_data_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="评估模型的漏检率和误检率")
    parser.add_argument("--model", required=True, help="训练好的权重文件")
    parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"), help="数据集配置")
    parser.add_argument("--split", choices=["val", "test"], default="test", help="使用哪个数据集评估")
    args = parser.parse_args()

    data = resolve_data_yaml(args.data)
    project = Path(__file__).resolve().parents[2] / "models" / "runs"
    # exist_ok=True：重新评估时覆盖上一次的图表，而不是不断新建 evaluate-test-2、evaluate-test-3 等目录
    metrics = YOLO(args.model).val(
        data=str(data), split=args.split, plots=True, project=str(project), name=f"evaluate-{args.split}", exist_ok=True
    )

    # 各项指标取自使 F1 最高的置信度阈值。按类别的指标数组只包含有标注样本的类别，
    # ap_class_index 给出数组中每个位置对应的类别编号。
    present = metrics.ap_class_index
    print(f"\n数据集: {args.split}    mAP50: {metrics.box.map50:.3f}    mAP50-95: {metrics.box.map:.3f}")
    print(f"{'类别':<14}{'召回率':>8}{'精确率':>8}{'漏检率':>8}{'误检率':>8}")
    for cls_id, name in metrics.names.items():
        if cls_id not in present:
            print(f"{name:<14}{'该类别在数据集中没有样本':>22}")
            continue
        position = list(present).index(cls_id)
        recall = metrics.box.r[position]
        precision = metrics.box.p[position]
        print(f"{name:<14}{recall:>8.3f}{precision:>8.3f}{1 - recall:>8.1%}{1 - precision:>8.1%}")
    print(f"\n混淆矩阵等图表保存在: {metrics.save_dir}")


if __name__ == "__main__":
    main()
