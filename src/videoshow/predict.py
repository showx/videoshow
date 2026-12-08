"""对图片、视频或目录进行缺陷检测，结果保存到输出目录。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from videoshow.analyzer import VideoAnalyzer

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def main() -> None:
    parser = argparse.ArgumentParser(description="缺陷检测推理")
    parser.add_argument("--model", required=True, help="训练好的权重文件")
    parser.add_argument("--source", required=True, type=Path, help="图片、视频或包含它们的目录")
    parser.add_argument("--out", type=Path, default=Path("outputs/predict"))
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--min-hits", type=int, default=3, help="同一目标至少被检出多少帧才算缺陷")
    parser.add_argument(
        "--labels", action="store_true", help="为图片生成 YOLO 格式的标注文件，用于导入标注工具后人工修正"
    )
    args = parser.parse_args()

    if args.source.is_dir():
        files = sorted(p for p in args.source.iterdir() if p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS)
    else:
        files = [args.source]
    args.out.mkdir(parents=True, exist_ok=True)

    analyzer = VideoAnalyzer(args.model, conf=args.conf, min_hits=args.min_hits)
    for path in files:
        if path.suffix.lower() in IMAGE_EXTS:
            results = analyzer.model.predict(path, conf=args.conf, verbose=False)
            boxes = results[0].boxes
            annotated = results[0].plot()
            out = args.out / f"{path.stem}.jpg"
            # imwrite 不支持中文路径，改用编码后写入
            out.write_bytes(cv2.imencode(".jpg", annotated)[1].tobytes())
            print(f"{path.name}: {len(boxes)} 处疑似缺陷 -> {out}")
            if args.labels:
                lines = [
                    f"{int(c)} {x} {y} {w} {h} {s:.4f}"
                    for c, (x, y, w, h), s in zip(
                        boxes.cls.tolist(), boxes.xywhn.tolist(), boxes.conf.tolist(), strict=True
                    )
                ]
                (args.out / f"{path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        else:
            result = analyzer.analyze(path, out_path=args.out / f"{path.stem}.mp4")
            (args.out / f"{path.stem}.json").write_text(
                json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"{path.name}: {result.verdict}，{len(result.defects)} 处缺陷 -> {args.out / path.stem}")


if __name__ == "__main__":
    main()
