"""从视频中按固定帧率抽取画面，作为标注用的数据。

输出文件名格式为 <video_id>_<帧序号>.jpg，video_id 取视频文件名（不含扩展名）。
scripts/split_dataset.py 依据 video_id 对数据分组，保证同一段视频的帧不会被分到不同的数据集。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def sharpness(frame) -> float:
    """画面清晰度，用拉普拉斯响应的方差衡量，数值越小说明画面越模糊。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def extract_video(
    video: Path, out_dir: Path, fps: float, max_frames: int | None, min_sharpness: float = 100.0
) -> tuple[int, int]:
    """抽取画面，返回 (保存的帧数, 因模糊被丢弃的帧数)。"""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / fps))

    count = 0
    blurry = 0
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                if min_sharpness and sharpness(frame) < min_sharpness:
                    blurry += 1
                else:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    # imwrite 不支持中文路径，改用编码后写入
                    out_dir.joinpath(f"{video.stem}_{frame_idx:06d}.jpg").write_bytes(
                        cv2.imencode(".jpg", frame)[1].tobytes()
                    )
                    count += 1
                if max_frames and count >= max_frames:
                    break
            frame_idx += 1
    finally:
        cap.release()
    return count, blurry


def main() -> None:
    parser = argparse.ArgumentParser(description="从视频中抽取标注用的画面")
    parser.add_argument("--source", required=True, type=Path, help="视频文件或包含视频的目录")
    parser.add_argument("--out", type=Path, default=Path("data/frames"), help="输出目录")
    parser.add_argument("--fps", type=float, default=2.0, help="每秒抽取的帧数")
    parser.add_argument("--max-frames", type=int, help="每个视频最多抽取的帧数")
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=100.0,
        help="画面清晰度下限，低于该值的模糊画面会被丢弃，设为 0 表示不过滤",
    )
    args = parser.parse_args()

    if args.source.is_dir():
        videos = sorted(p for p in args.source.iterdir() if p.suffix.lower() in VIDEO_EXTS)
        if not videos:
            raise SystemExit(f"{args.source} 中没有视频文件")
    elif args.source.is_file():
        videos = [args.source]
    else:
        raise SystemExit(f"找不到视频文件或目录: {args.source}")

    for video in videos:
        if "_" in video.stem:
            print(f"警告: {video.name} 的文件名含有下划线，会与分组规则冲突，请重命名")
        count, blurry = extract_video(video, args.out, args.fps, args.max_frames, args.min_sharpness)
        print(f"{video.name}: 抽取 {count} 帧，丢弃 {blurry} 帧模糊画面 -> {args.out}")


if __name__ == "__main__":
    main()
