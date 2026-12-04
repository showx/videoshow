"""从视频中按固定帧率抽取画面，作为标注用的数据。

输出文件名格式为 <video_id>_<帧序号>.jpg，video_id 取视频文件名（不含扩展名）。
scripts/split_dataset.py 依据 video_id 对数据分组，保证同一段视频的帧不会被分到不同的数据集。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def extract_video(video: Path, out_dir: Path, fps: float, max_frames: int | None) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / fps))

    count = 0
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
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
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="从视频中抽取标注用的画面")
    parser.add_argument("--source", required=True, type=Path, help="视频文件或包含视频的目录")
    parser.add_argument("--out", type=Path, default=Path("data/frames"), help="输出目录")
    parser.add_argument("--fps", type=float, default=2.0, help="每秒抽取的帧数")
    parser.add_argument("--max-frames", type=int, help="每个视频最多抽取的帧数")
    args = parser.parse_args()

    if args.source.is_dir():
        videos = sorted(p for p in args.source.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    else:
        videos = [args.source]

    for video in videos:
        if "_" in video.stem:
            print(f"警告: {video.name} 的文件名含有下划线，会与分组规则冲突，请重命名")
        count = extract_video(video, args.out, args.fps, args.max_frames)
        print(f"{video.name}: 抽取 {count} 帧 -> {args.out}")


if __name__ == "__main__":
    main()
