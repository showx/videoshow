"""视频缺陷分析：逐帧检测 + 目标跟踪 + 多帧确认，输出整段视频的合格判定。"""

from __future__ import annotations

import shutil
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
from ultralytics import YOLO

# (track_id, cls_id, confidence, box)，box 为 [x1, y1, x2, y2]
Detection = tuple[int, int, float, list[float]]


@dataclass
class Defect:
    track_id: int
    cls_id: int
    cls_name: str
    hits: int  # 被检出的帧数
    first_frame: int
    last_frame: int
    best_frame: int  # 置信度最高的一帧，证据截图取自这一帧
    confidence: float  # 命中帧的平均置信度
    box: list[float]  # 置信度最高一帧中的位置 [x1, y1, x2, y2]
    evidence: str | None = None  # 证据截图的文件名，未生成时为 None


@dataclass
class VideoResult:
    verdict: str  # "OK" 或 "NG"
    frame_count: int  # 视频总帧数
    analyzed_frames: int  # 实际送入模型的帧数
    fps: float
    defects: list[Defect]
    class_counts: dict[str, int]  # 各类确认缺陷的数量

    def to_dict(self) -> dict:
        return asdict(self)


class TrackAggregator:
    """把逐帧跟踪结果汇总为确认的缺陷。

    同一个跟踪 ID 至少在 min_hits 帧中被检出才计入，用来过滤单帧的偶然误检。
    """

    def __init__(self, names: dict[int, str], min_hits: int = 3):
        self.names = names
        self.min_hits = min_hits
        # track_id → [(frame_idx, cls_id, conf, box), ...]
        self._tracks: dict[int, list[tuple[int, int, float, list[float]]]] = defaultdict(list)

    def update(self, frame_idx: int, detections: list[Detection]) -> None:
        for track_id, cls_id, conf, box in detections:
            self._tracks[track_id].append((frame_idx, cls_id, conf, box))

    def confirmed(self) -> list[Defect]:
        defects = []
        for track_id, hits in self._tracks.items():
            if len(hits) < self.min_hits:
                continue
            # 同一轨迹的类别偶尔会跳动，取出现最多的类别
            cls_id = Counter(h[1] for h in hits).most_common(1)[0][0]
            best = max(hits, key=lambda h: h[2])
            defects.append(
                Defect(
                    track_id=track_id,
                    cls_id=cls_id,
                    cls_name=self.names.get(cls_id, str(cls_id)),
                    hits=len(hits),
                    first_frame=hits[0][0],
                    last_frame=hits[-1][0],
                    best_frame=best[0],
                    confidence=sum(h[2] for h in hits) / len(hits),
                    box=best[3],
                )
            )
        return sorted(defects, key=lambda d: d.first_frame)


class _VideoWriter:
    """通过 ffmpeg 管道编码为 H.264，保证浏览器可以直接播放。"""

    def __init__(self, path, fps: float, width: int, height: int):
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("未找到 ffmpeg，无法生成标注视频。请安装 ffmpeg 并加入 PATH。")
        self.path = path
        self._proc = subprocess.Popen(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                # libx264 要求偶数宽高，不足处补边
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, frame) -> None:
        self._proc.stdin.write(frame.tobytes())

    def close(self) -> None:
        self._proc.stdin.close()
        if self._proc.wait() != 0:
            raise RuntimeError(f"ffmpeg 生成标注视频失败: {self.path}")

    def abort(self) -> None:
        if self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait()


class VideoAnalyzer:
    def __init__(
        self, model, conf: float = 0.25, min_hits: int = 3, frame_step: int = 1, tracker: str = "bytetrack.yaml"
    ):
        self.model = YOLO(model)
        self.conf = conf
        self.min_hits = min_hits
        self.frame_step = frame_step
        self.tracker = tracker

    def analyze(self, video_path, out_path=None, evidence_dir=None, progress=None) -> VideoResult:
        """分析一段视频。

        out_path: 若指定，在该路径生成带标注框的视频。
        evidence_dir: 若指定，为每处确认的缺陷在该目录生成一张证据截图。
        progress: 若指定，每分析一帧调用一次 progress(已分析帧数, 总帧数)，总帧数未知时为 0。
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        aggregator = TrackAggregator(self.model.names, self.min_hits)
        writer = None
        frame_idx = 0
        analyzed_frames = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                # 未送入模型的帧原样写入，保持输出视频与原视频时长一致
                if frame_idx % self.frame_step:
                    if writer:
                        writer.write(frame)
                    frame_idx += 1
                    continue

                # 每段视频的第一帧不带 persist，让跟踪器清空上一段视频留下的轨迹和编号
                results = self.model.track(
                    frame, persist=frame_idx > 0, conf=self.conf, tracker=self.tracker, verbose=False
                )
                aggregator.update(frame_idx, _to_detections(results[0]))
                analyzed_frames += 1
                if progress:
                    progress(frame_idx + 1, frame_count)

                if out_path:
                    if writer is None:
                        height, width = frame.shape[:2]
                        writer = _VideoWriter(out_path, fps, width, height)
                    writer.write(results[0].plot())
                frame_idx += 1
            if writer:
                writer.close()
        except Exception:
            if writer:
                writer.abort()
            raise
        finally:
            cap.release()

        defects = aggregator.confirmed()
        if evidence_dir and defects:
            save_evidence(video_path, defects, evidence_dir)
        return VideoResult(
            verdict="NG" if defects else "OK",
            frame_count=frame_idx,
            analyzed_frames=analyzed_frames,
            fps=fps,
            defects=defects,
            class_counts=dict(Counter(d.cls_name for d in defects)),
        )


def save_evidence(video_path, defects: list[Defect], out_dir) -> None:
    """回到每处缺陷置信度最高的那一帧，裁出缺陷及周围的画面并画出检测框。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        for number, defect in enumerate(defects, 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, defect.best_frame)
            ok, frame = cap.read()
            if not ok:
                continue
            height, width = frame.shape[:2]
            x1, y1, x2, y2 = (int(v) for v in defect.box)
            # 四周留出缺陷尺寸 30% 的画面作为背景，便于人工复核
            margin_x = max(10, int((x2 - x1) * 0.3))
            margin_y = max(10, int((y2 - y1) * 0.3))
            left, top = max(0, x1 - margin_x), max(0, y1 - margin_y)
            right, bottom = min(width, x2 + margin_x), min(height, y2 + margin_y)
            crop = frame[top:bottom, left:right].copy()
            cv2.rectangle(crop, (x1 - left, y1 - top), (x2 - left, y2 - top), (0, 0, 255), 2)

            name = f"defect_{number}.jpg"
            # imwrite 不支持中文路径，改用编码后写入
            (out_dir / name).write_bytes(cv2.imencode(".jpg", crop)[1].tobytes())
            defect.evidence = name
    finally:
        cap.release()


def _to_detections(result) -> list[Detection]:
    boxes = result.boxes
    if boxes.id is None:
        return []
    ids = boxes.id.int().tolist()
    classes = boxes.cls.int().tolist()
    confs = boxes.conf.tolist()
    coords = boxes.xyxy.tolist()
    return list(zip(ids, classes, confs, coords, strict=True))
