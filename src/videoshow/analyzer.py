"""视频缺陷分析：逐帧检测 + 目标跟踪 + 多帧平滑，输出整段视频的合格判定。"""

from __future__ import annotations

import shutil
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

import cv2
from ultralytics import YOLO

# (track_id, cls_id, confidence, box)，box 为 [x1, y1, x2, y2]
Detection = tuple[int, int, float, list[float]]


@dataclass
class Defect:
    track_id: int
    cls_id: int
    cls_name: str
    hits: int          # 被检出的帧数
    first_frame: int
    last_frame: int
    confidence: float  # 命中帧的平均置信度
    box: list[float]   # 最后一次出现时的位置 [x1, y1, x2, y2]


@dataclass
class VideoResult:
    verdict: str                  # "OK" 或 "NG"
    frame_count: int              # 视频总帧数
    analyzed_frames: int          # 实际送入模型的帧数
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
            defects.append(
                Defect(
                    track_id=track_id,
                    cls_id=cls_id,
                    cls_name=self.names.get(cls_id, str(cls_id)),
                    hits=len(hits),
                    first_frame=hits[0][0],
                    last_frame=hits[-1][0],
                    confidence=sum(h[2] for h in hits) / len(hits),
                    box=hits[-1][3],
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
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                # libx264 要求偶数宽高，不足处补边
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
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


class VideoAnalyzer:
    def __init__(self, model, conf: float = 0.25, min_hits: int = 3, frame_step: int = 1,
                 tracker: str = "bytetrack.yaml"):
        self.model = YOLO(model)
        self.conf = conf
        self.min_hits = min_hits
        self.frame_step = frame_step
        self.tracker = tracker

    def analyze(self, video_path, out_path=None) -> VideoResult:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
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

                results = self.model.track(frame, persist=True, conf=self.conf,
                                           tracker=self.tracker, verbose=False)
                detections = _to_detections(results[0])
                aggregator.update(frame_idx, detections)
                analyzed_frames += 1

                if out_path:
                    if writer is None:
                        height, width = frame.shape[:2]
                        writer = _VideoWriter(out_path, fps, width, height)
                    writer.write(results[0].plot())
                frame_idx += 1
        except Exception:
            if writer:
                writer.abort()
            raise
        finally:
            cap.release()
            if writer and writer._proc.poll() is None:
                writer.close()

        defects = aggregator.confirmed()
        return VideoResult(
            verdict="NG" if defects else "OK",
            frame_count=frame_idx,
            analyzed_frames=analyzed_frames,
            fps=fps,
            defects=defects,
            class_counts=dict(Counter(d.cls_name for d in defects)),
        )


def _to_detections(result) -> list[Detection]:
    boxes = result.boxes
    if boxes.id is None:
        return []
    ids = boxes.id.int().tolist()
    classes = boxes.cls.int().tolist()
    confs = boxes.conf.tolist()
    coords = boxes.xyxy.tolist()
    return list(zip(ids, classes, confs, coords))
