from types import SimpleNamespace

import cv2
import numpy as np

from videoshow.analyzer import Defect, TrackAggregator, VideoAnalyzer, _VideoWriter, save_evidence


def make_aggregator(min_hits=3):
    return TrackAggregator(names={0: "scratch", 1: "damage", 2: "missing_part"}, min_hits=min_hits)


def hit(track_id, cls_id, frame_idx, conf=0.9):
    return (track_id, cls_id, conf, [10.0, 10.0, 50.0, 50.0])


def test_track_below_min_hits_is_ignored():
    aggregator = make_aggregator()
    aggregator.update(0, [hit(1, 0, 0)])
    aggregator.update(1, [hit(1, 0, 1)])
    assert aggregator.confirmed() == []


def test_track_reaching_min_hits_is_confirmed():
    aggregator = make_aggregator()
    for frame_idx in range(3):
        aggregator.update(frame_idx, [hit(1, 0, frame_idx, conf=0.6)])

    (defect,) = aggregator.confirmed()
    assert (defect.track_id, defect.cls_name) == (1, "scratch")
    assert (defect.hits, defect.first_frame, defect.last_frame) == (3, 0, 2)
    assert defect.confidence == 0.6


def test_best_frame_is_the_most_confident_hit():
    aggregator = make_aggregator()
    aggregator.update(0, [hit(1, 0, 0, conf=0.5)])
    aggregator.update(1, [hit(1, 0, 1, conf=0.9)])
    aggregator.update(2, [hit(1, 0, 2, conf=0.7)])

    assert aggregator.confirmed()[0].best_frame == 1


def test_class_is_majority_vote_within_track():
    aggregator = make_aggregator()
    aggregator.update(0, [hit(1, 1, 0)])
    aggregator.update(1, [hit(1, 0, 1)])
    aggregator.update(2, [hit(1, 0, 2)])
    aggregator.update(3, [hit(1, 0, 3)])

    assert aggregator.confirmed()[0].cls_name == "scratch"


def test_defects_are_sorted_by_first_frame():
    aggregator = make_aggregator(min_hits=1)
    aggregator.update(5, [hit(2, 1, 5)])
    aggregator.update(1, [hit(1, 0, 1)])

    assert [d.track_id for d in aggregator.confirmed()] == [1, 2]


def write_video(path, frames, size):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, size)
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


def test_video_writer_pads_odd_dimensions_to_be_browser_playable(tmp_path):
    out = tmp_path / "annotated.mp4"
    writer = _VideoWriter(out, fps=30.0, width=321, height=241)
    for _ in range(10):
        writer.write(np.zeros((241, 321, 3), dtype=np.uint8))
    writer.close()

    probe = cv2.VideoCapture(str(out))
    assert probe.get(cv2.CAP_PROP_FRAME_COUNT) == 10
    assert (probe.get(cv2.CAP_PROP_FRAME_WIDTH), probe.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (322, 242)
    probe.release()


class FakeModel:
    """记录每帧调用 track 时传入的 persist，不加载真实模型。"""

    names = {0: "scratch"}

    def __init__(self):
        self.persists = []

    def track(self, frame, persist, **kwargs):
        self.persists.append(persist)
        return [SimpleNamespace(boxes=SimpleNamespace(id=None))]


def test_tracker_is_reset_at_the_first_frame_of_each_video(tmp_path):
    model = FakeModel()
    analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
    analyzer.model, analyzer.conf, analyzer.min_hits = model, 0.25, 3
    analyzer.frame_step, analyzer.tracker = 1, "bytetrack.yaml"
    video = write_video(tmp_path / "clip.mp4", [np.zeros((20, 20, 3), dtype=np.uint8)] * 3, (20, 20))

    progress = []
    first = analyzer.analyze(video, progress=lambda frame, total: progress.append((frame, total)))
    second = analyzer.analyze(video)

    # 每段视频只有第一帧不带 persist，否则上一段视频的轨迹和编号会带到下一段
    assert model.persists == [False, True, True] * 2
    assert (first.verdict, second.verdict) == ("OK", "OK")
    assert progress == [(1, 3), (2, 3), (3, 3)]


def test_tracker_can_be_imported():
    # ByteTrack 依赖 lap，它缺失时视频分析会在运行中报 No module named 'lap'
    import lap  # noqa: F401
    import ultralytics.trackers.byte_tracker  # noqa: F401


def test_evidence_is_cropped_around_the_defect(tmp_path):
    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    frame[10:30, 10:30] = 255
    video = write_video(tmp_path / "clip.mp4", [frame] * 5, (100, 80))

    defect = Defect(
        track_id=1,
        cls_id=0,
        cls_name="scratch",
        hits=5,
        first_frame=0,
        last_frame=4,
        best_frame=2,
        confidence=0.9,
        box=[10, 10, 30, 30],
    )
    save_evidence(video, [defect], tmp_path / "evidence")

    crop = cv2.imread(str(tmp_path / "evidence" / "defect_1.jpg"))
    assert defect.evidence == "defect_1.jpg"
    # 缺陷尺寸的 30% 只有 6 像素，取留白下限 10 像素，因此四周各多出 10 像素
    assert crop.shape[:2] == (40, 40)
