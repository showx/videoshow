import threading
import time

import pytest
from fastapi.testclient import TestClient

from videoshow.analyzer import Defect, VideoResult
from videoshow.app import Settings, create_app


@pytest.fixture
def client(tmp_path):
    settings = Settings(model_path=tmp_path / "best.pt", output_dir=tmp_path / "outputs")
    return TestClient(create_app(settings))


def test_health_reports_missing_model_and_defaults(client):
    body = client.get("/api/health").json()
    assert body["model_ready"] is False
    assert (body["conf"], body["min_hits"]) == (0.25, 3)


def test_analyze_rejects_non_video_upload(client):
    response = client.post("/api/analyze", files={"file": ("photo.jpg", b"not a video")})
    assert response.status_code == 400


def test_analyze_rejects_invalid_parameters(client):
    files = {"file": ("clip.mp4", b"video")}
    assert client.post("/api/analyze", files=files, data={"conf": 1.5}).status_code == 400
    assert client.post("/api/analyze", files=files, data={"min_hits": 0}).status_code == 400


def test_analyze_without_model_returns_503(client):
    response = client.post("/api/analyze", files={"file": ("clip.mp4", b"video")})
    assert response.status_code == 503


def test_unknown_result_or_file_is_404(client):
    assert client.get("/api/results/000000000000").status_code == 404
    assert client.get("/results/000000000000/result.json").status_code == 404


def test_history_is_empty_before_any_analysis(client):
    assert client.get("/api/results").json() == []


class FakeAnalyzer:
    """替代真实的 VideoAnalyzer：按 script 报告进度、抛出异常或返回结果。"""

    script = {}

    def __init__(self, model, conf=0.25, min_hits=3, frame_step=1):
        self.conf, self.min_hits, self.frame_step = conf, min_hits, frame_step

    def analyze(self, source, out_path=None, evidence_dir=None, progress=None):
        progress(1, 2)
        if FakeAnalyzer.script.get("gate") is not None:
            assert FakeAnalyzer.script["gate"].wait(timeout=10)
        if FakeAnalyzer.script.get("error") is not None:
            raise FakeAnalyzer.script["error"]
        progress(2, 2)
        return VideoResult(verdict="NG", frame_count=2, analyzed_frames=2, fps=30.0,
                           defects=[Defect(1, 0, "scratch", 2, 0, 1, 1, 0.9, [0, 0, 1, 1])],
                           class_counts={"scratch": 1})


@pytest.fixture
def ready_client(tmp_path, monkeypatch):
    (tmp_path / "best.pt").touch()
    FakeAnalyzer.script = {}
    monkeypatch.setattr("videoshow.app.VideoAnalyzer", FakeAnalyzer)
    client = TestClient(create_app(Settings(model_path=tmp_path / "best.pt", output_dir=tmp_path / "outputs")))
    client.result = lambda result_id: client.get(f"/api/results/{result_id}").json()
    client.output_dir = tmp_path / "outputs"
    return client


def upload(client, name="clip.mp4", **params):
    response = client.post("/api/analyze", files={"file": (name, b"video")}, data=params)
    assert response.status_code == 202
    return response.json()["result_id"]


def wait_status(client, result_id, status):
    for _ in range(500):
        data = client.result(result_id)
        if data["status"] == status:
            return data
        time.sleep(0.01)
    raise AssertionError(f"任务没有进入 {status} 状态: {data}")


def test_analysis_runs_in_background_and_reports_progress(ready_client):
    gate = FakeAnalyzer.script["gate"] = threading.Event()
    result_id = upload(ready_client)
    assert ready_client.result(result_id)["status"] in ("pending", "running")

    running = wait_status(ready_client, result_id, "running")
    assert (running["frame"], running["frame_count"]) == (1, 2)
    assert ready_client.get("/api/results").json() == []  # 完成前不出现在历史记录中

    gate.set()
    done = wait_status(ready_client, result_id, "done")
    assert done["filename"] == "clip.mp4"
    assert (done["verdict"], done["class_counts"]) == ("NG", {"scratch": 1})
    assert (done["conf"], done["min_hits"]) == (0.25, 3)
    assert done["video_url"] == f"/results/{result_id}/annotated.mp4"
    assert ready_client.get("/api/results").json()[0]["result_id"] == result_id
    # 分析完成后不再保留上传的原始视频
    files = sorted(p.name for p in (ready_client.output_dir / result_id).iterdir())
    assert "source.mp4" not in files and "result.json" in files


def test_upload_parameters_are_saved_with_the_result(ready_client):
    result_id = upload(ready_client, conf="0.4", min_hits="2")
    done = wait_status(ready_client, result_id, "done")
    assert (done["conf"], done["min_hits"]) == (0.4, 2)


def test_failed_analysis_reports_the_reason_and_leaves_no_result(ready_client):
    FakeAnalyzer.script["error"] = ValueError("无法打开视频")
    result_id = upload(ready_client)
    failed = wait_status(ready_client, result_id, "error")
    assert failed["error"] == "无法打开视频"
    assert ready_client.get("/api/results").json() == []
    assert not list(ready_client.output_dir.iterdir())  # 失败的任务不留下文件


def test_queue_limit_rejects_new_uploads(ready_client):
    gate = FakeAnalyzer.script["gate"] = threading.Event()
    first = upload(ready_client)
    wait_status(ready_client, first, "running")  # 1 个在分析，另外 4 个在排队
    for _ in range(4):
        upload(ready_client)
    response = ready_client.post("/api/analyze", files={"file": ("clip.mp4", b"video")})
    assert response.status_code == 429
    gate.set()


def test_oldest_results_are_deleted_beyond_the_limit(tmp_path, monkeypatch):
    (tmp_path / "best.pt").touch()
    FakeAnalyzer.script = {}
    monkeypatch.setattr("videoshow.app.VideoAnalyzer", FakeAnalyzer)
    settings = Settings(model_path=tmp_path / "best.pt", output_dir=tmp_path / "outputs", max_results=2)
    client = TestClient(create_app(settings))
    client.result = lambda result_id: client.get(f"/api/results/{result_id}").json()
    first = upload(client)
    wait_status(client, first, "done")
    for _ in range(2):
        wait_status(client, upload(client), "done")
    history = [row["result_id"] for row in client.get("/api/results").json()]
    assert len(history) == 2 and first not in history
    assert not (settings.output_dir / first).exists()


def test_upload_of_unreadable_stream_is_cleaned_up(ready_client, monkeypatch):
    def broken_copy(*args):
        raise OSError("broken")

    monkeypatch.setattr("videoshow.app.shutil.copyfileobj", broken_copy)
    with pytest.raises(OSError):  # 测试客户端会把服务端的异常直接抛出来
        ready_client.post("/api/analyze", files={"file": ("clip.mp4", b"video")})
    assert not list(ready_client.output_dir.iterdir())
    assert ready_client.get("/api/results/000000000000").status_code == 404
