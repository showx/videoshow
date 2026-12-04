import pytest
from fastapi.testclient import TestClient

from videoshow import app as app_module


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "OUTPUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(app_module, "MODEL_PATH", tmp_path / "best.pt")
    monkeypatch.setattr(app_module, "_analyzer", None)
    return TestClient(app_module.app)


def test_health_reports_missing_model(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["model_ready"] is False


def test_analyze_rejects_non_video_upload(client):
    response = client.post("/api/analyze", files={"file": ("photo.jpg", b"not a video")})
    assert response.status_code == 400


def test_analyze_without_model_returns_503(client):
    response = client.post("/api/analyze", files={"file": ("clip.mp4", b"video")})
    assert response.status_code == 503


def test_unknown_result_is_404(client):
    assert client.get("/api/results/000000000000").status_code == 404
    assert client.get("/api/results/..%2F..%2Fsecret").status_code == 404
