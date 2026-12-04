"""上传离线视频进行缺陷分析的 Web 应用。启动方式: uvicorn videoshow.app:app"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from videoshow.analyzer import VideoAnalyzer

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(os.environ.get("VIDEO_SHOW_OUTPUT_DIR", ROOT / "outputs"))
MODEL_PATH = Path(os.environ.get("VIDEO_SHOW_MODEL", ROOT / "models" / "best.pt"))
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
RESULT_ID = re.compile(r"[0-9a-f]{12}")

app = FastAPI(title="VideoShow")
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

_analyzer = None
_lock = threading.Lock()  # 同一时间只分析一个视频


def get_analyzer() -> VideoAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = VideoAnalyzer(MODEL_PATH)
    return _analyzer


def result_dir_of(result_id: str) -> Path:
    if not RESULT_ID.fullmatch(result_id):
        raise HTTPException(404, "结果不存在")
    return OUTPUT_DIR / result_id


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"model_ready": MODEL_PATH.is_file(), "model_path": str(MODEL_PATH)}


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...)) -> dict:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXTS:
        raise HTTPException(400, f"不支持的视频格式: {ext or '未知'}")
    if not MODEL_PATH.is_file():
        raise HTTPException(503, f"尚未配置检测模型，请先训练模型并放到 {MODEL_PATH}")

    result_dir = OUTPUT_DIR / uuid.uuid4().hex[:12]
    result_dir.mkdir(parents=True)
    source = result_dir / f"source{ext}"
    with source.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        with _lock:
            result = get_analyzer().analyze(source, out_path=result_dir / "annotated.mp4")
    except (ValueError, RuntimeError) as e:
        shutil.rmtree(result_dir, ignore_errors=True)
        raise HTTPException(400 if isinstance(e, ValueError) else 503, str(e))

    data = {
        "result_id": result_dir.name,
        "filename": file.filename,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": MODEL_PATH.name,
        "video_url": f"/results/{result_dir.name}/annotated.mp4",
        **result.to_dict(),
    }
    (result_dir / "result.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return data


@app.get("/api/results/{result_id}")
def get_result(result_id: str) -> dict:
    path = result_dir_of(result_id) / "result.json"
    if not path.is_file():
        raise HTTPException(404, "结果不存在")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/results/{result_id}/annotated.mp4")
def get_annotated_video(result_id: str) -> FileResponse:
    path = result_dir_of(result_id) / "annotated.mp4"
    if not path.is_file():
        raise HTTPException(404, "结果不存在")
    return FileResponse(path, media_type="video/mp4")
