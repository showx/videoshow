"""上传离线视频进行缺陷分析的 Web 应用。启动方式: uvicorn videoshow.app:app"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from videoshow.analyzer import VideoAnalyzer

ROOT = Path(__file__).resolve().parents[2]


def package_version() -> str:
    """已安装时取 pyproject.toml 中的版本号，否则返回 unknown。"""
    try:
        return version("videoshow")
    except PackageNotFoundError:
        return "unknown"


VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
RESULT_ID = re.compile(r"[0-9a-f]{12}")
RESULT_FILE = re.compile(r"(annotated\.mp4|defect_\d+\.jpg)")
HISTORY_LIMIT = 50
MAX_PENDING = 4  # 等待分析的任务上限，超过则拒绝新的上传
UPLOAD_CHUNK = 1024 * 1024  # 分块写入上传的视频，超过大小上限时可以及时停止
logger = logging.getLogger("videoshow")


@dataclass(frozen=True)
class Settings:
    model_path: Path
    output_dir: Path
    conf: float = 0.25
    min_hits: int = 3
    frame_step: int = 1
    max_results: int = 200
    max_upload_mb: int = 500  # 上传视频的大小上限，0 表示不限制

    def __post_init__(self):
        object.__setattr__(self, "model_path", Path(self.model_path))
        object.__setattr__(self, "output_dir", Path(self.output_dir))

    @classmethod
    def load(cls, path: Path = ROOT / "configs" / "app.yaml") -> Settings:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
        root = path.parent.parent  # 配置文件中的路径相对于项目根目录
        return cls(
            model_path=root / cfg.get("model", "models/best.pt"),
            output_dir=root / cfg.get("output_dir", "outputs"),
            conf=float(cfg.get("conf", 0.25)),
            min_hits=int(cfg.get("min_hits", 3)),
            frame_step=int(cfg.get("frame_step", 1)),
            max_results=int(cfg.get("max_results", 200)),
            max_upload_mb=int(cfg.get("max_upload_mb", 500)),
        )


@dataclass
class Job:
    """一个正在排队、分析中或刚失败的任务。分析成功的任务只保留在磁盘上。"""

    status: str  # "pending"、"running" 或 "error"
    frame: int = 0
    frame_count: int = 0
    error: str | None = None  # 失败原因


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.load()
    app = FastAPI(
        title="VideoShow",
        description="上传商品视频，检测划痕、破损、缺件，并给出整段视频的合格判定。",
        version=package_version(),
    )
    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

    analyzer = None
    inference_lock = threading.Lock()  # 模型不支持并发推理，同一时间只分析一个视频
    jobs_lock = threading.Lock()
    jobs: dict[str, Job] = {}

    def get_analyzer() -> VideoAnalyzer:
        nonlocal analyzer
        if analyzer is None:
            try:
                analyzer = VideoAnalyzer(settings.model_path, frame_step=settings.frame_step)
            except Exception as e:
                raise RuntimeError(f"模型文件无法加载: {settings.model_path}（{e}）") from e
        return analyzer

    def result_dir_of(result_id: str) -> Path:
        if not RESULT_ID.fullmatch(result_id):
            raise HTTPException(404, "结果不存在")
        return settings.output_dir / result_id

    def read_result(result_id: str) -> dict:
        path = result_dir_of(result_id) / "result.json"
        if not path.is_file():
            raise HTTPException(404, "结果不存在")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/api/health")
    def health() -> dict:
        return {
            "version": package_version(),
            "model_ready": settings.model_path.is_file(),
            "model_path": shown_model_path(),
            "conf": settings.conf,
            "min_hits": settings.min_hits,
        }

    def shown_model_path() -> str:
        """模型路径。位于项目目录内时显示为相对路径，否则显示绝对路径。"""
        if settings.model_path.is_relative_to(ROOT):
            return str(settings.model_path.relative_to(ROOT))
        return str(settings.model_path)

    def prune_results() -> None:
        """删除超出保留数量的最旧结果，避免分析结果占满磁盘。max_results 为 0 时不限制。"""
        if settings.max_results <= 0:
            return
        # 按 result.json 的修改时间排序，它的精度高于结果中的 created_at（精确到秒）
        results = []
        for path in settings.output_dir.glob("*/result.json"):
            try:
                results.append((path.stat().st_mtime, path.parent))
            except OSError:
                continue
        results.sort()
        for _, directory in results[: -settings.max_results]:
            shutil.rmtree(directory, ignore_errors=True)

    def run_job(result_id: str, source: Path, filename: str, conf: float, min_hits: int) -> None:
        job = jobs[result_id]
        result_dir = settings.output_dir / result_id
        try:
            with inference_lock:
                job.status = "running"

                def on_progress(frame: int, frame_count: int) -> None:
                    job.frame = frame
                    job.frame_count = frame_count

                model = get_analyzer()
                model.conf = conf
                model.min_hits = min_hits
                result = model.analyze(
                    source, out_path=result_dir / "annotated.mp4", evidence_dir=result_dir, progress=on_progress
                )
            data = {
                "result_id": result_id,
                "filename": filename,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "model": settings.model_path.name,
                "conf": conf,
                "min_hits": min_hits,
                "video_url": f"/results/{result_id}/annotated.mp4",
                **result.to_dict(),
            }
            (result_dir / "result.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            prune_results()
        except Exception as e:
            logger.exception("视频分析失败: %s", result_id)
            shutil.rmtree(result_dir, ignore_errors=True)
            job.status = "error"
            job.error = str(e)
        finally:
            # 原始视频只是分析用的输入，结果目录只保留标注视频、证据截图和 result.json
            source.unlink(missing_ok=True)
            with jobs_lock:
                if job.status != "error":
                    del jobs[result_id]

    @app.post("/api/analyze", status_code=202)
    async def analyze(
        file: UploadFile = File(...), conf: float | None = Form(None), min_hits: int | None = Form(None)
    ) -> dict:
        ext = Path(file.filename or "").suffix.lower()
        if ext not in VIDEO_EXTS:
            raise HTTPException(400, f"不支持的视频格式: {ext or '未知'}")
        if conf is not None and not 0 < conf <= 1:
            raise HTTPException(400, "置信度阈值必须在 0 到 1 之间")
        if min_hits is not None and min_hits < 1:
            raise HTTPException(400, "确认帧数必须大于 0")
        if not settings.model_path.is_file():
            raise HTTPException(503, f"尚未配置检测模型，请先训练模型并放到 {shown_model_path()}")
        with jobs_lock:
            pending = sum(job.status == "pending" for job in jobs.values())
            if pending >= MAX_PENDING:
                raise HTTPException(429, "排队中的视频过多，请稍后再试")
            result_id = uuid.uuid4().hex[:12]
            jobs[result_id] = Job(status="pending")

        result_dir = settings.output_dir / result_id
        result_dir.mkdir(parents=True)
        source = result_dir / f"source{ext}"
        try:
            with source.open("wb") as f:
                remaining = settings.max_upload_mb * 1024 * 1024
                while chunk := await file.read(UPLOAD_CHUNK):
                    remaining -= len(chunk)
                    if settings.max_upload_mb > 0 and remaining < 0:
                        raise HTTPException(413, f"视频超过大小上限 {settings.max_upload_mb} MB")
                    f.write(chunk)
        except Exception:
            # 上传中断：撤销已登记的任务
            shutil.rmtree(result_dir, ignore_errors=True)
            with jobs_lock:
                del jobs[result_id]
            raise

        threading.Thread(
            target=run_job,
            args=(
                result_id,
                source,
                file.filename or source.name,
                conf if conf is not None else settings.conf,
                min_hits if min_hits is not None else settings.min_hits,
            ),
            daemon=True,
        ).start()
        return {"result_id": result_id, "status": "pending"}

    @app.get("/api/results")
    def list_results() -> list[dict]:
        results = []
        if settings.output_dir.is_dir():
            for path in settings.output_dir.glob("*/result.json"):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    results.append(
                        {
                            "result_id": data["result_id"],
                            "filename": data["filename"],
                            "created_at": data["created_at"],
                            "verdict": data["verdict"],
                            "defect_count": len(data["defects"]),
                            "class_counts": data["class_counts"],
                        }
                    )
                except (OSError, ValueError, KeyError, TypeError):
                    # 结果可能正在被清理、result.json 损坏或内容不完整；跳过它，不让整条历史记录都无法读取
                    continue
        results.sort(key=lambda r: r["created_at"], reverse=True)
        return results[:HISTORY_LIMIT]

    @app.get("/api/results/{result_id}")
    def get_result(result_id: str) -> dict:
        with jobs_lock:
            job = jobs.get(result_id)
            state = (
                {
                    "result_id": result_id,
                    "status": job.status,
                    "frame": job.frame,
                    "frame_count": job.frame_count,
                    "error": job.error,
                }
                if job
                else None
            )
        return state if state else {**read_result(result_id), "status": "done"}

    @app.get("/results/{result_id}/{name}")
    def get_result_file(result_id: str, name: str) -> FileResponse:
        if not RESULT_FILE.fullmatch(name):
            raise HTTPException(404, "文件不存在")
        path = result_dir_of(result_id) / name
        if not path.is_file():
            raise HTTPException(404, "文件不存在")
        media_type = "video/mp4" if name.endswith(".mp4") else "image/jpeg"
        return FileResponse(path, media_type=media_type)

    return app


app = create_app()
