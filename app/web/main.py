"""FastAPI 后端：提供特征点检测与匹配的 Web 接口与静态页面。"""

from __future__ import annotations

import io
import json
import os
import shutil
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.core.deep_optional import deep_status
from app.core.pipeline import MatchConfig, PipelineResult, run_pipeline
from app.core.report import render_outputs

BASE_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BASE_DIR.parent
SAMPLES_DIR = BASE_DIR / "samples"
STATIC_DIR = BASE_DIR / "static"
RESULTS_DIR = Path(os.environ.get("FMS_RESULTS_DIR", ROOT_DIR / "runs"))

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
RUN_TTL_SECONDS = int(os.environ.get("FMS_RUN_TTL", "7200"))
MAX_RUNS_KEPT = 60

app = FastAPI(title="特征点检测与匹配工作台", version="1.0.0")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #
def _load_samples() -> list[dict[str, Any]]:
    manifest = SAMPLES_DIR / "samples.json"
    if not manifest.exists():
        return []
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    for item in data:
        item["url_a"] = f"/samples/{item['image_a']}"
        item["url_b"] = f"/samples/{item['image_b']}"
        item["url_thumb"] = f"/samples/{item['thumb']}"
    return data


def _decode_upload(raw: bytes, name: str) -> np.ndarray:
    if not raw:
        raise HTTPException(status_code=400, detail=f"{name} 为空，请重新选择文件")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"{name} 超过 20 MB 限制")
    arr = np.frombuffer(raw, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400,
                            detail=f"{name} 无法解码，请使用 JPG / PNG / WEBP / BMP 格式")
    return image


def _prune_runs() -> None:
    """清理过期或过多的历史结果目录。"""
    if not RESULTS_DIR.exists():
        return
    entries = []
    now = time.time()
    for path in RESULTS_DIR.iterdir():
        if not path.is_dir():
            continue
        age = now - path.stat().st_mtime
        if age > RUN_TTL_SECONDS:
            shutil.rmtree(path, ignore_errors=True)
        else:
            entries.append((path.stat().st_mtime, path))
    entries.sort(reverse=True)
    for _, path in entries[MAX_RUNS_KEPT:]:
        shutil.rmtree(path, ignore_errors=True)


def _render_outputs(result: PipelineResult, run_dir: Path,
                    image_a: np.ndarray, image_b: np.ndarray) -> dict[str, str]:
    """生成全部可视化结果图并写入磁盘（与命令行共用同一渲染实现）。"""
    return render_outputs(result, run_dir, image_a, image_b)


def _execute(image_a: np.ndarray, image_b: np.ndarray, cfg: MatchConfig,
             meta: dict[str, Any]) -> dict[str, Any]:
    _prune_runs()
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    run_dir = RESULTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    result = run_pipeline(image_a, image_b, cfg)
    elapsed_ms = (time.perf_counter() - started) * 1000

    files = _render_outputs(result, run_dir, image_a, image_b)

    payload = result.to_json()
    payload["run_id"] = run_id
    payload["elapsed_ms"] = round(elapsed_ms, 2)
    payload["input"] = {
        "a": {**meta.get("a", {}), "size": [int(image_a.shape[1]), int(image_a.shape[0])]},
        "b": {**meta.get("b", {}), "size": [int(image_b.shape[1]), int(image_b.shape[0])]},
    }
    payload["images"] = {k: f"/api/results/{run_id}/{v}" for k, v in files.items()}
    payload["download"] = {
        "metrics": f"/api/results/{run_id}/metrics.json",
        "bundle": f"/api/results/{run_id}/bundle.zip",
    }

    (run_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


# --------------------------------------------------------------------------- #
# 页面与静态资源
# --------------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/healthz", include_in_schema=False)
def healthz() -> dict[str, str]:
    return {"status": "ok", "version": app.version}


@app.get("/api/info")
def api_info() -> dict[str, Any]:
    return {
        "app": "特征点检测与匹配工作台",
        "version": app.version,
        "detectors": {
            "SIFT": "尺度不变特征变换（精度高、速度中等，默认）",
            "ORB": "Oriented FAST + Rotated BRIEF（速度最快，精度略低）",
            "AKAZE": "非线性尺度空间（抗模糊，速度居中）",
        },
        "transforms": {
            "homography": "单应矩阵 3×3（支持平面透视变换）",
            "affine": "仿射矩阵 2×3（旋转/缩放/错切/平移）",
        },
        "matchers": {"auto": "自动", "bf": "暴力匹配 BF", "flann": "FLANN 近似最近邻"},
        "defaults": MatchConfig().to_dict(),
        "deep": deep_status(),
        "samples": _load_samples(),
    }


@app.post("/api/deep-compare")
def api_deep_compare() -> dict[str, Any]:
    """深度学习增强的可用性探测；不可用时明确回退传统方法。"""
    status = deep_status()
    if status["available"]:
        return {"available": True, "backend": status["backend"],
                "device": status["device"], "fallback": None}
    return {
        "available": False,
        "backend": status["backend"],
        "reason": status["reason"],
        "fallback": "SIFT",
        "message": "深度学习增强不可用，主流程已自动使用传统 SIFT 方法，结果不受影响。",
    }


# --------------------------------------------------------------------------- #
# 匹配接口
# --------------------------------------------------------------------------- #
@app.post("/api/match")
async def api_match(
    file_a: UploadFile = File(..., description="图像 A"),
    file_b: UploadFile = File(..., description="图像 B"),
    detector: str = Form("SIFT"),
    max_features: int = Form(4000),
    ratio: float = Form(0.75),
    matcher: str = Form("auto"),
    cross_check: bool = Form(False),
    ransac_thresh: float = Form(3.0),
    transform: str = Form("homography"),
    max_side: int = Form(1280),
    blend_alpha: float = Form(0.5),
) -> JSONResponse:
    raw_a = await file_a.read()
    raw_b = await file_b.read()
    image_a = _decode_upload(raw_a, "图像 A")
    image_b = _decode_upload(raw_b, "图像 B")

    cfg = MatchConfig.from_dict({
        "detector": detector, "max_features": max_features, "ratio": ratio,
        "matcher": matcher, "cross_check": cross_check, "ransac_thresh": ransac_thresh,
        "transform": transform, "max_side": max_side, "blend_alpha": blend_alpha,
    })
    meta = {
        "a": {"name": file_a.filename or "图像A", "bytes": len(raw_a)},
        "b": {"name": file_b.filename or "图像B", "bytes": len(raw_b)},
    }
    payload = _execute(image_a, image_b, cfg, meta)
    return JSONResponse(payload)


@app.post("/api/sample-match")
def api_sample_match(body: dict[str, Any]) -> JSONResponse:
    sample_id = str(body.get("sample_id", "")).strip()
    params = body.get("params") or {}
    cfg = MatchConfig.from_dict(params)

    entry = next((s for s in _load_samples() if s["id"] == sample_id), None)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"示例 {sample_id} 不存在")

    image_a = cv2.imread(str(SAMPLES_DIR / entry["image_a"]), cv2.IMREAD_COLOR)
    image_b = cv2.imread(str(SAMPLES_DIR / entry["image_b"]), cv2.IMREAD_COLOR)
    if image_a is None or image_b is None:
        raise HTTPException(status_code=500, detail="示例图片读取失败")

    meta = {"a": {"name": entry["name"] + " · 图 A"}, "b": {"name": entry["name"] + " · 图 B"}}
    payload = _execute(image_a, image_b, cfg, meta)
    payload["sample"] = {"id": entry["id"], "name": entry["name"]}
    return JSONResponse(payload)


# --------------------------------------------------------------------------- #
# 结果读取与下载
# --------------------------------------------------------------------------- #
def _run_dir(run_id: str) -> Path:
    if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
        raise HTTPException(status_code=400, detail="非法的结果编号")
    path = RESULTS_DIR / run_id
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="结果已过期或不存在，请重新运行")
    return path


@app.get("/api/results/{run_id}/metrics.json")
def api_result_metrics(run_id: str, download: bool = Query(True)) -> FileResponse:
    path = _run_dir(run_id) / "metrics.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="指标文件不存在")
    headers = {"Cache-Control": "no-store"}
    if download:
        headers["Content-Disposition"] = 'attachment; filename="metrics.json"'
    return FileResponse(path, media_type="application/json", headers=headers)


@app.get("/api/results/{run_id}/bundle.zip")
def api_result_bundle(run_id: str) -> Response:
    run_dir = _run_dir(run_id)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(run_dir.iterdir()):
            if path.is_file():
                zf.write(path, arcname=path.name)
        readme = (
            "特征点检测与匹配工作台 - 运行结果\n"
            f"run_id: {run_id}\n\n"
            "metrics.json  : 参数、变换矩阵、统计指标、耗时\n"
            "input_a/b.jpg : 输入图像\n"
            "keypoints_*   : 特征点可视化\n"
            "matches_before/after : 剔除前后匹配对比\n"
            "registration_*: 配准叠加/棋盘格/差值图\n"
            "panorama.jpg  : 拼接全景（若生成成功）\n"
            "transform_panel.jpg : 变换矩阵与参数说明卡\n"
        )
        zf.writestr("README.txt", readme.encode("utf-8"))
    return Response(content=buffer.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition":
                             f'attachment; filename="feature-match-{run_id}.zip"'})


@app.get("/api/results/{run_id}/{filename}")
def api_result_file(run_id: str, filename: str,
                    download: bool = Query(False)) -> FileResponse:
    path = _run_dir(run_id) / Path(filename).name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    headers = {"Cache-Control": "public, max-age=3600"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{path.name}"'
    return FileResponse(path, headers=headers)


app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
