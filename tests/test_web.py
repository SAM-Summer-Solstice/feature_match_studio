"""可视化与 API 接口测试。"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.pipeline import MatchConfig, run_pipeline
from app.core.report import render_outputs
from app.core import visualize as viz
from app.web.main import app

SAMPLES = Path(__file__).resolve().parents[1] / "app" / "samples"
client = TestClient(app)


# --------------------------------------------------------------------------- #
# 可视化
# --------------------------------------------------------------------------- #
def test_draw_keypoints_and_matches():
    image = np.zeros((320, 480, 3), np.uint8)
    kps = [cv2.KeyPoint(float(x), float(y), 8.0, 45.0) for x in range(20, 460, 40)
           for y in range(20, 300, 40)]
    marked = viz.draw_keypoints(image, kps, "测试特征点", max_draw=100)
    assert marked.shape == image.shape
    assert marked.sum() > 0

    matches = [cv2.DMatch(i, i, 5.0) for i in range(len(kps))]
    mask = np.ones(len(matches), np.uint8)
    mask[::3] = 0
    canvas = viz.draw_matches(image, kps, image, kps, matches, mask, "匹配测试")
    assert canvas.shape[0] == image.shape[0]
    assert canvas.shape[1] > image.shape[1]


def test_draw_text_supports_chinese():
    image = np.full((80, 400, 3), 20, np.uint8)
    out = viz.draw_text(image, "中文标签 123", (10, 20), size=20)
    assert out.shape == image.shape
    # 文字位置应出现亮像素
    assert out[:60, :300].max() > 100


def test_render_outputs_writes_all_files(tmp_path):
    manifest = json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))
    entry = manifest[0]
    a = cv2.imread(str(SAMPLES / entry["image_a"]))
    b = cv2.imread(str(SAMPLES / entry["image_b"]))
    result = run_pipeline(a, b, MatchConfig(max_features=1200, max_side=800))
    files = render_outputs(result, tmp_path, a, b)
    assert "matches_compare" in files
    assert "registration_overlay" in files
    for name in files:
        assert (tmp_path / f"{name}.jpg").stat().st_size > 1000


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
def test_info_endpoint_lists_samples_and_deep_status():
    resp = client.get("/api/info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["version"]
    assert len(data["samples"]) >= 3
    assert "SIFT" in data["detectors"]
    assert "deep" in data and "available" in data["deep"]


def test_deep_compare_degrades_gracefully():
    resp = client.post("/api/deep-compare")
    assert resp.status_code == 200
    data = resp.json()
    if not data["available"]:
        assert data["fallback"] == "SIFT"
        assert data["reason"]


def test_sample_match_endpoint():
    resp = client.post("/api/sample-match",
                       json={"sample_id": "pair1", "params": {"max_features": 1500,
                                                             "max_side": 800}})
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["metrics"]["n_inliers"] > 0
    assert data["images"]["matches_after"].startswith("/api/results/")


def test_sample_match_unknown_id_returns_404():
    resp = client.post("/api/sample-match", json={"sample_id": "not-exist"})
    assert resp.status_code == 404


def _post_pair(path_a: Path | None = None, path_b: Path | None = None, **params):
    if path_a is None:
        path_a = SAMPLES / "pair4_a.jpg"
    if path_b is None:
        path_b = SAMPLES / "pair4_b.jpg"
    files = {
        "file_a": (path_a.name, path_a.read_bytes(), "image/jpeg"),
        "file_b": (path_b.name, path_b.read_bytes(), "image/jpeg"),
    }
    return client.post("/api/match", files=files, data=params)


def test_match_endpoint_returns_metrics_and_downloads():
    resp = _post_pair(max_features=1500, max_side=800, ratio=0.75)
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    run_id = data["run_id"]
    assert data["metrics"]["n_inliers"] > 0
    assert data["download"]["metrics"].endswith("/metrics.json")

    # 指标 JSON 下载
    metrics = client.get(data["download"]["metrics"])
    assert metrics.status_code == 200
    assert "attachment" in metrics.headers["content-disposition"]
    assert json.loads(metrics.content)["run_id"] == run_id

    # 结果图可访问
    image_resp = client.get(data["images"]["registration_overlay"])
    assert image_resp.status_code == 200
    assert len(image_resp.content) > 5000

    # ZIP 打包
    bundle = client.get(data["download"]["bundle"])
    assert bundle.status_code == 200
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as zf:
        names = zf.namelist()
    assert "metrics.json" in names
    assert any(n.startswith("matches_") for n in names)


def test_match_endpoint_rejects_invalid_file():
    files = {
        "file_a": ("bad.jpg", b"not an image", "image/jpeg"),
        "file_b": ("bad2.jpg", b"not an image", "image/jpeg"),
    }
    resp = client.post("/api/match", files=files)
    assert resp.status_code == 400
    assert "无法解码" in resp.json()["detail"]


def test_match_endpoint_accepts_affine_and_orb():
    resp = _post_pair(detector="ORB", transform="affine", max_features=1500, max_side=800)
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["transform"]["type"] == "affine"
    assert len(data["transform"]["matrix"]) == 3
    assert data["transform"]["matrix"][2] == [0.0, 0.0, 1.0]


def test_result_file_path_traversal_is_rejected():
    resp = client.get("/api/results/..%2F..%2Fetc/passwd")
    assert resp.status_code in (400, 404)


def test_index_page_is_served():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "特征点检测与匹配工作台" in resp.text
