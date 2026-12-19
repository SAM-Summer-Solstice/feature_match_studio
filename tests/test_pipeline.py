"""核心算法单元测试：检测、匹配、RANSAC 估计、配准与指标。"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.core.pipeline import (
    DETECTORS,
    MatchConfig,
    detect_features,
    estimate_transform,
    match_features,
    reprojection_errors,
    run_pipeline,
    transform_points,
)

SAMPLES = Path(__file__).resolve().parents[1] / "app" / "samples"


def load_pair(sid: str = "pair1") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    manifest = json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))
    entry = next(item for item in manifest if item["id"] == sid)
    a = cv2.imread(str(SAMPLES / entry["image_a"]))
    b = cv2.imread(str(SAMPLES / entry["image_b"]))
    assert a is not None and b is not None
    return a, b, np.array(entry["ground_truth_h"], dtype=np.float64)


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
def test_config_validation_clamps_values():
    cfg = MatchConfig(detector="unknown", ratio=2.5, ransac_thresh=-1, max_features=10)
    assert cfg.detector == "SIFT"
    assert cfg.ratio <= 0.98
    assert cfg.ransac_thresh >= 0.5
    assert cfg.max_features >= 200


def test_config_from_dict_roundtrip():
    cfg = MatchConfig.from_dict({"detector": "ORB", "ratio": 0.8, "transform": "affine",
                                 "unknown_key": 1})
    assert cfg.detector == "ORB"
    assert cfg.transform == "affine"
    assert abs(cfg.ratio - 0.8) < 1e-6
    assert set(cfg.to_dict()) >= {"detector", "ratio", "transform", "max_features"}


# --------------------------------------------------------------------------- #
# 特征检测
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("detector", DETECTORS)
def test_detector_returns_keypoints_and_descriptors(detector):
    image, _, _ = load_pair("pair1")
    feats = detect_features(image, MatchConfig(detector=detector, max_features=800))
    assert len(feats.keypoints) > 100
    assert feats.descriptors is not None
    assert feats.descriptors.shape[0] == len(feats.keypoints)
    if detector == "SIFT":
        assert feats.descriptors.shape[1] == 128
    elif detector == "ORB":
        assert feats.descriptors.shape[1] == 32


def test_max_features_is_respected():
    image, _, _ = load_pair("pair1")
    feats = detect_features(image, MatchConfig(max_features=300))
    assert len(feats.keypoints) <= 300


def test_max_side_resizes_working_image():
    image, _, _ = load_pair("pair1")
    feats = detect_features(image, MatchConfig(max_side=640))
    assert max(feats.image.shape[:2]) <= 640
    assert 0 < feats.scale <= 1.0


# --------------------------------------------------------------------------- #
# 匹配
# --------------------------------------------------------------------------- #
def test_ratio_test_filters_matches():
    a, b, _ = load_pair("pair1")
    cfg_strict = MatchConfig(ratio=0.6, max_features=1500)
    cfg_loose = MatchConfig(ratio=0.95, max_features=1500)
    fa, fb = detect_features(a, cfg_strict), detect_features(b, cfg_strict)
    strict, raw_strict, _ = match_features(fa, fb, cfg_strict)
    loose, raw_loose, _ = match_features(fa, fb, cfg_loose)
    assert 0 < len(strict) <= len(loose)
    assert raw_strict == raw_loose


def test_cross_check_matching_returns_mutual_matches():
    a, b, _ = load_pair("pair2")
    cfg = MatchConfig(detector="ORB", matcher="bf", cross_check=True, max_features=1200)
    fa, fb = detect_features(a, cfg), detect_features(b, cfg)
    matches, raw, name = match_features(fa, fb, cfg)
    assert "CC" in name
    assert 0 < len(matches) <= raw


def test_flann_matching_works_for_binary_descriptors():
    a, b, _ = load_pair("pair2")
    cfg = MatchConfig(detector="ORB", matcher="flann", max_features=1200)
    fa, fb = detect_features(a, cfg), detect_features(b, cfg)
    matches, _, name = match_features(fa, fb, cfg)
    assert name.startswith("FLANN")
    assert len(matches) > 50


# --------------------------------------------------------------------------- #
# 几何估计
# --------------------------------------------------------------------------- #
def test_ransac_recovers_known_homography_with_outliers():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 600, size=(200, 2)).astype(np.float32)
    H_true = np.array([[1.02, -0.06, 24.0],
                       [0.05, 0.98, -12.0],
                       [8e-5, 3e-5, 1.0]], dtype=np.float64)
    dst = transform_points(src, H_true)
    dst += rng.normal(0, 0.6, dst.shape)
    outlier_idx = rng.choice(len(dst), 60, replace=False)
    dst[outlier_idx] += rng.uniform(-90, 90, size=(60, 2))

    H, mask, method, _ = estimate_transform(src, dst, MatchConfig(ransac_thresh=2.0))
    assert H is not None and mask is not None
    assert method.startswith("USAC") or method == "RANSAC"
    assert mask.sum() >= 130
    inliers = mask.astype(bool)
    assert inliers[outlier_idx].mean() < 0.1

    err = np.linalg.norm(transform_points(src[inliers], H) - dst[inliers], axis=1).mean()
    assert err < 1.5


def test_affine_estimation_returns_3x3():
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 400, size=(100, 2)).astype(np.float32)
    M = np.float32([[0.9, -0.2, 30], [0.2, 0.9, -15]])
    dst = (src @ M[:, :2].T + M[:, 2]).astype(np.float32)

    H, mask, method, _ = estimate_transform(src, dst, MatchConfig(transform="affine"))
    assert H.shape == (3, 3)
    assert np.allclose(H[2], [0, 0, 1])
    assert mask.sum() >= 95
    assert method == "RANSAC"


def test_estimate_transform_rejects_too_few_points():
    H, mask, _, warnings = estimate_transform(
        np.zeros((3, 2), np.float32), np.zeros((3, 2), np.float32), MatchConfig())
    assert H is None and mask is None and warnings


def test_reprojection_errors_only_for_inliers():
    src = np.float32([[0, 0], [10, 0], [10, 10], [0, 10]])
    H = np.eye(3)
    dst = src + np.float32([[0, 0], [1, 0], [1, 1], [50, 50]])
    mask = np.array([1, 1, 1, 0], np.uint8)
    errors = reprojection_errors(src, dst, H, mask)
    assert len(errors) == 3
    assert errors.max() <= 1.5


# --------------------------------------------------------------------------- #
# 端到端
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("sid", ["pair1", "pair2", "pair3", "pair4"])
def test_end_to_end_matches_ground_truth(sid):
    a, b, H_gt = load_pair(sid)
    result = run_pipeline(a, b, MatchConfig())
    assert result.ok, result.message
    assert result.transform_matrix is not None
    m = result.metrics
    assert m["n_inliers"] >= 100
    assert m["reproj_rmse_px"] < 3.0
    assert m["n_matches"] >= m["n_inliers"] > 0

    # 与真值单应比较：图像 A 四角映射误差
    h, w = result.images["keypoints_a"].shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    err = np.linalg.norm(transform_points(corners, result.transform_matrix)
                         - transform_points(corners, H_gt), axis=1).mean()
    assert err < 3.0, f"{sid} 四角平均误差 {err:.2f}px 过大"


def test_end_to_end_produces_all_visual_outputs():
    a, b, _ = load_pair("pair1")
    result = run_pipeline(a, b, MatchConfig(max_features=1200, max_side=800))
    assert result.ok
    for key in ("keypoints_a", "keypoints_b", "warped_a", "overlay", "checker",
                "difference", "panorama"):
        assert result.images[key] is not None
        assert result.images[key].size > 0
    # 配准输出与参考图 B 的处理分辨率一致
    work_w, work_h = result.metrics["work_size_b"]
    assert result.images["overlay"].shape[:2] == (work_h, work_w)
    assert result.images["panorama"].shape[1] >= b.shape[1] * 0.5


def test_affine_end_to_end_pipeline():
    a, b, _ = load_pair("pair1")
    result = run_pipeline(a, b, MatchConfig(transform="affine", max_features=2000))
    assert result.ok
    assert result.transform_matrix.shape == (3, 3)
    assert np.allclose(result.transform_matrix[2], [0, 0, 1], atol=1e-6)
    # 仿射模型无法表达透视，内点率低于单应属正常，但应仍能稳定估计
    assert result.metrics["inlier_ratio"] > 0.2
    assert result.metrics["reproj_rmse_px"] < 5.0


def test_low_texture_image_reports_failure():
    blank_a = np.full((240, 320, 3), 128, np.uint8)
    blank_b = blank_a.copy()
    result = run_pipeline(blank_a, blank_b, MatchConfig())
    assert not result.ok
    assert result.message


def test_tiny_and_invalid_images_are_rejected():
    small = np.zeros((20, 20, 3), np.uint8)
    normal = np.zeros((200, 200, 3), np.uint8)
    result = run_pipeline(small, normal, MatchConfig())
    assert not result.ok
    assert "尺寸过小" in result.message


def test_metrics_json_is_serializable():
    a, b, _ = load_pair("pair1")
    result = run_pipeline(a, b, MatchConfig(max_features=1000, max_side=640))
    payload = result.to_json()
    text = json.dumps(payload, ensure_ascii=False)
    assert "transform" in payload and "metrics" in payload
    assert len(text) > 100
    assert payload["transform"]["matrix"] is not None
    assert len(payload["transform"]["matrix"]) == 3
