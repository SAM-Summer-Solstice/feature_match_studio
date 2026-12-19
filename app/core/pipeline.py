"""特征点检测与匹配核心流水线（默认纯 CPU / OpenCV；可选 GPU 深度增强）。

流水线阶段：
1. 预处理（等比缩放，限制最长边）
2. 特征检测与描述（SIFT / ORB / AKAZE；开启深度学习增强时改用 GPU 上的 SuperPoint）
3. 特征匹配（BF / FLANN，KNN + Lowe 比值检验 / 交叉验证；深度增强路径为 LightGlue）
4. 几何变换估计（RANSAC/USAC_MAGSAC，单应矩阵或仿射矩阵）
5. 内点/外点划分、重投影误差计算
6. 图像配准（透视变换 + 融合/棋盘格/差值）+ 全景拼接

所有函数均为纯函数，便于单元测试与复现。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from app.core.deep_optional import (deep_enabled, deep_last_error,
                                    run_deep_matching)

DETECTORS = ("SIFT", "ORB", "AKAZE")
TRANSFORMS = ("homography", "affine")
MATCHERS = ("auto", "bf", "flann")

MIN_IMAGE_SIDE = 48


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
@dataclass
class MatchConfig:
    detector: str = "SIFT"
    max_features: int = 4000
    ratio: float = 0.75
    matcher: str = "auto"
    cross_check: bool = False
    ransac_thresh: float = 3.0
    transform: str = "homography"
    ransac_confidence: float = 0.999
    ransac_max_iters: int = 5000
    max_side: int = 1280
    blend_alpha: float = 0.5
    use_deep: bool = False          # True 时优先用 SuperPoint + LightGlue（GPU 优先）

    def __post_init__(self) -> None:
        self.detector = str(self.detector).upper()
        if self.detector not in DETECTORS:
            self.detector = "SIFT"
        self.matcher = str(self.matcher).lower()
        if self.matcher not in MATCHERS:
            self.matcher = "auto"
        self.transform = str(self.transform).lower()
        if self.transform not in TRANSFORMS:
            self.transform = "homography"

        self.max_features = int(np.clip(int(self.max_features), 200, 20000))
        self.ratio = float(np.clip(float(self.ratio), 0.3, 0.98))
        self.ransac_thresh = float(np.clip(float(self.ransac_thresh), 0.5, 20.0))
        self.ransac_confidence = float(np.clip(float(self.ransac_confidence), 0.9, 0.9999))
        self.ransac_max_iters = int(np.clip(int(self.ransac_max_iters), 100, 50000))
        self.max_side = int(np.clip(int(self.max_side), 320, 2400))
        self.blend_alpha = float(np.clip(float(self.blend_alpha), 0.1, 0.9))
        self.cross_check = bool(self.cross_check)
        self.use_deep = bool(self.use_deep)

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector": self.detector,
            "max_features": self.max_features,
            "ratio": round(self.ratio, 3),
            "matcher": self.matcher,
            "cross_check": self.cross_check,
            "ransac_thresh": round(self.ransac_thresh, 2),
            "transform": self.transform,
            "ransac_confidence": self.ransac_confidence,
            "ransac_max_iters": self.ransac_max_iters,
            "max_side": self.max_side,
            "blend_alpha": round(self.blend_alpha, 2),
            "use_deep": self.use_deep,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "MatchConfig":
        if not data:
            return cls()
        allowed = {"detector", "max_features", "ratio", "matcher", "cross_check",
                   "ransac_thresh", "transform", "ransac_confidence",
                   "ransac_max_iters", "max_side", "blend_alpha", "use_deep"}
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key in allowed and value is not None and value != "":
                kwargs[key] = value
        try:
            return cls(**kwargs)
        except (TypeError, ValueError):
            return cls()


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class FeatureSet:
    image: np.ndarray              # 处理分辨率下的 BGR 图
    gray: np.ndarray
    keypoints: list[cv2.KeyPoint]
    descriptors: np.ndarray | None
    scale: float                   # 原图 -> 处理图的缩放比


@dataclass
class PipelineResult:
    ok: bool
    message: str
    config: MatchConfig
    transform_matrix: np.ndarray | None = None
    inlier_mask: np.ndarray | None = None
    matches: list = field(default_factory=list)
    keypoints_a: list = field(default_factory=list)
    keypoints_b: list = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    images: dict[str, np.ndarray] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    transform_info: dict[str, Any] = field(default_factory=dict)
    matched_points: dict[str, list] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        """转换为可直接 JSON 序列化的摘要（不含图像）。"""
        matrix = None
        if self.transform_matrix is not None:
            matrix = [[round(float(v), 8) for v in row] for row in self.transform_matrix]
        return {
            "ok": self.ok,
            "message": self.message,
            "params": self.config.to_dict(),
            "transform": {
                "type": self.config.transform,
                "matrix": matrix,
                "info": self.transform_info,
            },
            "metrics": self.metrics,
            "timings_ms": {k: round(float(v), 2) for k, v in self.timings.items()},
            "warnings": self.warnings,
            "matched_points": self.matched_points,
        }


# --------------------------------------------------------------------------- #
# 预处理与检测
# --------------------------------------------------------------------------- #
def _prepare(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        image = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    return image, scale


def ensure_bgr(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("图像为空")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def create_detector(name: str, max_features: int):
    """按名称创建 OpenCV 检测器（特征点数上限为软限制）。"""
    name = name.upper()
    if name == "ORB":
        return cv2.ORB_create(nfeatures=int(max_features), scaleFactor=1.2, nlevels=8,
                              edgeThreshold=19, fastThreshold=12)
    if name == "AKAZE":
        return cv2.AKAZE_create(descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB,
                                descriptor_size=0, descriptor_channels=3,
                                threshold=0.0008, nOctaves=4, nOctaveLayers=4,
                                diffusivity=cv2.KAZE_DIFF_PM_G2)
    return cv2.SIFT_create(nfeatures=int(max_features), contrastThreshold=0.02,
                           edgeThreshold=12, sigma=1.6)


def detect_features(image: np.ndarray, cfg: MatchConfig) -> FeatureSet:
    """在图像上检测关键点并计算描述子。"""
    bgr = ensure_bgr(image)
    bgr, scale = _prepare(bgr, cfg.max_side)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray) if cfg.detector == "ORB" else gray

    detector = create_detector(cfg.detector, cfg.max_features)
    keypoints, descriptors = detector.detectAndCompute(gray, None)

    if keypoints and len(keypoints) > cfg.max_features:
        order = np.argsort([-kp.response for kp in keypoints])[: cfg.max_features]
        keypoints = [keypoints[i] for i in order]
        descriptors = descriptors[order] if descriptors is not None else None
    if descriptors is not None and len(descriptors) == 0:
        descriptors = None
    return FeatureSet(image=bgr, gray=gray, keypoints=list(keypoints or []),
                      descriptors=descriptors, scale=scale)


def feature_set_from_points(image: np.ndarray, points: np.ndarray,
                            scale: float) -> FeatureSet:
    """把深度学习检测出的像素坐标包装成与传统检测器一致的 FeatureSet。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints = [cv2.KeyPoint(float(x), float(y), 6.0, 0.0) for x, y in points]
    return FeatureSet(image=image, gray=gray, keypoints=keypoints,
                      descriptors=None, scale=scale)


# --------------------------------------------------------------------------- #
# 匹配
# --------------------------------------------------------------------------- #
def _create_matcher(detector: str, matcher: str, cross_check: bool):
    use_flann = matcher == "flann" or (matcher == "auto" and detector != "SIFT")
    if detector == "SIFT":
        if use_flann:
            index_params = dict(algorithm=1, trees=5)  # FLANN_INDEX_KDTREE
            return cv2.FlannBasedMatcher(index_params, dict(checks=64)), "FLANN-KDTree"
        return cv2.BFMatcher(cv2.NORM_L2, crossCheck=cross_check), "BF-L2"
    if use_flann:
        # ORB / AKAZE 为二进制描述子，使用 LSH 索引
        index_params = dict(algorithm=6, table_number=12, key_size=20,
                            multi_probe_level=2)  # FLANN_INDEX_LSH
        return cv2.FlannBasedMatcher(index_params, dict(checks=48)), "FLANN-LSH"
    return cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=cross_check), "BF-Hamming"


def match_features(feature_a: FeatureSet, feature_b: FeatureSet,
                   cfg: MatchConfig) -> tuple[list, int, str]:
    """KNN 匹配 + Lowe 比值检验（或交叉验证）。

    返回 (筛选后的匹配列表, 比值检验前的候选匹配数, 匹配器名称)。
    """
    if feature_a.descriptors is None or feature_b.descriptors is None:
        return [], 0, "-"

    matcher, matcher_name = _create_matcher(cfg.detector, cfg.matcher, cfg.cross_check)

    if cfg.cross_check and matcher_name.startswith("BF"):
        # BF + crossCheck 模式：只保留互为最近邻的匹配
        raw = matcher.match(feature_a.descriptors, feature_b.descriptors)
        return list(raw), len(raw), matcher_name + "+CC"

    knn = matcher.knnMatch(feature_a.descriptors, feature_b.descriptors, k=2)
    raw_count = sum(1 for pair in knn if pair)
    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair[0], pair[1]
        if m.distance < cfg.ratio * n.distance:
            good.append(m)
    return good, raw_count, matcher_name


# --------------------------------------------------------------------------- #
# 几何变换估计
# --------------------------------------------------------------------------- #
def _to_points(keypoints: list[cv2.KeyPoint]) -> np.ndarray:
    return np.float32([kp.pt for kp in keypoints])


def estimate_transform(pts_a: np.ndarray, pts_b: np.ndarray, cfg: MatchConfig
                       ) -> tuple[np.ndarray | None, np.ndarray | None, str, list[str]]:
    """RANSAC 鲁棒估计 A->B 的几何变换，返回 (3x3 矩阵, 内点掩膜, 实际方法, 警告)。"""
    warnings: list[str] = []
    if len(pts_a) < 4:
        return None, None, "-", ["有效匹配点少于 4 个，无法估计几何变换"]

    if cfg.transform == "affine":
        method_used = "RANSAC"
        M, mask = cv2.estimateAffine2D(
            pts_a, pts_b, method=cv2.RANSAC,
            ransacReprojThreshold=cfg.ransac_thresh,
            maxIters=cfg.ransac_max_iters, confidence=cfg.ransac_confidence,
            refineIters=10)
        if M is None or mask is None:
            return None, None, method_used, warnings + ["仿射变换估计失败"]
        H = np.vstack([M, [0.0, 0.0, 1.0]])
        return H, mask.ravel().astype(np.uint8), method_used, warnings

    candidates = ["USAC_MAGSAC", "USAC_PROSAC", "RANSAC"]
    method_used = "RANSAC"
    for name in candidates:
        flag = getattr(cv2, name, None)
        if flag is None:
            continue
        try:
            H, mask = cv2.findHomography(
                pts_a, pts_b, method=flag,
                ransacReprojThreshold=cfg.ransac_thresh,
                maxIters=cfg.ransac_max_iters, confidence=cfg.ransac_confidence)
        except cv2.error as exc:  # pragma: no cover - 依赖 OpenCV 版本
            warnings.append(f"{name} 不可用（{exc.__class__.__name__}），尝试下一方法")
            continue
        if H is not None and mask is not None:
            method_used = name
            break
    else:
        return None, None, method_used, warnings + ["单应矩阵估计失败"]

    if H is not None and abs(np.linalg.det(H)) < 1e-12:
        return None, None, method_used, warnings + ["估计出的单应矩阵不可逆（退化）"]
    return H, mask.ravel().astype(np.uint8), method_used, warnings


def transform_points(points: np.ndarray, H: np.ndarray) -> np.ndarray:
    pts = np.hstack([points, np.ones((len(points), 1), np.float64)])
    proj = pts @ H.T
    w = proj[:, 2:3]
    w[np.abs(w) < 1e-12] = 1e-12
    return proj[:, :2] / w


def reprojection_errors(pts_a: np.ndarray, pts_b: np.ndarray,
                        H: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if len(pts_a) == 0:
        return np.zeros(0)
    proj = transform_points(pts_a, H)
    err = np.linalg.norm(proj - pts_b, axis=1)
    return err[mask.astype(bool)] if mask is not None else err


def describe_transform(H: np.ndarray, size_a: tuple[int, int]) -> dict[str, Any]:
    """用四角点的仿射近似给出可解释的变换解读（旋转角/缩放/平移）。"""
    w, h = size_a
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    mapped = transform_points(corners, H)
    src_mid = corners.mean(axis=0)
    dst_mid = mapped.mean(axis=0)
    v_src = corners[1] - corners[0]
    v_dst = mapped[1] - mapped[0]
    angle = math.degrees(math.atan2(v_dst[1], v_dst[0]) - math.atan2(v_src[1], v_src[0]))
    angle = (angle + 180) % 360 - 180

    def _len(v: np.ndarray) -> float:
        return float(np.linalg.norm(v))

    scale_x = _len(v_dst) / max(_len(v_src), 1e-9)
    scale_y = _len(mapped[3] - mapped[0]) / max(_len(corners[3] - corners[0]), 1e-9)
    # 透视强度：四角映射后对角线的非平行程度
    persp = float(np.abs(H[2, 0]) * w + np.abs(H[2, 1]) * h)

    return {
        "rotation_deg": round(angle, 2),
        "scale_x": round(scale_x, 3),
        "scale_y": round(scale_y, 3),
        "translation_px": [round(float(dst_mid[0] - src_mid[0]), 1),
                           round(float(dst_mid[1] - src_mid[1]), 1)],
        "perspective_strength": round(persp, 4),
        "corner_shift_px": round(float(np.mean(np.linalg.norm(mapped - corners, axis=1))), 2),
        "degenerate": bool(abs(np.linalg.det(H[:2, :2])) < 1e-9),
    }


# --------------------------------------------------------------------------- #
# 配准与拼接
# --------------------------------------------------------------------------- #
def warp_to_reference(image: np.ndarray, H: np.ndarray, size: tuple[int, int]
                      ) -> tuple[np.ndarray, np.ndarray]:
    """把 image 按 H 变换到参考图坐标系，返回 (变换图, 有效区掩膜)。"""
    warped = cv2.warpPerspective(image, H, size, flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.ones(image.shape[:2], np.uint8) * 255, H, size,
                               flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=0)
    return warped, mask


def blend_images(warped: np.ndarray, reference: np.ndarray, mask: np.ndarray,
                 alpha: float = 0.5) -> np.ndarray:
    out = reference.copy()
    valid = mask > 0
    out[valid] = (warped[valid].astype(np.float32) * alpha
                  + reference[valid].astype(np.float32) * (1 - alpha)).astype(np.uint8)
    return out


def checkerboard_blend(warped: np.ndarray, reference: np.ndarray, mask: np.ndarray,
                       tile: int = 64) -> np.ndarray:
    h, w = reference.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    pattern = (((yy // tile) + (xx // tile)) % 2).astype(np.uint8) * 255
    pattern = cv2.cvtColor(pattern, cv2.COLOR_GRAY2BGR)
    out = np.where(pattern > 0, warped, reference)
    out = np.where((mask > 0)[..., None], out, reference)
    return out.astype(np.uint8)


def difference_map(warped: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> np.ndarray:
    diff = cv2.absdiff(warped, reference)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    gray = np.where(mask > 0, gray, 0).astype(np.uint8)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    heat = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    heat[mask == 0] = (32, 32, 32)
    return heat


def build_panorama(image_a: np.ndarray, image_b: np.ndarray, H: np.ndarray,
                   max_width: int = 4000) -> np.ndarray | None:
    """把 A 按 H 变换到 B 的坐标系并做羽化融合，得到两图拼接全景。"""
    hb, wb = image_b.shape[:2]
    ha, wa = image_a.shape[:2]
    corners = np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]]).reshape(-1, 1, 2)
    mapped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    all_pts = np.vstack([mapped, np.float32([[0, 0], [wb, 0], [wb, hb], [0, hb]])])
    x_min, y_min = np.floor(all_pts.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(all_pts.max(axis=0)).astype(int)
    width, height = x_max - x_min, y_max - y_min
    if width <= 0 or height <= 0 or width > max_width or height > max_width:
        return None

    T = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], np.float64)
    H_a = T @ H
    warped_a, mask_a = warp_to_reference(image_a, H_a, (width, height))
    canvas_b = np.zeros((height, width, 3), np.uint8)
    mask_b = np.zeros((height, width), np.uint8)
    canvas_b[-y_min:-y_min + hb, -x_min:-x_min + wb] = image_b
    mask_b[-y_min:-y_min + hb, -x_min:-x_min + wb] = 255

    # 距离变换羽化，消除拼接缝
    dist_a = cv2.distanceTransform((mask_a > 0).astype(np.uint8), cv2.DIST_L2, 3)
    dist_b = cv2.distanceTransform((mask_b > 0).astype(np.uint8), cv2.DIST_L2, 3)
    w_a = dist_a / max(float(max(dist_a.max(), dist_b.max())), 1e-6)
    w_b = dist_b / max(float(max(dist_a.max(), dist_b.max())), 1e-6)
    weight_sum = w_a + w_b
    weight_sum[weight_sum < 1e-6] = 1.0
    pano = (warped_a.astype(np.float32) * (w_a / weight_sum)[..., None]
            + canvas_b.astype(np.float32) * (w_b / weight_sum)[..., None])
    pano[(mask_a == 0) & (mask_b == 0)] = 0
    return np.clip(pano, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run_pipeline(image_a: np.ndarray, image_b: np.ndarray,
                 cfg: MatchConfig | None = None) -> PipelineResult:
    """执行完整的检测-匹配-鲁棒估计-配准流程。"""
    cfg = cfg or MatchConfig()
    t_start = time.perf_counter()
    timings: dict[str, float] = {}

    try:
        image_a = ensure_bgr(image_a)
        image_b = ensure_bgr(image_b)
    except ValueError as exc:
        return PipelineResult(ok=False, message=str(exc), config=cfg)

    for name, img in (("图像 A", image_a), ("图像 B", image_b)):
        if min(img.shape[:2]) < MIN_IMAGE_SIDE:
            return PipelineResult(ok=False, message=f"{name} 尺寸过小（最短边需 ≥ {MIN_IMAGE_SIDE} 像素）",
                                  config=cfg)

    pre_warnings: list[str] = []
    deep_result: dict[str, Any] | None = None
    if cfg.use_deep or deep_enabled():
        # 深度学习路径：检测 + 描述 + 匹配一次完成，GPU 可用时在 GPU 上推理
        t0 = time.perf_counter()
        prepared_a, scale_a = _prepare(image_a, cfg.max_side)
        prepared_b, scale_b = _prepare(image_b, cfg.max_side)
        deep_result = run_deep_matching(prepared_a, prepared_b, cfg.max_features)
        timings["deep"] = (time.perf_counter() - t0) * 1000

    if deep_result is not None:
        fa = feature_set_from_points(prepared_a, deep_result["keypoints_a"], scale_a)
        fb = feature_set_from_points(prepared_b, deep_result["keypoints_b"], scale_b)
        if len(fa.keypoints) < 4 or len(fb.keypoints) < 4:
            return PipelineResult(
                ok=False, config=cfg, timings=timings, warnings=pre_warnings,
                message=f"SuperPoint 特征点过少（A: {len(fa.keypoints)}，B: {len(fb.keypoints)}），"
                        f"请提高 max_side 或更换纹理更丰富的图像")
        matches = [cv2.DMatch(int(i), int(j), 0.0)
                   for i, j in deep_result["match_indices"]]
        raw_count = len(matches)
        if len(matches) < 4:
            return PipelineResult(
                ok=False, config=cfg, timings=timings, warnings=pre_warnings,
                message=f"LightGlue 仅给出 {len(matches)} 对可靠匹配，无法估计几何变换；"
                        f"可提高 max_side 或更换纹理更丰富的图像")
        matcher_name = f'{deep_result["backend"]}（{deep_result["device"]}）'
        timings.update({k + "_deep": v for k, v in deep_result["timings_ms"].items()})
    else:
        if cfg.use_deep or deep_enabled():
            pre_warnings.append(f"深度学习增强不可用，已回退传统 {cfg.detector}："
                                f"{deep_last_error()}")

        t0 = time.perf_counter()
        fa = detect_features(image_a, cfg)
        timings["detect_a"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        fb = detect_features(image_b, cfg)
        timings["detect_b"] = (time.perf_counter() - t0) * 1000

        if len(fa.keypoints) < 4 or len(fb.keypoints) < 4:
            return PipelineResult(
                ok=False, config=cfg, timings=timings, warnings=pre_warnings,
                message=f"特征点过少（A: {len(fa.keypoints)}，B: {len(fb.keypoints)}），请降低特征点阈值或更换纹理更丰富的图像")

        t0 = time.perf_counter()
        matches, raw_count, matcher_name = match_features(fa, fb, cfg)
        timings["match"] = (time.perf_counter() - t0) * 1000

        if len(matches) < 4:
            return PipelineResult(
                ok=False, config=cfg, timings=timings, warnings=pre_warnings,
                message=f"比值检验后仅剩 {len(matches)} 个匹配点，无法估计几何变换；可适当提高比值阈值（如 0.85）")

    pts_a = _to_points(fa.keypoints)
    pts_b = _to_points(fb.keypoints)
    src = np.float32([pts_a[m.queryIdx] for m in matches])
    dst = np.float32([pts_b[m.trainIdx] for m in matches])

    t0 = time.perf_counter()
    H, mask, method_used, transform_warnings = estimate_transform(src, dst, cfg)
    timings["ransac"] = (time.perf_counter() - t0) * 1000
    warnings = pre_warnings + transform_warnings

    if H is None or mask is None:
        return PipelineResult(ok=False, config=cfg, timings=timings,
                              message="RANSAC 未能估计出可靠的单应/仿射变换，" + "；".join(warnings),
                              warnings=warnings,
                              metrics={"n_keypoints_a": len(fa.keypoints),
                                       "n_keypoints_b": len(fb.keypoints),
                                       "n_matches": len(matches),
                                       "n_raw_matches": raw_count})

    t0 = time.perf_counter()
    errors = reprojection_errors(src, dst, H, mask)
    warped, warp_mask = warp_to_reference(fa.image, H, (fb.image.shape[1], fb.image.shape[0]))
    overlay = blend_images(warped, fb.image, warp_mask, cfg.blend_alpha)
    checker = checkerboard_blend(warped, fb.image, warp_mask)
    diff = difference_map(warped, fb.image, warp_mask)
    pano = build_panorama(fa.image, fb.image, H)
    timings["warp"] = (time.perf_counter() - t0) * 1000

    n_inliers = int(mask.sum())
    n_matches = len(matches)
    coverage = float(warp_mask.mean() / 255.0)

    inlier_pts_a = src[mask.astype(bool)]
    inlier_pts_b = dst[mask.astype(bool)]
    if len(inlier_pts_a) >= 3:
        span = inlier_pts_a.max(axis=0) - inlier_pts_a.min(axis=0)
        bbox_ratio = float(span[0] * span[1]) / float(fa.image.shape[0] * fa.image.shape[1])
    else:
        bbox_ratio = 0.0

    metrics: dict[str, Any] = {
        "n_keypoints_a": len(fa.keypoints),
        "n_keypoints_b": len(fb.keypoints),
        "n_raw_matches": int(raw_count),
        "n_matches": n_matches,
        "n_inliers": n_inliers,
        "n_outliers": n_matches - n_inliers,
        "ratio_pass_rate": round(n_matches / max(raw_count, 1), 4),
        "inlier_ratio": round(n_inliers / max(n_matches, 1), 4),
        "reproj_mean_px": round(float(errors.mean()) if len(errors) else 0.0, 3),
        "reproj_median_px": round(float(np.median(errors)) if len(errors) else 0.0, 3),
        "reproj_rmse_px": round(float(np.sqrt(np.mean(errors ** 2))) if len(errors) else 0.0, 3),
        "reproj_p95_px": round(float(np.percentile(errors, 95)) if len(errors) else 0.0, 3),
        "reproj_max_px": round(float(errors.max()) if len(errors) else 0.0, 3),
        "overlap_ratio": round(coverage, 4),
        "inlier_bbox_ratio": round(bbox_ratio, 4),
        "matcher": matcher_name,
        "ransac_method": method_used,
        "scale_a": round(fa.scale, 4),
        "scale_b": round(fb.scale, 4),
        "work_size_a": [int(fa.image.shape[1]), int(fa.image.shape[0])],
        "work_size_b": [int(fb.image.shape[1]), int(fb.image.shape[0])],
        "descriptor_dim": (int(deep_result["descriptor_dim"]) if deep_result is not None
                           else int(fa.descriptors.shape[1]) if fa.descriptors is not None else 0),
        "engine": (f'deep:{deep_result["device"]}' if deep_result is not None
                   else "classical:cpu"),
        "panorama_size": [int(pano.shape[1]), int(pano.shape[0])] if pano is not None else [0, 0],
    }
    timings["total"] = (time.perf_counter() - t_start) * 1000
    metrics.update({f"time_{k}_ms": round(v, 2) for k, v in timings.items()})

    if n_inliers < 8:
        warnings.append("内点数量偏少（<8），估计结果可能不稳定")
    if metrics["inlier_ratio"] < 0.3:
        warnings.append("内点率低于 30%，建议提高比值阈值或更换检测器")
    if bbox_ratio < 0.12:
        warnings.append("内点分布过于集中（占画面不足 12%），可能被移动物体或局部结构主导，请检查配准结果")

    images = {
        "keypoints_a": fa.image.copy(),
        "keypoints_b": fb.image.copy(),
        "matches_before": None,  # 由可视化模块填充
        "matches_after": None,
        "warped_a": warped,
        "overlay": overlay,
        "checker": checker,
        "difference": diff,
        "panorama": pano if pano is not None else np.zeros((8, 8, 3), np.uint8),
    }

    return PipelineResult(
        ok=True,
        message="匹配与配准成功",
        config=cfg,
        transform_matrix=H,
        inlier_mask=mask,
        matches=matches,
        keypoints_a=fa.keypoints,
        keypoints_b=fb.keypoints,
        metrics=metrics,
        images=images,
        timings=timings,
        warnings=warnings,
        transform_info=describe_transform(H, (fa.image.shape[1], fa.image.shape[0])),
        matched_points={
            "inliers_a": [[round(float(x), 1), round(float(y), 1)] for x, y in inlier_pts_a],
            "inliers_b": [[round(float(x), 1), round(float(y), 1)] for x, y in inlier_pts_b],
        },
    )
