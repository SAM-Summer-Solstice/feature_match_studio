"""可选深度学习增强（SuperPoint + LightGlue，GPU 优先，缺失时自动降级）。

设计原则：
1. 深度学习只作为"可选增强/对比项"：缺失 torch、lightglue、权重或没有可用 GPU 时，
   必须自动降级为传统 SIFT/ORB/AKAZE，绝不影响主流程。
2. 状态需要区分"没装依赖"与"装了但 GPU 用不上"（例如装的是 CPU 版 PyTorch 轮子），
   避免出现"界面显示可用、实际在 CPU 上跑"的误导。
3. 模型只初始化一次并常驻缓存，避免每次请求重复加载权重。

在 Windows + NVIDIA 显卡上启用：
    pip install -r requirements-gpu.txt     # 从 PyTorch cu128 源安装 CUDA 版 torch
    set FMS_ENABLE_DEEP=1                   # 允许深度学习增强（同时作为流水线默认开关）
    set FMS_DEEP_DEVICE=cuda                # 可选 auto / cuda / cpu，默认 auto

自检：python -m app.core.deep_optional（打印设备与依赖状态，不可用时返回码 1）
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

SUPERPOINT_WEIGHTS = "superpoint_v1.pth"
# LightGlue 的缓存文件名由 f"{weights}_{version}.pth" 生成（version = v0.1_arxiv）
LIGHTGLUE_WEIGHTS = "superpoint_lightglue_v0-1_arxiv.pth"

_TRUE_VALUES = {"1", "true", "yes", "on"}

_MODELS: dict[str, tuple[Any, Any]] = {}
_LOAD_ERROR = ""
_LAST_ERROR = ""


class DeepStatus(dict):
    """dict 形式的状态对象，便于直接序列化为 JSON。"""


def deep_enabled() -> bool:
    """是否允许深度学习增强（流水线用它决定是否优先走深度匹配）。"""
    return os.environ.get("FMS_ENABLE_DEEP", "").strip().lower() in _TRUE_VALUES


def requested_device() -> str:
    """FMS_DEEP_DEVICE 指定的目标设备，非法值回退 auto。"""
    value = os.environ.get("FMS_DEEP_DEVICE", "auto").strip().lower()
    return value if value in ("auto", "cuda", "cpu") else "auto"


def checkpoint_path(file_name: str = "") -> Path:
    """torch.hub 权重缓存目录（可用 TORCH_HOME 覆盖）。"""
    torch_home = os.environ.get("TORCH_HOME") or str(Path.home() / ".cache" / "torch")
    return Path(torch_home) / "hub" / "checkpoints" / file_name


def weights_ready() -> bool:
    """两个权重文件是否都已存在于本地缓存。"""
    return all(checkpoint_path(name).is_file()
               for name in (SUPERPOINT_WEIGHTS, LIGHTGLUE_WEIGHTS))


def deep_status() -> DeepStatus:
    """探测深度学习增强是否可用（受 FMS_ENABLE_DEEP 开关约束），返回状态与原因。"""
    return _probe(require_enabled=True)


def _probe(require_enabled: bool) -> DeepStatus:
    """构建状态对象；require_enabled=False 时忽略 FMS_ENABLE_DEEP，仅探测依赖与设备。"""
    status = DeepStatus({
        "available": False,
        "backend": "SuperPoint + LightGlue",
        "reason": "",
        "device": "cpu",
        "enabled": deep_enabled(),
        "requested_device": requested_device(),
        "torch": "",
        "torch_cuda": "",
        "cuda_available": False,
        "gpu": "",
        "weights_ready": weights_ready(),
        "error": _LAST_ERROR,
    })
    if require_enabled and not status["enabled"]:
        status["reason"] = "未启用（设置环境变量 FMS_ENABLE_DEEP=1 可尝试开启）"
        return status

    try:
        import torch
    except Exception as exc:  # pragma: no cover - 取决于本机环境
        status["reason"] = f"未安装 PyTorch：{exc.__class__.__name__}"
        return status

    status["torch"] = getattr(torch, "__version__", "")
    status["torch_cuda"] = getattr(torch.version, "cuda", None) or ""
    try:
        status["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover
        status["cuda_available"] = False
    if status["cuda_available"]:
        try:
            status["gpu"] = torch.cuda.get_device_name(0)
        except Exception:  # pragma: no cover
            status["gpu"] = "unknown"

    try:
        from lightglue import LightGlue, SuperPoint  # noqa: F401
    except Exception as exc:  # pragma: no cover
        status["reason"] = f"未安装 lightglue：{exc.__class__.__name__}"
        return status

    want_gpu = requested_device() != "cpu"
    status["device"] = "cuda" if (want_gpu and status["cuda_available"]) else "cpu"
    status["available"] = True

    notes: list[str] = []
    if status["device"] == "cuda":
        notes.append(f"GPU：{status['gpu']}")
    elif requested_device() == "cpu":
        notes.append("已通过 FMS_DEEP_DEVICE=cpu 强制使用 CPU")
    elif not status["torch_cuda"]:
        notes.append("当前 PyTorch 是 CPU 版（torch.version.cuda 为空），无法使用 GPU，"
                     "请执行 pip install -r requirements-gpu.txt 安装 CUDA 版")
    elif not status["cuda_available"]:
        notes.append("PyTorch 为 CUDA 版，但未检测到可用 GPU，"
                     "请检查显卡驱动或 CUDA_VISIBLE_DEVICES")
    if not status["weights_ready"]:
        notes.append(f"权重未就绪（首次运行会联网下载，或手动放到 "
                     f"{checkpoint_path().resolve()}）")
    status["reason"] = "已启用深度学习特征（" + "；".join(notes) + "）"
    return status


def _ensure_models(device: str, max_features: int) -> tuple[Any, Any]:
    """按 (设备, 特征点数) 缓存 SuperPoint / LightGlue 实例。"""
    global _LOAD_ERROR
    key = f"{device}:{int(max_features)}"
    if key in _MODELS:
        return _MODELS[key]
    if _LOAD_ERROR:
        raise RuntimeError(_LOAD_ERROR)

    from lightglue import LightGlue, SuperPoint

    try:
        extractor = SuperPoint(max_num_keypoints=int(max_features)).eval().to(device)
        matcher = LightGlue(features="superpoint").eval().to(device)
    except Exception as exc:  # pragma: no cover - 依赖可选权重
        message = (f"加载模型失败（{exc.__class__.__name__}: {exc}）；权重目录 "
                   f"{checkpoint_path().resolve()} 需包含 {SUPERPOINT_WEIGHTS} 与 "
                   f"{LIGHTGLUE_WEIGHTS}")
        if weights_ready():
            _LOAD_ERROR = message
        raise RuntimeError(message) from exc
    _MODELS[key] = (extractor, matcher)
    return _MODELS[key]


def run_deep_matching(image_a: np.ndarray, image_b: np.ndarray,
                      max_features: int = 2048) -> dict[str, Any] | None:
    """用 SuperPoint + LightGlue 匹配两张（已按处理分辨率缩放的）BGR 图像。

    返回值中的像素坐标与传入图像一致：
        points_a/points_b     匹配点对坐标 (M, 2)
        keypoints_a/b         全部检测点坐标 (N, 2)
        match_indices         (M, 2) 的 [A 索引, B 索引]，便于转成 cv2.DMatch
    不可用时返回 None，具体原因见 deep_last_error()。
    """
    global _LAST_ERROR
    status = _probe(require_enabled=False)
    if not status["available"]:
        _LAST_ERROR = status["reason"] or "深度学习增强不可用"
        return None

    try:  # pragma: no cover - 依赖可选包与 GPU
        import cv2
        import torch
        from lightglue.utils import numpy_image_to_torch

        device = torch.device(status["device"])
        t0 = time.perf_counter()
        extractor, matcher = _ensure_models(status["device"], max_features)
        load_ms = (time.perf_counter() - t0) * 1000

        def _to_tensor(image: np.ndarray):
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return numpy_image_to_torch(rgb).to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            feats_a = extractor.extract(_to_tensor(image_a))
            feats_b = extractor.extract(_to_tensor(image_b))
            out = matcher({"image0": feats_a, "image1": feats_b})
        infer_ms = (time.perf_counter() - t0) * 1000

        index = out["matches0"][0].detach().cpu().numpy()
        kp_a = feats_a["keypoints"][0].detach().cpu().numpy()
        kp_b = feats_b["keypoints"][0].detach().cpu().numpy()
        valid = index > -1
        idx_a = np.flatnonzero(valid).astype(np.int64)
        idx_b = index[valid].astype(np.int64)

        _LAST_ERROR = ""
        return {
            "points_a": kp_a[idx_a],
            "points_b": kp_b[idx_b],
            "keypoints_a": kp_a,
            "keypoints_b": kp_b,
            "match_indices": (np.stack([idx_a, idx_b], axis=1) if len(idx_a)
                              else np.zeros((0, 2), np.int64)),
            "descriptor_dim": int(feats_a["descriptors"].shape[-1]),
            "backend": status["backend"],
            "device": status["device"],
            "n_keypoints_a": int(len(kp_a)),
            "n_keypoints_b": int(len(kp_b)),
            "timings_ms": {"model": round(load_ms, 2), "infer": round(infer_ms, 2)},
        }
    except Exception as exc:  # pragma: no cover
        _LAST_ERROR = f"{exc.__class__.__name__}: {exc}"
        return None


def deep_last_error() -> str:
    """最近一次深度匹配失败的原因（成功时为空串）。"""
    return _LAST_ERROR


def reset_deep_cache() -> None:
    """清空模型与错误缓存（切换设备或补装权重后调用）。"""
    global _LOAD_ERROR, _LAST_ERROR
    _MODELS.clear()
    _LOAD_ERROR = ""
    _LAST_ERROR = ""


def _main() -> int:
    status = _probe(require_enabled=False)
    print(json.dumps(dict(status), ensure_ascii=False, indent=2))
    if not status["available"]:
        return 1
    try:
        import torch

        if requested_device() != "cpu" and not status["cuda_available"]:
            return 2
        if status["device"] == "cuda":
            x = torch.randn(512, 512, device="cuda")
            torch.cuda.synchronize()
            print(f"[GPU] matmul 自检通过，设备 = {torch.cuda.get_device_name(0)}，"
                  f"结果均值 = {float((x @ x).mean()):.4f}")
    except Exception as exc:  # pragma: no cover
        print(f"[GPU] 自检失败：{exc.__class__.__name__}: {exc}")
        return 3
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
