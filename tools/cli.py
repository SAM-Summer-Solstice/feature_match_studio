"""命令行入口：对两张图像执行特征点检测与匹配，并输出全部结果图与指标。

示例：
    python tools/cli.py --a data/a.jpg --b data/b.jpg --out runs/exp1
    python tools/cli.py --a data/a.jpg --b data/b.jpg --detector ORB --transform affine
命令行参数与网页端完全一致，便于复现网页上得到的结果。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.pipeline import MatchConfig, run_pipeline  # noqa: E402
from app.core.report import render_outputs  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="特征点检测与匹配（SIFT/ORB/AKAZE + RANSAC）")
    parser.add_argument("--a", required=True, help="图像 A 路径")
    parser.add_argument("--b", required=True, help="图像 B 路径")
    parser.add_argument("--out", default="runs/cli", help="输出目录")
    parser.add_argument("--detector", default="SIFT", choices=["SIFT", "ORB", "AKAZE"])
    parser.add_argument("--max-features", type=int, default=4000)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--matcher", default="auto", choices=["auto", "bf", "flann"])
    parser.add_argument("--cross-check", action="store_true")
    parser.add_argument("--ransac-thresh", type=float, default=3.0)
    parser.add_argument("--transform", default="homography", choices=["homography", "affine"])
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--deep", action="store_true",
                        help="改用 SuperPoint + LightGlue 深度学习匹配（GPU 优先，不可用时自动回退）")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None,
                        help="深度学习推理设备，默认 auto（有 GPU 用 GPU）")
    return parser.parse_args()


def read_image(path: str) -> np.ndarray | None:
    """读取图像；用 imdecode 以兼容 Windows 下的中文路径。"""
    try:
        data = np.fromfile(str(Path(path).expanduser()), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main() -> int:
    args = parse_args()
    if args.device:
        os.environ["FMS_DEEP_DEVICE"] = args.device
    if args.deep:
        os.environ["FMS_ENABLE_DEEP"] = "1"

    image_a = read_image(args.a)
    image_b = read_image(args.b)
    if image_a is None:
        print(f"[错误] 无法读取图像 A：{args.a}")
        return 2
    if image_b is None:
        print(f"[错误] 无法读取图像 B：{args.b}")
        return 2

    cfg = MatchConfig(
        detector=args.detector, max_features=args.max_features, ratio=args.ratio,
        matcher=args.matcher, cross_check=args.cross_check,
        ransac_thresh=args.ransac_thresh, transform=args.transform,
        max_side=args.max_side, blend_alpha=args.alpha, use_deep=args.deep,
    )
    result = run_pipeline(image_a, image_b, cfg)
    out_dir = Path(args.out)
    files = render_outputs(result, out_dir, image_a, image_b)

    payload = result.to_json()
    payload["input"] = {"a": str(args.a), "b": str(args.b)}
    payload["files"] = files
    (out_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if not result.ok:
        print(f"[失败] {result.message}")
        return 1

    m = result.metrics
    print("=" * 62)
    print(f"计算引擎：{m.get('engine', '-')}（匹配器 {m.get('matcher')}）")
    print(f"特征点：A={m['n_keypoints_a']}  B={m['n_keypoints_b']}")
    print(f"匹配：比值检验后 {m['n_matches']} 对，内点 {m['n_inliers']}，外点 {m['n_outliers']}"
          f"，内点率 {m['inlier_ratio'] * 100:.1f}%")
    print(f"重投影误差：均值 {m['reproj_mean_px']} px，RMSE {m['reproj_rmse_px']} px")
    print(f"总耗时：{m['time_total_ms']} ms")
    if result.warnings:
        print("提示：" + "；".join(result.warnings))
    print(f"变换矩阵（A→B）：\n{result.transform_matrix}")
    print(f"结果图：{out_dir}")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
