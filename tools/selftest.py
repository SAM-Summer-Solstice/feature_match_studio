"""端到端自测脚本：在全部内置样例上跑完整流程，输出结果图与指标汇总。

用法：
    python tools/selftest.py                # 全部样例 × 3 种检测器
    python tools/selftest.py --quick        # 只跑 SIFT
结果目录：artifacts/selftest/
汇总文件：artifacts/selftest/summary.json、summary.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.pipeline import MatchConfig, run_pipeline, transform_points  # noqa: E402
from app.core.report import render_outputs  # noqa: E402

SAMPLES = ROOT / "app" / "samples"
OUT_ROOT = ROOT / "artifacts" / "selftest"


def corner_error(result, H_gt: np.ndarray) -> float:
    h, w = result.images["keypoints_a"].shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    est = transform_points(corners, result.transform_matrix)
    gt = transform_points(corners, H_gt)
    return float(np.linalg.norm(est - gt, axis=1).mean())


def main() -> int:
    parser = argparse.ArgumentParser(description="特征点检测与匹配端到端自测")
    parser.add_argument("--quick", action="store_true", help="只跑 SIFT")
    args = parser.parse_args()

    manifest = json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))
    detectors = ["SIFT"] if args.quick else ["SIFT", "ORB", "AKAZE"]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    rows = []
    failures = 0
    for entry in manifest:
        image_a = cv2.imread(str(SAMPLES / entry["image_a"]))
        image_b = cv2.imread(str(SAMPLES / entry["image_b"]))
        H_gt = np.array(entry["ground_truth_h"], dtype=np.float64)

        combos = [(det, "homography") for det in detectors]
        if not args.quick:
            combos.append(("SIFT", "affine"))

        for detector, transform in combos:
            cfg = MatchConfig(detector=detector, transform=transform)
            t0 = time.perf_counter()
            result = run_pipeline(image_a, image_b, cfg)
            elapsed = (time.perf_counter() - t0) * 1000

            tag = f"{entry['id']}_{detector}_{transform}"
            run_dir = OUT_ROOT / tag
            files = render_outputs(result, run_dir, image_a, image_b)

            row = {
                "pair": entry["id"],
                "name": entry["name"],
                "detector": detector,
                "transform": transform,
                "ok": bool(result.ok),
                "message": result.message,
                "elapsed_ms": round(elapsed, 1),
                "files": len(files),
            }
            if result.ok:
                m = result.metrics
                row.update({
                    "keypoints_a": m["n_keypoints_a"],
                    "keypoints_b": m["n_keypoints_b"],
                    "raw_matches": m["n_raw_matches"],
                    "matches": m["n_matches"],
                    "inliers": m["n_inliers"],
                    "outliers": m["n_outliers"],
                    "inlier_ratio": m["inlier_ratio"],
                    "reproj_rmse_px": m["reproj_rmse_px"],
                    "reproj_mean_px": m["reproj_mean_px"],
                    "gt_corner_error_px": round(corner_error(result, H_gt), 3),
                    "ransac": m["ransac_method"],
                    "panorama": "×".join(str(v) for v in m["panorama_size"]),
                })
                (run_dir / "metrics.json").write_text(
                    json.dumps(result.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                failures += 1
            rows.append(row)
            print(f"[{'OK ' if row['ok'] else 'FAIL'}] {tag:34s} "
                  f"match={row.get('matches', 0):5d} inlier={row.get('inliers', 0):5d} "
                  f"rate={row.get('inlier_ratio', 0):.2f} "
                  f"gt_err={row.get('gt_corner_error_px', -1):.2f}px  {elapsed:.0f}ms")

    (OUT_ROOT / "summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    header = ("| 示例 | 检测器 | 变换 | 匹配 | 内点 | 内点率 | RMSE(px) | 真值角点误差(px) | 耗时(ms) |\n"
              "|---|---|---|---|---|---|---|---|---|\n")
    body = "".join(
        f"| {r['pair']} | {r['detector']} | {r['transform']} | {r.get('matches', 0)} | "
        f"{r.get('inliers', 0)} | {r.get('inlier_ratio', 0) * 100:.1f}% | "
        f"{r.get('reproj_rmse_px', 0)} | {r.get('gt_corner_error_px', -1)} | {r['elapsed_ms']:.0f} |\n"
        for r in rows)
    (OUT_ROOT / "summary.md").write_text(
        "# 自测汇总\n\n" + header + body, encoding="utf-8")

    print(f"\n共 {len(rows)} 组配置，失败 {failures} 组；结果目录：{OUT_ROOT}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
