"""生成实验报告所需的补充实验数据与图表（全部为真实运行结果）。

输出：
    artifacts/report_data/sensitivity.json   参数敏感性 / 失败案例 / 阶段耗时
    artifacts/report_data/fig_*.png          报告中使用的图表

用法：python tools/report_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from app.core.pipeline import MatchConfig, run_pipeline  # noqa: E402

SAMPLES = ROOT / "app" / "samples"
OUT = ROOT / "artifacts" / "report_data"
OUT.mkdir(parents=True, exist_ok=True)

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(FONT_PATH).exists():
    font_manager.fontManager.addfont(FONT_PATH)
    plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["axes.edgecolor"] = "#cccccc"

ACCENT = "#2a9d8f"
ACCENT2 = "#e76f51"
ACCENT3 = "#457b9d"


def load_pair(sid: str):
    manifest = json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))
    entry = next(e for e in manifest if e["id"] == sid)
    a = cv2.imread(str(SAMPLES / entry["image_a"]))
    b = cv2.imread(str(SAMPLES / entry["image_b"]))
    return a, b, np.array(entry["ground_truth_h"], dtype=np.float64)


def summarize(result) -> dict:
    if not result.ok:
        return {"ok": False, "message": result.message,
                "keypoints_a": result.metrics.get("n_keypoints_a"),
                "keypoints_b": result.metrics.get("n_keypoints_b"),
                "matches": result.metrics.get("n_matches")}
    m = result.metrics
    return {
        "ok": True,
        "keypoints_a": m["n_keypoints_a"],
        "keypoints_b": m["n_keypoints_b"],
        "raw": m["n_raw_matches"],
        "matches": m["n_matches"],
        "inliers": m["n_inliers"],
        "outliers": m["n_outliers"],
        "inlier_ratio": m["inlier_ratio"],
        "rmse": m["reproj_rmse_px"],
        "time_total": m["time_total_ms"],
        "time_detect_a": m["time_detect_a_ms"],
        "time_detect_b": m["time_detect_b_ms"],
        "time_match": m["time_match_ms"],
        "time_ransac": m["time_ransac_ms"],
        "time_warp": m["time_warp_ms"],
    }


def main() -> None:
    data: dict = {}

    # ---------------- 1. Lowe 比值阈值敏感性 ----------------
    ratios = [0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    ratio_rows = []
    for sid in ("pair1", "pair4"):
        a, b, _ = load_pair(sid)
        for r in ratios:
            res = run_pipeline(a, b, MatchConfig(ratio=r))
            row = {"pair": sid, "ratio": r, **summarize(res)}
            ratio_rows.append(row)
            print(f"[ratio] {sid} r={r} -> match={row.get('matches')} in={row.get('inliers')}")
    data["ratio_sweep"] = ratio_rows

    # ---------------- 2. RANSAC 阈值敏感性 ----------------
    threshs = [1, 1.5, 2, 3, 4, 5, 8]
    thresh_rows = []
    for sid in ("pair1", "pair4"):
        a, b, H_gt = load_pair(sid)
        for t in threshs:
            res = run_pipeline(a, b, MatchConfig(ransac_thresh=t))
            row = {"pair": sid, "thresh": t, **summarize(res)}
            if res.ok:
                h, w = res.images["keypoints_a"].shape[:2]
                corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
                pts = np.hstack([corners, np.ones((4, 1))]) @ res.transform_matrix.T
                pts = pts[:, :2] / pts[:, 2:3]
                gts = np.hstack([corners, np.ones((4, 1))]) @ H_gt.T
                gts = gts[:, :2] / gts[:, 2:3]
                row["gt_corner_error"] = round(float(np.linalg.norm(pts - gts, axis=1).mean()), 3)
            thresh_rows.append(row)
            print(f"[thresh] {sid} t={t} -> in={row.get('inliers')} gt={row.get('gt_corner_error')}")
    data["thresh_sweep"] = thresh_rows

    # ---------------- 3. 最大特征点数敏感性 ----------------
    feats = [500, 1000, 2000, 4000, 8000]
    feat_rows = []
    for sid in ("pair1", "pair4"):
        a, b, _ = load_pair(sid)
        for n in feats:
            res = run_pipeline(a, b, MatchConfig(max_features=n))
            rows = {"pair": sid, "max_features": n, **summarize(res)}
            feat_rows.append(rows)
            print(f"[feat] {sid} n={n} -> kp={rows.get('keypoints_a')} match={rows.get('matches')}")
    data["feature_sweep"] = feat_rows

    # ---------------- 4. 检测器阶段耗时（重复 3 次取中位数） ----------------
    timing = {}
    for det in ("SIFT", "ORB", "AKAZE"):
        runs = []
        for sid in ("pair1", "pair2", "pair3", "pair4"):
            a, b, _ = load_pair(sid)
            samples = []
            for _ in range(3):
                samples.append(summarize(run_pipeline(a, b, MatchConfig(detector=det))))
            ok = [s for s in samples if s["ok"]]
            runs.append({
                k: float(np.median([s[k] for s in ok]))
                for k in ("time_total", "time_detect_a", "time_detect_b", "time_match",
                          "time_ransac", "time_warp")
            })
        timing[det] = {k: round(float(np.mean([r[k] for r in runs])), 2) for k in runs[0]}
        print(f"[timing] {det} {timing[det]}")
    data["timing"] = timing

    # ---------------- 5. 失败与退化案例 ----------------
    failures = []
    # 5.1 弱纹理（纯色渐变）
    h, w = 600, 800
    grad = np.tile(np.linspace(90, 170, w, dtype=np.float32), (h, 1))
    blank_a = cv2.cvtColor(grad.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    blank_b = cv2.convertScaleAbs(blank_a, alpha=1.05, beta=4)
    cv2.imwrite(str(OUT / "failure_blank_a.jpg"), blank_a)
    cv2.imwrite(str(OUT / "failure_blank_b.jpg"), blank_b)
    res = run_pipeline(blank_a, blank_b, MatchConfig())
    failures.append({"case": "弱纹理纯色图像", **summarize(res), "message": res.message})
    print("[fail1]", res.message)

    # 5.2 完全不同场景
    a = cv2.imread(str(SAMPLES / "pair1_a.jpg"))
    b = cv2.imread(str(SAMPLES / "pair3_b.jpg"))
    res = run_pipeline(a, b, MatchConfig())
    failures.append({
        "case": "两张不同场景的图片",
        "ok": res.ok,
        "message": res.message,
        "matches": res.metrics.get("n_matches"),
        "inliers": res.metrics.get("n_inliers"),
        "inlier_ratio": res.metrics.get("inlier_ratio"),
        "rmse": res.metrics.get("reproj_rmse_px"),
        "warnings": res.warnings,
    })
    print("[fail2]", res.ok, res.metrics.get("n_inliers"), res.metrics.get("inlier_ratio"))

    # 5.3 过于严格的比值阈值
    a, b, _ = load_pair("pair4")
    res = run_pipeline(a, b, MatchConfig(ratio=0.5, max_features=800))
    failures.append({"case": "比值阈值过严 ratio=0.5, 特征点 800", **summarize(res)})
    print("[fail3]", res.message)
    data["failures"] = failures

    (OUT / "sensitivity.json").write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                          encoding="utf-8")

    # ---------------- 6. 图表 ----------------
    # 图 1：比值阈值敏感性（pair1 / pair4）
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for idx, sid in enumerate(("pair1", "pair4")):
        rows = [r for r in ratio_rows if r["pair"] == sid and r["ok"]]
        ax = axes[idx]
        ax.plot([r["ratio"] for r in rows], [r["matches"] for r in rows],
                "o-", color=ACCENT3, label="匹配数")
        ax.plot([r["ratio"] for r in rows], [r["inliers"] for r in rows],
                "s-", color=ACCENT, label="内点数")
        ax.set_xlabel("Lowe 比值阈值 τ")
        ax.set_ylabel("数量（个）")
        ax.set_title(f"{sid}：匹配数与内点数随 τ 变化", fontsize=11)
        ax2 = ax.twinx()
        ax2.plot([r["ratio"] for r in rows], [r["inlier_ratio"] * 100 for r in rows],
                 "^--", color=ACCENT2, label="内点率")
        ax2.set_ylabel("内点率（%）", color=ACCENT2)
        ax2.tick_params(axis="y", colors=ACCENT2)
        ax2.grid(False)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_ratio_sensitivity.png", bbox_inches="tight")
    plt.close(fig)

    # 图 2：RANSAC 阈值敏感性
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for idx, sid in enumerate(("pair1", "pair4")):
        rows = [r for r in thresh_rows if r["pair"] == sid and r["ok"]]
        ax = axes[idx]
        ax.plot([r["thresh"] for r in rows], [r["inliers"] for r in rows],
                "o-", color=ACCENT, label="内点数")
        ax.set_xlabel("RANSAC 重投影阈值（px）")
        ax.set_ylabel("内点数（个）")
        ax.set_title(f"{sid}：内点数与真值误差随阈值变化", fontsize=11)
        ax2 = ax.twinx()
        ax2.plot([r["thresh"] for r in rows], [r["gt_corner_error"] for r in rows],
                 "s--", color=ACCENT2, label="真值角点误差")
        ax2.set_ylabel("四角平均误差（px）", color=ACCENT2)
        ax2.tick_params(axis="y", colors=ACCENT2)
        ax2.grid(False)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_thresh_sensitivity.png", bbox_inches="tight")
    plt.close(fig)

    # 图 3：检测器阶段耗时（堆叠条形）
    stages = [("time_detect_a", "特征检测 A"), ("time_detect_b", "特征检测 B"),
              ("time_match", "特征匹配"), ("time_ransac", "RANSAC 估计"), ("time_warp", "配准融合")]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    names = ["SIFT", "ORB", "AKAZE"]
    colors = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
    bottom = np.zeros(len(names))
    for (key, label), color in zip(stages, colors):
        values = np.array([timing[n][key] for n in names])
        ax.bar(names, values, bottom=bottom, label=label, color=color, width=0.55)
        bottom += values
    for i, total in enumerate(bottom):
        ax.text(i, total + 12, f"{total:.0f} ms", ha="center", fontsize=9)
    ax.set_ylabel("耗时（ms）")
    ax.set_title("三种检测器的阶段耗时对比（4 组样例平均）", fontsize=11)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_timing_breakdown.png", bbox_inches="tight")
    plt.close(fig)

    # 图 4：特征点数量敏感性
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for idx, sid in enumerate(("pair1", "pair4")):
        rows = [r for r in feat_rows if r["pair"] == sid and r["ok"]]
        ax = axes[idx]
        ax.plot([r["max_features"] for r in rows], [r["matches"] for r in rows],
                "o-", color=ACCENT3, label="匹配数")
        ax.plot([r["max_features"] for r in rows], [r["inliers"] for r in rows],
                "s-", color=ACCENT, label="内点数")
        ax.set_xscale("log")
        ax.set_xlabel("最大特征点数（对数坐标）")
        ax.set_ylabel("数量（个）")
        ax.set_title(f"{sid}：匹配规模随特征点上限变化", fontsize=11)
        ax2 = ax.twinx()
        ax2.plot([r["max_features"] for r in rows], [r["time_total"] for r in rows],
                 "^--", color=ACCENT2, label="总耗时")
        ax2.set_ylabel("总耗时（ms）", color=ACCENT2)
        ax2.tick_params(axis="y", colors=ACCENT2)
        ax2.grid(False)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_feature_sensitivity.png", bbox_inches="tight")
    plt.close(fig)

    print(f"\n完成：{OUT}")


if __name__ == "__main__":
    main()
