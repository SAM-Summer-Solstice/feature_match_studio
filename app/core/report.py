"""结果图渲染与落盘：Web 接口与命令行共用，保证两种入口输出一致。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.core import visualize as viz
from app.core.pipeline import PipelineResult


def save_jpg(path: Path, image: np.ndarray, quality: int = 90) -> None:
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, quality])


def render_outputs(result: PipelineResult, out_dir: Path,
                   image_a: np.ndarray, image_b: np.ndarray) -> dict[str, str]:
    """生成全部可视化结果图并写入磁盘，返回 name -> 文件名。"""
    cfg = result.config
    # 深度学习增强生效时特征点由 SuperPoint 检测，标题需如实标注
    engine = ("SuperPoint" if str(result.metrics.get("engine", "")).startswith("deep")
              else cfg.detector)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}

    def _emit(name: str, image: np.ndarray) -> None:
        if image is None or getattr(image, "size", 0) == 0:
            return
        filename = f"{name}.jpg"
        save_jpg(out_dir / filename, image)
        files[name] = filename

    save_jpg(out_dir / "input_a.jpg", image_a, 88)
    save_jpg(out_dir / "input_b.jpg", image_b, 88)
    files["input_a"] = "input_a.jpg"
    files["input_b"] = "input_b.jpg"

    if not result.ok:
        return files

    kp_a = viz.draw_keypoints(result.images["keypoints_a"], result.keypoints_a,
                              f"图像 A 特征点：{result.metrics['n_keypoints_a']} 个 ({engine})")
    kp_b = viz.draw_keypoints(result.images["keypoints_b"], result.keypoints_b,
                              f"图像 B 特征点：{result.metrics['n_keypoints_b']} 个 ({engine})")
    _emit("keypoints_a", kp_a)
    _emit("keypoints_b", kp_b)
    _emit("keypoints_pair", viz.side_by_side([kp_a, kp_b], ["图像 A", "图像 B"], target_h=420))

    before = viz.draw_matches(result.images["keypoints_a"], result.keypoints_a,
                              result.images["keypoints_b"], result.keypoints_b,
                              result.matches, None,
                              f"比值检验后的匹配（未剔除）：{result.metrics['n_matches']} 对（抽样显示）",
                              max_draw=120)
    after = viz.draw_matches(result.images["keypoints_a"], result.keypoints_a,
                             result.images["keypoints_b"], result.keypoints_b,
                             result.matches, result.inlier_mask,
                             f"RANSAC 内点筛选后：{result.metrics['n_inliers']} 对（绿色内点 / 红色外点，抽样显示）",
                             max_draw=130)
    _emit("matches_before", before)
    _emit("matches_after", after)
    compare = viz.draw_before_after(before, after)
    if compare.shape[1] > 1600:
        scale = 1600 / compare.shape[1]
        compare = cv2.resize(compare, (1600, int(compare.shape[0] * scale)),
                             interpolation=cv2.INTER_AREA)
    _emit("matches_compare", compare)

    _emit("registration_overlay", result.images["overlay"])
    _emit("registration_checker", result.images["checker"])
    _emit("registration_diff", result.images["difference"])
    _emit("warped_a", result.images["warped_a"])
    if result.images.get("panorama") is not None and result.images["panorama"].shape[0] > 16:
        _emit("panorama", result.images["panorama"])

    inlier_mask = np.asarray(result.inlier_mask).astype(bool)
    pts_a = np.float32([result.keypoints_a[m.queryIdx].pt for m in result.matches])
    pts_b = np.float32([result.keypoints_b[m.trainIdx].pt for m in result.matches])
    _emit("inlier_scatter", viz.draw_inlier_scatter(
        result.images["keypoints_b"], pts_b[inlier_mask], pts_b[~inlier_mask]))
    _emit("transform_panel", viz.draw_transform_panel(
        result.images["keypoints_a"].shape[:2], result.transform_matrix,
        result.transform_info, result.metrics, cfg.to_dict()))
    return files
