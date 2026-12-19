"""可视化绘制模块：特征点、匹配连线、剔除前后对比、配准结果与指标卡。

中文文字使用 PIL + 系统中文字体渲染，找不到字体时自动降级为 ASCII 英文，
保证在 Linux/Windows 上都能正常出图。
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/PingFang.ttc",
)

# 配色（BGR）
COLOR_INLIER = (86, 220, 92)
COLOR_OUTLIER = (66, 66, 238)
COLOR_KP = (0, 220, 255)
COLOR_TEXT = (245, 245, 245)
COLOR_BG = (28, 30, 34)


@lru_cache(maxsize=8)
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_text(img: np.ndarray, text: str, org: tuple[int, int], size: int = 22,
              color: tuple[int, int, int] = COLOR_TEXT,
              bg: tuple[int, int, int] | None = None, padding: int = 6) -> np.ndarray:
    """在 BGR 图像上绘制（可含中文的）文字，org 为左上角坐标。"""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = _font(size)
    try:
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    except (ValueError, OSError):
        left, top, right, bottom = 0, 0, len(text) * size // 2, size
    tw, th = right - left, bottom - top
    x, y = org
    if bg is not None:
        draw.rectangle([x - padding, y - padding, x + tw + padding, y + th + padding],
                       fill=(bg[2], bg[1], bg[0]))
    draw.text((x - left, y - top), text, font=font, fill=(color[2], color[1], color[0]))
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return img


def _badge(img: np.ndarray, text: str, org: tuple[int, int], size: int = 20,
           color: tuple[int, int, int] = COLOR_TEXT,
           bg: tuple[int, int, int] = (20, 22, 26)) -> None:
    draw_text(img, text, org, size=size, color=color, bg=bg)


def draw_keypoints(image: np.ndarray, keypoints: list, title: str = "",
                   max_draw: int = 600, color: tuple[int, int, int] = COLOR_KP) -> np.ndarray:
    """绘制特征点：圆形标记 + 方向线 + 统计标题。"""
    out = image.copy()
    for kp in keypoints[:max_draw]:
        x, y = int(round(kp.pt[0])), int(round(kp.pt[1]))
        radius = max(2, min(9, int(round(kp.size / 4.0))))
        angle = kp.angle * math.pi / 180.0
        cv2.circle(out, (x, y), radius, color, 1, lineType=cv2.LINE_AA)
        ex = int(round(x + math.cos(angle) * radius * 2.2))
        ey = int(round(y + math.sin(angle) * radius * 2.2))
        cv2.line(out, (x, y), (ex, ey), color, 1, lineType=cv2.LINE_AA)
        cv2.circle(out, (x, y), 1, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    h, w = out.shape[:2]
    bar = max(34, h // 14)
    cv2.rectangle(out, (0, 0), (w, bar), (16, 18, 22), -1)
    label = title or f"特征点 {len(keypoints)} 个"
    if max_draw < len(keypoints):
        label += f"（显示前 {max_draw} 个）"
    _badge(out, label, (12, max(4, bar // 2 - 12)), size=max(16, bar // 2))
    return out


def _hstack_with_gap(left: np.ndarray, right: np.ndarray, gap: int = 12) -> np.ndarray:
    h = max(left.shape[0], right.shape[0])
    w = left.shape[1] + right.shape[1] + gap
    canvas = np.full((h, w, 3), 16, np.uint8)
    canvas[:left.shape[0], :left.shape[1]] = left
    canvas[:right.shape[0], left.shape[1] + gap:left.shape[1] + gap + right.shape[1]] = right
    return canvas


def draw_matches(image_a: np.ndarray, kp_a: list, image_b: np.ndarray, kp_b: list,
                 matches: list, inlier_mask: np.ndarray | None = None,
                 title: str = "", max_draw: int = 150,
                 show_outliers: bool = True) -> np.ndarray:
    """绘制两图之间的匹配连线。

    inlier_mask 为 None 时全部按彩色绘制（"剔除前"视图）；
    传入掩膜时，内点为绿色、外点为红色（"剔除后/对比"视图）。
    为保证外点可见，内点与外点分别抽样绘制。
    """
    wa = image_a.shape[1]
    canvas = _hstack_with_gap(image_a, image_b, gap=14)
    offset = wa + 14

    flags = None
    if inlier_mask is not None:
        flags = np.asarray(inlier_mask).astype(bool)
        if len(flags) != len(matches):
            flags = None

    rng = np.random.default_rng(7)
    if flags is None:
        idx_all = np.arange(len(matches))
        if len(idx_all) > max_draw:
            idx_all = rng.choice(idx_all, max_draw, replace=False)
        order = list(idx_all)
    else:
        in_idx = np.flatnonzero(flags)
        out_idx = np.flatnonzero(~flags)
        if len(in_idx) > max_draw:
            in_idx = rng.choice(in_idx, max_draw, replace=False)
        out_budget = max(40, max_draw // 2)
        if len(out_idx) > out_budget:
            out_idx = rng.choice(out_idx, out_budget, replace=False)
        # 内点先画、外点后画，避免被密集的内点连线遮住
        order = list(in_idx) + list(out_idx)

    n_in = int(flags.sum()) if flags is not None else len(matches)
    n_out = len(matches) - n_in
    for idx in order:
        m = matches[idx]
        pa = kp_a[m.queryIdx].pt
        pb = kp_b[m.trainIdx].pt
        p1 = (int(round(pa[0])), int(round(pa[1])))
        p2 = (int(round(pb[0])) + offset, int(round(pb[1])))
        if flags is not None and not flags[idx]:
            cv2.line(canvas, p1, p2, COLOR_OUTLIER, 2, lineType=cv2.LINE_AA)
            cv2.circle(canvas, p1, 3, COLOR_OUTLIER, -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, p2, 3, COLOR_OUTLIER, -1, lineType=cv2.LINE_AA)
        else:
            if flags is None:
                hue = int(rng.integers(0, 180))
                color = cv2.cvtColor(np.uint8([[[hue, 215, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
                color = tuple(int(c) for c in color)
            else:
                color = COLOR_INLIER
            cv2.line(canvas, p1, p2, color, 1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, p1, 3, color, -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, p2, 3, color, -1, lineType=cv2.LINE_AA)

    bar = 40
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], bar), (16, 18, 22), -1)
    if title:
        _badge(canvas, title, (12, 10), size=20)
    stats = f"匹配 {len(matches)}"
    if flags is not None:
        stats += f" | 内点 {n_in} | 外点 {n_out}"
        _badge(canvas, stats, (max(12, canvas.shape[1] - 360), 10), size=20,
               color=COLOR_INLIER)
    else:
        _badge(canvas, stats, (max(12, canvas.shape[1] - 200), 10), size=20,
               color=(210, 210, 210))
    return canvas


def draw_before_after(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """把"剔除前/剔除后"两张匹配图纵向拼接并加分隔标题。"""
    width = max(before.shape[1], after.shape[1])
    h_total = before.shape[0] + after.shape[0] + 8
    canvas = np.full((h_total, width, 3), 16, np.uint8)
    canvas[:before.shape[0], :before.shape[1]] = before
    canvas[before.shape[0] + 8:before.shape[0] + 8 + after.shape[0], :after.shape[1]] = after
    return canvas


def draw_inlier_scatter(image_b: np.ndarray, inliers_b: np.ndarray,
                        outliers_b: np.ndarray) -> np.ndarray:
    """在图像 B 的暗化缩略图上标注内点/外点位置，直观解释 RANSAC 的作用。"""
    hb, wb = image_b.shape[:2]
    max_w = 1000
    scale = min(1.0, max_w / wb)
    panel = cv2.resize(image_b, (int(wb * scale), int(hb * scale)),
                       interpolation=cv2.INTER_AREA)
    panel = (panel.astype(np.float32) * 0.35).astype(np.uint8)
    ph, pw = panel.shape[:2]

    for pts, color, radius in ((outliers_b, COLOR_OUTLIER, 2), (inliers_b, COLOR_INLIER, 2)):
        for x, y in pts:
            cx, cy = int(x * scale), int(y * scale)
            if 0 <= cx < pw and 0 <= cy < ph:
                cv2.circle(panel, (cx, cy), radius, color, -1, lineType=cv2.LINE_AA)

    bar = 40
    canvas = np.full((ph + bar, pw, 3), 18, np.uint8)
    canvas[bar:] = panel
    _badge(canvas, f"绿色=内点 {len(inliers_b)} / 红色=外点 {len(outliers_b)}（图像 B 坐标系）",
           (12, 10), size=19)
    _badge(canvas, f"内点率 {len(inliers_b) / max(len(inliers_b) + len(outliers_b), 1) * 100:.1f}%",
           (max(12, pw - 170), 10), size=19, color=COLOR_INLIER)
    return canvas


def draw_transform_panel(image_shape: tuple[int, int], H: np.ndarray,
                         info: dict, metrics: dict, cfg: dict) -> np.ndarray:
    """单应矩阵与参数说明卡（用 PIL 排版，便于放进实验报告）。"""
    w = 900
    rows = [
        ("估计方法", f"{cfg.get('detector')} + {metrics.get('matcher')} + {metrics.get('ransac_method')}"),
        ("变换类型", "单应矩阵 H (3×3)" if cfg.get("transform") == "homography" else "仿射矩阵 A (2×3 → 3×3)"),
        ("旋转角", f"{info.get('rotation_deg')} °"),
        ("缩放", f"x {info.get('scale_x')} / y {info.get('scale_y')}"),
        ("平移", f"{info.get('translation_px')} px"),
        ("角点平均位移", f"{info.get('corner_shift_px')} px"),
        ("关键点 A / B", f"{metrics.get('n_keypoints_a')} / {metrics.get('n_keypoints_b')}"),
        ("匹配数 / 内点 / 外点", f"{metrics.get('n_matches')} / {metrics.get('n_inliers')} / {metrics.get('n_outliers')}"),
        ("内点率", f"{metrics.get('inlier_ratio', 0) * 100:.1f} %"),
        ("重投影误差 均值 / RMSE", f"{metrics.get('reproj_mean_px')} / {metrics.get('reproj_rmse_px')} px"),
        ("总耗时", f"{metrics.get('time_total_ms')} ms"),
    ]
    row_h = 34
    height = 76 + row_h * len(rows) + 132
    pil = Image.new("RGB", (w, height), (26, 28, 33))
    draw = ImageDraw.Draw(pil)
    title_font = _font(26)
    font = _font(19)
    mono = _font(17)
    draw.text((24, 18), "几何变换估计结果", font=title_font, fill=(240, 240, 240))
    y = 62
    for key, value in rows:
        draw.text((24, y), key, font=font, fill=(150, 170, 190))
        draw.text((270, y), str(value), font=font, fill=(230, 230, 230))
        y += row_h
    y += 10
    draw.line([(24, y), (w - 24, y)], fill=(70, 74, 84), width=1)
    y += 14
    draw.text((24, y), "H =", font=mono, fill=(150, 170, 190))
    for i in range(3):
        row = "   ".join(f"{H[i, j]:10.5f}" for j in range(3))
        draw.text((80, y + i * 26), f"[ {row} ]", font=mono, fill=(200, 215, 230))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def side_by_side(images: list[np.ndarray], labels: list[str],
                 target_h: int = 360) -> np.ndarray:
    """把多张图等比缩放到同一高度后横向拼接。"""
    resized = []
    for img in images:
        if img is None or img.size == 0:
            continue
        h, w = img.shape[:2]
        s = target_h / h
        resized.append(cv2.resize(img, (max(1, int(w * s)), target_h),
                                  interpolation=cv2.INTER_AREA))
    if not resized:
        return np.zeros((target_h, 100, 3), np.uint8)
    canvas = _hstack_with_gap(resized[0], resized[1], 8) if len(resized) > 1 else resized[0]
    for extra in resized[2:]:
        canvas = _hstack_with_gap(canvas, extra, 8)
    return canvas
