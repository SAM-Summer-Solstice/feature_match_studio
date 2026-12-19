"""生成内置示例图像对（带真值单应矩阵）。

思路：云沙箱无法访问外网图片素材，因此使用本机已有的真实照片纹理
（LibreOffice 画廊中的石材/木纹/树叶/虎纹等实拍照片）拼接出"贴满照片的墙面"
场景，再用两个不同视角的单应变换对场景做透视采样，得到两张有重叠区域的视图。
由于两视图都来自同一平面的透视变换，因此可以得到精确的真值单应矩阵，
便于自测时评估估计精度。

运行：
    python tools/make_samples.py
输出：
    app/samples/pair{1,2,3}_{a,b}.jpg
    app/samples/samples.json
    app/samples/thumb_{id}.jpg
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

GALLERY = Path("/usr/lib/libreoffice/share/gallery/backgrounds")
OUT_DIR = Path(__file__).resolve().parents[1] / "app" / "samples"
SCENE_W, SCENE_H = 2400, 1700
VIEW_W, VIEW_H = 1100, 800


def _load(name: str) -> np.ndarray:
    path = GALLERY / name
    if not path.exists():
        raise SystemExit(
            f"找不到纹理素材目录：{GALLERY}\n"
            "该脚本仅用于在 Linux 开发环境中重新生成内置示例（需要 LibreOffice 画廊照片纹理）；\n"
            "项目已自带生成好的 app/samples/，正常使用无需运行本脚本。")
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return img


def _cover(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """等比缩放并居中裁剪，铺满 w x h。"""
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    nw, nh = int(round(iw * s)), int(round(ih * s))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC)
    x0 = (nw - w) // 2
    y0 = (nh - h) // 2
    return resized[y0:y0 + h, x0:x0 + w].copy()


def _rotated_panel(tex: np.ndarray, w: int, h: int, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """把纹理缩放到 (w, h) 并旋转，返回 (图像, 二值掩膜)。"""
    patch = cv2.resize(tex, (w, h), interpolation=cv2.INTER_CUBIC)
    diag = int(math.ceil(math.hypot(w, h))) + 8
    canvas = np.zeros((diag, diag, 3), np.uint8)
    mask = np.zeros((diag, diag), np.uint8)
    ox, oy = (diag - w) // 2, (diag - h) // 2
    canvas[oy:oy + h, ox:ox + w] = patch
    mask[oy:oy + h, ox:ox + w] = 255
    M = cv2.getRotationMatrix2D((diag / 2, diag / 2), angle, 1.0)
    canvas = cv2.warpAffine(canvas, M, (diag, diag), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REFLECT_101)
    mask = cv2.warpAffine(mask, M, (diag, diag), flags=cv2.INTER_NEAREST)
    return canvas, mask


def build_scene(seed: int, base: str, panels: list[tuple[str, float, float, float, float, float]]) -> np.ndarray:
    """拼接一个"照片墙"场景：底纹 + 若干带阴影的照片框。"""
    rng = np.random.default_rng(seed)
    scene = _cover(_load(base), SCENE_W, SCENE_H)
    scene = cv2.GaussianBlur(scene, (3, 3), 0)

    for tex_name, cx, cy, pw, ph, ang in panels:
        patch, mask = _rotated_panel(_load(tex_name), int(pw), int(ph), ang)
        ph2, pw2 = mask.shape
        x = int(cx * SCENE_W - pw2 / 2)
        y = int(cy * SCENE_H - ph2 / 2)
        # 投影阴影：偏移 + 模糊
        shadow = np.zeros_like(scene)
        sh = cv2.GaussianBlur(mask, (0, 0), 9)
        sh = (sh.astype(np.float32) * 0.55).astype(np.uint8)
        sx, sy = 10, 12
        hgt = min(sh.shape[0], SCENE_H - y - sy)
        wid = min(sh.shape[1], SCENE_W - x - sx)
        if hgt > 0 and wid > 0 and y + sy >= 0 and x + sx >= 0:
            shadow[y + sy:y + sy + hgt, x + sx:x + sx + wid] = cv2.cvtColor(
                sh[:hgt, :wid], cv2.COLOR_GRAY2BGR)
        scene = cv2.subtract(scene, shadow)

        hgt = min(ph2, SCENE_H - y)
        wid = min(pw2, SCENE_W - x)
        if hgt <= 0 or wid <= 0 or x < 0 or y < 0:
            continue
        roi = scene[y:y + hgt, x:x + wid]
        m = mask[:hgt, :wid].astype(np.float32) / 255.0
        roi[:] = (patch[:hgt, :wid].astype(np.float32) * m[..., None]
                  + roi.astype(np.float32) * (1 - m[..., None])).astype(np.uint8)

    # 光照渐变（模拟一侧进光）
    yy, xx = np.mgrid[0:SCENE_H, 0:SCENE_W].astype(np.float32)
    light = 1.12 - 0.35 * (xx / SCENE_W) * (yy / SCENE_H)
    scene = np.clip(scene.astype(np.float32) * light[..., None], 0, 255).astype(np.uint8)

    # 暗角 + 颗粒噪声，让画面更接近实拍
    vx = (xx / SCENE_W - 0.5) * 2
    vy = (yy / SCENE_H - 0.5) * 2
    vignette = 1.0 - 0.28 * np.clip(vx ** 2 + vy ** 2, 0, 1.4)
    scene = np.clip(scene.astype(np.float32) * vignette[..., None], 0, 255)
    noise = rng.normal(0, 3.2, scene.shape)
    scene = np.clip(scene + noise, 0, 255).astype(np.uint8)
    return scene


def quad_homography(quad: np.ndarray, w: int, h: int) -> np.ndarray:
    """把场景中的四边形映射到视图矩形 (0,0)-(w,h) 的单应矩阵。"""
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.getPerspectiveTransform(quad.astype(np.float32), dst)


def motion_blur(img: np.ndarray, length: int = 9, angle: float = 22.0) -> np.ndarray:
    """线性运动模糊（模拟手持拍摄抖动），用于构造更难、外点更多的示例。"""
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (length, length))
    kernel /= kernel.sum()
    return cv2.filter2D(img, -1, kernel)


def render_view(scene: np.ndarray, quad: np.ndarray, w: int, h: int,
                brightness: float, noise: float, seed: int) -> np.ndarray:
    H = quad_homography(quad, w, h)
    view = cv2.warpPerspective(scene, H, (w, h), flags=cv2.INTER_CUBIC)
    rng = np.random.default_rng(seed)
    view = np.clip(view.astype(np.float32) * brightness, 0, 255)
    view = np.clip(view + rng.normal(0, noise, view.shape), 0, 255).astype(np.uint8)
    # 轻微失焦，模拟手持拍摄
    view = cv2.GaussianBlur(view, (3, 3), 0.6)
    return view


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        dict(
            sid="pair1",
            name="墙面照片墙 · 左侧斜拍 ↔ 右侧斜拍",
            desc="石墙背景 + 多张照片拼贴，两个视角绕垂直轴旋转并轻微缩放，重叠约 65%。",
            seed=11,
            base="stone-wall.jpg",
            panels=[("tiger.jpg", 0.28, 0.34, 620, 440, 4),
                    ("maple-leaves.jpg", 0.55, 0.30, 500, 380, -7),
                    ("coffee.jpg", 0.74, 0.62, 460, 460, 9),
                    ("fence.jpg", 0.34, 0.72, 560, 360, -4)],
            quad_a=np.float32([[180, 260], [1900, 200], [1960, 1480], [140, 1520]]),
            quad_b=np.float32([[520, 180], [2260, 330], [2180, 1520], [430, 1420]]),
        ),
        dict(
            sid="pair2",
            name="木桌与图纸 · 平移 + 旋转 + 尺度变化",
            desc="木桌纹理上摆放纸张与照片，视角既有平移也有轻微旋转与缩放。",
            seed=23,
            base="wooden-board.jpg",
            panels=[("invoice-paper.jpg", 0.30, 0.40, 560, 700, 6),
                    ("tiles.jpg", 0.60, 0.30, 520, 400, -9),
                    ("leaf.jpg", 0.66, 0.70, 480, 430, 12),
                    ("circuit-board.jpg", 0.82, 0.40, 380, 380, 0)],
            quad_a=np.float32([[260, 300], [1780, 240], [1840, 1460], [210, 1500]]),
            quad_b=np.float32([[640, 400], [2160, 340], [2220, 1560], [590, 1620]]),
        ),
        dict(
            sid="pair3",
            name="瓷砖与树叶 · 大角度透视变化",
            desc="瓷砖墙面上贴有树叶/岩石照片，两个视角差异更大，用于检验 RANSAC 鲁棒性。",
            seed=37,
            base="tiles.jpg",
            panels=[("leaf.jpg", 0.25, 0.35, 600, 520, -12),
                    ("stones.jpg", 0.52, 0.32, 520, 520, 5),
                    ("maple-leaves.jpg", 0.68, 0.68, 500, 500, 16),
                    ("rock-wall.jpg", 0.30, 0.70, 420, 420, 0)],
            quad_a=np.float32([[120, 180], [1880, 420], [1940, 1560], [180, 1400]]),
            quad_b=np.float32([[700, 120], [2320, 520], [2260, 1640], [640, 1300]]),
        ),
        dict(
            sid="pair4",
            name="移动物体干扰 · 场景内容变化（外点多）",
            desc="两次拍摄之间墙上的照片被挪动，并伴随手持抖动模糊，产生大量错误匹配，用于演示 RANSAC 的剔除能力。",
            seed=51,
            base="painted-wood.jpg",
            panels=[("tiger.jpg", 0.30, 0.36, 600, 420, -6),
                    ("coffee.jpg", 0.62, 0.30, 480, 460, 8),
                    ("leaf.jpg", 0.52, 0.74, 560, 420, -10),
                    ("circuit-board.jpg", 0.86, 0.62, 360, 360, 4)],
            # 拍摄 B 时：树叶照片被挪动并旋转，金属板位置被替换成另一张照片
            panels_b=[("tiger.jpg", 0.30, 0.36, 600, 420, -6),
                      ("coffee.jpg", 0.62, 0.30, 480, 460, 8),
                      ("leaf.jpg", 0.36, 0.60, 520, 400, 22),
                      ("tiles.jpg", 0.86, 0.62, 360, 360, 4)],
            quad_a=np.float32([[160, 220], [1860, 260], [1900, 1500], [140, 1540]]),
            quad_b=np.float32([[420, 300], [2140, 200], [2200, 1520], [400, 1560]]),
            blur_b=7,
        ),
    ]

    manifest = []
    for spec in specs:
        scene_a = build_scene(spec["seed"], spec["base"], spec["panels"])
        scene_b = (build_scene(spec["seed"], spec["base"], spec["panels_b"])
                   if spec.get("panels_b") else scene_a)
        a = render_view(scene_a, spec["quad_a"], VIEW_W, VIEW_H, 1.0, 2.6, spec["seed"] + 1)
        b = render_view(scene_b, spec["quad_b"], VIEW_W, VIEW_H, 1.06, 3.0, spec["seed"] + 2)
        if spec.get("blur_b"):
            b = motion_blur(b, spec["blur_b"], 22.0)
            b = np.clip(b.astype(np.float32) * 0.94, 0, 255).astype(np.uint8)
        pa = OUT_DIR / f"{spec['sid']}_a.jpg"
        pb = OUT_DIR / f"{spec['sid']}_b.jpg"
        cv2.imwrite(str(pa), a, [cv2.IMWRITE_JPEG_QUALITY, 93])
        cv2.imwrite(str(pb), b, [cv2.IMWRITE_JPEG_QUALITY, 93])

        # 真值单应：A 像素 -> B 像素
        Ha = quad_homography(spec["quad_a"], VIEW_W, VIEW_H)
        Hb = quad_homography(spec["quad_b"], VIEW_W, VIEW_H)
        H_ab = Hb @ np.linalg.inv(Ha)
        H_ab = H_ab / H_ab[2, 2]

        thumb = cv2.resize(np.hstack([a, b]), (620, int(620 * VIEW_H / (2 * VIEW_W))))
        cv2.imwrite(str(OUT_DIR / f"thumb_{spec['sid']}.jpg"), thumb,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])

        manifest.append(dict(
            id=spec["sid"],
            name=spec["name"],
            desc=spec["desc"],
            image_a=f"{spec['sid']}_a.jpg",
            image_b=f"{spec['sid']}_b.jpg",
            thumb=f"thumb_{spec['sid']}.jpg",
            ground_truth_h=[[float(v) for v in row] for row in H_ab],
            size=[VIEW_W, VIEW_H],
        ))
        print(f"[ok] {spec['sid']} -> {pa.name}, {pb.name}")

    (OUT_DIR / "samples.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] manifest: {OUT_DIR / 'samples.json'}")


if __name__ == "__main__":
    main()
