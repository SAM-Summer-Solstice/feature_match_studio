"""生成 Demo 视频封面（1920×1080）。

构图：左侧深色信息区（标题 + 要点），右侧圆角卡片展示系统界面截图。
用法：python tools/make_cover.py
输出：demo/cover.jpg
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
SHOT = ROOT / "artifacts" / "screenshots" / "ui_overview.jpg"
OUT = DEMO / "cover.jpg"
W, H = 1920, 1080
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold and __import__("pathlib").Path(FONT_BOLD).exists() else FONT_REG
    return ImageFont.truetype(path, size)


def rounded(img: Image.Image, radius: int) -> Image.Image:
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, img.size[0] - 1, img.size[1] - 1],
                                          radius=radius, fill=255)
    out = Image.new("RGBA", img.size, (0, 0, 0, 0))
    out.paste(img, (0, 0), mask)
    return out


def main() -> None:
    if not SHOT.exists():
        raise SystemExit(f"缺少界面截图：{SHOT}")

    # 背景：深色 + 两处柔和光晕
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.zeros((H, W, 3), np.float32)
    base[:] = (11, 14, 19)
    glow1 = np.exp(-(((xx - 240) ** 2) / (2 * 520 ** 2) + ((yy - 180) ** 2) / (2 * 330 ** 2)))
    glow2 = np.exp(-(((xx - 1500) ** 2) / (2 * 700 ** 2) + ((yy - 980) ** 2) / (2 * 380 ** 2)))
    base = base * (1 - glow1[..., None] * 0.55) + np.array([11, 62, 60], np.float32) * (glow1[..., None] * 0.55)
    base = base * (1 - glow2[..., None] * 0.30) + np.array([30, 44, 72], np.float32) * (glow2[..., None] * 0.30)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB").convert("RGBA")

    # 右侧界面卡片
    shot = Image.open(SHOT).convert("RGB")
    sw, sh = shot.size
    crop = shot.crop((int(sw * 0.40), 0, sw, sh))          # 取右侧输出区
    card_w, card_h = 900, 760
    crop = crop.resize((card_w, card_h), Image.LANCZOS)
    card = rounded(crop, 18)
    shadow = Image.new("RGBA", (card_w + 40, card_h + 40), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle([20, 24, card_w + 20, card_h + 24], radius=22,
                                             fill=(0, 0, 0, 130))
    from PIL import ImageFilter
    shadow = shadow.filter(ImageFilter.GaussianBlur(18))
    cx, cy = 905, 160
    img.alpha_composite(shadow, (cx - 20, cy - 12))
    img.alpha_composite(card, (cx, cy))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([cx, cy, cx + card_w, cy + card_h], radius=18,
                           outline=(58, 70, 86, 255), width=2)

    # 左侧文字
    x = 110
    draw.text((x, 206), "数字图像处理 · 期末大作业 · 选题三", font=font(30), fill=(67, 217, 196))
    draw.text((x, 262), "特征点检测", font=font(88, bold=True), fill=(240, 245, 250))
    draw.text((x, 368), "与匹配", font=font(88, bold=True), fill=(240, 245, 250))
    draw.text((x, 486), "SIFT / ORB / AKAZE · Lowe 比值检验", font=font(27), fill=(168, 188, 208))
    draw.text((x, 528), "RANSAC · 单应估计 · 图像配准", font=font(27), fill=(168, 188, 208))
    draw.rectangle([x, 600, x + 120, 606], fill=(67, 217, 196))

    items = ["特征点与匹配可视化", "RANSAC 剔除前后对比", "配准 / 全景结果", "纯 CPU 可运行 · 结果可导出"]
    y = 648
    for text in items:
        draw.ellipse([x, y + 12, x + 11, y + 23], fill=(67, 217, 196))
        draw.text((x + 28, y), text, font=font(30), fill=(212, 224, 236))
        y += 58

    draw.text((x, 930), "Demo 视频 · 3 分 09 秒 · 1920×1080 · 中文字幕", font=font(25),
              fill=(132, 148, 168))
    draw.text((cx + 24, cy + card_h + 26), "界面截图：输入区 50% / 输出区 50%，示例 SIFT + 单应的运行结果",
              font=font(21), fill=(120, 136, 156))

    img.convert("RGB").save(OUT, quality=93)
    print(f"[ok] {OUT}（{OUT.stat().st_size / 1024:.0f} KB）")


if __name__ == "__main__":
    main()
