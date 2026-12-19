"""把录屏转成可直接提交的 MP4：裁剪片头白帧、拼接片尾卡片、统一 30fps、烧录中文字幕。

用法：
    python tools/build_video.py
输入：
    demo/work/raw.webm、demo/work/cues.json
输出：
    demo/demo.mp4、demo/subs.srt、demo/work/end_card.png
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
WORK = DEMO / "work"
RAW = WORK / "raw.webm"
OUT = DEMO / "demo.mp4"
SRT = DEMO / "subs.srt"
FONT = "Noto Sans CJK SC"
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
W, H = 1920, 1080
END_DURATION = 14.0

END_CUES = [
    ("回顾一下：这是一条完整的传统特征链路，检测、描述、比值检验、RANSAC、单应与配准全部可解释。", 0.4),
    ("每个中间结果都能在界面上看到并下载，而且纯 CPU 即可运行，单次约半秒到一秒。", 4.6),
    ("以上就是选题三的 Demo，谢谢观看。", 8.8),
]


def run(cmd: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(cwd) if cwd else None)
    if proc.returncode != 0:
        raise RuntimeError(f"命令失败：{' '.join(cmd)}\n{proc.stderr[-2000:]}")
    return proc.stdout


def probe_duration(path: Path) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)])
    return float(out.strip())


def detect_lead(raw: Path, fps: int = 10, limit: float = 3.0) -> float:
    """检测视频开头的白帧（about:blank），返回首个非白帧的时间戳。"""
    tmp = Path(tempfile.mkdtemp(prefix="lead-"))
    run(["ffmpeg", "-v", "error", "-i", str(raw), "-t", str(limit), "-r", str(fps),
         "-f", "image2", str(tmp / "f%03d.png"), "-y"])
    frames = sorted(tmp.glob("f*.png"))
    lead = 0.0
    try:
        import numpy as np
        for idx, frame in enumerate(frames):
            arr = np.asarray(Image.open(frame).convert("L"), dtype=np.float32)
            if arr.mean() < 235:
                lead = max(0.0, idx / fps - 0.05)
                break
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return lead


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path if Path(path).exists() else FONT_REG, size)


def make_end_card(path: Path) -> None:
    """生成片尾总结卡片（与页面风格一致），避免录屏末尾丢帧。"""
    import numpy as np

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.array([11, 14, 19], np.float32)
    glow_r = np.exp(-(((xx - (W - 360)) ** 2) / (2 * 520 ** 2) + ((yy - 250) ** 2) / (2 * 320 ** 2)))
    glow_t = np.exp(-(((xx - 380) ** 2) / (2 * 620 ** 2) + ((yy - (H - 120)) ** 2) / (2 * 360 ** 2)))
    alpha = np.clip(glow_r * 0.55, 0, 1)[..., None]
    alpha2 = np.clip(glow_t * 0.30, 0, 1)[..., None]
    canvas = base * (1 - alpha) + np.array([11, 74, 70], np.float32) * alpha
    canvas = canvas * (1 - alpha2) + np.array([38, 62, 96], np.float32) * alpha2
    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(img)

    draw.text((130, 150), "数字图像处理 · 期末大作业 · 选题三", font=_font(FONT_REG, 28), fill=(67, 217, 196))
    draw.text((130, 210), "总结", font=_font(FONT_BOLD, 84), fill=(232, 237, 245))
    draw.text((132, 330), "一条传统、可解释、可复现的匹配链路", font=_font(FONT_REG, 36), fill=(159, 176, 198))

    items = [
        ("1", "传统链路完整", "检测 → 描述 → 比值检验 → RANSAC → 单应 → 配准 / 全景"),
        ("2", "中间结果可解释", "特征点、匹配、内点外点、重投影误差逐项可见"),
        ("3", "纯 CPU 可跑", "单次约 0.25–0.59 秒，三种输入方式，结果可下载"),
    ]
    y = 470
    for num, title, desc in items:
        draw.ellipse([132, y, 190, y + 58], fill=(43, 180, 165))
        nf = _font(FONT_BOLD, 30)
        tw = draw.textlength(num, font=nf)
        draw.text((161 - tw / 2, y + 12), num, font=nf, fill=(4, 18, 15))
        draw.text((218, y + 2), title, font=_font(FONT_BOLD, 34), fill=(240, 245, 250))
        draw.text((218, y + 48), desc, font=_font(FONT_REG, 28), fill=(170, 186, 204))
        y += 152

    draw.rectangle([0, H - 6, W, H], fill=(43, 217, 196))
    img.save(path)


def main() -> None:
    if not RAW.exists():
        raise SystemExit("缺少 demo/work/raw.webm，请先运行 tools/make_demo.py")

    cues_data = json.loads((WORK / "cues.json").read_text(encoding="utf-8"))
    cues = cues_data["cues"]

    lead = detect_lead(RAW)
    print(f"[1/4] 片头白帧偏移：{lead:.2f}s")

    main_mp4 = WORK / "main.mp4"
    reuse = main_mp4.exists() and main_mp4.stat().st_mtime > RAW.stat().st_mtime
    if not reuse:
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{lead:.3f}", "-i", str(RAW),
         "-vf", "scale=1920:1080:flags=lanczos,fps=30,format=yuv420p,setsar=1",
             "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-an", str(main_mp4)])
    app_dur = probe_duration(main_mp4)
    print(f"[2/4] 主体 {app_dur:.1f}s（已统一 30fps）")

    # 片尾卡片 + 拼接进时间轴
    end_png = WORK / "end_card.png"
    make_end_card(end_png)
    for text, offset in END_CUES:
        cues.append({"t": round(app_dur + offset, 2), "text": text})

    total = app_dur + END_DURATION

    def ts(sec: float) -> str:
        h, rem = divmod(max(0.0, sec), 3600)
        m, s = divmod(rem, 60)
        return f"{int(h):02d}:{int(m):02d}:{s:06.3f}".replace(".", ",")

    blocks = []
    for i, cue in enumerate(cues):
        start = cue["t"]
        end = cues[i + 1]["t"] - 0.15 if i + 1 < len(cues) else total - 0.3
        end = max(end, start + 1.8)
        blocks.append(f"{i + 1}\n{ts(start)} --> {ts(end)}\n{cue['text']}\n")
    SRT.write_text("\n".join(blocks), encoding="utf-8")
    print(f"[3/4] 字幕 {len(cues)} 条，总时长 {total:.1f}s")

    style = (
        f"FontName={FONT},Fontsize=12.5,PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H96000000,BackColour=&H50000000,BorderStyle=3,"
        "Outline=1.05,Shadow=0,MarginV=16,Alignment=2,WrapStyle=0"
    )
    run(["ffmpeg", "-v", "error", "-y", "-i", str(main_mp4),
         "-loop", "1", "-t", str(END_DURATION), "-i", str(end_png),
         "-filter_complex",
         f"[1:v]fps=30,scale={W}:{H},setsar=1,format=yuv420p[end];"
         f"[0:v]setsar=1[body];"
         f"[body][end]concat=n=2:v=1:a=0,subtitles={SRT.name}:force_style='{style}'[v]",
         "-map", "[v]", "-c:v", "libx264", "-preset", "medium", "-crf", "21",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(OUT)], cwd=DEMO)

    probe = json.loads(run(["ffprobe", "-v", "error", "-show_entries",
                            "format=duration,size:stream=width,height,r_frame_rate,codec_name",
                            "-of", "json", str(OUT)]))
    stream, fmt = probe["streams"][0], probe["format"]
    print("[4/4] 完成：", json.dumps({
        "duration_s": round(float(fmt["duration"]), 2),
        "size_mb": round(int(fmt["size"]) / 1024 / 1024, 2),
        "resolution": f"{stream['width']}x{stream['height']}",
        "fps": stream["r_frame_rate"],
        "codec": stream["codec_name"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
