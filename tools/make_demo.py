"""自动录制 Demo 视频：Playwright 驱动真实页面 + 旁白字幕脚本。

流程（对应 demo/script.md 的分镜）：
    片头 HTML 页 → 示例 SIFT+单应 → 参数交互(ORB/τ=0.85) → 本地上传
    → 摄像头拍摄 → 下载结果 → 片尾总结

产出（临时目录）：
    work/raw.webm        原始录屏
    work/cues.json       字幕时间轴（相对片头开始时间）
    demo/subs.srt        字幕文件
    demo/script.md       分镜脚本（含真实时间轴）

用法：python tools/make_demo.py [--width 1920 --height 1080]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
WORK = DEMO / "work"
CHROME = "/opt/google/chrome/chrome"
APP = "http://127.0.0.1:8000"

# 统一放慢节拍，保证时长落在 3–5 分钟且字幕有足够阅读时间
HOLD_SCALE = 1.12

TITLE_HTML = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<style>
  html,body{margin:0;height:100%;background:#0b0e13;color:#e8edf5;
    font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif;overflow:hidden}
  .wrap{height:100%;display:flex;flex-direction:column;justify-content:center;padding:0 120px;
    background:radial-gradient(900px 520px at 18% 12%,rgba(67,217,196,.18),transparent 60%),
               radial-gradient(800px 520px at 88% 88%,rgba(122,162,255,.16),transparent 60%)}
  .kicker{font-size:26px;letter-spacing:4px;color:#43d9c4;margin-bottom:26px}
  h1{font-size:78px;margin:0;line-height:1.22;letter-spacing:2px}
  h2{font-size:34px;font-weight:400;color:#9fb0c6;margin:26px 0 0}
  .line{width:120px;height:4px;background:linear-gradient(90deg,#43d9c4,#7aa2ff);margin:44px 0 30px;border-radius:4px}
  .tags{display:flex;gap:14px;flex-wrap:wrap}
  .tag{border:1px solid #2b3646;background:#141a23;border-radius:999px;padding:10px 20px;font-size:22px;color:#b9c6d6}
  .foot{position:absolute;right:120px;top:56px;font-size:19px;color:#6d7b8e}
</style></head><body><div class="wrap">
  <div class="kicker">数字图像处理 · 期末大作业</div>
  <h1>选题三：图像特征点检测与匹配</h1>
  <h2>两张有重叠区域的照片，从特征点到图像配准</h2>
  <div class="line"></div>
  <div class="tags">
    <span class="tag">SIFT / ORB / AKAZE</span>
    <span class="tag">Lowe 比值检验</span>
    <span class="tag">RANSAC · USAC_MAGSAC</span>
    <span class="tag">单应估计 · 图像配准</span>
  </div>
  <div class="foot">纯 CPU 可运行 · 全流程可解释 · 结果可复现</div>
</div></body></html>"""

END_HTML = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<style>
  html,body{margin:0;height:100%;background:#0b0e13;color:#e8edf5;
    font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif;overflow:hidden}
  .wrap{height:100%;display:flex;flex-direction:column;justify-content:center;padding:0 130px;
    background:radial-gradient(900px 520px at 80% 15%,rgba(67,217,196,.16),transparent 60%)}
  h1{font-size:62px;margin:0 0 8px}
  .sub{font-size:30px;color:#9fb0c6;margin-bottom:52px}
  .items{display:grid;gap:26px}
  .item{display:flex;gap:20px;align-items:flex-start;font-size:28px;color:#cfdae6}
  .num{width:46px;height:46px;flex:0 0 46px;border-radius:50%;background:linear-gradient(135deg,#43d9c4,#7aa2ff);
    color:#04120f;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:24px}
  .item span b{color:#fff}
  .foot{position:absolute;left:130px;bottom:66px;font-size:22px;color:#6d7b8e}
</style></head><body><div class="wrap">
  <h1>总结</h1>
  <div class="sub">一条传统、可解释、可复现的匹配链路</div>
  <div class="items">
    <div class="item"><div class="num">1</div><span><b>传统链路完整</b>：检测 → 描述 → 比值检验 → RANSAC → 单应 → 配准 / 全景</span></div>
    <div class="item"><div class="num">2</div><span><b>中间结果可解释</b>：特征点、匹配、内点外点、重投影误差逐项可见</span></div>
    <div class="item"><div class="num">3</div><span><b>纯 CPU 可跑</b>：单次约 0.25–0.59 秒，三种输入方式，结果可下载</span></div>
  </div>
  <div class="foot">数字图像处理 · 期末大作业 · 选题三</div>
</div></body></html>"""

CURSOR_JS = """
(() => {
  if (window.__ring) return;
  const ring = document.createElement('div');
  ring.id = '__ring';
  ring.style.cssText = 'position:fixed;left:-100px;top:-100px;width:30px;height:30px;' +
    'border:2.5px solid #43d9c4;border-radius:50%;pointer-events:none;z-index:2147483647;' +
    'transform:translate(-50%,-50%);box-shadow:0 0 14px rgba(67,217,196,.85),inset 0 0 10px rgba(67,217,196,.35);' +
    'transition:width .07s,height .07s,background .07s;';
  const dot = document.createElement('div');
  dot.style.cssText = 'position:fixed;left:-100px;top:-100px;width:6px;height:6px;background:#fff;' +
    'border-radius:50%;pointer-events:none;z-index:2147483647;transform:translate(-50%,-50%);' +
    'box-shadow:0 0 6px #43d9c4;';
  const attach = () => {
    document.documentElement.appendChild(ring);
    document.documentElement.appendChild(dot);
  };
  if (document.documentElement) attach();
  else document.addEventListener('DOMContentLoaded', attach);
  window.__ring = ring;
  document.addEventListener('mousemove', (e) => {
    ring.style.left = e.clientX + 'px'; ring.style.top = e.clientY + 'px';
    dot.style.left = e.clientX + 'px'; dot.style.top = e.clientY + 'px';
  }, true);
  document.addEventListener('mousedown', (e) => {
    ring.style.width = '22px'; ring.style.height = '22px';
    ring.style.background = 'rgba(67,217,196,.25)';
    const rip = document.createElement('div');
    rip.style.cssText = 'position:fixed;left:' + e.clientX + 'px;top:' + e.clientY + 'px;width:12px;height:12px;' +
      'border:2px solid #7aa2ff;border-radius:50%;pointer-events:none;z-index:2147483646;' +
      'transform:translate(-50%,-50%);transition:all .5s ease-out;';
    document.documentElement.appendChild(rip);
    requestAnimationFrame(() => {
      rip.style.width = '64px'; rip.style.height = '64px'; rip.style.opacity = '0';
    });
    setTimeout(() => rip.remove(), 560);
  }, true);
  document.addEventListener('mouseup', () => {
    ring.style.width = '30px'; ring.style.height = '30px';
    ring.style.background = 'transparent';
  }, true);
})();
"""


class Rec:
    """记录旁白时间轴并按节拍等待。"""

    def __init__(self, page, offset: float = 0.0):
        self.page = page
        self.t0 = time.time()
        self.offset = offset
        self.cues: list[dict] = []

    def now(self) -> float:
        return time.time() - self.t0 + self.offset

    def say(self, text: str, hold: float = 2.6, move: tuple[float, float] | None = None) -> None:
        t = self.now()
        self.cues.append({"t": round(t, 2), "text": text})
        print(f"[{t:6.1f}s] {text}")
        if move:
            self.page.mouse.move(move[0], move[1], steps=22)
        self.page.wait_for_timeout(int(hold * HOLD_SCALE * 1000))


class Driver:
    def __init__(self, page, rec: Rec, width: int, height: int):
        self.page = page
        self.rec = rec
        self.w, self.h = width, height

    def center(self, selector: str) -> tuple[float, float]:
        box = self.page.locator(selector).first.bounding_box()
        if not box:
            raise RuntimeError(f"找不到元素：{selector}")
        return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

    def hover(self, selector: str) -> None:
        x, y = self.center(selector)
        self.page.mouse.move(x, y, steps=24)
        self.page.wait_for_timeout(260)

    def click(self, selector: str, pause: float = 0.9) -> None:
        self.hover(selector)
        self.page.locator(selector).first.click()
        self.page.wait_for_timeout(int(pause * 1000))

    def scroll_input(self, y: int, pause: float = 0.7) -> None:
        self.page.eval_on_selector(
            ".pane-input .pane-body",
            f"el => el.scrollTo({{top:{y}, behavior:'smooth'}})")
        self.page.wait_for_timeout(int(pause * 1000))

    def scroll_input_to(self, selector: str, pause: float = 0.7) -> None:
        self.page.eval_on_selector(
            ".pane-input .pane-body",
            """el => {
                const t = document.querySelector('%s');
                if (!t) return;
                const r = t.getBoundingClientRect(), er = el.getBoundingClientRect();
                el.scrollTo({top: el.scrollTop + (r.top - er.top) - 110, behavior: 'smooth'});
            }""" % selector)
        self.page.wait_for_timeout(int(pause * 1000))

    def scroll_out(self, y: int, pause: float = 0.8) -> None:
        self.page.eval_on_selector("#out-body", f"el => el.scrollTo({{top:{y}, behavior:'smooth'}})")
        self.page.wait_for_timeout(int(pause * 1000))

    def wait_run(self, timeout: int = 60000) -> dict:
        self.page.wait_for_function(
            "() => { const r=document.querySelector('#result-root');"
            " return r && !r.hidden && document.querySelectorAll('#kpi-row .kpi').length >= 8; }",
            timeout=timeout)
        self.page.wait_for_timeout(1500)
        return self.page.evaluate(
            "() => Object.fromEntries([...document.querySelectorAll('#kpi-row .kpi')]"
            ".map(k => [k.querySelector('.kpi-label').textContent, k.querySelector('.kpi-value').textContent]))")


def build_srt(cues: list[dict], total: float, path: Path) -> None:
    def ts(sec: float) -> str:
        sec = max(0.0, sec)
        h, rem = divmod(sec, 3600)
        m, s = divmod(rem, 60)
        return f"{int(h):02d}:{int(m):02d}:{s:06.3f}".replace(".", ",")

    lines = []
    for i, cue in enumerate(cues):
        start = cue["t"]
        end = cues[i + 1]["t"] - 0.15 if i + 1 < len(cues) else total
        end = max(end, start + 1.8)
        lines.append(f"{i + 1}\n{ts(start)} --> {ts(end)}\n{cue['text']}\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def run(width: int, height: int) -> int:
    from playwright.sync_api import sync_playwright

    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)

    cam_feed = WORK / "cam.y4m"
    pano = ROOT / "artifacts/demo_results/pair1_SIFT_panorama.jpg"
    cam_args = []
    if pano.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(pano),
                        "-vf", "crop=960:540:x='(iw-960)*min(t/16,1)':y='(ih-540)/2',"
                               "scale=960:540,setsar=1",
                        "-t", "16", "-r", "30", "-pix_fmt", "yuv420p", str(cam_feed)],
                       check=True)
        cam_args = [f"--use-file-for-fake-video-capture={cam_feed}"]
        print(f"虚拟摄像头素材：{cam_feed}（{cam_feed.stat().st_size / 1024:.0f} KB）")

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROME, headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage", "--hide-scrollbars",
                  "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                  "--force-device-scale-factor=1", *cam_args])
        context = browser.new_context(
            viewport={"width": width, "height": height},
            record_video_dir=str(WORK),
            record_video_size={"width": width, "height": height},
            permissions=["camera"],
            accept_downloads=True,
        )
        context.add_init_script(CURSOR_JS)
        page = context.new_page()
        page.goto("about:blank")

        page.set_content(TITLE_HTML)
        rec = Rec(page)
        drv = Driver(page, rec, width, height)
        rec.say("选题三：图像特征点检测与匹配。两张有重叠区域的照片，从特征点一路做到图像配准。", hold=5.5,
                move=(width * 0.5, height * 0.52))

        # ---------------- 1. 示例：SIFT + 单应 ----------------
        page.goto(APP, wait_until="networkidle")
        page.wait_for_selector("#chip-backend.ok", timeout=20000)
        rec.say("界面按作业要求分为输入区 50% 与输出区 50%，支持本地上传、示例图对和摄像头三种输入。", hold=3.2,
                move=(width * 0.25, height * 0.12))
        drv.click('#source-tabs .seg-btn[data-mode="sample"]')
        rec.say("先选用内置示例：同一面照片墙，左右两个斜拍视角，重叠区域约 65%。", hold=2.4,
                move=(width * 0.2, height * 0.55))
        drv.hover(".sample-card:nth-child(1)")
        drv.click(".sample-card:nth-child(1)", pause=1.2)
        rec.say("两张图自带精确的真值单应矩阵，因此可以定量检验估计精度。", hold=2.6,
                move=(width * 0.25, height * 0.62))
        drv.scroll_input_to("#btn-run")
        drv.click("#btn-run", pause=0.4)
        kpi = drv.wait_run()
        drv.scroll_input(0, pause=0.5)
        print("   KPI:", kpi)
        rec.say(f"默认 SIFT 与单应模型：检测到 {kpi.get('特征点 A', '4000')} 与 {kpi.get('特征点 B', '4000')} 个特征点，"
                f"比值检验后 {kpi.get('匹配数（比值后）', '2664')} 对匹配，内点 {kpi.get('RANSAC 内点', '2612')} 个。",
                hold=3.2, move=(width * 0.75, height * 0.2))
        drv.scroll_out(0)
        rec.say("这一张对比图就是核心结果：上排是剔除前的全部匹配，下排是 RANSAC 之后，绿色为内点，红色是被剔除的外点。",
                hold=4.2, move=(width * 0.75, height * 0.55))
        drv.scroll_out(420)
        rec.say("可以看到错误匹配主要落在纹理重复或图案相似的位置，剔除后连线集中在真正重叠的区域。", hold=3.6,
                move=(width * 0.72, height * 0.7))
        drv.click('#out-tabs .tab[data-tab="keypoints"]', pause=1.6)
        rec.say("特征点标签页展示关键点的位置、尺度与主方向，这是流水线第一步的中间结果。", hold=3.2,
                move=(width * 0.78, height * 0.42))
        drv.scroll_out(560)
        rec.say("下面这张图把内点与外点画在图像 B 的坐标系上，外点通常分散，内点集中在重叠区域。", hold=3.4)
        drv.click('#out-tabs .tab[data-tab="registration"]', pause=1.6)
        drv.scroll_out(0)
        rec.say("配准结果：把图像 A 按单应矩阵变换到图像 B 的坐标系，半透明叠加后结构完全对齐。", hold=3.6,
                move=(width * 0.78, height * 0.55))
        drv.scroll_out(700)
        rec.say("棋盘格与差值热力图用于检查对齐质量，接缝越连续、差值越暗，说明配准越准确。", hold=3.4)
        drv.click('#out-tabs .tab[data-tab="panorama"]', pause=1.6)
        rec.say("利用同一个单应矩阵，还能直接拼出一张无缝全景。", hold=3.2,
                move=(width * 0.78, height * 0.55))
        drv.click('#out-tabs .tab[data-tab="detail"]', pause=1.6)
        rec.say("技术细节页给出 3×3 单应矩阵、旋转角、缩放、平移，以及检测、匹配、RANSAC、配准各阶段耗时。",
                hold=3.8, move=(width * 0.78, height * 0.35))

        # ---------------- 2. 参数交互 ----------------
        drv.click('#out-tabs .tab[data-tab="overview"]', pause=1.0)
        drv.scroll_out(0)
        rec.say("接下来对比参数影响：把检测器换成 ORB，并把比值阈值从 0.75 放宽到 0.85。", hold=2.6,
                move=(width * 0.16, height * 0.53))
        drv.scroll_input_to("#p-detector")
        page.select_option("#p-detector", "ORB")
        page.wait_for_timeout(500)
        page.eval_on_selector("#p-ratio",
                              "el => { el.value = '0.85'; el.dispatchEvent(new Event('input')); }")
        page.wait_for_timeout(600)
        rec.say("ORB 使用二进制描述子，速度更快；比值阈值放宽会保留更多匹配，但也会混入更多错误。", hold=2.8,
                move=(width * 0.16, height * 0.60))
        drv.scroll_input_to("#btn-run")
        drv.click("#btn-run", pause=0.4)
        kpi2 = drv.wait_run()
        drv.scroll_input(0, pause=0.5)
        print("   KPI(ORB):", kpi2)
        def _ms(v: str) -> str:
            try:
                return f"{float(str(v).replace('ms', '')):.0f} ms"
            except ValueError:
                return str(v)

        rec.say(f"同一组图：匹配数从 {kpi.get('匹配数（比值后）', '2664')} 变为 {kpi2.get('匹配数（比值后）', '-')}，"
                f"内点率从 {kpi.get('内点率', '-')} 变为 {kpi2.get('内点率', '-')}，"
                f"耗时从 {_ms(kpi.get('总耗时', '-'))} 降到 {_ms(kpi2.get('总耗时', '-'))}。",
                hold=4.0, move=(width * 0.75, height * 0.2))
        rec.say("这些数字变化和理论预期一致：ORB 更快，SIFT 更准，比值阈值直接控制匹配的纯度。", hold=3.2)
        page.select_option("#p-detector", "SIFT")
        page.eval_on_selector("#p-ratio",
                              "el => { el.value = '0.75'; el.dispatchEvent(new Event('input')); }")
        page.wait_for_timeout(600)

        # ---------------- 3. 本地上传 ----------------
        drv.scroll_input(0, pause=0.4)
        drv.click('#source-tabs .seg-btn[data-mode="upload"]', pause=0.9)
        rec.say("第二种输入是本地上传。这里用示例图模拟上传动作，实际使用时拖入任意手机照片即可。", hold=2.6,
                move=(width * 0.2, height * 0.2))
        page.set_input_files('[data-file="a"]', str(ROOT / "app/samples/pair2_a.jpg"))
        page.wait_for_timeout(900)
        page.set_input_files('[data-file="b"]', str(ROOT / "app/samples/pair2_b.jpg"))
        page.wait_for_timeout(1400)
        rec.say("两张木桌与图纸的照片已经载入，界面会显示文件名与预览。", hold=2.8,
                move=(width * 0.25, height * 0.3))
        drv.scroll_input_to("#btn-run")
        drv.click("#btn-run", pause=0.4)
        kpi3 = drv.wait_run()
        drv.scroll_input(0, pause=0.5)
        print("   KPI(upload):", kpi3)
        rec.say(f"上传链路与示例走完全相同的一套算法：{kpi3.get('匹配数（比值后）', '-')} 对匹配，"
                f"{kpi3.get('RANSAC 内点', '-')} 个内点，内点率 {kpi3.get('内点率', '-')}。",
                hold=3.6, move=(width * 0.75, height * 0.25))
        drv.scroll_out(300)
        rec.say("剔除前后的对比同样一目了然。", hold=2.6)

        # ---------------- 4. 摄像头 ----------------
        drv.scroll_out(0)
        drv.click('#source-tabs .seg-btn[data-mode="camera"]', pause=0.9)
        rec.say("第三个输入是本地摄像头，这是作业的加分项。这里用 Chrome 虚拟摄像头进行演示。", hold=2.6,
                move=(width * 0.2, height * 0.35))
        drv.click("#btn-camera-open", pause=1.2)
        page.wait_for_function("() => { const v=document.querySelector('#camera-video'); return v && v.videoWidth>0; }",
                               timeout=20000)
        page.wait_for_timeout(1200)
        rec.say("摄像头画面实时预览，点击按钮即可把当前帧拍摄为图像 A 或图像 B。", hold=2.8,
                move=(width * 0.2, height * 0.55))
        drv.scroll_input_to("#camera-panel")
        drv.click("#btn-shot-a", pause=1.4)
        drv.click("#btn-shot-b", pause=1.4)
        rec.say("先后拍摄两帧，保持足够的画面重叠，然后直接进入同一条流水线。", hold=2.8,
                move=(width * 0.2, height * 0.75))
        drv.scroll_input_to("#btn-run")
        drv.click("#btn-run", pause=0.4)
        kpi4 = drv.wait_run()
        drv.scroll_input(0, pause=0.5)
        print("   KPI(camera):", kpi4)
        rec.say(f"采集到的两帧完成匹配，得到 {kpi4.get('RANSAC 内点', '-')} 个内点，"
                f"并给出变换矩阵与配准结果。", hold=3.4, move=(width * 0.75, height * 0.25))

        # ---------------- 5. 下载 ----------------
        drv.scroll_out(0)
        rec.say("最后是结果导出：指标 JSON 记录全部参数、矩阵与统计量，结果 ZIP 打包所有中间结果图。", hold=2.6,
                move=(width * 0.8, height * 0.075))
        files = page.evaluate("""async () => {
            const links = [document.querySelector('#dl-metrics').getAttribute('href'),
                           document.querySelector('#dl-bundle').getAttribute('href')];
            const out = [];
            for (const url of links) {
                const resp = await fetch(url);
                const blob = await resp.blob();
                const name = url.includes('metrics') ? 'metrics.json' : 'results.zip';
                const a = document.createElement('a');
                a.href = URL.createObjectURL(blob);
                a.download = name;
                document.body.appendChild(a);
                a.click();
                a.remove();
                out.push({name: name, kb: Math.round(blob.size / 1024)});
            }
            return out;
        }""")
        json_info = files[0]
        zip_info = files[1]
        print("   下载：", files)

        def _kb(v: int) -> str:
            return f"{v / 1024:.1f} MB" if v >= 1024 else f"{v} KB"

        rec.say(f"已导出 {json_info['name']}（{_kb(json_info['kb'])}），参数、矩阵与全部指标都在里面。",
                hold=2.6, move=(width * 0.82, height * 0.1))
        rec.say(f"结果压缩包 {_kb(zip_info['kb'])}，包含全部可视化结果图与指标文件。", hold=2.8,
                move=(width * 0.9, height * 0.1))

        page.evaluate("""(items) => {
            const box = document.createElement('div');
            box.style.cssText = 'position:fixed;left:50%;bottom:118px;transform:translateX(-50%);' +
              'display:flex;gap:12px;z-index:99999;font-family:Noto Sans CJK SC,sans-serif;';
            items.forEach(t => {
                const d = document.createElement('div');
                d.style.cssText = 'background:#10211f;border:1px solid #43d9c4;color:#dff7f2;' +
                  'padding:12px 20px;border-radius:12px;font-size:17px;' +
                  'box-shadow:0 12px 30px rgba(0,0,0,.55);';
                d.textContent = t;
                box.appendChild(d);
            });
            document.documentElement.appendChild(box);
        }""", [f"✓ 已保存 {json_info['name']}（{_kb(json_info['kb'])}）",
                f"✓ 已保存 results.zip（{_kb(zip_info['kb'])}）"])
        page.wait_for_timeout(3000)

        # 片尾卡片由 build_video.py 用图片拼接，避免录屏末尾丢帧


        total = rec.now() + 1.0
        context.close()
        video_path = page.video.path()
        browser.close()

    # 保存录屏与时间轴
    raw = WORK / "raw.webm"
    shutil.move(video_path, raw)
    (WORK / "cues.json").write_text(
        json.dumps({"total": total, "cues": rec.cues}, ensure_ascii=False, indent=2), encoding="utf-8")
    build_srt(rec.cues, total, DEMO / "subs.srt")
    print(f"\n录屏完成：{raw}（{raw.stat().st_size / 1024 / 1024:.1f} MB），时长约 {total:.0f}s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    args = ap.parse_args()
    DEMO.mkdir(parents=True, exist_ok=True)
    return run(args.width, args.height)


if __name__ == "__main__":
    sys.exit(main())
