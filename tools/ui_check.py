"""UI 端到端验证脚本（开发自测用，非项目运行依赖）。

使用 Playwright 驱动本机 Chrome，验证：
1. 页面加载与后端连通
2. 示例图对 → 运行 → 结果渲染
3. 本地上传（file input）→ 运行 → 结果渲染
4. 摄像头（Chrome 虚拟摄像头）→ 拍摄 → 运行
并保存截图到 artifacts/screenshots/。

运行：
    pip install playwright
    python tools/ui_check.py --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "artifacts" / "screenshots"
CHROME = "/opt/google/chrome/chrome"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8123")
    parser.add_argument("--headless", action="store_true", default=True)
    args = parser.parse_args()

    from playwright.sync_api import sync_playwright

    SHOTS.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROME,
            headless=args.headless,
            args=["--no-sandbox", "--use-fake-device-for-media-stream",
                  "--use-fake-ui-for-media-stream", "--disable-dev-shm-usage"],
        )
        context = browser.new_context(
            viewport={"width": 1700, "height": 1080},
            permissions=["camera"],
        )
        page = context.new_page()
        page.goto(args.url, wait_until="networkidle")
        page.wait_for_selector("#chip-backend.ok", timeout=15000)
        print("[ok] 页面加载，后端就绪")
        page.screenshot(path=str(SHOTS / "pw_01_home.png"))

        # ---------------- 1. 示例图对 ----------------
        page.click('#source-tabs .seg-btn[data-mode="sample"]')
        page.wait_for_selector(".sample-card", timeout=10000)
        page.click(".sample-card:nth-child(4)")          # pair4：外点多，演示效果最好
        page.wait_for_function("document.querySelector('[data-meta=\"b\"]').textContent.length > 6")
        page.click("#btn-run")
        page.wait_for_selector(".kpi-row .kpi", timeout=60000)
        page.wait_for_function("document.querySelector('#result-root').hidden === false")
        kpi_text = page.inner_text("#kpi-row")
        print("[ok] 示例图对运行完成：", " | ".join(kpi_text.split("\n")[:6]))
        page.screenshot(path=str(SHOTS / "pw_02_sample_result.png"), full_page=False)

        # 切换输出标签，确认各面板有图
        for tab, shot in (("matches", "pw_03_matches.png"), ("registration", "pw_04_registration.png"),
                          ("panorama", "pw_05_panorama.png"), ("detail", "pw_06_detail.png")):
            page.click(f'#out-tabs .tab[data-tab="{tab}"]')
            page.wait_for_timeout(900)
            visible = page.locator(f'.tab-panel[data-panel="{tab}"] img').count()
            if visible == 0:
                failures.append(f"标签 {tab} 未渲染图片")
            else:
                print(f"[ok] 标签 {tab} 图片数：{visible}")
            page.screenshot(path=str(SHOTS / shot))

        # 下载链接可用性（HTTP HEAD）
        href = page.get_attribute("#dl-bundle", "href")
        resp = page.request.get(args.url + href)
        print(f"[{'ok' if resp.ok else 'fail'}] 结果 ZIP 下载 HTTP {resp.status}")
        if not resp.ok:
            failures.append("ZIP 下载失败")

        # ---------------- 2. 本地上传 ----------------
        page.goto(args.url, wait_until="networkidle")
        page.set_input_files('[data-file="a"]', str(ROOT / "app/samples/pair2_a.jpg"))
        page.set_input_files('[data-file="b"]', str(ROOT / "app/samples/pair2_b.jpg"))
        page.wait_for_function("document.querySelector('[data-meta=\"b\"]').textContent.includes('pair2')")
        page.select_option("#p-detector", "ORB")
        page.select_option("#p-transform", "affine")
        page.click("#btn-run")
        page.wait_for_selector("#result-root .kpi", timeout=60000)
        page.wait_for_timeout(1200)
        text = page.inner_text("#kpi-row")
        print("[ok] 本地上传 + ORB + 仿射运行完成：", " | ".join(text.split("\n")[:4]))
        page.screenshot(path=str(SHOTS / "pw_07_upload_orB_affine.png"))
        page.select_option("#p-detector", "SIFT")
        page.select_option("#p-transform", "homography")

        # ---------------- 3. 摄像头 ----------------
        page.goto(args.url + "?mode=camera", wait_until="networkidle")
        page.click("#btn-camera-open")
        page.wait_for_function(
            "(() => { const v=document.querySelector('#camera-video');"
            " return v && v.videoWidth > 0; })()", timeout=20000)
        print("[ok] 摄像头打开成功（虚拟设备）")
        page.wait_for_timeout(600)
        page.click("#btn-shot-a")
        page.wait_for_timeout(700)
        page.click("#btn-shot-b")
        page.wait_for_function("document.querySelector('[data-meta=\"b\"]').textContent.includes('camera')",
                               timeout=10000)
        print("[ok] 摄像头拍摄已填入两个槽位")
        page.screenshot(path=str(SHOTS / "pw_08_camera_captured.png"))
        page.click("#btn-run")
        page.wait_for_selector("#result-root .kpi", timeout=60000)
        page.wait_for_timeout(1500)
        msg = page.inner_text("#msg-box") if page.is_visible("#msg-box") else ""
        print("[ok] 摄像头图像运行完成，提示：", msg.replace("\n", " ")[:120])
        page.screenshot(path=str(SHOTS / "pw_09_camera_result.png"))

        # ---------------- 4. 参数联动 ----------------
        page.goto(args.url, wait_until="networkidle")
        page.set_input_files('[data-file="a"]', str(ROOT / "app/samples/pair1_a.jpg"))
        page.set_input_files('[data-file="b"]', str(ROOT / "app/samples/pair1_b.jpg"))
        page.eval_on_selector(
            "#p-ratio", "el => { el.value = '0.9'; el.dispatchEvent(new Event('input')); }")
        page.wait_for_timeout(300)
        label = page.inner_text("#v-ratio")
        print(f"[{'ok' if label == '0.90' else 'fail'}] 比值阈值滑块联动：{label}")
        if label != "0.90":
            failures.append("滑块数值未联动")

        browser.close()

    print("\n" + ("[全部通过]" if not failures else f"[失败项] {failures}"))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
