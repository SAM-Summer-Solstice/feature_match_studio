"""启动脚本：python run.py [--port 8000] [--no-browser]

等价于：
    uvicorn app.web.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _deep_line() -> str:
    """启动时打印深度学习增强的实际设备，便于确认 GPU 是否生效。"""
    from app.core.deep_optional import deep_status

    status = deep_status()
    if not status["enabled"]:
        return "  深度学习增强：未启用（加 --deep 或设置 FMS_ENABLE_DEEP=1 启用 GPU 推理）"
    if not status["available"]:
        return f"  深度学习增强：不可用（{status['reason']}），将使用传统方法"
    return (f"  深度学习增强：可用（设备 {status['device']}）\n"
            f"  说明：{status['reason']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="特征点检测与匹配工作台")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8000, help="端口（默认 8000）")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--reload", action="store_true", help="开发模式热重载")
    parser.add_argument("--deep", action="store_true",
                        help="启用 SuperPoint + LightGlue 深度学习匹配（GPU 优先，不可用时自动回退）")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None,
                        help="深度学习推理设备，默认 auto（有 GPU 用 GPU）")
    args = parser.parse_args()

    if args.deep:
        os.environ["FMS_ENABLE_DEEP"] = "1"
    if args.device:
        os.environ["FMS_DEEP_DEVICE"] = args.device

    url = f"http://{args.host if args.host != '0.0.0.0' else '127.0.0.1'}:{args.port}"
    print("=" * 64)
    print("  特征点检测与匹配工作台")
    print(f"  访问地址：{url}")
    print(f"  API 文档：{url}/docs")
    print(_deep_line())
    print("  按 Ctrl+C 停止服务")
    print("=" * 64)

    if not args.no_browser and os.environ.get("FMS_NO_BROWSER", "0") != "1":
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    import uvicorn

    uvicorn.run("app.web.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
