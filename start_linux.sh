#!/usr/bin/env bash
# 一键启动（Linux / macOS）：创建虚拟环境、安装依赖、启动服务
# 用法：./start_linux.sh [端口]
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON:-python3}"
PORT="${1:-8000}"

echo "============================================================"
echo "  特征点检测与匹配工作台（SIFT / ORB / AKAZE）"
echo "============================================================"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[错误] 未找到 $PYTHON_BIN，请先安装 Python 3.10+"
  exit 1
fi
"$PYTHON_BIN" --version

if [ ! -x ".venv/bin/python" ]; then
  echo "[1/3] 创建虚拟环境 .venv ..."
  "$PYTHON_BIN" -m venv .venv
else
  echo "[1/3] 虚拟环境已存在"
fi

echo "[2/3] 安装依赖 ..."
./.venv/bin/python -m pip install --upgrade pip >/dev/null 2>&1 || true
if ! ./.venv/bin/python -m pip install -r requirements.txt; then
  echo "[警告] 默认源安装失败，尝试清华镜像 ..."
  ./.venv/bin/python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
fi

echo "[3/3] 启动服务，端口 ${PORT} ..."
echo
echo "  浏览器访问：http://127.0.0.1:${PORT}"
echo "  API 文档：  http://127.0.0.1:${PORT}/docs"
echo "  Ctrl+C 停止服务"
echo
exec ./.venv/bin/python run.py --port "$PORT"
