"""pytest 共享配置：结果目录重定向到临时目录，避免污染项目 runs/。"""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("FMS_RESULTS_DIR", tempfile.mkdtemp(prefix="fms-test-runs-"))
os.environ.setdefault("FMS_NO_BROWSER", "1")
