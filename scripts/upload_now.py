"""一次性上传脚本（凭证已在环境变量/参数中）。发布后可从仓库删除。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TOKEN = os.environ.get("MODELSCOPE_API_TOKEN", "")
MODEL_ID = "Yxpilow/PicturePointNet"

from modelscope.hub.api import HubApi

api = HubApi()
api.login(TOKEN)

# (本地文件, 仓库内路径)
files = [
    (ROOT / "publish" / "modelscope" / "README.md", "README.md"),
    (ROOT / "README.md", "PROJECT_README.md"),
    (ROOT / "LICENSE", "LICENSE"),
    (ROOT / "requirements.txt", "requirements.txt"),
    (ROOT / "pyproject.toml", "pyproject.toml"),
    (ROOT / "experiments" / "results.json", "experiments/results.json"),
]
# 源码
for p in sorted((ROOT / "ppn").glob("*.py")):
    files.append((p, f"ppn/{p.name}"))
for p in sorted((ROOT / "scripts").glob("*.py")):
    files.append((p, f"scripts/{p.name}"))

for local, remote in files:
    if not local.exists():
        print(f"[skip] missing {local}")
        continue
    try:
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=remote,
            repo_id=MODEL_ID,
            repo_type="model",
        )
        print(f"[ok] {remote}")
    except Exception as e:
        print(f"[FAIL] {remote}: {type(e).__name__}: {str(e)[:120]}")

print(f"\nDone: https://modelscope.cn/models/{MODEL_ID}")
