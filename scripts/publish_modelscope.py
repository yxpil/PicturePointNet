"""辅助上传魔搭社区（需本机已 modelscope login）。不自动执行。

用法：
    python scripts/publish_modelscope.py --model-id 你的用户名/PicturePointNet
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    args = ap.parse_args()

    try:
        from modelscope.hub.api import HubApi
    except ImportError:
        print("[publish] 请先 pip install modelscope 并 modelscope login --token ...")
        return

    api = HubApi()
    api.login()  # 使用已保存的凭证
    api.create_model(args.model_id, license="apache-2.0")

    files = [
        ROOT / "publish" / "modelscope" / "README.md",
        ROOT / "README.md",
        ROOT / "LICENSE",
    ]
    results = ROOT / "experiments" / "results.json"
    if results.exists():
        files.append(results)

    for f in files:
        api.upload_file(
            path_or_fileobj=str(f),
            path_in_repo=f.name if f.name != "README.md" or f.parent.name != "modelscope" else "README.md",
            repo_id=args.model_id,
            repo_type="model",
        )
        print(f"[publish] uploaded {f.name}")
    print(f"[publish] done: https://modelscope.cn/models/{args.model_id}")


if __name__ == "__main__":
    main()
