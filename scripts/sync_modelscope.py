"""把本地仓库镜像同步到魔搭社区模型仓库（幂等：只传新增/改动的文件）。

用法：
    MODELSCOPE_API_TOKEN=xxx python scripts/sync_modelscope.py          # 只报告
    MODELSCOPE_API_TOKEN=xxx python scripts/sync_modelscope.py --apply  # 真正上传

映射规则：
    publish/modelscope/README.md -> README.md   （模型卡）
    README.md                    -> PROJECT_README.md
    其余按相对路径原样镜像（源码 / 实验数据 / 纹理图片 / data）
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Yxpilow/PicturePointNet"

# 本地不需要镜像到魔搭的路径
SKIP_PREFIX = (".git/", ".workbuddy/", "publish/", "__pycache__/", ".idea/", "data/external/")
SKIP_SUFFIX = (".miora", ".pyc", ".onnx", ".log")
SKIP_FILES = {"data/sample_1000.json", "data/qa_pairs.json", ".gitignore"}


def local_manifest() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(SKIP_PREFIX) or rel.endswith(SKIP_SUFFIX) or rel in SKIP_FILES:
            continue
        out[rel] = p

    # 模型卡（publish/ 被 SKIP_PREFIX 排除，需单独取）与主 README 的重命名必须在
    # 写回之前先把两个源文件都取出来，否则后者会覆盖前者。
    card_src = ROOT / "publish" / "modelscope" / "README.md"
    main_src = out.pop("README.md", None)
    if card_src.exists():
        out["README.md"] = card_src
    if main_src is not None:
        out["PROJECT_README.md"] = main_src
    return out


def remote_manifest(api) -> dict[str, int]:
    files = api.get_model_files(model_id=MODEL_ID, recursive=True)
    return {f["Path"]: f.get("Size", -1) for f in files}


TEXT_EXT = {".md", ".py", ".json", ".toml", ".txt", ".bat", ".cmd", ".cfg", ".ini", ".yml", ".yaml"}


def norm_size(p: Path) -> int:
    """魔搭按 LF 存储，本机检出可能是 CRLF；文本按去 CR 后的字节数比较，避免误报。

    图片等二进制文件里本来就含 0x0D，必须按原样比较。
    """
    data = p.read_bytes()
    if p.suffix.lower() in TEXT_EXT:
        return len(data) - data.count(b"\r")
    return len(data)


def upload_payload(p: Path) -> Path:
    """文本文件若含 CRLF，先写一份 LF 临时副本再上传，保证远端与 norm_size 口径一致。"""
    if p.suffix.lower() in TEXT_EXT:
        data = p.read_bytes()
        if b"\r\n" in data:
            tmp = Path(tempfile.gettempdir()) / f"ppn_sync_{p.name}"
            tmp.write_bytes(data.replace(b"\r\n", b"\n"))
            return tmp
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="真正执行上传")
    args = ap.parse_args()

    token = os.environ.get("MODELSCOPE_API_TOKEN", "")
    if not token:
        print("缺少 MODELSCOPE_API_TOKEN")
        return 2

    from modelscope.hub.api import HubApi

    api = HubApi()
    api.login(token)

    local = local_manifest()
    remote = remote_manifest(api)

    todo = [r for r, p in local.items() if remote.get(r) != norm_size(p)]
    same = len(local) - len(todo)
    print(f"仓库共 {len(local)} 个文件，已一致 {same}，待更新 {len(todo)}")
    for r in todo:
        mark = "+" if r not in remote else "~"
        print(f"  {mark} {r}  {remote.get(r, '-')} -> {norm_size(local[r])}")

    if not args.apply:
        print("\n未上传。加 --apply 执行。")
        return 0

    ok = fail = 0
    for r in todo:
        try:
            api.upload_file(
                path_or_fileobj=str(upload_payload(local[r])),
                path_in_repo=r,
                repo_id=MODEL_ID,
                repo_type="model",
            )
            ok += 1
            print(f"[ok] {r}")
        except Exception as e:  # noqa: BLE001
            fail += 1
            print(f"[FAIL] {r}: {type(e).__name__}: {str(e)[:140]}")

    print(f"\n上传完成 {ok} 个，失败 {fail} 个 → https://modelscope.cn/models/{MODEL_ID}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
