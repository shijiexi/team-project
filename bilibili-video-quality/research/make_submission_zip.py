# -*- coding: utf-8 -*-
"""把当前项目打成可上传学习通的作业提交 zip（自动排除大文件/缓存/临时文件）。

运行（项目根目录）：python research/make_submission_zip.py
输出：上一级目录的 作业提交包_B站视频发布前潜力初筛_v2.zip
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "作业提交包_B站视频发布前潜力初筛_v2.zip"

EXCLUDE_DIRS = {".venv", "__pycache__", ".git", "raw", ".vscode", ".idea"}
EXCLUDE_SUFFIX = {".pyc", ".pyo"}
EXCLUDE_REL = {
    "artifacts/prescreen_model.joblib",
    "artifacts/quality_model.joblib",
    "research/data/run_log.txt",
}


def should_skip(rel: Path) -> bool:
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return True
    if rel.suffix.lower() in EXCLUDE_SUFFIX:
        return True
    s = str(rel).replace("\\", "/")
    if s in EXCLUDE_REL:
        return True
    if s.startswith("research/report/_"):
        return True
    if s.endswith(".zip"):
        return True
    return False


def main():
    if OUT.exists():
        OUT.unlink()
    files = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if should_skip(rel):
            continue
        files.append((p, Path(ROOT.name) / rel))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p, arc in sorted(files, key=lambda x: str(x[1])):
            z.write(p, str(arc).replace("\\", "/"))
    # 校验
    with zipfile.ZipFile(OUT) as z:
        bad = z.testzip()
        n = len(z.infolist())
    print(f"已生成 {OUT}")
    print(f"文件数 {n}，大小 {OUT.stat().st_size/1024/1024:.2f} MB，校验 {'通过' if bad is None else '失败:'+str(bad)}")


if __name__ == "__main__":
    main()
