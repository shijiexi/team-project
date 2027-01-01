# -*- coding: utf-8 -*-
"""盲测防污染启封：阶段 A（纯人工）填完并锁定后，才生成阶段 B 的模型建议。

用法：
    python research/blind_reveal.py

流程：
    1. 检查 阶段A_纯人工记录表.csv：20 行全部填了合法档位、1–5 置信度、正数耗时；
    2. 写出 阶段A_锁定凭证.json（文件 SHA256 + 锁定时间 + 行数）；
    3. 生成 阶段B_模型建议_启封版.csv（模型建议档位、最高概率），供主评做阶段 B 复判；
    4. 若阶段 A 在锁定后被改动（哈希不一致），拒绝启封并报错。
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

BLIND_DIR = Path(__file__).resolve().parent / "blind_test"
LABELS = ["待优化", "达标", "优质"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    a_path = BLIND_DIR / "阶段A_纯人工记录表.csv"
    key_path = BLIND_DIR / "盲测答案_保密.csv"
    lock_path = BLIND_DIR / "阶段A_锁定凭证.json"
    reveal_path = BLIND_DIR / "阶段B_模型建议_启封版.csv"

    if not a_path.exists():
        print("找不到阶段A记录表，请先运行 python research/make_blind_test.py")
        return 1
    a = pd.read_csv(a_path, encoding="utf-8-sig")
    n = len(a)
    labels = a["人工初判档位（优质/达标/待优化）"].astype(str).str.strip()
    conf = pd.to_numeric(a["人工置信度（1-5）"], errors="coerce")
    secs = pd.to_numeric(a["耗时（秒）"], errors="coerce")
    bad_label = a.loc[~labels.isin(LABELS), "盲测编号"].tolist()
    bad_conf = a.loc[~conf.between(1, 5), "盲测编号"].tolist()
    bad_time = a.loc[~(secs > 0), "盲测编号"].tolist()

    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock.get("sha256") != sha256(a_path):
            print("⚠ 阶段A记录表在锁定后被修改过：哈希与锁定凭证不一致，拒绝启封。")
            print("  如确实需要修正，请说明原因并删除 阶段A_锁定凭证.json 后重新锁定（需在PR/记录中说明）。")
            return 2
        print("阶段A已锁定且未被改动，继续生成启封版……")
    else:
        if bad_label or bad_conf or bad_time:
            print("阶段A还没填完整，不能启封模型建议：")
            if bad_label:
                print("  档位不合法/为空：", bad_label)
            if bad_conf:
                print("  置信度不是 1–5：", bad_conf)
            if bad_time:
                print("  耗时不是正数：", bad_time)
            return 1
        if n != 20:
            print(f"阶段A应有 20 行，当前 {n} 行")
            return 1
        lock = {
            "locked_at": datetime.now().isoformat(timespec="seconds"),
            "file": a_path.name,
            "n_rows": int(n),
            "sha256": sha256(a_path),
            "note": "阶段A纯人工记录在查看任何模型建议前锁定；之后不得修改，否则启封校验失败。",
        }
        lock_path.write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
        print("✓ 阶段A已锁定：", lock_path.name, "sha256 =", lock["sha256"][:16], "…")

    key = pd.read_csv(key_path, encoding="utf-8-sig")
    reveal = key[["盲测编号", "category", "title", "模型预测", "模型最高概率"]].copy()
    reveal = reveal.rename(columns={"category": "领域", "title": "标题",
                                    "模型预测": "模型建议档位"})
    reveal.insert(0, "序号", range(1, len(reveal) + 1))
    reveal["模型建议档位"] = reveal["模型建议档位"].astype(str)
    reveal.to_csv(reveal_path, index=False, encoding="utf-8-sig")
    print("✓ 已生成启封版模型建议：", reveal_path.name, f"（{len(reveal)} 条）")
    print("下一步：按 盲测操作说明.md 做阶段B复判并填写 阶段B_模型辅助记录表.csv，再运行 blind_test_score.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
