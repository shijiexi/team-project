# -*- coding: utf-8 -*-
"""汇总 20 条盲测结果：人工 vs 模型辅助。

前置：先按《盲测操作说明.md》完成并填写
    research/blind_test/阶段A_纯人工记录表.csv
    research/blind_test/阶段B_模型辅助记录表.csv
然后运行：
    python research/blind_test_score.py
输出：
    research/blind_test/盲测结果.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research.common import BLIND_DIR, LABELS_LOW_TO_HIGH  # noqa: E402


def _norm(x):
    s = str(x).strip()
    return s if s in LABELS_LOW_TO_HIGH else ""


def main():
    a_path = BLIND_DIR / "阶段A_纯人工记录表.csv"
    b_path = BLIND_DIR / "阶段B_模型辅助记录表.csv"
    key_path = BLIND_DIR / "盲测答案_保密.csv"
    a = pd.read_csv(a_path, encoding="utf-8-sig")
    b = pd.read_csv(b_path, encoding="utf-8-sig")
    key = pd.read_csv(key_path, encoding="utf-8-sig")

    a["人工初判"] = a["人工初判档位（优质/达标/待优化）"].map(_norm)
    b["人工复判"] = b["人工复判档位（看完模型后）"].map(_norm)
    a["耗时秒"] = pd.to_numeric(a["耗时（秒）"], errors="coerce")
    # 阶段B复判耗时（可选列，交互答题器会写入；手工填表可能没有）
    b["耗时秒B"] = (pd.to_numeric(b["复判耗时（秒）"], errors="coerce")
                    if "复判耗时（秒）" in b.columns else pd.Series([float("nan")] * len(b)))
    # 模型建议统一从保密答案里取（阶段B表不预填模型建议，防止阶段A提前看到；启封走 blind_reveal.py）
    df = (a[["盲测编号", "人工初判", "耗时秒"]]
          .merge(b[["盲测编号", "人工复判", "是否改判（是/否）", "耗时秒B"]], on="盲测编号", how="inner")
          .merge(key[["盲测编号", "真实档位", "模型预测", "模型最高概率"]], on="盲测编号", how="inner"))

    missing_a = df[df["人工初判"] == ""]["盲测编号"].tolist()
    missing_b = df[df["人工复判"] == ""]["盲测编号"].tolist()
    if missing_a or missing_b:
        print("盲测还没填完整：")
        if missing_a:
            print("  阶段A 缺：", missing_a)
        if missing_b:
            print("  阶段B 缺：", missing_b)
        out = {"status": "incomplete", "missing_phase_a": missing_a, "missing_phase_b": missing_b}
        with open(BLIND_DIR / "盲测结果.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        return

    y_true = df["真实档位"].astype(str).to_numpy()
    human = df["人工初判"].astype(str).to_numpy()
    model = df["模型预测"].astype(str).to_numpy()
    final = df["人工复判"].astype(str).to_numpy()
    changed = final != human

    def metrics(pred):
        return {
            "accuracy": round(float(accuracy_score(y_true, pred)), 4),
            "macro_f1": round(float(f1_score(y_true, pred, average="macro",
                                              labels=LABELS_LOW_TO_HIGH, zero_division=0)), 4),
        }

    # 归类口径（只按“是否改判 / 最终是否等于模型 / 是否等于真实”划分，不混称）：
    #   改判且最终=模型且仍错  → 盲信（改判跟随模型但改错）
    #   改判且最终=模型且正确  → 听模型改对（改判方向与模型一致，结果正确）
    #   未改判、人工对而模型错 → 坚持原判、纠正模型
    #   未改判、人工错而模型对 → 未采纳正确的模型建议
    #   未改判、两边都错/都对 → 保持原判
    df["changed_flag"] = changed
    blind_trust = df[changed & (final == model) & (final != y_true)]
    follow_model_correct = df[changed & (final == model) & (final == y_true)]
    human_correct_model = df[(~changed) & (human == y_true) & (model != y_true)]
    missed_model = df[(~changed) & (human != y_true) & (model == y_true)]
    both_wrong = df[(~changed) & (human != y_true) & (model != y_true)]
    both_right = df[(~changed) & (human == y_true) & (model == y_true)]
    changed_to_model_n = int((changed & (final == model)).sum())
    avg_time = float(df["耗时秒"].dropna().mean()) if df["耗时秒"].notna().any() else None
    avg_time_b = float(df["耗时秒B"].dropna().mean()) if df["耗时秒B"].notna().any() else None

    lock_path = BLIND_DIR / "阶段A_锁定凭证.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else None
    if lock:
        import hashlib
        cur = hashlib.sha256(a_path.read_bytes()).hexdigest()
        lock["sha256_matches_now"] = (cur == lock.get("sha256"))
    out = {
        "status": "ok",
        "n": int(len(df)),
        "phase_a_lock": lock,
        "human": {**metrics(human), "avg_seconds": round(avg_time, 1) if avg_time else None,
                  "total_seconds": round(float(df["耗时秒"].dropna().sum()), 1) if avg_time else None},
        "model": metrics(model),
        "assisted": {**metrics(final),
                     "changed_count": int(changed.sum()),
                     "changed_to_model_n": changed_to_model_n,
                     "model_was_wrong_n": int((model != y_true).sum()),
                     "avg_seconds": round(avg_time_b, 1) if avg_time_b else None,
                     "total_seconds": round(float(df["耗时秒B"].dropna().sum()), 1) if avg_time_b else None},
        "blind_trust_cases": blind_trust[["盲测编号", "真实档位", "人工初判", "模型预测", "人工复判"]]
            .to_dict("records"),
        "follow_model_correct_cases": follow_model_correct[["盲测编号", "真实档位", "人工初判", "模型预测", "人工复判"]]
            .to_dict("records"),
        "human_corrected_model_cases": human_correct_model[["盲测编号", "真实档位", "人工初判", "模型预测", "人工复判"]]
            .to_dict("records"),
        "missed_model_correct_cases": missed_model[["盲测编号", "真实档位", "人工初判", "模型预测", "人工复判"]]
            .to_dict("records"),
        "both_wrong_unchanged_cases": both_wrong[["盲测编号", "真实档位", "人工初判", "模型预测", "人工复判"]]
            .to_dict("records"),
        "both_right_unchanged_cases": both_right[["盲测编号", "真实档位", "人工初判", "模型预测", "人工复判"]]
            .to_dict("records"),
    }
    with open(BLIND_DIR / "盲测结果.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("=" * 60)
    print("20 条盲测结果汇总")
    print("=" * 60)
    print(f"纯人工   Acc={out['human']['accuracy']:.1%}  Macro-F1={out['human']['macro_f1']:.3f}  "
          f"平均耗时={out['human']['avg_seconds']} 秒")
    print(f"模型单独 Acc={out['model']['accuracy']:.1%}  Macro-F1={out['model']['macro_f1']:.3f}")
    print(f"人机结合 Acc={out['assisted']['accuracy']:.1%}  Macro-F1={out['assisted']['macro_f1']:.3f}  "
          f"改判 {out['assisted']['changed_count']} 条"
          + (f"  平均耗时={out['assisted']['avg_seconds']} 秒" if out['assisted'].get('avg_seconds') else ""))
    print(f"改判 {out['assisted']['changed_count']} 条（其中 {out['assisted']['changed_to_model_n']} 条改向模型建议）")
    print(f"盲信（改判跟随模型且仍错）：{len(out['blind_trust_cases'])} 条；"
          f"听模型改对：{len(out['follow_model_correct_cases'])} 条；"
          f"坚持原判纠正模型：{len(out['human_corrected_model_cases'])} 条；"
          f"未采纳正确建议：{len(out['missed_model_correct_cases'])} 条；"
          f"未改判且都错：{len(out['both_wrong_unchanged_cases'])} 条")
    print("已写", BLIND_DIR / "盲测结果.json")


if __name__ == "__main__":
    main()
