# -*- coding: utf-8 -*-
"""汇总 20 条盲测结果：人工 vs 模型辅助。

前置：先按《盲测操作说明.md》完成并填写
    research/blind_test/阶段A_纯人工记录表.csv
    research/blind_test/阶段B_模型辅助记录表.csv
然后运行：
    python research/blind_test_score.py
输出：
    research/blind_test/盲测结果.json

口径（把"人工 vs 模型"几种关系分开报，不混成一个"盲信"总数）：
  - blind_trust_cases：初判正确 → 看模型后改判跟模型 → 改错（真正"被模型带偏"）
  - followed_model_wrong_cases：改判跟模型且最终错（含上类；其余为初判本来也错、跟模型后仍错）
  - adopted_model_correct_cases：改判跟模型且改对
  - human_corrected_model_cases：模型判错，人工最终判对
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research.common import BLIND_DIR, LABELS_LOW_TO_HIGH  # noqa: E402


def _norm(x):
    s = str(x).strip()
    return s if s in LABELS_LOW_TO_HIGH else ""


def _cases(df, cols):
    return [{c: (None if pd.isna(r[c]) else r[c]) for c in cols} for _, r in df.iterrows()]


def main():
    a_path = BLIND_DIR / "阶段A_纯人工记录表.csv"
    b_path = BLIND_DIR / "阶段B_模型辅助记录表.csv"
    key_path = BLIND_DIR / "盲测答案_保密.csv"
    a = pd.read_csv(a_path, encoding="utf-8-sig")
    b = pd.read_csv(b_path, encoding="utf-8-sig")
    key = pd.read_csv(key_path, encoding="utf-8-sig").rename(columns={"category": "领域"})

    a["人工初判"] = a["人工初判档位（优质/达标/待优化）"].map(_norm)
    b["人工复判"] = b["人工复判档位（看完模型后）"].map(_norm)
    a["耗时秒"] = pd.to_numeric(a["耗时（秒）"], errors="coerce")
    # 模型建议统一从保密答案里取（阶段B表不预填模型建议，防止阶段A提前看到；启封走 blind_reveal.py）
    df = (a[["盲测编号", "人工初判", "耗时秒"]]
          .merge(b[["盲测编号", "人工复判", "改判方向（如 达标→优质）", "备注/改判理由"]],
                 on="盲测编号", how="inner")
          .merge(key[["盲测编号", "领域", "真实档位", "模型预测", "模型最高概率"]], on="盲测编号", how="inner")
          .sort_values("盲测编号").reset_index(drop=True))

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

    ok_human = human == y_true
    ok_model = model == y_true
    ok_final = final == y_true
    follow_model = final == model

    def metrics(pred):
        return {
            "accuracy": round(float(accuracy_score(y_true, pred)), 4),
            "macro_f1": round(float(f1_score(y_true, pred, average="macro",
                                              labels=LABELS_LOW_TO_HIGH, zero_division=0)), 4),
        }

    cols = ["盲测编号", "领域", "真实档位", "人工初判", "模型预测", "人工复判"]
    followed_wrong = changed & follow_model & (~ok_final)
    blind_trust = ok_human & followed_wrong
    adopted_correct = changed & ok_final
    human_corrected = (~ok_model) & ok_final
    times = df["耗时秒"].dropna()
    rest = times.iloc[1:] if len(times) > 1 else times
    reason_blank = df["备注/改判理由"].astype("string").fillna("").str.strip() == ""
    changed_reason_blank = df[changed & reason_blank]["盲测编号"].tolist()

    lock_path = BLIND_DIR / "阶段A_锁定凭证.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else None
    if lock:
        cur = hashlib.sha256(a_path.read_bytes()).hexdigest()
        lock["sha256_matches_now"] = (cur == lock.get("sha256"))

    out = {
        "status": "ok",
        "n": int(len(df)),
        "phase_a_lock": lock,
        "human": {**metrics(human),
                  "avg_seconds": round(float(times.mean()), 1) if len(times) else None,
                  "median_seconds": round(float(times.median()), 1) if len(times) else None,
                  "avg_seconds_excl_first": round(float(rest.mean()), 1) if len(rest) else None,
                  "total_seconds": round(float(times.sum()), 1) if len(times) else None,
                  "time_note": "B01 耗时含开局准备/规则确认，均值对首条敏感，故同时报中位数与剔除首条的均值"},
        "model": metrics(model),
        "assisted": {**metrics(final),
                     "changed_count": int(changed.sum()),
                     "model_was_wrong_n": int((~ok_model).sum()),
                     "changed_followed_model": int((changed & follow_model).sum())},
        "change_details": [{
            "盲测编号": r["盲测编号"], "领域": r["领域"], "真实档位": r["真实档位"],
            "人工初判": r["人工初判"], "模型预测": r["模型预测"], "人工复判": r["人工复判"],
            "改判方向": r["改判方向（如 达标→优质）"],
            "是否跟模型": bool(r["人工复判"] == r["模型预测"]),
            "改对": bool(r["人工复判"] == r["真实档位"]),
            "理由": ("" if pd.isna(r["备注/改判理由"]) else str(r["备注/改判理由"])),
        } for _, r in df[changed].iterrows()],
        "changed_reason_blank": changed_reason_blank,
        "blind_trust_cases": _cases(df[blind_trust], cols),
        "followed_model_wrong_cases": _cases(df[followed_wrong], cols),
        "adopted_model_correct_cases": _cases(df[adopted_correct], cols),
        "human_corrected_model_cases": _cases(df[human_corrected], cols),
        "human_self_corrected_cases": _cases(df[(~ok_human) & ok_final], cols),
    }
    with open(BLIND_DIR / "盲测结果.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("=" * 60)
    print("20 条盲测结果汇总")
    print("=" * 60)
    print(f"纯人工   Acc={out['human']['accuracy']:.1%}  Macro-F1={out['human']['macro_f1']:.3f}  "
          f"平均耗时={out['human']['avg_seconds']} 秒（中位 {out['human']['median_seconds']} 秒，"
          f"剔除首条均值 {out['human']['avg_seconds_excl_first']} 秒）")
    print(f"模型单独 Acc={out['model']['accuracy']:.1%}  Macro-F1={out['model']['macro_f1']:.3f}")
    print(f"人机结合 Acc={out['assisted']['accuracy']:.1%}  Macro-F1={out['assisted']['macro_f1']:.3f}  "
          f"改判 {out['assisted']['changed_count']} 条（其中跟模型 {out['assisted']['changed_followed_model']} 条）")
    print(f"改判跟模型且错：{len(out['followed_model_wrong_cases'])} 条"
          f"（其中初判原本正确、被带偏 {len(out['blind_trust_cases'])} 条："
          f"{[c['盲测编号'] for c in out['blind_trust_cases']]}）")
    print(f"改判改对：{len(out['adopted_model_correct_cases'])} 条 "
          f"{[c['盲测编号'] for c in out['adopted_model_correct_cases']]}")
    print(f"人工纠偏模型（模型错、最终对）：{len(out['human_corrected_model_cases'])} 条 "
          f"{[c['盲测编号'] for c in out['human_corrected_model_cases']]}")
    if changed_reason_blank:
        print(f"注意：改判但未填理由 {len(changed_reason_blank)} 条：{changed_reason_blank}")
    print("已写", BLIND_DIR / "盲测结果.json")


if __name__ == "__main__":
    main()
