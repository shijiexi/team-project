# -*- coding: utf-8 -*-
"""一键自测：在「锁定干净测试集」上重训模型并报分（老师意见③的第二半）。

流程（在项目根目录运行）：
    python research/evaluate_testset.py

  1. 校验锁定清单里的 SHA256（文件被动过就拒绝出分）；
  2. 用训练期（< 2026-11-01）数据重训最终模型（与 run_experiment.py 的 Tier3 同配置）；
  3. 只在锁定的 800 条上打分，同时报告全量测试集 3,509 条的分数做对照；
  4. 写出 自测结果.json、自测报告.md、错例_锁定测试集.csv。

注意：本脚本不调参、不选特征、不换阈值，阈值只用训练期结果（results.json 里已固定）。
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from research.common import (CATEGORIES, LABELS_LOW_TO_HIGH, build_analysis_frame,  # noqa: E402
                             clean_title_text, context_feature_frame, text_stat_frame)
import research.run_experiment as rx  # noqa: E402

LOCK_DIR = Path(__file__).resolve().parent / "clean_testset"
OUT_JSON = LOCK_DIR / "自测结果.json"
OUT_MD = LOCK_DIR / "自测报告.md"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def score_block(y_true, y_pred) -> dict:
    labels = LABELS_LOW_TO_HIGH
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", labels=labels)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", labels=labels)), 4),
        "per_class": {lab: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                            "f1": round(float(f[i]), 4), "support": int(s[i])}
                      for i, lab in enumerate(labels)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def main():
    manifest = json.load(open(LOCK_DIR / "锁定清单.json", encoding="utf-8"))
    p_int = LOCK_DIR / "内部_锁定测试集_800.csv"
    actual_hash = sha256_file(p_int)
    expect_hash = manifest["sha256"][p_int.name]
    print(f"[校验] 内部锁定集 SHA256 {'一致' if actual_hash == expect_hash else '不一致！'}")
    if actual_hash != expect_hash:
        raise SystemExit("锁定测试集被改动过，拒绝出分。请重新运行 make_clean_testset.py 并说明原因。")

    lock = pd.read_csv(p_int, encoding="utf-8-sig")
    raw = pd.read_csv(ROOT / "data" / "bilibili_videos.csv")
    df, meta = build_analysis_frame(raw)
    df["title_clean"] = clean_title_text(df["title"])
    ctx = context_feature_frame(df)
    dense = pd.concat([ctx, text_stat_frame(df)], axis=1)
    rx.DENSE_COLS = list(dense.columns)

    results = json.load(open(Path(__file__).resolve().parent / "data" / "results.json", encoding="utf-8"))
    best_c = float(results["tier3"]["selected_C"])  # 训练期 CV 已选定，这里直接沿用

    train_mask = df["split"] == "train"
    test_mask = df["split"] == "test"
    X_tr = pd.concat([dense[train_mask].reset_index(drop=True),
                      df.loc[train_mask, ["title_clean"]].reset_index(drop=True)], axis=1)
    y_tr = df.loc[train_mask, "label"].astype(str).to_numpy()
    model = rx.make_text_model(best_c).fit(X_tr, y_tr)

    # 全量测试集
    te = df[test_mask].reset_index(drop=True)
    X_te = pd.concat([dense[test_mask].reset_index(drop=True), te[["title_clean"]]], axis=1)
    y_te = te["label"].astype(str).to_numpy()
    probs_all = model.predict_proba(X_te)
    order = list(model.classes_)
    probs_all = probs_all[:, [order.index(l) for l in LABELS_LOW_TO_HIGH]]
    pred_all = np.array(LABELS_LOW_TO_HIGH)[np.argmax(probs_all, axis=1)]
    full = score_block(y_te, pred_all)

    # 锁定 800 条
    te["_bvid"] = te["bvid"].astype(str)
    lock["_bvid"] = lock["bvid"].astype(str)
    idx = te.reset_index().set_index("_bvid")["index"]
    assert lock["_bvid"].isin(idx.index).all(), "锁定集里有测试集找不到的 bvid"
    rows = idx.loc[lock["_bvid"]].to_numpy()
    y_lock = te.loc[rows, "label"].astype(str).to_numpy()
    p_lock = pred_all[rows]
    prob_lock = probs_all[rows]
    lock_score = score_block(y_lock, p_lock)

    # 多数类基线（训练期）
    majority = pd.Series(y_tr).mode().iloc[0]
    base_lock = score_block(y_lock, np.array([majority] * len(y_lock)))

    # 低置信转人工（阈值 0.45 与全量实验一致）
    maxp = prob_lock.max(axis=1)
    conf = maxp >= 0.45
    abstain = {
        "threshold": 0.45,
        "coverage": round(float(conf.mean()), 4),
        "n_auto": int(conf.sum()), "n_refer_human": int((~conf).sum()),
        "auto_accuracy": round(float(accuracy_score(y_lock[conf], p_lock[conf])), 4) if conf.any() else None,
        "auto_macro_f1": round(float(f1_score(y_lock[conf], p_lock[conf], average="macro",
                                              labels=LABELS_LOW_TO_HIGH)), 4) if conf.any() else None,
    }

    # 分组：领域 × 档位
    one = lock.copy()
    one["pred"] = p_lock
    one["p_max"] = maxp.round(4)
    for i, lab in enumerate(LABELS_LOW_TO_HIGH):
        one[f"p_{lab}"] = prob_lock[:, i].round(4)
    one["是否正确"] = np.where(one["真实档位"] == one["pred"], "正确", "错误")
    by_domain = {}
    for cat in CATEGORIES:
        g = one[one["领域"] == cat]
        by_domain[cat] = {
            "n": int(len(g)),
            "accuracy": round(float(accuracy_score(g["真实档位"], g["pred"])), 4),
            "macro_f1": round(float(f1_score(g["真实档位"], g["pred"], average="macro",
                                             labels=LABELS_LOW_TO_HIGH)), 4),
            "tier_recall": {lab: round(float((g.loc[g["真实档位"] == lab, "pred"] == lab).mean()), 4)
                            if (g["真实档位"] == lab).any() else None for lab in LABELS_LOW_TO_HIGH},
        }
    by_tier = {}
    for lab in LABELS_LOW_TO_HIGH:
        g = one[one["真实档位"] == lab]
        by_tier[lab] = {"n": int(len(g)),
                        "recall": round(float((g["pred"] == lab).mean()), 4),
                        "pred_as_优质": round(float((g["pred"] == "优质").mean()), 4),
                        "pred_as_达标": round(float((g["pred"] == "达标").mean()), 4),
                        "pred_as_待优化": round(float((g["pred"] == "待优化").mean()), 4)}

    out = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": f"上下文+标题文本·逻辑回归(C={best_c})，训练期 {int(train_mask.sum())} 条重训，未在测试集上调参",
        "lock_sha256": actual_hash,
        "lock": lock_score,
        "majority_baseline_on_lock": base_lock,
        "full_test_3509": full,
        "full_test_accuracy_from_results_json": results["tier3"]["metrics"]["accuracy"],
        "abstain_on_lock": abstain,
        "by_domain": by_domain,
        "by_tier": by_tier,
        "vs_majority_pp": round((lock_score["accuracy"] - base_lock["accuracy"]) * 100, 2),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # 错例
    one[["题号", "领域", "标题", "真实档位", "pred", "是否正确", "p_max", "p_待优化", "p_达标", "p_优质",
         "相对倍率", "基准来源", "账号此前作品数"]].rename(columns={"pred": "预测档位"}).to_csv(
        LOCK_DIR / "错例_锁定测试集.csv", index=False, encoding="utf-8-sig")

    # 人话报告
    def pct(x):
        return f"{x * 100:.2f}%"

    lines = [
        "# 锁定干净测试集 · 自测报告",
        "",
        f"- 自测时间：{out['evaluated_at']}",
        f"- 模型：{out['model']}",
        f"- 锁定测试集：{len(lock)} 条（8 领域 × 100，详见 `锁定测试集_说明.md`）",
        f"- SHA256：`{actual_hash}`",
        "",
        "## 一、分数",
        "",
        "| 口径 | 条数 | 准确率 | Macro-F1 | Weighted-F1 |",
        "|---|---:|---:|---:|---:|",
        f"| 锁定干净测试集 | {lock_score['n']} | **{pct(lock_score['accuracy'])}** | **{lock_score['macro_f1']:.4f}** | {lock_score['weighted_f1']:.4f} |",
        f"| 同一模型 · 全量测试集（未清洗） | {full['n']} | {pct(full['accuracy'])} | {full['macro_f1']:.4f} | {full['weighted_f1']:.4f} |",
        f"| 多数类基线（恒判{majority}）· 锁定集 | {base_lock['n']} | {pct(base_lock['accuracy'])} | {base_lock['macro_f1']:.4f} | {base_lock['weighted_f1']:.4f} |",
        "",
        f"锁定集上比多数类基线高 **{out['vs_majority_pp']:+.2f} 个百分点**。",
        "",
        "## 二、分档表现（锁定集）",
        "",
        "| 真实档位 | 条数 | 精确率 | 召回率 | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for lab in LABELS_LOW_TO_HIGH[::-1]:
        c = lock_score["per_class"][lab]
        lines.append(f"| {lab} | {c['support']} | {c['precision']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} |")
    lines += ["", "混淆矩阵（行=真实，列=预测，顺序：待优化 / 达标 / 优质）：", "", "```"]
    for lab, row in zip(LABELS_LOW_TO_HIGH, lock_score["confusion_matrix"]):
        lines.append(f"{lab}: {row}")
    lines += ["```", "", "## 三、分领域（锁定集）", "",
              "| 领域 | 条数 | 准确率 | Macro-F1 | 优质召回 | 达标召回 | 待优化召回 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for cat in CATEGORIES:
        d = by_domain[cat]; tr = d["tier_recall"]
        lines.append(f"| {cat} | {d['n']} | {pct(d['accuracy'])} | {d['macro_f1']:.4f} | "
                     f"{pct(tr['优质']) if tr['优质'] is not None else '-'} | "
                     f"{pct(tr['达标']) if tr['达标'] is not None else '-'} | "
                     f"{pct(tr['待优化']) if tr['待优化'] is not None else '-'} |")
    lines += ["", "## 四、低置信转人工（阈值 0.45，沿用全量实验）", "",
              f"- 自动判定覆盖率 {pct(abstain['coverage'])}（{abstain['n_auto']} 条），转人工 {abstain['n_refer_human']} 条",
              f"- 自动区准确率 {pct(abstain['auto_accuracy']) if abstain['auto_accuracy'] is not None else '-'}，"
              f"Macro-F1 {abstain['auto_macro_f1']}",
              "", "## 五、怎么理解这个分数", "",
              "- 锁定集是在**看分数之前**按固定规则抽的干净子集：排除了跨领域分区、重复标题、低基准、低播放、",
              "  标签贴着档位阈值的样本，所以分数比全量测试集高是预期内的，**不能拿来当全量泛化成绩**；",
              "  对老师汇报时两个数一起给：干净集看模型上限，全量集看真实可用水平。",
              "- 标签是「相对账号自己历史基准的互动率倍率」，不是播放量绝对值，天然含噪声；",
              "  发布前特征对互动率的解释力有限，所以不要期待 85 分，模型的价值在「比多数类基线高」+「低置信转人工」。",
              "- 若要复核：`python research/make_clean_testset.py` 重抽应得到同一批 800 条（种子固定），",
              "  `python research/evaluate_testset.py` 应复现本报告全部数字。",
              ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n锁定集 {lock_score['n']} 条：Acc {lock_score['accuracy']:.4f}  Macro-F1 {lock_score['macro_f1']:.4f}")
    print(f"全量测试集 {full['n']} 条：Acc {full['accuracy']:.4f}  Macro-F1 {full['macro_f1']:.4f}")
    print(f"多数类基线（锁定集）：Acc {base_lock['accuracy']:.4f}")
    print(f"已写 {OUT_MD}")


if __name__ == "__main__":
    main()
