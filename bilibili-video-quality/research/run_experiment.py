# -*- coding: utf-8 -*-
"""一键复现：无泄漏发布前潜力初筛（三档）实验。

运行（在项目根目录）：
    python research/run_experiment.py

输出：
    research/data/analysis_table_desensitized.csv   脱敏分析表（特征 + 标签 + 切分）
    research/data/results.json                      全部核心指标（报告/PPT 读取）
    research/error_review/错例候选.csv               测试集误报/漏报候选（≥20 条，含置信度）
    research/blind_test/                             20 条盲测匿名样本与记录表（见 make_blind_test.py）
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research.common import (  # noqa: E402
    CATEGORIES, CUTOFF, LABELS_HIGH_TO_LOW, LABELS_LOW_TO_HIGH, OUT_DIR, REPORT_DIR, SEED,
    TEXT_STATS, build_analysis_frame, clean_title_text, context_feature_frame,
    desensitized_table, text_stat_frame,
)

warnings.filterwarnings("ignore")

DATA_OUT = OUT_DIR / "data"
BLIND_DIR = OUT_DIR / "blind_test"
ERROR_DIR = OUT_DIR / "error_review"
for d in (DATA_OUT, BLIND_DIR, ERROR_DIR, REPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

DENSE_COLS = None  # 运行时填入


# ---------------------------------------------------------------------------
# 模型构建
# ---------------------------------------------------------------------------
def make_context_model(name: str):
    if name == "逻辑回归":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=4000, C=1.0,
                                                    class_weight="balanced", random_state=SEED))])
    if name == "随机森林":
        return RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                      class_weight="balanced_subsample",
                                      random_state=SEED, n_jobs=-1)
    if name == "极端随机树":
        return ExtraTreesClassifier(n_estimators=400, min_samples_leaf=5,
                                    class_weight="balanced", random_state=SEED, n_jobs=-1)
    if name == "梯度提升树":
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06,
                                              max_leaf_nodes=15, min_samples_leaf=20,
                                              l2_regularization=1.0, random_state=SEED)
    raise ValueError(name)


def make_text_model(c_value: float):
    pre = ColumnTransformer([
        ("num", StandardScaler(), DENSE_COLS),
        ("txt", TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2,
                                max_features=12000, sublinear_tf=True), "title_clean"),
    ])
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=4000, C=c_value,
                                   class_weight="balanced", random_state=SEED)),
    ])


def cv_scores(model, X, y, groups, tag: str):
    t0 = time.time()
    scores = cross_val_score(model, X, y, cv=GroupKFold(n_splits=5),
                             groups=groups, scoring="f1_macro")
    accs = cross_val_score(model, X, y, cv=GroupKFold(n_splits=5),
                           groups=groups, scoring="accuracy")
    out = {"name": tag, "macro_f1_mean": float(scores.mean()),
           "macro_f1_std": float(scores.std(ddof=0)),
           "accuracy_mean": float(accs.mean()), "accuracy_std": float(accs.std(ddof=0)),
           "folds_macro_f1": [round(float(s), 4) for s in scores],
           "seconds": round(time.time() - t0, 1)}
    print(f"  [CV] {tag:<22s} Macro-F1 {scores.mean():.4f}±{scores.std(ddof=0):.4f} "
          f"Acc {accs.mean():.4f}±{accs.std(ddof=0):.4f} ({out['seconds']}s)")
    return out


def eval_split(y_true, y_pred, model_name: str) -> dict:
    labels = LABELS_LOW_TO_HIGH
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "model": model_name,
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "labels_low_to_high": labels,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            lab: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                  "f1": round(float(f[i]), 4), "support": int(s[i])}
            for i, lab in enumerate(labels)
        },
    }


# ---------------------------------------------------------------------------
# 阈值与代价
# ---------------------------------------------------------------------------
# 行=真实，列=预测，顺序 [待优化, 达标, 优质]
COST_MATRIX = np.array([
    [0, 1, 4],   # 真实待优化：误当达标代价1；误当优质代价4（推流资源浪费/误导选题）
    [1, 0, 2],   # 真实达标：误判相邻档代价1；误当优质代价2
    [5, 1, 0],   # 真实优质：漏成达标代价1；漏成待优化代价5（错过潜力选题/排期机会）
], dtype=float)


def expected_cost(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS_LOW_TO_HIGH)
    return float((cm * COST_MATRIX).sum()), cm


def tune_thresholds(proba, y, labels=LABELS_LOW_TO_HIGH):
    """在训练期 OOF 概率上调类别乘子（只动待优化/优质相对达标的阈值）。"""
    order = labels
    best = (float("inf"), 1.0, 1.0, 1.0)  # cost, w_low, w_mid, w_high
    for wl in np.arange(0.7, 1.45, 0.05):
        for wh in np.arange(0.7, 1.45, 0.05):
            w = np.array([wl, 1.0, wh])
            pred = [order[i] for i in np.argmax(proba * w, axis=1)]
            cost, _ = expected_cost(y, pred)
            if cost < best[0] - 1e-9:
                best = (cost, float(wl), 1.0, float(wh))
    return {"weights": [best[1], best[2], best[3]], "oof_cost": round(best[0], 2)}


def apply_weights(proba, weights, labels=LABELS_LOW_TO_HIGH):
    w = np.array(weights, dtype=float)
    return [labels[i] for i in np.argmax(proba * w, axis=1)]


# ---------------------------------------------------------------------------
# 分组误差审计
# ---------------------------------------------------------------------------
def audit_group(te, pred, label_col="label"):
    y = te[label_col].astype(str).to_numpy()
    p = np.asarray(pred)
    out = {"n": int(len(te)), "actual_high": int((y == "优质").sum()),
           "pred_high": int((p == "优质").sum()),
           "high_miss_rate": round(float(((y == "优质") & (p != "优质")).sum()
                                         / max((y == "优质").sum(), 1)), 4),
           "high_false_discovery": round(float(((p == "优质") & (y != "优质")).sum()
                                               / max((p == "优质").sum(), 1)), 4),
           "low_miss_rate": round(float(((y == "待优化") & (p != "待优化")).sum()
                                        / max((y == "待优化").sum(), 1)), 4),
           "macro_f1": round(float(f1_score(y, p, average="macro", labels=LABELS_LOW_TO_HIGH)), 4)}
    return out


def group_audit(te: pd.DataFrame, pred):
    df = te.copy()
    df["_pred"] = np.asarray(pred)
    df["_dur_bin"] = pd.cut(df["duration_sec"], [-1, 60, 300, 1200, np.inf],
                            labels=["≤1分钟", "1–5分钟", "5–20分钟", ">20分钟"])
    df["_hist_bin"] = pd.cut(df["auth_n_prior"], [-1, 0, 2, np.inf],
                             labels=["0条历史(冷启动)", "1–2条历史", "≥3条历史"])
    df["_style"] = np.where((df["title_question"] + df["title_exclaim"]) > 0,
                            "疑问/感叹式标题", "陈述式标题")
    dims = {
        "账号历史来源": "baseline_type",
        "账号历史条数": "_hist_bin",
        "视频时长": "_dur_bin",
        "标题表达风格": "_style",
    }
    out = {}
    for dim, col in dims.items():
        rows = []
        for val, g in df.groupby(col, observed=True):
            row = audit_group(g, g["_pred"])
            row["group"] = str(val)
            rows.append(row)
        out[dim] = rows
    return out


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    global DENSE_COLS
    print("=" * 78)
    print("无泄漏发布前潜力初筛 · 一键复现")
    print("=" * 78)
    raw = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "bilibili_videos.csv")
    df, meta = build_analysis_frame(raw)
    print(f"样本：原始 {meta['n_raw']} → 满7天观察窗 {meta['n_mature']} → 有历史基准 {meta['n_after_baseline']}")
    print(f"时间切分：训练(<{CUTOFF.date()}) {meta['n_train']} 条 / 锁死测试(>={CUTOFF.date()}) {meta['n_test']} 条")
    print(f"标签阈值（训练期 ratio 30%/70%）：q30={meta['q30']:.4f}  q70={meta['q70']:.4f}")
    print(f"训练期分布：{meta['train_label_dist']}；测试期分布：{meta['test_label_dist']}")
    print(f"基准来源：{meta['baseline_type_dist']}")

    # 脱敏分析表
    clean = desensitized_table(df)
    clean.to_csv(DATA_OUT / "analysis_table_desensitized.csv", index=False, encoding="utf-8-sig")
    print(f"已写 {DATA_OUT / 'analysis_table_desensitized.csv'}  shape={clean.shape}")

    df["title_clean"] = clean_title_text(df["title"])
    ctx = context_feature_frame(df)
    stats = text_stat_frame(df)
    dense = pd.concat([ctx, stats], axis=1)
    DENSE_COLS = list(dense.columns)

    train = df[df["split"] == "train"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    y_tr = train["label"].astype(str).to_numpy()
    y_te = test["label"].astype(str).to_numpy()
    groups_tr = train["author_pseudo"].to_numpy()

    # ---------------- Tier 1 最笨基线：多数类 ----------------
    majority = pd.Series(y_tr).mode().iloc[0]
    pred_major = [majority] * len(test)
    tier1 = eval_split(y_te, pred_major, f"多数类基线（恒判“{majority}”）")
    print(f"\n[Tier1] {tier1['model']}  test Acc={tier1['accuracy']} Macro-F1={tier1['macro_f1']}")

    # ---------------- Tier 2 仅上下文 ----------------
    print("\n[Tier2] 仅上下文基线（领域/时长/时段/形态/账号历史）")
    Xctx_tr, Xctx_te = ctx[df["split"] == "train"].reset_index(drop=True), \
        ctx[df["split"] == "test"].reset_index(drop=True)
    ctx_cv = []
    for name in ["逻辑回归", "随机森林", "极端随机树", "梯度提升树"]:
        ctx_cv.append(cv_scores(make_context_model(name), Xctx_tr, y_tr, groups_tr, f"仅上下文·{name}"))
    best_ctx_info = max(ctx_cv, key=lambda d: (d["macro_f1_mean"], -ctx_cv.index(d)))
    best_ctx_name = best_ctx_info["name"].split("·")[-1]
    best_ctx_model = make_context_model(best_ctx_name).fit(Xctx_tr, y_tr)
    pred_ctx = best_ctx_model.predict(Xctx_te)
    tier2 = eval_split(y_te, pred_ctx, f"仅上下文·{best_ctx_name}")
    print(f"[Tier2] 选中 {best_ctx_name}  test Acc={tier2['accuracy']} Macro-F1={tier2['macro_f1']}")

    # ---------------- Tier 3 上下文 + 标题文本 ----------------
    print("\n[Tier3] 上下文 + 标题文本（字符 TF-IDF + 标题统计）")
    cols_df_tr = pd.concat([dense[df["split"] == "train"].reset_index(drop=True),
                            train[["title_clean"]]], axis=1)
    cols_df_te = pd.concat([dense[df["split"] == "test"].reset_index(drop=True),
                            test[["title_clean"]]], axis=1)
    text_cv = []
    for cval in [0.1, 0.3, 0.5, 1.0]:
        text_cv.append(cv_scores(make_text_model(cval), cols_df_tr, y_tr, groups_tr,
                                 f"上下文+文本·LR(C={cval})"))
    best_text_info = max(text_cv, key=lambda d: d["macro_f1_mean"])
    best_c = float(best_text_info["name"].split("C=")[-1].rstrip(")"))
    text_model = make_text_model(best_c).fit(cols_df_tr, y_tr)
    pred_text = text_model.predict(cols_df_te)
    tier3 = eval_split(y_te, pred_text, f"上下文+标题文本·逻辑回归(C={best_c})")
    print(f"[Tier3] 选中 C={best_c}  test Acc={tier3['accuracy']} Macro-F1={tier3['macro_f1']}")

    # ---------------- 阈值/代价（只在训练期 OOF 上选） ----------------
    print("\n[阈值] 在训练期 GroupKFold OOF 概率上按岗位误判代价选阈值")
    oof_proba = cross_val_predict(make_text_model(best_c), cols_df_tr, y_tr,
                                  cv=GroupKFold(n_splits=5), groups=groups_tr,
                                  method="predict_proba")
    oof_labels = list(text_model.classes_)
    probs_te = text_model.predict_proba(cols_df_te)
    proba_order = list(text_model.classes_)
    # 对齐到 [待优化, 达标, 优质]
    oof_proba = oof_proba[:, [oof_labels.index(l) for l in LABELS_LOW_TO_HIGH]]
    probs_te = probs_te[:, [proba_order.index(l) for l in LABELS_LOW_TO_HIGH]]
    # OOF 默认阈值代价
    oof_default_pred = [LABELS_LOW_TO_HIGH[i] for i in np.argmax(oof_proba, axis=1)]
    oof_cost_default, _ = expected_cost(y_tr, oof_default_pred)
    tuned = tune_thresholds(oof_proba, y_tr)
    pred_text_tuned = apply_weights(probs_te, tuned["weights"])
    tier3_tuned = eval_split(y_te, pred_text_tuned, "上下文+标题文本·代价阈值")
    cost_te_default, _ = expected_cost(y_te, pred_text)
    cost_te_tuned, _ = expected_cost(y_te, pred_text_tuned)
    print(f"  OOF 默认代价={oof_cost_default:.0f} → 调阈值后={tuned['oof_cost']:.0f}；weights={tuned['weights']}")
    print(f"  测试集代价：默认 {cost_te_default:.0f} → 调阈值 {cost_te_tuned:.0f}")
    # 低置信转人工：max prob < 0.45
    maxp = probs_te.max(axis=1)
    conf_mask = maxp >= 0.45
    abstain = {
        "threshold": 0.45,
        "coverage": round(float(conf_mask.mean()), 4),
        "n_auto": int(conf_mask.sum()), "n_refer_human": int((~conf_mask).sum()),
        "auto_accuracy": round(float(accuracy_score(
            np.array(y_te)[conf_mask], np.array(pred_text)[conf_mask])), 4) if conf_mask.any() else None,
        "auto_macro_f1": round(float(f1_score(
            np.array(y_te)[conf_mask], np.array(pred_text)[conf_mask],
            average="macro", labels=LABELS_LOW_TO_HIGH)), 4) if conf_mask.any() else None,
    }
    print(f"  低置信转人工：覆盖率 {abstain['coverage']:.1%}，自动区准确率 {abstain['auto_accuracy']}")

    # ---------------- 可解释性：最终模型系数（稀疏特征名） ----------------
    vec = text_model.named_steps["pre"].named_transformers_["txt"]
    feat_names = list(DENSE_COLS) + [f"字词:{t}" for t in vec.get_feature_names_out()]
    coef = text_model.named_steps["clf"].coef_
    top_features = {}
    for i, lab in enumerate(text_model.named_steps["clf"].classes_):
        order = np.argsort(coef[i])
        top_features[lab] = {
            "positive": [(feat_names[j], round(float(coef[i][j]), 3)) for j in order[-10:][::-1]],
            "negative": [(feat_names[j], round(float(coef[i][j]), 3)) for j in order[:10]],
        }

    # ---------------- 分组审计 ----------------
    audit = group_audit(test, pred_text)
    print("\n[分组审计]")
    for dim, rows in audit.items():
        print(f"  {dim}:")
        for r in rows:
            print(f"    {r['group']:<14s} n={r['n']:<4d} 优质漏报={r['high_miss_rate']:.2f} "
                  f"优质误报(FDR)={r['high_false_discovery']:.2f} 待优化漏报={r['low_miss_rate']:.2f} "
                  f"MacroF1={r['macro_f1']:.3f}")

    # ---------------- 错例候选 ----------------
    te_err = test.copy()
    te_err["pred_label"] = pred_text
    te_err["p_max"] = maxp.round(4)
    for i, lab in enumerate(LABELS_LOW_TO_HIGH):
        te_err[f"p_{lab}"] = probs_te[:, i].round(4)
    te_err["error_type"] = ""
    mis = te_err[te_err["label"] != te_err["pred_label"]].copy()
    mis["error_type"] = np.where(mis["pred_label"] == "优质", "误报(判高)",
                                 np.where(mis["label"] == "优质", "漏报(优质被判低)", "相邻档错判"))
    te_err["error_type"] = np.where(te_err["label"] != te_err["pred_label"],
                                    np.where(te_err["pred_label"] == "优质", "误报(判高)",
                                             np.where(te_err["label"] == "优质", "漏报(优质被判低)",
                                                      "相邻档错判")), "正确")
    mis = mis.sort_values("p_max", ascending=False)
    # 至少各取 10 条误报/漏报
    fp = mis[mis["error_type"] == "误报(判高)"].head(12)
    fn = mis[mis["error_type"] == "漏报(优质被判低)"].head(12)
    other = mis[~mis.index.isin(list(fp.index) + list(fn.index))].head(6)
    picked = pd.concat([fp, fn, other]).drop_duplicates()
    cols_out = ["sample_id", "category", "title", "form", "duration_sec", "publish_time_dummy"]
    te_err["publish_time"] = pd.to_datetime(te_err["pub"]).dt.strftime("%Y-%m-%d %H:%M")
    cols_out = ["sample_id", "category", "title", "form", "duration_sec", "publish_time",
                "auth_n_prior", "baseline_type", "prior_med_efficiency" if False else "auth_med_E",
                "label", "pred_label", "error_type", "p_max", "p_待优化", "p_达标", "p_优质"]
    picked[cols_out].to_csv(ERROR_DIR / "错例候选.csv", index=False, encoding="utf-8-sig")
    te_err[cols_out].to_csv(ERROR_DIR / "测试集全部预测明细.csv", index=False, encoding="utf-8-sig")

    # ---------------- 保存结果 ----------------
    results = {
        "meta": meta,
        "split": {
            "cutoff": str(CUTOFF),
            "train_n": int(len(train)), "test_n": int(len(test)),
            "train_label_dist": train["label"].value_counts().to_dict(),
            "test_label_dist": test["label"].value_counts().to_dict(),
        },
        "tier1": tier1,
        "tier2": {"metrics": tier2, "cv": ctx_cv, "selected": best_ctx_name},
        "tier3": {"metrics": tier3, "cv": text_cv, "selected_C": best_c,
                  "threshold": {"oof_cost_default": round(oof_cost_default, 2),
                                "oof_cost_tuned": tuned["oof_cost"],
                                "weights_low_mid_high": tuned["weights"],
                                "test_cost_default": round(cost_te_default, 2),
                                "test_cost_tuned": round(cost_te_tuned, 2),
                                "tuned_metrics": tier3_tuned}},
        "abstain": abstain,
        "group_audit": audit,
        "top_features": top_features,
        "feature_dims": {"context_dims": int(ctx.shape[1]),
                         "dense_with_stats": int(dense.shape[1]),
                         "tfidf_max_features": 12000},
        "error_counts": {
            "n_test": int(len(test)),
            "n_wrong": int(len(mis)),
            "by_type": mis["error_type"].value_counts().to_dict(),
        },
    }
    with open(DATA_OUT / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n已保存 {DATA_OUT / 'results.json'}")
    print(f"已导出错例候选 {ERROR_DIR / '错例候选.csv'}（{len(picked)} 条）")
    return results


if __name__ == "__main__":
    main()
