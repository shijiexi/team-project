# -*- coding: utf-8 -*-
"""训练「B站视频内容质量」三分类器（优质 / 达标 / 待优化）。

流程：
  1. 读取 data/bilibili_videos.csv（3,200 条真实 B 站视频，8 领域 × 400）
  2. 清洗 + 构造 16 维特征（规模 2 + 效率 6 + 领域 8）+ 按互动质量指数打三档标签
  3. 分层 80 / 20 留出；在训练集上用 5 折交叉验证比较 4 个候选模型并选最优
  4. 在留出集上评估（准确率 / Macro-F1 / 混淆矩阵 / 每类指标）
  5. 置换重要性（置换特征后 Macro-F1 的下降幅度）
  6. 通用模型（去掉领域 one-hot，8 维）做跨领域 GroupKFold 验证
  7. 用全部 3,200 条重训两个模型并保存 artifacts/quality_model.joblib

运行：python train.py
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    GroupKFold,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from features import add_domain_indicators, build_feature_frame, prepare_training_frame

warnings.filterwarnings("ignore", message="Unknown solver options.*")
warnings.filterwarnings("ignore", category=FutureWarning)

SEED = C.RANDOM_STATE


def build_candidate(name: str):
    """按名字返回一个全新的候选模型（每次调用都是独立实例，便于重训）。"""
    if name == "逻辑回归":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, C=0.5, random_state=SEED),
        )
    if name == "随机森林":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED
        )
    if name == "极端随机树":
        return ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED
        )
    if name == "梯度提升树":
        return HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.06,
            max_leaf_nodes=15,
            min_samples_leaf=25,
            l2_regularization=2.0,
            random_state=SEED,
        )
    raise ValueError(f"未知候选模型：{name}")


CANDIDATE_NAMES = ["逻辑回归", "随机森林", "极端随机树", "梯度提升树"]


def select_model(X_tr: pd.DataFrame, y_tr: pd.Series, tag: str):
    """5 折交叉验证比较候选模型，返回 (最优模型名, 已拟合的最优模型, 对比表, 最优CV指标)。"""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows: list[dict] = []
    best_name, best_f1, best_metrics = "", -1.0, None
    for name in CANDIDATE_NAMES:
        t0 = time.time()
        est = build_candidate(name)
        pred = cross_val_predict(est, X_tr, y_tr, cv=skf, n_jobs=1)
        acc = float(accuracy_score(y_tr, pred))
        mf1 = float(f1_score(y_tr, pred, average="macro"))
        secs = round(time.time() - t0, 1)
        rows.append({"name": name, "accuracy": round(acc, 4), "macro_f1": round(mf1, 4), "seconds": secs})
        print(f"  [{tag}] {name:<6s} 5折CV  Acc={acc:.4f}  Macro-F1={mf1:.4f}  ({secs}s)")
        if mf1 > best_f1:
            best_name, best_f1, best_metrics = name, mf1, (acc, mf1)
    fitted = build_candidate(best_name).fit(X_tr, y_tr)
    return best_name, fitted, rows, {"accuracy": round(best_metrics[0], 4), "macro_f1": round(best_metrics[1], 4)}


def evaluate_holdout(model, X_te: pd.DataFrame, y_te: pd.Series) -> dict:
    """留出集评估：准确率、Macro-F1、加权 F1、LogLoss、混淆矩阵、每类指标。"""
    pred = model.predict(X_te)
    labels = list(C.LABELS)
    acc = float(accuracy_score(y_te, pred))
    mf1 = float(f1_score(y_te, pred, average="macro"))
    wf1 = float(f1_score(y_te, pred, average="weighted"))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_te, pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_te, pred, labels=labels)
    out = {
        "accuracy": round(acc, 4),
        "macro_f1": round(mf1, 4),
        "weighted_f1": round(wf1, 4),
        "confusion": cm.astype(int).tolist(),
        "labels": labels,
        "per_class": [
            {
                "label": lab,
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
            }
            for i, lab in enumerate(labels)
        ],
    }
    try:
        proba = model.predict_proba(X_te)
        out["log_loss"] = round(float(log_loss(y_te, proba, labels=list(model.classes_))), 4)
    except Exception:
        out["log_loss"] = None
    return out


def importance_rows(model, X_te: pd.DataFrame, y_te: pd.Series) -> list[dict]:
    """置换重要性：打乱某一列后 Macro-F1 平均下降多少。"""
    result = permutation_importance(
        model, X_te, y_te, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=1
    )
    rows = []
    for i, col in enumerate(X_te.columns):
        rows.append({
            "feature": col,
            "name": C.FEATURE_NAMES_ZH.get(col, col),
            "importance": round(float(result.importances_mean[i]), 5),
            "std": round(float(result.importances_std[i]), 5),
        })
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows


def run_group_cv(model_name: str, X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> dict:
    """跨领域验证：按领域分组，每次留出 2 个没见过的领域。"""
    gkf = GroupKFold(n_splits=4)
    est = build_candidate(model_name)
    pred = cross_val_predict(est, X, y, cv=gkf, groups=groups, n_jobs=1)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "folds": 4,
        "note": "GroupKFold(4)，按领域分组；每折留出 2 个训练时完全没见过的领域",
    }


def main() -> None:
    t_start = time.time()
    print("=" * 68)
    print("  B站视频内容质量三分类器 · 训练与评估（优质 / 达标 / 待优化）")
    print("=" * 68)

    raw = pd.read_csv(C.RAW_CSV)
    df, q30, q70 = prepare_training_frame(raw)
    df = add_domain_indicators(df)
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    C.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.PROCESSED_CSV, index=False, encoding="utf-8-sig")

    y = df["quality_label"].astype(str)
    full_X = build_feature_frame(df, C.FULL_FEATURES)
    generic_X = build_feature_frame(df, C.GENERIC_FEATURES)

    class_counts = {lab: int((y == lab).sum()) for lab in C.LABEL_ORDER}
    print(f"样本：{len(df)} 条 | 质量分位阈值：q30={q30:.2f}  q70={q70:.2f}")
    print("档位分布：" + " / ".join(f"{lab} {class_counts[lab]}" for lab in C.LABEL_ORDER))
    for cat in C.CATEGORIES:
        sub = y[df["category"] == cat]
        detail = " / ".join(f"{lab}{int((sub == lab).sum())}" for lab in C.LABEL_ORDER)
        print(f"  {cat:<5s} {detail}")

    # ------------------------------------------------------------ 数据切分
    idx_train, idx_test = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=SEED, stratify=y
    )
    y_tr, y_te = y.iloc[idx_train], y.iloc[idx_test]
    Xf_tr, Xf_te = full_X.iloc[idx_train], full_X.iloc[idx_test]
    Xg_tr, Xg_te = generic_X.iloc[idx_train], generic_X.iloc[idx_test]
    print(f"\n分层留出：训练 {len(idx_train)} 条 / 留出 {len(idx_test)} 条")

    # ------------------------------------------------------------ 领域模型
    print("\n[1/4] 领域模型（16 维：互动规模 2 + 互动效率 6 + 领域 8）")
    full_name, full_model, full_cv_table, full_cv = select_model(Xf_tr, y_tr, "领域")
    full_holdout = evaluate_holdout(full_model, Xf_te, y_te)
    print(
        f"  → 入选「{full_name}」 | 留出集 Acc={full_holdout['accuracy']:.4f} "
        f"Macro-F1={full_holdout['macro_f1']:.4f}"
    )
    full_imp = importance_rows(full_model, Xf_te, y_te)
    print("  重要性 Top 6：" + "，".join(f"{r['name']} {r['importance']:.3f}" for r in full_imp[:6]))

    # ------------------------------------------------------------ 通用模型
    print("\n[2/4] 通用模型（8 维：去掉领域 one-hot，用于未知领域/关键词）")
    gen_name, gen_model, gen_cv_table, gen_cv = select_model(Xg_tr, y_tr, "通用")
    gen_holdout = evaluate_holdout(gen_model, Xg_te, y_te)
    print(
        f"  → 入选「{gen_name}」 | 留出集 Acc={gen_holdout['accuracy']:.4f} "
        f"Macro-F1={gen_holdout['macro_f1']:.4f}"
    )
    gen_imp = importance_rows(gen_model, Xg_te, y_te)
    print("  重要性 Top 6：" + "，".join(f"{r['name']} {r['importance']:.3f}" for r in gen_imp[:6]))

    # ------------------------------------------------------------ 跨领域验证
    print("\n[3/4] 通用模型跨领域验证（GroupKFold 4 折，按领域分组）")
    group_cv = run_group_cv(gen_name, generic_X, y, df["category"])
    print(f"  跨领域 Acc={group_cv['accuracy']:.4f}  Macro-F1={group_cv['macro_f1']:.4f}")

    # ------------------------------------------------------------ 全量重训
    print("\n[4/4] 用全部样本重训最终模型并保存")
    final_full = build_candidate(full_name).fit(full_X, y)
    final_generic = build_candidate(gen_name).fit(generic_X, y)

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    thresholds = {"q30": round(float(q30), 2), "q70": round(float(q70), 2)}
    artifact = {
        "model": final_full,
        "generic_model": final_generic,
        "full_features": list(C.FULL_FEATURES),
        "generic_features": list(C.GENERIC_FEATURES),
        "labels": list(C.LABEL_ORDER),
        "display_labels": list(C.LABELS),
        "categories": list(C.CATEGORIES),
        "weights": dict(C.WEIGHTS),
        "thresholds": thresholds,
        "model_name": full_name,
        "generic_model_name": gen_name,
        "trained_at": now,
        "data_size": int(len(df)),
    }
    joblib.dump(artifact, C.MODEL_PATH)

    by_category = {}
    for cat in C.CATEGORIES:
        sub = df[df["category"] == cat]
        plays = sub["play_count"]
        by_category[cat] = {
            "total": int(len(sub)),
            "counts": {lab: int((sub["quality_label"] == lab).sum()) for lab in C.LABEL_ORDER},
            "play_max": int(plays.max()),
            "play_median": int(plays.median()),
        }

    tiers = [
        {"label": "优质", "desc": f"质量指数 ≥ {q70:.2f}（同类前 30%）", "short": f"≥ {q70:.2f}"},
        {"label": "达标", "desc": f"{q30:.2f} ≤ 质量指数 < {q70:.2f}（中间 40%）", "short": f"{q30:.2f} ~ {q70:.2f}"},
        {"label": "待优化", "desc": f"质量指数 < {q30:.2f}（同类后 30%）", "short": f"< {q30:.2f}"},
    ]
    metrics = {
        "task": "B站视频内容质量三档诊断（优质 / 达标 / 待优化）",
        "generated_at": now,
        "labels": list(C.LABELS),
        "label_order": list(C.LABEL_ORDER),
        "tiers": tiers,
        "weights": [
            {"key": key, "name": C.RATE_NAMES[key], "weight": weight}
            for key, weight in C.WEIGHTS.items()
        ],
        "thresholds": thresholds,
        "dataset": {
            "total": int(len(df)),
            "train": int(len(idx_train)),
            "test": int(len(idx_test)),
            "class_counts": class_counts,
            "class_shares": {lab: round(class_counts[lab] / len(df), 4) for lab in C.LABEL_ORDER},
            "by_category": by_category,
        },
        "full": {
            "title": "领域模型（识别出所属领域时使用）",
            "algorithm": full_name,
            "cv": full_cv,
            "cv_table": full_cv_table,
            "holdout": full_holdout,
            "importance": full_imp,
        },
        "generic": {
            "title": "通用模型（未知领域 / 未覆盖关键词时使用）",
            "algorithm": gen_name,
            "cv": gen_cv,
            "cv_table": gen_cv_table,
            "holdout": gen_holdout,
            "group_cv": group_cv,
            "importance": gen_imp,
        },
    }
    C.METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(full_imp).to_csv(C.IMPORTANCE_CSV, index=False, encoding="utf-8-sig")
    pd.DataFrame(gen_imp).to_csv(C.IMPORTANCE_GENERIC_CSV, index=False, encoding="utf-8-sig")

    print("\n已保存：")
    print(f"  模型    {C.MODEL_PATH}")
    print(f"  指标    {C.METRICS_PATH}")
    print(f"  训练表  {C.PROCESSED_CSV}")
    print(f"\n完成，用时 {time.time() - t_start:.1f}s")
    print("=" * 68)


if __name__ == "__main__":
    main()
