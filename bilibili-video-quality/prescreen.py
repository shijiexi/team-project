# -*- coding: utf-8 -*-
"""发布前分流器（第一段）：只看发布前就能拿到的信息，做潜力三档分流。

背景（为什么单独一个模型）：
    正式诊断模型靠的是视频发布后的互动数据（点赞 / 评论 / 收藏 / 转发 …），
    而「即将发布的视频」还没有这些数据。这里只使用发布前确定可知的字段：
        领域（8 个已知赛道）、标题、时长、计划发布时间（+ 可选的内容形态）
    预测目标沿用同一套质量三档标签（优质 / 达标 / 待优化）。
    它只是一个低置信的“潜力分流 + 自检清单”，不能替代发布后的正式诊断。

配套用法（两段式）：
    python prescreen.py train          # 训练发布前分流模型（约 1 分钟）
    python prescreen.py                # 交互式分流，一行一题
    python prescreen.py "数码|标题|8|2026-12-25 18:30"
    python predict.py 发布 "数码|标题|8|2026-12-25 18:30"
    python predict.py 回填 "数码|12000|800|60|300|80|20|30|标题"

第二段「发布后回填复判」在 predictor.py 的 diagnose_draft()，用同一个正式模型复核。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config as C

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="Unknown solver options.*")

SEED = C.RANDOM_STATE
GENERALIZE_NOTE = "发布前模型只用得到领域、标题、时长、发布时间（及可选形态），不含任何互动数据。"

# 标题里可识别的「内容形态」信号词（顺序即优先级）
FORM_RULES: list[tuple[str, str]] = [
    ("教程攻略", r"教程|教学|攻略|手把手|教你|入门|零基础|学会|保姆级|步骤|怎么|如何|方法"),
    ("清单盘点", r"清单|合集|盘点|排行|榜单|推荐|必备|好物|种草|TOP|Top|top|\d+\s*[个种款件步招]"),
    ("测评开箱", r"测评|评测|实测|开箱|体验|试用|对比|横评|避坑|值不值|值得买|踩坑|翻车"),
    ("科普讲解", r"科普|为什么|原理|是什么|揭秘|真相|冷知识|知识|居然|竟然|原来"),
    ("探店日常", r"探店|打卡|日常|vlog|Vlog|VLOG|记录|挑战|沉浸|周末|旅行|一天|逛"),
    ("资讯热点", r"资讯|新闻|发布|上新|涨价|降价|官宣|曝光|回应|突发|疑似|官宣"),
]
FORM_NAMES = [name for name, _ in FORM_RULES]

# 发布前可计算的特征（顺序固定）
TITLE_FLAGS = [
    "has_digit", "has_question", "has_exclaim", "has_bracket", "has_list_num", "has_pipe",
]
FORM_FEATURES = [f"fmt_{name}" for name in FORM_NAMES]
PRESCREEN_FEATURES = (
    [f"cat_{cat}" for cat in C.CATEGORIES]
    + ["log_duration", "title_len", "title_digit_count", "form_strength"]
    + TITLE_FLAGS
    + FORM_FEATURES
    + ["pub_hour", "pub_weekday", "is_weekend"]
)

FEATURE_NAMES_ZH: dict[str, str] = {}
for _c in C.CATEGORIES:
    FEATURE_NAMES_ZH[f"cat_{_c}"] = f"领域：{_c}"
FEATURE_NAMES_ZH.update({
    "log_duration": "时长（对数）",
    "title_len": "标题字数",
    "title_digit_count": "标题数字个数",
    "form_strength": "标题吸睛符号数",
    "has_digit": "标题含数字",
    "has_question": "标题含问句",
    "has_exclaim": "标题含感叹/强调",
    "has_bracket": "标题含括号标签",
    "has_list_num": "标题含数量词（3个/5种）",
    "has_pipe": "标题含分隔符",
    "pub_hour": "发布时间（小时）",
    "pub_weekday": "发布星期几",
    "is_weekend": "周末发布",
})
for _f in FORM_FEATURES:
    FEATURE_NAMES_ZH[_f] = f"形态信号：{_f[len('fmt_'):]}"


# ---------------------------------------------------------------- 特征构造
def _parse_publish(text: Any) -> tuple[int, int]:
    """publish_time 字符串 → (hour, weekday)，解析失败用 -1 占位。"""
    s = str(text or "").strip()
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:[ T](\d{1,2})(?::(\d{1,2}))?)?", s)
    if not m:
        return -1, -1
    try:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        h = int(m.group(4)) if m.group(4) is not None else 0
        return h % 24, datetime(y, mo, d).weekday()
    except Exception:
        return -1, -1


def detect_form(title: str) -> tuple[str | None, dict[str, int]]:
    """从标题识别内容形态，返回 (最可能的形态或 None, 各形态命中标志)。"""
    text = str(title or "")
    flags = {f"fmt_{name}": 0 for name in FORM_NAMES}
    for name, pattern in FORM_RULES:
        if re.search(pattern, text):
            flags[f"fmt_{name}"] = 1
    hit = [name for name in FORM_NAMES if flags[f"fmt_{name}"]]
    return (hit[0] if hit else None), flags


def title_stats(title: str) -> dict[str, float]:
    text = str(title or "").strip()
    digits = re.findall(r"\d+", text)
    question = 1 if re.search(r"[?？]|为什么|怎么|如何|吗|呢", text) else 0
    exclaim = 1 if re.search(r"[!！]|必看|一定|千万|简直|绝了|太", text) else 0
    bracket = 1 if re.search(r"[【】《》「」（）()\[\]]", text) else 0
    list_num = 1 if re.search(r"\d+\s*[个种款件步招大条部期]", text) else 0
    pipe = 1 if re.search(r"[|｜丨]", text) else 0
    strength = len(re.findall(r"[!！?？【】《》]", text))
    return {
        "title_len": float(len(text)),
        "title_digit_count": float(len(digits)),
        "form_strength": float(strength),
        "has_digit": float(1 if digits else 0),
        "has_question": float(question),
        "has_exclaim": float(exclaim),
        "has_bracket": float(bracket),
        "has_list_num": float(list_num),
        "has_pipe": float(pipe),
    }


def build_prescreen_frame(df: pd.DataFrame, form: str | None = None) -> pd.DataFrame:
    """输入含 category/title/duration_sec/publish_time 的 DataFrame → 特征矩阵。"""
    out = pd.DataFrame(index=df.index)
    cats = df["category"].astype(str) if "category" in df.columns else pd.Series("", index=df.index)
    for cat in C.CATEGORIES:
        out[f"cat_{cat}"] = (cats == cat).astype(float)

    dur = pd.to_numeric(df.get("duration_sec", 0), errors="coerce").fillna(0).clip(lower=0).astype(float)
    out["log_duration"] = np.log1p(dur)

    titles = df["title"].astype(str) if "title" in df.columns else pd.Series("", index=df.index)
    stats = titles.map(title_stats)
    stat_df = pd.DataFrame(list(stats), index=df.index)
    for col in ["title_len", "title_digit_count", "form_strength"] + TITLE_FLAGS:
        out[col] = pd.to_numeric(stat_df[col], errors="coerce").fillna(0).astype(float) if col in stat_df.columns else 0.0

    forms = titles.map(detect_form)
    flag_rows = pd.DataFrame([row[1] for row in forms], index=df.index)
    override = form if form in FORM_NAMES else None
    for name in FORM_NAMES:
        col = f"fmt_{name}"
        if override is not None:
            out[col] = 1.0 if name == override else 0.0
        else:
            out[col] = pd.to_numeric(flag_rows.get(col, 0), errors="coerce").fillna(0).astype(float).to_numpy()

    if "publish_time" in df.columns:
        parsed = df["publish_time"].map(_parse_publish)
        out["pub_hour"] = [p[0] for p in parsed]
        out["pub_weekday"] = [p[1] for p in parsed]
    else:
        out["pub_hour"] = -1
        out["pub_weekday"] = -1
    out["is_weekend"] = out["pub_weekday"].map(lambda w: 1.0 if w in (5, 6) else 0.0)
    for col in PRESCREEN_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(float)
    return out[PRESCREEN_FEATURES]


# ---------------------------------------------------------------- 基准画像
def _q(series: pd.Series, p: float) -> float:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    return float(vals.quantile(p)) if len(vals) else 0.0


def build_profiles(df: pd.DataFrame) -> dict[str, Any]:
    """每个领域的优质/待优化样本画像，用于发布前自检清单。"""
    profiles: dict[str, Any] = {}
    for cat, sub in df.groupby("category"):
        good = sub[sub["quality_label"] == "优质"]
        low = sub[sub["quality_label"] == "待优化"]
        base = good if len(good) >= 20 else sub

        def fmt_share(frame: pd.DataFrame) -> dict[str, float]:
            if frame.empty:
                return {name: 0.0 for name in FORM_NAMES}
            fr = build_prescreen_frame(frame)
            return {name: round(float(fr[f"fmt_{name}"].mean()), 4) for name in FORM_NAMES}

        def flag_share(frame: pd.DataFrame) -> dict[str, float]:
            if frame.empty:
                return {flag: 0.0 for flag in TITLE_FLAGS}
            fr = build_prescreen_frame(frame)
            return {flag: round(float(fr[flag].mean()), 4) for flag in TITLE_FLAGS}

        hours = base["publish_time"].map(lambda t: _parse_publish(t)[0])
        hour_counts = hours[hours >= 0].value_counts()
        peak_hours = [int(h) for h in hour_counts.head(3).index.tolist()]
        profiles[str(cat)] = {
            "total": int(len(sub)),
            "tier_counts": {lab: int((sub["quality_label"] == lab).sum()) for lab in C.LABELS},
            "duration_sec": {
                "p25": round(_q(base["duration_sec"], 0.25), 1),
                "median": round(_q(base["duration_sec"], 0.50), 1),
                "p75": round(_q(base["duration_sec"], 0.75), 1),
                "p10": round(_q(base["duration_sec"], 0.10), 1),
                "p90": round(_q(base["duration_sec"], 0.90), 1),
                "low_median": round(_q(low["duration_sec"], 0.50), 1),
            },
            "title_len": {
                "p25": round(_q(base["title"].str.len(), 0.25), 1),
                "median": round(_q(base["title"].str.len(), 0.50), 1),
                "p75": round(_q(base["title"].str.len(), 0.75), 1),
            },
            "title_flag_share_good": flag_share(good),
            "title_flag_share_low": flag_share(low),
            "form_share_good": fmt_share(good),
            "form_share_all": fmt_share(sub),
            "peak_hours": peak_hours,
        }
    return profiles


# ---------------------------------------------------------------- 训练
def build_candidate(name: str):
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "逻辑回归":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, C=0.5, random_state=SEED),
        )
    if name == "随机森林":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
    if name == "极端随机树":
        return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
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


def train_and_save(processed_csv: Path | None = None) -> dict[str, Any]:
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
    from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

    src = Path(processed_csv) if processed_csv else C.PROCESSED_CSV
    raw = pd.read_csv(src, encoding="utf-8-sig")
    df = raw.dropna(subset=["quality_label", "title"]).copy()
    df["title"] = df["title"].astype(str)
    df = df[df["title"].str.len() > 0].reset_index(drop=True)
    df["duration_sec"] = pd.to_numeric(df["duration_sec"], errors="coerce").fillna(0)
    df["quality_label"] = df["quality_label"].astype(str)

    X = build_prescreen_frame(df)
    y = df["quality_label"].astype(str)
    labels = list(C.LABELS)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    print(f"发布前分流模型：{len(df)} 条样本，特征 {X.shape[1]} 维；训练 {len(X_tr)} / 留出 {len(X_te)}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows: list[dict[str, Any]] = []
    best_name, best_f1, best_row = "", -1.0, None
    for name in CANDIDATE_NAMES:
        t0 = time.time()
        est = build_candidate(name)
        pred = cross_val_predict(est, X_tr, y_tr, cv=skf, n_jobs=1)
        acc = float(accuracy_score(y_tr, pred))
        mf1 = float(f1_score(y_tr, pred, average="macro"))
        secs = round(time.time() - t0, 1)
        rows.append({"name": name, "accuracy": round(acc, 4), "macro_f1": round(mf1, 4), "seconds": secs})
        print(f"  [发布前] {name:<6s} 5折CV  Acc={acc:.4f}  Macro-F1={mf1:.4f}  ({secs}s)")
        if mf1 > best_f1:
            best_name, best_f1 = name, mf1
            best_row = rows[-1]
    model = build_candidate(best_name).fit(X_tr, y_tr)
    pred_te = model.predict(X_te)
    acc_te = float(accuracy_score(y_te, pred_te))
    mf1_te = float(f1_score(y_te, pred_te, average="macro"))
    proba_te = model.predict_proba(X_te)
    try:
        ll = float(log_loss(y_te, proba_te, labels=list(model.classes_)))
    except Exception:
        ll = 0.0
    cm = confusion_matrix(y_te, pred_te, labels=labels)
    per_class = []
    for i, lab in enumerate(labels):
        tp = int(cm[i, i]) if cm.shape == (3, 3) else 0
        support = int((y_te == lab).sum())
        predicted = int((pred_te == lab).sum())
        per_class.append({
            "label": lab,
            "support": support,
            "recall": round(tp / support, 4) if support else 0.0,
            "precision": round(tp / predicted, 4) if predicted else 0.0,
        })
    print(f"  → 入选「{best_name}」 | 留出 Acc={acc_te:.4f} Macro-F1={mf1_te:.4f}")

    perm = permutation_importance(model, X_te, y_te, scoring="f1_macro", n_repeats=8, random_state=SEED, n_jobs=1)
    imp = sorted(
        [
            {"feature": f, "name": FEATURE_NAMES_ZH.get(f, f), "importance": round(float(v), 5),
             "std": round(float(sd), 5)}
            for f, v, sd in zip(X.columns, perm.importances_mean, perm.importances_std)
        ],
        key=lambda r: r["importance"], reverse=True,
    )

    final = build_candidate(best_name).fit(X, y)
    profiles = build_profiles(df)
    base_rate = float(y.value_counts(normalize=True).max())
    metrics = {
        "task": "B站视频发布前潜力三档分流（优质 / 达标 / 待优化）",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "labels": labels,
        "note": GENERALIZE_NOTE,
        "dataset": {
            "total": int(len(df)),
            "train": int(len(X_tr)),
            "test": int(len(X_te)),
            "class_counts": {lab: int((y == lab).sum()) for lab in labels},
        },
        "model": {"algorithm": best_name, "cv": best_row, "holdout": {
            "accuracy": round(acc_te, 4), "macro_f1": round(mf1_te, 4), "log_loss": round(ll, 4),
            "confusion": cm.astype(int).tolist(), "labels": labels, "per_class": per_class,
        }},
        "cv_table": rows,
        "majority_baseline": round(base_rate, 4),
        "features": list(X.columns),
        "feature_names": {f: FEATURE_NAMES_ZH.get(f, f) for f in X.columns},
        "importance": imp,
        "profiles": profiles,
    }
    C.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": final,
        "features": list(X.columns),
        "labels": labels,
        "categories": list(C.CATEGORIES),
        "algorithm": best_name,
        "trained_at": metrics["generated_at"],
        "data_size": int(len(df)),
    }, C.PRESCREEN_MODEL_PATH)
    C.PRESCREEN_METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  已保存：{C.PRESCREEN_MODEL_PATH}")
    print(f"  已保存：{C.PRESCREEN_METRICS_PATH}")
    return metrics


# ---------------------------------------------------------------- 推理与自检
class PrescreenError(ValueError):
    """发布前分流输入不合法时抛出，消息可直接给用户看。"""


def _parse_publish_at(text: str) -> datetime | None:
    s = str(text or "").strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _fmt_min(sec: float) -> str:
    sec = float(sec or 0)
    if sec < 60:
        return f"{int(round(sec))} 秒"
    return f"{sec / 60:.1f} 分钟".replace(".0 分钟", " 分钟")


class PrescreenRouter:
    """发布前第一段：输入领域/标题/时长/发布时间（+形态）→ 潜力三档 + 自检清单。"""

    def __init__(self) -> None:
        if not C.PRESCREEN_MODEL_PATH.exists() or not C.PRESCREEN_METRICS_PATH.exists():
            raise PrescreenError(
                "还没有发布前分流模型：请先运行 python prescreen.py train（或重新双击 start.bat，会自动训练）。"
            )
        self.artifact = joblib.load(C.PRESCREEN_MODEL_PATH)
        self.model = self.artifact["model"]
        self.features: list[str] = list(self.artifact["features"])
        self.labels: list[str] = list(self.artifact.get("labels") or C.LABELS)
        self.categories: list[str] = list(self.artifact.get("categories") or C.CATEGORIES)
        self.metrics: dict[str, Any] = json.loads(C.PRESCREEN_METRICS_PATH.read_text(encoding="utf-8"))
        self.profiles: dict[str, Any] = self.metrics.get("profiles", {})

    # ------------------------------------------------------------ 元信息
    def get_meta(self) -> dict[str, Any]:
        return {
            "available": True,
            "domains": [c for c in self.categories if c in self.profiles],
            "forms": FORM_NAMES,
            "labels": self.labels,
            "model": self.metrics.get("model", {}),
            "cv_table": self.metrics.get("cv_table", []),
            "majority_baseline": self.metrics.get("majority_baseline"),
            "importance": self.metrics.get("importance", [])[:10],
            "profiles": {
                cat: {
                    "total": p["total"],
                    "tier_counts": p["tier_counts"],
                    "duration_sec": p["duration_sec"],
                    "title_len": p["title_len"],
                    "peak_hours": p["peak_hours"],
                }
                for cat, p in self.profiles.items()
            },
            "note": GENERALIZE_NOTE,
        }

    # ------------------------------------------------------------ 自检清单
    def _checklist(
        self, *, domain: str, title: str, duration_sec: float, publish_dt: datetime | None,
        form: str | None, detected_form: str | None,
    ) -> list[dict[str, Any]]:
        prof = self.profiles.get(domain)
        items: list[dict[str, Any]] = []
        if not prof:
            return items
        good_share = prof.get("title_flag_share_good", {})
        low_share = prof.get("title_flag_share_low", {})

        # 1) 时长
        d = prof["duration_sec"]
        lo, hi, med = d["p25"], d["p75"], d["median"]
        if lo <= duration_sec <= hi:
            status = "good"
            text = f"时长 {_fmt_min(duration_sec)}，落在「{domain}」优质样本的常见区间（{_fmt_min(lo)} ~ {_fmt_min(hi)}）内。"
            advice = ""
        elif duration_sec < lo:
            status = "warn" if duration_sec < lo * 0.6 else "info"
            text = f"时长 {_fmt_min(duration_sec)}，短于「{domain}」优质样本的常见区间（{_fmt_min(lo)} ~ {_fmt_min(hi)}，中位 {_fmt_min(med)}）。"
            advice = "偏短的视频更难承载收藏与评论；确认信息量足够，或补一段实操/细节把时长拉到区间内。"
        else:
            status = "warn" if duration_sec > hi * 1.6 else "info"
            text = f"时长 {_fmt_min(duration_sec)}，长于「{domain}」优质样本的常见区间（{_fmt_min(lo)} ~ {_fmt_min(hi)}，中位 {_fmt_min(med)}）。"
            advice = "过长会拖低完播与互动率；确认前 15 秒就有明确看点，或拆成上下两期。"
        items.append({"key": "duration", "name": "时长", "status": status, "text": text, "advice": advice})

        # 2) 标题长度
        tl = len(title)
        t = prof["title_len"]
        if t["p25"] - 4 <= tl <= t["p75"] + 10:
            status = "good"
            text = f"标题 {tl} 字，与「{domain}」优质样本的常见长度（约 {int(t['p25'])}–{int(t['p75'])} 字）相当。"
            advice = ""
        elif tl < t["p25"] - 4:
            status = "info"
            text = f"标题 {tl} 字，比「{domain}」优质样本的常见长度（中位 {int(t['median'])} 字）偏短。"
            advice = "补一个具体的利益点或场景（给谁看 / 解决什么 / 有什么结果），标题会更有信息量。"
        else:
            status = "info"
            text = f"标题 {tl} 字，比「{domain}」优质样本的常见长度（中位 {int(t['median'])} 字）偏长。"
            advice = "把核心卖点前置到前 15–20 字，避免关键信息被折叠截断。"
        items.append({"key": "title_len", "name": "标题长度", "status": status, "text": text, "advice": advice})

        # 3) 标题信息点（数据驱动：看该领域优质样本里这些信号的普及率）
        stats = title_stats(title)
        tips: list[str] = []
        if not stats["has_digit"] and good_share.get("has_digit", 0) >= 0.35:
            tips.append(f"该领域 {good_share['has_digit'] * 100:.0f}% 的优质标题带数字（清单数 / 价格 / 时长 / 年份），可考虑加一个具体数字")
        if not stats["has_question"] and good_share.get("has_question", 0) >= 0.30:
            tips.append(f"该领域 {good_share['has_question'] * 100:.0f}% 的优质标题用问句/悬念（为什么 / 怎么 / 吗），可改成提问式")
        if not stats["has_exclaim"] and good_share.get("has_exclaim", 0) >= 0.45:
            tips.append(f"该领域 {good_share['has_exclaim'] * 100:.0f}% 的优质标题带强调语气（！/ 必看 / 竟然），可加一点情绪强度")
        if tips:
            items.append({
                "key": "title_hook", "name": "标题信息点", "status": "info",
                "text": f"标题目前{'含数字' if stats['has_digit'] else '不含数字'}、{'含问句' if stats['has_question'] else '不含问句'}、{'带强调' if stats['has_exclaim'] else '无强调语气'}。",
                "advice": "；".join(tips) + "。",
            })
        else:
            items.append({
                "key": "title_hook", "name": "标题信息点", "status": "good",
                "text": "标题已包含该领域优质样本常见的吸睛信号（数字 / 问句 / 强调至少一项）。",
                "advice": "",
            })

        # 4) 内容形态
        chosen = form if form in FORM_NAMES else (detected_form or None)
        form_good = prof.get("form_share_good", {})
        if chosen:
            share = form_good.get(chosen, 0.0)
            if share >= 0.2:
                status, text = "good", f"形态识别为「{chosen}」，该领域优质样本中约 {share * 100:.0f}% 属于这种形态，属于主流优质形态。"
                advice = ""
            else:
                status, text = "info", f"形态识别为「{chosen}」，该领域优质样本中这种形态占比约 {share * 100:.0f}%，相对小众。"
                advice = "小众形态不是问题，但需要更强的选题或人设；可参考同领域优质样本的标题写法。"
            items.append({"key": "form", "name": "内容形态", "status": status, "text": text, "advice": advice})
        else:
            items.append({
                "key": "form", "name": "内容形态", "status": "info",
                "text": "没有从标题识别出明确的内容形态（教程 / 清单 / 测评 / 科普 / 探店 / 资讯）。",
                "advice": "可在标题或开头上明确形式（例如「3 款对比」「实测」「手把手」），让观众一眼知道能得到什么。",
            })

        # 5) 发布时间
        if publish_dt is not None:
            hour = publish_dt.hour
            peak = prof.get("peak_hours", [])
            if hour in peak or any(abs(hour - h) <= 1 for h in peak):
                status, text = "good", f"计划 {hour}:00 发布，接近「{domain}」优质样本的高发时段（{', '.join(f'{h}:00' for h in peak)}）。"
                advice = ""
            else:
                status = "info"
                text = f"计划 {hour}:00 发布，偏离「{domain}」优质样本的高发时段（{', '.join(f'{h}:00' for h in peak)}）。"
                advice = "发布时间影响冷启动曝光，可优先考虑上述时段或周末白天。"
            items.append({"key": "publish_hour", "name": "发布时间", "status": status, "text": text, "advice": advice})
        return items

    # ------------------------------------------------------------ 分流
    def route(
        self, domain: str, title: str, duration_min: float, publish_at: str = "", form: str = "",
    ) -> dict[str, Any]:
        domain = str(domain or "").strip()
        title = re.sub(r"\s+", " ", str(title or "")).strip()
        if domain not in self.profiles:
            raise PrescreenError(f"领域请从这 8 个里选：{'、'.join(self.categories)}。")
        if not title:
            raise PrescreenError("请填写打算发布的视频标题。")
        if len(title) > 80:
            raise PrescreenError("标题太长了：请控制在 80 个字符以内。")
        try:
            minutes = float(duration_min)
        except (TypeError, ValueError):
            raise PrescreenError("时长请填写分钟数，例如 8 或 3.5。")
        if not (0.1 <= minutes <= 600):
            raise PrescreenError("时长请在 0.1–600 分钟之间。")
        publish_dt = None
        if str(publish_at or "").strip():
            publish_dt = _parse_publish_at(publish_at)
            if publish_dt is None:
                raise PrescreenError("发布时间格式示例：2026-12-25 18:30（也可以留空）。")
        form = str(form or "").strip()
        if form and form not in FORM_NAMES:
            raise PrescreenError(f"内容形态可选：{'、'.join(FORM_NAMES)}（或留空自动识别）。")

        duration_sec = minutes * 60.0
        row = pd.DataFrame([{
            "category": domain,
            "title": title,
            "duration_sec": duration_sec,
            "publish_time": publish_dt.strftime("%Y-%m-%d %H:%M") if publish_dt else "",
        }])
        frame = build_prescreen_frame(row, form=form or None)
        proba = self.model.predict_proba(frame)[0]
        probs = {lab: 0.0 for lab in self.labels}
        for cls, p in zip(self.model.classes_, proba):
            probs[str(cls)] = round(float(p), 4)
        label = max(self.labels, key=lambda lab: probs.get(lab, 0.0))
        top_prob = probs[label]
        detected_form, _ = detect_form(title)
        chosen_form = form if form in FORM_NAMES else detected_form
        checklist = self._checklist(
            domain=domain, title=title, duration_sec=duration_sec, publish_dt=publish_dt,
            form=form or None, detected_form=detected_form,
        )
        hold = self.metrics.get("model", {}).get("holdout", {})
        acc = hold.get("accuracy", 0.0)
        base_rate = self.metrics.get("majority_baseline", 0.0)
        prof = self.profiles.get(domain, {})
        d = prof.get("duration_sec", {})
        advice_map = {
            "优质": "发布前信号不错：按计划发布，发布后 2 小时 / 24 小时回填早期数据复判，确认真实质量。",
            "达标": "发布前信号中规中矩：先把清单里标「提醒」的项目改掉，再发布并回填复判。",
            "待优化": "发布前信号偏弱：建议先改标题 / 时长 / 时段，或参考同领域优质样本再发，发布后回填复判。",
        }
        return {
            "ok": True,
            "mode": "prescreen",
            "stage": "prescreen",
            "domain": domain,
            "title": title,
            "duration_min": round(minutes, 2),
            "duration_sec": round(duration_sec, 1),
            "publish_at": publish_dt.strftime("%Y-%m-%d %H:%M") if publish_dt else "",
            "form": chosen_form or "",
            "form_source": "手动指定" if form in FORM_NAMES else ("标题识别" if detected_form else "未识别"),
            "label": label,
            "top_prob": top_prob,
            "probs": probs,
            "confidence": {
                "level": "低",
                "holdout_accuracy": acc,
                "majority_baseline": base_rate,
                "note": f"{GENERALIZE_NOTE}留出集准确率 {acc * 100:.1f}%（多数类基线 {base_rate * 100:.1f}%），仅作潜力分流参考，不能替代发布后的正式诊断。",
            },
            "model_used": f"发布前潜力模型 · {self.artifact.get('algorithm', '')}",
            "tiers": [
                {"label": "优质", "desc": "质量指数 ≥ 62.69（同类前 30%）"},
                {"label": "达标", "desc": "38.55 ≤ 质量指数 < 62.69（中间 40%）"},
                {"label": "待优化", "desc": "质量指数 < 38.55（同类后 30%）"},
            ],
            "profile": {
                "domain": domain,
                "total": prof.get("total", 0),
                "tier_counts": prof.get("tier_counts", {}),
                "duration_sec": d,
                "title_len": prof.get("title_len", {}),
                "peak_hours": prof.get("peak_hours", []),
                "form_share_good": prof.get("form_share_good", {}),
            },
            "checklist": checklist,
            "advice": advice_map.get(label, ""),
            "next_step": "发布后 2–24 小时，把播放、点赞、评论、收藏、转发、投币、弹幕填进「发布后回填复判」，用正式模型复核。",
            "disclaimer": GENERALIZE_NOTE,
        }


# ---------------------------------------------------------------- CLI
def _prompt(text: str, default: str = "") -> str:
    val = input(f"  {text}{f'（默认 {default}）' if default else ''}: ").strip()
    return val or default


def interactive_cli(router: PrescreenRouter) -> None:
    print("=" * 66)
    print("  发布前分流器 · 只填发布前就知道的信息，看潜力档位 + 自检清单")
    print(f"  领域可选：{' / '.join(router.categories)}")
    print("  说明：发布前模型置信度低，只做分流参考；发布后请用「回填」复判。")
    print("=" * 66)
    while True:
        try:
            domain = _prompt("领域")
            if not domain:
                continue
            title = _prompt("视频标题")
            dur = _prompt("时长（分钟）", "5")
            when = _prompt("计划发布时间（如 2026-12-25 18:30，可留空）")
            form = _prompt(f"内容形态（{' / '.join(FORM_NAMES)}，可留空自动识别）")
            res = router.route(domain, title, dur, when, form)
            print("-" * 66)
            print(f"  【发布前潜力分流：{res['label']}】  概率 {res['top_prob'] * 100:.1f}%  ｜ {res['model_used']}")
            print(f"  领域 {res['domain']} ｜ 时长 {res['duration_min']} 分钟 ｜ 形态 {res['form'] or '未识别'} ｜ 计划 {res['publish_at'] or '未定'}")
            for lab in router.labels:
                print(f"    {lab:<3s} {res['probs'].get(lab, 0) * 100:5.1f}%")
            print(f"  ! {res['confidence']['note']}")
            for item in res["checklist"]:
                mark = {"good": "✓", "info": "·", "warn": "!"}.get(item["status"], "·")
                print(f"    {mark} {item['name']}：{item['text']}")
                if item.get("advice"):
                    print(f"      建议：{item['advice']}")
            print(f"  下一步：{res['next_step']}")
            print("-" * 66)
        except PrescreenError as exc:
            print(f"  [提示] {exc}")
        except (EOFError, KeyboardInterrupt):
            break
        again = _prompt("继续分流下一条？回车继续，q 退出", "")
        if again.lower() in ("q", "quit", "exit"):
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="发布前潜力分流器（两段式第一段）")
    parser.add_argument("command", nargs="?", default="", help="train=重新训练；或 '领域|标题|时长分钟|发布时间|形态'；留空进入交互")
    parser.add_argument("--form", default="", help="内容形态（可选）")
    args = parser.parse_args()
    cmd = args.command.strip()
    if cmd == "train":
        train_and_save()
        return
    router = PrescreenRouter()
    if not cmd:
        interactive_cli(router)
        return
    parts = [p.strip() for p in re.split(r"[|｜]", cmd)]
    if len(parts) < 3:
        print("格式：领域|标题|时长分钟|计划发布时间(可空)|内容形态(可空)，例如：数码|笔记本为什么涨价|8|2026-12-25 18:30")
        sys.exit(2)
    res = router.route(parts[0], parts[1], parts[2], parts[3] if len(parts) > 3 else "", parts[4] if len(parts) > 4 else args.form)
    print(f"【发布前潜力分流：{res['label']}】  概率 {res['top_prob'] * 100:.1f}%  ｜ {res['model_used']}")
    print(f"领域 {res['domain']} ｜ 时长 {res['duration_min']} 分钟 ｜ 形态 {res['form'] or '未识别'} ｜ 计划 {res['publish_at'] or '未定'}")
    for lab in router.labels:
        print(f"    {lab:<3s} {res['probs'].get(lab, 0) * 100:5.1f}%")
    print(f"! {res['confidence']['note']}")
    for item in res["checklist"]:
        mark = {"good": "✓", "info": "·", "warn": "!"}.get(item["status"], "·")
        print(f"  {mark} {item['name']}：{item['text']}")
        if item.get("advice"):
            print(f"    建议：{item['advice']}")
    print(f"下一步：{res['next_step']}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
