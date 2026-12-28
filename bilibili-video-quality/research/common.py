# -*- coding: utf-8 -*-
"""无泄漏的「发布前潜力初筛」实验公共模块（作业主线口径）。

口径要点（与《机器学习分类器避坑速查卡》一致）：
  1. 标签 y：发布后表现，只用于打标签，不进入特征 X。
     表现分 E = 四项互动率在「同领域、训练期参考样本」中的百分位加权（0~1，越大越好）。
     相对倍率 ratio = 本作品 E ÷ 历史基准 E：
        - 若同账号在数据集中有更早的成熟作品 → 基准 = 这些此前作品 E 的中位数（优先）；
        - 否则 → 基准 = 同领域、发布更早的成熟作品 E 的中位数（冷启动回退）。
     三档按训练期 ratio 的 30% / 70% 分位固定切分（阈值不在测试集上调整）。
  2. 观察窗：只保留采集时已发布满 7 天（168 小时）的作品；未满稳定观察窗的新内容全部剔除。
  3. 特征 X：只用「发布前那一刻已经拿得到」的信息：
       领域、时长、发布时间（小时/星期/周末）、内容形态（由标题规则预判，可人工改）、
       标题文本统计与字符 n-gram、账号此前已发布作品的公开表现（历史中位数等）。
     不使用本作品的播放/点赞/评论/收藏/转发/投币/弹幕等任何发布后结果。
  4. 切分：按发布时间切分，早先为训练期（< CUTOFF），近期为锁死测试期（>= CUTOFF）。
     开发调试只用训练期（组内按账号 GroupKFold 5 折）；测试集只在最终评估时使用一次。
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "bilibili_videos.csv"
OUT_DIR = Path(__file__).resolve().parent
DATA_OUT = OUT_DIR / "data"
BLIND_DIR = OUT_DIR / "blind_test"
ERROR_DIR = OUT_DIR / "error_review"
REPORT_DIR = OUT_DIR / "report"

SEED = 42
CATEGORIES = ["数码", "美食", "游戏", "美妆", "健身", "旅行", "科普", "影视解说"]
LABELS_LOW_TO_HIGH = ["待优化", "达标", "优质"]      # 训练/混淆矩阵顺序
LABELS_HIGH_TO_LOW = ["优质", "达标", "待优化"]      # 报告展示顺序
MATURE_HOURS = 168                                   # 稳定观察窗：7 天
CUTOFF = pd.Timestamp("2026-11-01 00:00:00")         # 时间切分点
MIN_PRIOR_DOMAIN = 10                                # 领域回退基准至少要有 10 条更早成熟作品

RATE_SOURCES = {
    "like_rate": "like_count",
    "comment_rate": "reply_count",
    "favorite_rate": "favorite_count",
    "share_rate": "share_count",
}
RATE_WEIGHTS = {
    "like_rate": 0.25,
    "comment_rate": 0.25,
    "favorite_rate": 0.30,
    "share_rate": 0.20,
}
RATE_ZH = {
    "like_rate": "点赞率",
    "comment_rate": "评论率",
    "favorite_rate": "收藏率",
    "share_rate": "转发率",
}

FORM_NAMES = ["测评开箱", "教程攻略", "清单盘点", "科普讲解", "探店日常", "资讯热点", "其他"]
FORM_RULES = [
    ("测评开箱", r"测评|评测|开箱|实测|体验|试用|对比|横评|上手|使用感受"),
    ("教程攻略", r"教程|攻略|如何|怎么|教你|指南|技巧|方法|保姆级|入门|步骤|速成"),
    ("清单盘点", r"盘点|合集|榜单|排行|推荐|十大|几款|款|TOP|top|榜|必买|清单"),
    ("科普讲解", r"科普|为什么|原理|是什么|揭秘|真相|知识|讲解|区别|原因|冷知识"),
    ("探店日常", r"探店|打卡|Vlog|vlog|日常|记录|试吃|逛吃|沉浸式"),
    ("资讯热点", r"新闻|资讯|官宣|发布|回应|事件|最新|突发|热搜|曝光|消息"),
]


def derive_name(row: pd.Series) -> str:
    """把 UP 主数字 ID 做加盐哈希，得到同作者相同的伪匿名编号（脱敏、不暴露真实 ID）。"""
    raw = f"bili-course-2026|{row.get('author_mid', '')}"
    return "U" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]


def detect_form(title: str) -> str:
    t = str(title or "")
    for name, pat in FORM_RULES:
        if re.search(pat, t):
            return name
    return "其他"


def title_stats(title: str) -> dict:
    t = str(title or "")
    return {
        "title_len": len(t),
        "title_digits": len(re.findall(r"\d", t)),
        "title_question": len(re.findall(r"[?？]", t)),
        "title_exclaim": len(re.findall(r"[!！]", t)),
        "title_bracket": len(re.findall(r"[【】\[\]（）()《》]", t)),
        "title_colon": len(re.findall(r"[:：|｜]", t)),
        "title_has_cn": int(bool(re.search(r"[\u4e00-\u9fff]", t))),
    }


def _pct_rank(values: np.ndarray, ref_sorted: np.ndarray) -> np.ndarray:
    """用参考分布的百分位映射（0~1，平均秩口径），不依赖未来样本。"""
    lo = np.searchsorted(ref_sorted, values, side="left")
    hi = np.searchsorted(ref_sorted, values, side="right")
    return (lo + hi) / 2.0 / max(len(ref_sorted), 1)


def build_analysis_frame(raw: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """从原始采集表构造分析表（标签、特征、切分标记）与口径元信息。"""
    if raw is None:
        raw = pd.read_csv(RAW_CSV)
    df = raw.drop_duplicates(subset=["bvid"]).copy()
    df["title"] = df["title"].fillna("").astype(str)
    df = df[df["title"].str.len() > 0].copy()
    df["pub"] = pd.to_datetime(df["pubdate"], unit="s")
    df["collected"] = pd.to_datetime(df["collected_at"])
    df["age_hours"] = (df["collected"] - df["pub"]).dt.total_seconds() / 3600.0

    n_raw = len(df)
    # 稳定观察窗：不足 7 天的新内容剔除
    df = df[df["age_hours"] >= MATURE_HOURS].copy()
    n_mature = len(df)

    # 互动率（仅用于打标签）
    for rate, col in RATE_SOURCES.items():
        df[rate] = (pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)
                    / pd.to_numeric(df["play_count"], errors="coerce").fillna(1).clip(lower=1))
    df = df.sort_values(["pub", "bvid"]).reset_index(drop=True)

    # 训练期参考分布：E = 同领域四项互动率百分位的加权（只用训练期样本定参考尺）
    ref = df[df["pub"] < CUTOFF]
    ref_dist = {}
    for cat in CATEGORIES:
        part = ref[ref["category"] == cat]
        for rate in RATE_SOURCES:
            ref_dist[(cat, rate)] = np.sort(part[rate].to_numpy(dtype=float))
    e_score = np.zeros(len(df), dtype=float)
    for rate, w in RATE_WEIGHTS.items():
        for cat in CATEGORIES:
            mask = (df["category"].to_numpy() == cat)
            if mask.any() and len(ref_dist[(cat, rate)]) > 0:
                e_score[mask] += w * _pct_rank(df.loc[mask, rate].to_numpy(dtype=float),
                                               ref_dist[(cat, rate)])
    df["E"] = e_score

    # 时间一致的历史基准：只看「发布更早」的成熟作品
    author_hist: dict = defaultdict(list)
    domain_hist: dict = defaultdict(list)
    auth_n = np.zeros(len(df), dtype=int)
    auth_med_e = np.full(len(df), np.nan)
    auth_med_like = np.full(len(df), np.nan)
    days_since = np.full(len(df), np.nan)
    dom_med_e = np.full(len(df), np.nan)
    dom_med_like = np.full(len(df), np.nan)
    for i, row in df.iterrows():
        a = row["author_mid"]
        h = author_hist[a]
        auth_n[i] = len(h)
        if h:
            auth_med_e[i] = float(np.median([x[0] for x in h]))
            auth_med_like[i] = float(np.median([x[1] for x in h]))
            days_since[i] = (row["pub"] - h[-1][2]).total_seconds() / 86400.0
        author_hist[a].append((float(row["E"]), float(row["like_rate"]), row["pub"]))
        dh = domain_hist[row["category"]]
        if len(dh) >= MIN_PRIOR_DOMAIN:
            dom_med_e[i] = float(np.median([x[0] for x in dh[-200:]]))
            dom_med_like[i] = float(np.median([x[1] for x in dh[-200:]]))
        domain_hist[row["category"]].append((float(row["E"]), float(row["like_rate"])))

    df["auth_n_prior"] = auth_n
    df["auth_med_E"] = auth_med_e
    df["auth_med_like"] = auth_med_like
    df["days_since_prev"] = days_since
    df["dom_med_E"] = dom_med_e
    df["dom_med_like"] = dom_med_like
    df["baseline"] = np.where(auth_n >= 1, auth_med_e, dom_med_e)
    df["baseline_type"] = np.where(auth_n >= 1, "账号历史", "领域同期")
    n_before_baseline = len(df)
    df = df.dropna(subset=["baseline"]).copy().reset_index(drop=True)
    n_dropped_baseline = n_before_baseline - len(df)
    df["ratio"] = df["E"] / df["baseline"]

    # 固定阈值：只用训练期 ratio 的 30% / 70% 分位
    train_cut = df[df["pub"] < CUTOFF]
    q30, q70 = train_cut["ratio"].quantile([0.30, 0.70]).tolist()
    df["label"] = pd.cut(df["ratio"], [-np.inf, q30, q70, np.inf],
                         labels=LABELS_LOW_TO_HIGH).astype(str)
    df["split"] = np.where(df["pub"] < CUTOFF, "train", "test")

    # 发布前可得的特征
    df["form"] = df["title"].map(detect_form)
    df["hour"] = df["pub"].dt.hour
    df["weekday"] = df["pub"].dt.weekday
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["log_duration"] = np.log1p(pd.to_numeric(df["duration_sec"], errors="coerce").fillna(0).clip(lower=0))
    stats = df["title"].map(title_stats).apply(pd.Series)
    df = pd.concat([df, stats], axis=1)
    df["has_history"] = (df["auth_n_prior"] >= 1).astype(int)
    df["log_auth_n"] = np.log1p(df["auth_n_prior"])
    df["log_days_since"] = np.log1p(df["days_since_prev"].fillna(9999.0))
    df["author_pseudo"] = df.apply(derive_name, axis=1)  # 伪匿名作者号（同作者相同）
    df["sample_id"] = [f"S{i:04d}" for i in range(1, len(df) + 1)]

    meta = {
        "n_raw": int(n_raw),
        "n_mature": int(n_mature),
        "n_after_baseline": int(len(df)),
        "n_dropped_baseline": int(n_dropped_baseline),
        "n_train": int((df["split"] == "train").sum()),
        "n_test": int((df["split"] == "test").sum()),
        "cutoff": str(CUTOFF),
        "mature_hours": MATURE_HOURS,
        "q30": float(q30),
        "q70": float(q70),
        "label_dist": df["label"].value_counts().to_dict(),
        "baseline_type_dist": df["baseline_type"].value_counts().to_dict(),
        "train_label_dist": df.loc[df["split"] == "train", "label"].value_counts().to_dict(),
        "test_label_dist": df.loc[df["split"] == "test", "label"].value_counts().to_dict(),
    }
    return df, meta


# 特征列定义
BASE_DENSE = [
    "log_duration", "hour", "weekday", "is_weekend",
    "has_history", "log_auth_n", "auth_med_E", "auth_med_like", "log_days_since",
    "dom_med_E", "dom_med_like", "baseline",
]
TEXT_STATS = ["title_len", "title_digits", "title_question", "title_exclaim",
              "title_bracket", "title_colon", "title_has_cn"]


def context_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """仅上下文特征：领域 + 时长 + 时段 + 内容形态 + 账号历史（无标题文本内容）。"""
    out = pd.DataFrame(index=df.index)
    for c in CATEGORIES:
        out[f"cat_{c}"] = (df["category"] == c).astype(float)
    for c in FORM_NAMES:
        out[f"form_{c}"] = (df["form"] == c).astype(float)
    for c in BASE_DENSE:
        out[c] = pd.to_numeric(df[c], errors="coerce").fillna(-1.0).astype(float)
    # 冷启动缺失值：用中性值填充，并保留 has_history 指示；领域历史基准缺失时也填中性值
    out["auth_med_E"] = out["auth_med_E"].mask(out["auth_med_E"] < 0, 0.5)
    out["auth_med_like"] = out["auth_med_like"].mask(out["auth_med_like"] < 0, 0.05)
    out["dom_med_E"] = out["dom_med_E"].mask(out["dom_med_E"] < 0, 0.5)
    out["dom_med_like"] = out["dom_med_like"].mask(out["dom_med_like"] < 0, 0.05)
    if "baseline" in out.columns:
        out["baseline"] = pd.to_numeric(out["baseline"], errors="coerce").fillna(0.5)
    return out


def text_stat_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df[TEXT_STATS].apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)


def clean_title_text(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()


def desensitized_table(df: pd.DataFrame) -> pd.DataFrame:
    """用于提交的脱敏分析表：保留特征与标签，不含真实作者名/ID/BV 号/链接/原始计数。"""
    cols = (["sample_id", "author_pseudo", "category", "pub", "duration_sec", "title", "form",
             "hour", "weekday", "is_weekend"] + TEXT_STATS +
            ["auth_n_prior", "auth_med_E", "auth_med_like", "days_since_prev", "has_history",
             "dom_med_E", "baseline_type", "baseline", "E", "ratio", "label", "split"])
    out = df[cols].copy()
    out = out.rename(columns={
        "pub": "publish_time", "duration_sec": "duration_sec",
        "auth_n_prior": "prior_work_count", "auth_med_E": "prior_med_efficiency",
        "auth_med_like": "prior_med_like_rate", "days_since_prev": "days_since_previous_work",
        "has_history": "has_account_history", "dom_med_E": "domain_prior_med_efficiency",
        "baseline_type": "baseline_source", "baseline": "baseline_efficiency",
        "E": "efficiency_score", "ratio": "relative_ratio", "label": "quality_tier",
        "split": "split",
    })
    out["publish_time"] = pd.to_datetime(out["publish_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    for c in ["baseline_efficiency", "efficiency_score", "relative_ratio"]:
        out[c] = out[c].round(6)
    for c in ["prior_med_efficiency", "prior_med_like_rate", "domain_prior_med_efficiency"]:
        out[c] = out[c].round(6)
    return out
