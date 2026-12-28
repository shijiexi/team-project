# -*- coding: utf-8 -*-
"""内容质量三档的特征工程与标签构造。

标签不是“播放量高低”，而是同领域内的互动效率相对位置：
    质量指数 = 100 × Σ(权重 × 该互动率在同领域内的百分位)
    权重：点赞率 25%、评论率 25%、收藏率 30%、转发率 20%
    后 30% → 待优化 ｜ 中间 40% → 达标 ｜ 前 30% → 优质

模型输入（领域模型 16 维 / 通用模型 8 维）：
    规模 2 维：点赞量、收藏量的 log1p 计数
    效率 6 维：6 个互动率（计数 ÷ 播放量）
    领域 8 维：领域 one-hot（仅领域模型）
    注意：播放量只做互动率的分母，不直接作为模型输入。

这是运营视角的“互动质量代理指标”，不是对内容艺术价值的绝对评判。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config as C


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """补充 6 个互动率与 2 个对数计数（模型输入特征）。"""
    out = df.copy()
    counts = {}
    for count_col in C.RATE_SOURCES.values():
        values = pd.to_numeric(out[count_col], errors="coerce").fillna(0).clip(lower=0)
        out[count_col] = values
        counts[count_col] = values

    plays = pd.to_numeric(out["play_count"], errors="coerce").fillna(0).clip(lower=1)
    for rate, count_col in C.RATE_SOURCES.items():
        out[rate] = (counts[count_col] / plays).clip(lower=0)

    for log_col, count_col in C.LOG_SOURCES.items():
        out[log_col] = np.log1p(counts[count_col].clip(lower=0))
    return out


def add_within_group_percentiles(df: pd.DataFrame, group_col: str = "category") -> pd.DataFrame:
    """每个核心互动率在所属领域内的百分位（0-1，越大越强）。"""
    out = df.copy()
    for metric in C.CORE_RATE_FIELDS:
        out[f"{metric}_pct"] = out.groupby(group_col)[metric].rank(pct=True, method="average")
    return out


def add_quality_label(df: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """按质量指数切三档，返回 (带标签的数据, q30 阈值, q70 阈值)。"""
    out = df.copy()
    score = np.zeros(len(out), dtype=float)
    for metric, weight in C.WEIGHTS.items():
        score += out[f"{metric}_pct"].fillna(0.5).to_numpy() * weight * 100.0
    out["quality_index"] = score
    q30, q70 = np.quantile(score, C.QUALITY_QUANTILES)
    ranked = out["quality_index"].rank(method="first")
    out["quality_label"] = pd.qcut(
        ranked, q=[0.0, C.QUALITY_QUANTILES[0], C.QUALITY_QUANTILES[1], 1.0], labels=C.LABEL_ORDER
    ).astype(str)
    return out, float(q30), float(q70)


def add_domain_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """领域 one-hot（8 个已知领域），用于领域模型。"""
    out = df.copy()
    source = out["category"].astype(str) if "category" in out.columns else pd.Series("", index=out.index)
    for cat in C.CATEGORIES:
        out[f"cat_{cat}"] = (source == cat).astype(float)
    return out


def prepare_training_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """原始采集表 → 清洗 + 特征 + 领域内百分位 + 质量指数与三档标签。"""
    df = raw.drop_duplicates(subset=["bvid"]).copy()
    df["title"] = df["title"].fillna("").astype(str)
    df = df[df["title"].str.len() > 0].copy()
    df = df[pd.to_numeric(df["play_count"], errors="coerce").fillna(0) >= C.MIN_PLAY].copy()
    df = df.reset_index(drop=True)
    df = add_engineered_features(df)
    df = add_within_group_percentiles(df, group_col="category")
    df, q30, q70 = add_quality_label(df)
    return df, q30, q70


def build_feature_frame(df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """按给定列顺序输出纯数值特征矩阵（避免 sklearn 的特征名警告）。"""
    out = df.copy()
    for name in feature_names:
        if name not in out.columns:
            out[name] = 0.0
        out[name] = pd.to_numeric(out[name], errors="coerce").fillna(0.0).astype(float)
    return out[feature_names]
