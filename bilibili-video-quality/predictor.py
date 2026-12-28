# -*- coding: utf-8 -*-
"""内容质量诊断引擎：输入 BV 号或关键词 → 优质 / 达标 / 待优化（含概率、依据与建议）。

- 领域已知（8 个已采集领域）→ 领域模型（16 维：规模 2 + 效率 6 + 领域 8）
- 领域未知（其它关键词 / 无法归类的 BV）→ 通用模型（8 维：规模 2 + 效率 6）
- 关键词：实时抓取 B 站综合排序前 2 页视频，过滤播放 < 500 的噪声后逐条诊断
- 实时接口失败：已采集领域自动降级到本地快照；BV 支持本地回查

标签定义（同领域内的互动效率，与播放量高低无关）：
    质量指数 = 100 ×（0.25×点赞率分位 + 0.25×评论率分位 + 0.30×收藏率分位 + 0.20×转发率分位）
    后 30% 待优化 ｜ 中间 40% 达标 ｜ 前 30% 优质
"""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config as C
from bilibili_client import BilibiliClient, BilibiliError, clean_title, record_from_view
from features import add_engineered_features

BV_RE = re.compile(r"^BV[0-9A-Za-z]{10}$")
NOW_FMT = "%Y-%m-%d %H:%M:%S"
STRONG_PCT = 70.0
WEAK_PCT = 30.0

DRIVER_NAMES = {
    "log_like": "点赞量",
    "log_favorite": "收藏量",
    "like_rate": "点赞率",
    "comment_rate": "评论率",
    "favorite_rate": "收藏率",
    "share_rate": "转发率",
    "coin_rate": "投币率",
    "danmaku_rate": "弹幕率",
}

WEAK_ADVICE = {
    "like_rate": "点赞率偏低：把「有用 / 好看」的瞬间前置到前 3 秒，结尾明确提醒一句“觉得有用就点个赞”。",
    "comment_rate": "评论率偏低：结尾抛一个具体、好回答的问题（二选一 / 投票 / 求补充），并置顶一条引导评论。",
    "favorite_rate": "收藏率偏低：提升“值得存下来”的干货密度——清单、步骤、参数表，标题里点明“收藏级 / 合集”。",
    "share_rate": "转发率偏低：给观众一个转发理由，做成适合发给朋友或群聊的“嘴替”或实用提醒。",
    "coin_rate": "投币率偏低：强调创作成本与诚意（实测、踩坑、自制），结尾一句“投个币支持一下”。",
    "danmaku_rate": "弹幕率偏低：设计可吐槽、可接话的槽点，或抛出选择题让观众在弹幕里站队。",
}

BALANCED_ADVICE = "六项互动率都在同赛道中段：没有明显短板，可优先把点赞率或收藏率再推高一档。"

TONE = {
    "优质": "四项核心互动率都跑在同类前面，属于值得复盘和复用的内容。",
    "达标": "内容质量处在同类中游：没有硬伤，但还没有形成明显的互动优势。",
    "待优化": "互动效率落后于同类，需要优先补齐最弱的那一项指标。",
}

INDEX_TONE = {
    "优质": "已经进入同类前 30%",
    "达标": "处在同类中间 40%",
    "待优化": "落在同类后 30%",
}


class PredictionError(ValueError):
    """输入不合法或预测失败时抛出，消息可直接展示给用户。"""


def _now_text() -> str:
    return datetime.now().strftime(NOW_FMT)


def _fmt_count(value: Any) -> str:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return "0"
    if n >= 1e8:
        return f"{n / 1e8:.2f} 亿".replace(".00 ", " ")
    if n >= 1e4:
        return f"{n / 1e4:.1f} 万".replace(".0 万", " 万")
    return f"{int(round(n)):,}"


def _pct_rank(values: np.ndarray, value: float) -> float:
    """value 在参考序列中的百分位（0-100，含并列折半）。"""
    n = len(values)
    if n == 0:
        return 50.0
    less = int(np.count_nonzero(values < value))
    equal = int(np.count_nonzero(values == value))
    return float((less + 0.5 * equal) / n * 100.0)


class QualityPredictor:
    """内容质量诊断器：加载模型、实时抓取、逐条推理与解读。"""

    def __init__(self) -> None:
        if not C.MODEL_PATH.exists() or not C.METRICS_PATH.exists():
            raise PredictionError(
                "还没有训练好的模型：请先运行 python train.py（或双击 start.bat，它会自动训练）。"
            )
        self.artifact = joblib.load(C.MODEL_PATH)
        self.full_model = self.artifact["model"]
        self.generic_model = self.artifact["generic_model"]
        self.full_features: list[str] = list(self.artifact["full_features"])
        self.generic_features: list[str] = list(self.artifact["generic_features"])
        self.labels: list[str] = list(self.artifact.get("display_labels") or C.LABELS)
        self.categories: list[str] = list(self.artifact.get("categories") or C.CATEGORIES)
        self.weights: dict[str, float] = dict(self.artifact.get("weights") or C.WEIGHTS)
        thresholds = self.artifact.get("thresholds") or {}
        self.metrics: dict[str, Any] = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))
        thresholds = thresholds or self.metrics.get("thresholds") or {"q30": 38.55, "q70": 62.69}
        self.q30 = float(thresholds["q30"])
        self.q70 = float(thresholds["q70"])
        self.meta: dict[str, Any] = (
            json.loads(C.META_JSON.read_text(encoding="utf-8")) if C.META_JSON.exists() else {}
        )

        df = pd.read_csv(C.PROCESSED_CSV, encoding="utf-8-sig")
        for col in ("bvid", "title", "category", "quality_label"):
            if col in df.columns:
                df[col] = df[col].astype(str)
        self.full_df = df.reset_index(drop=True)
        self.category_refs: dict[str, pd.DataFrame] = {
            cat: self.full_df[self.full_df["category"] == cat].reset_index(drop=True)
            for cat in self.categories
            if (self.full_df["category"] == cat).any()
        }
        self.all_ref = self.full_df

        # 重要性排序（用于单条报告的“关键特征”）
        self._importance_order = [
            r["feature"] for r in self.metrics.get("full", {}).get("importance", [])
            if r.get("feature") in DRIVER_NAMES
        ]
        if not self._importance_order:
            self._importance_order = list(DRIVER_NAMES)

        # 实时客户端：低延迟 + 少量重试，保证回车后几秒内出结果
        self.client = BilibiliClient(min_interval=0.04, timeout=10, max_retries=2)
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._cache_lock = threading.RLock()

    # ------------------------------------------------------------ 元信息
    def get_meta(self) -> dict[str, Any]:
        by_cat = {cat: int((self.full_df["category"] == cat).sum()) for cat in self.categories}
        class_counts = {
            lab: int((self.full_df["quality_label"] == lab).sum()) for lab in self.labels
        }
        examples = []
        for tag, bvid in C.EXAMPLE_BVS:
            row = self.full_df[self.full_df["bvid"] == bvid]
            examples.append({
                "tag": tag,
                "bvid": bvid,
                "title": str(row.iloc[0]["title"]) if not row.empty else "",
                "play_count": int(row.iloc[0]["play_count"]) if not row.empty else 0,
                "label": str(row.iloc[0]["quality_label"]) if not row.empty else tag,
                "quality_index": round(float(row.iloc[0]["quality_index"]), 1) if not row.empty else 0.0,
            })
        return {
            "ok": True,
            "default_keyword": C.DEFAULT_KEYWORD,
            "categories": self.categories,
            "labels": self.labels,
            "weights": [
                {"key": key, "name": C.RATE_NAMES[key], "weight": float(weight)}
                for key, weight in self.weights.items()
            ],
            "thresholds": {"q30": round(self.q30, 2), "q70": round(self.q70, 2)},
            "example_bvs": examples,
            "feature_groups": [
                {
                    "name": "互动规模",
                    "tag": "SCALE",
                    "desc": "2 维：点赞量、收藏量的 log1p 计数",
                    "items": [{"key": k, "name": DRIVER_NAMES[k]} for k in C.SCALE_FEATURES],
                },
                {
                    "name": "互动效率",
                    "tag": "RATE",
                    "desc": "6 维：计数 ÷ 播放量，观众有多愿意互动",
                    "items": [{"key": k, "name": DRIVER_NAMES[k]} for k in C.RATE_FEATURES],
                },
                {
                    "name": "领域校准",
                    "tag": "DOMAIN",
                    "desc": "8 维：领域 one-hot，仅领域模型使用；通用模型为 8 维",
                    "items": [{"key": f"cat_{c}", "name": c} for c in self.categories],
                },
            ],
            "live_pages": C.LIVE_PAGES,
            "live_min_play": C.LIVE_MIN_PLAY,
            "cache_seconds": C.LIVE_CACHE_SECONDS,
            "dataset": {
                "total": int(len(self.full_df)),
                "by_category": by_cat,
                "class_counts": class_counts,
                "play_min": int(self.full_df["play_count"].min()),
                "play_max": int(self.full_df["play_count"].max()),
            },
            "model": {
                "full_name": self.artifact.get("model_name", ""),
                "generic_name": self.artifact.get("generic_model_name", ""),
                "trained_at": self.artifact.get("trained_at", ""),
            },
            "metrics": self.metrics,
        }

    # ------------------------------------------------------------ 单条推理
    def _classify(self, row: pd.Series, domain: str | None) -> tuple[str, dict[str, float], str]:
        if domain and domain in self.category_refs:
            values = {}
            for feat in self.full_features:
                if feat.startswith("cat_"):
                    values[feat] = 1.0 if feat == f"cat_{domain}" else 0.0
                else:
                    values[feat] = float(row.get(feat, 0.0) or 0.0)
            cols = self.full_features
            frame = pd.DataFrame([[values[c] for c in cols]], columns=cols)
            model = self.full_model
            model_used = f"领域模型 · {domain}"
        else:
            cols = self.generic_features
            frame = pd.DataFrame([[float(row.get(c, 0.0) or 0.0) for c in cols]], columns=cols)
            model = self.generic_model
            model_used = "通用模型"
        raw = model.predict_proba(frame)[0]
        probs = {lab: 0.0 for lab in self.labels}
        for cls, prob in zip(model.classes_, raw):
            probs[str(cls)] = float(prob)
        label = max(self.labels, key=lambda lab: probs.get(lab, 0.0))
        return label, probs, model_used

    def _metric_profile(self, row: pd.Series, ref: pd.DataFrame) -> list[dict[str, Any]]:
        profile = []
        for key in C.RATE_ORDER:
            value = float(row.get(key, 0.0) or 0.0)
            pct = _pct_rank(ref[key].to_numpy(dtype=float), value)
            level = "high" if pct >= STRONG_PCT else ("low" if pct <= WEAK_PCT else "mid")
            profile.append({
                "key": key,
                "name": C.RATE_NAMES[key],
                "value": round(value, 6),
                "text": f"{value * 100:.2f}%",
                "pct": round(pct, 1),
                "level": level,
            })
        return profile

    def _quality_index(self, row: pd.Series, ref: pd.DataFrame) -> tuple[float, str]:
        """按参考样本的领域内百分位算质量指数（0-100），并给出公式档位。"""
        score = 0.0
        for key, weight in self.weights.items():
            pct = _pct_rank(ref[key].to_numpy(dtype=float), float(row.get(key, 0.0) or 0.0))
            score += float(weight) * pct
        score = round(score, 1)
        if score >= self.q70:
            grade = "优质"
        elif score >= self.q30:
            grade = "达标"
        else:
            grade = "待优化"
        return score, grade

    def _next_grade(self, score: float) -> dict[str, Any] | None:
        if score < self.q30:
            target, threshold = "达标", self.q30
        elif score < self.q70:
            target, threshold = "优质", self.q70
        else:
            return None
        gap = max(0.0, threshold - score)
        return {
            "target": target,
            "threshold": round(threshold, 2),
            "gap": round(gap, 1),
            "text": f"距「{target}」线（质量分 {threshold:.1f}）还差 {gap:.1f} 分",
        }

    def _drivers(self, row: pd.Series, ref: pd.DataFrame) -> list[dict[str, Any]]:
        """按全局重要性排序，挑 4 个特征与同类中位数对比，解释模型为什么这么判。"""
        out = []
        for key in self._importance_order:
            if len(out) >= 4:
                break
            if key in C.LOG_SOURCES:
                count_col = C.LOG_SOURCES[key]
                value = float(row.get(count_col, 0.0) or 0.0)
                ref_values = ref[count_col].astype(float).to_numpy()
                value_text = _fmt_count(value)
                median_text = _fmt_count(float(ref[count_col].median()))
            elif key in C.RATE_SOURCES:
                value = float(row.get(key, 0.0) or 0.0)
                ref_values = ref[key].astype(float).to_numpy()
                value_text = f"{value * 100:.2f}%"
                median_text = f"{float(ref[key].median()) * 100:.2f}%"
            else:
                continue
            pct = _pct_rank(ref_values, value)
            out.append({
                "key": key,
                "name": DRIVER_NAMES[key],
                "value": round(value, 4),
                "value_text": value_text,
                "median_text": median_text,
                "pct": round(pct, 1),
                "direction": "up" if pct >= 50 else "down",
            })
        return out

    @staticmethod
    def _reference_info(kind: str, name: str, size: int) -> dict[str, Any]:
        return {"type": kind, "name": name, "size": int(size)}

    def _row_to_result(
        self, row: pd.Series, ref: pd.DataFrame, reference: dict[str, Any], domain: str | None
    ) -> dict[str, Any]:
        label, probs, model_used = self._classify(row, domain)
        top_prob = float(probs.get(label, 0.0))
        score, index_grade = self._quality_index(row, ref)
        next_grade = self._next_grade(score)
        metrics = self._metric_profile(row, ref)
        drivers = self._drivers(row, ref)

        strengths = sorted(
            [m for m in metrics if m["level"] == "high"], key=lambda m: m["pct"], reverse=True
        )[:3]
        weaknesses = sorted(
            [m for m in metrics if m["level"] == "low"], key=lambda m: m["pct"]
        )[:3]
        actions = [
            {"metric": m["name"], "key": m["key"], "text": WEAK_ADVICE.get(m["key"], "")}
            for m in weaknesses[:2]
        ]
        if not actions:
            best = max(metrics, key=lambda m: m["pct"])
            actions = [{"metric": best["name"], "key": best["key"], "text": BALANCED_ADVICE}]

        play = int(row.get("play_count", 0) or 0)
        ref_scope = "同类" if domain else "全量样本"
        verdict = (
            f"模型预测这条视频的内容质量为「{label}」，三分类概率 {top_prob * 100:.1f}%。"
            f"按{ref_scope}口径的互动质量指数 {score:.1f}，{INDEX_TONE[index_grade]}（{index_grade}区间）—— {TONE[label]}"
        )

        domain_display = domain or str(row.get("category") or "").strip()
        if not domain_display or domain_display in ("nan", "None"):
            domain_display = "未识别领域"

        return {
            "bvid": str(row.get("bvid") or ""),
            "title": str(row.get("title") or ""),
            "author": str(row.get("author") or ""),
            "cover_url": str(row.get("cover_url") or ""),
            "source_url": str(row.get("source_url") or ""),
            "category": domain_display,
            "domain": domain,
            "duration_sec": int(row.get("duration_sec", 0) or 0),
            "publish_time": str(row.get("publish_time") or ""),
            "play_count": play,
            "like_count": int(row.get("like_count", 0) or 0),
            "reply_count": int(row.get("reply_count", 0) or 0),
            "favorite_count": int(row.get("favorite_count", 0) or 0),
            "coin_count": int(row.get("coin_count", 0) or 0),
            "share_count": int(row.get("share_count", 0) or 0),
            "danmaku_count": int(row.get("danmaku_count", 0) or 0),
            "rates": {key: round(float(row.get(key, 0.0) or 0.0), 6) for key in C.RATE_ORDER},
            "label": label,
            "top_prob": round(top_prob, 4),
            "probs": {lab: round(float(probs.get(lab, 0.0)), 4) for lab in self.labels},
            "model_used": model_used,
            "quality_index": score,
            "index_grade": index_grade,
            "next_grade": next_grade,
            "metrics": metrics,
            "drivers": drivers,
            "strengths": [
                {"key": m["key"], "name": m["name"], "text": f"{m['name']} {m['text']}，排同类前 {max(1, round(100 - m['pct']))}%"}
                for m in strengths
            ],
            "weaknesses": [
                {"key": m["key"], "name": m["name"], "text": f"{m['name']} {m['text']}，排同类后 {max(1, round(m['pct']))}%"}
                for m in weaknesses
            ],
            "actions": actions,
            "verdict": verdict,
            "reference": reference,
            "warning": None,
            "cached": False,
        }

    # ------------------------------------------------------------ 关键词汇总
    def _summarize(self, videos: list[dict[str, Any]], query: str) -> dict[str, Any]:
        total = len(videos)
        counts = {lab: 0 for lab in self.labels}
        for item in videos:
            counts[item["label"]] = counts.get(item["label"], 0) + 1
        shares = {lab: round(counts[lab] / total, 4) if total else 0.0 for lab in self.labels}
        order = {lab: len(self.labels) - 1 - i for i, lab in enumerate(self.labels)}  # 优质 2 > 达标 1 > 待优化 0
        ranked = sorted(
            videos, key=lambda v: (order.get(v["label"], 0), v["top_prob"], v["quality_index"]), reverse=True
        )
        top_candidates = [
            {
                "bvid": v["bvid"],
                "title": v["title"],
                "author": v["author"],
                "label": v["label"],
                "prob": round(v["top_prob"], 4),
                "quality_index": v["quality_index"],
                "play_count": v["play_count"],
            }
            for v in ranked[:3]
        ]
        parts = [
            f"「{query}」当前抓到的 {total} 条视频里，模型预测："
            + "、".join(f"{lab} {counts[lab]} 条（{shares[lab] * 100:.1f}%）" for lab in self.labels)
            + "。"
        ]
        if top_candidates:
            first = top_candidates[0]
            parts.append(
                f"模型最看好的是《{first['title'][:28]}》：预测「{first['label']}」，概率 {first['prob'] * 100:.1f}%"
                f"（质量指数 {first['quality_index']:.1f}，当前 {_fmt_count(first['play_count'])}播放）。"
            )
        if counts.get("优质", 0) == 0:
            parts.append("这批样本里没有优质视频——可能只是综合排序前几页的偶然结果，可以点「刷新」重抓一次。")
        return {
            "total": total,
            "counts": counts,
            "shares": shares,
            "top_candidates": top_candidates,
            "avg_play": int(np.mean([v["play_count"] for v in videos])) if videos else 0,
            "avg_quality": round(float(np.mean([v["quality_index"] for v in videos])), 1) if videos else 0.0,
            "insight": "".join(parts),
        }

    # ------------------------------------------------------------ 缓存
    def _cache_get(self, key: str) -> dict[str, Any] | None:
        with self._cache_lock:
            item = self._cache.get(key)
            if not item:
                return None
            ts, payload = item
            if time.time() - ts > C.LIVE_CACHE_SECONDS:
                self._cache.pop(key, None)
                return None
            copied = json.loads(json.dumps(payload, ensure_ascii=False))
            copied["cached"] = True
            return copied

    def _cache_set(self, key: str, payload: dict[str, Any]) -> None:
        with self._cache_lock:
            self._cache[key] = (time.time(), json.loads(json.dumps(payload, ensure_ascii=False)))
            if len(self._cache) > 60:
                oldest = sorted(self._cache.items(), key=lambda kv: kv[1][0])[:20]
                for k, _ in oldest:
                    self._cache.pop(k, None)

    # ------------------------------------------------------------ 实时抓取
    def _fetch_live_keyword(self, keyword: str) -> list[dict[str, Any]]:
        items: list[tuple[dict[str, Any], int]] = []
        seen: set[str] = set()
        for page in range(1, C.LIVE_PAGES + 1):
            page_items = self.client.search_page(keyword, page=page, order="totalrank")
            if not page_items:
                break
            for idx, item in enumerate(page_items, start=1):
                bvid = str(item.get("bvid") or "").strip()
                if not bvid or bvid in seen:
                    continue
                if item.get("type") not in (None, "video"):
                    continue
                if item.get("is_pay") or item.get("is_charge_video"):
                    continue
                seen.add(bvid)
                items.append((item, (page - 1) * 20 + idx))
        if not items:
            raise BilibiliError("B站搜索没有返回可用视频")
        views, _ = self.client.get_videos([str(it["bvid"]) for it, _ in items], workers=C.DETAIL_WORKERS)
        records: list[dict[str, Any]] = []
        for item, rank in items:
            view = views.get(str(item["bvid"]))
            if not view:
                continue
            record = record_from_view(
                view,
                category=keyword,
                source_keyword=keyword,
                search_item=item,
                search_order="totalrank",
                search_rank=rank,
            )
            if not record["title"] or record["play_count"] < C.LIVE_MIN_PLAY:
                continue
            records.append(record)
        if not records:
            raise BilibiliError("B站返回的视频均无有效互动数据")
        return records

    def _diagnose_keyword_live(self, keyword: str, from_cache: bool = False) -> dict[str, Any]:
        records = self._fetch_live_keyword(keyword)
        live_df = add_engineered_features(pd.DataFrame(records))
        domain = keyword if keyword in self.category_refs else None
        if domain:
            ref = self.category_refs[domain]
            reference = self._reference_info("training", f"「{domain}」训练集 400 条", len(ref))
        else:
            ref = self.all_ref
            reference = self._reference_info("all", f"全量训练集 {len(ref)} 条（通用模型）", len(ref))
        videos = [self._row_to_result(row, ref, reference, domain) for _, row in live_df.iterrows()]
        summary = self._summarize(videos, keyword)
        payload = {
            "ok": True,
            "query": keyword,
            "mode": "keyword",
            "source": "bilibili_live",
            "fetched_at": _now_text(),
            "reference": reference,
            "summary": summary,
            "videos": videos,
            "warning": None,
            "cached": False,
        }
        if not from_cache:
            self._cache_set(f"kw:{keyword}", payload)
        return payload

    def _diagnose_keyword_fallback(self, keyword: str, reason: str) -> dict[str, Any]:
        if keyword not in self.category_refs:
            raise PredictionError(
                f"B站实时接口暂时不可用（{reason[:60]}），且「{keyword}」不在本地已采集的 8 个领域里，无法离线诊断。"
                f"请稍后重试，或先用这 8 个领域：{'、'.join(C.CATEGORIES)}。"
            )
        ref = self.category_refs[keyword]
        sample = ref.sort_values("search_rank").head(24).reset_index(drop=True)
        reference = self._reference_info("training", f"「{keyword}」训练集 400 条", len(ref))
        videos = [self._row_to_result(row, ref, reference, keyword) for _, row in sample.iterrows()]
        summary = self._summarize(videos, keyword)
        return {
            "ok": True,
            "query": keyword,
            "mode": "keyword",
            "source": "dataset_fallback",
            "fetched_at": _now_text(),
            "reference": reference,
            "summary": summary,
            "videos": videos,
            "warning": (
                f"B站实时接口暂时不可用（{reason[:80]}），已自动切换为本地采集的「{keyword}」样本"
                f"（综合排序前 {len(videos)} 条，非实时数据）。"
            ),
            "cached": False,
        }

    # ------------------------------------------------------------ 对外：关键词
    def diagnose_keyword(self, keyword: str, force_refresh: bool = False) -> dict[str, Any]:
        keyword = re.sub(r"\s+", " ", str(keyword or "")).strip()
        if not keyword:
            raise PredictionError("请输入 BV 号或关键词，例如：BV1cgCMzDEoL、美食、数码。")
        if len(keyword) > 40:
            raise PredictionError("输入太长了：关键词请控制在 40 个字符以内。")
        cache_key = f"kw:{keyword}"
        if not force_refresh:
            cached = self._cache_get(cache_key)
            if cached:
                return cached
        try:
            return self._diagnose_keyword_live(keyword)
        except BilibiliError as exc:
            return self._diagnose_keyword_fallback(keyword, str(exc))

    # ------------------------------------------------------------ 对外：单视频
    def _infer_domain(self, bvid: str, view: dict[str, Any] | None = None) -> str | None:
        local = self.full_df[self.full_df["bvid"] == bvid]
        if not local.empty:
            local_category = str(local.iloc[0].get("category", ""))
            if local_category in self.category_refs:
                return local_category
        candidates: list[str] = []
        if view:
            candidates.append(str(view.get("tname") or "").strip())
        try:
            for item in self.client.search_page(bvid, page=1, order="totalrank"):
                if str(item.get("bvid") or "") == bvid:
                    candidates.append(clean_title(item.get("typename") or ""))
                    break
        except Exception:
            pass
        for name in candidates:
            if name in self.category_refs:
                return name
        return None

    def diagnose_bv(self, bvid: str, force_refresh: bool = False) -> dict[str, Any]:
        bvid = str(bvid or "").strip()
        if not BV_RE.match(bvid):
            raise PredictionError("BV 号格式应为 BV 开头 + 10 位字母数字（区分大小写），例如 BV1cgCMzDEoL。")
        cache_key = f"bv:{bvid}"
        if not force_refresh:
            cached = self._cache_get(cache_key)
            if cached:
                return cached

        live_error = ""
        view: dict[str, Any] | None = None
        try:
            view = self.client.get_video(bvid)
            if view is None:
                live_error = "视频不存在、已下架或不可见"
        except BilibiliError as exc:
            live_error = str(exc)

        if view is not None:
            domain = self._infer_domain(bvid, view)
            record = record_from_view(
                view,
                category=domain or "未识别领域",
                source_keyword=bvid,
                collected_at=_now_text(),
            )
            if not record["title"]:
                record["title"] = f"B站视频 {bvid}"
            live_df = add_engineered_features(pd.DataFrame([record]))
            if domain:
                ref = self.category_refs[domain]
                reference = self._reference_info("training", f"「{domain}」训练集 400 条", len(ref))
            else:
                ref = self.all_ref
                reference = self._reference_info("all", f"全量训练集 {len(ref)} 条（通用模型）", len(ref))
            result = self._row_to_result(live_df.iloc[0], ref, reference, domain)
            payload = {
                "ok": True,
                "query": bvid,
                "mode": "video",
                "source": "bilibili_live",
                "fetched_at": _now_text(),
                "reference": reference,
                "summary": None,
                "videos": [result],
                "warning": None,
                "cached": False,
            }
            self._cache_set(cache_key, payload)
            return payload

        # 实时失败：尝试从本地已采集数据中回查
        local = self.full_df[self.full_df["bvid"] == bvid]
        if not local.empty:
            row = local.iloc[0]
            local_cat = str(row.get("category", ""))
            domain = local_cat if local_cat in self.category_refs else None
            ref = self.category_refs[domain] if domain else self.all_ref
            reference = (
                self._reference_info("training", f"「{domain}」训练集 400 条", len(ref))
                if domain
                else self._reference_info("all", f"全量训练集 {len(ref)} 条（通用模型）", len(ref))
            )
            result = self._row_to_result(row, ref, reference, domain)
            warning = f"B站实时接口暂时不可用（{live_error[:80]}），已从本地采集快照读取这条视频（非实时数据）。"
            result["warning"] = warning
            return {
                "ok": True,
                "query": bvid,
                "mode": "video",
                "source": "dataset_fallback",
                "fetched_at": _now_text(),
                "reference": reference,
                "summary": None,
                "videos": [result],
                "warning": warning,
                "cached": False,
            }
        raise PredictionError(
            f"没有找到视频 {bvid}：{live_error or 'B站未返回该视频'}。请检查 BV 号是否正确（示例：BV1cgCMzDEoL）。"
        )

    # ------------------------------------------------------------ 发布后回填复判
    def diagnose_draft(self, data: dict[str, Any], prescreen_label: str = "") -> dict[str, Any]:
        """第二段：把刚发布视频的早期互动数据填回来，用正式质量模型复判。

        data 需要：domain（可选，已采集领域之一）、title（可选）、duration_sec（可选）、
        publish_at（可选）、play_count（≥1）、like_count / reply_count / favorite_count /
        share_count / coin_count / danmaku_count（可缺省为 0）。
        """
        warnings_list: list[str] = []

        def _int(name: str, default: int = 0) -> int:
            raw = data.get(name, default)
            if raw in (None, ""):
                return default
            try:
                val = int(round(float(raw)))
            except (TypeError, ValueError):
                raise PredictionError(f"「{name}」需要填写非负整数。")
            if val < 0:
                raise PredictionError(f"「{name}」不能是负数。")
            return val

        play = _int("play_count")
        if play < 1:
            raise PredictionError("回填复判至少需要「播放量」≥ 1（其余互动数据没有就填 0）。")
        like = _int("like_count")
        reply = _int("reply_count")
        favorite = _int("favorite_count")
        share = _int("share_count")
        coin = _int("coin_count")
        danmaku = _int("danmaku_count")
        for name, val in (("点赞", like), ("评论", reply), ("收藏", favorite), ("转发", share), ("投币", coin), ("弹幕", danmaku)):
            if val > play * 50 + 100000:
                raise PredictionError(f"「{name}」{val:,} 比播放量 {play:,} 大太多，请检查是否填错。")
        if play < 50:
            warnings_list.append(f"播放量只有 {play:,}，样本太小、早期数据波动大，复判结果仅作参考。")
        domain_raw = str(data.get("domain") or "").strip()
        domain = domain_raw if domain_raw in self.category_refs else None
        if domain_raw and domain is None:
            warnings_list.append(f"「{domain_raw}」不在 8 个已采集领域里，已按通用模型（全量 3,200 条基准）复判。")
        title = re.sub(r"\s+", " ", str(data.get("title") or "")).strip()[:120] or "（未填写标题的草稿视频）"
        try:
            duration_sec = max(0, int(round(float(data.get("duration_sec") or 0))))
        except (TypeError, ValueError):
            duration_sec = 0
        publish_at = str(data.get("publish_at") or "").strip()[:32]

        record = {
            "bvid": "",
            "title": title,
            "author": "",
            "cover_url": "",
            "source_url": "",
            "category": domain or domain_raw or "未识别领域",
            "duration_sec": duration_sec,
            "publish_time": publish_at,
            "play_count": play,
            "like_count": like,
            "reply_count": reply,
            "favorite_count": favorite,
            "coin_count": coin,
            "share_count": share,
            "danmaku_count": danmaku,
        }
        draft_df = add_engineered_features(pd.DataFrame([record]))
        if domain:
            ref = self.category_refs[domain]
            reference = self._reference_info("training", f"「{domain}」训练集 {len(ref)} 条", len(ref))
        else:
            ref = self.all_ref
            reference = self._reference_info("all", f"全量训练集 {len(ref)} 条（通用模型）", len(ref))
        result = self._row_to_result(draft_df.iloc[0], ref, reference, domain)
        result["bvid"] = ""
        result["author"] = "刚发布（回填数据复判）"
        result["source_url"] = ""
        result["cover_url"] = ""

        previous = str(prescreen_label or "").strip() or None
        if previous and previous in self.labels:
            consistent = previous == result["label"]
            if consistent:
                note = f"发布前分流「{previous}」→ 发布后复判「{result['label']}」，两段一致。"
            else:
                # labels 是从高到低（优质 → 达标 → 待优化），下标越小档位越高
                gap = self.labels.index(result["label"]) - self.labels.index(previous)
                direction = "高于" if gap < 0 else "低于"
                note = (
                    f"发布前分流「{previous}」→ 发布后复判「{result['label']}」，实际质量{direction}发布前判断；"
                    "发布前模型本就是低置信分流，以正式模型的复判为准。"
                )
        else:
            consistent = None
            note = f"发布后复判为「{result['label']}」，质量指数 {result['quality_index']}。"
        warning = " ".join(warnings_list) if warnings_list else None
        return {
            "ok": True,
            "query": title,
            "mode": "recheck",
            "stage": "recheck",
            "source": "manual_early_data",
            "fetched_at": _now_text(),
            "reference": reference,
            "summary": None,
            "videos": [result],
            "warning": warning,
            "cached": False,
            "prescreen": {"label": previous, "consistent": consistent, "note": note},
        }

    # ------------------------------------------------------------ 统一入口
    def diagnose(self, query: str, force_refresh: bool = False) -> dict[str, Any]:
        text = str(query or "").strip()
        if not text:
            raise PredictionError("请输入 BV 号或关键词，例如：BV1cgCMzDEoL、美食、数码。")
        # 容忍小写 bv 前缀；后半段区分大小写，原样保留
        if text[:2].lower() == "bv":
            if re.fullmatch(r"[0-9A-Za-z]{10}", text[2:]):
                text = "BV" + text[2:]
            else:
                raise PredictionError("BV 号格式应为 BV 开头 + 10 位字母数字（区分大小写），例如 BV1cgCMzDEoL。")
        if BV_RE.match(text):
            return self.diagnose_bv(text, force_refresh=force_refresh)
        return self.diagnose_keyword(text, force_refresh=force_refresh)
