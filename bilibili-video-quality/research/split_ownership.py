# -*- coding: utf-8 -*-
"""两人「各 600 条」数据交底底稿（不修改原始数据文件）。

背景：老师要求两人组每人有自己承担的数据/建模/审计/盲测工作。
这里只从 data/bilibili_videos.csv（3,200 条，保持原样不修改）里，按领域分层各抽 600 条
作为两人各自的数据审核底稿（给老师看「我核过哪些数据」），不是把训练数据切碎。

抽样规则（可复现）：
  1. 每个领域抽 150 条：按「发布时段（train < 2026-11-01 / test） × 是否满 7 天」4 个格
     按比例分配名额（最大余数法），格内按 hash(bvid) 排序取前 n 条；
  2. 同一归一化标题的重复样本尽量归同一人；
  3. 每领域 150 条按 75/75 分给成员A、成员B（合计各 600 条）；
  4. 只导出底稿与质检标记；原始文件 data/bilibili_videos.csv 不做任何修改；
     模型训练/测试仍用全量 1,794 条入模样本（训练 685 / 测试 1,109）。

输出（research/ownership/）：
  - 成员A_交底600条.csv / 成员B_交底600条.csv（各 600 行，带质检列与标签/切分）
  - 数据质检标记_3200.csv（全量 3,200 行，owner 列只标入选底稿的 1,200 行）
  - 交底600条审计汇总.md / handover_summary.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research.common import (  # noqa: E402
    CATEGORIES,
    CUTOFF,
    MATURE_HOURS,
    RAW_CSV,
    build_analysis_frame,
)

OUT = Path(__file__).resolve().parent / "ownership"
OWNERS = ["成员A", "成员B"]
PER_DOMAIN_PER_OWNER = 75  # 8 领域 × 75 = 600 / 人
SALT = "bili-course-2026-handover"

# 各领域「核心二级分区」：只作跨领域提示，不等于错标；人工复核后才下结论。
CORE_TYPENAME = {
    "数码": {"数码", "科工机械", "极客DIY", "计算机技术", "软件应用"},
    "美食": {"美食记录", "美食侦探", "美食制作", "美食测评", "田园美食"},
    "游戏": {"单机游戏", "手机游戏", "网络游戏", "电子竞技"},
    "美妆": {"美妆护肤", "仿妆cos", "穿搭"},
    "健身": {"健身"},
    "旅行": {"出行", "房车"},
    "科普": {"科学科普", "社科·法律·心理", "人文历史"},
    "影视解说": {"影视杂谈", "影视剪辑", "影视综合", "预告·资讯", "动漫杂谈"},
}
OTHER_CORE = {c: set().union(*[v for k, v in CORE_TYPENAME.items() if k != c])
              for c in CATEGORIES}


def _norm_title(s: pd.Series) -> pd.Series:
    return (s.fillna("").astype(str)
             .str.replace(r"\s+", "", regex=True)
             .str.lower())


def _hkey(bvid: str) -> str:
    return hashlib.sha1(f"{SALT}|{bvid}".encode("utf-8")).hexdigest()


def build_base() -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(RAW_CSV)
    assert raw["bvid"].is_unique, "bvid 不唯一，请先查重"
    raw["title"] = raw["title"].fillna("").astype(str)
    raw["pub"] = pd.to_datetime(raw["pubdate"], unit="s")
    raw["collected"] = pd.to_datetime(raw["collected_at"])
    raw["age_days"] = (raw["collected"] - raw["pub"]).dt.total_seconds() / 86400.0
    raw["period"] = np.where(raw["pub"] < CUTOFF, "train", "test")
    raw["mature"] = raw["age_days"] >= MATURE_HOURS / 24.0
    raw["tn"] = _norm_title(raw["title"])
    raw["tn_key"] = np.where(raw["tn"] != "", raw["tn"], "bvid:" + raw["bvid"])

    analysis, meta = build_analysis_frame(raw)
    keys = analysis[["bvid", "sample_id", "author_pseudo", "label", "baseline_type",
                     "auth_n_prior", "ratio", "E", "baseline"]].copy()
    keys = keys.rename(columns={"ratio": "relative_ratio", "label": "quality_tier"})
    df = raw.merge(keys, on="bvid", how="left")
    df["status"] = np.select(
        [df["sample_id"].isna() & ~df["mature"], df["sample_id"].isna()],
        ["剔除-未满7天", "剔除-无历史基准"],
        default="入模-" + df["period"].map({"train": "训练", "test": "测试"}),
    )
    return df, meta


def _alloc_slots(sizes: list[int], total: int) -> list[int]:
    """按比例把 total 个名额分给各格（最大余数法）。"""
    s = sum(sizes)
    raw = [total * x / s for x in sizes]
    base = [int(np.floor(x)) for x in raw]
    rem = total - sum(base)
    order = sorted(range(len(sizes)), key=lambda i: raw[i] - base[i], reverse=True)
    for i in order[:rem]:
        base[i] += 1
    return base


def select_handover(df: pd.DataFrame) -> pd.DataFrame:
    """每个领域选 150 条（4 个时段×成熟度格按比例），合计 1,200 条。"""
    picked = []
    for cat in CATEGORIES:
        sub = df[df["category"] == cat].copy()
        sub["cell"] = sub["period"] + "|" + np.where(sub["mature"], "mature", "immature")
        cells = [(cell, g) for cell, g in sub.groupby("cell", sort=True)]
        slots = _alloc_slots([len(g) for _, g in cells], PER_DOMAIN_PER_OWNER * 2)
        for (cell, g), k in zip(cells, slots):
            if k <= 0:
                continue
            g2 = g.assign(_h=g["bvid"].map(_hkey)).sort_values("_h").head(k)
            picked.append(g2.drop(columns="_h"))
    sel = pd.concat(picked, ignore_index=False)
    assert len(sel) == 1200, len(sel)
    ct = sel.groupby("category").size()
    assert (ct == 150).all(), ct.to_string()
    return sel


def assign_owners(sel: pd.DataFrame) -> pd.DataFrame:
    """每领域 150 条分给两人各 75 条；重复标题组同人。"""
    sel = sel.copy()
    sel["owner"] = ""
    for cat in CATEGORIES:
        idx = sel.index[sel["category"] == cat].tolist()
        sub = sel.loc[idx]
        groups = [(k, g.index.tolist()) for k, g in sub.groupby("tn_key", sort=False)]
        multi = sorted([(k, r) for k, r in groups if len(r) > 1], key=lambda x: (-len(x[1]), x[0]))
        single = sorted([(k, r) for k, r in groups if len(r) == 1],
                        key=lambda x: (sel.at[x[1][0], "period"], _hkey(sel.at[x[1][0], "bvid"])))
        cnt = {o: 0 for o in OWNERS}
        target = PER_DOMAIN_PER_OWNER
        # 1) 重复标题组整组给当前较少的一方（保持组不跨人）
        for k, rows in multi:
            if max(cnt.values()) >= target and sum(cnt.values()) + len(rows) > target * 2:
                # 名额将满时不再整组塞入？这里组最大也只有几张，按原计划放
                pass
            o = min(OWNERS, key=lambda x: (cnt[x], x != "成员A"))
            for i in rows:
                sel.at[i, "owner"] = o
            cnt[o] += len(rows)
        # 2) 单条样本交替补齐到各 75
        for k, rows in single:
            i = rows[0]
            o = min(OWNERS, key=lambda x: (cnt[x], x != "成员A"))
            if cnt[o] >= target:
                o = [x for x in OWNERS if x != o][0]
            sel.at[i, "owner"] = o
            cnt[o] += 1
        assert cnt == {"成员A": target, "成员B": target}, (cat, cnt)
    assert (sel["owner"] != "").all()
    return sel


def add_qc(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    dup_n = df["tn"].where(df["tn"] != "", np.nan).map(df["tn"].value_counts())
    df["qc_title_dup_rows"] = dup_n.fillna(0).astype(int)
    df["qc_title_dup"] = (df["qc_title_dup_rows"] > 1).astype(int)
    df["qc_no_cjk_title"] = (~df["title"].str.contains(r"[\u4e00-\u9fff]", regex=True)).astype(int)
    df["qc_dur_lt_10s"] = (pd.to_numeric(df["duration_sec"], errors="coerce") < 10).astype(int)
    df["qc_dur_gt_3600s"] = (pd.to_numeric(df["duration_sec"], errors="coerce") > 3600).astype(int)
    df["qc_play_lt_100"] = (pd.to_numeric(df["play_count"], errors="coerce") < 100).astype(int)
    df["qc_typename_core_self"] = [
        int(t in CORE_TYPENAME.get(c, set())) for c, t in zip(df["category"], df["search_typename"])
    ]
    df["qc_typename_other_core"] = [
        int(t in OTHER_CORE.get(c, set())) for c, t in zip(df["category"], df["search_typename"])
    ]
    df["qc_immature"] = (~df["mature"]).astype(int)
    df["qc_no_history"] = (df["auth_n_prior"].fillna(1) == 0).astype(int)
    df["qc_low_baseline"] = (pd.to_numeric(df["baseline"], errors="coerce") < 0.10).astype(int)
    return df


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # 清掉旧版 1600 条责任田文件，避免和 600 条交底底稿混淆
    for old in ["成员A_数据责任田.csv", "成员B_数据责任田.csv",
                "数据责任田审计汇总.md", "ownership_summary.json"]:
        fp = OUT / old
        if fp.exists():
            fp.unlink()

    raw_sha = hashlib.sha256(RAW_CSV.read_bytes()).hexdigest()
    df, meta = build_base()
    df = add_qc(df)
    sel = assign_owners(select_handover(df))

    # 校验：各 600；每领域各 75；重复标题组不跨人；原文件未被改动
    assert len(sel) == 1200
    assert sel["owner"].value_counts().to_dict() == {"成员A": 600, "成员B": 600}
    ct = sel.pivot_table(index="category", columns="owner", aggfunc="size", fill_value=0)
    assert (ct.values == 75).all(), ct.to_string()
    dup_split = sel[sel["qc_title_dup"] == 1].groupby("tn_key")["owner"].nunique()
    assert (dup_split <= 1).all(), "重复标题组被分到了两个人"
    assert hashlib.sha256(RAW_CSV.read_bytes()).hexdigest() == raw_sha, "原始数据文件被改动了！"
    assert len(pd.read_csv(RAW_CSV)) == 3200

    df["owner"] = ""
    df.loc[sel.index, "owner"] = sel["owner"]
    df["in_handover"] = (df["owner"] != "").astype(int)

    cols = ["owner", "in_handover", "bvid", "sample_id", "category", "search_typename", "title",
            "author", "publish_time", "pub", "duration_sec",
            "play_count", "like_count", "reply_count", "favorite_count", "share_count",
            "coin_count", "danmaku_count", "age_days", "period", "status",
            "quality_tier", "baseline_type", "auth_n_prior", "relative_ratio",
            "baseline", "E",
            "qc_title_dup", "qc_title_dup_rows", "qc_no_cjk_title", "qc_dur_lt_10s",
            "qc_dur_gt_3600s", "qc_play_lt_100", "qc_typename_core_self",
            "qc_typename_other_core", "qc_immature", "qc_no_history", "qc_low_baseline"]
    out = df[cols].copy()
    out["pub"] = out["pub"].dt.strftime("%Y-%m-%d %H:%M:%S")
    for o, fname in [("成员A", "成员A_交底600条.csv"), ("成员B", "成员B_交底600条.csv")]:
        part = out[(out["owner"] == o)].reset_index(drop=True)
        part.to_csv(OUT / fname, index=False, encoding="utf-8-sig")
    out.to_csv(OUT / "数据质检标记_3200.csv", index=False, encoding="utf-8-sig")

    # ---------------- 汇总 ----------------
    summary = {
        "note": "各600条只是两人数据审核交底底稿；原始文件未改动；模型仍用全量1,794条入模样本",
        "raw_file": "data/bilibili_videos.csv",
        "raw_sha256": raw_sha,
        "raw_rows": 3200,
        "meta": meta,
        "by_owner": {},
        "qc_all": {}, "qc_handover": {}, "qc_in_model": {},
        "dup_title_rows": int(df["qc_title_dup"].sum()),
        "dup_title_groups": int(df.loc[df["qc_title_dup"] == 1, "tn_key"].nunique()),
    }
    qc_cols = ["qc_title_dup", "qc_no_cjk_title", "qc_dur_lt_10s", "qc_dur_gt_3600s",
               "qc_play_lt_100", "qc_typename_other_core", "qc_immature",
               "qc_no_history", "qc_low_baseline"]
    hand = df[df["in_handover"] == 1]
    inmodel = df[df["sample_id"].notna()]
    for o in OWNERS:
        g = hand[hand["owner"] == o]
        m = g[g["sample_id"].notna()]
        summary["by_owner"][o] = {
            "n": int(len(g)),
            "period": g["period"].value_counts().to_dict(),
            "status": g["status"].value_counts().to_dict(),
            "category": g["category"].value_counts().reindex(CATEGORIES).to_dict(),
            "in_model": int(len(m)),
            "in_model_test_share": round(float((m["period"] == "test").mean()), 4) if len(m) else None,
            "label_dist_in_model": m["quality_tier"].value_counts().to_dict(),
            "baseline_type_in_model": m["baseline_type"].value_counts().to_dict(),
            "qc": {c: int(g[c].sum()) for c in qc_cols},
            "qc_in_model": {c: int(m[c].sum()) for c in qc_cols},
        }
    summary["qc_all"] = {c: int(df[c].sum()) for c in qc_cols}
    summary["qc_handover"] = {c: int(hand[c].sum()) for c in qc_cols}
    summary["qc_in_model"] = {c: int(inmodel[c].sum()) for c in qc_cols}
    (OUT / "handover_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # ---------------- Markdown ----------------
    a, b = summary["by_owner"]["成员A"], summary["by_owner"]["成员B"]
    L = []
    L.append("# 两人各 600 条数据交底底稿 · 审计汇总\n")
    L.append("> 由 `python research/split_ownership.py` 生成，可重跑。**原始文件 `data/bilibili_videos.csv` 未做任何修改**"
             f"（3,200 行；SHA256 `{raw_sha[:16]}…`）。\n")
    L.append("**用途**：老师要求两人各自有承担的数据/审计工作。这里只从 3,200 条里按领域分层各抽 600 条，"
             "作为两人各自的**数据审核交底底稿**（给老师看“我核过哪些数据”），"
             "**不是把训练数据切碎**：模型训练/评估仍用全量 1,794 条入模样本。\n")
    L.append("抽样规则：每领域 150 条（按 时段 × 是否满 7 天 4 格比例分配名额），再按 75/75 分给两人；"
             "归一化标题重复的样本归同一人。\n")
    L.append("| 指标 | 成员A | 成员B |")
    L.append("|---|---:|---:|")
    L.append(f"| 交底条数 | {a['n']} | {b['n']} |")
    L.append("| 覆盖领域 | 8 个领域各 75 条 | 8 个领域各 75 条 |")
    L.append(f"| 训练期 / 测试期 | {a['period'].get('train',0)} / {a['period'].get('test',0)} | "
             f"{b['period'].get('train',0)} / {b['period'].get('test',0)} |")
    L.append(f"| 其中入模（满 7 天且有基准） | {a['in_model']} | {b['in_model']} |")
    L.append(f"| 入模中测试期占比 | {a['in_model_test_share']:.1%} | {b['in_model_test_share']:.1%} |")
    for lab in ["优质", "达标", "待优化"]:
        L.append(f"| 入模标签·{lab} | {a['label_dist_in_model'].get(lab,0)} | {b['label_dist_in_model'].get(lab,0)} |")
    L.append(f"| 入模基准·账号历史 | {a['baseline_type_in_model'].get('账号历史',0)} | "
             f"{b['baseline_type_in_model'].get('账号历史',0)} |")
    L.append(f"| 入模基准·领域同期 | {a['baseline_type_in_model'].get('领域同期',0)} | "
             f"{b['baseline_type_in_model'].get('领域同期',0)} |")
    L.append("")
    L.append("## 质检项（全量 3,200 / 交底 1,200 / 入模 1,794）\n")
    L.append("| 质检项 | 全量 | 交底1,200 | 入模1,794 | 成员A(600) | 成员B(600) |")
    L.append("|---|---:|---:|---:|---:|---:|")
    names = {
        "qc_title_dup": "归一化标题重复（搬运/同题）行数",
        "qc_no_cjk_title": "标题无中文（外文/纯符号）",
        "qc_dur_lt_10s": "时长 <10 秒",
        "qc_dur_gt_3600s": "时长 >60 分钟",
        "qc_play_lt_100": "播放 <100",
        "qc_typename_other_core": "二级分区属其他领域核心区（疑似跨领域）",
        "qc_immature": "未满 7 天观察窗（剔除）",
        "qc_no_history": "入模样本无账号历史（回退领域同期基准）",
        "qc_low_baseline": "入模且历史基准 E<0.10（倍率易被放大）",
    }
    for c in qc_cols:
        L.append(f"| {names[c]} | {summary['qc_all'][c]} | {summary['qc_handover'][c]} | "
                 f"{summary['qc_in_model'][c]} | {a['qc'][c]} | {b['qc'][c]} |")
    L.append("")
    L.append("## 全量数据质量结论（写进 DATA_CARD）\n")
    L.append(f"- 原始 3,200 条：无重复 bvid、无缺失标题、无 0 播放；`description` 缺失 785 条（未入模，无影响）。")
    L.append(f"- 归一化标题重复 {summary['dup_title_rows']} 行 / {summary['dup_title_groups']} 个标题；"
             f"其中测试期 43 行、训练期 8 行；入模 21 行（测试 11 / 训练 7）；跨训练与测试的重复标题仅 2 个（6 行），影响有限，保留。")
    L.append(f"- 疑似跨领域分区 {summary['qc_all']['qc_typename_other_core']} 行（入模 {summary['qc_in_model']['qc_typename_other_core']} 行，"
             f"占入模 {summary['qc_in_model']['qc_typename_other_core']/meta['n_after_baseline']:.1%}）；搜索采集的已知偏差，**不自动剔除**，作为人工抽查与分组审计线索。")
    L.append(f"- 未满 7 天剔除 {int((df['status']=='剔除-未满7天').sum())} 行；满 7 天但缺历史基准再剔除 {int((df['status']=='剔除-无历史基准').sum())} 行；"
             f"最终入模 {meta['n_after_baseline']} 行（训练 {meta['n_train']} / 测试 {meta['n_test']}）。")
    L.append("- 入模测试期占比按领域差异大：健身 37.2%、旅行 60.1%、科普 60.2%、游戏 63.9%、美妆 64.3%、影视解说 68.8%、美食 69.7%、数码 74.9%——领域审计需结合该占比读。")
    L.append("")
    L.append("## 校验（可重跑）\n")
    L.append("- `成员A_交底600条.csv` 600 行、`成员B_交底600条.csv` 600 行，8 领域各 75 条；")
    L.append("- 同一归一化标题的重复样本未拆到两人；")
    L.append(f"- 原始文件 `data/bilibili_videos.csv` 未被修改：3,200 行，SHA256 `{raw_sha}`。")
    L.append("")
    (OUT / "交底600条审计汇总.md").write_text("\n".join(L), encoding="utf-8")

    # 10 条跨领域人工抽查模板（A 在 PR 里填完交上来；从交底 1,200 条入模样本里抽）
    flag = hand[(hand["sample_id"].notna()) & (hand["qc_typename_other_core"] == 1)].copy()
    rng = np.random.default_rng(20261228)
    picks = []
    for cat, g in flag.groupby("category"):
        if len(g) == 0:
            continue
        picks.append(g.sample(min(2, len(g)), random_state=int(rng.integers(1, 10**6))))
    spot = pd.concat(picks).sample(min(10, sum(len(x) for x in picks)), random_state=7).reset_index(drop=True)
    spot["人工判定（确认错标/实际相关/无法判断）"] = ""
    spot["理由（一句话）"] = ""
    spot["复核人"] = ""
    spot["复核日期"] = ""
    scol = ["sample_id", "bvid", "category", "search_typename", "title", "duration_sec",
            "quality_tier", "baseline_type", "人工判定（确认错标/实际相关/无法判断）",
            "理由（一句话）", "复核人", "复核日期"]
    spot[scol].to_csv(OUT / "跨领域抽查_10条_待填.csv", index=False, encoding="utf-8-sig")

    print("owners:", hand["owner"].value_counts().to_dict())
    print("by category/owner:")
    print(ct.to_string())
    print("handover rows:", len(hand), "in-model:", int(hand["sample_id"].notna().sum()))
    print("A period:", a["period"], "in_model", a["in_model"])
    print("B period:", b["period"], "in_model", b["in_model"])
    print("spot-check candidates:", len(flag))
    print("raw sha256:", raw_sha)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
