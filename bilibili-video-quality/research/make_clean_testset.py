# -*- coding: utf-8 -*-
"""构建并锁定「干净测试集」（老师意见③的第一半：从已有视频里出一份测试集）。

原则
----
1. 只从时间切分后的锁死测试期（publish_time >= 2026-11-01）里抽，绝不参与训练；
2. 干净规则在看任何分数之前写死（见 RULES），规则透明、可复核；
3. 抽样只依赖 bvid 的 SHA1 排序（种子固定），任何人重跑得到同一批 BV；
4. 锁定后写出 SHA256；评估脚本先验哈希，再报分，防止事后换题。

输出：research/clean_testset/
    内部_锁定测试集_800.csv   含 bvid（评估脚本用，不外发）
    公开_锁定测试集_800.csv   去 bvid（可交老师/同学）
    锁定清单.json             规则、每步剩余量、抽样分布、SHA256
    锁定测试集_说明.md        人话说明
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from research.common import CATEGORIES, CUTOFF, build_analysis_frame  # noqa: E402

OUT = Path(__file__).resolve().parent / "clean_testset"
OUT.mkdir(parents=True, exist_ok=True)
SEED_TAG = "clean-testset-20261231"
TARGET_PER_DOMAIN = 100
MIN_PER_TIER = 20

# 平台分区 → 所属领域（含多个领域的分区如「动物二创」两处都列，不做跨领域排除）
DOMAIN_TYPENAMES = {
    "游戏": {"单机游戏", "手机游戏", "网络游戏", "电子竞技", "桌游棋牌", "音游", "GMV"},
    "美食": {"美食记录", "美食侦探", "美食制作", "美食测评", "田园美食", "舌尖上的旅行"},
    "影视解说": {"影视杂谈", "影视剪辑", "影视整活", "预告·资讯", "影视综合", "影视解说"},
    "美妆": {"美妆护肤", "仿妆cos", "穿搭", "时尚潮流", "颜值安利"},
    "健身": {"健身", "运动综合", "运动文化", "竞技体育", "篮球", "街舞", "舞蹈教程", "舞蹈综合"},
    "数码": {"数码", "极客DIY", "软件应用", "科工机械", "计算机技术", "新能源车",
             "汽车知识科普", "购车攻略", "改装玩车", "赛车", "摩托车"},
    "旅行": {"出行", "房车", "汽车生活", "野生动物"},
    "科普": {"科学科普", "人文历史", "社科·法律·心理", "财经商业", "科学探索",
             "校园学习", "职业职场", "设计·创意", "手工", "野生技能协会", "动物二创"},
}
NEUTRAL_TYPENAME = "日常"  # 平台「日常」分区各领域都有，不当作跨领域

RULES = [
    ("R1", "满 9 天观察窗（留 2 天缓冲）", "age_hours >= 216"),
    ("R2", "标题有效且不重复", "含中文，4 <= 标题字数 <= 50，同题标题在全表只出现一次"),
    ("R3", "领域归属清晰", "平台分区不属于其他领域的核心分区（「日常」除外）"),
    ("R4", "基准稳健", "baseline >= 0.15"),
    ("R5", "互动率可测", "play_count >= 3000"),
    ("R6", "标签不贴边界", "|ratio-q30|/q30 > 5% 且 |ratio-q70|/q70 > 5%"),
    ("R7", "锁死测试期", "publish_time >= 2026-11-01 00:00:00，且不进入任何训练"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def allocate_tiers(counts: dict[str, int], total: int) -> dict[str, int]:
    """档位配额：尽量按池内比例，每档至少 MIN_PER_TIER（不足则全取）。"""
    labels = ["优质", "达标", "待优化"]
    avail = {k: int(counts.get(k, 0)) for k in labels}
    total = min(total, sum(avail.values()))
    quota = {k: min(avail[k], MIN_PER_TIER) for k in labels}
    left = total - sum(quota.values())
    if left > 0:
        pool = {k: avail[k] - quota[k] for k in labels}
        pool_sum = sum(pool.values())
        if pool_sum > 0:
            raw = {k: left * pool[k] / pool_sum for k in labels}
            add = {k: int(np.floor(raw[k])) for k in labels}
            rem = left - sum(add.values())
            order = sorted(labels, key=lambda k: (raw[k] - add[k]), reverse=True)
            for k in order[:rem]:
                add[k] += 1
            for k in labels:
                quota[k] = min(avail[k], quota[k] + add[k])
    # 若因封顶仍不足 total，再补给还有余量的档
    short = total - sum(quota.values())
    if short > 0:
        for k in sorted(labels, key=lambda k: avail[k] - quota[k], reverse=True):
            take = min(short, avail[k] - quota[k])
            quota[k] += take
            short -= take
            if short == 0:
                break
    return quota


def main():
    raw = pd.read_csv(ROOT / "data" / "bilibili_videos.csv")
    df, meta = build_analysis_frame(raw)
    q30, q70 = meta["q30"], meta["q70"]
    universe = df[df["split"] == "test"].copy()
    universe["_cross"] = universe.apply(
        lambda r: (r["search_typename"] != NEUTRAL_TYPENAME)
        and (r["search_typename"] not in DOMAIN_TYPENAMES[r["category"]])
        and any(r["search_typename"] in s for c, s in DOMAIN_TYPENAMES.items()
                if c != r["category"]),
        axis=1,
    )
    universe["_dup_title"] = universe["title"].str.strip().str.lower().duplicated(keep=False)
    universe["_margin"] = np.minimum((universe["ratio"] - q30).abs() / q30,
                                     (universe["ratio"] - q70).abs() / q70)
    checks = {
        "全集（有效样本）": pd.Series(True, index=universe.index),
        "R7 锁死测试期": pd.Series(True, index=universe.index),  # universe 已经是测试期
        "R1 满9天": universe["age_hours"] >= 216,
        "R2 标题": universe["title_has_cn"].eq(1) & universe["title_len"].between(4, 50) & ~universe["_dup_title"],
        "R3 领域": ~universe["_cross"],
        "R4 基准": universe["baseline"] >= 0.15,
        "R5 播放": universe["play_count"] >= 3000,
        "R6 非边界": universe["_margin"] > 0.05,
    }
    funnel = []
    mask = pd.Series(True, index=universe.index)
    for name, cond in checks.items():
        mask = mask & cond
        funnel.append({"step": name, "remaining": int(mask.sum())})
    pool = universe[mask].copy()
    print("筛选漏斗：")
    for f in funnel:
        print(f"  {f['step']:<16s} 剩余 {f['remaining']}")

    # 确定性排序：sha1(seed|bvid)
    pool["_hash"] = [hashlib.sha1(f"{SEED_TAG}|{b}".encode()).hexdigest() for b in pool["bvid"]]
    picked = []
    alloc_rows = []
    for cat in CATEGORIES:
        sub = pool[pool["category"] == cat]
        quota = allocate_tiers(sub["label"].value_counts().to_dict(), TARGET_PER_DOMAIN)
        for lab in ["优质", "达标", "待优化"]:
            n = quota[lab]
            part = sub[sub["label"] == lab].sort_values("_hash").head(n)
            picked.append(part)
            alloc_rows.append({"领域": cat, "档位": lab, "池内可抽": int((sub["label"] == lab).sum()),
                               "抽入": int(len(part))})
    lock = pd.concat(picked).sort_values(["category", "_hash"]).reset_index(drop=True)
    lock["test_id"] = [f"T{i:04d}" for i in range(1, len(lock) + 1)]

    def readable(frame: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame({
            "题号": frame["test_id"],
            "原样本号": frame["sample_id"],
            "领域": frame["category"],
            "标题": frame["title"],
            "发布时间": frame["pub"].dt.strftime("%Y-%m-%d %H:%M"),
            "时长秒": frame["duration_sec"].astype(int),
            "内容形态": frame["form"],
            "账号此前作品数": frame["auth_n_prior"].astype(int),
            "基准来源": frame["baseline_type"],
            "历史基准E": frame["baseline"].round(4),
            "发布后E": frame["E"].round(4),
            "相对倍率": frame["ratio"].round(4),
            "真实档位": frame["label"],
            "平台分区": frame["search_typename"],
        })
        return out

    internal = pd.concat([readable(lock), pd.DataFrame({"bvid": lock["bvid"].values,
                                                        "author_pseudo": lock["author_pseudo"].values})], axis=1)
    public = readable(lock)
    p_int = OUT / "内部_锁定测试集_800.csv"
    p_pub = OUT / "公开_锁定测试集_800.csv"
    internal.to_csv(p_int, index=False, encoding="utf-8-sig")
    public.to_csv(p_pub, index=False, encoding="utf-8-sig")
    alloc = pd.DataFrame(alloc_rows)
    alloc.to_csv(OUT / "抽样配额明细.csv", index=False, encoding="utf-8-sig")

    manifest = {
        "name": "B站视频发布前潜力初筛 · 锁定干净测试集 v1",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed_tag": SEED_TAG,
        "cutoff": str(CUTOFF),
        "n": int(len(lock)),
        "rules": [{"id": i, "name": n, "definition": d} for i, n, d in RULES],
        "funnel": funnel,
        "label_thresholds": {"q30": round(float(q30), 6), "q70": round(float(q70), 6)},
        "distribution": {
            "domain": lock["category"].value_counts().reindex(CATEGORIES).astype(int).to_dict(),
            "label": lock["label"].value_counts().to_dict(),
            "domain_label": {c: lock[lock["category"] == c]["label"].value_counts().to_dict()
                             for c in CATEGORIES},
        },
        "sha256": {"内部_锁定测试集_800.csv": sha256_file(p_int),
                   "公开_锁定测试集_800.csv": sha256_file(p_pub)},
    }
    with open(OUT / "锁定清单.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n已锁定 {len(lock)} 条 → {OUT}")
    print(lock["category"].value_counts().reindex(CATEGORIES).to_dict())
    print(lock["label"].value_counts().to_dict())
    print("SHA256:", manifest["sha256"]["公开_锁定测试集_800.csv"])


if __name__ == "__main__":
    main()
