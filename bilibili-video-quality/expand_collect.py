# -*- coding: utf-8 -*-
"""把原始采集表从 3,200 条扩充到约 10,000 条（8 个领域 × 1,250 条）。

设计：
  - 以现有 data/bilibili_videos.csv 的 3,200 条为基础，按 bvid 全局去重；
  - 每个领域再补 850 条，其中约 550 条来自较早发布（< 2026-11-01，补充训练期），
    约 300 条来自 2026-11-01 之后且发布已满 7 天（补充测试期）；
  - 只采集"采集时已发布满 7 天"且播放 >= 500 的公开视频（与打标口径一致）；
  - 断点写在 data/raw/checkpoint_expand.jsonl，可重复运行续采；
  - 结束时合并写回 data/bilibili_videos.csv（先备份原表）。

用法：
    python expand_collect.py                 # 完整扩充
    python expand_collect.py --no-write      # 只采集/汇报，不改写主表
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config as C  # noqa: E402
from bilibili_client import BilibiliClient, BilibiliError, record_from_view  # noqa: E402

DATA_CSV = ROOT / "data" / "bilibili_videos.csv"
META_JSON = ROOT / "data" / "meta.json"
CHECKPOINT = ROOT / "data" / "raw" / "checkpoint_expand.jsonl"

MATURE_SECONDS = 168 * 3600
CUTOFF_TS = int(pd.Timestamp("2026-11-01 00:00:00").timestamp())
TARGET_EACH = 1250
OLD_QUOTA = 550
RECENT_QUOTA = 300
WORKERS = 5
MAX_PAGES = 50
SEARCH_DELAY = 0.30


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def now_ts() -> int:
    return int(time.time())


def load_base() -> list[dict]:
    df = pd.read_csv(DATA_CSV, encoding="utf-8-sig", dtype={"bvid": str})
    return df.to_dict("records")


def load_checkpoint(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    # 按 bvid 去重
    uniq: dict[str, dict] = {}
    for r in rows:
        bvid = str(r.get("bvid") or "")
        if bvid and bvid not in uniq:
            uniq[bvid] = r
    return list(uniq.values())


def append_checkpoint(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-each", type=int, default=TARGET_EACH)
    ap.add_argument("--old-quota", type=int, default=OLD_QUOTA)
    ap.add_argument("--recent-quota", type=int, default=RECENT_QUOTA)
    ap.add_argument("--categories", nargs="*", default=C.CATEGORIES)
    ap.add_argument("--checkpoint", type=str, default=str(CHECKPOINT))
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--max-pages", type=int, default=MAX_PAGES)
    args = ap.parse_args()

    cp_path = Path(args.checkpoint)
    base_rows = load_base()
    new_rows = load_checkpoint(cp_path)
    rows = base_rows + new_rows
    seen: set[str] = set()
    for r in rows:
        b = str(r.get("bvid") or "").strip()
        if b:
            seen.add(b)

    print(f"[{now_text()}] 基础 {len(base_rows)} 条 + 断点新增 {len(new_rows)} 条，合计 {len(rows)} 条")

    client = BilibiliClient(min_interval=0.05)

    for cat in args.categories:
        cur_total = sum(1 for r in rows if r.get("category") == cat)
        need = args.target_each - cur_total
        if need <= 0:
            print(f"[{cat}] 已有 {cur_total}/{args.target_each}，跳过")
            continue
        base_bvids = {str(r.get("bvid") or "") for r in base_rows}
        done_new = [r for r in rows if r.get("category") == cat and str(r.get("bvid") or "") not in base_bvids]
        done_old = sum(1 for r in done_new if int(r.get("pubdate") or 0) < CUTOFF_TS)
        done_recent = len(done_new) - done_old
        old_need = max(0, args.old_quota - done_old)
        recent_need = max(0, args.recent_quota - done_recent)
        if old_need + recent_need > need:
            recent_need = min(recent_need, need)
            old_need = min(old_need, need - recent_need)
        elif old_need + recent_need < need:
            old_need = need - recent_need
        print(f"\n[{cat}] 现有 {cur_total}，需补 {need}（较早 {old_need} + 近期 {recent_need}；"
              f"断点已完成 较早 {done_old}/{args.old_quota}、近期 {done_recent}/{args.recent_quota}）")

        for bucket, quota, orders in (
            ("old", old_need, ["click", "stow", "dm"]),
            ("recent", recent_need, ["totalrank", "click", "stow", "dm"]),
        ):
            if quota <= 0:
                continue
            got = 0
            for order in orders:
                if got >= quota:
                    break
                stale = 0
                for page in range(1, args.max_pages + 1):
                    if got >= quota:
                        break
                    try:
                        if bucket == "recent":
                            items = client.search_page(
                                cat, page=page, order=order,
                                pubtime_begin_s=CUTOFF_TS,
                                pubtime_end_s=now_ts() - MATURE_SECONDS,
                            )
                        else:
                            items = client.search_page(cat, page=page, order=order)
                    except BilibiliError as exc:
                        print(f"  ! {order} p{page} 搜索失败: {exc}")
                        time.sleep(4.0)
                        stale += 1
                        if stale >= 5:
                            break
                        continue
                    if not items:
                        break

                    cand = []
                    ts = now_ts()
                    for idx, it in enumerate(items, start=1):
                        bvid = str(it.get("bvid") or "").strip()
                        if not bvid or bvid in seen:
                            continue
                        pub = int(it.get("pubdate") or 0)
                        if pub <= 0 or ts - pub < MATURE_SECONDS:
                            continue
                        if bucket == "old" and pub >= CUTOFF_TS:
                            continue
                        if bucket == "recent" and pub < CUTOFF_TS:
                            continue
                        if int(it.get("play") or 0) < C.MIN_PLAY:
                            continue
                        if it.get("type") not in (None, "video"):
                            continue
                        if it.get("is_pay") or it.get("is_charge_video"):
                            continue
                        seen.add(bvid)
                        cand.append((it, idx))

                    views, errors = client.get_videos(
                        [str(it["bvid"]) for it, _ in cand], workers=args.workers
                    )
                    added = 0
                    stamp = now_text()
                    for it, rank in cand:
                        if got >= quota:
                            break
                        bvid = str(it["bvid"])
                        view = views.get(bvid)
                        if not view:
                            continue
                        rec = record_from_view(
                            view,
                            category=cat,
                            source_keyword=cat,
                            search_item=it,
                            search_order=order,
                            search_rank=(page - 1) * 20 + rank if bucket == "old" else 5000 + (page - 1) * 20 + rank,
                            collected_at=stamp,
                        )
                        pub = int(rec.get("pubdate") or 0)
                        if not rec.get("title") or int(rec.get("play_count") or 0) < C.MIN_PLAY:
                            continue
                        if stamp and (datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S") -
                                      datetime.fromtimestamp(pub)).total_seconds() < MATURE_SECONDS:
                            continue
                        rows.append(rec)
                        append_checkpoint(cp_path, rec)
                        got += 1
                        added += 1

                    print(f"  [{cat}/{bucket}] {order} p{page}: 候选 {len(cand)} 通过 {added}，本桶 {got}/{quota}"
                          + (f"，失败{len(errors)}" if errors else ""), flush=True)
                    stale = 0 if added else stale + 1
                    if stale >= 8:
                        break
                    time.sleep(SEARCH_DELAY)
                if got >= quota:
                    break
            if got < quota:
                print(f"  ! [{cat}/{bucket}] 未补满：{got}/{quota}")

        print(f"[{cat}] 做完，当前 {sum(1 for r in rows if r.get('category') == cat)}/{args.target_each}")

    # 合并去重
    merged: dict[str, dict] = {}
    for r in rows:
        b = str(r.get("bvid") or "").strip()
        if b and b not in merged:
            merged[b] = r
    out = pd.DataFrame(list(merged.values()))
    print(f"\n[{now_text()}] 采集结束：总 {len(out)} 条，按领域：")
    print(out["category"].value_counts().reindex(C.CATEGORIES).to_string())

    if args.no_write:
        print("（--no-write：未改写主表）")
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = DATA_CSV.with_name(f"bilibili_videos_3200_backup_{stamp}.csv")
    pd.read_csv(DATA_CSV, encoding="utf-8-sig").to_csv(backup, index=False, encoding="utf-8-sig")
    print("原表已备份到:", backup)

    out = out[out["bvid"].notna()].copy()
    out["_cat"] = out["category"].map(lambda x: {c: i for i, c in enumerate(C.CATEGORIES)}.get(x, 999))
    out = out.sort_values(["_cat", "search_rank", "bvid"]).drop(columns="_cat").reset_index(drop=True)
    out.to_csv(DATA_CSV, index=False, encoding="utf-8-sig")

    meta = {
        "title": "B站多领域视频内容互动数据集（扩充版）",
        "source": "哔哩哔哩公开网页接口（search/type + view）",
        "collected_started_at": "2026-12-24 13:13:48",
        "collected_finished_at": now_text(),
        "expand_collected_at": now_text(),
        "target_per_category": args.target_each,
        "min_play": C.MIN_PLAY,
        "categories": C.CATEGORIES,
        "category_counts": {c: int((out["category"] == c).sum()) for c in C.CATEGORIES},
        "total": int(len(out)),
        "unique_bvids": int(out["bvid"].nunique()),
        "note": "在原有 3,200 条基础扩充：每领域补约 550 条较早发布（<2026-11-01）与约 300 条 2026-11-01 后且已满 7 天的视频；同一 BV 全表唯一。",
        "columns": list(out.columns),
    }
    META_JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已写回 data/bilibili_videos.csv 与 data/meta.json")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
