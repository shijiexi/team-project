# -*- coding: utf-8 -*-
"""从哔哩哔哩采集 8 个领域的真实视频互动数据（每个领域约 400 条）。

用法：
    python collect.py            # 断点续采，缺多少补多少
    python collect.py --fresh    # 清空断点并重新采集（会重新请求 B 站接口）

数据来源：
    1) 公开搜索接口 search/type，按排序逐页取候选视频；
    2) 公开视频详情接口 view，逐条补齐播放、点赞、评论、收藏、投币、转发、弹幕。

采集口径：
    - 主采样：综合排序最多翻 50 页（1000 条候选），按顺序依次核验；
    - 补样：若综合排序有效样本不足 400，再用“播放最多 / 收藏最多 / 弹幕最多”
      各翻若干页补齐（位次加偏移，search_order 记录排序方式）；
    - 过滤：非视频、重复 BV、已下架/不可见、播放量低于 500；
    - 每个领域采满 400 条即停止；同一 BV 只保留一次，跨领域不重复计入。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

import config as C
from bilibili_client import BilibiliClient, BilibiliError, record_from_view


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_checkpoint(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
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
                continue  # 忽略意外中断造成的半行
    # 以 bvid 去重
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        bvid = str(row.get("bvid") or "")
        if bvid and bvid not in unique:
            unique[bvid] = row
    return list(unique.values())


def append_checkpoint(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def save_outputs(rows: list[dict[str, Any]], started_at: str, finished_at: str) -> pd.DataFrame:
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    cat_order = {c: i for i, c in enumerate(C.CATEGORIES)}
    df["_cat"] = df["category"].map(lambda x: cat_order.get(x, 999))
    df = df.sort_values(["_cat", "search_rank", "bvid"]).drop(columns="_cat").reset_index(drop=True)
    # utf-8-sig 方便直接用 Excel 打开中文
    df.to_csv(C.RAW_CSV, index=False, encoding="utf-8-sig")

    counts = {c: int((df["category"] == c).sum()) for c in C.CATEGORIES}
    meta = {
        "title": "B站多领域视频内容互动数据集",
        "source": "哔哩哔哩公开网页接口（search/type + view）",
        "collected_started_at": started_at,
        "collected_finished_at": finished_at,
        "target_per_category": C.TARGET_PER_CATEGORY,
        "min_play": C.MIN_PLAY,
        "categories": C.CATEGORIES,
        "category_counts": counts,
        "total": int(len(df)),
        "unique_bvids": int(df["bvid"].nunique()),
        "note": "按领域综合搜索排序取前若干页，过滤播放量<500与无效视频后每领域保留400条；同一BV全表唯一。",
        "columns": list(df.columns),
    }
    C.META_JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return df


def collect(fresh: bool = False) -> None:
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if fresh and C.CHECKPOINT.exists():
        C.CHECKPOINT.unlink()
    started_at = now_text()
    rows = load_checkpoint(C.CHECKPOINT)
    seen_global = {str(r["bvid"]) for r in rows}
    client = BilibiliClient(min_interval=0.05)
    print(f"[{now_text()}] 已有断点记录 {len(rows)} 条，开始采集 / 续采。")

    try:
        for category in C.CATEGORIES:
            current = [r for r in rows if r.get("category") == category]
            need = C.TARGET_PER_CATEGORY - len(current)
            if need <= 0:
                print(f"[{category}] 已满 {len(current)}/{C.TARGET_PER_CATEGORY} 条，跳过。")
                continue
            print(f"\n[{category}] 现有 {len(current)} 条，还需 {need} 条。")
            order_labels = {"totalrank": "综合排序", "click": "播放最多", "stow": "收藏最多", "dm": "弹幕最多"}
            for order, max_pages, offset in C.SEARCH_PLAN:
                if need <= 0:
                    break
                print(f"  -- 排序：{order_labels.get(order, order)}（最多 {max_pages} 页，还差 {need} 条）")
                stale_pages = 0
                for page in range(1, max_pages + 1):
                    if need <= 0:
                        break
                    try:
                        items = client.search_page(category, page=page, order=order)
                    except BilibiliError as exc:
                        print(f"  ! 搜索第 {page} 页失败：{exc}；退避后续采。")
                        time.sleep(4.0)
                        stale_pages += 1
                        if stale_pages >= 5:
                            break
                        continue
                    if not items:
                        print(f"  - 第 {page} 页没有更多结果。")
                        break

                    # 先在候选层过滤：只保留视频、去重（含跨领域去重）
                    candidates: list[tuple[dict[str, Any], int]] = []
                    for idx, item in enumerate(items, start=1):
                        bvid = str(item.get("bvid") or "").strip()
                        if not bvid or bvid in seen_global:
                            continue
                        if item.get("type") not in (None, "video"):
                            continue
                        if item.get("is_pay") or item.get("is_charge_video"):
                            continue
                        seen_global.add(bvid)  # 先占位，防止同页/后续重复请求
                        candidates.append((item, idx))

                    views, errors = client.get_videos(
                        [str(it["bvid"]) for it, _ in candidates], workers=C.DETAIL_WORKERS
                    )
                    added = 0
                    stamp = now_text()
                    for item, rank in candidates:
                        if need <= 0:
                            break
                        bvid = str(item["bvid"])
                        view = views.get(bvid)
                        if not view:
                            continue
                        record = record_from_view(
                            view,
                            category=category,
                            source_keyword=category,
                            search_item=item,
                            search_order=order,
                            search_rank=offset + (page - 1) * 20 + rank,
                            collected_at=stamp,
                        )
                        if not record["title"] or record["play_count"] < C.MIN_PLAY:
                            continue
                        rows.append(record)
                        append_checkpoint(C.CHECKPOINT, record)
                        need -= 1
                        added += 1
                        current = [r for r in rows if r.get("category") == category]

                    got = len(current)
                    print(
                        f"    {order_labels.get(order, order)} 第 {page:>2} 页：候选 {len(candidates):>2}，通过 {added:>2}，"
                        f"进度 {got}/{C.TARGET_PER_CATEGORY}"
                        + (f"，请求失败 {len(errors)} 条" if errors else "")
                    )
                    stale_pages = 0 if added else stale_pages + 1
                    if need > 0 and stale_pages >= 6:
                        print("    ! 连续多页无有效新增，切换下一种排序。")
                        break
                    time.sleep(C.SEARCH_DELAY)
            if need > 0:
                print(f"  ! [{category}] 未采满，缺 {need} 条（可稍后重新运行 collect.py 续采）。")

    except KeyboardInterrupt:
        print("\n收到中断，正在保存已采集的数据……")
    finally:
        finished_at = now_text()
        df = save_outputs(rows, started_at, finished_at)
        if not df.empty:
            print("\n========== 采集汇总 ==========")
            for c in C.CATEGORIES:
                print(f"  {c:<6} {int((df['category'] == c).sum()):>4} 条")
            print(f"  合计 {len(df)} 条，唯一 BV {df['bvid'].nunique()} 个")
            print(f"  原始数据：{C.RAW_CSV}")
            print(f"  采集元数据：{C.META_JSON}")


def main() -> None:
    parser = argparse.ArgumentParser(description="采集 B 站多领域真实视频互动数据")
    parser.add_argument("--fresh", action="store_true", help="删除断点，重新采集")
    args = parser.parse_args()
    collect(fresh=args.fresh)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
