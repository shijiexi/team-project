# -*- coding: utf-8 -*-
"""B站视频内容质量诊断器 · 终端交互版（纯代码形式，不依赖浏览器）。

用法一：直接运行，进入交互模式，输入 BV 号或关键词，按回车即出诊断：
    python predict.py
用法二：一行命令直接出结果后退出：
    python predict.py 科普
    python predict.py BV1cgCMzDEoL

交互模式下支持：
    · 输入 BV 号（如 BV1cgCMzDEoL）   → 诊断这一条视频是 优质 / 达标 / 待优化
    · 输入关键词（如 科普 / 美食 / 咖啡）→ 实时抓取 B 站综合排序前 2 页并逐条诊断
    · 批量结果出来后输入序号 1-40     → 查看某条视频的完整诊断报告
    · 直接回车                        → 用 config.py 第 14 行的默认关键词诊断
    · 刷新 关键词 / r 关键词           → 忽略 3 分钟缓存，重新抓取
    · 发布 领域 | 标题 | 时长分钟 | 发布时间 | 形态  → 发布前潜力分流（第一段，低置信）
    · 发布                            → 逐项问答填发布前信息
    · 回填                            → 逐项问答填刚发布的早期互动数据，正式模型复判（第二段）
    · 回填 领域|播放|赞|评|藏|转|币|弹|标题  → 一行命令直接复判
    · q                               → 退出
"""

from __future__ import annotations

import argparse
import re
import sys
from typing import Any

import config as C
from predictor import PredictionError, QualityPredictor
from prescreen import FORM_NAMES, PrescreenError, PrescreenRouter

BAR_WIDTH = 24
RULE = "─" * 66


# ---------------------------------------------------------------- 格式化
def fmt_count(value: Any) -> str:
    try:
        n = float(value or 0)
    except (TypeError, ValueError):
        n = 0.0
    if n >= 1e8:
        text = f"{n / 1e8:.2f} 亿"
        return text.replace(".00 亿", " 亿")
    if n >= 1e4:
        text = f"{n / 1e4:.1f} 万"
        return text.replace(".0 万", " 万")
    return f"{int(round(n)):,}"


def fmt_clock(seconds: Any) -> str:
    try:
        s = int(seconds or 0)
    except (TypeError, ValueError):
        return "0:00"
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def bar(prob: float, width: int = BAR_WIDTH) -> str:
    prob = max(0.0, min(1.0, float(prob or 0.0)))
    filled = int(round(prob * width))
    return "█" * filled + "░" * (width - filled)


SOURCE_LABELS = {
    "bilibili_live": "B站实时接口",
    "dataset_fallback": "本地采集快照",
    "manual_early_data": "手动回填的早期数据",
}


def source_label(payload: dict[str, Any]) -> str:
    return SOURCE_LABELS.get(str(payload.get("source") or ""), "本地采集快照")


# ---------------------------------------------------------------- 单条报告
def print_single(video: dict[str, Any], payload: dict[str, Any]) -> None:
    warning = video.get("warning") or payload.get("warning")
    if warning:
        print(f"! {warning}")
    print(RULE)
    print(f"  【内容质量：{video['label']}】  概率 {video['top_prob'] * 100:.1f}%")
    print(f"  《{video['title']}》")
    meta_bits = []
    if video.get("author"):
        meta_bits.append(f"UP主 {video['author']}")
    meta_bits.append(f"领域 {video.get('category') or '未识别'}")
    meta_bits.append(f"时长 {fmt_clock(video.get('duration_sec'))}")
    if video.get("publish_time"):
        meta_bits.append(f"发布 {video['publish_time']}")
    print("  " + " ｜ ".join(meta_bits))
    print(
        f"  播放 {fmt_count(video['play_count'])} ｜ 点赞 {fmt_count(video['like_count'])}"
        f" ｜ 评论 {fmt_count(video['reply_count'])} ｜ 收藏 {fmt_count(video['favorite_count'])}"
    )
    print(
        f"  投币 {fmt_count(video['coin_count'])} ｜ 转发 {fmt_count(video['share_count'])}"
        f" ｜ 弹幕 {fmt_count(video['danmaku_count'])}"
    )
    print("  三档概率：")
    for lab in ["优质", "达标", "待优化"]:
        p = float(video["probs"].get(lab, 0.0))
        mark = "◀" if lab == video["label"] else ""
        print(f"    {lab:<3s}  {bar(p)}  {p * 100:5.1f}% {mark}".rstrip())

    score = float(video.get("quality_index") or 0.0)
    next_grade = video.get("next_grade")
    index_line = f"  质量指数 {score:.1f} / 100（{video.get('index_grade') or video['label']}）"
    if next_grade:
        index_line += f" ｜ {next_grade['text']}"
    else:
        index_line += " ｜ 已在「优质」线以上（同类前 30%）"
    print(index_line)

    print("  互动率画像（百分位 = 在参考样本中的位置，越高越强）：")
    for m in video["metrics"]:
        tag = {"high": "长板", "low": "短板", "mid": "中段"}[m["level"]]
        print(f"    {m['name']:<3s} {m['text']:>7s}  {bar(m['pct'] / 100.0, 18)}  第 {m['pct']:4.1f} 百分位  {tag}")

    print("  关键特征（按模型重要性，与同类中位数对比）：")
    for d in video["drivers"]:
        arrow = "↑" if d["direction"] == "up" else "↓"
        print(f"    {arrow} {d['name']} {d['value_text']}（同类中位数 {d['median_text']}，第 {d['pct']:.1f} 百分位）")

    if video["strengths"]:
        print("  优势：" + "；".join(s["text"] for s in video["strengths"]))
    else:
        print("  优势：没有某项互动率进入同类前 30%，属于均衡型")
    if video["weaknesses"]:
        print("  短板：" + "；".join(w["text"] for w in video["weaknesses"]))
    else:
        print("  短板：没有明显短板（各项互动率都高于同类后 30%）")
    for act in video["actions"]:
        print(f"  建议（{act['metric']}）：{act['text']}")
    if video.get("verdict"):
        print(f"  结论：{video['verdict']}")
    print(f"  模型：{video['model_used']} ｜ 参考：{video['reference']['name']} ｜ 数据：{source_label(payload)}")
    if video.get("source_url"):
        print(f"  链接：{video['source_url']}")
    print(RULE)


# ---------------------------------------------------------------- 关键词批量
def print_keyword(payload: dict[str, Any]) -> None:
    summary = payload["summary"]
    videos = payload["videos"]
    if payload.get("warning"):
        print(f"! {payload['warning']}")
    print(RULE)
    source = "B站实时数据" if payload.get("source") == "bilibili_live" else "本地快照（非实时）"
    cached = " · 3 分钟内缓存" if payload.get("cached") else ""
    print(f"  「{payload['query']}」内容质量诊断 · {summary['total']} 条（{source}{cached}）")
    counts, shares = summary["counts"], summary["shares"]
    print(
        "  质量分布："
        + " ｜ ".join(f"{lab} {counts.get(lab, 0)} 条（{shares.get(lab, 0) * 100:.1f}%）" for lab in ["优质", "达标", "待优化"])
    )
    print(f"  参考基准：{payload['reference']['name']}")
    print("  模型最看好的 3 条：")
    for i, cand in enumerate(summary["top_candidates"], start=1):
        print(
            f"    {i}. [{cand['label']} {cand['prob'] * 100:.1f}% ｜ 质量分 {cand['quality_index']:.1f}]"
            f"  {fmt_count(cand['play_count'])}播放  《{cand['title'][:34]}》"
        )
    print(f"  全部结果（共 {len(videos)} 条；输入序号 1-{len(videos)} 可看单条完整诊断）：")
    for i, v in enumerate(videos, start=1):
        print(
            f"    {i:02d}  [{v['label']:<3s} {v['top_prob'] * 100:5.1f}% ｜ 质量分 {v['quality_index']:5.1f}]"
            f"  {fmt_count(v['play_count']):>10s}播放"
            f"  赞{fmt_count(v['like_count']):>8s}  藏{fmt_count(v['favorite_count']):>8s}  《{v['title'][:28]}》"
        )
    print(f"  一句话结论：{summary['insight']}")
    print(RULE)




# ---------------------------------------------------------------- 发布前分流
def _pipe_parts(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"[|｜]", str(text or ""))]


def _is_cmd(raw: str, word: str) -> bool:
    """「发布」「回填」要作为命令词，而不是把「发布会」这种关键词误判成命令。"""
    raw = raw.strip()
    return raw == word or raw.startswith(word + " ") or raw.startswith(word + "|") or raw.startswith(word + "｜")


def print_prescreen(res: dict[str, Any]) -> None:
    print(RULE)
    print(f"  【发布前潜力分流：{res['label']}】  概率 {res['top_prob'] * 100:.1f}%  ｜ {res['model_used']}")
    print(f"  《{res['title']}》")
    print(
        f"  领域 {res['domain']} ｜ 时长 {res['duration_min']} 分钟 ｜ 形态 {res['form'] or '未识别'}"
        f"（{res.get('form_source', '')}）｜ 计划发布 {res['publish_at'] or '未定'}"
    )
    print("  三档概率：")
    for lab in ["优质", "达标", "待优化"]:
        p = float((res.get("probs") or {}).get(lab, 0.0))
        mark = "◀" if lab == res["label"] else ""
        print(f"    {lab:<3s}  {bar(p)}  {p * 100:5.1f}% {mark}".rstrip())
    conf = res.get("confidence") or {}
    print(f"  ! 低置信提示：{conf.get('note', '')}")
    print(f"  同赛道标杆（{res['domain']} · 优质样本画像）：")
    prof = res.get("profile") or {}
    d = prof.get("duration_sec") or {}
    if d:
        print(
            f"    常见时长 {fmt_clock(d.get('p25'))} ~ {fmt_clock(d.get('p75'))}（中位 {fmt_clock(d.get('median'))}）"
            f" ｜ 常用标题长度中位 {int((prof.get('title_len') or {}).get('median', 0))} 字"
            f" ｜ 高发时段 {', '.join(str(h) + ':00' for h in (prof.get('peak_hours') or []))}"
        )
    print("  发布前自检清单：")
    marks = {"good": "✓ 良好", "info": "· 提示", "warn": "! 提醒"}
    for item in res.get("checklist") or []:
        print(f"    [{marks.get(item['status'], '·')}] {item['name']}：{item['text']}")
        if item.get("advice"):
            print(f"            建议：{item['advice']}")
    print(f"  分流建议：{res.get('advice', '')}")
    print(f"  下一步：{res.get('next_step', '')}")
    print(RULE)


def print_recheck(payload: dict[str, Any]) -> None:
    video = payload["videos"][0]
    print_single(video, payload)
    pre = payload.get("prescreen") or {}
    if pre.get("note"):
        print(f"  两段对照：{pre['note']}")
    if payload.get("warning"):
        print(f"! {payload['warning']}")
    print(f"  提示：想用同一组早期数据重新复判，输入「回填」再填一次即可；q 退出。")


# ---------------------------------------------------------------- 入口
def build_recheck_data(parts: list[str] | None, ctx: dict[str, Any] | None) -> tuple[dict[str, Any], str]:
    """解析「回填」参数 → (diagnose_draft 需要的 data, 发布前档位标签)。"""
    ctx = ctx or {}
    data: dict[str, Any] = {
        "domain": ctx.get("domain", ""),
        "title": ctx.get("title", ""),
        "duration_sec": (float(ctx.get("duration_min") or 0) * 60.0) if ctx.get("duration_min") else 0,
        "publish_at": ctx.get("publish_at", ""),
    }
    if parts:
        if len(parts) < 6:
            raise PredictionError("回填至少需要：领域|播放|点赞|评论|收藏|转发（后面可继续加 投币|弹幕|标题）。")
        data["domain"] = parts[0]
        play, like, reply, favorite, share = parts[1:6]
        coin = parts[6] if len(parts) > 6 else 0
        danmaku = parts[7] if len(parts) > 7 else 0
        if len(parts) > 8 and parts[8]:
            data["title"] = parts[8]
        data.update({
            "play_count": play, "like_count": like, "reply_count": reply,
            "favorite_count": favorite, "share_count": share,
            "coin_count": coin, "danmaku_count": danmaku,
        })
    return data, str(ctx.get("label") or "")


def run_once(predictor: QualityPredictor, query: str, refresh: bool = False) -> None:
    query = query.strip()
    if _is_cmd(query, "发布"):
        rest = query[2:].strip()
        if not rest:
            raise PredictionError("用法：predict.py 发布 \"领域|标题|时长分钟|发布时间|形态\"")
        parts = _pipe_parts(rest)
        if len(parts) < 3:
            raise PredictionError("格式：领域|标题|时长分钟|计划发布时间(可空)|内容形态(可空)")
        router = PrescreenRouter()
        res = router.route(parts[0], parts[1], parts[2], parts[3] if len(parts) > 3 else "", parts[4] if len(parts) > 4 else "")
        print_prescreen(res)
        return
    if _is_cmd(query, "回填") or _is_cmd(query, "复判"):
        rest = query[2:].strip()
        parts = _pipe_parts(rest) if rest else None
        data, label = build_recheck_data(parts, None)
        payload = predictor.diagnose_draft(data, prescreen_label=label)
        print_recheck(payload)
        return
    is_keyword = not query.lower().startswith("bv")
    if is_keyword:
        print(f"正在实时抓取「{query}」在 B 站综合排序前 {C.LIVE_PAGES} 页并诊断…", flush=True)
    payload = predictor.diagnose(query, force_refresh=refresh)
    if payload["mode"] == "video":
        print_single(payload["videos"][0], payload)
    else:
        print_keyword(payload)


def interactive(predictor: QualityPredictor) -> None:
    meta = predictor.get_meta()
    th = meta["thresholds"]
    try:
        router: PrescreenRouter | None = PrescreenRouter()
    except PrescreenError:
        router = None
    last_ctx: dict[str, Any] | None = None
    print("=" * 66)
    print("  B站视频内容质量诊断器  ·  优质 / 达标 / 待优化")
    print(f"  训练数据：{meta['dataset']['total']:,} 条真实 B 站视频（8 个领域 × 400 条）")
    print(f"  质量分档：待优化 < {th['q30']} ≤ 达标 < {th['q70']} ≤ 优质（同领域互动百分位加权）")
    print("  模型：" + meta["model"]["full_name"] + " ｜ " + meta["model"]["generic_name"])
    print("-" * 66)
    print("  输入 BV 号   → 诊断这一条视频的内容质量（例：BV1cgCMzDEoL）")
    print("  输入关键词   → 实时抓取该词在 B 站的综合排序视频，逐条诊断（例：科普）")
    print("  输入序号     → 看上一条批量结果里某条视频的完整诊断")
    print(f"  直接回车     → 用默认关键词「{C.DEFAULT_KEYWORD}」诊断（在 config.py 第 14 行可改）")
    print("  刷新 关键词  → 忽略 3 分钟缓存，重新抓取最新数据")
    print("  发布 ...     → 发布前潜力分流（例：发布 数码|标题|8|2026-12-25 18:30）")
    print("  回填 ...     → 发布后回填早期数据复判（例：回填 数码|12000|800|60|300|80|20|30）")
    print("  q            → 退出；每次诊断后都可继续输入，回车即重新诊断")
    if router is None:
        print("  [提示] 发布前分流模型未就绪，可先运行 python prescreen.py train")
    print("=" * 66)

    last_keyword: dict[str, Any] | None = None
    while True:
        try:
            raw = input("\n>>> 输入 BV 号 / 关键词后按回车: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if raw.lower() in ("q", "quit", "exit"):
            print("已退出。")
            break
        if not raw:
            raw = C.DEFAULT_KEYWORD

        refresh = False
        for prefix in ("刷新 ", "刷新", "r ", "refresh "):
            if raw.lower().startswith(prefix) and len(raw) > len(prefix):
                raw = raw[len(prefix):].strip()
                refresh = True
                break
        if raw.lower() in ("r", "refresh", "刷新"):
            if last_keyword:
                raw = str(last_keyword["query"])
                refresh = True
            else:
                print("还没有可刷新的关键词，请先输入一个关键词。")
                continue

        # 发布前分流（第一段）
        if _is_cmd(raw, "发布"):
            if router is None:
                print("[提示] 发布前分流模型未就绪：请先运行 python prescreen.py train。")
                continue
            rest = raw[2:].strip()
            try:
                if rest and re.search(r"[|｜]", rest):
                    parts = _pipe_parts(rest)
                    if len(parts) < 3:
                        print("格式：发布 领域|标题|时长分钟|计划发布时间(可空)|内容形态(可空)")
                        continue
                    res = router.route(parts[0], parts[1], parts[2], parts[3] if len(parts) > 3 else "", parts[4] if len(parts) > 4 else "")
                else:
                    domain = rest or input("  领域: ").strip()
                    title = input("  视频标题: ").strip()
                    dur = input("  时长（分钟，默认 5）: ").strip() or "5"
                    when = input("  计划发布时间（如 2026-12-25 18:30，可留空）: ").strip()
                    form = input(f"  内容形态（{' / '.join(FORM_NAMES)}，可留空自动识别）: ").strip()
                    res = router.route(domain, title, dur, when, form)
            except PrescreenError as exc:
                print(f"[提示] {exc}")
                continue
            last_ctx = {
                "domain": res["domain"], "title": res["title"], "duration_min": res["duration_min"],
                "publish_at": res["publish_at"], "label": res["label"],
            }
            print_prescreen(res)
            print("\n（发布后 2–24 小时，输入「回填」并填入早期互动数据即可复判；q 退出）")
            continue

        # 发布后回填复判（第二段）
        if _is_cmd(raw, "回填") or _is_cmd(raw, "复判"):
            rest = raw[2:].strip()
            try:
                if rest:
                    payload = predictor.diagnose_draft(*build_recheck_data(_pipe_parts(rest), last_ctx))
                else:
                    ctx = last_ctx or {}
                    if not ctx:
                        print("  （还没做过发布前分流，下面先确认基础信息）")
                        ctx = {
                            "domain": input("  领域: ").strip(),
                            "title": input("  标题: ").strip(),
                            "duration_min": input("  时长（分钟，可留空）: ").strip() or 0,
                            "publish_at": input("  发布时间（可留空）: ").strip(),
                            "label": "",
                        }
                    print(f"  正在回填复判《{ctx.get('title', '')}》（{ctx.get('domain', '')}）；没有的项直接回车记 0")
                    data = {
                        "domain": ctx.get("domain", ""), "title": ctx.get("title", ""),
                        "duration_sec": float(ctx.get("duration_min") or 0) * 60.0,
                        "publish_at": ctx.get("publish_at", ""),
                        "play_count": input("  播放量: ").strip(),
                        "like_count": input("  点赞: ").strip() or 0,
                        "reply_count": input("  评论: ").strip() or 0,
                        "favorite_count": input("  收藏: ").strip() or 0,
                        "share_count": input("  转发: ").strip() or 0,
                        "coin_count": input("  投币（可空）: ").strip() or 0,
                        "danmaku_count": input("  弹幕（可空）: ").strip() or 0,
                    }
                    payload = predictor.diagnose_draft(data, prescreen_label=str(ctx.get("label") or ""))
            except (PrescreenError, PredictionError) as exc:
                print(f"[提示] {exc}")
                continue
            print_recheck(payload)
            continue

        # 批量结果后输入序号 → 单条完整诊断
        if raw.isdigit() and last_keyword is not None:
            idx = int(raw)
            items = last_keyword["videos"]
            if 1 <= idx <= len(items):
                print_single(items[idx - 1], last_keyword)
            else:
                print(f"序号超出范围：请输入 1-{len(items)} 之间的数字。")
            continue
        if raw.isdigit():
            print("提示：请输入 BV 号或关键词；序号只在批量诊断结果之后可用。")
            continue

        is_keyword = not raw.lower().startswith("bv")
        if is_keyword:
            print(f"正在实时抓取「{raw}」在 B 站综合排序前 {C.LIVE_PAGES} 页并诊断…", flush=True)
        try:
            payload = predictor.diagnose(raw, force_refresh=refresh)
        except PredictionError as exc:
            print(f"[提示] {exc}")
            continue
        except Exception as exc:  # 兜底：不中断交互
            print(f"[出错] {type(exc).__name__}: {exc}")
            continue

        if payload["mode"] == "video":
            print_single(payload["videos"][0], payload)
            print("\n（继续输入新的 BV 号或关键词即可重新诊断；q 退出）")
        else:
            last_keyword = payload
            print_keyword(payload)
            print(f"\n（输入 1-{len(payload['videos'])} 看单条详情；或输入新的关键词按回车重新诊断；q 退出）")


def main() -> None:
    parser = argparse.ArgumentParser(description="B站视频内容质量诊断器（终端交互版）")
    parser.add_argument(
        "query", nargs="*",
        help="可选：BV 号 / 关键词；或 \"发布 领域|标题|时长分钟|发布时间\"、\"回填 领域|播放|赞|评|藏|转|币|弹|标题\"",
    )
    parser.add_argument("--refresh", action="store_true", help="忽略缓存，强制重新抓取实时数据")
    args = parser.parse_args()
    try:
        predictor = QualityPredictor()
    except PredictionError as exc:
        print(f"[未就绪] {exc}")
        sys.exit(1)
    if args.query:
        try:
            run_once(predictor, " ".join(args.query), refresh=args.refresh)
        except (PredictionError, PrescreenError) as exc:
            print(f"[提示] {exc}")
            sys.exit(2)
        return
    interactive(predictor)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
