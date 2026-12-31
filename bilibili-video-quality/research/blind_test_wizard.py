# -*- coding: utf-8 -*-
"""20 条盲测 · 交互答题器（阶段A 纯人工 → 自动锁定 → 阶段B 模型辅助 → 自动汇总）。

为什么要用人来答：
    老师明确要求「20 条纯人工 vs 模型辅助盲测」并留原始凭证（记录表 + 时间 +
    截图/照片），**不能由程序或 AI 代答**，否则就是伪造盲测记录。本脚本只做
    三件机械活：计时、落盘、锁定启封；档位必须由主评本人按屏幕信息判断。

用法（在 bilibili-video-quality 目录下）：
    python research/blind_test_wizard.py

流程：
    1. 阶段 A：逐条只显示匿名样本信息（领域/标题/时长/发布时间/形态/账号历史），
       主评给 档位（1=优质 2=达标 3=待优化）与 把握度（1-5），可选一句话理由；
       脚本自动计时、记录开始/结束时间，每答一条就落盘（断掉可续答）。
    2. 20 条填完 → 自动调用 blind_reveal.py：写 阶段A_锁定凭证.json 并按 SHA256
       锁定，然后才生成 阶段B_模型建议_启封版.csv。
    3. 阶段 B：显示模型建议档位+最高概率，主评逐条决定 坚持原判（直接回车）
       或 改判（输入 1/2/3），改判时可写一句理由。
    4. 自动调用 blind_test_score.py 输出 盲测结果.json，并询问是否重跑报告。

留证：
    - research/blind_test/阶段A_纯人工记录表.csv（含开始/结束时间、耗时）
    - research/blind_test/阶段B_模型辅助记录表.csv（含复判耗时、改判）
    - research/blind_test/阶段A_锁定凭证.json
    - research/blind_test/证据/阶段A_答题日志.txt / 阶段B_答题日志.txt（逐条带时间戳）
    另请对关键画面（阶段A完成汇总、锁定成功、阶段B完成汇总）截图，存 证据/。
"""

from __future__ import annotations

import csv
import hashlib
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

RESEARCH_DIR = Path(__file__).resolve().parent
BLIND_DIR = RESEARCH_DIR / "blind_test"
EVIDENCE_DIR = BLIND_DIR / "证据"
ANON_CSV = BLIND_DIR / "盲测_20条_匿名.csv"
A_CSV = BLIND_DIR / "阶段A_纯人工记录表.csv"
B_CSV = BLIND_DIR / "阶段B_模型辅助记录表.csv"
LOCK_JSON = BLIND_DIR / "阶段A_锁定凭证.json"
REVEAL_CSV = BLIND_DIR / "阶段B_模型建议_启封版.csv"
KEY_CSV = BLIND_DIR / "盲测答案_保密.csv"

LABELS = ["优质", "达标", "待优化"]
KEYMAP = {
    "1": "优质", "2": "达标", "3": "待优化",
    "优": "优质", "达": "达标", "待": "待优化",
    "优质": "优质", "达标": "达标", "待优化": "待优化",
}
CONF_DESC = {1: "完全没把握", 2: "不太有把握", 3: "一般", 4: "比较有把握", 5: "很有把握"}

A_COLS = ["盲测编号", "领域", "标题", "人工初判档位（优质/达标/待优化）", "人工置信度（1-5）",
          "耗时（秒）", "判断理由（一句话，可选）", "开始时间", "结束时间"]
B_COLS = ["盲测编号", "领域", "标题", "人工复判档位（看完模型后）", "是否改判（是/否）",
          "改判方向（如 达标→优质）", "备注/改判理由", "复判耗时（秒）", "复判时间"]


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ask(prompt: str, default: str | None = None) -> str:
    try:
        s = input(prompt).strip()
    except EOFError:
        return default if default is not None else ""
    return s


def parse_label(s: str) -> str | None:
    return KEYMAP.get(s.strip())


def read_anon() -> list[dict]:
    if not ANON_CSV.exists():
        raise SystemExit(f"缺少 {ANON_CSV}，请先确认文件没有被移动")
    return pd.read_csv(ANON_CSV, encoding="utf-8-sig", dtype=str).fillna("").to_dict("records")


def load_partial(path: Path, cols: list[str], key_col: str, filled_col: str) -> dict[str, dict]:
    """读取已填写的行（用于断点续答），返回 {盲测编号: row}。"""
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
    except Exception:
        return {}
    if key_col not in df.columns or filled_col not in df.columns:
        return {}
    df = df[df[filled_col].astype(str).str.strip() != ""]
    out = {}
    for r in df.to_dict("records"):
        out[str(r[key_col]).strip()] = {c: str(r.get(c, "") or "") for c in cols}
    return out


def write_csv(path: Path, cols: list[str], rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp.csv")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    os.replace(tmp, path)


def append_log(fname: str, line: str) -> None:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    with (EVIDENCE_DIR / fname).open("a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def show_item(i: int, n: int, r: dict, phase: str) -> None:
    print()
    print("-" * 62)
    print(f"[阶段{phase}] 第 {i}/{n} 条    盲测编号：{r['盲测编号']}")
    print(f"领域：{r['领域']}    内容形态：{r.get('内容形态', '') or '—'}")
    print(f"标题：{r['标题']}")
    print(f"时长：{r['时长']}    发布时间：{r['计划发布时间']}")
    print(f"账号历史：{r['账号历史参考']}")
    print("-" * 62)


# ---------------------------------------------------------------- 阶段 A

def run_phase_a(anon: list[dict]) -> list[dict]:
    filled = load_partial(A_CSV, A_COLS, "盲测编号", "人工初判档位（优质/达标/待优化）")
    rows: dict[str, dict] = {}
    # 以匿名表顺序重建 20 行，已填的沿用
    order = [r["盲测编号"] for r in anon]
    for r in anon:
        k = r["盲测编号"]
        rows[k] = filled.get(k) or {
            "盲测编号": k, "领域": r["领域"], "标题": r["标题"],
            "人工初判档位（优质/达标/待优化）": "", "人工置信度（1-5）": "",
            "耗时（秒）": "", "判断理由（一句话，可选）": "",
            "开始时间": "", "结束时间": "",
        }
    done = [k for k in order if rows[k]["人工初判档位（优质/达标/待优化）"].strip()]
    if done and len(done) < len(order):
        print(f"检测到阶段A已答 {len(done)}/{len(order)} 条，继续答剩余 {len(order) - len(done)} 条。")
    if len(done) == len(order):
        print(f"阶段A {len(order)} 条已全部填好，直接进入锁定。")
        return [rows[k] for k in order]

    print("\n" + "=" * 62)
    print("阶段A：纯人工独立判断（先别看任何模型建议/答案/预测明细）")
    print("=" * 62)
    print("判断目标：这条视频发布后，相对「它自己账号的历史表现（或同领域同期）」，")
    print("          大概落在哪一档？")
    print("  优质 = 明显好于该账号/同领域同期的常态（更容易上热门）")
    print("  达标 = 正常水平，波动不大的普通作品")
    print("  待优化 = 明显低于常态（标题/题材/时长/时段看起来就不占优）")
    print("按键：1=优质  2=达标  3=待优化；把握度 1-5（可只按数字后回车）")
    print("只准看屏幕上的信息，不要搜 B 站原视频，不要打开保密答案/预测明细。")
    print("每答完一条脚本会自动记时间与耗时并落盘；中途关掉可重跑续答。")
    if not ask("\n准备好了吗？输入 y 回车开始（其他键退出）: ").lower().startswith("y"):
        raise SystemExit("已退出，未改动记录。")

    for idx, r in enumerate(anon, 1):
        k = r["盲测编号"]
        if rows[k]["人工初判档位（优质/达标/待优化）"].strip():
            continue
        t0 = time.perf_counter()
        start = now_str()
        show_item(idx, len(anon), r, "A")
        while True:
            s = ask("档位 [1=优质 2=达标 3=待优化]: ")
            lab = parse_label(s)
            if lab:
                break
            print("  请输入 1 / 2 / 3（或 优质 / 达标 / 待优化）")
        while True:
            s = ask("把握度 [1-5，1=没把握 5=很有把握]: ")
            if s in {str(x) for x in range(1, 6)}:
                conf = int(s)
                break
            print("  请输入 1-5 的数字")
        elapsed = max(0.1, round(time.perf_counter() - t0, 1))
        end = now_str()
        reason = ask("理由（一句话，可留空直接回车）: ")
        rows[k].update({
            "人工初判档位（优质/达标/待优化）": lab,
            "人工置信度（1-5）": str(conf),
            "耗时（秒）": f"{elapsed:.1f}",
            "判断理由（一句话，可选）": reason,
            "开始时间": start, "结束时间": end,
        })
        write_csv(A_CSV, A_COLS, [rows[x] for x in order])
        append_log("阶段A_答题日志.txt",
                   f"{start} -> {end} | {k} | {lab} | 把握{conf}({CONF_DESC[conf]}) | {elapsed:.1f}s | {reason}")
        print(f"  → 记为【{lab}】/ 把握 {conf} / 用时 {elapsed:.1f} 秒  （已保存）")

    total = sum(float(rows[k]["耗时（秒）"] or 0) for k in order)
    print("\n" + "=" * 62)
    print(f"阶段A完成：20 条，总耗时 {total:.1f} 秒，平均 {total / len(order):.1f} 秒/条")
    print("请现在截图这一屏（带右下角系统时间），存到 research/blind_test/证据/。")
    print("=" * 62)
    print("接下来自动锁定阶段A并启封模型建议 —— 锁定后阶段A不能再改。")
    if not ask("确认锁定？输入 y 回车继续（其他键退出，已填记录会保留）: ").lower().startswith("y"):
        raise SystemExit("已暂停；阶段A已保存，重跑可继续锁定。")
    return [rows[k] for k in order]


# ---------------------------------------------------------------- 锁定 / 启封

def ensure_lock() -> None:
    if A_CSV.exists() and LOCK_JSON.exists():
        import json
        lock = json.loads(LOCK_JSON.read_text(encoding="utf-8"))
        if lock.get("sha256") == sha256(A_CSV):
            print("阶段A已锁定且未被改动，跳过锁定步骤。")
            return
        raise SystemExit("阶段A记录表在锁定后被修改过（与锁定凭证哈希不一致）。请与组员确认原因后再处理。")
    print("\n正在锁定阶段A并启封模型建议……")
    r = subprocess.run([sys.executable, str(RESEARCH_DIR / "blind_reveal.py")])
    if r.returncode != 0:
        raise SystemExit("锁定/启封失败，请把上面的提示截图发出来排查。")
    print("锁定成功：阶段A_锁定凭证.json 已生成（含 SHA256 与锁定时间）。")
    print("可截图此屏作为「先人工、后看模型」的证据。")


# ---------------------------------------------------------------- 阶段 B

def run_phase_b(anon: list[dict], a_rows: list[dict]) -> list[dict]:
    reveal = pd.read_csv(REVEAL_CSV, encoding="utf-8-sig", dtype=str).fillna("")
    sug = {str(r["盲测编号"]).strip(): r for r in reveal.to_dict("records")}
    a_map = {r["盲测编号"]: r for r in a_rows}
    filled = load_partial(B_CSV, B_COLS, "盲测编号", "人工复判档位（看完模型后）")
    order = [r["盲测编号"] for r in anon]
    rows: dict[str, dict] = {}
    for r in anon:
        k = r["盲测编号"]
        rows[k] = filled.get(k) or {
            "盲测编号": k, "领域": r["领域"], "标题": r["标题"],
            "人工复判档位（看完模型后）": "", "是否改判（是/否）": "",
            "改判方向（如 达标→优质）": "", "备注/改判理由": "",
            "复判耗时（秒）": "", "复判时间": "",
        }
    done = [k for k in order if rows[k]["人工复判档位（看完模型后）"].strip()]
    if done and len(done) < len(order):
        print(f"检测到阶段B已复判 {len(done)}/{len(order)} 条，继续剩余 {len(order) - len(done)} 条。")
    if len(done) == len(order):
        print("阶段B 20 条已全部完成。")
        return [rows[k] for k in order]

    print("\n" + "=" * 62)
    print("阶段B：看模型建议后复判（人机结合）")
    print("=" * 62)
    print("每条会显示：模型建议档位 + 最高概率（以及你阶段A的初判）。")
    print("请独立决定：坚持你原来的判断（直接回车），还是改判成别的档位（输入 1/2/3）。")
    print("不要因为「模型说了」就跟着改——改判要有你自己的理由，脚本会记录改没改。")
    if not ask("\n准备好了吗？输入 y 回车开始（其他键退出）: ").lower().startswith("y"):
        raise SystemExit("已退出，阶段A已锁定；重跑可继续阶段B。")

    for idx, r in enumerate(anon, 1):
        k = r["盲测编号"]
        if rows[k]["人工复判档位（看完模型后）"].strip():
            continue
        srow = sug.get(k, {})
        m_label = str(srow.get("模型建议档位", "")).strip()
        m_prob = str(srow.get("模型最高概率", "")).strip()
        a_lab = a_map[k]["人工初判档位（优质/达标/待优化）"]
        a_conf = a_map[k]["人工置信度（1-5）"]
        t0 = time.perf_counter()
        ts = now_str()
        show_item(idx, len(anon), r, "B")
        print(f"  模型建议：【{m_label}】（最高概率 {m_prob}）")
        print(f"  你的初判：【{a_lab}】（把握 {a_conf}）")
        while True:
            s = ask(f"复判（直接回车=坚持【{a_lab}】；输入 1=优质 2=达标 3=待优化 表示改判）: ")
            if s == "":
                final = a_lab
                break
            lab = parse_label(s)
            if lab:
                final = lab
                break
            print("  直接回车=坚持原判；或输入 1 / 2 / 3")
        elapsed = max(0.1, round(time.perf_counter() - t0, 1))
        changed = "否" if final == a_lab else "是"
        direction = "" if final == a_lab else f"{a_lab}→{final}"
        note = ""
        if final != a_lab:
            note = ask("改判理由（一句话，可留空直接回车）: ")
        else:
            note = "坚持原判"
        rows[k].update({
            "人工复判档位（看完模型后）": final,
            "是否改判（是/否）": changed,
            "改判方向（如 达标→优质）": direction or "—",
            "备注/改判理由": note,
            "复判耗时（秒）": f"{elapsed:.1f}",
            "复判时间": ts,
        })
        write_csv(B_CSV, B_COLS, [rows[x] for x in order])
        append_log("阶段B_答题日志.txt",
                   f"{ts} | {k} | 模型建议 {m_label}({m_prob}) | 初判 {a_lab} -> 复判 {final} | 改判={changed} | {elapsed:.1f}s | {note}")
        print(f"  → 最终【{final}】 / {'改判 ' + direction if changed == '是' else '坚持原判'} / 用时 {elapsed:.1f} 秒  （已保存）")

    tb = sum(float(rows[k]["复判耗时（秒）"] or 0) for k in order)
    print("\n" + "=" * 62)
    print(f"阶段B完成：20 条，总耗时 {tb:.1f} 秒，平均 {tb / len(order):.1f} 秒/条")
    print("请现在截图这一屏（带右下角系统时间），存到 research/blind_test/证据/。")
    print("=" * 62)
    return [rows[k] for k in order]


def main() -> int:
    print("=" * 62)
    print("20 条盲测 · 交互答题器（阶段A 纯人工 → 锁定 → 阶段B 模型辅助）")
    print("=" * 62)
    if not BLIND_DIR.exists():
        raise SystemExit(f"找不到 {BLIND_DIR}")
    anon = read_anon()
    if len(anon) != 20:
        raise SystemExit(f"匿名样本应为 20 条，当前 {len(anon)} 条")
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    append_log("盲测流程总日志.txt", f"===== 会话开始 {now_str()} =====")

    a_rows = run_phase_a(anon)
    ensure_lock()
    b_rows = run_phase_b(anon, a_rows)

    append_log("盲测流程总日志.txt", f"===== 阶段A+B 完成 {now_str()} =====")

    print("\n正在汇总盲测结果……")
    r = subprocess.run([sys.executable, str(RESEARCH_DIR / "blind_test_score.py")],
                       cwd=str(RESEARCH_DIR.parent))
    if r.returncode != 0:
        print("汇总脚本返回非零，请截图排查。")
        return r.returncode
    print("\n" + "=" * 62)
    print("盲测已全部完成并汇总！原始记录与日志：")
    print("  research/blind_test/阶段A_纯人工记录表.csv")
    print("  research/blind_test/阶段B_模型辅助记录表.csv")
    print("  research/blind_test/阶段A_锁定凭证.json")
    print("  research/blind_test/盲测结果.json")
    print("  research/blind_test/证据/  （日志 + 你的截图）")
    print("=" * 62)
    print("下一步：重跑报告（把第 6 节从「待实测」换成真实数字）")
    if ask("现在重跑 python research/build_report.py 吗？[Y/n]（回车=是）: ", default="").lower() in ("", "y", "yes"):
        print("正在重跑报告……")
        r2 = subprocess.run([sys.executable, str(RESEARCH_DIR / "build_report.py")],
                            cwd=str(RESEARCH_DIR.parent))
        if r2.returncode != 0:
            print("报告重跑失败，请手动在 bilibili-video-quality 目录运行：python research/build_report.py")
    else:
        print("已跳过。记得稍后在 bilibili-video-quality 运行：python research/build_report.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
