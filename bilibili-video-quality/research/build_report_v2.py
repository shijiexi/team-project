# -*- coding: utf-8 -*-
"""生成 10,000 条口径的《评测与审计报告》PDF（A4，简明、重证据）。

运行（项目根目录）：
    python research/build_report_v2.py

读取：
    research/data/results.json
    research/clean_testset/自测结果.json
    research/fairness/分组公平性审计.json
    research/blind_test/阶段A_纯人工记录表.csv、阶段B_模型辅助记录表.csv、盲测答案_保密.csv、证据/阶段A_过程照片/
输出：
    research/report/评测与审计报告.pdf（+ .html）
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
LABELS = ["待优化", "达标", "优质"]


def esc(x):
    return html.escape(str(x))


def pct(x, nd=1):
    return f"{float(x) * 100:.{nd}f}%"


def load_blind():
    bd = ROOT / "blind_test"
    a = pd.read_csv(bd / "阶段A_纯人工记录表.csv", encoding="utf-8-sig")
    b = pd.read_csv(bd / "阶段B_模型辅助记录表.csv", encoding="utf-8-sig")
    k = pd.read_csv(bd / "盲测答案_保密.csv", encoding="utf-8-sig")
    m = (a[["盲测编号", "领域", "标题", "人工初判档位（优质/达标/待优化）", "耗时（秒）"]]
         .merge(b[["盲测编号", "人工复判档位（看完模型后）", "是否改判（是/否）", "改判方向（如 达标→优质）", "备注/改判理由"]],
                on="盲测编号", how="left")
         .merge(k[["盲测编号", "真实档位", "模型预测", "模型最高概率", "baseline_type"]], on="盲测编号", how="left"))
    m = m.rename(columns={"人工初判档位（优质/达标/待优化）": "初判", "人工复判档位（看完模型后）": "复判",
                          "是否改判（是/否）": "改判", "改判方向（如 达标→优质）": "方向", "备注/改判理由": "理由",
                          "耗时（秒）": "耗时"})
    return m, json.loads((bd / "盲测结果.json").read_text(encoding="utf-8"))


def build_html() -> str:
    r = json.loads((ROOT / "data" / "results.json").read_text(encoding="utf-8"))
    meta = r["meta"]
    t1, t2, t3 = r["tier1"], r["tier2"]["metrics"], r["tier3"]["metrics"]
    th = r["tier3"]["threshold"]
    ab = r["abstain"]
    fair = json.loads((ROOT / "fairness" / "分组公平性审计.json").read_text(encoding="utf-8"))
    clean = json.loads((ROOT / "clean_testset" / "自测结果.json").read_text(encoding="utf-8"))
    blind, blind_res = load_blind()
    err = pd.read_csv(ROOT / "error_review" / "错例候选.csv")

    labels = LABELS[::-1]  # 优质/达标/待优化 for display

    # ---------- 小工具 ----------
    def cm_table(m, caption=""):
        cm = m["confusion_matrix"]  # rows 待优化/达标/优质
        cells = []
        for i, row in enumerate(cm):
            tds = []
            for j, v in enumerate(row):
                style = "background:#E9F3EE;font-weight:bold;" if i == j else ("background:#FDF2F4;color:#A33A44;" if False else "")
                tds.append(f'<td class="num" style="{style}">{v:,}</td>')
            cells.append(f"<tr><th>{LABELS[i]}</th>{''.join(tds)}<td class='num'><b>{sum(row):,}</b></td></tr>")
        head = "".join(f"<th class='num'>{l}</th>" for l in LABELS)
        html_tbl = (f"<table class='cm'><caption>{caption}</caption><thead><tr><th>真实 \\ 预测</th>{head}<th class='num'>合计</th></tr></thead>"
                    f"<tbody>{''.join(cells)}</tbody></table>")
        return html_tbl

    def prf_table(m, title="每类 Precision / Recall / F1（附分子分母）"):
        cm = m["confusion_matrix"]
        rows = []
        for i, l in enumerate(LABELS):
            tp = cm[i][i]
            fn_ = sum(cm[i]) - tp
            fp = sum(cm[k][i] for k in range(3)) - tp
            tn = m["n"] - tp - fp - fn_
            pc = m["per_class"][l]
            rows.append(f"<tr><td><b>{l}</b></td><td class='num'>{tp:,}</td><td class='num'>{fp:,}</td><td class='num'>{fn_:,}</td>"
                        f"<td class='num'>{tn:,}</td><td>{tp}/({tp}+{fp}) = {pc['precision']:.4f}</td>"
                        f"<td>{tp}/({tp}+{fn_}) = {pc['recall']:.4f}</td><td class='num'><b>{pc['f1']:.4f}</b></td>"
                        f"<td class='num'>{pc['support']:,}</td></tr>")
        return (f"<table><caption>{title}</caption><thead><tr><th>类别</th><th class='num'>TP</th><th class='num'>FP</th><th class='num'>FN</th>"
                f"<th class='num'>TN</th><th>Precision</th><th>Recall</th><th class='num'>F1</th><th class='num'>Support</th></tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table>")

    # ---------- 阶梯 ----------
    tier_rows = [
        ("1 最笨基线", f"多数类（恒判“达标”）", t1["accuracy"], t1["macro_f1"], "只会猜一个类；Accuracy = 1,571/3,509"),
        ("2 仅上下文", f"随机森林（{r['tier2']['selected']}，400 树）", t2["accuracy"], t2["macro_f1"], "领域+时长+时段+形态+账号历史（27 维）"),
        ("3 上下文+标题文本", f"逻辑回归 C={r['tier3']['selected_C']}（主方案）", t3["accuracy"], t3["macro_f1"], "在 2 上加标题统计 + 字符 TF-IDF"),
        ("3′ 代价阈值（备选）", f"逻辑回归 C={r['tier3']['selected_C']} + 权重 ({','.join(str(w) for w in th['weights_low_mid_high'])})",
         th["tuned_metrics"]["accuracy"], th["tuned_metrics"]["macro_f1"],
         f"测试代价 {th['test_cost_default']:,.0f}→{th['test_cost_tuned']:,.0f}（-{(1-th['test_cost_tuned']/th['test_cost_default'])*100:.1f}%），优质召回 {th['tuned_metrics']['per_class']['优质']['recall']:.3f}"),
    ]
    tier_tr = "".join(
        f"<tr{' class=hl' if i == 2 else ''}><td><b>{esc(a)}</b></td><td>{esc(b)}</td><td class='num'>{pct(c,2)}</td>"
        f"<td class='num'><b>{d:.4f}</b></td><td>{esc(e)}</td></tr>"
        for i, (a, b, c, d, e) in enumerate(tier_rows))

    # ---------- 分组审计 4 维 ----------
    audit_rows = []
    for dim, items in r["group_audit"].items():
        for it in items:
            audit_rows.append(
                f"<tr><td>{esc(dim)}</td><td>{esc(it['group'])}</td><td class='num'>{it['n']:,}</td>"
                f"<td class='num'>{pct(it['high_miss_rate'])}</td><td class='num'>{pct(it['high_false_discovery'])}</td>"
                f"<td class='num'>{pct(it['low_miss_rate'])}</td><td class='num'><b>{it['macro_f1']:.3f}</b></td></tr>")
    audit_tr = "".join(audit_rows)
    ga = r["group_audit"]
    hist = {x["group"]: x for x in ga["账号历史来源"]}
    dur = {x["group"]: x for x in ga["视频时长"]}
    sty = {x["group"]: x for x in ga["标题表达风格"]}

    # ---------- 公平性（按领域/基准） ----------
    dom_df = pd.DataFrame(fair["domain"])
    dom_tr = "".join(
        f"<tr><td>{esc(row['group'])}</td><td class='num'>{int(row['n']):,}</td>"
        f"<td class='num'>{int(row['n_待优化'])}</td><td class='num'>{int(row['n_优质'])}</td>"
        f"<td class='num'>{row['macro_f1']:.3f} [{row['mf1_lo']:.3f}, {row['mf1_hi']:.3f}]</td>"
        f"<td class='num'>{row['recall_优质']:.3f}</td><td class='num'>{row['recall_待优化']:.3f}</td>"
        f"<td class='num'>{pct(row['高估率'])}</td></tr>" for _, row in dom_df.iterrows())
    base_df = pd.DataFrame(fair["baseline"])
    base_tr = "".join(
        f"<tr><td><b>{esc(row['group'])}</b></td><td class='num'>{int(row['n']):,}</td>"
        f"<td class='num'>{row['macro_f1']:.3f}</td><td class='num'>{row['recall_优质']:.3f}</td>"
        f"<td class='num'><b>{row['recall_待优化']:.3f}</b></td><td class='num'>{row['acc']*100:.1f}%</td>"
        f"<td class='num'>{pct(row['高估率'])}</td></tr>" for _, row in base_df.iterrows())
    low = fair["abstain"]

    # ---------- 干净测试集 ----------
    lock = clean["lock"]
    major = clean["majority_baseline_on_lock"]
    lock_tier_rows = "".join(
        f"<tr><td>{l}</td><td class='num'>{lock['per_class'][l]['support']}</td>"
        f"<td class='num'>{lock['per_class'][l]['precision']:.4f}</td>"
        f"<td class='num'>{lock['per_class'][l]['recall']:.4f}</td>"
        f"<td class='num'><b>{lock['per_class'][l]['f1']:.4f}</b></td></tr>" for l in labels)
    dom_clean = clean["by_domain"]
    clean_dom_range = (min(v["accuracy"] for v in dom_clean.values()), max(v["accuracy"] for v in dom_clean.values()))
    funnel = " → ".join(f"{f['step'].split(' ',1)[-1]} {f['remaining']:,}" for f in
                        json.loads((ROOT / "clean_testset" / "锁定清单.json").read_text(encoding="utf-8"))["funnel"])

    # ---------- 盲测 ----------
    btr = []
    for _, row in blind.iterrows():
        changed = str(row["改判"]).strip() == "是"
        truth = row["真实档位"]
        init = row["初判"]
        final = row["复判"]
        model = row["模型预测"]
        if changed and final == model and final != truth:
            tag, color = "盲信（跟模型改错）", "#A33A44"
        elif changed and final == model and final == truth:
            tag, color = "跟模型改对", "#1F6E4E"
        elif (not changed) and init == truth and model != truth:
            tag, color = "坚持原判·纠正模型", "#1F6E4E"
        elif (not changed) and init != truth and model == truth:
            tag, color = "未采纳正确建议", "#8A5A00"
        elif init == truth and final == truth:
            tag, color = "两边都对", "#1F6E4E"
        elif init != truth and final != truth:
            tag, color = "两边都错", "#5A6B64"
        else:
            tag, color = "其他", "#5A6B64"
        btr.append(
            f"<tr><td><b>{esc(row['盲测编号'])}</b></td><td>{esc(row['领域'])}</td><td>{esc(init)}</td>"
            f"<td>{esc(model)}<span class='muted'>（{float(row['模型最高概率']):.2f}）</span></td>"
            f"<td>{esc(final)}</td><td>{esc(truth)}</td><td style='color:{color};font-weight:bold'>{tag}</td></tr>")
    btr = "".join(btr)
    photo_dir = ROOT / "blind_test" / "证据" / "阶段A_过程照片"
    photos = sorted(photo_dir.glob("阶段A_第*张_*.jpg"))
    photo_cells = []
    for p in photos:
        n = p.name.split("第")[1].split("张")[0]
        t = p.name.split("系统时间")[1].replace(".jpg", "")
        photo_cells.append(
            f"<div class='ph'><img src='{p.as_uri()}' /><div>第{n}张 · {esc(t)}</div></div>")
    photos_html = "".join(photo_cells)

    # ---------- 错例（节选 8 条：误报 4 + 漏报 4） ----------
    fp = err[err["error_type"] == "误报(判高)"]
    fn_ = err[err["error_type"] == "漏报(优质被判低)"]
    gd = fp[fp["title"].str.contains("郭德纲")].head(2)
    fp_sel = pd.concat([gd, fp[~fp["title"].str.contains("郭德纲")]]).head(4)
    fn_sel = fn_.head(4)
    err_rows = []
    for tag, sub in [("判高", fp_sel), ("判低", fn_sel)]:
        for _, row in sub.iterrows():
            t = str(row["title"]).replace("|", "｜")
            t = t[:30] + ("…" if len(t) > 30 else "")
            err_rows.append(f"<tr><td>{esc(row['sample_id'])}</td><td>{esc(row['category'])}</td><td>{esc(t)}</td>"
                            f"<td>{esc(row['label'])}→{esc(row['pred_label'])}</td><td class='num'>{row['p_max']:.2f}</td>"
                            f"<td class='num'>{int(row['auth_n_prior'])}</td><td>{tag}</td></tr>")
    err_rows = "".join(err_rows)

    # ---------- CSS ----------
    css = """
    * { box-sizing: border-box; }
    body { font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; color:#1A2420; font-size:10.2pt; line-height:1.62; margin:0; }
    h1 { font-size: 24pt; color:#124B36; margin: 0 0 4pt; line-height:1.3; }
    h2 { font-size: 14.5pt; color:#124B36; margin: 16pt 0 6pt; padding: 5pt 9pt; background:#E9F3EE; border-left: 5px solid #1F6E4E; border-radius: 3px; page-break-after: avoid; }
    h3 { font-size: 11.2pt; color:#1F6E4E; margin: 10pt 0 4pt; page-break-after: avoid; }
    p { margin: 4pt 0; }
    .muted { color:#5A6B64; font-size: 8.8pt; }
    .cover { padding: 6pt 0 4pt; border-bottom: 3px solid #1F6E4E; margin-bottom: 10pt; }
    .sub { font-size: 11.5pt; color:#1F6E4E; margin: 2pt 0 6pt; }
    .meta { font-size: 9.4pt; color:#374A42; line-height:1.65; }
    .chips { margin: 8pt 0 4pt; }
    .chip { display:inline-block; background:#E9F3EE; color:#124B36; font-size: 9.4pt; font-weight:bold; padding: 3pt 8pt; border-radius: 10pt; margin: 0 5pt 5pt 0; }
    .lead { background:#F0F7F3; border:1px solid #BFD8CC; border-left:5px solid #1F6E4E; padding: 8pt 11pt; border-radius: 5pt; margin: 8pt 0; }
    .warn { background:#FDF6EC; border:1px solid #F0D9B5; border-left:5px solid #B7791F; padding: 7pt 10pt; border-radius: 5pt; margin: 7pt 0; }
    .red { background:#FDF2F4; border:1px solid #F2C6CE; border-left:5px solid #A33A44; padding: 7pt 10pt; border-radius: 5pt; margin: 7pt 0; }
    table { border-collapse: collapse; width: 100%; margin: 6pt 0 9pt; font-size: 8.9pt; page-break-inside: avoid; }
    .two, .card, .lead, .warn, .red { page-break-inside: avoid; }
    caption { caption-side: top; text-align:left; font-weight:bold; color:#124B36; font-size:9.6pt; padding: 0 0 3pt; }
    th, td { border: 1px solid #D6E0DB; padding: 3pt 5pt; vertical-align: middle; }
    thead th { background:#E9F3EE; color:#124B36; font-weight:bold; }
    td.num, th.num { text-align: right; white-space: nowrap; }
    tr.hl td { background:#F0F7F3; }
    table.cm td { text-align:center; }
    .two { display:flex; gap: 10pt; }
    .two > div { flex:1; }
    .card { border:1px solid #D6E0DB; border-top: 4px solid #1F6E4E; border-radius: 5pt; padding: 7pt 9pt; background:#FBFDFC; }
    .card b.k { color:#124B36; }
    .bar-row { display:flex; align-items:center; gap:6pt; margin: 3pt 0; font-size: 9pt; }
    .bar-label { width: 138pt; color:#374A42; }
    .bar-track { flex:1; height: 11pt; background:#EEF4F0; border-radius: 4pt; position:relative; }
    .bar-fill { height: 11pt; border-radius: 4pt; background:#1F6E4E; }
    .bar-val { width: 62pt; text-align:right; font-weight:bold; color:#124B36; }
    .photos { display:flex; flex-wrap: wrap; gap: 4pt; margin: 5pt 0; }
    .ph { width: 19%; }
    .ph img { width: 100%; height: 74pt; object-fit: cover; border:1px solid #D6E0DB; border-radius: 3pt; }
    .ph div { font-size: 7.6pt; color:#5A6B64; text-align:center; }
    ul, ol { margin: 3pt 0 6pt 16pt; padding:0; }
    li { margin: 2pt 0; }
    .pagebreak { page-break-before: always; }
    .foot { margin-top: 12pt; border-top:1px solid #D6E0DB; padding-top: 5pt; font-size: 8.4pt; color:#5A6B64; }
    code { background:#F1F5F3; padding: 0 3pt; border-radius: 2pt; font-family: Consolas, monospace; font-size: 9pt; }
    """

    body = f"""
<div class="cover">
  <div class="muted">《大数据与人工智能》课程实践 · 第四组 · 2026-12-31</div>
  <h1>B 站视频「发布前潜力初筛」分类器<br/>评测与审计报告</h1>
  <div class="sub">待优化 / 达标 / 优质 三档 · 只用发布前信息 · 无目标泄漏 · 锁死测试集一次评估</div>
  <div class="meta">
    成员：<b>邹贤竹（P251012376）</b> 数据/标签口径/切分/交底　｜　<b>施杰熙（P251012358）</b> 建模/分组审计/盲测<br/>
    对标岗位：新媒体内容运营 / 选题编辑（B 站内容方向）　｜　招聘启事来源：https://m.zhipin.com/mpa/html/weijd/weijd-job/58e96652378599190n1-3d27EFtS<br/>
    GitHub 仓库：https://github.com/shijiexi/team-project　｜　报告日期：2026-12-31
  </div>
  <div class="chips">
    <span class="chip">原始采集 10,000 条</span><span class="chip">有效样本 8,586 条</span>
    <span class="chip">训练 5,077 / 锁死测试 3,509</span><span class="chip">锁定干净测试集 800 条</span>
    <span class="chip">主方案 Acc 46.54% · Macro-F1 0.4626</span>
  </div>
</div>

<div class="lead">
<b>是什么 / 有什么用 / 解决什么。</b> 这是一条命令可复现的三档分类器：输入<b>发布前就能拿到</b>的领域、时长、计划发布时间、内容形态、标题与账号历史基准，
输出「相对该账号自身历史水平」的待优化 / 达标 / 优质。它解决选题会与排期时「没有数据只能凭感觉排序」的问题，
把编辑的时间先给优质候选、把低置信样本交给人工；<b>不预测爆款、不自动审批、不评价作者</b>。
发布后的点赞 / 评论 / 收藏 / 转发<b>只用于打标签，绝不进入特征</b>。
</div>

<div class="warn">
<b>一页结论（先看这 5 行）：</b><br/>
① 主方案（上下文 + 标题文本 · LR C=0.3）锁死测试 <b>Acc 46.54%、Macro-F1 0.4626</b>；最笨基线（恒判达标）Acc 44.77%、Macro-F1 0.2062。<b>准确率只高 1.77 个百分点</b>，Macro-F1 提升主要来自三类都有召回。<br/>
② 训练期按账号 GroupKFold(5)：主方案 CV 0.5285±0.0251，仅上下文随机森林 0.5294±0.0047 —— 标题文本增益不显著，<b>不宣称稳定提升</b>。<br/>
③ 锁定干净测试集（800 条，7 条规则先写死后抽）<b>Acc 47.75%、Macro-F1 0.4785</b>（多数类 39.75%）；同模型全量测试集 46.54% / 0.4626。<b>干净集只高 1.2pp，瓶颈是发布前信号弱，不是数据脏</b>；<b>85 分在这一口径下不现实，不造假、不换阈值、不上发布后特征</b>。<br/>
④ 低置信（max p&lt;0.45）占 32.4% 必须转人工；自动区 67.6% 准确率 51.5%，<b>只能分流、不能自动审批</b>。<br/>
⑤ 20 条盲测（2026-12-30 实录，n=20 仅作定性）：纯人工 25.0% → 模型单独 35.0% → 人机结合 35.0%；10 次改判方向全部跟模型，其中 <b>6 条盲信改错</b>、4 条跟对，坚持原判纠正模型 1 条。<b>模型建议只能当第二意见</b>。
</div>

<h2>1　标签口径、观察窗与防泄漏切分</h2>
<div class="two">
  <div class="card">
    <b class="k">标签 y（发布后，只用于打标）</b><br/>
    四项互动率（点赞 0.25 / 评论 0.25 / 收藏 0.30 / 转发 0.20）→ 同领域训练期百分位加权 <b>E</b>（0–1）→ <code>ratio = E ÷ 历史基准 E</code>。<br/>
    历史基准：同账号更早成熟作品 E 中位（优先，<b>3,989 条 / 46.5%</b>）；否则同领域更早成熟作品中位（此前 ≥10 条，<b>4,597 条 / 53.5%</b>）；都没有的 75 条剔除。<br/>
    三档阈值只用训练期 ratio 的 30% / 70%：<b>q30 = 0.8085，q70 = 1.1685</b>，测试期不改。
  </div>
  <div class="card">
    <b class="k">样本流与切分（防泄漏）</b><br/>
    10,000 采集 → 满 7 天观察窗 8,661 → 有历史基准 <b>8,586</b>。<br/>
    按 <b>发布时间</b>切：训练 <b>5,077</b>（&lt;2026-11-01）/ 锁死测试 <b>3,509</b>（≥2026-11-01）；2,293 / 2,584 个作者，<b>259 个作者跨期</b>（历史特征只用更早作品，合法）。<br/>
    开发验证只用训练期，按作者 <b>GroupKFold(5)</b>；测试集不参与选模型、调阈值、选词表，<b>只评一次</b>。
  </div>
</div>
<div class="red">
<b>严禁入模（硬边界）：</b>本作品的播放 / 点赞 / 评论 / 收藏 / 转发 / 投币 / 弹幕；由它们算出的四项互动率、表现分 E、相对倍率 ratio、三档标签；测试集标签与统计量。
特征只有发布前信息：领域、时长、发布小时/星期/周末、内容形态、标题统计 + 字符 TF-IDF（≤12,000 维）、账号历史（条数/中位 E/中位点赞率/距上条天数）、领域历史中位、历史基准 baseline。
</div>

<h2>2　阶梯评测：三档对照、混淆矩阵与阈值取舍</h2>
<table>
<caption>表 2-1　阶梯对照（锁死测试集 n = 3,509；随机种子 42）</caption>
<thead><tr><th>阶梯</th><th>模型</th><th class="num">测试准确率</th><th class="num">测试 Macro-F1</th><th>说明</th></tr></thead>
<tbody>{tier_tr}</tbody></table>

<div class="two">
  <div>
    {cm_table(t3, f"表 2-2　主方案混淆矩阵（n={t3['n']:,}；行=真实，列=预测）")}
  </div>
  <div>
    <div class="card" style="margin-top:6pt">
      <b class="k">Macro-F1 的来源（不被均值骗）</b>
      <div class="bar-row"><div class="bar-label">多数类 Macro-F1</div><div class="bar-track"><div class="bar-fill" style="width:{t1['macro_f1']*100:.1f}%;background:#9DB8AA"></div></div><div class="bar-val">{t1['macro_f1']:.4f}</div></div>
      <div class="bar-row"><div class="bar-label">仅上下文 · 随机森林</div><div class="bar-track"><div class="bar-fill" style="width:{t2['macro_f1']*100:.1f}%;background:#5B9A7C"></div></div><div class="bar-val">{t2['macro_f1']:.4f}</div></div>
      <div class="bar-row"><div class="bar-label">主方案 · LR C=0.3</div><div class="bar-track"><div class="bar-fill" style="width:{t3['macro_f1']*100:.1f}%"></div></div><div class="bar-val">{t3['macro_f1']:.4f}</div></div>
      <div class="bar-row"><div class="bar-label">主方案 · 准确率</div><div class="bar-track"><div class="bar-fill" style="width:{t3['accuracy']*100:.1f}%;background:#C9A227"></div></div><div class="bar-val">{t3['accuracy']*100:.2f}%</div></div>
      <div class="bar-row"><div class="bar-label">多数类 · 准确率</div><div class="bar-track"><div class="bar-fill" style="width:{t1['accuracy']*100:.1f}%;background:#C9A227;opacity:.55"></div></div><div class="bar-val">{t1['accuracy']*100:.2f}%</div></div>
      <div class="muted" style="margin-top:4pt">准确率只高 1.77pp；Macro-F1 从 0.206→0.463 主要因为不再只猜一个类。仅上下文随机森林 Macro-F1 已 0.4484，说明大部分信号来自时长/历史基准等上下文。</div>
    </div>
  </div>
</div>

{prf_table(t3)}
<p class="muted">Macro-F1 = (0.4017 + 0.5000 + 0.4860) / 3 = <b>0.4626</b>；Accuracy = (433 + 660 + 540) / 3,509 = <b>0.4654</b>；Weighted-F1 = 0.4720。
训练期 5 折 GroupKFold：仅上下文随机森林 0.5294±0.0047、主方案 0.5285±0.0251；各折 Macro-F1 见 <code>research/data/results.json</code>。</p>

<div class="two">
  <div class="card">
    <b class="k">代价阈值（备选，不改主方案）</b><br/>
    只在训练期 OOF 概率上网格搜索类别乘子，得 (待优化, 达标, 优质) = ({','.join(str(w) for w in th['weights_low_mid_high'])})。
    训练期代价 {th['oof_cost_default']:,.0f} → {th['oof_cost_tuned']:,.0f}；测试代价 {th['test_cost_default']:,.0f} → {th['test_cost_tuned']:,.0f}（-{(1-th['test_cost_tuned']/th['test_cost_default'])*100:.1f}%）。
    代价矩阵：真实待优化误判达标 1、误判优质 4；真实达标误判优质 2；真实优质漏成待优化 5。<br/>
    <b>取舍：</b>代价阈值 Acc 升至 {pct(th['tuned_metrics']['accuracy'],2)}，但 Macro-F1 降到 {th['tuned_metrics']['macro_f1']:.4f}，优质召回从 {t3['per_class']['优质']['recall']:.3f} 降到 {th['tuned_metrics']['per_class']['优质']['recall']:.3f} —— 更保守但漏优质更多，<b>主报告保留默认 argmax</b>。
  </div>
  <div class="card">
    <b class="k">低置信转人工与校准</b><br/>
    <code>max p &lt; 0.45</code> 的测试样本 <b>{ab['n_refer_human']:,}/{t3['n']:,}（{pct(fair['abstain']['low_share'])}）</b>转人工，这部分准确率仅 {pct(fair['abstain']['low_acc'])}；自动区 {ab['n_auto']:,} 条（{pct(ab['coverage'])}）准确率 <b>{pct(ab['auto_accuracy'])}</b>、Macro-F1 {ab['auto_macro_f1']:.4f}。<br/>
    公平性审计 ECE = <b>{fair['ece']:.3f}</b>；0.4–0.5 区间 {pct(fair['calibration'][1]['覆盖占比'])}、实际准确率 {pct(fair['calibration'][1]['实际准确率'])}；≥0.8 仅 109 条（3.1%）准确率 76.1%。<b>p_max 只能当排序信号，不能当概率承诺，任何档位都不能自动审批。</b>
  </div>
</div>

<h2>3　分组审计：误差在哪些子群更大</h2>
<table>
<caption>表 3-1　四维分组误差审计（锁死测试集 n=3,509）</caption>
<thead><tr><th>维度</th><th>子群</th><th class="num">n</th><th class="num">优质漏报率</th><th class="num">优质误报率(FDR)</th><th class="num">待优化漏报率</th><th class="num">子群 Macro-F1</th></tr></thead>
<tbody>{audit_tr}</tbody></table>
<p class="muted">定义：优质漏报率 = 真实优质中被判非优质的比例；优质误报率 = 预测优质中实际非优质的比例；待优化漏报率 = 真实待优化中被判非待优化的比例。</p>

<div>
  <div>
    <table>
    <caption>表 3-2　按领域（1,000 次 bootstrap 95% CI）</caption>
    <thead><tr><th>领域</th><th class="num">n</th><th class="num">真实低档</th><th class="num">真实优质</th><th class="num">Macro-F1 [CI]</th><th class="num">优质召回</th><th class="num">待优化召回</th><th class="num">高估率</th></tr></thead>
    <tbody>{dom_tr}</tbody></table>
  </div>
  <div>
    <table>
    <caption>表 3-3　按历史基准来源</caption>
    <thead><tr><th>基准来源</th><th class="num">n</th><th class="num">Macro-F1</th><th class="num">优质召回</th><th class="num">待优化召回</th><th class="num">准确率</th><th class="num">高估率</th></tr></thead>
    <tbody>{base_tr}</tbody></table>
    <div class="lead" style="font-size:9.2pt">
    <b>三条最该记住的偏差：</b><br/>
    ① <b>有账号历史组</b>准确率 62.5% 更高，但「待优化」漏报 <b>{pct(hist['账号历史']['low_miss_rate'])}</b>（几乎不判低档）；冷启动组待优化漏报 {pct(hist['领域同期']['low_miss_rate'])}。<br/>
    ② <b>时长两端最差</b>：≤1 分钟优质漏报 {pct(dur['≤1分钟']['high_miss_rate'])}、Macro-F1 {dur['≤1分钟']['macro_f1']:.3f}；&gt;20 分钟待优化漏报 {pct(dur['>20分钟']['low_miss_rate'])}，但优质漏报最低 {pct(dur['>20分钟']['high_miss_rate'])}（长视频更常被判高）。<br/>
    ③ <b>标题风格差异变小</b>：疑问/感叹式优质漏报 {pct(sty['疑问/感叹式标题']['high_miss_rate'])} vs 陈述式 {pct(sty['陈述式标题']['high_miss_rate'])}；领域里旅行待优化召回最低、健身优质召回最低。
    </div>
  </div>
</div>

<h2>4　锁定干净测试集自测（回应「出一份测试集自己测」）</h2>
<p><b>做法：</b>只从锁死测试期里，按 <b>7 条看分前写死</b>的干净规则筛候选，再按领域×档位分层抽 <b>800 条</b>（8 领域各 100）；取样顺序由 <code>sha1(种子|bvid)</code> 决定，<b>2026-12-31 冻结并写入 SHA256</b>，<code>evaluate_testset.py</code> 先验哈希再报分，<b>不参与训练/调参</b>。
规则：R1 满 9 天（≥216h）｜R2 标题含中文 4–50 字且同题唯一｜R3 平台分区不属其他领域（「日常」除外）｜R4 baseline≥0.15｜R5 播放≥3000｜R6 离 q30/q70 阈值 &gt;5%｜R7 锁死测试期。
漏斗：{esc(funnel)}。</p>

<div class="two">
  <div>
    <table>
    <caption>表 4-1　锁定集 vs 全量测试集 vs 多数类</caption>
    <thead><tr><th>口径</th><th class="num">条数</th><th class="num">准确率</th><th class="num">Macro-F1</th><th class="num">Weighted-F1</th></tr></thead>
    <tbody>
      <tr class="hl"><td><b>锁定干净测试集</b></td><td class="num">{lock['n']}</td><td class="num"><b>{pct(lock['accuracy'],2)}</b></td><td class="num"><b>{lock['macro_f1']:.4f}</b></td><td class="num">{lock['weighted_f1']:.4f}</td></tr>
      <tr><td>同一模型 · 全量测试集（未清洗）</td><td class="num">{clean['full_test_3509']['n']:,}</td><td class="num">{pct(clean['full_test_3509']['accuracy'],2)}</td><td class="num">{clean['full_test_3509']['macro_f1']:.4f}</td><td class="num">{clean['full_test_3509']['weighted_f1']:.4f}</td></tr>
      <tr><td>多数类基线（恒判达标）· 锁定集</td><td class="num">{major['n']}</td><td class="num">{pct(major['accuracy'],2)}</td><td class="num">{major['macro_f1']:.4f}</td><td class="num">{major['weighted_f1']:.4f}</td></tr>
    </tbody></table>
    <p class="muted">锁定集比多数类高 <b>+{clean['vs_majority_pp']:.2f}pp</b>；自动区（p≥0.45，覆盖 66.25%）准确率 53.02%、Macro-F1 0.5296；分领域准确率 {clean_dom_range[0]*100:.0f}%–{clean_dom_range[1]*100:.0f}%。</p>
  </div>
  <div>
    <table>
    <caption>表 4-2　锁定集分档（n=800）</caption>
    <thead><tr><th>档位</th><th class="num">条数</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th></tr></thead>
    <tbody>{lock_tier_rows}</tbody></table>
    <div class="warn" style="font-size:9.2pt">
    <b>怎么读：</b>干净集比全量集只高 1.2 个百分点。说明<b>排除了跨领域、重复、低播放、边界标签之后，模型上限仍在 48% 左右</b>，瓶颈是「发布前信息 → 互动率档位」信号弱，不是数据脏。
    所以：干净集看上限，全量集看真实可用水平，<b>两个数一起给、不挑好看的报</b>；<b>85 分不现实，不靠调阈值或挑样本凑分</b>。
    </div>
  </div>
</div>

<div class="pagebreak"></div>
<h2>5　20 条盲测：原始凭证、盲信偏差与纠偏</h2>
<p><b>流程（防污染）：</b>从测试集按真实档位分层抽 20 条（只给领域/标题/时长/计划发布时间/内容形态/账号历史参考，不给标签与模型预测）→ <b>阶段 A 纯人工独立判档</b>（逐条计时、拍屏留证）→ <code>blind_reveal.py</code> 生成 <b>SHA256 锁定凭证</b>（locked_at 2026-12-30 19:46:44，<code>0a034b64…</code>，当前哈希一致）→ 才启封阶段 B 模型建议 → 人工复判（记录是否改判）。</p>
<table>
<caption>表 5-1　20 条盲测逐条凭证（原文记录见 research/blind_test/ 两张记录表）</caption>
<thead><tr><th>编号</th><th>领域</th><th>人工初判</th><th>模型建议（最高概率）</th><th>人工复判</th><th>真实档位</th><th>归类</th></tr></thead>
<tbody>{btr}</tbody></table>

<div class="two">
  <div class="card">
    <b class="k">汇总（n=20，仅作方向性观察）</b><br/>
    纯人工 Acc <b>25.0%（5/20）</b>、Macro-F1 0.245、平均 24.8 秒/条；模型单独 <b>35.0%（7/20）</b>、Macro-F1 0.351；人机结合 <b>35.0%（7/20）</b>、Macro-F1 0.343、平均 20.3 秒/条（耗时降 18%）。<br/>
    改判 <b>10 条，方向全部与模型建议一致</b>：<b>盲信改错 6 条</b>（B04/B09/B11/B16/B18/B19，其中 B09、B18 原判正确被改错）、跟模型改对 4 条（B01/B07/B14/B17）；未改判中坚持原判纠正模型 1 条（B20）、未采纳正确建议 1 条（B08）。
  </div>
  <div class="card">
    <b class="k">口径诚实说明</b><br/>
    盲测于 <b>12-30</b> 在 3,200 条口径下完成；12-31 数据扩到 10,000 后阈值由 0.7906/1.2135 变为 0.8085/1.1685，复核 20 条中 <b>15 条标签不变、5 条（B01/B03/B04/B05/B18）跨档</b>。为不篡改原始凭证，<b>未重做人工流程、未修改记录</b>；盲测只作「流程 + 盲信/纠偏现象」的定性证据，<b>不并入主评估指标</b>。
  </div>
</div>

<h3>原始过程照片（阶段 A，20 张，系统时间 19:26–19:45；完整原图见压缩包 research/blind_test/证据/阶段A_过程照片/）</h3>
<div class="photos">{photos_html}</div>
<p class="muted">每张已裁剪掉键盘，保留终端作答区 + 任务栏 + 右下角系统时间；与记录表 20 条时间窗（19:23:48–19:44:36）逐条对应。另有阶段 A/B 答题日志、阶段 A 锁定凭证、阶段 B 启封版建议、记录表 SHA256。</p>

<div class="pagebreak"></div>
<h2>6　典型错例与边界清单</h2>
<table>
<caption>表 6-1　高置信错例节选（全部 20 条见 research/error_review/错例与边界清单.md）</caption>
<thead><tr><th>编号</th><th>领域</th><th>标题（截断）</th><th>真实→预测</th><th class="num">置信</th><th class="num">历史条数</th><th>类型</th></tr></thead>
<tbody>{err_rows}</tbody></table>

<div class="two">
  <div class="card">
    <b class="k">A. 模型看不见的混杂因素</b>
    <ul>
      <li>封面与画面：封面图/大字、首帧、剪辑节奏、画质；标题相同封面不同可差一档。</li>
      <li>内容本身：教程是否真干货、测评是否客观、剧情/表演、口播与字幕质量。</li>
      <li>出镜人与粉丝基础：粉丝量、黏性、人设、历史爆款推荐权重（未采集）。</li>
      <li>发布后外部因素：热点、平台活动/流量扶持、投流、同类竞争、节假日。</li>
      <li>完播率 / 平均观看时长（数据里没有，却直接影响推荐）。</li>
      <li>发布后的流量池随机性：单次快照分不清「内容差」和「运气差」。</li>
      <li>账号全量历史：基准只用被采到的更早作品，1–3 条历史极不稳。</li>
    </ul>
  </div>
  <div class="card">
    <b class="k">B. 采样偏差与标签边界</b>
    <ul>
      <li>非概率抽样：搜索综合/播放/收藏/弹幕排序 + 时间窗检索，头部高播放占比高。</li>
      <li>领域来自搜索词：10.5% 落其他领域核心分区（如「旅行」搜到郭德纲相声、游戏「星海旅行」攻略），是标签噪声。</li>
      <li>单时点快照（12-24 采 3,200 + 12-31 扩 6,800）；无 24h/72h/7d 序列；测试期更晚、存在时期漂移（待优化 24.0% vs 30.0%）。</li>
      <li>53.5% 入模样本回退领域同期基准；10,000 条来自 5,529 个作者，其中 1,396 个有 ≥2 条（入模作者 4,618 个，1,174 个有 ≥2 条）。</li>
      <li>文本只有标题 1–2 gram + 统计；对韩文/英文/emoji/黑话弱。</li>
      <li>标签是「相对基准档位」，换权重/阈值/基准会换档；含流量池随机性。</li>
    </ul>
  </div>
</div>
<div class="red">
<b>C. 产品与伦理底线：</b>① 不自动审批：低置信 32.4% 转人工，自动区准确率 51.5%，只能排序/分流；② 不预测爆款、不评价作者、不用于招聘/信贷/保险；③ 人工保留最终判断：合规/版权/品牌安全/重大选题/商业合作，以及冷启动、历史 1–3 条、超长/超短视频、领域不匹配样本，一律人工拍板；④ 脱敏表保留标题文本，禁止重新识别作者。
</div>

<h2>7　复现命令、文件与分工</h2>
<div class="two">
  <div class="card">
    <b class="k">一键复现（Python 3.13）</b>
    <div class="mono" style="font-family:Consolas,monospace;font-size:9pt;line-height:1.55;background:#F1F5F3;padding:6pt 8pt;border-radius:4pt">
      pip install -r requirements.txt<br/>
      python research/run_experiment.py<br/>
      python research/evaluate_testset.py<br/>
      python research/fairness_audit.py<br/>
      python research/build_report_v2.py
    </div>
    <span class="muted">随机种子 42；① 重建脱敏表与全部指标；② 锁定集验哈希→重训→报分；③ 公平性审计；④ 生成本报告 PDF。</span>
  </div>
  <div class="card">
    <b class="k">分工与归属</b><br/>
    <b>邹贤竹 P251012376</b>：数据采集/扩样、标签口径（E / 基准 / 阈值 / 观察窗）、防泄漏切分、锁定干净测试集规则与抽签、错例与边界清单、报告与 PPT 统稿。<br/>
    <b>施杰熙 P251012358</b>：建模与阶梯评测、代价阈值、分组公平性审计与 bootstrap/校准、20 条盲测流程与凭证、GitHub 仓库与 PR 互审。<br/>
    <span class="muted">答辩后修订按 GitHub Issue 逐条改，2027-01-01 18:00 前以 PR 合入 main；仓库：github.com/shijiexi/team-project。</span>
  </div>
</div>
<div class="foot">
交付索引：README.md（复现命令）｜ DATA_CARD.md ｜ MODEL_CARD.md ｜ research/data/analysis_table_desensitized.csv（8,586×29）｜ research/data/results.json ｜ research/clean_testset/（锁定 800 条 + 自测报告）｜ research/blind_test/（记录表 + 证据）｜ research/error_review/错例与边界清单.md ｜ research/fairness/分组公平性审计.md ｜ 汇报演示_12月31日.pptx
</div>
"""
    return f"<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'><title>评测与审计报告</title><style>{css}</style></head><body>{body}</body></html>"


def main():
    from playwright.sync_api import sync_playwright

    html_path = REPORT_DIR / "评测与审计报告.html"
    pdf_path = REPORT_DIR / "评测与审计报告.pdf"
    html_path.write_text(build_html(), encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        page.goto(html_path.resolve().as_uri(), wait_until="load")
        page.pdf(path=str(pdf_path), format="A4", print_background=True,
                 margin={"top": "14mm", "bottom": "15mm", "left": "13mm", "right": "13mm"},
                 display_header_footer=True, header_template="<span></span>",
                 footer_template="<div style='font-size:8px;color:#64748b;width:100%;text-align:center;'>"
                                 "<span class='pageNumber'></span> / <span class='totalPages'></span></div>")
        browser.close()
    print("wrote", pdf_path, f"{pdf_path.stat().st_size/1024:.0f} KB")


if __name__ == "__main__":
    main()
