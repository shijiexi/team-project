# -*- coding: utf-8 -*-
"""生成《评测与审计报告》PDF 与 汇报演示 PDF（PPT 的 PDF 版）。

运行：python research/build_report.py
输出：
    research/report/评测与审计报告.html / .pdf
    research/report/汇报演示.html / .pdf

如需改封面组号/姓名，改下方 GROUP_INFO 后重跑。
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research.common import (  # noqa: E402
    BLIND_DIR, ERROR_DIR, OUT_DIR, REPORT_DIR,
)

GROUP_INFO = "组号：第 ___ 组　成员：______（学号 ______）、______（学号 ______）"
JOB_INFO = "对标岗位：新媒体内容运营 / 选题编辑（B站内容方向）　招聘启事来源：______（提交前补链接）"
REPO_INFO = "GitHub 仓库：______（提交前补链接）"

LABELS = ["待优化", "达标", "优质"]
LABELS_HI = ["优质", "达标", "待优化"]

CAUSE = {
    "S1626": "账号历史仅 3 条、中位数 0.010 极低，基准失真",
    "S1131": "猎奇/故事化标题高估；实际互动低；封面与内容质量未入模",
    "S1704": "「合集/超大份」套路词＋仅 1 条历史，基准噪声大",
    "S1071": "长标题堆关键词＋形态误判；单条历史",
    "S0776": "领域标签噪声（数码采到游戏化内容），黑话被当高潜力",
    "S1549": "「十年博主/自用分享」人设词高估，粉丝向互动未必高",
    "S1636": "标题极短＋冷启动，仅凭测评/合集先验判高",
    "S1093": "对比话题＋测评词高估；短视频与长视频混模",
    "S0864": "18 秒极短视频＋极短标题＋冷启动，见「训练」词即判高",
    "S1217": "口语化低信息标题＋低历史基准，误判偏高",
    "S0977": "外文/emoji/中字粉丝向；文本模型对搬运字幕不敏感",
    "S1257": "超长实况合集（5.3h）被时长特征压低，实际粉丝黏性强",
    "S1448": "生活流叙事标题，模型偏向测评/教程词而低估",
    "S0865": "搬运/合集型超长视频（34.5h），时长分布异常",
    "S0801": "妆教标题常见被低估；方圆脸/全脸妆教实为高收藏刚需",
    "S1096": "美妆长合集/清单＋感叹号，标题套路被低估",
    "S0856": "感叹/疑问标题被当成夸张标题党；实际体验类高互动",
    "S0721": "时效资讯（涨价＋当月推荐）没有时间/热点特征，被压低",
    "S0976": "连载教程（2）被当常规教程，模型低估教程/连载价值",
    "S1659": "干货/底妆词堆叠，模型对「纯干货/遮瑕」信号不敏感",
}
SELECTED_ERROR_IDS = ["S1626", "S1131", "S1704", "S1071", "S0776", "S1549", "S1636",
                      "S1093", "S0864", "S1217", "S0977", "S1257", "S1448", "S0865",
                      "S0801", "S1096", "S0856", "S0721", "S0976", "S1659"]


def esc(x):
    return html.escape(str(x))


def pct(x, nd=1):
    return f"{100.0 * float(x):.{nd}f}%"


def conf_matrix_html(m: dict, caption: str) -> str:
    cm = m["confusion_matrix"]
    rows = []
    for i, lab in enumerate(LABELS):
        cells = "".join(f"<td class='num'>{v}</td>" for v in cm[i])
        rows.append(f"<tr><th>{lab}（真实）</th>{cells}<td class='num'>{sum(cm[i])}</td></tr>")
    col_sums = [sum(cm[i][j] for i in range(3)) for j in range(3)]
    tot = sum(col_sums)
    foot = "".join(f"<td class='num'>{v}</td>" for v in col_sums)
    return f"""
    <table class="cm">
      <caption>{esc(caption)}（n={tot}）</caption>
      <thead><tr><th>真实 \\ 预测</th><th>待优化</th><th>达标</th><th>优质</th><th>合计</th></tr></thead>
      <tbody>{''.join(rows)}<tr><th>预测合计</th>{foot}<td class='num'>{tot}</td></tr></tbody>
    </table>"""


def per_class_rows(m: dict) -> str:
    out = []
    total = m["n"]
    cm = m["confusion_matrix"]
    for i, lab in enumerate(LABELS):
        tp = cm[i][i]
        fn = sum(cm[i]) - tp
        fp = sum(cm[j][i] for j in range(3)) - tp
        tn = total - tp - fp - fn
        pc = m["per_class"][lab]
        p_frac = f"{tp}/({tp}+{fp})" if (tp + fp) else "0/0"
        r_frac = f"{tp}/({tp}+{fn})" if (tp + fn) else "0/0"
        out.append(
            f"<tr><td>{lab}</td><td class='num'>{tp}</td><td class='num'>{fp}</td>"
            f"<td class='num'>{fn}</td><td class='num'>{tn}</td>"
            f"<td>{p_frac} = {pc['precision']:.3f}</td>"
            f"<td>{r_frac} = {pc['recall']:.3f}</td>"
            f"<td>{pc['f1']:.3f}</td><td class='num'>{pc['support']}</td></tr>"
        )
    return "".join(out)


def tier_table(r: dict) -> str:
    t1 = r["tier1"]
    t2 = r["tier2"]["metrics"]
    t3 = r["tier3"]["metrics"]
    t3t = r["tier3"]["threshold"]["tuned_metrics"]
    rows = [
        ("1 最笨基线", t1["model"], t1["accuracy"], t1["macro_f1"], "0.183 来自三档各 F1 求平均"),
        ("2 仅上下文", t2["model"], t2["accuracy"], t2["macro_f1"], "领域+时长+时段+形态+账号历史"),
        ("3 上下文+标题文本", t3["model"], t3["accuracy"], t3["macro_f1"], "在 2 的基础上加标题字符 TF-IDF + 标题统计"),
        ("3′ 代价阈值（备选）", t3t["model"], t3t["accuracy"], t3t["macro_f1"], "只改判定阈值，不改模型；测试集代价更低但 Macro-F1 降"),
    ]
    html_rows = "".join(
        f"<tr><td>{esc(a)}</td><td>{esc(b)}</td><td class='num'>{pct(c)}</td><td class='num'>{d:.4f}</td><td>{esc(e)}</td></tr>"
        for a, b, c, d, e in rows)
    return f"""<table class="tbl"><thead><tr><th>阶梯</th><th>模型</th><th>测试集准确率</th><th>测试集 Macro-F1</th><th>说明</th></tr></thead>
    <tbody>{html_rows}</tbody></table>"""


def cv_table(r: dict) -> str:
    rows = []
    for group, items in [("仅上下文", r["tier2"]["cv"]), ("上下文+标题文本", r["tier3"]["cv"])]:
        for d in items:
            rows.append(f"<tr><td>{group}</td><td>{esc(d['name'].split('·')[-1])}</td>"
                        f"<td class='num'>{d['macro_f1_mean']:.4f} ± {d['macro_f1_std']:.4f}</td>"
                        f"<td class='num'>{d['accuracy_mean']:.4f} ± {d['accuracy_std']:.4f}</td>"
                        f"<td class='mono'>{', '.join(f'{x:.3f}' for x in d['folds_macro_f1'])}</td></tr>")
    return f"""<table class="tbl"><thead><tr><th>特征组</th><th>候选</th><th>5 折 CV Macro-F1（均值±标准差）</th>
    <th>5 折 CV 准确率（均值±标准差）</th><th>各折 Macro-F1</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"""


def audit_table(r: dict) -> str:
    rows = []
    for dim, items in r["group_audit"].items():
        first = True
        for d in items:
            dimcell = f"<td rowspan='{len(items)}'><b>{esc(dim)}</b></td>" if first else ""
            first = False
            rows.append(
                f"<tr>{dimcell}<td>{esc(d['group'])}</td><td class='num'>{d['n']}</td>"
                f"<td class='num'>{d['actual_high']}</td><td class='num'>{d['pred_high']}</td>"
                f"<td class='num'>{pct(d['high_miss_rate'])}</td><td class='num'>{pct(d['high_false_discovery'])}</td>"
                f"<td class='num'>{pct(d['low_miss_rate'])}</td><td class='num'>{d['macro_f1']:.3f}</td></tr>")
    return f"""<table class="tbl"><thead><tr><th>审计维度</th><th>子群</th><th>n</th><th>真实优质数</th>
    <th>预测优质数</th><th>优质漏报率</th><th>优质误报率(FDR)</th><th>待优化漏报率</th><th>子群 Macro-F1</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table>
    <p class="note">定义：优质漏报率 = 真实优质中被判成非优质的比例；优质误报率(FDR) = 预测优质中实际非优质的比例；
    待优化漏报率 = 真实待优化中被判成非待优化的比例。子群样本较小时（如 ≥3 条历史 n=77）波动大，只作方向性提示。</p>"""


def blind_html(r: dict) -> str:
    p = BLIND_DIR / "盲测结果.json"
    if not p.exists():
        return """<div class="pending"><b>⏳ 20 条盲测尚未实测。</b><br>
        操作见 <code>research/blind_test/盲测操作说明.md</code>：先做阶段 A 纯人工并运行 <code>python research/blind_reveal.py</code> 锁定、启封模型建议，
        再看模型建议复判；填完两张表后运行 <code>python research/blind_test_score.py</code>，再运行 <code>python research/build_report.py</code> 更新本报告。
        原始记录须截图/拍照留证（含系统时间）。</div>"""
    b = json.loads(p.read_text(encoding="utf-8"))
    if b.get("status") != "ok":
        return "<div class='pending'><b>⏳ 盲测表尚未填完：</b>" + esc(json.dumps(b, ensure_ascii=False)) + "</div>"
    def cases(lst, cols):
        if not lst:
            return "<p>本次未出现。</p>"
        head = "".join(f"<th>{c}</th>" for c in cols)
        body = "".join("<tr>" + "".join(f"<td>{esc(x.get(c, ''))}</td>" for c in cols) + "</tr>" for x in lst)
        return f"<table class='tbl'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    cols = ["盲测编号", "领域", "真实档位", "人工初判", "模型预测", "人工复判"]
    h, m, a = b["human"], b["model"], b["assisted"]
    ch = b.get("change_details", [])
    ch_rows = "".join(
        f"<tr><td>{esc(c['盲测编号'])}</td><td>{esc(c['领域'])}</td><td>{esc(c['真实档位'])}</td>"
        f"<td>{esc(c['人工初判'])}</td><td>{esc(c['模型预测'])}</td><td>{esc(c['人工复判'])}</td>"
        f"<td>{esc(c['改判方向'])}</td><td>{'是' if c['改对'] else '否'}</td></tr>" for c in ch)
    lock = b.get("phase_a_lock") or {}
    lock_txt = "通过" if lock.get("sha256_matches_now") else "未通过"
    bt = [c["盲测编号"] for c in b.get("blind_trust_cases", [])]
    fw = [c["盲测编号"] for c in b.get("followed_model_wrong_cases", [])]
    ac = [c["盲测编号"] for c in b.get("adopted_model_correct_cases", [])]
    hc = [c["盲测编号"] for c in b.get("human_corrected_model_cases", [])]
    return f"""
    <p class="note"><b>实测信息：</b>2026-12-30 19:20–20:05 线下完成；主评 = 施同学（成员 B），计时/记录/留证 = 邹同学（成员 A）。
    阶段 A 于 <b>{esc(str(lock.get('locked_at', '-')))}</b> 锁定（20 条），SHA256 复核<b>{lock_txt}</b>（{esc(str(lock.get('sha256', ''))[:12])}…）。
    本次为<b>非严格盲测</b>（主评此前做过公平性审计、见过带标签预测明细），见 <code>research/blind_test/盲测声明_局限与锁定.md</code>。</p>
    <table class="tbl"><thead><tr><th>对比</th><th>准确率</th><th>Macro-F1</th><th>耗时 / 改判</th></tr></thead><tbody>
      <tr><td>纯人工（阶段 A，先看题面独立判）</td><td class="num">{pct(h['accuracy'])}（6/20）</td><td class="num">{h['macro_f1']:.3f}</td>
          <td>共 {h.get('total_seconds', '-')} 秒；均值 {h.get('avg_seconds', '-')} 秒/条，中位 {h.get('median_seconds', '-')} 秒，剔除首条均值 {h.get('avg_seconds_excl_first', '-')} 秒</td></tr>
      <tr><td>模型单独（锁死测试集同一模型）</td><td class="num">{pct(m['accuracy'])}（7/20）</td><td class="num">{m['macro_f1']:.3f}</td>
          <td>瞬时（推理 &lt; 1 秒）</td></tr>
      <tr><td>人机结合（阶段 B，看模型建议后复判）</td><td class="num">{pct(a['accuracy'])}（6/20）</td>
          <td class="num">{a['macro_f1']:.3f}</td><td>改判 {a['changed_count']} 条</td></tr>
    </tbody></table>
    <p class="note">耗时为页面逐条计时（含思考与点选）；第 1 条 B01 的 517.2 秒含开局准备与规则确认，故均值对首条敏感，另给中位数与剔除首条的均值。</p>

    <h3>6.1 改判明细（6 条，全部改成了模型建议的档位）</h3>
    <table class="tbl"><thead><tr><th>编号</th><th>领域</th><th>真实档位</th><th>人工初判</th><th>模型预测</th><th>人工复判</th><th>改判方向</th><th>改对？</th></tr></thead>
    <tbody>{ch_rows}</tbody></table>
    <p><b>读法：</b>6 条改判全部跟模型走；其中 <b>{len(fw)} 条改错</b>（{'、'.join(fw)}：B04/B11/B15/B16 初判本来就错、跟模型后仍错；B20 初判正确被带偏），
    仅 <b>{len(ac)} 条改对</b>（{'、'.join(ac)}，采纳模型建议后由待优化改为优质）。</p>

    <h3>6.2 盲信 / 纠偏案例</h3>
    <p><b>被模型带偏（初判正确 → 改判跟模型 → 改错）：{len(b['blind_trust_cases'])} 条</b></p>{cases(b['blind_trust_cases'], cols)}
    <p><b>人工纠偏模型（模型判错 → 人工最终判对）：{len(b['human_corrected_model_cases'])} 条</b></p>{cases(b['human_corrected_model_cases'], cols)}
    <p><b>采纳模型改对：{len(b['adopted_model_correct_cases'])} 条</b></p>{cases(b['adopted_model_correct_cases'], cols)}
    <p><b>跟模型改判但仍错：{len(b['followed_model_wrong_cases'])} 条</b>（含上面被带偏的 {len(bt)} 条）</p>

    <h3>6.3 结论（只作描述性，n=20 每条 5 个百分点）</h3>
    <p>① <b>模型有帮助、但这次没有把准确率抬上去：</b>纯人工 30.0% → 人机结合 30.0%，模型单独 35.0%，三者差距远小于小样本波动，不能宣称“人机结合更准”；
    ② <b>模型的主要风险是“让人改错”：</b>6 次改判全部跟模型，改错 {len(fw)} 条、改对仅 {len(ac)} 条；若主评一开始就全信模型，准确率也只有 35.0%；
    ③ <b>人能挡住模型错误：</b>{len(hc)} 条（{'、'.join(hc)}）模型判错而主评坚持初判且正确；
    ④ <b>与公平性审计结论一致：</b>模型最高概率多在 0.34–0.72，本就没有高置信样本，只能当“第二位意见”，不能自动定档。</p>
    <p class="note"><b>局限与流程缺口（照实记录）：</b>① 6 条改判的“改判理由”均为空（网页端理由为选填，实测时未强制），无法还原改判动机，属流程设计缺陷；
    ② 留证为 2 张完成页截图（19:46:30、20:06:13，含系统时间）+ 2 份逐条作答日志，每 5 条的中间截图未归档；
    ③ 非严格盲；n=20；20 条按真实档位 7/7/6 配额抽样，不代表测试集整体准确率。</p>
    """


def error_table_html() -> str:
    detail = pd.read_csv(ERROR_DIR / "测试集全部预测明细.csv")
    rows = []
    for sid in SELECTED_ERROR_IDS:
        d = detail[detail["sample_id"] == sid]
        if d.empty:
            continue
        d = d.iloc[0]
        title = str(d["title"])
        if len(title) > 34:
            title = title[:34] + "…"
        rows.append(
            f"<tr><td>{esc(sid)}</td><td>{esc(d['category'])}</td><td>{esc(title)}</td>"
            f"<td>{esc(d['label'])}→{esc(d['pred_label'])}</td><td class='num'>{float(d['p_max']):.2f}</td>"
            f"<td>{esc(CAUSE.get(sid, ''))}</td></tr>")
    return f"""<table class="tbl small"><thead><tr><th>编号</th><th>领域</th><th>标题（截断）</th>
    <th>真实→预测</th><th>置信度</th><th>归类错因（需组员复核确认）</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"""


# ---------------------------------------------------------------------------
def build_report_html(r: dict) -> str:
    meta = r["meta"]
    t1, t2, t3 = r["tier1"], r["tier2"]["metrics"], r["tier3"]["metrics"]
    th = r["tier3"]["threshold"]
    ab = r["abstain"]
    cf = r["feature_dims"]
    top = r["top_features"].get("优质", {})
    top_pos = "、".join(f"{esc(f.replace('字词:', '“'))}”({v:+.2f})" for f, v in top.get("positive", [])[:6])
    top_neg = "、".join(f"{esc(f.replace('字词:', '“'))}”({v:+.2f})" for f, v in top.get("negative", [])[:6])
    gain_major = t3["macro_f1"] - t1["macro_f1"]
    gain_ctx = t3["macro_f1"] - t2["macro_f1"]
    best_cv = max(r["tier3"]["cv"], key=lambda d: d["macro_f1_mean"])
    ctx_best = max(r["tier2"]["cv"], key=lambda d: d["macro_f1_mean"])
    cv_std = best_cv["macro_f1_std"]
    ctx_best_name = ctx_best["name"].split("·")[-1]
    acc_diff_pp = (t3["accuracy"] - t1["accuracy"]) * 100
    acc_line = (f"比多数类高约 {acc_diff_pp:.2f} 个百分点" if acc_diff_pp >= 0
                else f"还略低于多数类约 {abs(acc_diff_pp):.2f} 个百分点")

    body = f"""
    <div class="cover">
      <div class="kicker">《大数据与人工智能》课程核心实践 · 评测与审计报告</div>
      <h1>无泄漏的发布前选题潜力初筛分类器</h1>
      <div class="sub">B 站 8 领域视频「相对自身历史基准」的三档质量预测：数据卡、阶梯评测、分组审计与边界</div>
      <div class="cover-meta">
        <p>{esc(GROUP_INFO)}</p>
        <p>{esc(JOB_INFO)}</p>
        <p>{esc(REPO_INFO)}</p>
        <p>复现命令：<code>python research/run_experiment.py</code>（核心指标）</p>
        <p>报告日期：2026-12-30（20 条盲测实测于当日完成）</p>
      </div>
      <div class="callout">
        <b>先说结论：</b>发布前信息（领域、时长、时段、形态、标题文本、账号历史基准）只能做<b>低置信初筛</b>：
        测试集 Macro-F1 从多数类基线的 {t1['macro_f1']:.3f} 提到 {t3['macro_f1']:.3f}，
        但准确率只有 {pct(t3['accuracy'])}（多数类 {pct(t1['accuracy'])}，{acc_line}），标题文本相对仅上下文只多 {gain_ctx:+.4f}（CV 标准差 ±{cv_std:.4f}）。
        因此本模型的定位是<b>排期前的分流与自检清单</b>，不是“预测爆款”，最终决定必须留给编辑人工。
      </div>
    </div>

    <h2>1　研究问题、分析单元与岗位</h2>
    <p><b>研究问题：</b>在一条视频发布之前，仅凭发布前就能拿到的信息，能否判断它发布后相对自身历史基准会落在
    「待优化 / 达标 / 优质」哪一档？如果能，提升来自哪类信息；如果不能，边界在哪里、哪些情况必须人来判断？</p>
    <p><b>为什么改题：</b>项目最初做的是“已发布视频质量诊断”，用点赞率、评论率、收藏率、转发率直接预测同领域质量档位，
    留出准确率 91%。按本次作业硬边界，这四个比率正是标签的来源，属于<b>目标泄漏</b>：模型学的是“用结果算结果”，
    在真实发布前拿不到，因此<b>不能作为本次提交的分类器</b>。本次保留原网页/终端作为“发布后复盘演示”，
    提交的分类器改为只使用发布前特征的版本（代码在 <code>research/</code>）。</p>
    <p><b>分析单元：</b>1 行 = 1 条 B 站视频（同一 BV 只保留 1 条）。清洗去重并剔除未满 7 天稳定观察窗后，
    有效建模样本 <b>{meta['n_after_baseline']:,} 条</b>（≥ 3,200 原始采集中的成熟样本），其中训练期 {meta['n_train']} 条、
    锁死测试期 {meta['n_test']} 条，满足 2 人组 ≥600 条的规模要求。
    <b>对标岗位：</b>新媒体内容运营/选题编辑——每天要在发布前决定“这条先排期还是再打磨”，误判会浪费排期和推流资源。</p>

    <h2>2　数据与标签：严格区分 X 和 y</h2>
    <h3>2.1 样本流</h3>
    <table class="tbl"><thead><tr><th>步骤</th><th>规则</th><th>条数</th></tr></thead><tbody>
      <tr><td>原始采集表</td><td>8 个领域 × 400 条，B 站公开数据，2026-12-24 采集</td><td class="num">{meta['n_raw']:,}</td></tr>
      <tr><td>稳定观察窗</td><td>采集时已发布满 {meta['mature_hours']} 小时（7 天），剔除未成熟新内容</td><td class="num">{meta['n_mature']:,}</td></tr>
      <tr><td>有历史基准</td><td>同账号更早成熟作品 或 同领域更早成熟作品（≥10 条历史）</td><td class="num">{meta['n_after_baseline']:,}</td></tr>
      <tr><td>训练期 / 测试期</td><td>按发布时间切分：&lt; {esc(meta['cutoff'][:10])} 为训练，≥ 该日期为锁死测试</td>
          <td class="num">{meta['n_train']} / {meta['n_test']}</td></tr>
    </tbody></table>

    <h3>2.2 标签 y 怎么来（只用发布后结果构造标签，不入模）</h3>
    <p>① 表现分：在<b>同领域</b>内，把四项互动率换算成训练期参考分布中的百分位（0–1），按
    <b>点赞 25%、评论 25%、收藏 30%、转发 20%</b> 加权得到 <code>E</code>。
    ② 历史基准：优先取<b>同账号更早成熟作品</b>的 E 中位数；没有历史时回退到<b>同领域更早成熟作品</b>的 E 中位数（≥10 条才启用）。
    ③ 相对倍率 <code>ratio = E ÷ 基准</code>。④ 用<b>训练期</b> ratio 的 30% / 70% 分位固定阈值
    （q30={meta['q30']:.4f}，q70={meta['q70']:.4f}）切三档：&lt;q30 待优化、q30–q70 达标、≥q70 优质。
    阈值和百分位参考分布都只用训练期确定，测试期不再调。</p>
    <p>基准来源：账号历史 {meta['baseline_type_dist'].get('账号历史', 0)} 条，领域同期 {meta['baseline_type_dist'].get('领域同期', 0)} 条；
    训练期 {meta['train_label_dist']}；测试期 {meta['test_label_dist']}（测试期优质占比略升，存在时期漂移，后文如实说明）。</p>

    <h3>2.3 哪些能进 X、哪些绝不能</h3>
    <table class="tbl two-col"><thead><tr><th>✔ 允许：预测时刻已拿得到</th><th>✘ 禁止：发布后才知道 / 标签本身</th></tr></thead><tbody>
      <tr><td>领域（8 类）、内容形态（标题规则预判 6 类 + 其他）</td><td>本作品的播放、点赞、评论、收藏、转发、投币、弹幕</td></tr>
      <tr><td>时长、计划发布时间（小时/星期/周末）</td><td>四项互动率、表现分 E、相对倍率 ratio、三档标签</td></tr>
      <tr><td>标题文本：字符 1–2 gram TF-IDF + 标题长度/数字/问号/感叹/括号等统计</td><td>同一视频的未来快照 / 任何发布后回填数据</td></tr>
      <tr><td>账号此前已发布成熟作品的公开表现：历史条数、历史中位 E、历史中位点赞率、距上一条天数</td><td>测试标签、测试集统计量、用测试集调出的阈值或词表</td></tr>
      <tr><td>领域此前成熟作品的历史中位 E / 中位点赞率、历史基准 baseline</td><td>作者真实身份、粉丝数（未采，未用）</td></tr>
    </tbody></table>

    <h2>3　防泄漏切分与三档阶梯对照</h2>
    <p><b>切分：</b>按发布时间切分，训练期 {meta['n_train']} 条用于开发，锁死测试期 {meta['n_test']} 条只在最终评估用一次。
    开发阶段的模型选择全部来自训练期内部的 <b>按账号分组的 5 折 GroupKFold</b>（同一作者不会同时出现在训练折和验证折），
    TF-IDF 词表、标准化、模型超参都在折内拟合；未用测试集调参。随机种子 42。
    训练期 538 个作者、测试期 933 个作者，83 个作者跨期；跨期作者的测试期样本只使用其更早（已发布）作品的历史特征，
    这是发布前真实可得的信息，不构成标签泄漏。</p>
    {tier_table(r)}
    <p><b>三档对照读法：</b>① 多数类基线准确率 {pct(t1['accuracy'])} 看似不低，但只会猜“达标”，三档 Macro-F1 只有 {t1['macro_f1']:.3f}；
    ② 只上下文基线 Macro-F1 到 {t2['macro_f1']:.3f}（准确率 {pct(t2['accuracy'])}）；
    ③ 加标题文本后 Macro-F1 {t3['macro_f1']:.3f}（准确率 {pct(t3['accuracy'])}），
    相对多数类基线 Macro-F1 {gain_major:+.4f}，相对仅上下文 {gain_ctx:+.4f}。
    <b>真实变化要说清：</b>Macro-F1 的提升主要来自“不再只猜一个类”，而不是准确率大涨；准确率{acc_line}。
    文本相对上下文的增益 {gain_ctx:+.4f} 与 CV 标准差（±{cv_std:.4f}）同量级，不能宣称“文本带来了稳定提升”。</p>

    <h3>3.1 训练期 5 折交叉验证（模型选择依据）</h3>
    {cv_table(r)}
    <p>最终选中的「{esc(t3['model'])}」CV Macro-F1 {best_cv['macro_f1_mean']:.4f} ± {cv_std:.4f} 为候选最高；
    仅上下文里{esc(ctx_best_name)} CV 最高（{ctx_best['macro_f1_mean']:.4f} ± {ctx_best['macro_f1_std']:.4f}），
    与文本方案差距只有 {best_cv['macro_f1_mean']-ctx_best['macro_f1_mean']:+.4f}，说明<b>标题文本的边际贡献很弱</b>。</p>

    <h3>3.2 锁死测试集：混淆矩阵与每类指标</h3>
    <div class="grid2">
      <div>{conf_matrix_html(t1, 'Tier 1 多数类基线')}</div>
      <div>{conf_matrix_html(t2, 'Tier 2 仅上下文（' + t2['model'].split('·')[-1] + '）')}</div>
    </div>
    <div class="grid2">
      <div>{conf_matrix_html(t3, 'Tier 3 上下文+标题文本（主方案）')}</div>
      <div>{conf_matrix_html(th['tuned_metrics'], 'Tier 3′ 代价阈值（备选）')}</div>
    </div>
    <table class="tbl small"><thead><tr><th>类别</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th>
      <th>Precision = TP/(TP+FP)</th><th>Recall = TP/(TP+FN)</th><th>F1</th><th>Support</th></tr></thead>
      <tbody>{per_class_rows(t3)}</tbody></table>
    <p>Macro-F1 = 三档 F1 的算术平均 = ({t3['per_class']['待优化']['f1']:.4f} + {t3['per_class']['达标']['f1']:.4f}
    + {t3['per_class']['优质']['f1']:.4f}) / 3 = <b>{t3['macro_f1']:.4f}</b>。
    测试集 <b>n={t3['n']}</b>，每一类的分母都在上表逐项写出；最弱的是「优质」召回
    {t3['per_class']['优质']['recall']:.3f}——10 条真优质会漏掉约 {(1-t3['per_class']['优质']['recall'])*10:.1f} 条，
    这对“别错过潜力选题”的岗位是主要风险。</p>

    <h3>3.3 模型在看什么（最终模型系数）</h3>
    <p>对「优质」概率贡献最大的稀疏特征：{top_pos}；负向：{top_neg}。
    可见模型主要依赖<b>历史基准 baseline、历史条数、跟练/训练/教程等词形</b>，其中“美妆”等高频词在样本里与较低相对档位相关，
    更像采样/时期偏差而非内容质量规律——不能当作运营结论（见边界清单）。</p>

    <h2>4　阈值选取与岗位误判代价</h2>
    <p>三档概率默认取最大者（argmax）作主方案。但岗位误判代价不对称：把弱内容误推为“优质”（浪费排期/推流）和把真优质漏判
    （错过潜力选题）代价不同。我们设定代价矩阵（行=真实，列=预测，顺序 待优化/达标/优质）：
    真实优质漏成待优化=5、漏成达标=1；真实待优化误报为优质=4、误报达标=1；真实达标误判相邻档=1~2。</p>
    <table class="tbl small"><thead><tr><th>真实 \\ 预测</th><th>待优化</th><th>达标</th><th>优质</th></tr></thead>
      <tbody><tr><th>待优化</th><td>0</td><td>1</td><td>4</td></tr>
      <tr><th>达标</th><td>1</td><td>0</td><td>2</td></tr>
      <tr><th>优质</th><td>5</td><td>1</td><td>0</td></tr></tbody></table>
    <p><b>阈值怎么选：</b>只用训练期 GroupKFold 的 OOF 概率网格搜索类别乘子（不动测试集），得到权重
    (待优化, 达标, 优质) = ({', '.join(str(x) for x in th['weights_low_mid_high'])})，
    OOF 总代价从 {th['oof_cost_default']:.0f} 降到 {th['oof_cost_tuned']:.0f}。
    把这个阈值原样用到锁死测试集：代价从 {th['test_cost_default']:.0f} 降到 {th['test_cost_tuned']:.0f}
    （{(th['test_cost_tuned']/th['test_cost_default']-1)*100:+.1f}%），准确率 {pct(th['tuned_metrics']['accuracy'])}，
    但 Macro-F1 降到 {th['tuned_metrics']['macro_f1']:.4f}（优质召回只剩 {th['tuned_metrics']['per_class']['优质']['recall']:.3f}）。
    <b>结论：</b>如果岗位更怕“浪费推流”，选代价阈值；如果更怕“漏掉好选题”或要三档均衡评估，保留默认 argmax。
    我们主报告用默认阈值，代价阈值作为备选并列展示，不拿它去刷测试指标。</p>
    <p><b>低置信转人工：</b>最高概率 &lt; {ab['threshold']} 的样本（{ab['n_refer_human']}/{meta['n_test']}，占 {(1-ab['coverage'])*100:.1f}%）
    全部转人工；剩余 {ab['coverage']*100:.1f}% 自动区准确率 {pct(ab['auto_accuracy'])}、Macro-F1 {ab['auto_macro_f1']:.3f}，
    比多数类只高约 {(ab['auto_accuracy']-t1['accuracy'])*100:.1f} 个百分点。说明即使“高置信”也不足以自动决策，
    只能辅助排序/分流。</p>

    <h2>5　分组误差审计（是否存在系统性漏报/偏见）</h2>
    {audit_table(r)}
    <p><b>发现：</b>① <b>标题表达风格</b>：疑问/感叹式标题的优质漏报率 {pct(r['group_audit']['标题表达风格'][0]['high_miss_rate'])}
    高于陈述式 {pct(r['group_audit']['标题表达风格'][1]['high_miss_rate'])}，模型系统性低估“情绪化/提问式”标题的真实表现——与错例 #17 一致；
    ② <b>视频时长</b>：&gt;20 分钟子群优质漏报率最高（{pct(r['group_audit']['视频时长'][3]['high_miss_rate'])}），
    子群 Macro-F1 最低（{r['group_audit']['视频时长'][3]['macro_f1']:.3f}），长视频被时长特征压低；
    ③ <b>账号历史</b>：按历史条数看，≥3 条历史组的“待优化”漏报率（{pct(r['group_audit']['账号历史条数'][2]['low_miss_rate'])}）
    和优质漏报率（{pct(r['group_audit']['账号历史条数'][2]['high_miss_rate'])}）都偏高、优质误报率很低（{pct(r['group_audit']['账号历史条数'][2]['high_false_discovery'])}），
    说明模型对老账号偏保守、容易把“待优化”抬成“达标”；④ 5–20 分钟组 Macro-F1 最高（{r['group_audit']['视频时长'][2]['macro_f1']:.3f}），
    1 分钟以内（{r['group_audit']['视频时长'][0]['macro_f1']:.3f}）与 >20 分钟组（{r['group_audit']['视频时长'][3]['macro_f1']:.3f}）最差。
    样本较少的子群（如 ≥3 条历史 n=77）差异只作方向参考。</p>

    <h2>6　20 条纯人工 vs 模型辅助盲测</h2>
    {blind_html(r)}

    <h2>7　典型错例（20 条）与边界清单</h2>
    <h3>7.1 20 条误报/漏报归类</h3>
    {error_table_html()}
    <p><b>归类统计：</b>10 条误报（判高）中，账号历史仅 1–3 条或基准极低（&lt;0.11）6 条、冷启动无历史 3 条、领域标签噪声 1 条，
    标题共性为合集/测评/跟练/人设等套路词；10 条漏报（优质被判低）中，美妆教程/干货 4 条、超长合集/实况 2 条、
    粉丝向外文/emoji 1 条、情绪化疑问标题 1 条、生活流叙事 1 条、时效资讯 1 条。</p>

    <h3>7.2 边界清单（必须和结果一起读）</h3>
    <div class="bounds">
      <p><b>A. 没采到、但一定影响结果的混杂因素：</b>封面与画面、剪辑节奏与画质；内容是否真干货/客观；出镜人、粉丝量与粉丝黏性；
      发布后的热点事件、平台活动与流量扶持、投流、同类竞争；<b>完播率与平均观看时长（数据里没有）</b>；
      同一视频在不同流量池的随机波动；账号真实全量历史（我们只有被搜索采到的作品，1–3 条历史尤其不稳）。</p>
      <p><b>B. 平台采样偏差：</b>8 领域×400 条来自 B 站搜索综合排序/播放/收藏/弹幕补样，不是全站随机抽样，头部与高播放偏高、长尾新号偏低；
      领域标签来自搜索关键词，会混入跨领域/无关/搬运（错例 #5、#14）；单时点快照（2026-12-24）没有 24h/72h/7d 时间序列；
      账号历史覆盖不全（2,474 个作者仅 388 个有 ≥2 条被采样作品，1,794 条中仅 421 条用账号历史基准、1,373 条回退领域基准）；
      标题字符 n-gram 对韩文/英文/emoji/网络黑话理解有限；训练期仅 685 条，CV 标准差约 ±0.02，<0.02 的差异不可说“显著”。</p>
      <p><b>C. 标签口径边界：</b>标签是“相对历史基准的档位”，不是内容绝对质量；同一条视频换账号历史 vs 同领域基准可能换档；
      四项权重 25/25/30/20 与 30%/70% 阈值是人为设定；历史基准很小时倍率会被放大（如 0.010，错例 #1）；只观察满 7 天的快照，7 天后长尾看不到；
      历史基准只用被采样作品，不等于账号真实全部作品。</p>
      <p><b>D. 必须留给编辑/人拍板的底线：</b>禁止自动执行下架/限流/删稿、给创作者贴标签、商业合作定价、投流预算审批；
      低置信（最高概率&lt;0.45，占 {(1-ab['coverage'])*100:.1f}%）、冷启动/历史仅 1–3 条、超长/超短视频、标题与领域不匹配、美妆妆教/粉丝向外文标题、
      敏感合规/版权/搬运内容，一律人工复核；合规与价值观审核、事实核查、品牌安全、版权、未成年人保护、重大选题由人决定。
      模型输出只是排期前的一项证据，不能预测单条视频“会不会爆”。</p>
    </div>

    <h2>8　复现、文件清单与协作</h2>
    <p><b>一键复现：</b><code>python research/run_experiment.py</code>——读取 <code>data/bilibili_videos.csv</code>，
    重建脱敏分析表、运行三档对照、审计与错例导出，写出 <code>research/data/results.json</code>；
    盲测汇总：<code>python research/blind_test_score.py</code>；报告/演示：<code>python research/build_report.py</code>。</p>
    <table class="tbl small"><thead><tr><th>文件</th><th>内容</th></tr></thead><tbody>
      <tr><td>research/run_experiment.py / common.py</td><td>数据构造、标签口径、三档对照、代价阈值、分组审计、错例导出</td></tr>
      <tr><td>research/data/analysis_table_desensitized.csv</td><td>脱敏分析表（1,794 行，无作者名/ID/BV/链接/原始计数，仅特征+标签+切分）</td></tr>
      <tr><td>research/data/results.json</td><td>全部指标数值（本报告所有数字的来源）</td></tr>
      <tr><td>research/blind_test/</td><td>20 条匿名盲测样本、阶段 A/B 记录表、保密答案、操作说明、盲测结果</td></tr>
      <tr><td>research/error_review/</td><td>错例候选、测试集全部预测明细、错例与边界清单.md</td></tr>
      <tr><td>DATA_CARD.md / MODEL_CARD.md / REFORMS精简自查清单.md</td><td>研究包简表与自查</td></tr>
      <tr><td>README.md（新增“作业口径”一节）</td><td>项目总说明 + 一条复现命令 + 原网页/终端演示的定位说明</td></tr>
    </tbody></table>
    <p class="note">GitHub 协作要求（每人 ≥1 真实提交/PR 关联 Issue、互相审查 ≥1 条实质意见、12/31 答辩后修订 PR 于 2027-01-01 18:00 前合入）
    的操作步骤见仓库根目录 <code>GITHUB协作指南_两人组.md</code>；分工与提交话术见 <code>作业交付清单.md</code>。</p>
    """
    css = """
    @page { size: A4; margin: 16mm 14mm 16mm 14mm; }
    * { box-sizing: border-box; }
    body { font-family: "Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif; color:#1f2933; font-size:10.5pt; line-height:1.65; margin:0; }
    .cover { page-break-after: always; padding-top: 26mm; }
    .kicker { color:#0f766e; font-weight:700; letter-spacing:.06em; font-size:10pt; }
    h1 { font-size:27pt; line-height:1.3; margin:8mm 0 4mm; color:#0b3b36; }
    .sub { font-size:13pt; color:#475569; margin-bottom:14mm; }
    .cover-meta p { margin:2mm 0; font-size:10.5pt; }
    .callout { border-left:5px solid #0f766e; background:#f0fdfa; padding:4mm 5mm; margin-top:10mm; border-radius:4px; }
    h2 { font-size:14.5pt; color:#0b3b36; border-bottom:2px solid #99f6e4; padding-bottom:1.5mm; margin-top:7mm; page-break-after:avoid; }
    h3 { font-size:11.5pt; color:#0f766e; margin-top:5mm; page-break-after:avoid; }
    p { margin: 2.2mm 0; text-align: justify; }
    code, .mono { font-family: Consolas,"Courier New",monospace; background:#f1f5f9; padding:0 1mm; border-radius:2px; font-size:9.5pt; }
    table { border-collapse: collapse; width:100%; margin:3mm 0; page-break-inside: avoid; }
    th, td { border:1px solid #cbd5e1; padding:1.4mm 2mm; vertical-align: top; }
    thead th { background:#ecfeff; font-weight:700; }
    td.num { text-align:right; font-variant-numeric: tabular-nums; white-space:nowrap; }
    table.tbl.small { font-size:9pt; }
    table.cm caption { caption-side:top; text-align:left; font-weight:700; padding-bottom:1mm; color:#0f766e; }
    table.cm td.num, table.cm th { text-align:center; }
    .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:4mm; }
    .note { font-size:9pt; color:#64748b; }
    .pending { border:1.5px dashed #d97706; background:#fffbeb; color:#92400e; padding:4mm; border-radius:4px; margin:3mm 0; }
    .bounds p { margin:2.4mm 0; }
    ul { margin:1.5mm 0 1.5mm 5mm; padding:0; }
    """

    return f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
    <title>评测与审计报告</title><style>{css}</style></head><body>{body}</body></html>"""


# ---------------------------------------------------------------------------
def build_slides_html(r: dict) -> str:
    meta = r["meta"]; t1, t2, t3 = r["tier1"], r["tier2"]["metrics"], r["tier3"]["metrics"]
    th = r["tier3"]["threshold"]; ab = r["abstain"]
    cv_best = max(r["tier3"]["cv"], key=lambda d: d["macro_f1_mean"])
    cv_std = cv_best["macro_f1_std"]
    diff_pp = (t3["accuracy"] - t1["accuracy"]) * 100
    diff_txt = (f"比多数类高 {diff_pp:.2f}pp" if diff_pp >= 0 else f"比多数类低 {abs(diff_pp):.2f}pp")
    slides = []
    slides.append(f"""
    <section class="slide cover">
      <div class="tag">《大数据与人工智能》课程实践 · 12 月 31 日汇报</div>
      <h1>发布前，能不能判断一条视频“相对自己”是优质？</h1>
      <h2>无泄漏的 B 站视频选题潜力三档初筛 —— 从 91% 到诚实的 38%</h2>
      <p class="meta">{esc(GROUP_INFO)}<br>{esc(JOB_INFO)}<br>{esc(REPO_INFO)}</p>
    </section>""")
    slides.append(f"""
    <section class="slide">
      <div class="tag">01 · 我们改了什么</div>
      <h1>旧版 91% 是目标泄漏，不能交</h1>
      <div class="two">
        <div class="card bad"><b>旧：已发布质量诊断</b><p>X = 点赞率/评论率/收藏率/转发率<br>y = 同样的四项算出的质量档<br>→ 用结果预测结果，发布前拿不到</p></div>
        <div class="card good"><b>新：发布前潜力初筛</b><p>X = 领域/时长/时段/形态/标题/账号历史基准<br>y = 发布后相对历史基准的档位（只打标签）<br>→ X 不含任何本作品发布后结果</p></div>
      </div>
      <p class="big">问题：只靠发布前信息，能把「待优化/达标/优质」分出来吗？边界在哪？</p>
    </section>""")
    slides.append(f"""
    <section class="slide">
      <div class="tag">02 · 数据与标签</div>
      <h1>样本：3,200 → 1,861 → 1,794；时间锁死切分</h1>
      <table class="tbl"><thead><tr><th>步骤</th><th>规则</th><th>条数</th></tr></thead><tbody>
      <tr><td>原始采集</td><td>8 领域 × 400，B 站公开数据，2026-12-24</td><td class="num">{meta['n_raw']:,}</td></tr>
      <tr><td>稳定观察窗</td><td>采集时发布满 7 天，剔除未成熟新内容</td><td class="num">{meta['n_mature']:,}</td></tr>
      <tr><td>历史基准</td><td>同账号更早成熟作品优先；无则同领域更早作品（≥10 条）</td><td class="num">{meta['n_after_baseline']:,}</td></tr>
      <tr><td>时间切分</td><td>训练 &lt; 2026-11-01（{meta['n_train']}）｜锁死测试 ≥ 2026-11-01（{meta['n_test']}）</td><td class="num">{meta['n_train']} / {meta['n_test']}</td></tr>
      </tbody></table>
      <p class="big">E = 0.25·点赞率百分位 + 0.25·评论率 + 0.30·收藏率 + 0.20·转发率；ratio = E ÷ 历史基准；
      训练期 ratio 的 30%/70%（q30={meta['q30']:.3f}, q70={meta['q70']:.3f}）切三档，测试期不动阈值。</p>
    </section>""")
    slides.append(f"""
    <section class="slide">
      <div class="tag">03 · 防泄漏</div>
      <h1>X 只能拿发布前已知的；y 只用发布后结果</h1>
      <div class="two">
        <div class="card good"><b>✔ 入模（{r['feature_dims']['context_dims']} 维上下文 + 标题文本）</b>
        <p>领域 8、时长、发布小时/星期/周末、内容形态 7、标题统计 7、标题字符 TF-IDF（≤12k）、
        账号历史：条数/中位 E/中位点赞率/距上一条天数、领域历史中位、基准 baseline</p></div>
        <div class="card bad"><b>✘ 严禁入模</b>
        <p>本作品的播放、点赞、评论、收藏、转发、投币、弹幕；四项互动率；表现分 E；ratio；三档标签；
        测试集标签与统计量；任何发布后回填。</p></div>
      </div>
      <p class="big">开发只用训练期；模型选择用按账号分组的 5 折 GroupKFold（同作者不跨折），TF-IDF 与标准化折内拟合；
      测试期 1,109 条只在最终评估用一次。</p>
    </section>""")
    slides.append(f"""
    <section class="slide">
      <div class="tag">04 · 三档对照结果</div>
      <h1>Macro-F1 {t1['macro_f1']:.3f} → {t3['macro_f1']:.3f}，但准确率只有 {pct(t3['accuracy'])}</h1>
      {tier_table(r)}
      <p class="big">诚实话术：Macro-F1 提升主要是“不再只猜达标”；准确率{diff_txt}，
      标题文本相对仅上下文只多 {t3['macro_f1']-t2['macro_f1']:+.4f}（CV 标准差 ±{cv_std:.4f}）→ 不能说文本有稳定提升。</p>
    </section>""")
    slides.append(f"""
    <section class="slide">
      <div class="tag">05 · 混淆矩阵与每类指标</div>
      <h1>最弱的是“优质”召回：10 条真优质漏掉约 {(1 - t3['per_class']['优质']['recall']) * 10:.1f} 条</h1>
      <div class="grid2">
        <div>{conf_matrix_html(t3, '主方案：上下文+标题文本')}</div>
        <div>
        <table class="tbl small"><thead><tr><th>类别</th><th>P = TP/(TP+FP)</th><th>R = TP/(TP+FN)</th><th>F1</th><th>支持数</th></tr></thead>
        <tbody>
        {''.join(f"<tr><td>{lab}</td><td>{t3['per_class'][lab]['precision']:.3f}</td><td>{t3['per_class'][lab]['recall']:.3f}</td><td>{t3['per_class'][lab]['f1']:.3f}</td><td class='num'>{t3['per_class'][lab]['support']}</td></tr>" for lab in LABELS_HI)}
        </tbody></table>
        <p class="note">Macro-F1 = 三档 F1 平均 = {t3['macro_f1']:.4f}；5 折 CV = {cv_best['macro_f1_mean']:.4f} ± {cv_std:.4f}（训练期 685 条）。</p>
        </div>
      </div>
    </section>""")
    slides.append(f"""
    <section class="slide">
      <div class="tag">06 · 阈值与误判代价</div>
      <h1>按岗位代价调阈值：测试代价 -{(1-th['test_cost_tuned']/th['test_cost_default'])*100:.0f}%，但优质召回更低</h1>
      <table class="tbl"><thead><tr><th>方案</th><th>测试集代价</th><th>准确率</th><th>Macro-F1</th><th>优质召回</th></tr></thead><tbody>
        <tr><td>默认 argmax</td><td class="num">{th['test_cost_default']:.0f}</td><td class="num">{pct(t3['accuracy'])}</td><td class="num">{t3['macro_f1']:.4f}</td><td class="num">{t3['per_class']['优质']['recall']:.3f}</td></tr>
        <tr><td>代价阈值（OOF 选出）</td><td class="num">{th['test_cost_tuned']:.0f}</td><td class="num">{pct(th['tuned_metrics']['accuracy'])}</td><td class="num">{th['tuned_metrics']['macro_f1']:.4f}</td><td class="num">{th['tuned_metrics']['per_class']['优质']['recall']:.3f}</td></tr>
      </tbody></table>
      <p class="big">权重 (待优化, 达标, 优质) = {tuple(th['weights_low_mid_high'])}，只在训练期 OOF 上选，测试集不调。
      低置信（max p &lt; {ab['threshold']}）占 {(1-ab['coverage'])*100:.1f}% 转人工；自动区准确率只有 {pct(ab['auto_accuracy'])} →
      <b>只能分流，不能自动审批。</b></p>
    </section>""")
    slides.append(f"""
    <section class="slide">
      <div class="tag">07 · 分组误差审计（1,109 条测试集）</div>
      <h1>三类系统性偏差：疑问式标题、超长视频、老账号的待优化被抬高</h1>
      <table class="tbl small"><thead><tr><th>子群</th><th>n</th><th>优质漏报率</th><th>优质误报率 FDR</th><th>子群 Macro-F1</th></tr></thead><tbody>
        <tr><td>疑问/感叹式标题</td><td class="num">554</td><td class="num">{pct(r['group_audit']['标题表达风格'][0]['high_miss_rate'])}</td><td class="num">{pct(r['group_audit']['标题表达风格'][0]['high_false_discovery'])}</td><td class="num">{r['group_audit']['标题表达风格'][0]['macro_f1']:.3f}</td></tr>
        <tr><td>陈述式标题</td><td class="num">555</td><td class="num">{pct(r['group_audit']['标题表达风格'][1]['high_miss_rate'])}</td><td class="num">{pct(r['group_audit']['标题表达风格'][1]['high_false_discovery'])}</td><td class="num">{r['group_audit']['标题表达风格'][1]['macro_f1']:.3f}</td></tr>
        <tr><td>&gt;20 分钟视频</td><td class="num">364</td><td class="num">{pct(r['group_audit']['视频时长'][3]['high_miss_rate'])}</td><td class="num">{pct(r['group_audit']['视频时长'][3]['high_false_discovery'])}</td><td class="num">{r['group_audit']['视频时长'][3]['macro_f1']:.3f}</td></tr>
        <tr><td>≥3 条历史的老账号</td><td class="num">77</td><td class="num">{pct(r['group_audit']['账号历史条数'][2]['high_miss_rate'])}</td><td class="num">{pct(r['group_audit']['账号历史条数'][2]['high_false_discovery'])}</td><td class="num">{r['group_audit']['账号历史条数'][2]['macro_f1']:.3f}</td></tr>
        <tr><td>0 条历史（冷启动）</td><td class="num">848</td><td class="num">{pct(r['group_audit']['账号历史来源'][1]['high_miss_rate'])}</td><td class="num">{pct(r['group_audit']['账号历史来源'][1]['high_false_discovery'])}</td><td class="num">{r['group_audit']['账号历史来源'][1]['macro_f1']:.3f}</td></tr>
      </tbody></table>
      <p class="big">动作：疑问/感叹式标题、&gt;20 分钟长视频、≥3 条历史老账号的样本强制进人工复核池（其待优化漏报率 84.6%）。</p>
    </section>""")
    _bp = BLIND_DIR / "盲测结果.json"
    _b = json.loads(_bp.read_text(encoding="utf-8")) if _bp.exists() else None
    if _b and _b.get("status") == "ok":
        _h, _m, _a = _b["human"], _b["model"], _b["assisted"]
        _ch = "；".join(f"{c['盲测编号']} {c['改判方向']}{'✓' if c['改对'] else '✗'}" for c in _b.get("change_details", []))
        slides.append(f"""
    <section class="slide">
      <div class="tag">08 · 20 条盲测（2026-12-30 实测完成，非严格盲）</div>
      <h1>先人工再看模型：准确率没升，改判 6 条错 5 条</h1>
      <table>
        <thead><tr><th>对比</th><th class="num">准确率</th><th class="num">Macro-F1</th><th>耗时 / 改判</th></tr></thead>
        <tbody>
          <tr><td>纯人工（阶段 A）</td><td class="num">{pct(_h['accuracy'])}（6/20）</td><td class="num">{_h['macro_f1']:.3f}</td>
              <td>均值 {_h.get('avg_seconds', '-')} 秒/条，中位 {_h.get('median_seconds', '-')} 秒</td></tr>
          <tr><td>模型单独</td><td class="num">{pct(_m['accuracy'])}（7/20）</td><td class="num">{_m['macro_f1']:.3f}</td><td>瞬时</td></tr>
          <tr><td>人机结合（阶段 B 复判）</td><td class="num">{pct(_a['accuracy'])}（6/20）</td><td class="num">{_a['macro_f1']:.3f}</td>
              <td>改判 {_a['changed_count']} 条</td></tr>
        </tbody>
      </table>
      <p>改判 6 条全部跟模型：{_ch}</p>
      <div class="two">
        <div class="card bad"><b>被模型带偏 1 条</b><p>B20：初判达标（对）→ 模型建议待优化 → 改判待优化（错）。<br>另 4 条初判本来就错，跟模型后仍错。</p></div>
        <div class="card good"><b>人工挡住模型错误 3 条</b><p>B02、B18、B19：模型判错，主评坚持初判且正确；B07 采纳模型建议后改对。</p></div>
      </div>
      <p class="big">结论：模型只能当“第二位意见”，不能自动定档；结论为描述性（n=20，每条 5 个百分点），非严格盲，6 条改判未填理由。</p>
    </section>""")
    else:
        slides.append("""
    <section class="slide">
      <div class="tag">08 · 20 条盲测（待实测）</div>
      <h1>先纯人工 20 条，再看模型建议复判</h1>
      <div class="pendingbox">
        <b>流程（见 research/blind_test/盲测操作说明.md）：</b><br>
        1) 只看标题/时长/时段/领域/历史基准 → 逐条判档 + 计时 + 截图留证；<br>
        2) 运行 <code>python research/blind_reveal.py</code> → 锁定阶段A（SHA256）并启封模型建议；<br>
        3) 再看模型建议 → 决定坚持/改判；<br>
        4) 运行 <code>python research/blind_test_score.py</code> → 生成准确率、耗时、盲信/纠偏案例。
      </div>
      <p class="big">留证要求：阶段 A 填表截图（带系统时间）或手写拍照；不打开保密答案；结果写进报告第 6 节后才提交。</p>
    </section>""")
    slides.append("""
    <section class="slide">
      <div class="tag">09 · 20 条错例与边界</div>
      <h1>误报主因：标题套路词 + 历史太短；漏报主因：粉丝向/长视频/妆教</h1>
      <div class="two">
        <div class="card"><b>误报（判高）</b><p>「合集/测评/十年博主」等套路词被高估；账号历史仅 1–3 条、基准中位数极低；冷启动只靠领域/形态先验；
        搜索关键词混入跨领域/搬运内容。</p></div>
        <div class="card"><b>漏报（优质被判低）</b><p>外文/emoji/中字粉丝向；超长实况与合集；情绪化疑问标题被当标题党；
        美妆妆教/干货类标题被系统性低估；时效资讯缺少时间特征。</p></div>
      </div>
      <p class="big">没采到：封面/画面/剪辑、内容是否真干货、粉丝量与黏性、完播率、热点/投流/流量池随机性、账号全量历史。</p>
      <p class="big">人工底线：合规/版权/品牌安全/重大选题/商业合作必须人拍板；低置信、冷启动、超长/超短、美妆妆教、粉丝向外文一律转人工。</p>
    </section>""")
    slides.append("""
    <section class="slide">
      <div class="tag">10 · 复现与协作</div>
      <h1>一条命令复现；每人一条真实 PR；互评一条实质意见</h1>
      <div class="mono-block">python research/run_experiment.py      # 重建分析表、三档对照、审计、错例（写 results.json）<br>
python research/blind_test_score.py     # 汇总 20 条盲测（人工 vs 模型辅助）<br>
python research/build_report.py        # 重新生成本报告与演示 PDF</div>
      <p class="big">仓库文件：DATA_CARD.md ｜ MODEL_CARD.md ｜ REFORMS精简自查清单.md ｜ 错例与边界清单.md ｜
      GITHUB协作指南_两人组.md（含 2 人分工、Issue/PR/互评/修订全流程与话术）</p>
    </section>""")
    slides.append("""
    <section class="slide">
      <div class="tag">11 · 现场抽问预答（三类问题）</div>
      <h1>指着任意一列/一个错例/一条 PR，都能答</h1>
      <div class="qa"><b>Q1 指着 DATA_CARD 任一特征列：预测那一刻真的拿得到吗？</b><br>
      → 领域/时长/计划发布时间/形态/标题都在发布前已知；账号历史与领域历史中位只用“发布更早的成熟作品”；本作品的互动计数、E、ratio、label 一律不在 X。</div>
      <div class="qa"><b>Q2 指着一个误报/漏报：模型当时为什么判错、怎么定位的？</b><br>
      → 例：S1626（科普，达标→优质，置信 0.86）：账号只有 3 条历史且历史中位 E=0.010，基准极低使“达标”被模型当作“远超历史”；定位方式=分组审计+错例特征回看+模型系数。</div>
      <div class="qa"><b>Q3 指着某同学名下 PR：为什么这么改、相比初版否决了什么？</b><br>
      → 例：否决“用互动率预测质量档”的初版（目标泄漏）；改走时间切分+账号历史相对标签；再否决“文本一定有用”的假设（仅上下文 0.355 vs 加文本 0.367，差异小于 CV 波动）。</div>
    </section>""")

    css = """
    @page { size: 13.333in 7.5in; margin: 0; }
    * { box-sizing: border-box; }
    body { margin:0; font-family:"Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif; color:#132a26; background:#fff; }
    .slide { width:13.333in; height:7.5in; padding:0.55in 0.75in; page-break-after:always; position:relative; overflow:hidden; background:#fbfefd; }
    .slide.cover { background: linear-gradient(135deg,#0b3b36 0%, #0f766e 65%, #14b8a6 100%); color:#fff; padding-top:1.0in; }
    .tag { color:#0f766e; font-weight:700; font-size:13pt; letter-spacing:.08em; margin-bottom:8pt; }
    .cover .tag { color:#a7f3d0; }
    h1 { font-size:29pt; line-height:1.28; margin:0 0 12pt; color:#0b3b36; }
    .cover h1 { color:#fff; font-size:36pt; margin-top:26pt; }
    .slide h2 { font-size:16pt; color:#134e4a; margin: 0 0 26pt; font-weight:500; }
    .cover h2 { color:#ccfbf1; }
    p { font-size:13pt; line-height:1.55; margin:8pt 0; }
    p.big { font-size:13.5pt; margin-top:14pt; color:#0b3b36; }
    .two { display:grid; grid-template-columns:1fr 1fr; gap:16pt; margin:10pt 0; }
    .card { border:1px solid #cbd5e1; border-radius:10px; padding:12pt 14pt; background:#fff; }
    .card.bad { border-color:#fca5a5; background:#fef2f2; }
    .card.good { border-color:#86efac; background:#f0fdf4; }
    .card b { font-size:13.5pt; display:block; margin-bottom:4pt; }
    .card p { font-size:11.5pt; margin:0; line-height:1.55; }
    table { border-collapse:collapse; width:100%; margin:8pt 0; }
    th, td { border:1px solid #cbd5e1; padding:6pt 8pt; font-size:11pt; vertical-align:top; }
    thead th { background:#ecfeff; }
    td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
    table.small th, table.small td { font-size:10pt; padding:4pt 6pt; }
    .grid2 { display:grid; grid-template-columns:1.15fr .85fr; gap:18pt; align-items:start; }
    .meta { font-size:12pt; color:#e6fffa; line-height:1.8; margin-top:26pt; }
    .note { font-size:10pt; color:#64748b; }
    .qa { border-left:4px solid #0f766e; background:#f0fdfa; padding:8pt 12pt; margin:9pt 0; font-size:11pt; line-height:1.5; }
    .pendingbox { border:1.5px dashed #d97706; background:#fffbeb; color:#78350f; padding:12pt 16pt; font-size:12.5pt; line-height:1.7; border-radius:8px; }
    .mono-block { font-family:Consolas,monospace; background:#0b3b36; color:#ccfbf1; padding:14pt 16pt; border-radius:8px; font-size:12pt; line-height:1.8; }
    """
    return f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>汇报演示</title>
    <style>{css}</style></head><body>{''.join(slides)}</body></html>"""


def _to_pdf_edge_cli(html_path: Path, pdf_path: Path):
    """无 Playwright 时的兜底：直接用本机 Edge 命令行打印 PDF（页面尺寸/页边距由 HTML 里的 @page 决定）。"""
    import os
    import shutil
    import subprocess
    cands = [os.environ.get("EDGE_PATH", ""),
             r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
             r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
             shutil.which("msedge") or ""]
    exe = next((c for c in cands if c and Path(c).exists()), None)
    if not exe:
        raise RuntimeError("找不到 Microsoft Edge，无法生成 PDF；请安装 Edge 或 pip install playwright")
    if pdf_path.exists():
        pdf_path.unlink()
    cmd = [exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
           f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()]
    r = subprocess.run(cmd, capture_output=True, timeout=180)
    if not pdf_path.exists():
        raise RuntimeError("Edge 打印 PDF 失败：" + (r.stderr or b"").decode("utf-8", "replace")[:300])


def to_pdf(html_path: Path, pdf_path: Path, landscape=False):
    """用本机 Edge 把 HTML 打成 PDF：优先 Playwright，缺失或失败时退回 Edge 命令行。"""
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page()
            page.goto(html_path.resolve().as_uri(), wait_until="load")
            if landscape:
                page.pdf(path=str(pdf_path), width="13.333in", height="7.5in",
                         print_background=True, margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
            else:
                page.pdf(path=str(pdf_path), format="A4", print_background=True,
                         margin={"top": "16mm", "bottom": "16mm", "left": "14mm", "right": "14mm"},
                         display_header_footer=True,
                         header_template="<span></span>",
                         footer_template="<div style='font-size:8px;color:#64748b;width:100%;text-align:center;'>"
                                         "<span class='pageNumber'></span> / <span class='totalPages'></span></div>")
            browser.close()
            return
    except Exception as e:  # noqa: BLE001
        print(f"[to_pdf] Playwright 不可用（{type(e).__name__}），改用 Edge 命令行：{html_path.name}")
    _to_pdf_edge_cli(html_path, pdf_path)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    r = json.loads((OUT_DIR / "data" / "results.json").read_text(encoding="utf-8"))
    rep_html = REPORT_DIR / "评测与审计报告.html"
    rep_html.write_text(build_report_html(r), encoding="utf-8")
    to_pdf(rep_html, REPORT_DIR / "评测与审计报告.pdf", landscape=False)
    slides_html = REPORT_DIR / "汇报演示.html"
    slides_html.write_text(build_slides_html(r), encoding="utf-8")
    to_pdf(slides_html, REPORT_DIR / "汇报演示.pdf", landscape=True)
    print("已生成：")
    for f in ["评测与审计报告.html", "评测与审计报告.pdf", "汇报演示.html", "汇报演示.pdf"]:
        p = REPORT_DIR / f
        print(f"  {p}  ({p.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
