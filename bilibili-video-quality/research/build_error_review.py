# -*- coding: utf-8 -*-
"""生成《错例与边界清单》→ research/error_review/错例与边界清单.md（10,000 条口径）。

只读 research/error_review/错例候选.csv 与 results.json，规则归类错因；可复跑。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from research.common import build_analysis_frame  # noqa: E402

ERR = Path(__file__).resolve().parent / "error_review" / "错例与边界清单.md"
OUT_DIR = ERR.parent


def reason(row) -> str:
    t = str(row["title"])
    notes = []
    if any(k in t for k in ["相声", "助眠"]) and row["category"] == "旅行":
        notes.append("领域噪声（旅行词搜到相声/助眠）")
    if any(k in t for k in ["星海旅行", "黑马喜剧", "票房", "一口气看完", "午夜规则"]) and row["form"] in ("教程攻略", "其他"):
        notes.append("跨领域/搬运合集混入")
    if row["auth_n_prior"] == 0:
        notes.append("冷启动（0 条历史，只靠领域同期基准）")
    elif row["auth_n_prior"] <= 2:
        notes.append(f"历史仅 {int(row['auth_n_prior'])} 条，基准不稳")
    if row["duration_sec"] < 60:
        notes.append("极短视频（<60 秒）")
    if row["duration_sec"] > 3600:
        notes.append("超长视频（>60 分钟）")
    if not notes:
        notes.append("标题套路词/形态规则误判（模型过度依赖模板词）")
    return "；".join(notes)


def main():
    r = json.load(open(ROOT / "research" / "data" / "results.json", encoding="utf-8"))
    meta = r["meta"]
    cand = pd.read_csv(OUT_DIR / "错例候选.csv")
    fp = cand[cand["error_type"] == "误报(判高)"].copy()
    fn = cand[cand["error_type"] == "漏报(优质被判低)"].copy()
    # 误报里去掉重复的郭德纲系列，最多留 2 条，保证错例多样
    mask = ~fp["title"].str.contains("郭德纲")
    gd = fp[~mask].head(3)
    fp_sel = pd.concat([gd, fp[mask]]).head(10)
    fn_sel = fn.head(10)
    rows = pd.concat([fp_sel.assign(_g="误报（判高）"), fn_sel.assign(_g="漏报（优质被判低）")])
    rows["_reason"] = rows.apply(reason, axis=1)

    raw = pd.read_csv(ROOT / "data" / "bilibili_videos.csv")
    df, _ = build_analysis_frame(raw)
    test = df[df["split"] == "test"]
    n_test = len(test)
    n_hist = int((test["auth_n_prior"] > 0).sum())
    n0 = int((test["auth_n_prior"] == 0).sum())
    dup_t = int(test["title"].str.strip().str.lower().duplicated().sum())

    L = []
    L.append("# 典型错例（20 条）与边界清单（10,000 条口径，2026-12-31）\n")
    L.append(f"> 来源：锁死测试集（≥2026-11-01 发布、满 7 天观察窗、有历史基准，共 {n_test:,} 条）中主方案"
             f"「上下文+标题文本·逻辑回归(C=0.3)」误判置信度最高的样本；误报取前 10（同一「郭德纲相声」重复串只留 3 条），"
             "漏报取前 10。错因是模型行为 + 发布前可见特征的推断，不是对作品或作者的最终评价。\n")
    L.append("## 一、20 条错例\n")
    L.append("| # | 编号 | 领域 | 标题（截断） | 真实→预测 | 置信 | 历史条数/基准来源 | 时长 | 相对倍率 | 归类错因 |")
    L.append("|---|---|---|---|---|---:|---|---:|---:|---|")
    ratio_map = df.set_index("sample_id")["ratio"].to_dict()
    for i, (_, row) in enumerate(rows.iterrows(), 1):
        title = str(row["title"]).replace("|", "｜")
        title = title[:34] + ("…" if len(title) > 34 else "")
        dur = int(row["duration_sec"])
        dur_s = f"{dur} 秒" if dur < 120 else (f"{dur/60:.0f} 分" if dur < 3600 else f"{dur/3600:.1f} 小时")
        L.append(f"| {i} | {row['sample_id']} | {row['category']} | {title} | {row['label']}→{row['pred_label']} | "
                 f"{row['p_max']:.2f} | {int(row['auth_n_prior'])} / {row['baseline_type']} | {dur_s} | "
                 f"{ratio_map.get(row['sample_id'], float('nan')):.2f} | {row['_reason']} |")
    L.append("")
    L.append("### 归类小结\n")
    L.append("- **误报（判高）**：最高置信误报集中在「领域噪声」——旅行关键词搜到郭德纲相声/助眠合集、游戏「星海旅行」攻略混进旅行、"
             "科普搜到《跟着书本去旅行》纪录片；其次是冷启动/历史仅 1–2 条（基准不稳）与「必看/全收集/技巧」等套路标题。")
    L.append("- **漏报（优质被判低）**：超短视频（8–11 秒健身片段）与超长合集（>1 小时纪录片）、粉丝向/系列化内容被时长与模板特征压低；"
             "影视解说「必看/一口气看完」也被判成普通合集。")
    L.append("- **最该转人工的信号**：平台分区与领域不匹配；历史 0–2 条或基准 E<0.10；时长 <60 秒或 >60 分钟；"
             "标题是「必看/合集/一口气看完/跟练」等模板词但缺少账号历史支撑。\n")

    L.append("## 二、边界清单（必须写进报告和答辩）\n")
    L.append("### A. 模型看不见的混杂因素\n")
    for s in [
        "**封面与画面**：封面图、封面大字、首帧、剪辑节奏、画质；标题相同、封面不同可能差一个档。",
        "**内容本身**：教程是否真干货、测评是否客观、剧情/表演、口播与字幕质量。",
        "**出镜人与粉丝基础**：粉丝量、粉丝黏性、人设、历史爆款带来的推荐权重（粉丝数未采集）。",
        "**发布后的外部因素**：热点事件、平台活动/流量扶持、投流、同类竞争、节假日。",
        "**完播率 / 平均观看时长**：数据里没有这两个指标，而它们直接影响推荐。",
        "**发布后的随机性**：同一视频不同时间发布、不同流量池的波动；单次快照无法区分「内容差」和「运气差」。",
        "**账号真实全量历史**：基准只用本数据集中被采到的更早作品，不是账号全部作品；1–3 条历史尤其不可靠。",
    ]:
        L.append(f"{len([x for x in L if x.startswith(('1.','2.','3.','4.','5.','6.','7.'))])+1 if False else ''}- {s}")
    L.append("")
    L.append("### B. 采样偏差（结论能推多远）\n")
    L.append(f"- **非概率抽样**：8 个领域 × 1,250 条来自 B 站搜索综合/播放/收藏/弹幕排序与时间窗检索；头部与高播放作品占比高，长尾与新号被系统性少采。")
    L.append(f"- **领域标签来自搜索关键词**：约 10.5% 的入模样本（901/8,586）平台分区属其他领域核心区（10,000 条口径 1,049/10,000，同为 10.5%），是标签噪声，模型修不了；干净测试集已用 R3 排除。")
    L.append(f"- **单时点快照（一周内两次采集）**：2026-12-24 采 3,200 条 + 12-31 扩 6,800 条；无 24h/72h/7d 序列；测试期集中 2026-11~12 月，训练期为更早，存在时期漂移（测试期优质 31.2% vs 训练期 30.0%，待优化 24.0% vs 30.0%）。")
    L.append(f"- **账号历史覆盖不全**：10,000 条来自 5,529 个作者（其中 1,396 个有 ≥2 条被采作品）；入模 8,586 条来自 4,618 个作者（1,174 个有 ≥2 条），其中 3,989 条（46.5%）用账号历史基准，4,597 条（53.5%）回退领域同期基准；测试集 {n_test:,} 条中 {n0:,} 条（{n0/n_test:.1%}）是冷启动。")
    L.append(f"- **文本范围有限**：标题字符 1–2 gram + 7 个统计量；对韩文、英文、emoji、网络黑话理解弱；没有封面、语音、字幕、简介、标签。")
    L.append(f"- **样本量与显著性**：训练期 5,077 条，5 折 CV 的 Macro-F1 标准差 0.005–0.025；测试集 {n_test:,} 条只评一次；小于 0.02 的差异不宣称显著；锁定干净集仅 800 条，只作上限参考。")
    L.append("")
    L.append("### C. 标签口径的边界\n")
    L.append("- 标签是「相对历史基准的表现档位」，不是内容绝对质量；换基准（账号历史 vs 同领域）、换权重（25/25/30/20）或换阈值（q30=0.8085 / q70=1.1685）都会换档。")
    L.append("- 测试期分布与训练期不同（待优化 24.0% vs 30.0%），且测试期仍沿用训练期参考尺与阈值；阈值边界附近（±5%）本身是噪声带。")
    L.append("- 标签含流量池随机性；干净集仅剔除边界/脏样本后准确率也只从 46.54% 升到 47.75%，说明瓶颈是「发布前信息→互动率」信号弱，不是数据脏。")
    L.append("")
    L.append("### D. 产品与伦理底线\n")
    L.append("- **不自动审批**：低置信（max p<0.45，测试集 32.4%）必须转人工；自动区准确率 51.5%，不能直接定档。")
    L.append("- **不预测爆款、不评价作者**：只输出「相对自身历史」的三档与置信提示；不用于招聘、信贷、保险等高风险决策。")
    L.append("- **人工保留最终判断**：合规/版权/品牌安全/重大选题/商业合作，以及冷启动、历史仅 1–3 条、超长/超短视频、领域不匹配样本，一律人工拍板。")
    L.append("")
    ERR.write_text("\n".join(L), encoding="utf-8")
    print("wrote", ERR, len(rows), "cases")


if __name__ == "__main__":
    main()
