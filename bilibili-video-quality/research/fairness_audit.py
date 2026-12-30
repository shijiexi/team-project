# -*- coding: utf-8 -*-
"""分组公平性审计（成员 B 的建模/审计工作，可重跑）。

输入：research/error_review/测试集全部预测明细.csv（锁死测试集 1,109 条，正式模型一次预测结果）
输出：research/fairness/
  - 按领域指标.csv        （含 1,000 次 bootstrap 95% 区间）
  - 按基准来源指标.csv
  - 领域x基准来源_待优化召回.csv
  - 置信度校准.csv
  - 分组公平性审计.md / .json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PRED = ROOT / "error_review" / "测试集全部预测明细.csv"
OUT = ROOT / "fairness"
LABELS = ["待优化", "达标", "优质"]
SEED = 42
N_BOOT = 1000


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    f1s, recs, precs = {}, {}, {}
    for c in LABELS:
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        p = tp / (tp + fp) if (tp + fp) else np.nan
        r = tp / (tp + fn) if (tp + fn) else np.nan
        precs[c], recs[c] = p, r
        f1s[c] = 2 * p * r / (p + r) if (p == p and r == r and (p + r) > 0) else 0.0
    n = len(y_true)
    out = {
        "n": int(n),
        "acc": float((y_true == y_pred).mean()),
        "macro_f1": float(np.mean([f1s[c] for c in LABELS])),
        "recall_优质": float(recs["优质"]),
        "precision_优质": float(precs["优质"]),
        "recall_待优化": float(recs["待优化"]),
        # 非优质被判成优质的比例（高估/误报）；分母 = 真实非优质条数
        "高估率": float(((y_true != "优质") & (y_pred == "优质")).sum() / max((y_true != "优质").sum(), 1)),
        "优质漏报率": float(((y_true == "优质") & (y_pred != "优质")).sum() / max((y_true == "优质").sum(), 1)),
        # 真实档位条数（各组分母，便于判断 0 召回/高估率是否由样本量导致；同时也是高估率的分母口径）
        "真实待优化_n": int((y_true == "待优化").sum()),
        "真实达标_n": int((y_true == "达标").sum()),
        "真实优质_n": int((y_true == "优质").sum()),
        "真实非优质_n": int((y_true != "优质").sum()),
    }
    return out


def boot_ci(y_true: np.ndarray, y_pred: np.ndarray, rng: np.random.Generator) -> dict:
    """对测试集做有放回重抽样，给出 Macro-F1 / 优质召回 / 待优化召回的 95% 区间。"""
    n = len(y_true)
    vals = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        m = metrics(y_true[idx], y_pred[idx])
        vals.append([m["macro_f1"], m["recall_优质"], m["recall_待优化"]])
    a = np.array(vals)
    lo = np.nanpercentile(a, 2.5, axis=0)
    hi = np.nanpercentile(a, 97.5, axis=0)
    return {"mf1_lo": float(lo[0]), "mf1_hi": float(hi[0]),
            "rec_hi_lo": float(lo[1]), "rec_hi_hi": float(hi[1]),
            "rec_low_lo": float(lo[2]), "rec_low_hi": float(hi[2])}


def group_table(d: pd.DataFrame, col: str, rng: np.random.Generator, min_n: int = 30) -> pd.DataFrame:
    rows = []
    for name, g in d.groupby(col, sort=True):
        m = metrics(g["label"].to_numpy(), g["pred_label"].to_numpy())
        ci = boot_ci(g["label"].to_numpy(), g["pred_label"].to_numpy(), rng)
        row = {"group": name, **m, **ci}
        row["_small_n"] = len(g) < min_n
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    d = pd.read_csv(PRED)
    assert len(d) == 1109, len(d)
    # 预测文件自检：三列概率之和≈1，pred_label=argmax，p_max=最大概率
    prob_cols = ["p_待优化", "p_达标", "p_优质"]
    prob_sum = d[prob_cols].sum(axis=1)
    argmax = d[prob_cols].idxmax(axis=1).str.replace("p_", "", regex=False)
    checks = {
        "n_test": int(len(d)),
        "prob_sum_min": float(prob_sum.min()), "prob_sum_max": float(prob_sum.max()),
        "argmax_mismatch": int((argmax != d["pred_label"]).sum()),
        "pmax_mismatch": int((np.abs(d[prob_cols].max(axis=1) - d["p_max"]) > 1e-6).sum()),
        "label_values": d["label"].value_counts().to_dict(),
        "pred_values": d["pred_label"].value_counts().to_dict(),
    }

    overall = metrics(d["label"].to_numpy(), d["pred_label"].to_numpy())
    overall.update(boot_ci(d["label"].to_numpy(), d["pred_label"].to_numpy(), rng))

    dom = group_table(d, "category", rng)
    base = group_table(d, "baseline_type", rng)

    # 领域 × 基准来源 的待优化召回与高估率
    cross_rows = []
    for cat, g1 in d.groupby("category", sort=True):
        for bt, g2 in g1.groupby("baseline_type", sort=True):
            m = metrics(g2["label"].to_numpy(), g2["pred_label"].to_numpy())
            cross_rows.append({"category": cat, "baseline_type": bt, "n": m["n"],
                               "recall_待优化": m["recall_待优化"], "高估率": m["高估率"],
                               "macro_f1": m["macro_f1"],
                               "真实待优化_n": m["真实待优化_n"], "真实优质_n": m["真实优质_n"],
                               "_small_n": m["n"] < 20})
    cross = pd.DataFrame(cross_rows)

    # 置信度校准（top-label：p_max 分箱）
    d["conf_bin"] = pd.cut(d["p_max"], [0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0], right=False)
    cal = (d.groupby("conf_bin", observed=True)
             .apply(lambda g: pd.Series({"n": len(g), "平均置信度": g["p_max"].mean(),
                                         "实际准确率": (g["label"] == g["pred_label"]).mean(),
                                         "覆盖占比": len(g) / len(d)}))
             .reset_index())
    cal["conf_bin"] = cal["conf_bin"].astype(str)
    cal["校准偏差"] = cal["平均置信度"] - cal["实际准确率"]  # >0 表示过度自信
    # ECE（期望校准误差）= Σ (n_b/N)·|平均置信度 - 实际准确率|；MCE = 最大单箱偏差
    cal_ece = {
        "ece": float(((cal["n"] / len(d)) * cal["校准偏差"].abs()).sum()),
        "mce": float(cal["校准偏差"].abs().max()),
        "n_bins": int(len(cal)),
        "definition": "top-label ECE = Σ_b (n_b/N)·|平均置信度_b − 实际准确率_b|，分箱同 置信度校准.csv",
    }

    # 高置信（p_max>=0.8）分领域
    hc = d[d["p_max"] >= 0.8].copy()
    hc_rows = []
    for cat, g in hc.groupby("category", sort=True):
        hc_rows.append({"category": cat, "n": int(len(g)),
                        "真实待优化_n": int((g["label"] == "待优化").sum()),
                        "真实达标_n": int((g["label"] == "达标").sum()),
                        "真实优质_n": int((g["label"] == "优质").sum()),
                        "accuracy": float((g["label"] == g["pred_label"]).mean()),
                        "macro_f1": metrics(g["label"].to_numpy(), g["pred_label"].to_numpy())["macro_f1"],
                        "_small_n": len(g) < 30})
    hc_table = pd.DataFrame(hc_rows)

    # 低置信转人工
    low = d[d["p_max"] < 0.45]
    auto = d[d["p_max"] >= 0.45]
    abstain = {
        "threshold": 0.45,
        "low_n": int(len(low)), "low_share": float(len(low) / len(d)),
        "low_acc": float((low["label"] == low["pred_label"]).mean()),
        "auto_n": int(len(auto)), "auto_acc": float((auto["label"] == auto["pred_label"]).mean()),
        "auto_share": float(len(auto) / len(d)),
    }

    # 写 CSV
    dom.to_csv(OUT / "按领域指标.csv", index=False, encoding="utf-8-sig")
    base.to_csv(OUT / "按基准来源指标.csv", index=False, encoding="utf-8-sig")
    cross.to_csv(OUT / "领域x基准来源_待优化召回.csv", index=False, encoding="utf-8-sig")
    cal.to_csv(OUT / "置信度校准.csv", index=False, encoding="utf-8-sig")
    hc_table.to_csv(OUT / "高置信分领域.csv", index=False, encoding="utf-8-sig")

    res = {"overall": overall, "checks": checks, "domain": dom.to_dict("records"),
           "baseline": base.to_dict("records"), "abstain": abstain,
           "high_conf_by_domain": hc_table.to_dict("records"),
           "cross": cross.to_dict("records"), "calibration": cal.to_dict("records"),
           "calibration_ece": cal_ece}
    (OUT / "分组公平性审计.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    # Markdown
    pct = lambda x: f"{x * 100:.1f}%"
    L = []
    L.append("# 分组公平性审计（测试集 1,109 条，正式模型一次预测）\n")
    L.append("> 由 `python research/fairness_audit.py` 生成；数据源 `research/error_review/测试集全部预测明细.csv`。\n")
    L.append(f"**预测文件自检**：概率和范围 {checks['prob_sum_min']:.4f}–{checks['prob_sum_max']:.4f}，"
             f"argmax 与 pred_label 不一致 {checks['argmax_mismatch']} 条，p_max 不一致 {checks['pmax_mismatch']} 条；"
             f"真实档位分布 {checks['label_values']}，预测分布 {checks['pred_values']}。\n")
    L.append("## 1. 按领域（公平性主维度）\n")
    L.append("> 口径：**高估率** = 真实非优质中被判为“优质”的比例（分母 = `真实非优质_n`，条件于真实非优质）；**优质漏报率** = 真实优质中被判为达标/待优化的比例；"
             "**待优化召回** = 真实待优化中被正确判为待优化的比例。"
             "CSV 同时给出 `真实待优化_n / 真实达标_n / 真实优质_n / 真实非优质_n`，用于判断 0 召回或高估率是否由样本量太小导致。\n")
    L.append("| 领域 | n | 真实 n（待/达/优） | Macro-F1 [95% CI] | 优质召回 [95% CI] | 待优化召回 [95% CI] | 高估率 | 优质漏报率 |")
    L.append("|---|---:|---|---|---|---|---:|---:|")
    for _, r in dom.iterrows():
        L.append(f"| {r['group']} | {int(r['n'])} | {int(r['真实待优化_n'])} / {int(r['真实达标_n'])} / {int(r['真实优质_n'])} | {r['macro_f1']:.3f} [{r['mf1_lo']:.3f}, {r['mf1_hi']:.3f}] | "
                 f"{r['recall_优质']:.3f} [{r['rec_hi_lo']:.3f}, {r['rec_hi_hi']:.3f}] | "
                 f"{r['recall_待优化']:.3f} [{r['rec_low_lo']:.3f}, {r['rec_low_hi']:.3f}] | "
                 f"{pct(r['高估率'])} | {pct(r['优质漏报率'])} |")
    L.append(f"\n**整体**：n={int(overall['n'])}，Macro-F1 {overall['macro_f1']:.3f} "
             f"[{overall['mf1_lo']:.3f}, {overall['mf1_hi']:.3f}]，"
             f"Acc {pct(overall['acc'])}，优质召回 {overall['recall_优质']:.3f}，待优化召回 {overall['recall_待优化']:.3f}。\n")
    L.append("**读法**：美食、美妆的“待优化”召回为 0（模型几乎不在这两个领域输出待优化），"
             "但两个领域真实待优化分别有 25 / 64 条，并非“只有 1–2 条样本”的假象（真实条数见上表/CSV）；"
             "美食高估率最高；影视解说优质召回最低（0.075）；游戏 Macro-F1 最高。"
             "95% CI 由 1,000 次 bootstrap 得到，小样本领域（如健身 n=90）区间很宽，只作方向提示。\n")

    L.append("## 2. 按历史基准来源（公平性第二维度）\n")
    L.append("| 基准来源 | n | 真实 n（待/达/优） | Macro-F1 [95% CI] | 优质召回 | 待优化召回 | 高估率 | 优质漏报率 | Acc |")
    L.append("|---|---:|---|---|---:|---:|---:|---:|---:|")
    for _, r in base.iterrows():
        L.append(f"| {r['group']} | {int(r['n'])} | {int(r['真实待优化_n'])} / {int(r['真实达标_n'])} / {int(r['真实优质_n'])} | {r['macro_f1']:.3f} [{r['mf1_lo']:.3f}, {r['mf1_hi']:.3f}] | "
                 f"{r['recall_优质']:.3f} | {r['recall_待优化']:.3f} | {pct(r['高估率'])} | {pct(r['优质漏报率'])} | {pct(r['acc'])} |")
    L.append("\n**读法**：有账号历史的组（n=261）Acc 47.9% 更高，但“待优化”召回只有 0.158，"
             "明显低于无历史组（0.438）：模型对老账号偏宽容，容易把本应待优化的作品抬成达标/优质。"
             "这解释了产品端“有历史账号的低档建议必须人工复核”的提示。\n")

    L.append("## 3. 领域 × 基准来源：待优化召回（n<20 只列数字不下结论）\n")
    L.append("> CSV 中 `_small_n=True` 即 n<20 的格子；下表「标注」列同步标出 `⚠ n<20`，这类格子只看方向、不作结论。\n")
    L.append("| 领域 | 基准 | n | 待优化召回 | 高估率 | Macro-F1 | 标注 |")
    L.append("|---|---|---:|---:|---:|---:|---|")
    for _, r in cross.iterrows():
        flag = "⚠ n<20" if bool(r["_small_n"]) else "—"
        L.append(f"| {r['category']} | {r['baseline_type']} | {int(r['n'])} | {r['recall_待优化']:.3f} | "
                 f"{pct(r['高估率'])} | {r['macro_f1']:.3f} | {flag} |")
    L.append("")

    L.append("## 4. 置信度校准（能否自动审批）\n")
    L.append("| 最高概率区间 | n | 占比 | 平均置信度 | 实际准确率 | 校准偏差（置信−准确） |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for _, r in cal.iterrows():
        L.append(f"| {r['conf_bin']} | {int(r['n'])} | {pct(r['覆盖占比'])} | {r['平均置信度']:.3f} | {pct(r['实际准确率'])} | {r['校准偏差'] * 100:+.1f} pp |")
    L.append(f"\n- **ECE（期望校准误差，top-label）= {cal_ece['ece']:.3f}**（6 个分箱加权：Σ (n_b/N)·|平均置信度−实际准确率|）；"
             f"**MCE（最大单箱偏差）= {cal_ece['mce']:.3f}**。各箱置信度均高于实际准确率（校准偏差全为正），平均高估约 {cal_ece['ece'] * 100:.1f} 个百分点 → "
             f"`p_max` 只能当“相对排序分”，不能当概率解释，更不能作为自动审批依据。")
    L.append(f"- 以 `p_max < 0.45` 转人工：{abstain['low_n']} 条（{pct(abstain['low_share'])}），这部分准确率仅 {pct(abstain['low_acc'])}；"
             f"剩余自动区 {abstain['auto_n']} 条准确率 {pct(abstain['auto_acc'])}，仍远不足以自动审批。")
    L.append(f"- `p_max ≥ 0.8` 仅 {len(hc)} 条（{len(hc) / len(d):.1%}），整体准确率 {pct((hc['label'] == hc['pred_label']).mean())}；"
             f"分领域 n 全部 <30（美妆 29 条、美食 1 条、健身 2 条…，见 `高置信分领域.csv`，7 个领域 `_small_n` 均为 True），"
             f"各领域真实条数也一并列出，不能按领域给高置信承诺。\n")
    L.append("## 5. 对产品的三条硬约束\n")
    L.append("1. 任何领域都不输出“自动定档”，只做**排序 + 低置信转人工**；美食/美妆的“待优化”召回接近 0，这两个领域的低档提示必须标注“可能漏判”。")
    L.append("2. 有账号历史的 UP 主，模型偏宽容（待优化召回 0.158）→ 其低档结果强制进人工复核池。")
    L.append(f"3. 置信度不是概率保证：ECE={cal_ece['ece']:.3f}（整体偏乐观），0.4–0.5 区间准确率 33% 与随机猜接近；页面展示“倾向档位 + 置信提示”而不是“准确率 XX%”。\n")

    (OUT / "分组公平性审计.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", OUT)
    print(dom[["group", "n", "macro_f1", "recall_优质", "recall_待优化", "高估率"]].round(3).to_string(index=False))
    print(base[["group", "n", "macro_f1", "recall_优质", "recall_待优化", "高估率"]].round(3).to_string(index=False))
    print("checks", checks)
    print("abstain", abstain)
    print("ece", cal_ece)


if __name__ == "__main__":
    main()
