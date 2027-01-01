# -*- coding: utf-8 -*-
"""分组公平性审计（成员 B 的建模/审计工作，可重跑）。

输入：research/error_review/测试集全部预测明细.csv（锁死测试集，正式模型一次预测结果）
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
    # 分子/分母口径：recall_优质 的分母 n_优质、recall_待优化 的分母 n_待优化、
    # 高估率 的分母 n_非优质 —— 直接写进表里，避免「召回 0 是不是因为样本只有 1–2 条」的疑问
    out = {
        "n": int(n),
        "n_优质": int((y_true == "优质").sum()),
        "n_待优化": int((y_true == "待优化").sum()),
        "n_非优质": int((y_true != "优质").sum()),
        "acc": float((y_true == y_pred).mean()),
        "macro_f1": float(np.mean([f1s[c] for c in LABELS])),
        "recall_优质": float(recs["优质"]),
        "precision_优质": float(precs["优质"]),
        "recall_待优化": float(recs["待优化"]),
        # 非优质被判成优质的比例（高估/误报）
        "高估率": float(((y_true != "优质") & (y_pred == "优质")).sum() / max((y_true != "优质").sum(), 1)),
        "优质漏报率": float(((y_true == "优质") & (y_pred != "优质")).sum() / max((y_true == "优质").sum(), 1)),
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
    assert len(d) >= 1000, len(d)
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
                               "n_待优化": m["n_待优化"],
                               "recall_待优化": m["recall_待优化"], "高估率": m["高估率"],
                               "macro_f1": m["macro_f1"], "_small_n": m["n"] < 20})
    cross = pd.DataFrame(cross_rows)

    # 置信度校准
    d["conf_bin"] = pd.cut(d["p_max"], [0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0], right=False)
    cal = (d.groupby("conf_bin", observed=True)
             .apply(lambda g: pd.Series({"n": len(g), "平均置信度": g["p_max"].mean(),
                                         "实际准确率": (g["label"] == g["pred_label"]).mean(),
                                         "覆盖占比": len(g) / len(d)}))
             .reset_index())
    cal["conf_bin"] = cal["conf_bin"].astype(str)
    # ECE（期望校准误差）：按分箱加权 |平均置信度 − 实际准确率|
    ece = float((cal["n"] / len(d) * (cal["平均置信度"] - cal["实际准确率"]).abs()).sum())

    # 高置信（p_max>=0.8）分领域
    hc = d[d["p_max"] >= 0.8].copy()
    hc_rows = []
    for cat, g in hc.groupby("category", sort=True):
        m = metrics(g["label"].to_numpy(), g["pred_label"].to_numpy())
        hc_rows.append({"category": cat, "n": int(len(g)),
                        "n_待优化": m["n_待优化"], "n_优质": m["n_优质"],
                        "accuracy": float((g["label"] == g["pred_label"]).mean()),
                        "macro_f1": m["macro_f1"],
                        "_small_n": len(g) < 14,   # 单类样本 <5 时 macro_f1 不可读，仅作条数参考
                        })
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
           "cross": cross.to_dict("records"), "calibration": cal.to_dict("records"), "ece": ece}
    (OUT / "分组公平性审计.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    # Markdown
    pct = lambda x: f"{x * 100:.1f}%"
    L = []
    L.append(f"# 分组公平性审计（测试集 {len(d):,} 条，正式模型一次预测）\n")
    L.append("> 由 `python research/fairness_audit.py` 生成；数据源 `research/error_review/测试集全部预测明细.csv`。\n")
    L.append(f"**预测文件自检**：概率和范围 {checks['prob_sum_min']:.4f}–{checks['prob_sum_max']:.4f}，"
             f"argmax 与 pred_label 不一致 {checks['argmax_mismatch']} 条，p_max 不一致 {checks['pmax_mismatch']} 条；"
             f"真实档位分布 {checks['label_values']}，预测分布 {checks['pred_values']}。\n")
    L.append("## 1. 按领域（公平性主维度）\n")
    L.append("> 口径：**高估率** = 真实非优质中被判为“优质”的比例（条件于真实非优质）；**优质漏报率** = 真实优质中被判为达标/待优化的比例；"
             "**待优化召回** = 真实待优化中被正确判为待优化的比例。\n")
    L.append("| 领域 | n | 真实待优化 n | 真实优质 n | Macro-F1 [95% CI] | 优质召回 [95% CI] | 待优化召回 [95% CI] | 高估率 | 优质漏报率 |")
    L.append("|---|---:|---:|---:|---|---|---|---:|---:|")
    for _, r in dom.iterrows():
        L.append(f"| {r['group']} | {int(r['n'])} | {int(r['n_待优化'])} | {int(r['n_优质'])} | "
                 f"{r['macro_f1']:.3f} [{r['mf1_lo']:.3f}, {r['mf1_hi']:.3f}] | "
                 f"{r['recall_优质']:.3f} [{r['rec_hi_lo']:.3f}, {r['rec_hi_hi']:.3f}] | "
                 f"{r['recall_待优化']:.3f} [{r['rec_low_lo']:.3f}, {r['rec_low_hi']:.3f}] | "
                 f"{pct(r['高估率'])} | {pct(r['优质漏报率'])} |")
    L.append(f"\n**整体**：n={int(overall['n'])}，Macro-F1 {overall['macro_f1']:.3f} "
             f"[{overall['mf1_lo']:.3f}, {overall['mf1_hi']:.3f}]，"
             f"Acc {pct(overall['acc'])}，优质召回 {overall['recall_优质']:.3f}，待优化召回 {overall['recall_待优化']:.3f}。\n")
    dmin = dom.loc[dom["macro_f1"].idxmin()]; dmax = dom.loc[dom["macro_f1"].idxmax()]
    low_r = dom.loc[dom["recall_待优化"].idxmin()]; hi_r = dom.loc[dom["recall_优质"].idxmin()]
    hi_o = dom.loc[dom["高估率"].idxmax()]
    L.append(f"**读法**：Macro-F1 最低的是{dmin['group']}（{dmin['macro_f1']:.3f}），最高的是{dmax['group']}（{dmax['macro_f1']:.3f}）；"
             f"待优化召回最低的是{low_r['group']}（{low_r['recall_待优化']:.3f}，真实待优化 {int(low_r['n_待优化'])} 条），"
             f"优质召回最低的是{hi_r['group']}（{hi_r['recall_优质']:.3f}），高估率最高的是{hi_o['group']}（{pct(hi_o['高估率'])}）。"
             "95% CI 由 1,000 次 bootstrap 得到，只作方向提示；单领域 n≈400 时区间宽度约 ±0.05，相邻领域差距小于此不要下强结论。\n")

    L.append("## 2. 按历史基准来源（公平性第二维度）\n")
    L.append("| 基准来源 | n | 真实待优化 n | 真实优质 n | Macro-F1 [95% CI] | 优质召回 | 待优化召回 | 高估率 | 优质漏报率 | Acc |")
    L.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|")
    for _, r in base.iterrows():
        L.append(f"| {r['group']} | {int(r['n'])} | {int(r['n_待优化'])} | {int(r['n_优质'])} | "
                 f"{r['macro_f1']:.3f} [{r['mf1_lo']:.3f}, {r['mf1_hi']:.3f}] | "
                 f"{r['recall_优质']:.3f} | {r['recall_待优化']:.3f} | {pct(r['高估率'])} | {pct(r['优质漏报率'])} | {pct(r['acc'])} |")
    b_hist = base[base["group"] == "账号历史"].iloc[0]; b_dom = base[base["group"] == "领域同期"].iloc[0]
    L.append(f"\n**读法**：有账号历史的组（n={int(b_hist['n'])}）Acc {pct(b_hist['acc'])}、待优化召回 {b_hist['recall_待优化']:.3f}；"
             f"领域同期组（n={int(b_dom['n'])}）Acc {pct(b_dom['acc'])}、待优化召回 {b_dom['recall_待优化']:.3f}。"
             "两组在准确率与待优化召回上的差都在 0.1 以上，说明基准来源是系统性偏差维度："
             "产品端必须把「基准来源 + 是否低档」作为人工复核的硬提示。\n")

    L.append("## 3. 领域 × 基准来源：待优化召回（n<20 只列数字不下结论）\n")
    L.append("| 领域 | 基准 | n | 真实待优化 n | 待优化召回 | 高估率 | Macro-F1 | 小样本标记 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---|")
    for _, r in cross.iterrows():
        L.append(f"| {r['category']} | {r['baseline_type']} | {int(r['n'])} | {int(r['n_待优化'])} | "
                 f"{r['recall_待优化']:.3f} | {pct(r['高估率'])} | {r['macro_f1']:.3f} | "
                 f"{'n<20，只列数字不下结论（*）' if r['_small_n'] else ''} |")
    L.append("")

    L.append("## 4. 置信度校准（能否自动审批）\n")
    L.append("| 最高概率区间 | n | 占比 | 平均置信度 | 实际准确率 |")
    L.append("|---|---:|---:|---:|---:|")
    for _, r in cal.iterrows():
        L.append(f"| {r['conf_bin']} | {int(r['n'])} | {pct(r['覆盖占比'])} | {r['平均置信度']:.3f} | {pct(r['实际准确率'])} |")
    cal_45 = cal[cal["conf_bin"].astype(str).str.startswith("[0.4")].iloc[0]
    L.append(f"\n- **ECE（期望校准误差，按上表分箱加权 |置信度 − 准确率|）= {ece:.3f}**；"
             f"分箱内平均置信度普遍高于实际准确率（0.4–0.5 档 {pct(cal_45['平均置信度'])} vs {pct(cal_45['实际准确率'])}），说明 `p_max` 只能当排序信号，不能当概率承诺。")
    L.append(f"- 以 `p_max < 0.45` 转人工：{abstain['low_n']} 条（{pct(abstain['low_share'])}），这部分准确率仅 {pct(abstain['low_acc'])}；"
             f"剩余自动区 {abstain['auto_n']} 条准确率 {pct(abstain['auto_acc'])}，仍远不足以自动审批。")
    hc_top = hc_table.sort_values("n", ascending=False).iloc[0] if len(hc_table) else None
    L.append(f"- `p_max ≥ 0.8` 仅 {len(hc)} 条（{len(hc) / len(d):.1%}），整体准确率 {pct((hc['label'] == hc['pred_label']).mean())}；"
             + (f"分领域最多的是{hc_top['category']} {int(hc_top['n'])} 条，多数领域样本量很小，不能按领域给高置信承诺。\n" if hc_top is not None else "\n"))
    L.append("**高置信（p_max ≥ 0.8）分领域拆分**（`高置信分领域.csv`）：\n")
    L.append("| 领域 | n | 其中真实待优化 | 其中真实优质 | 准确率 | Macro-F1 | 小样本标注 |")
    L.append("|---|---:|---:|---:|---:|---:|---|")
    for _, r in hc_table.iterrows():
        L.append(f"| {r['category']} | {int(r['n'])} | {int(r['n_待优化'])} | {int(r['n_优质'])} | "
                 f"{pct(r['accuracy'])} | {r['macro_f1']:.3f} | {'n<14，macro-F1 不可读' if r['_small_n'] else ''} |")
    L.append(f"\n> 读法：高置信组整体仅 {len(hc)} 条（占 {len(hc) / len(d):.1%}），分领域条数更少，单领域 macro-F1 会被小样本放大或拉低；"
             "本组只用来证明「高置信≠可自动通过」，不能反过来当作分领域的高置信背书。\n")
    L.append("## 5. 对产品的三条硬约束\n")
    L.append(f"1. 任何领域都不输出“自动定档”，只做**排序 + 低置信转人工**；{low_r['group']}的“待优化”召回只有 {low_r['recall_待优化']:.2f}，该领域低档提示必须标注“可能漏判”。")
    L.append(f"2. 有账号历史的 UP 主与领域同期作品的错误结构不同（待优化召回 {b_hist['recall_待优化']:.2f} vs {b_dom['recall_待优化']:.2f}）→ 两类都强制保留人工复核位。")
    L.append(f"3. 置信度不是概率保证：0.4–0.5 区间实际准确率 {pct(cal_45['实际准确率'])}；页面展示“倾向档位 + 置信提示”而不是“准确率 XX%”。\n")

    (OUT / "分组公平性审计.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", OUT)
    print(dom[["group", "n", "n_待优化", "n_优质", "macro_f1", "recall_优质", "recall_待优化", "高估率"]].round(3).to_string(index=False))
    print(base[["group", "n", "n_待优化", "n_优质", "macro_f1", "recall_优质", "recall_待优化", "高估率"]].round(3).to_string(index=False))
    print("checks", checks)
    print("abstain", abstain)


if __name__ == "__main__":
    main()
