# -*- coding: utf-8 -*-
"""生成 20 条盲测包（匿名样本 + 阶段A/阶段B记录表 + 保密答案）。

运行：python research/make_blind_test.py
生成在 research/blind_test/ 下：
    盲测_20条_匿名.csv        只含发布前可得信息，给人工判断用
    阶段A_纯人工记录表.csv     人工先独立判断（不看模型）
    阶段B_模型辅助记录表.csv   看模型建议后复判
    盲测答案_保密.csv          真实档位 + 模型预测（不要给盲测人看）
    盲测操作说明.md
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research.common import (  # noqa: E402
    BLIND_DIR, LABELS_LOW_TO_HIGH, OUT_DIR, build_analysis_frame,
)

SENSITIVE = re.compile(
    r"(?:江青|毛选|伟人|政治|中共|共产党|国民党|领导人|主席|总统|六四|天安门|台湾|台独|"
    r"香港|澳门|西藏|新疆|疆独|藏独|法轮|习近平|毛泽东|邓小平|江泽民|胡锦涛|拜登|特朗普|普京|泽连斯基|"
    r"雌小鬼|魅魔|擦边|色情|低俗|性暗示|约炮|出轨|裸聊|近亲|乱伦|虐童|自杀|凶杀)"
)


def fmt_duration(sec: float) -> str:
    sec = int(round(float(sec)))
    if sec < 60:
        return f"{sec} 秒"
    if sec < 3600:
        return f"{sec // 60} 分 {sec % 60} 秒"
    return f"{sec // 3600} 小时 {(sec % 3600) // 60} 分"


def main(seed: int = 20261224):
    BLIND_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "bilibili_videos.csv")
    df, meta = build_analysis_frame(raw)
    pred = pd.read_csv(OUT_DIR / "error_review" / "测试集全部预测明细.csv")
    test = df[df["split"] == "test"].reset_index(drop=True)
    merged = test.merge(pred[["sample_id", "pred_label", "p_max", "p_待优化", "p_达标", "p_优质"]],
                        on="sample_id", how="left")
    merged = merged[~merged["title"].str.contains(SENSITIVE)].copy()

    rng = np.random.default_rng(seed)
    picks = []
    # 按真实档位均衡抽 20 条：待优化 7、达标 7、优质 6
    for lab, k in [("待优化", 7), ("达标", 7), ("优质", 6)]:
        pool = merged[merged["label"] == lab]
        idx = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
        for i in idx:
            picks.append(pool.iloc[int(i)])
    blind = pd.DataFrame(picks).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    blind.insert(0, "盲测编号", [f"B{i:02d}" for i in range(1, len(blind) + 1)])

    # 给人工看的信息（禁止出现真实标签、模型预测、ratio、E、网址/作者名）
    rows = []
    for _, r in blind.iterrows():
        if int(r["auth_n_prior"]) >= 1:
            hist = f"有 {int(r['auth_n_prior'])} 条被采样历史作品，账号历史中位效率分 {float(r['auth_med_E']):.2f}"
        else:
            hist = f"无被采样历史作品（基准改用同领域同期中位效率分 {float(r['dom_med_E']):.2f}）"
        rows.append({
            "盲测编号": r["盲测编号"],
            "领域": r["category"],
            "标题": r["title"],
            "时长": fmt_duration(r["duration_sec"]),
            "计划发布时间": pd.to_datetime(r["pub"]).strftime("%Y-%m-%d %H:%M"),
            "内容形态": r["form"],
            "账号历史参考": hist,
        })
    view = pd.DataFrame(rows)
    view.to_csv(BLIND_DIR / "盲测_20条_匿名.csv", index=False, encoding="utf-8-sig")

    # 阶段 A：纯人工
    a = view[["盲测编号", "领域", "标题"]].copy()
    a["人工初判档位（优质/达标/待优化）"] = ""
    a["人工置信度（1-5）"] = ""
    a["耗时（秒）"] = ""
    a["判断理由（一句话，可选）"] = ""
    a.to_csv(BLIND_DIR / "阶段A_纯人工记录表.csv", index=False, encoding="utf-8-sig")

    # 阶段 B：先留空，等阶段 A 填完并锁定后，运行 blind_reveal.py 才生成启封版模型建议，
    # 避免主评提前看到模型建议造成污染。
    b = view[["盲测编号", "领域", "标题"]].copy()
    b["人工复判档位（看完模型后）"] = ""
    b["是否改判（是/否）"] = ""
    b["改判方向（如 达标→优质）"] = ""
    b["备注/改判理由"] = ""
    b.to_csv(BLIND_DIR / "阶段B_模型辅助记录表.csv", index=False, encoding="utf-8-sig")
    for old_file in ["阶段B_模型建议_启封版.csv", "阶段A_锁定凭证.json"]:
        fp = BLIND_DIR / old_file
        if fp.exists():
            fp.unlink()

    # 保密答案
    key = blind[["盲测编号", "sample_id", "category", "title", "label", "pred_label", "p_max",
                 "p_待优化", "p_达标", "p_优质", "baseline_type"]].copy()
    key = key.rename(columns={"label": "真实档位", "pred_label": "模型预测", "p_max": "模型最高概率"})
    key.to_csv(BLIND_DIR / "盲测答案_保密.csv", index=False, encoding="utf-8-sig")

    print(f"已生成 {len(view)} 条盲测样本：{BLIND_DIR}")
    print("  - 盲测_20条_匿名.csv")
    print("  - 阶段A_纯人工记录表.csv（先填这个，不要先看保密答案）")
    print("  - 阶段B_模型辅助记录表.csv（保持空白，阶段A 锁定后再做）")
    print("  - 盲测答案_保密.csv")
    print("下一步：填完阶段A → python research/blind_reveal.py 启封模型建议 → 再填阶段B")
    return view


if __name__ == "__main__":
    main()
