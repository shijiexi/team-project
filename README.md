# team-project

**第四组（邹贤竹 @Zxz124 · 施杰熙 @shijiexi）课程作业仓库**：B 站视频「发布前潜力初筛」三档分类器（待优化 / 达标 / 优质）。

> 只有发布前信息（领域、时长、计划发布时间、内容形态、标题、账号历史基准）→ 判断发布后相对**自身历史基准**的互动效率档位；低置信自动转人工，不预测爆款、不自动审批。发布后的点赞/评论/收藏/转发**只用于打标签，不进特征**。

## 项目在哪里

完整交付内容在 [`bilibili-video-quality/`](bilibili-video-quality/) 目录：

- 先读 [`bilibili-video-quality/00_先看_这是什么有什么用.md`](bilibili-video-quality/00_先看_这是什么有什么用.md)（一页讲清是什么 / 有什么用 / 解决什么 / 怎么读分数）
- 复现命令、口径速览与结果见 [`bilibili-video-quality/README.md`](bilibili-video-quality/README.md)
- 数据卡 [`DATA_CARD.md`](bilibili-video-quality/DATA_CARD.md) ｜ 模型卡 [`MODEL_CARD.md`](bilibili-video-quality/MODEL_CARD.md)
- 报告 [`评测与审计报告.pdf`](bilibili-video-quality/评测与审计报告.pdf) ｜ 答辩演示 [`汇报演示_12月31日.pptx`](bilibili-video-quality/汇报演示_12月31日.pptx)

一键复现（Python 3.10+）：

```bash
cd bilibili-video-quality
python -m pip install -r requirements.txt
python research/run_experiment.py      # 主实验：三档阶梯对照、代价阈值、分组审计、错例导出
python research/evaluate_testset.py    # 锁定干净测试集 800 条自测（先验 SHA256）
```

## 成员与分工

| 成员 | GitHub | 分工 |
|---|---|---|
| 邹贤竹 | @Zxz124 | 数据采集与扩样（10,000 条）、标签口径（E / 历史基准 / 阈值 / 7 天观察窗）、防泄漏切分、锁定干净测试集规则与抽样、错例与边界清单、报告统稿 |
| 施杰熙 | @shijiexi | 建模与阶梯评测、代价阈值、分组公平性审计与 bootstrap / 校准、20 条盲测流程与原始凭证、GitHub 仓库与 PR 互审 |

## 最终口径（2026-12-31 答辩后修订）

| 项 | 数值 |
|---|---|
| 原始采集 | 8 领域 × 1,250 = **10,000 条** → 满 7 天观察窗 8,661 → 有效 8,586 |
| 切分 | 按发布时间：训练 5,077（< 2026-11-01）/ 锁死测试 3,509（≥ 2026-11-01），按作者 GroupKFold(5) 做开发验证 |
| 三档阶梯（测试集） | 多数类 44.77% / 0.2062 → 仅上下文（RF）46.59% / 0.4484 → 上下文+标题文本（LR C=0.3）**46.54% / 0.4626** |
| 锁定干净测试集（800 条，SHA256 冻结） | 准确率 **47.75%** / Macro-F1 **0.4785**（多数类 39.75%） |
| 低置信转人工 | `max p < 0.45` 占 32.4%，自动区准确率 51.5% → 只能分流，不能自动审批 |

结论如实写：只用发布前信息时准确率只比“恒判达标”高 1.77 个百分点；干净测试集也只比全量高 1.2 个百分点——**瓶颈是发布前信号弱，不是数据脏；85 分在该口径下不现实，不造假、不换阈值、不上发布后特征。**

## 协作方式

- 任务用 [Issues](https://github.com/shijiexi/team-project/issues) 跟踪，改动走 PR、双方互审后合入 `main`。
- 答辩后修订按 [Issue #10](https://github.com/shijiexi/team-project/issues/10) 执行：分支 `fix/post-defense-revision`，逐条记录在 [`bilibili-video-quality/答辩反馈与修订记录.md`](bilibili-video-quality/答辩反馈与修订记录.md)。
- 数据仅用于课程学习与研究；脱敏表不含作者名 / ID / BV / 链接 / 原始计数，禁止重新识别作者或用于招聘、信贷等高风险决策。
