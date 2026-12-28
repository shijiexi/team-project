# team-project

**shijiexi 与 Zxz124 的协作项目**：分工、任务与进度都在这里。

## 项目内容

| 目录 | 说明 |
| --- | --- |
| [`bilibili-video-quality/`](bilibili-video-quality/) | 视界诊断 · B站视频内容质量诊断器（优质 / 达标 / 待优化）——课程作业，网页版 + 终端版，说明见目录内 [README](bilibili-video-quality/README.md) 与 [使用说明](bilibili-video-quality/使用说明_先看我.txt) |

> 运行方式：电脑装好 Python 3.10+，进入 `bilibili-video-quality/` 双击 `start-cli.bat`（终端版）或 `start.bat`（网页版），首次运行会自动建环境、装依赖、训练模型。


## 成员与分工

| 成员 | GitHub | 角色 | 主要负责 | 交付物 |
| --- | --- | --- | --- | --- |
| 施同学 | @shijiexi | 项目负责人 · 仓库维护 | 统筹进度、仓库与权限管理、最终合并 | 任务看板、最终提交 |
| 邹同学 | @Zxz124 | 协作成员 | 待填（示例：资料调研 / 文档撰写 / 部分代码） | 待填 |

> 上表是起点，随时按实际安排改。分工改动直接提 PR 或开 Issue 说一声。

## 任务怎么分

- **一个任务 = 一个 Issue**：在 [Issues](https://github.com/shijiexi/team-project/issues) 里新建，右侧 **Assignees** 认领负责人，**Labels** 标类型（`文档` `代码` `调研` `设计` `测试`），**Projects** 选 `团队分工看板`。
- **看板四列**：`待办` → `进行中` → `待审核` → `已完成`。做完了自己拖到「待审核」，对方看过再拖到「已完成」。
- **粒度**：一个 Issue 控制在半天到两天能做完；太大的拆成子任务。

## 代码协作约定

1. **不直接推 `main`**：`main` 已开启保护，所有改动必须走 PR，且至少 1 人 Approve。
2. **每人拉自己的分支**：`feat/xxx`（新功能）、`fix/xxx`（修问题）、`docs/xxx`（文档），建议带上名字缩写，如 `feat/zxz-data-clean`、`docs/sjx-readme`。
3. **开工前先同步**：`git checkout main && git pull`，再切分支；每天收工前推一次分支，别攒大提交。
4. **PR 写明做了什么、怎么验证**；作者不能审批自己的 PR，所以由对方点 **Approve** 后再 **Merge**（建议选 Squash and merge）。
5. **提交信息**：`feat: 新增数据清洗脚本`、`docs: 补充分工说明`、`fix: 修正统计口径`。

```bash
# 首次
git clone https://github.com/shijiexi/team-project.git
cd team-project

# 日常
git checkout main && git pull
git checkout -b feat/你的任务名
# ... 写东西 ...
git add .
git commit -m "feat: 说明这次改了什么"
git push -u origin feat/你的任务名
# 然后去 GitHub 点 Compare & pull request，Reviewers 选对方
```

## 权限说明

| 账号 | 仓库权限 | 能做什么 |
| --- | --- | --- |
| @shijiexi | Admin | 全部，含仓库设置与协作者管理 |
| @Zxz124 | Write | 推分支、开/审 PR、管理 Issue、看板与标签；不能删仓库、不能改协作者 |

## 目录约定（可按项目需要增删）

| 路径 | 用途 | 负责人 |
| --- | --- | --- |
| `docs/` | 文档、调研、会议记录 | 待定 |
| `src/` | 代码 | 待定 |
| `.github/` | 协作配置（CODEOWNERS 等） | @shijiexi |
