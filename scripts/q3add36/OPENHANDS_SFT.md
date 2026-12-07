# Qwen3-8B 轨迹微调与外部训练题池

下游评测从 `scripts/q3add36/eval.sh` 进入。当前默认只评 Verified 500 题，每题四次。Multilingual 和 Pro v1 可通过 `--bench` 显式选择。权重核对、运行和汇总命令见[下游评测说明](../q3eval/README.md)。

## 接入教师导出

训练入口为项目根目录下的 `scripts/q3add36/train.sh`。导入时读取同一导出快照里的 `Solved.jsonl`、`Recovered.jsonl`、`Unrepaired.jsonl`、`Resampled.jsonl`。下面三种操作分别执行，`prepare` 和 `check` 仅使用 CPU 与本机分词器。

| 操作 | 调用方式 |
|---|---|
| 分词并生成清单 | `bash scripts/q3add36/train.sh prepare "$export_dir"`，输出新 `data/train.json` 路径 |
| 核对样本、配对、文件校验和及监督位置 | `bash scripts/q3add36/train.sh check "$manifest"`，可在末尾加一个训练组名 |
| 后续显式启动某一组微调 | `bash scripts/q3add36/train.sh fit "$manifest" Solved+Recovered 0,1` |

`$export_dir` 指向 `results/openhands_teacher/<批次>/exports/<快照>/`，`$manifest` 为准备步骤返回的路径。新输入按源文件、分词器和准备代码的指纹单独存放在 `results/qwen3_8b_openhands/`；每个训练组从相同的原始 Qwen3-8B 权重起步，并使用自己的检查点。旧实验仍有独立入口。新入口的 `B`、`C` 分别是 `Solved`、`Solved+Recovered` 的别名。

| 训练组 | 每个 epoch 使用的样本 |
|---|---|
| `Solved` | 全部直接成功 |
| `Solved+Recovered` | 相同的直接成功，加每次修复成功 |
| `Solved+Unrepaired` | 相同的直接成功，加每次修复成功所对应的原始失败 |
| `Solved+Resampled` | 相同的直接成功，加独立从头采样得到的每条成功轨迹 |

例如某题的首跑 `base` 失败，分支一在第二轮、分支二在第一轮分别成功。清单的 `pairs` 会有两行，通过题号、原失败 ID 和修复 ID 配对。JSONL 行的先后顺序可以不同。

| 修复样本键 | 对应的原始失败样本键 |
|---|---|
| `issue-x/Recovered/repair1_round2` | `issue-x/Unrepaired/base/for/repair1_round2` |
| `issue-x/Recovered/repair2_round1` | `issue-x/Unrepaired/base/for/repair2_round1` |

这道题给修复组和原始失败对照组各贡献两次训练样本。两条失败记录可共用相同的分词文件，各自的样本键、出现次数和监督 token 都单独保留。缺失配对、错误父轨迹、同一失败的内容冲突或重复样本键会使导入失败。清单分别报告轨迹数和不同题数。为方便配对比较，分支修复和对应原始失败在两组各自的全局 batch 中使用相同的洗牌位置。

监督位置只覆盖真实助手轮次中的推理、回答、工具调用及该轮结束标记。系统、用户和工具观察均作为上下文。达到上限的轨迹保留原始结束方式。针对超过 131,072 token 的轨迹，本实现将输入切成带重叠前文的因果窗口，每个可监督位置只计一次，每个 epoch 仍按一条轨迹安排。这是本地对长样本的处理约定，论文只给出 128k 长度上限。[论文表 17](https://openreview.net/pdf?id=sU2zvAm0va#page=31)

## 外部训练题池准备方案

本次选用 SWE-rebench V2.1。已冻结的仓库排除清单、按语种抽取 400 道外部任务的规则和原生验证入口见 [V2.1 方案](../openhands_teacher/rebench_v21/README.md)。以下为外部池的一般准备原则。

**先确定任务来源。** 优先取得作者的仓库及 PR 清单、修复前提交、镜像版本、验证测试和质量筛选配置。若已有作者原始四类轨迹，核对来源和配对后可跳过教师采样。若自行重建，应记录为“同协议外部题池”；论文公布的 55,366 题、5,101 个仓库和语言比例是原实验的实际结果，无需倒推录取配额。[论文附录 I.1–I.2](https://openreview.net/pdf?id=sU2zvAm0va#page=29)

| 阶段 | 准备工作 | 可核查的产物 |
|---|---|---|
| 1. 冻结评测边界 | 固定 SWE-bench Verified、Multilingual、Pro 的具体发布版本，提取三者全量 `owner/repo` 并统一大小写。记录已知更名或转移的别名。任一评测仓库下的 PR 均从训练候选中剔除，包括题号不同的 PR。 | 含 `verified`、`multilingual`、`pro` 三个列表的排除清单，附数据版本、仓库数和 SHA-256 |
| 2. 筛选仓库与 PR | 在冻结的 GitHub 快照上覆盖 Python、Go、JavaScript、Rust、Java、PHP、TypeScript、Ruby、C、C++。按原文要求，仓库 stars 至少 1,000，forks、issues、PR 各至少 200，主语言占比至少 60%。选取关联已关闭 issue 的已合并 PR，要求问题描述、修复补丁、测试补丁均非空，包含代码变更，改动不超过 1,000 行且不超过 10 个文件。按仓库和 PR 唯一标识去重。 | 候选清单，记录仓库、issue 与 PR 链接、语言、统计日期、变更规模和剔除原因 |
| 3. 质量和提交核对 | 按论文的 DeepSeek-V3.2 质量评分保留至少 5/10 的题。保存实际模型版本、评分提示与分数，以便复查；作者未提供的细节需标明本地取法。固定修复前的 `base_commit` 和 PR 合入后的提交，按实际合并方式核对两者差异，分开实现补丁和私有测试补丁。 | 逐题的代码提交、问题描述、补丁及其哈希、质量评分记录 |
| 4. 制镜与验题 | 在项目目录内构建或复用固定的 Ubuntu 依赖镜像。`/testbed` 指向干净的修复前代码，教师镜像中只提供修复前的仓库历史。对独立环境先应用测试补丁，要求每项目标测试失败、原有回归测试通过；再验参考修复，要求两类测试全部通过。基础环境报错、测试未执行、结果不稳定应单列原因。 | 每题的镜像摘要、环境构建版本、目标和回归测试命令、两组对照日志及其状态 |
| 5. 冻结可采集题池 | 为每个合格 PR 生成教师入口支持的任务 JSON。汇总各阶段进出数量、各语言和仓库的分布，保存排除清单及任务清单哈希。先验收一小批覆盖不同语言、仓库和测试框架的题，再扩大规模。若预算限定为 400 题，按预先确定的规则从合格外部池抽取并冻结，随后各训练组共用这批输入。 | 冻结的题号清单、逐题 JSON、环境清单、分布与剔除统计。Verified 500 题继续留给下游评测 |

教师入口实际读取的字段为 `id`、`repo`、`base_commit`、`problem_statement`、`gold_patch`、`test_patch`、`lowerdirs`、`image_digest`、`fail_to_pass`、`pass_to_pass`。后两项将稳定的测试名映射为容器内的命令参数列表。每个语言或测试运行器都要确认退出码能区分用例通过、用例失败和环境故障。镜像层位于项目 `.runtime` 下。建议未来将排除清单、任务 JSON 和来源记录放在 `data/external_pool/<版本>/`。这是目录规划，本次未建立真实题池。[教师输入约定](../openhands_teacher/README.md)
