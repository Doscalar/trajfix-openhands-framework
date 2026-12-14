# 1214Version ｜ 大规模失败轨迹修复实验

本分支的入口是 `experiments/paired1214/run.sh`。实验一、二、三共用同一个批次号。数据、模型凭据和结果都留在运行机器上。题量由本地输入决定。原分支的 400 题下载器和训练命令不在本流程内。

## 交给执行 Agent

请用 Linux x86_64 服务器，在新检出的 `1214Version` 上运行下方的准备、预检和启动命令。先确认本机数据路径和输入类型。若提供了原始失败轨迹，请原样复用它们，并且重新运行所有方法。只运行实验一、二、三。完成后交付 `report/`、`cohort.json`、`protocol.json` 和提交号，保留原始文件供复核。凭据只从本机环境读取。

### 1. 准备环境

需要 Python 3.12 的 Linux 运行环境、Git、curl、tar、util-linux、bubblewrap、umoci、zstd、编译工具，以及允许非特权用户命名空间和 overlayfs 的本地文件系统。安装脚本会在新检出目录内准备固定版本的 Python 和 OpenHands 0.54.0。使用原生沙箱和远程模型 API，不加载 GPU 模型。

```bash
git clone --single-branch --branch 1214Version --depth 1 https://github.com/Doscalar/trajfix-openhands-framework.git trajfix-1214
cd trajfix-1214
set -eo pipefail
git rev-parse HEAD
bash experiments/rebench400/setup.sh teacher
S=experiments/paired1214/run.sh
bash "$S" test
```

这里借用旧目录的 `setup.sh teacher` 安装依赖。它不会下载 400 题。离线测试使用脚本化模型和工具，不需要 API key 或题库。

### 2. 接入师兄本地的数据

最简单的方式是复用 Pro 准备好的题包、已解包的镜像和原始首跑记录。在同一个 Bash 终端设置路径并执行预检。将下方三处示例路径换成本机实际路径。

```bash
DATA=/path/to/frozen
IMAGES=/path/to/previous-checkout/.runtime/swe_rebench_v21/images
BASES=/path/to/previous-run
RUN=paired1214_full_v1
INPUT=(--dataset "$DATA" --images "$IMAGES" --bases "$BASES")
bash "$S" check --run "$RUN" "${INPUT[@]}" --sample 200 --seed 1214 --gap 5
```

- **已有原始轨迹**时，题单与 `--bases` 必须逐题匹配。支持 `cases/<ID>/base.json`、`<ID>/base.json`、`<ID>.json`、`<ID>.tar.xz`。压缩包内支持 `run/cases/<ID>/base.json` 或 `cases/<ID>/base.json`。同题只提供一个来源。缺失时会明确报错，防止把旧轨迹和重跑轨迹意外混在一起。
- **只有题包**时，把上面的 `INPUT` 改成 `INPUT=(--dataset "$DATA" --images "$IMAGES")`，启动时每题只新增一次首跑，所有比较共用这条记录。首跑直接通过的题不再修复。
- **本机已有当前检出的镜像缓存**时省略 `--images`。只有原始镜像引用时，可用 `--pull-images` 替代 `--images`，需安装 skopeo 并能访问对应 registry。该模式会在预检时下载、按摘要核验和解包所有缺少的镜像，需要足够磁盘。外部缓存只读，目录应含 `<64位摘要>/image.json` 和同级 `rootfs/`。
- **已有题包**支持 `<DATA>/tasks/<ID>/task.json`、`<DATA>/<ID>/task.json`、单个 `task.json` 或每行一份完整任务的 JSONL。每个 ID 在批次内唯一。缓存以原版 Pro 的镜像收据、提交、测试命令和解析器为准。
- **题目或轨迹分散存放**时，用一份 JSONL 清单逐行引用文件。相对路径按清单所在目录解析。清单中给出 `base_file` 时，省略全局 `--bases`。混合数据集仅在清单明确省略某行的 `base_file` 时为该题生成首跑。

```json
{"instance_id":"owner__repo-123","task_file":"tasks/owner__repo-123/task.json","base_file":"cases/owner__repo-123/base.json"}
```

- **只有原始 SWE-rebench V2.1 行**时，`--dataset` 可指向本地 JSONL、单个 Parquet 或包含多个 Parquet 分片的目录。另给 `--identities /path/to/repositories.json`，接受对象的值或数组内的仓库记录，每条含 `requested`、`canonical`、`github_id`，对应原始 owner/repo、当前仓库名、GitHub 数字 ID。可复用已有核验表。使用框架锁定的 V2.1 版本、带摘要的镜像、原生测试和仓库排除规则。不要把其他数据集的行标为 V2.1。
- **其他已适配的 Pro 题目**可使用[框架通用题目契约](../../scripts/openhands_teacher/README.md)和本项目 `.runtime` 内的镜像层，省略 V2.1 专用的 `--images`。通用题目使用题包声明的目标与回归测试命令。原始 issue 文本、普通聊天记录、单独的 patch、缺少隔离重放信息的轨迹无法直接代替完整 Pro 输入。遇到未支持的数据格式，请先输出缺失字段，保留原数据。

`check` 不调用模型。它核对输入、旧轨迹及评分身份，冻结数据和配置。现有隔离记录中只有原版英文提交规则可迁移，历史工具和观察保持不变。使用可信题包。驱动沿用已有评测集仓库与旧名排除规则，输入不合格时修正数据或显式准备合格清单，不静默替换题目。若要在正式预检前验证一题的空补丁和参考补丁，可另用独立批次号执行下方命令。

```bash
bash "$S" check --run paired1214_preflight "${INPUT[@]}" --limit 1 --controls
```

### 3. 运行三个实验

确保本机已通过环境变量配置 DeepSeek API key。下方命令在未配置时使用终端隐藏输入。教师、定位、诊断、纠正、审查、续跑和重采样统一请求 `deepseek-flash`。请求名和服务返回的模型名保存在每个阶段的私有回执中。

```bash
export TRAJFIX_TEACHER_BASE_URL=https://api.deepseek.com/v1
if [[ -z "${TRAJFIX_TEACHER_API_KEY:-}" ]]; then
  read -rsp 'DeepSeek API key: ' TRAJFIX_TEACHER_API_KEY
  echo
fi
export TRAJFIX_TEACHER_API_KEY
bash "$S" run --run "$RUN" --workers 4 --experiments 1 2 3
bash "$S" status --run "$RUN"
OUT="results/paired1214/$RUN"
cat "$OUT/report/summary.csv"
```

只有 `run` 调用付费模型。该命令默认跑三个实验，可省略 `--experiments 1 2 3`。也可以先执行 `--experiments 1`，完成后用同一批次号执行 `--experiments 2 3`。并发按题目限制，每题内的独立分支依次执行。建议先用 2 至 4 个并发观察内存、CPU、磁盘和 API 限流。单个批次同一时间只运行一个写进程。多个执行机器应使用互斥题单和不同批次号。

**中断恢复**时保留目录，恢复所需环境变量并用相同代码、批次号和运行命令重启。已落盘的请求、动作、阶段和分支会复用。模型响应尚未写入时，中断可能导致该请求重新计费。环境异常停止调度，记录 `interruption.json`，不计为模型失败。可在另一个终端执行 `bash experiments/paired1214/run.sh status --run "$RUN"`。完成后可用 `bash "$S" report --run "$RUN"` 离线重建报表。题单、代码、模型、种子或策略变化时换批次号。保持同一网关配置。

## 实验协议

- 原始首跑记作 T0。仅 `finish` 且正式评分失败的 T0 进入共同分母。直接成功、格式耗尽、步数耗尽分别记录。每条成功都要求执行 `finish` 且评分通过。新采样采用以下统一英文提交规则。

> Every response must include at least one tool call. When you have completed the task, you must call the finish tool to submit your solution. A plain-text response alone does not submit your solution.

- 每条轨迹最多 300 个工具动作，含保留前缀。工具队列沿用 OpenHands，同一轮回复的多个工具依次执行。每个位置最多 10 次格式尝试。温度 1，top-p 0.95，最大输出 32768 token。
- 所有修复共用 Pro 的 TrajFix 流程，每条分支最多两轮诊断，每轮最多 10 个候选，一个纠正动作限定在一个文件的一个函数内，也可以执行不编辑的工具。检查工具错误、无效编辑与代替执行者提交的候选。第一轮正式失败后从新失败记录继续，第二轮首错须晚于上轮纠正步。无合格纠正、定位无效、未提交均单列。参考补丁、验证补丁和诊断仅在私有处理阶段使用，执行者只接收公开历史和工具反馈。
- 一次定位返回 h、j、k，分别是探索相关功能、形成错误决策、首次执行错误动作。步号从 1 起，起点为首个丢弃的动作。保留此前所有动作并恢复工作树。定位格式至多尝试三次，允许语义点重合并记录。定位无效会在对应回退组记录 `no_anchor`，保留分母。只有正式提交且未通过的自主结果才进入后续修复。

### 实验一 ｜ 全量主对照

每个合格 T0 都执行下方九条分支，任意一条通过后其余分支仍继续。所有基线都在本批次重新采样。

| 方法 | 每题执行方式 |
|---|---|
| resample | 3 次全新工作树，从题面开始独立重采样，无纠正 |
| trajfix | 3 次直接从同一 T0 独立重新诊断、纠正、续跑 |
| hjk | 从 h、j、k 各自主续跑一次。如提交失败，记作 T1，在完整 T1 上重新运行 TrajFix |

题目解决率按三条内至少一条成功计算，分支成功率以 3 倍题数为分母。两组的自主续跑次数和正式提交机会不同，不能按等算力解释。

### 实验二 ｜ 回退位置消融

按语言对实验一合格失败题做确定性分层抽样。默认取 200 题，少于 200 时取全部。按各语言题数比例和最大余数分配，用种子和题号排序，抽样在查看对照结果之前冻结。任务无语言字段时归入 unknown。使用相同的首次定位，保留主实验的 trajfix 与 hjk，增加以下五组。每组新增三条独立分支，失败后的纠正规则完全相同。

| 方法 | 三个起点 |
|---|---|
| h_only / j_only / k_only | 每组各自固定在同一个语义点，独立采样三次 |
| random | 在 2 至 k−1 中按种子选三点，足够时无放回 |
| fixed | 三条均取 max(2, k−5)，用 `--gap` 修改距离 |

随机位置不足三个时允许重复。k 等于 2 时没有更早的非初始位置，随机组和固定组均退化到 2。可在 `cases.csv` 查看退化标识和语义点重合情况。

### 实验三 ｜ 同一次自主失败后修 T0 还是 T1

沿用实验二同一批题和实验一同一条 hjk 自主记录。A 只保留自主结果。B 在 T1 提交失败后对 T0 新跑一次独立 TrajFix。C 复用主实验从该 T1 修复的实际结果。B 不借用实验一中表现最好的分支。每条 B 和 C 按题号、分支号、T0 与 T1 的轨迹摘要一一配对。

主表的 auto_only、repair_T0、repair_T1 都包含自主成功并共用 3 倍子集题数的分母。要比较纠正对象，请另看 `comparisons["3:conditional_T0->T1"]`，这里只包含提交后官方失败的 T1。自主成功无需再修，未提交的分支不会触发额外模型调用。没有合格配对时，条件通过率为空。

## 交付与复核

所有产物都在 `results/paired1214/<RUN>/` 下。

| 文件 | 用途 |
|---|---|
| protocol.json、inputs.json、cohort.json | 运行配置、题目与来源摘要、全量失败题及分层子集 |
| report/summary.csv | 实验、方法、成功题数与分支数、自主通过、纠正各轮分母和通过数、失败类型 |
| report/summary.json | 首跑分流、主表、两两新增与丢失题号、按题精确 McNemar 检验和按题聚类的分支成功率差值 bootstrap 区间 |
| report/cases.csv | 每题各方法成功分支数、实际回退位置、退化标识。空白代表不在该组，0 表示已运行且未成功 |
| report/branches.csv、report/attempts.csv | 每个实际分支、每阶段的停止原因、评分、纠正位置、修改函数、补丁摘要及轨迹路径 |
| report/pairs.csv | 每条符合实验三条件的 T1 及其两种实际纠正结果 |
| cases/<ID>/ | 题目副本、原始记录、定位结果、各个分支的轨迹、候选补丁、官方评分与私有请求回执 |

成功率以 0 至 1 的小数记录，空分母显示为空。比较方向为第二个方法减第一个方法。每个配对检验以题目为单位，区间按题重采样 1000 次，多组比较仅作探索。attempts 中的轨迹路径相对 `cases/<ID>/`，pairs 中的结果路径相对批次目录。两项消融复用已有记录，分支表只登记真实执行，不能把主表各组行相加当成独立调用数。

检查完成后，若有 F 道合格首跑失败题、子集大小为 S，实验一应有 9F 条分支，实验二新增 15S 条，实验三新增条数应等于 `pairs.csv` 的数据行数。单条修复内部第二轮只在满足条件时出现。保留原始结果目录，避免把凭据、原始数据、参考测试、私有诊断或大规模产物提交到 GitHub。
