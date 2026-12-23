# 4000 题实验 0 与五分支实验 1

执行分支为 `1214Version`。保留 [external4000_v1](external4000_v1) 的 3000 道 SWE-rebench V2.1 和 1000 道 SWE-Gym。旧 400 题作为开发集，新增 3600 题单独统计。实验 1 的任务是采集独立轨迹，组合选择留给后续离线分析。

<a id="resume"></a>
## 1　从当前实验 0 直接进入实验 1

**不要在正在执行的进程下替换代码。** 让 `run --through 0` 完成并退出，或在检查点安全退出后更新。继续原批次请使用原检出目录、原 `AMB_RUN`、原网关和模型变量。不要另建空批次，不要删除首跑或修改旧协议。

```bash
git pull --ff-only origin 1214Version
git rev-parse HEAD
sha256sum -c ARCHIVE.sha256
bash experiments/amb4000/run.sh plan
bash experiments/amb4000/run.sh status
# 如果状态仍显示 0 partial，先用下行命令完成首跑。已完成的题会跳过。
# bash experiments/amb4000/run.sh run --through 0
bash experiments/amb4000/run.sh e1
bash experiments/amb4000/run.sh status
```

`e1` 只接收已完成的实验 0，先检查 stage0.json、各题的 done0.json、initial.json、首跑轨迹、正式评分和模型回执。实验 0 不完整时退出，没有新的首跑请求。重启实验 1 继续使用同一个命令。若只有部分分支重放受阻，其他分支会继续，待环境恢复后重试受阻部分。

兼容由 `d8e60e7` 和 `07b7abd` 启动、尚未开始旧实验 1 的批次。首次接入会校验已发布的代码指纹、未改变的教师流程、题单、模型和网关，原 `protocol.json` 保留，另写 `protocol.e1.json`。新版新批次把方案直接写入 `protocol.json` 的 `e1` 字段。锁文件中的 `teacher` 保留上游教师引擎的通用默认值，实验 1 的实际次数以 `e1.rounds` 和分支的 `branch.json` 为准。如果旧十一分支实验已开始，不会复用其中任何分支作为新实验结果。

## 2　实验 1 的采集与交付

只有首跑 `finish` 且官方评分失败的 T0 进入实验 1。所有失败题完整采集以下五条分支，包括目标测试全部通过、仅回归测试失败的题。格式耗尽、步数耗尽或基础设施错误单列。不存在按 h 值选择路线的逻辑，也没有按 F2P/P2P 分类跳过分支的逻辑。

| 分支目录 | 从哪里开始 | 自主探索 | 最多纠正 | 最多提交 |
|---|---|---:|---:|---:|
| `trajfix1`（TrajFix-A） | 原始 T0 | 0 | 4 | 4 |
| `h1`、`h2` | h 之前的相同前缀，独立采样 | 各 1 | 各 2 | 各 3 |
| `j1`、`j2` | j 之前的相同前缀，独立采样 | 各 1 | 各 2 | 各 3 |

- 每题一次共享诊断，同时找出 h、j、k。三个位置均为从 1 开始的第一个丢弃的工具步，满足 `2 ≤ h ≤ j ≤ k`。位置重合时保留四个独立抽样。k 仅记录，不单独执行。无法定位时四个回退分支记为 `no_anchor`，直接修复仍执行。
- 原版分支逐轮调用同一 TrajFix 修复器，新一轮接收前一轮的失败轨迹和诊断，纠正步严格后移。回退分支从 T0 重放到选定位置之前，再无提示续跑。只有正式提交且评分失败才进入下一轮。没有合格纠正动作或未正式提交时，结束该分支。任何分支成功都不会取消其他分支。
- 每题最多新增 16 次提交，不含 T0。无 TrajFix-B、从头重采样或在线组合选择。每轮最多 10 个候选，每次纠正只允许一个工具调用、最多一个文件中的一个函数。保留原审查和独立评分，温度 1、top-p 0.95、输出上限 32768 token，含重放前缀共 300 步。
- 轨迹保存在 `results/amb4000/$AMB_RUN/cases/<题号>/`。原始首跑在 `base/`，诊断在 `locator/anchors.json`，分支起点在 `positions.json`。每个 `trials/<分支>/` 下的 `auto/` 或 `fix1/` 至 `fix4/` 保留各自的动作、轨迹、候选补丁、官方结果、私有诊断和请求回执。未采纳的候选只进入私有记录，未提交的阶段仍记录调用开销。
- 报表随采集生成，也可在进程退出后执行 `bash experiments/amb4000/run.sh report` 离线复核。查看 `report/initial.csv`、`tasks.csv`（h、j、k、失败类型、定位开销）、`branches.csv`（分支、轮数和胜出阶段）、`phases.csv`（父轨迹和本轮哈希、定位、测试、开销）、`summary.csv`、`summary.json` 和 `blocked.json`。汇总只统计五条分支均结束的题，定位费用每题只计一次。未完成题的已有分支保留在明细中。
- 之后可以用 h1/h2、h1/j1、j1/j2 等独立记录离线比较 hh、hj、jj，也可按每支一轮或两轮纠正以及是否跨分支早停重新统计。不要事后挑选已知成功的分支。不同提交上限和 Token 消耗需单列。

<a id="setup"></a>
## 3　从零准备环境和新批次

使用 Linux x86_64、本地可写文件系统、Python 3.12、Git、curl、flock、skopeo、umoci、bubblewrap、unshare、mount、zstd、支持非特权用户命名空间的 OverlayFS。镜像按摘要缓存，解包目录按任务临时创建。预留充足磁盘和 inode，尤其注意 4000 题的 Docker 层以及下游 1531 题的镜像。镜像、模型和原始数据按需下载。请遵守各来源的许可。

```bash
git clone --branch 1214Version --single-branch https://github.com/Doscalar/trajfix-openhands-framework.git
cd trajfix-openhands-framework
git rev-parse HEAD
sha256sum -c ARCHIVE.sha256
bash experiments/amb4000/run.sh plan
bash experiments/amb4000/run.sh setup
bash experiments/amb4000/run.sh sources
```

`setup` 安装受约束的 OpenHands 0.54.0 教师环境，运行 AMB 离线测试和原版配对集成测试。`sources` 下载、校验数据分片，核对题目、测试数量、补丁哈希及测试配置，尚不运行镜像。以上均不调用付费模型。若仅复查计划，可直接使用 `python3 -B experiments/amb4000/study4000.py plan`。

### 执行机提供的变量

- `TRAJFIX_TEACHER_BASE_URL` 为本机可访问的 OpenAI 兼容 API 根地址，一般含 /v1。密钥通过运行机的 `TRAJFIX_TEACHER_API_KEY` 提供，避免在命令行、日志、Git 或报告里打印。
- `TRAJFIX_TEACHER_MODEL` 使用网关实际支持的 1214 请求 ID，默认 `deepseekv4.1-1214`。`AMB_RESPONSE_MODEL` 默认等于请求 ID。若网关使用别名，显式设置实际 1214 回执名。例如请求名为 deepseek-flash 且提供方确认映射时，回执名可能为 ali/deepseek-v4.1-flash-1214。不要猜测映射。两者至少一个须包含 1214。所有角色共用端点和模型，回执模型漂移或缺少 usage 会停止批次并保留证据。
- `AMB_RUN` 默认 amb4000-v1。不同协议或模型使用不同批次。`AMB_WORKERS` 默认 2，按题并行，先观察内存、镜像拉取限速和 CPU。教师使用远端 API，不需要本地 GPU。
- `AMB_GPUS` 为学生训练与评测的物理 GPU 序号，默认 0,1。训练每两张卡一组，评测每卡一组题号分片。只有执行机具备八卡使用权且显存足够时才设为 0,1,2,3,4,5,6,7。
- 可选 `DOCKERHUB_USER` 与 `DOCKERHUB_TOKEN` 供仓库内的层下载器使用。不要将密钥写进脚本。准备镜像需要访问 Docker Hub，源数据需要访问 Hugging Face 和 GitHub。

设置好模型和网关后，新批次可按以下顺序运行。使用已有首跑的执行机请直接回到[接入步骤](#resume)。

```bash
export AMB_RUN=amb4000-v1 AMB_WORKERS=2
bash experiments/amb4000/run.sh prepare
bash experiments/amb4000/run.sh run --through 0
bash experiments/amb4000/run.sh e1
```

`run` 和 `run --through 1` 会依次补齐实验 0 和 1，可能产生首跑调用。只想处理既有失败请使用 `e1`。上述命令均不训练或评测学生。

## 4　验收、缓存和恢复

- `prepare` 自动下载固定 revision 的公共分片，按 SHA-256 核验。SWE-Gym 从 [官方 fork](https://github.com/SWE-Gym/SWE-Bench-Fork/tree/242429c188fcfd06aad13fce9a54d450470bf0ac/swebench/harness) 读取固定版本的逐仓库命令和解析器，首次解析 xingyaoww 的 linux/amd64 镜像并冻结摘要。复用镜像内安装好的 testbed，不联网重装包。测试补丁及评分程序仅在验证环境使用。SWE-rebench 沿用固定的上游测试和解析器。
- 正式清单和候补顺序在 Git 中。空补丁必须失败、参考补丁必须通过，已有旧题也复验。客观不合格的按同来源、同语种、预定顺序替换，记录在 substitutions.json。硬件、网络、镜像、解析异常先中断保留，修复后原命令续跑。确认是不可用题包后，仅在验收期将已有 control-error.json 的题号与原因写进批次 control-rejections.json（题号到原因的 JSON 对象）。不得根据模型结果替题。候补不足时保留缺口。不要手改冻结清单。
- 中断后复用每个动作、决策、补丁和正式评分。重放阻塞记录在对应 blocked 文件中，剔出该比较的共同分母。基础设施恢复后重跑原命令。若模型名不符，查明实际网关版本并保留旧批次，切换协议使用新批次。
- 所有统计均分开报告旧题和新题；条件配对仅比较真正出现 T1 的记录。主表按题与按分支分别计数，对照检验以题为单位。没有严格控制预算的分支结果不能宣传为等成本结果。


<a id="history"></a>
## 5　历史十一分支实验

下面的命令只适用于已经采集了旧版 11 条分支数据的历史批次。原始实验说明见 [07b7abd](https://github.com/Doscalar/trajfix-openhands-framework/blob/07b7abd61f7a569f7b7d48b907041149fe8f88aa/experiments/amb4000/README.md)。新五分支批次不能直接套用旧的 2–8、11、12、`all`、`budget` 或 `export` 计算。旧版路由只供历史数据复核和完成原有后续流程。

<a id="offline-e5"></a>
### 旧版实验 5 的离线预算分析

旧版进程不会因 GitHub 更新自动切换。先在安全检查点退出当前写入进程，再在干净的 `1214Version` 检出中执行以下命令。请把运行号换成原批次号，原目录留在 `results/amb4000/` 下。

```bash
git pull --ff-only origin 1214Version
export AMB_RUN=amb4000-v1
bash experiments/amb4000/run.sh budget
```

单独调用只需要 Python 3.9+ 标准库和现有批次，亦可用 `python3 -B experiments/amb4000/study4000.py budget --run "$AMB_RUN"`。正常的 `run --through 8` 自动在 4 之后执行同一离线分析，再继续 6–8。`run --through 5` 会先执行尚未完成的 0–4，**仅分析已有数据请使用 budget**。更新自 d8e60e7 的同批续跑会严格检查原协议，只允许指定的 E5 代码变更，并保留原 protocol.json。旧版的 third、budget、done5 和 stage5 文件原样保留，全部排除在新统计之外。

1. 对同一批完成实验 1 和 2 的任务分别比较 TrajFix、重采样后修复、HHH、HJK、AMB。另列开发题和新增题。不需要实验 3 的 240 题子集。尚未完成或被环境阻塞的任务写入 excluded，不计入分母。完整标记与回执、轨迹、补丁或评分不一致时停止报错，绝不调用模型补齐。
2. 共同的首跑 T0 为已知输入，不收重复费用。回退方法每题计一次共享定位。重采样后修复计入实验 1 对应的原始采样一次。每个阶段累计全部已存调用，包括诊断、纠正、审查、续跑和格式重试。失败阶段也消耗预算。
3. 每种方法的三条分支按 6 种排列依次处理，每条分支内部保持自主续跑、纠正 1、纠正 2 的原顺序。只要累计 Token 或费用将超出上限，立即截断，不能跳过超限阶段去挑后续成功。刚好等于上限则保留。只认 `finish` 且正式验证通过。未提交的阶段也计已用 Token，但不占正式提交次数。预算下未解出的题仍在分母中。
4. B 为开发题每题三条 TrajFix 分支合计 Token 的中位数，若旧批次已有 calibration.json 则沿用其中的基准。C 为同一组开发题按统一单价估计的每题费用中位数。分别取 50%、100%、150%。若无可用开发题，请显式传入 `--budget` 和 `--fee-budget`。仅给出 B 时，无开发题情况下按全部未命中输入等值折算 C。
5. 默认每百万 Token 的命中输入、未命中输入、输出分别按 0.02、1、4 元统一折算。仅作横向比较，不代表网关账单。可在首次运行时用 `budget --budget 5000000 --fee-budget 1.20 --prices 0.02 1 4` 指定计划值。首次分析保存 offline5_config.json，后续沿用。没有缓存字段时按未命中计并报告缺失回执数，缺少总用量不能当零。
6. 每题另计算 1 至 9 次正式提交上限，以及每条分支最多 2、3 次的对照。原版只有实际保存的两轮，预算剩余时不填充第三轮。完全不截断的 full 行用于核对实验 1 和 2。六种顺序先逐题平均再汇总，因此解题数和分支成功数可为小数。

输出均在批次的 `report/`。budget_orders.csv 记录每个排列的首个超限阶段，budget.csv 是逐题均值，budget_summary.csv 是汇总及单位解题和成功轨迹开销，budget_curves.svg 展示三种预算曲线。stage5-offline.json 记录配置、纳入和排除题号及零新增模型调用。tokens 和 yuan 只计完整纳入的阶段，未完成阶段的部分开销不能从提交边界精确推算。该分析衡量已有轨迹前缀在各上限下的表现，无法推断重新分配剩余算力后还能额外解出几题。

### 旧版学生分组与交付

训练采用固定 Qwen3-8B 基座、双卡 LoRA，沿用原训练器的五轮和超参数。11A 为原始基座。11B 为 Solved。其余均在同一 Solved 上追加。11C 重采样，11D 原版 TrajFix，11E HHH，11F HJK，11G AMB，11H 对应 AMB 每个成功槽位配对的原始失败，11I 从头探索再修复。共享前缀与分支按选择清单使用，同题多条独立成功分别保留。未修复的对照不混入成功类别。

12A 至 F 依次追加普通成功、重采样、TrajFix、HHH、HJK、AMB。核心 12C 和 12F 同题配对，其他组优先同题并按来源、语种补齐。12E1、12E2、12E3 依次追加自主成功、纠正成功及等比例混合。按可用数据同步缩减，短缺或无法构建的组见 export/selections.json。各个 12 系列对照内部按相同的监督 token 数抽稀损失位置，保留完整上下文。仅 `encode` 可离线生成训练清单，不启动 GPU 训练。

评测由 Transformers 直接加载基座及各组适配器，不依赖旧机 GGUF。Verified 500、Multilingual 300、Pro v1 731，每题独立四次，报告首个试次的 Pass@1、Avg@4 和 Pass@4。默认按顺序执行所有可用组。若要分批，示例为 `AMB_GROUPS="11A 11B 11D 11F 11G" bash experiments/amb4000/run.sh eval`。取消该变量后再运行全部组。

交付目录为 `results/amb4000/$AMB_RUN/`，保存 accepted.json、protocol.json、cohort.json、cases/、report/、export/ 和 students.json。报表包含 initial、tasks、branches、summary、routing、combinations、pairs、budget、repeats、context、downstream 各表和 summary.json。下游评分证据位于 results/qwen3_downstream_v1。给出 Git 提交号、各阶段和题目完成情况、适配器哈希、实际 token、未完成和排除原因。不要将私有调用记录、原始对话、API 密钥和训练权重加入 Git。
