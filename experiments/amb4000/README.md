# AMB 4000 题运行手册

执行分支为 `1214Version`。本批次只运行 **0–8、11、12**。不运行实验 9 的跨教师模型和实验 10 的参考补丁消融或质量盲审。正常的候选审查和评分核验始终开启。入口只从本批次的新首跑出发。

**只做实验 5** 时，直接跳到[离线预算分析](#offline-e5)。这一步不需要 API 密钥、网络、镜像、GPU 或教师环境，不会补做任何未完成分支。

## 1　执行机与启动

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

### 只执行 0–8

以下命令在已有环境中运行。继续已有批次时务必沿用原运行号、模型和网关。0–4、6、7 含付费步骤，5 仅离线计算，8 复用已生成的分支。这个入口不会训练或评测学生。

```bash
export AMB_RUN=amb4000-v1 AMB_WORKERS=2
bash experiments/amb4000/run.sh prepare
bash experiments/amb4000/run.sh run --through 8
```

### 后续包含学生训练和外测的全流程命令

在得到实验执行授权且上述变量已就绪后运行。下列命令会调用付费模型，并在教师阶段完成后准备学生模型、训练 LoRA 和开展外测。保持同一代码、模型、批次号重启即可复用已完成记录。

```bash
export AMB_RUN=amb4000-v1 AMB_WORKERS=2 AMB_GPUS=0,1
bash experiments/amb4000/run.sh all
```

如采集机没有 GPU，改用下面的分阶段命令。训练机使用相同 Git 提交，保留相对路径复制整个 `results/amb4000/$AMB_RUN`，不需要复制教师镜像。训练启动后勿覆盖输出。

```bash
bash experiments/amb4000/run.sh prepare
bash experiments/amb4000/run.sh run --through 0
bash experiments/amb4000/run.sh run --through 4
bash experiments/amb4000/run.sh run
bash experiments/amb4000/run.sh report
bash experiments/amb4000/run.sh export
# 学生机
bash experiments/amb4000/run.sh setup-student
bash experiments/amb4000/run.sh fit
bash experiments/amb4000/run.sh eval
```

`prepare` 做双补丁验收，不进行模型调用。`run --through N` 依次运行到 N。8 是离线组合分析，复用 1 和 3。运行中用 `bash experiments/amb4000/run.sh status` 查看状态。其余写入操作由批次锁保护。可以先在独立批次中用 `run --through 0` 检查首跑统计，继续实验则保持相同运行号。

## 2　样本和实验设计

[冻结抽样清单](external4000_v1/README.md)含 3000 题 SWE-rebench V2.1 和 1000 题 SWE-Gym。旧 400 道作为开发和复现实验，新增 3600 道用于主张的独立检验。原抽样版本中 3068 题来自旧题未覆盖的仓库。使用实际验收清单重新标注。两来源单列，检查 SWE-Gym 八个仓库集中度。仅正式 finish 且官方测试失败的 T0 进入 F，不预设 F=420。不把格式耗尽、步数上限或基础设施中断算作已评分 T0 失败。

| 实验 | 任务数与重复次数 | 研究问题 |
|---|---|---|
| 0 | 双补丁验收，最终 4000 题各首跑一次 | 统一输入与测试 |
| 1 | F 全部，每方法 3 分支 | 重采样、TrajFix、HHH、HJK、AMB 的覆盖和成功产量 |
| 2 | F 全部，复用 3 次重采样的所有正式失败 | 完全重跑再修复能否追平保留前缀 |
| 3 | 新题中按来源和语言分层最多 240 题，每种方法 3 分支 | JJJ、KKK、随机、固定提前 5 步、HHH、HJK 和自适应选择的作用 |
| 4 | F 上 AMB 的每个正式失败 T1 各配一个独立的 T0 修复 | 在同一自主失败条件下修谁更有效 |
| 5 | 全部完成 1、2 的合格失败题 F，按六种顺序离线截断现有记录 | 比较相同 Token、标准化费用和提交次数上限下的结果 |
| 6 | 目标 120 个独立新题，各选一个失败配对，HHH、HJK 各最多 60 题，后者平衡 h/j/k | 每边重复 5 次估计稳定性，复用实验 4 的第一对，再新增 4 对 |
| 7 | 最多 60 个通过状态匹配的独立新题，每边 5 次 | 在相同观察到的执行状态及纠正动作下比较不同历史 |
| 8 | F 比较阈值，240 题比较距离和分支组合 | 语义定位是否超过简单规则，分支如何分配 |
| 11 | 新首跑和修复产生的全部合格训练数据，外测 1531 题 | 不同来源数据能否提升学生模型 |
| 12 | 目标 2000 条共同底座 + 150 条等量数据，内部消融 2000 + 100 | 控制训练样本量和有效监督 token |

### 固定规则

- 一个定位调用同时给出 h（探索）、j（方案选择）、k（错误动作）。均为从 1 计数的第一个丢弃的工具步，保留此前所有步骤。要求 2 ≤ h ≤ j ≤ k。允许重合并独立采样。无有效定位时记 no_anchor，不偷偷从头采样。
- h ≤ 3 时采用 h1/h2/h3，其余采用 h1/j1/k1。每个 h 都是独立采样。每题实际采集 3 次重采样、3 次原版、h1/h2/h3/j1/k1，合计 11 条物理分支。各组按预定槽位复用，逻辑开销各自计算，不能相加当作实际账单。
- 首次定位只在私有侧使用参考材料。公开作答历史采用新版英文提交规则，无提示、无阻断。续跑正式失败后对完整 T1 再诊断。最多 2 轮，每轮最多 10 个纠正候选，最多一个文件一个函数，允许非编辑工具。步数上限 300，温度 1、top-p 0.95、最大输出 32768。实验 5 不再额外采集或为 TrajFix 补第三轮。
- 阈值 3 用旧样本确定。2、3、4、5、10 是敏感性分析，禁止按新题成绩重新确定主方法。另报告反向路由和 100 次保持 HHH 比例的随机分配。距离对照从相邻区间（k 的 10% 内）采样，尽量避开原语义点。比例对照为错误步的 1/4、1/2、3/4。所有组合按合法独立槽位组合取平均。
- 实验 7 只使用同一 T0 预先获准的纠正动作。比较不同前缀，核对动作前后仓库树、工作目录、/tmp 内容摘要、终端空闲和纠正工具输出，匹配不足按实际数量报告。不能将这些检查解释为所有进程、内存和时间条件完全一致。控制轨迹不进入训练集。

<a id="offline-e5"></a>
### 实验 5 的离线预算分析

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

## 3　验收、缓存和恢复

- `prepare` 自动下载固定 revision 的公共分片，按 SHA-256 核验。SWE-Gym 从 [官方 fork](https://github.com/SWE-Gym/SWE-Bench-Fork/tree/242429c188fcfd06aad13fce9a54d450470bf0ac/swebench/harness) 读取固定版本的逐仓库命令和解析器，首次解析 xingyaoww 的 linux/amd64 镜像并冻结摘要。复用镜像内安装好的 testbed，不联网重装包。测试补丁及评分程序仅在验证环境使用。SWE-rebench 沿用固定的上游测试和解析器。
- 正式清单和候补顺序在 Git 中。空补丁必须失败、参考补丁必须通过，已有旧题也复验。客观不合格的按同来源、同语种、预定顺序替换，记录在 substitutions.json。硬件、网络、镜像、解析异常先中断保留，修复后原命令续跑。确认是不可用题包后，仅在验收期将已有 control-error.json 的题号与原因写进批次 control-rejections.json（题号到原因的 JSON 对象）。不得根据模型结果替题。候补不足时保留缺口。不要手改冻结清单。
- 中断后复用每个动作、决策、补丁和正式评分。重放阻塞记录在对应 blocked 文件中，剔出该比较的共同分母。基础设施恢复后重跑原命令。首次导出后固定训练样本，不将两套分母混合。若模型名不符，查明实际网关版本并保留旧批次，切换协议使用新批次。
- 所有统计均分开报告旧题和新题；条件配对仅比较真正出现 T1 的记录。主表按题与按分支分别计数，对照检验以题为单位。没有严格控制预算的分支结果不能宣传为等成本结果。

## 4　学生分组与交付

训练采用固定 Qwen3-8B 基座、双卡 LoRA，沿用原训练器的五轮和超参数。11A 为原始基座。11B 为 Solved。其余均在同一 Solved 上追加。11C 重采样，11D 原版 TrajFix，11E HHH，11F HJK，11G AMB，11H 对应 AMB 每个成功槽位配对的原始失败，11I 从头探索再修复。共享前缀与分支按选择清单使用，同题多条独立成功分别保留。未修复的对照不混入成功类别。

12A 至 F 依次追加普通成功、重采样、TrajFix、HHH、HJK、AMB。核心 12C 和 12F 同题配对，其他组优先同题并按来源、语种补齐。12E1、12E2、12E3 依次追加自主成功、纠正成功及等比例混合。按可用数据同步缩减，短缺或无法构建的组见 export/selections.json。各个 12 系列对照内部按相同的监督 token 数抽稀损失位置，保留完整上下文。仅 `encode` 可离线生成训练清单，不启动 GPU 训练。

评测由 Transformers 直接加载基座及各组适配器，不依赖旧机 GGUF。Verified 500、Multilingual 300、Pro v1 731，每题独立四次，报告首个试次的 Pass@1、Avg@4 和 Pass@4。默认按顺序执行所有可用组。若要分批，示例为 `AMB_GROUPS="11A 11B 11D 11F 11G" bash experiments/amb4000/run.sh eval`。取消该变量后再运行全部组。

交付目录为 `results/amb4000/$AMB_RUN/`，保存 accepted.json、protocol.json、cohort.json、cases/、report/、export/ 和 students.json。报表包含 initial、tasks、branches、summary、routing、combinations、pairs、budget、repeats、context、downstream 各表和 summary.json。下游评分证据位于 results/qwen3_downstream_v1。给出 Git 提交号、各阶段和题目完成情况、适配器哈希、实际 token、未完成和排除原因。不要将私有调用记录、原始对话、API 密钥和训练权重加入 Git。
