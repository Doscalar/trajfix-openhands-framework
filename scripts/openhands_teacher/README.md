# OpenHands 教师采集和轨迹修复

1214Version 的三组配对实验使用[独立运行手册](../../experiments/paired1214/README.md)。新采样的统一提交规则在 `task.py` 中，历史首跑仅在新实验副本中替换旧提交规则。下文介绍原有通用采集入口。

`bash scripts/openhands_teacher.sh inspect` 在项目根目录显示协议、OpenHands 版本和代码指纹。这个入口对应论文第 4.3 节的下游训练数据采集。第 3.2 节的 400 条失败轨迹比较使用另一种轮数设置。[TrajFix 第 4.3 节](https://openreview.net/pdf?id=sU2zvAm0va#page=8)

## SWE-rebench V2.1

V2.1 的原生镜像、测试命令、日志解析、实测对照和外部 400 题配额见 [V2.1 验证与抽样方案](rebench_v21/README.md)。`v21-prepare` 用于接入一题，`v21-verify` 用于独立验收，`v21-plan` 只显示方案。

## 准备一题

采集入口接收预先准备的项目内 JSON 文件。每次处理一个 GitHub PR。可为同一批次并行提交不同题号。

| 字段 | 用途 |
|---|---|
| `id`, `repo`, `base_commit` | 唯一题号、`owner/repo`、修复前的完整 40 位提交号 |
| `problem_statement` | 教师在 OpenHands 中看到的问题 |
| `lowerdirs`, `image_digest` | 已准备的 Ubuntu 镜像层，从最高层到最低层列出项目 `.runtime` 内的路径，可用一个完整 rootfs。登记该镜像的 SHA-256 标识，启动时核对 `/testbed` 是声明的干净 Git 提交。制镜阶段应只放入修复前的源码、历史和依赖 |
| `gold_patch`, `test_patch` | 私有的参考补丁和验证补丁，均用 unified diff 文本 |
| `fail_to_pass`, `pass_to_pass` | 两个映射，每个测试名对应一组可在任务镜像内执行的 argv。如 `{"test_total": ["python", "-m", "pytest", "-q", "tests/test_total.py::test_total"]}`。每项约定退出码 0 通过、1 表示断言或用例失败，其他退出码按验证环境错误处理。使用项目适配的测试命令，并覆盖已有回归测试 |

另提供一份离线仓库排除清单，其中 `verified`、`multilingual`、`pro` 分别列出对应评测集的全部 `owner/repo`。入口逐题检查三份清单的并集。题池、镜像和清单需要在采集前备好。

## 入口

| 命令 | 行为 |
|---|---|
| `bash scripts/openhands_teacher.sh inspect` | 离线显示配置 |
| `bash scripts/openhands_teacher.sh check` | 断网运行固定响应的虚构仓库测试，完成后清理临时工作区 |
| `bash scripts/openhands_teacher.sh collect --task <题目JSON> --excluded-repos <排除清单JSON> --run <批次名>` | 按论文第 4.3 节运行首跑、修复和独立重采样 |
| `bash scripts/openhands_teacher.sh repair-existing --task <题目JSON> --source <原始失败base.json> --excluded-repos <排除清单JSON> --run <新批次名>` | 从已获官方失败评分的原始轨迹启动两次独立修复，只运行这道题的修复分支 |
| `bash scripts/openhands_teacher.sh export --run <批次名>` | 将已完成题目导出为四个 JSONL 文件，保存该次导出的清单快照 |

真实采集通过宿主环境变量 `TRAJFIX_TEACHER_BASE_URL`、`TRAJFIX_TEACHER_API_KEY` 连接兼容 Chat Completions 的网关。论文配置中，策略、诊断和纠正使用 `DeepSeek-V4-Flash-0731`，审查使用 `DeepSeek-V4-Pro-0813`。本项目的 shell 入口默认把两类请求都发给 `deepseek-flash`，此批次的服务版本为 `DeepSeek-V4.1-Flash-1017`。[DeepSeek 模型版本表](https://api-docs.deepseek.com/quick_start/pricing/) 网关路由不同可以单独指定 `TRAJFIX_AUDITOR_BASE_URL`、`TRAJFIX_AUDITOR_API_KEY`；模型路由名可以通过 `TRAJFIX_TEACHER_MODEL`、`TRAJFIX_AUDITOR_MODEL` 显式配置。请求名和服务返回的模型名分别记录。采集前应由服务方确认快照映射。

## 轨迹与判定

首跑、自主续跑和重采样支持一次回复中的多个工具调用。OpenHands 按顺序执行，队列清空后才请求下一条回复。轨迹按实际工具动作编号，导出的 JSONL 将这一组调用和各自 ID 对应的结果保留在同一轮。修复从批次中间分叉时，只重放错误动作之前的前缀。纠正候选恰好包含一个工具调用。

1. `collect` 默认选用 `--method paper`。题库准备阶段保存空补丁和参考补丁的验收结果。教师在干净环境里通过 OpenHands CodeAct 自主作答，每条轨迹最多 300 步。`repair-existing` 直接读取已评分的原始失败轨迹，并核对题目、补丁摘要以及原始公开对话。
2. 每条原始失败轨迹启动两次独立修复。每次最多两轮诊断，每轮一次续跑。诊断、纠正和审查采用论文附录 B.1–B.3 模板。诊断可以看参考补丁和验证补丁，纠正生成一个前缀能够支持的最小工具动作。工具调用解析后交给独立审查。自然延续的候选在干净重放的前缀上实际执行，按执行前后的 Git 工作树核对范围。只读动作可改动零个函数。写代码时至多涉及一个文件中的一个函数，新增和删除也分别计数。独立检查器结合函数声明的语法树、所属类型和精确的文件差异验证范围，文件外或函数外的额外改动、二进制或无法归属的修改无法获准。越界候选的整个沙箱被丢弃，只有私有纠正 agent 获知范围限制并重新生成。获准的同一沙箱用于后续自主续跑。每次候选均占用原预算。
3. 在新的任务环境中实际执行错误点之前的原始动作，恢复公开历史，在同一环境实际执行获准动作。续跑策略收到前缀、纠正步及其真实工具观察，包括原生编辑器错误。随后由策略自主选择工具直至提交或用尽轮数。提交补丁在独立环境验证，本轮失败时下一轮诊断本轮生成的失败轨迹。
4. 完整采集还会从头独立重采样四次。`repair-existing` 只运行两次修复。成功轨迹记入 `Recovered`，每条成功轨迹各配一份原始 `Unrepaired`。

每个批次写入 `results/openhands_teacher/<批次名>/`。论文模式的 `rounds/<轮次>/private/scope/attempt_<序号>/` 保存前后补丁、单步差异和具名函数清单。约束适用于该轮的纠正动作。每个候选补丁在独立的验证环境应用测试补丁并运行目标与回归测试，私有诊断、审查和评分保留在逐题记录中。可在修复记录的 `audit` 列表中查看审查理由 `reasoning`、判定 `verdict`、原始回复 `report` 。额外的可执行性记录 `execution_check` 属于 `enhanced` 批次。JSONL 的 `messages` 和 `tools` 来自公开交互，包含实际编辑、命令输出和真实结束方式。续跑没有私有提示消息，达到步数上限时不会补造 `finish`。

实现使用项目已有的 OpenHands 0.54.0、OpenHands ACI 编辑器和本机隔离容器。提示按论文附录 B 适配。纠正端单独返回面向公开轨迹的理由和动作，转换成原生工具调用后执行。纠正端的内部分析、私有理由和诊断不会被拷入训练样本。模型请求超过 300 秒的 Bash 超时会保留在公开动作中，执行器实际限时 300 秒。`finish` 和用完 300 步分别记录，工具格式耗尽的草稿按 `rollout_format_exhausted` 标记并排除出成功数。沙箱会话限时 3,600 秒，进程使用两核亲和性和每进程 8 GiB 地址空间限制。作者服务、原始提示代码和任务镜像的逐项一致性需要另行核对。[算法 1 与表 5](https://openreview.net/pdf?id=sU2zvAm0va#page=15) · [推理设置表 8](https://openreview.net/pdf?id=sU2zvAm0va#page=23)

## 增强实验的前缀评分与公开测试反馈

对照实验需显式选择 `collect --method enhanced` 并使用单独的批次目录，才能启用以下选项。

- `--protect-passing-prefix` 在定位首错后重放此前的动作，用独立验证环境检查当时的补丁。通过的前缀以 `verified_prefix` 保存到该题的 `prefix_checkpoints/`。同一份前缀只记录一次，保留真实结束位置，不补写模型提交动作。该记录单独统计。验证未通过时，继续执行纠正流程。
- `--public-test-plan <项目内 JSON 路径>` 从按题号索引的配置读取 `source_step`、`argv`、`passed_lines`。命令和具名通过记录须来自当前公开前缀。纠正动作获准后先在独立环境复现这些结果，再对工作树发生变化的后续步骤复验。模型看到明确标识的公开反馈，导出的 `messages` 和重放均保留其真实位置。测试进程返回成功但原先的具名通过记录消失，也会触发反馈。官方参考补丁及私有测试结果仅供评分。

公开测试的执行机制可以跨题复用。每题要监控的命令和通过项仍由该题的公开前缀及配置指定。例如，`ast-grep#1588` 的三项测试只用于该题。这个选项监控纠正之后的新动作，前缀能否复现由重放器单独验收。

## 作答与评分的文件隔离

作答进程使用 `actor-tools-only-v1`。沙箱只挂载作答 worker、终端、原生编辑器和它所需的依赖。仓库自带的测试位于公开工作树中。私有补丁、评分器、范围检查和评分日志只进入独立评分环境。两个角色各自使用新的可写层。增强模式的状态记录组件按需挂载。

新采集记录随轨迹保存作答程序清单和指纹。新运行只会从本机已登记的隔离程序归档恢复，诊断或续跑开始前先核对来源。隔离前的旧轨迹和评分记录可作历史对照，保留原始观察。作答端和评分端的可见性检查见[隔离回归测试](test_worker_isolation.py)。

## 通用重放与验收

增强采集默认把新轨迹写为 `openhands-state-v2`。每个动作边界保存任务与镜像、执行器版本、动作与观察的摘要、原生退出状态、Git 工作树与暂存区、持久 Shell 状态、分配的临时路径，以及隔离环境可写层的增量。轨迹中的引用指向项目内按内容寻址的补丁与文件。公开反馈和它在历史中的位置也进入校验链；评分和状态旁证不进入导出的训练消息。

增强纠正和 `replay-check` 默认使用 `--replay-policy continuation`。它逐步核对模型看到的动作与有效输出、真实退出状态、代码与暂存区、Shell 和临时资源。对实际 Cargo 构建新产生的内部缓存差异，记录类别、数量和状态摘要。模型直接读取相关缓存时仍核对内容。程序、项目配置、源码及自定义数据沿用原有检查。带哈希的 Rust 中间库出现内容差异时，还要求库大小和编译元数据匹配，实际运行过的测试程序指纹一致，并观察到具名测试通过。后续步骤只能沿用已经验过的差异。结果标记为 `continuation_equivalent`，表示这段实际前缀通过续跑条件。纠正动作仍须在同一会话实际执行，最终提交仍须通过独立官方验证。

用 `--replay-policy exact` 可以对照此前的逐步状态验收。审计的 `--strict` 同时选择 `exact` 并关闭归档数据文件回填。两种结果记录在各自的验收目录内。

在新沙箱中重新执行动作时，系统按记录复建原生 `mktemp` 的文件或目录。遇到可核实的镜像启动文件或本步新生成的小型普通数据文件差异，可以在隔离沙箱内恢复原字节和名称。恢复前核对权限、当前文件内容、镜像下层是否已有该路径；恢复后再核对完整受监控的状态和 Git 树。测试名、状态、数量和普通程序输出中的数值保留。 Go 的同包并发测试可以交换完整记录的顺序，条件是包汇总闭合，每个具名用例的状态、断言详情及出现次数均相同。只在已识别的报告格式中对耗时、同组结果顺序等显示字段做等价处理。

| 用法 | 结果含义 |
|---|---|
| `bash scripts/openhands_teacher.sh replay-check --collection <批次名> --output <新审计目录> --workers 4` | 按题自动发现原始轨迹，去重、校验已发布的输入指纹，逐条报告首次分歧。加上 `--require-live` 后，非空输入未全部达到可续跑标准或输入全空时返回非零退出码，并保留逐条报告。旧批次如果缺少任务文件索引，可以显式传入 `--manifest`。 |
| `bash scripts/openhands_teacher.sh replay-check --task <任务JSON> --trace <轨迹JSON> --steps <N> --output <新目录>` | 检查指定前缀；省略步数即检查完整动作序列。用 `--replay-policy exact` 对照完整状态，`--strict` 还会关闭已归档数据文件的回填。 |
| `bash scripts/openhands_teacher.sh replay-restore-code --task <任务JSON> --trace <轨迹JSON> --steps <N> --output <新目录>` | 在新的固定镜像上实际应用补丁并核对 Git 树，输出 `candidate.patch` 和 `receipt.json`。适用于独立测补丁；其记录不作恢复了活会话的证明。 |

受监控状态逐项匹配时记录 `recorded_state` 或 `recorded_state_restored`，后者附实际恢复的路径及操作。带隔离标识且未启用状态日志的轨迹可记录为 `legacy_observables`，只覆盖其公开交互和代码证据。若交互无法验证，只有代码检查点通过时才记作“仅代码可恢复”；空轨迹、输入/环境错误与模型测试失败分别统计。`--protect-passing-prefix` 对仅有代码证据的成功补丁另存档，不伪造提交动作，也不写入 `Recovered`。

对 Python 数值实验，采集时可显式启用 `--replay-python-rng`。每个新采样的 actor 有独立种子，按工具步和 Python 子进程调用派生标准库 `random` 种子；重放复用记录。Python 哈希随机化随配置固定。应用自己设定的种子仍有效。这个选项只作用于 actor；操作系统熵、独立 NumPy 生成器、GPU 算法或忽略站点钩子的解释器需要各自的证据。事后无法用这项配置推回一条旧轨迹的未知种子。

对编译缓存或测试并行顺序敏感的新任务，可以选择 `--replay-stable-build`。它在 actor 中关闭 Cargo 增量编译，设置 Rust 测试单线程，并在镜像未定义时把 `SOURCE_DATE_EPOCH` 设为基线提交时间。原生评分镜像沿用数据集设置。该选项会改变构建和测试调度，研究报告应记录是否启用，不能把用它新录的轨迹当作原来的历史环境。

采集选项 `--replay-io-profile standard|build|deep-build` 控制每步可写层扫描预算。三个档分别为 20,000 / 50,000 / 100,000 个条目，256 MiB / 2 GiB / 8 GiB 的变更文件哈希量。未变更文件复用经校验的缓存。可归档的普通非执行文件单个上限为 1 MiB，每步最多归档 16 MiB，优先保存小文件。Git 补丁归档上限为 64 MiB。状态超预算、运行中的后台进程、未覆盖的持久文件描述符、真实结果分歧均有独立报告。该机制没有保存任意进程内存、外部服务或整台虚拟机。

搬迁可重放数据时，同时保留冻结任务和原 OCI 镜像、原始 `cases` 记录、`.runtime/openhands_teacher/replay_sources/` 与 `data/openhands_replay/`。只复制训练 JSONL 会丢失用于重放的状态记录和检查点。重放检查会把逐轨迹证据写入命令指定的输出目录。
