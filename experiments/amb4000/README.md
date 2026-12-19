# AMB 4000 题运行手册

执行分支为 `1214Version`。本批次只运行 **0–8、11、12**。不运行实验 9 的跨教师模型和实验 10 的参考补丁消融或质量盲审。正常的候选审查和评分核验始终开启。入口只从本批次的新首跑出发。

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

### 全流程命令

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
| 5 | 同一 240 题，最多 2 或 3 次提交，另做 0.5B、B、1.5B 三档实时预算 | 控制机会和模型消耗 |
| 6 | 目标 120 个独立新题，各选一个失败配对，HHH、HJK 各最多 60 题，后者平衡 h/j/k | 每边重复 5 次估计稳定性，复用实验 4 的第一对，再新增 4 对 |
| 7 | 最多 60 个通过状态匹配的独立新题，每边 5 次 | 在相同观察到的执行状态及纠正动作下比较不同历史 |
| 8 | F 比较阈值，240 题比较距离和分支组合 | 语义定位是否超过简单规则，分支如何分配 |
| 11 | 新首跑和修复产生的全部合格训练数据，外测 1531 题 | 不同来源数据能否提升学生模型 |
| 12 | 目标 2000 条共同底座 + 150 条等量数据，内部消融 2000 + 100 | 控制训练样本量和有效监督 token |

### 固定规则

- 一个定位调用同时给出 h（探索）、j（方案选择）、k（错误动作）。均为从 1 计数的第一个丢弃的工具步，保留此前所有步骤。要求 2 ≤ h ≤ j ≤ k。允许重合并独立采样。无有效定位时记 no_anchor，不偷偷从头采样。
- h ≤ 3 时采用 h1/h2/h3，其余采用 h1/j1/k1。每个 h 都是独立采样。每题实际采集 3 次重采样、3 次原版、h1/h2/h3/j1/k1，合计 11 条物理分支。各组按预定槽位复用，逻辑开销各自计算，不能相加当作实际账单。
- 首次定位只在私有侧使用参考材料。公开作答历史采用新版英文提交规则，无提示、无阻断。续跑正式失败后对完整 T1 再诊断。最多 2 轮，每轮最多 10 个纠正候选，最多一个文件一个函数，允许非编辑工具。步数上限 300，温度 1、top-p 0.95、最大输出 32768。只有实验 5 的原版额外补充第三轮。
- 阈值 3 用旧样本确定。2、3、4、5、10 是敏感性分析，禁止按新题成绩重新确定主方法。另报告反向路由和 100 次保持 HHH 比例的随机分配。距离对照从相邻区间（k 的 10% 内）采样，尽量避开原语义点。比例对照为错误步的 1/4、1/2、3/4。所有组合按合法独立槽位组合取平均。
- B 默认取本次旧开发题三条直接 TrajFix 分支总 token 的中位数。也可在首次进入 5 时用 `run --budget 整数` 预先指定。实时实验按预定位置循环执行，每次请求前用输入字节、工具封装余量和完整输出上限保守预留，按回执实际 token 扣减。剩余预算不足即停止，保留半条分支的开销。定位计一次，定位本身超限时不使用它的结果。调用和账单以服务方为准，未返还 usage 的网络重试无法精确计费。
- 实验 7 只使用同一 T0 预先获准的纠正动作。比较不同前缀，核对动作前后仓库树、工作目录、/tmp 内容摘要、终端空闲和纠正工具输出，匹配不足按实际数量报告。不能将这些检查解释为所有进程、内存和时间条件完全一致。控制轨迹不进入训练集。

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
