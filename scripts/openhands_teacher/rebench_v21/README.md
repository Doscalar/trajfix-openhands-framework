# SWE-rebench V2.1 验证与外部 400 题方案

本项目固定使用 `ibragim-bad/SWE-rebench-V2.1` 的 `26c0145ded93168b0d5d095420155901ad2d5a2f` 快照，验证脚本和日志解析器固定在上游提交 `5792b7851d20bb30b60bf5841834cacd6ce07582`。上游原文件、MIT 许可和逐文件 SHA-256 均在 `upstream/`。输入是一道题的原始数据行。[数据卡](https://huggingface.co/datasets/ibragim-bad/SWE-rebench-V2.1) · [上游 Harbor 渲染代码](https://github.com/SWE-rebench/SWE-rebench-V2/tree/5792b7851d20bb30b60bf5841834cacd6ce07582/lib/harbor_tasks)

## 镜像与验证入口

在服务器的仓库根目录执行以下命令。使用 SSH 中转镜像时，在联网端将 `TRAJFIX_REMOTE_PROJECT` 设为远端仓库的绝对路径。

| 操作 | 调用方式 |
|---|---|
| 准备一题 | `bash scripts/openhands_teacher.sh v21-prepare --row "$row" --repo-identity "$identity" --oci-layout "$layout" --output "$task"` |
| 验证空补丁和参考补丁 | `bash scripts/openhands_teacher.sh v21-verify --task "$task" --controls --output "$report_dir"` |
| 验证给定候选补丁 | `bash scripts/openhands_teacher.sh v21-verify --task "$task" --patch "$patch" --output "$candidate_dir"` |
| 查看抽样设计与配额 | `bash scripts/openhands_teacher.sh v21-plan` |

- 镜像以数据行的 `image_name@sha256` 为依据。导入验证清单、Linux/amd64 配置和镜像层的大小及 SHA-256，用项目内的 rootless umoci 展开。每次验收都从该镜像创建新的私有覆盖层。工作目录使用数据行的 `workdir`，保留镜像环境及该题的 `env`。
- 联网服务器可省略 `--oci-layout`，用 skopeo 按摘要获取公开镜像。这台服务器的公网域名解析不可用，验收使用本地 OCI 布局。联网端也可以使用本目录的 `relay_image.py --server <主机> --user <用户> --image <固定摘要引用>`，将同一公开镜像直接流式暂存到远端项目，返回值就是 `--oci-layout` 的路径。它支持 Docker Hub、已有 SSH 身份和已验证的主机指纹；凭据留在调用端。其他镜像仓库可提供标准 OCI 布局。镜像和工具位于 `.runtime/swe_rebench_v21/`，不占用共享 Docker daemon 的镜像库。服务器当前的 umoci 为 0.4.7，skopeo 为 1.4.1。
- 用 `identity.py owner/repo` 可在联网端查询题目的原始仓库名、GitHub 当前规范名和数值 ID。把返回的 JSON 存在项目中并作为 `--repo-identity` 传入。服务器能访问 GitHub 时可省略此参数。原始行应来自上述固定数据集提交；本地清单记录行内容指纹、镜像摘要和验证代码版本。
- 验证先应用本次给定的候选补丁，再恢复 `test_files`、应用私有 `test_patch`，在原工作目录设置 `test_env` 并执行一次原始 `install_config.test_cmd`。上游 `test.sh` 将完整日志交给该题的 `install_config.log_parser` 和官方 `grade.py`。分别保留每项 F2P、P2P 的结果和原生 reward。测试命令的退出码只作为诊断记录。超时、无法启动评分器或日志文件不完整会单独报错。
- 正式题池的空补丁对照需要每个目标测试被明确观察为失败、原有回归测试全部通过。缺失、跳过、报错均有单独状态。参考补丁须使两组全部通过。教师工作区只使用公开题面和镜像，私有测试和补丁只挂载到验证环境。
- 显式验证报告含 `summary.json`、`outcome.json`、原生 `report.json`、`test_results.json`、`reward.txt` 和原始测试日志。同目录同输入可重复读取，输入或实现不一致须使用新的报告路径。
- 准备后的任务 JSON 也可供现有教师入口读取。初始轨迹、修复分支和独立重采样调用同一个 `verify.grade`，会自动选择 V2.1 评分规则。原有逐测试命令格式仍可用于旧实验。

## 真实校准

公开样例 `0b01001001__spectree-64` 修复 Swagger UI 中查询字段描述缺失的问题，修复前提交为 `a091fab020ac26548250c907bae0855273a98778`。真实镜像摘要为 `sha256:be06b21afc57a57442c3904e23f48efa077b347389068ae188dce0d8abe41cf3`，原生工作目录为 `/spectree`，解析器为 `parse_log_pytest`。

| 固定补丁 | 目标测试通过 | 回归测试通过 | 原生 reward |
|---|---:|---:|---:|
| 空补丁 | 0/1 | 7/7 | 0 |
| 数据集参考补丁 | 1/1 | 7/7 | 1 |

报告位于 `results/swe_rebench_v21_verifier/acceptance/0b01001001__spectree-64/`。这一次校准覆盖一个真实 Python 镜像，另有独立夹具检查测试恢复、环境变量及不同语言的日志格式。其他真实镜像仍需各自按相同流程验收。校准 PR 不进入正式抽样。

## 400 道外部训练题的预定抽样规则

**抽样单位是一道初始外部任务。** 400 题属于教师的输入池。某题能否直接成功、能否修复以及两条分支是否都成功，均在题单冻结后才产生。

### 1. 固定评测仓库排除清单

| 评测集 | 本次使用的分割 | 题数 | 数据行中的不同仓库 |
|---|---|---:|---:|
| SWE-bench Verified | `default/test` | 500 | 12 |
| SWE-bench Multilingual | `default/test` | 300 | 41 |
| SWE-bench Pro | `v1/test` | 731 | 11 |

`exclusions.json` 记录三份数据的确切提交、64 个去重的 GitHub 仓库 ID、规范名和 19 个已核实的旧名，SHA-256 为 `158bd89f589c85edf4c90a227a54e8323e79cdd1628bf73df2f4b71182f48be9`。例如 `vuejs/vue-next` 与 `vuejs/core` 指向同一个仓库，`FriendsOfPHP/PHP-CS-Fixer` 与 `PHP-CS-Fixer/PHP-CS-Fixer` 也指向同一个仓库。每道题在准备、载入及计算入池顺序时，都按不区分大小写的原名、规范名、旧名和数值 ID 核验。这样尚未列出的旧名，只要 GitHub 仍能解析到同一仓库，也会被排除。名字被复用、解析失败或原 PR 归属有歧义时，核对原 PR 和修复前提交，未确认的候选不入池。[Pro 的 731 题版本](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro/blob/main/README.md)

### 2. 去重并固定分层

以 `(GitHub 仓库 ID, PR 号)` 去重，排除校准 PR `(225120376, 64)`、`weak_f2p` 标记和缺少必要代码提交、补丁、镜像或测试配置的候选。重复记录若指向不同 base commit，单列核查。只使用与 TrajFix 表 16 重合的九种语言。Ruby 在 V2.1 无候选。用论文原始任务数重算权重，每种可用语言至少一题，其余名额用最大余数法分配。小语种的一题下限是本实验的选择。[TrajFix 表 16](https://openreview.net/pdf?id=sU2zvAm0va#page=30)

| Python | Go | JavaScript | Rust | Java | PHP | TypeScript | C | C++ | 合计 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 165 | 103 | 39 | 35 | 24 | 16 | 16 | 1 | 1 | **400** |

### 3. 排定主选和候补顺序

种子固定为 `TRAJFIX-rebench-v21-external400-v1`。在每个语言层，使用 `pool.ranking_record` 计算 UTF-8 文本 `种子|数据集提交|语言键|仓库数值ID|PR号` 的 SHA-256，按十六进制值升序排列。并列时按仓库数值 ID、PR 号升序。按配额从前往后验收，后续顺序就是同语种候补顺序。报告各仓库数量与占比，避免事后按教师表现改变抽样权重。

### 4. 验收并冻结题单

按既定顺序逐题检查固定镜像和干净 base commit，运行空补丁、参考补丁两套对照。合格才计入该语言名额。环境故障与确实不合格分开登记，可恢复故障先在相同镜像重试。若某语种确实不足，用尽该层合格候补后披露缺额；其余每一个名额补给仍有容量且`论文该语种题数 /（当前名额 + 1）`最大的语种，平手按语言键排序。`pool.allocation(capacities)` 可复核这一步。总合格数不足 400 时如实记录。

届时冻结的数据包括 400 个题号、GitHub ID 与 PR、语言、排序值、base commit、数据行和镜像摘要、解析器、两组对照证据，以及每个替补的原因。所有微调对照共用这一题单。教师首跑失败或修复失败均保留在统计分母中。本次只登记了方案和排除清单，未从题池中抽取 400 题。
