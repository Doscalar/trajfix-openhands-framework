# OpenHands 教师采集和轨迹修复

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
| `bash scripts/openhands_teacher.sh collect --task <题目JSON> --excluded-repos <排除清单JSON> --run <批次名>` | 执行这一题的对照、首跑、修复和独立重采样，支持从已完成的阶段继续 |
| `bash scripts/openhands_teacher.sh export --run <批次名>` | 将已完成题目导出为四个 JSONL 文件，保存该次导出的清单快照 |

真实采集通过宿主环境变量 `TRAJFIX_TEACHER_BASE_URL`、`TRAJFIX_TEACHER_API_KEY` 连接兼容 Chat Completions 的网关。默认策略和诊断、纠正模型是 `DeepSeek-V4-Flash-0731`，审查模型是 `DeepSeek-V4-Pro-0813`。网关路由不同可以单独指定 `TRAJFIX_AUDITOR_BASE_URL`、`TRAJFIX_AUDITOR_API_KEY`；模型路由名可以通过 `TRAJFIX_TEACHER_MODEL`、`TRAJFIX_AUDITOR_MODEL` 显式配置。请求名和服务返回的模型名分别记录。采集前应由服务方确认快照映射。

## 轨迹与判定

1. 每题先在干净环境用测试补丁验证目标测试失败、回归测试通过，再验证参考解全部通过。教师的第一次自主作答使用原生 CodeAct、终端、编辑器和提交工具，每条完整轨迹最多 300 步。
2. 首次失败后，两条独立修复分支各从原始失败出发。每条分支最多两轮，每轮一次续跑。私有诊断定位首错，纠正只生成一步，独立审查使用论文附录 B.3 的系统提示和用户模板，依据公开前缀和候选步骤在 `<REASONING>` 中说明判断依据，在 `<VERDICT>` 中给出 `Natural Continuation` 或 `Reasoning Jump`。只有理由非空且判定为自然延续时才执行该步骤。推理跳跃或回复格式无效时重新生成，最多尝试十个候选。纠正动作可以做探索；代码改动受单文件、单函数约束，运行时另查实际文件改动与支持语言的函数边界。
3. 每条续跑在新覆盖层实际重放前缀，核对工作树和工具观察，再执行纠正动作并自主续跑。仅耗时文本不同可以核对后保留原前缀。其他重放差异单独记为 `unreplayable`。本轮仍失败时，下一轮诊断刚产生的轨迹。到步数上限的补丁也送独立验证，终止标记与主动提交分开记录。
4. 对所有首跑失败题另做四次独立从头采样。集合为 `Solved`、`Recovered`、与每条成功修复一一配对的原始 `Unrepaired`、以及从头采样成功的 `Resampled`。同一原始失败被两条分支救回时保留两份配对记录。

每个批次写入 `results/openhands_teacher/<批次名>/`。每个候选补丁在独立的验证环境应用测试补丁并运行目标与回归测试，私有诊断、审查和评分保留在逐题记录中。可在修复记录的 `audit` 列表中查看审查理由 `reasoning`、判定 `verdict` 和原始回复 `report`。JSONL 的 `messages` 和 `tools` 来自公开交互，包含实际编辑、命令输出和真实结束方式。续跑没有私有提示消息，达到步数上限时不会补造 `finish`。

实现使用项目已有的 OpenHands 0.54.0、OpenHands ACI 编辑器和本机隔离容器。提示按论文附录 B 适配。纠正端单独返回面向公开轨迹的理由和动作，转换成原生工具调用后执行。纠正端的内部分析、私有理由和诊断不会被拷入训练样本。每个动作限时 300 秒，沙箱会话限时 3,600 秒，进程使用两核亲和性和每进程 8 GiB 地址空间限制。作者服务、原始提示代码和任务镜像的逐项一致性需要另行核对。[算法 1 与表 5](https://openreview.net/pdf?id=sU2zvAm0va#page=15) · [推理设置表 8](https://openreview.net/pdf?id=sU2zvAm0va#page=23)
