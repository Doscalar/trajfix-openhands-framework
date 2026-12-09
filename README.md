# TrajFix OpenHands 框架存档

这个快照保存教师轨迹采集、轨迹修复、Qwen3-8B LoRA 微调和本项目原生 SWE-bench 评测的源码。实验起点为 [TrajFix-baselines](https://github.com/yanyi74/TrajFix-baselines)。

| 模块 | 主要入口 |
|---|---|
| 教师采集与修复 | [教师流程与任务规范](scripts/openhands_teacher/README.md)，入口脚本 scripts/openhands_teacher.sh |
| 首跑失败与修复实验 | [运行与离线核验](experiments/first_failure/README.md)，可指定单题或按冻结题序筛选 |
| Qwen3-8B 微调 | [轨迹接入与外部题池说明](scripts/q3add36/OPENHANDS_SFT.md)，入口脚本 scripts/q3add36/train.sh |
| 下游评测 | [Verified 默认评测与其他基准接入](scripts/q3eval/README.md)，默认对 Verified 500 道题各采样四次，入口脚本 scripts/q3add36/eval.sh |
| 外部训练题池 | [SWE-rebench V2.1 原生验证](scripts/openhands_teacher/rebench_v21/README.md)与[400 道题的抽样和冻结](scripts/swe_draw400/README.md) |
| 在自己的服务器复现 400 题 | [冻结题单](experiments/rebench400/manifest.jsonl) · [下载题包、镜像、采集轨迹和运行 Qwen LoRA 的 TXT](experiments/rebench400/RUNBOOK.zh-CN.txt) |
| 离线检查 | scripts/openhands_teacher/test_offline.py 与 scripts/q3add36/test_teacher_jsonl.py |

教师端默认按 TrajFix 论文流程诊断首错、审查候选动作、重放前缀并自主续跑。每个纠正步按实际 Git 差异核对一文件一函数约束。作答沙箱使用 `actor-tools-only-v1`，评分实现和官方测试材料在独立验证环境运行。`repair-existing` 可从新隔离环境中已评分的原始失败轨迹启动两次独立修复。学生端按轨迹读取 Solved、Recovered、Unrepaired、Resampled 四类 JSONL，保留同一题的多条修复及对应的失败配对。

仓库提供实验源码、400 个冻结题号、固定镜像引用和校验信息。新服务器可从 Hugging Face 重建题包，从 Docker Hub 下载镜像，步骤见上表的 TXT。模型权重、真实轨迹、实验结果及缓存保存在运行机器。上游 OpenHands、HarnessFix 和 SWE-bench 依赖由各自项目提供。

`rebench400-v1` 分支包含 TRAJFIX_Pro 的工具调用处理。首跑、自主续跑和重采样按 OpenHands 的顺序执行同一条回复中的多个调用，并用调用 ID 配对工具结果。每个实际工具动作计一步。纠正步只接受一个工具调用。

requirements/openhands-py312.lock 保存教师运行环境的版本约束，requirements/qwen-sft-core.lock 记录学生训练环境的核心库版本。根目录的 requirements.lock.txt 对应早期基线。ARCHIVE.sha256 可用于核对源码快照的文件内容。
