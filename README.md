# TrajFix OpenHands 框架存档

这个快照保存教师轨迹采集、轨迹修复、Qwen3-8B LoRA 微调和本项目原生 SWE-bench 评测的源码。实验起点为 [TrajFix-baselines](https://github.com/yanyi74/TrajFix-baselines)。

| 模块 | 主要入口 |
|---|---|
| 教师采集与修复 | [教师流程与任务规范](scripts/openhands_teacher/README.md)，入口脚本 scripts/openhands_teacher.sh |
| Qwen3-8B 微调 | [轨迹接入与外部题池说明](scripts/q3add36/OPENHANDS_SFT.md)，入口脚本 scripts/q3add36/train.sh |
| 下游评测 | [Verified 默认评测与其他基准接入](scripts/q3eval/README.md)，默认对 Verified 500 道题各采样四次，入口脚本 scripts/q3add36/eval.sh |
| 外部训练题池 | [SWE-rebench V2.1 原生验证](scripts/openhands_teacher/rebench_v21/README.md)与[400 道题的抽样和冻结](scripts/swe_draw400/README.md) |
| 离线检查 | scripts/openhands_teacher/test_offline.py 与 scripts/q3add36/test_teacher_jsonl.py |

教师端使用 OpenHands CodeAct 的终端、编辑器和提交工具，支持首错诊断、候选动作审查、前缀重放、续跑以及独立验证。学生端按轨迹读取 Solved、Recovered、Unrepaired、Resampled 四类 JSONL，保留同一题的多条修复及对应的失败配对。

这是源码存档。模型权重、LoRA 适配器、分词器、数据集、真实轨迹、实验结果、容器镜像、缓存和认证信息均由运行环境单独提供。脚本保留原部署的目录约定。从新机器运行前，请按各模块说明准备项目路径、依赖、预训练模型和对应任务环境。上游 OpenHands、HarnessFix 和 SWE-bench 依赖由各自项目提供。

requirements/openhands-py312.lock 保存教师运行环境的版本约束，requirements/qwen-sft-core.lock 记录学生训练环境的核心库版本。根目录的 requirements.lock.txt 对应早期基线。ARCHIVE.sha256 可用于核对源码快照的文件内容。
