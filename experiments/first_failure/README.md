# 从首跑失败到修复

这个入口使用 OpenHands 和隔离的 SWE-rebench V2.1 原生评分器。它按给定顺序对每题首跑一次，在遇到有实际工具步骤且官方验收失败的题目时停止筛选。随后只修复这道题。每个分支最多两轮诊断，每轮一次续跑。第一个通过官方验收并正常结束的修复分支出现后，实验结束。

## 准备

在 Linux 上使用项目根目录和 Python 3.12 教师运行环境。需要已冻结的 `data/swe_rebench_v21/draw400_v1/frozen/`、其中的任务 JSON、排除清单，以及清单所引用的本地 OCI 镜像。准备方法见[外部题池说明](../../scripts/swe_draw400/README.md)和[教师运行环境](../../scripts/openhands_teacher/README.md)。

从项目根目录运行以下命令，可以用已知案例验证流程。

```bash
python3 experiments/first_failure/prepare.py \
  --run goodtables-study --case frictionlessdata__goodtables-py-193
```

要按这次筛选预先选定的题序运行，可换一个批次名并使用案例列表。

```bash
python3 experiments/first_failure/prepare.py \
  --run first-failure-study --case-list experiments/first_failure/cases.txt
```

准备器检查冻结清单和任务的 SHA-256，将运行脚本和题序写入 `results/openhands_teacher/<批次名>/`。这一步的模型调用数为 0。相同题序与脚本版本可以继续使用同一个批次名。

## 运行和核验

在宿主环境设置 `TRAJFIX_TEACHER_API_KEY`。以下示例使用 DeepSeek 官方端点，`deepseek-flash` 对应本次实验使用的服务别名。审查也使用该别名。运行记录保留请求和服务实际返回的模型名。

```bash
export TRAJFIX_TEACHER_BASE_URL=https://api.deepseek.com/v1
export TRAJFIX_TEACHER_MODEL=deepseek-flash TRAJFIX_AUDITOR_MODEL=deepseek-flash
export LITELLM_LOCAL_MODEL_COST_MAP=True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TRAJFIX_OCI_ROOTFS_ONLY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
scratch="$PWD/.runtime/openhands_teacher"
export HOME="$scratch/home" TMPDIR="$scratch/tmp" XDG_CACHE_HOME="$scratch/cache" MPLCONFIGDIR="$scratch/cache/mpl"
mkdir -p "$HOME" "$TMPDIR" "$MPLCONFIGDIR"
py="$PWD/.runtime/qwen3_trajfix_add36/ohvenv/bin/python"
run="$PWD/results/openhands_teacher/goodtables-study"
"$py" -B "$run/run_budgeted.py"
"$py" -B "$run/audit_results.py"
```

使用整组题序时，把最后的 `run` 改为 `$PWD/results/openhands_teacher/first-failure-study`。驱动按正常模型参数串行采样，涉及付费 API。名称中的 `budgeted` 来自原实验，这个示例的准备器不设置金额上限。

`summary.json` 给出首跑与修复轮次。每个正式提交的工作目录内有 `trajectory.json`、`candidate.patch` 和 `official/outcome.json`。独立核验脚本复核模型请求摘要、逐步消息、纠正步的函数差异和官方评分，生成 `verified_results.json`，核验时模型调用数为 0。零工具动作的格式失败单列，它没有供 TrajFix 定位的前缀。达到格式上限的工作树保留真实结束标记。

一次纠正的净代码改动限于一个文件中的一个函数，新增和删除均参与计数。范围不合格的候选在私有纠正阶段重新生成。作答模型只收到公开历史和实际工具结果。准备和运行脚本的默认执行内容为采样、修复与评分，GPU 微调由仓库内独立的训练入口负责。
