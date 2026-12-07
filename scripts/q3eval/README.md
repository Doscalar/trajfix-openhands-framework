# Qwen3 下游评测

服务器项目根目录的入口是 `bash scripts/q3add36/eval.sh`。当前实验默认只评 SWE-bench Verified 的 500 道题，每组共 2,000 次采样。四个微调组使用冻结的 400 道外部训练题所产生的训练清单。三个测试集使用与训练仓库排除清单相同的数据集版本。

| 测试集 | 测试题 | 每个模型的采样次数 |
|---|---:|---:|
| SWE-bench Verified | 500 | 2,000 |
| SWE-bench Multilingual | 300 | 1,200 |
| SWE-bench Pro v1 公开测试集 | 731 | 2,924 |

## 离线检查

```bash
bash scripts/q3add36/eval.sh plan
bash scripts/q3add36/eval.sh check
bash scripts/q3add36/eval.sh images --bench multilingual pro
```

`check` 校验所选测试集的 Parquet 文件 SHA-256、全部题号、每题的评测脚本和解析器，以及外部训练题单的冻结指纹。四类教师数据准备好、指定组训练完成后，可用 `check --manifest "$manifest" --arm Solved+Recovered` 单独核对适配器。上述检查都可以离线完成。

## 后续正式运行

`manifest` 为新教师数据经 `train.sh prepare` 生成的 `data/train.json` 的项目内路径。下面的命令在显式启动时才会加载模型和执行测试。

```bash
bash scripts/q3add36/eval.sh run --manifest "$manifest" --arm Solved --gpu 0
bash scripts/q3add36/eval.sh run --manifest "$manifest" --arm Solved+Recovered --gpu 1
bash scripts/q3add36/eval.sh report --run-id external400-v1
```

训练组还有 `Solved+Unrepaired` 和 `Solved+Resampled`。`B`、`C` 分别指向 `Solved` 和 `Solved+Recovered`。`A` 使用同一个原始 Qwen3-8B 基座。各组共用训练清单和测试题顺序。入口按训练的完成记录核对每一组的适配器内容，转换为 FP16 LoRA 后显式加载到同一份固定的 FP16 基座上。

每题四次独立采样。每个试次使用新的 OpenHands 沙箱，步数上限 300，模型上下文 131,072，温度 1.0，top-p 0.95。各组在同一题、试次和轮次共用采样种子。模型只收到公开任务描述，Pro 另含发布方的 requirements 和 interface。Verified 沿用已有镜像和项目先前为指定题设置的源码编辑模式。

默认只运行 Verified。以后需要对照另外两套基准时，显式传 `--bench multilingual pro`，或传 `--bench verified multilingual pro` 选择全部测试集。同一训练组的多个 GPU 进程可分别传 `--shard 0/2` 和 `--shard 1/2`。分片按题号分配，同一道题的四次采样在同一分片。重新执行相同命令可续跑。已生成的补丁会复用，评分环境报错后保留该试次待重试。

## 评分与结果

Verified 和 Multilingual 使用固定版本数据表内的原始测试脚本及项目安装的 SWE-bench 4.1.0 官方解析器。Pro 使用 Scale v1 的逐题运行脚本、解析器及其对应的目标测试、回归测试规则。模型作答与补丁评分使用各自的干净工作区。官方来源见 [SWE-bench 评测程序](https://github.com/SWE-bench/SWE-bench)和 [Scale v1 评测代码](https://github.com/scaleapi/SWE-bench_Pro-os/tree/66f92766bba642462d4bbe5479e83f91f9211862)。

每个训练组、每个测试集各自计算两个百分比。Avg@4 等于通过试次数除以四倍题数。Pass@4 等于至少通过一次的题数除以总题数。题单未全部评分时，报告显示已完成次数和 pending。每个试次保留补丁、模型及镜像指纹和官方评分证据。结果位置为 `results/qwen3_downstream_v1/<run-id>/arms/<训练组>/<测试集>/summary.json`。

## 测试镜像

题单、评分材料位于 `data/qwen3_downstream_v1/`。Verified 可直接复用服务器已有的 500 份官方镜像。其余镜像按需准备。可联网时，运行入口会为发布方的镜像标签绑定内容摘要，并在项目内的临时目录展开。一道题的四个试次共用只读镜像层，期间各自创建独立的可写层。

离线服务器可使用已有项目内 OCI 布局，经 `import-image --bench pro --instance "$id" --digest "$sha256" --layout "$layout"` 登记。也可在有 Docker Hub 网络的连接端批量中转。以下命令从服务器读取中转脚本，实际缓存写入服务器项目目录。例子只准备所选分片的镜像。

```bash
ssh "$user@$server" 'cat /data0/luyz/TRAJFIX/scripts/q3eval/relay_images.py' | python -B - --server "$server" --user "$user" --ask-password --bench multilingual pro --shard 0/8
```

镜像中转只处理尚未缓存的条目。冻结的 400 道训练题使用自己的目录和镜像清单。

### 两套题单的批量缓存与复核

`cache_transfer.py` 用于依次填满 Multilingual 300 题和 Pro v1 731 题共用的内容寻址缓存。它通过发布方的 Docker Hub 元数据核算去重容量，按官方 Linux/amd64 清单摘要下载，遇到公共拉取额度限制会等待。中断后可从已有镜像层和分段续传。就绪记录核对 OCI 清单、配置、全部压缩层，以及评测入口使用的摘要。完成后会对全部唯一内容重新计算 SHA-256。

```bash
ssh "$user@$server" 'cat /data0/luyz/TRAJFIX/scripts/q3eval/cache_transfer.py' | python -B - --server "$server" --user "$user" --ask-password
python3 -B scripts/q3eval/cache_server.py status
```

服务器上的复核文件为 `results/qwen3_downstream_image_cache_v1/audit.json`，逐题清单为同目录的 `images.jsonl`。这两个文件只记录镜像缓存，与模型评测结果分开保存。
