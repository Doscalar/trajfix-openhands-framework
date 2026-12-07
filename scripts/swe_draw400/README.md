# SWE-rebench V2.1 外部 400 题双对照抽样

本目录只用于抽题和执行固定补丁。复验直接使用现有 OpenHands 工程的原生 V2.1 验证器。它不创建教师会话，也不运行 Qwen 训练。

- 固定输入位于 `data/swe_rebench_v21/draw400_v1/inputs/`，其中 `rank_commitment.json` 记录数据版本、仓库排除清单哈希、各语言全排序哈希和首选 400 个位置。首选列表仅表示候选顺序。
- 过程证据位于 `results/swe_rebench_v21_draw400_v1/`。每道题有自己的镜像准备记录、空补丁及参考补丁原生报告、每项测试状态和原始日志。校准题不参与抽样。使用 `python3 -B scripts/swe_draw400/status.py` 可读取进度。
- 正式产物位于 `data/swe_rebench_v21/draw400_v1/frozen/`。只有全部 400 个唯一 PR 合格，按固定上游评分代码独立复算所有入选题的 800 份原始日志，并核对每个被跨过的候选后才原子发布。`certificate.json` 给出摘要和哈希。`manifest.jsonl` 是题单。`replacement_audit.csv` 给出每个位置、入选或淘汰判定、原因、对应的最终题号与证据路径。
- 镜像按摘要缓存在项目的 `.runtime/swe_rebench_v21/incoming/` 和 `blobs/sha256/`。批量验收在各自独立的挂载命名空间临时展开 rootfs，空补丁和参考补丁分别使用干净覆盖层。对源码不等于干净 base 的镜像，尽可能同时保留两份原生评分，并将签出问题单独计入不合格原因。超时、传输和验证器故障分别记录。
- 正式任务如需重新展开，可根据题单中的 `source_row`、`identity_file` 和 `oci_layout` 调用 `bash scripts/openhands_teacher.sh v21-prepare`，输出到新的项目内路径；再用 `v21-verify --controls` 独立复验。固定题单本身保留作为输入。

正式运行中补充了原生离线容器的 `/etc/hosts` 和 `/etc/hostname`。仅使用容器自己的回环地址，外网继续隔离。当前验证环境标记为 `isolated-docker-localhosts-v1`；此前的暂定判定保存在各候选的 `method_history/before-localhost-mapping/`，不计入冻结结果。真实校准题的本机域名解析、连接和双补丁复验保存在 `results/swe_rebench_v21_draw400_v1/verification_method_check/`。

联网端的 `quota_client.py` 只使用公开镜像服务。它复用已校验的 OCI 清单及仓库令牌，遵守服务端拉取额度和等待时间。额度耗尽时只按间隔做官方支持的不计拉取数的 HEAD 检查，不更换网络身份，也不将限流记为试题失败。[Docker Hub 拉取限额说明](https://docs.docker.com/docker-hub/usage/pulls/)

同一固定镜像的空补丁和参考补丁环境都已实际运行，且两份原生日志均证明同一已跟踪文件在起始提交上有内容差异时，调度器可并行验证紧邻的同语种候补。原题仍完成规定的复验。该优化只影响执行时间，最终仍逐个审计原有排序前缀；提前开始的候补有 `ranked_reserve_precheck.json` 记录。
