# ReBench400：DS V4.1 Flash 1017，独立修复与重采样 4×4

这份结果覆盖冻结的 400 题。首跑通过 306 题，官方测试失败 42 题，因 `format_limit` 未提交 51 题；另有 1 题首跑工具异常，经实验发起人确认，保留原协议并作为未评分异常结案。没有运行微调。

| 失败题至少一次通过的口径 | 修复 | 从头重采样 |
| --- | ---: | ---: |
| 全部 42 道可评分首跑失败题，观测到的端到端成功 | 22/42（52.4%） | 18/42（42.9%） |
| 排除重放异常题后的 41 道同题比较 | 22/41（53.7%） | 17/41（41.5%） |
| 独立分支/尝试，保留全部 168 次分母 | 52/168（31.0%） | 47/168（28.0%） |

![通过率对比](report/success_rates.png)

## 协议和模型

- 基础分支：`rebench400-v1`，提交 `72ac3103152f5b159ced184d50a4f4e1a3657695`。
- 数据集：`ibragim-bad/SWE-rebench-V2.1`，revision `26c0145ded93168b0d5d095420155901ad2d5a2f`。400 题清单 SHA256：`cebab24af2dd753b8cbebcf8df897df3dfcdde4bf28fdb9cd1307bd64935b27a`。
- 每题首跑一次。42 道可评分失败题各启动 4 条修复分支，第一轮均基于同一条失败首跑；每条分支最多 2 轮。另独立从头重采样 4 次，不因其他分支提前成功而省略。共 168 条修复分支、168 次重采样记录。
- 按原运行规则，51 道 `format_limit` 未提交题未进入修复/重采样比较。它们的记录也在本目录的逐题归档内。
- Paper 模式；最多 300 工具步（含前缀）；temperature=1、top_p=0.95、max output tokens=32768；单工具超时 300 秒、actor session 3600 秒。完整参数见解压后的 `run/protocol.json`。
- 所有角色请求 `deepseek-flash`。服务回执出现 `ali/deepseek-v4.1-flash-1017` 和 `deepseek/deepseek-flash` 两种标签，原始回执均已保留；不把通用标签冒充为显式版本标签。每个逻辑尝试/轮次使用独立 `cache_task_id`。
- 修复每条分支最多有两轮，重采样每次是一条新轨迹，因此这是上述指定协议的比较，不代表等 token 或等工具调用预算的比较。

## 文件

- [逐题结果](report/cases.csv)、[所有尝试/修复轮次](report/attempts.csv)、[总体和分语言统计](report/summary.csv)。
- [逐题归档索引](case_index.csv)：400 个题号、结果、压缩包位置、大小和 SHA256。
- [同题结果分布](report/comparison.png)、[累计重采样曲线](report/resampling_curve.png)、[分语言对比](report/by_language.png)。
- [环境异常](report/environment_errors.csv)、[中断恢复记录](report/interrupted_attempts.csv)。
- `raw/cases/*.tar.xz`：每题一个压缩包，包含已经产生的轨迹、补丁、请求回执、诊断/审计/修复中间记录、官方测试输出和评分。成功与失败均在内。工具异常中止的尝试没有伪造完整轨迹或评分。
- `raw/interrupted_attempts.tar.xz`：9 次未完成尝试的中断归档；`raw/logs.tar.xz`：采集日志；`raw/replay_diagnostics.tar.xz`：HDMF 重放异常诊断。
- `raw/run_metadata.tar.xz`：参数、冻结清单、运行时源码差异 `source.patch`、来源信息和异常决定。没有提交 API 密钥文件或凭据配置。
- [inventory.json.gz](inventory.json.gz)：所有压缩文件及其成员的发布版 SHA256；[sanitization.json](sanitization.json)：脱敏规则及有变化文件的原始/发布版 SHA256。

四类 JSONL 按框架原有导出语义提供；失败轨迹的全集应查看逐题归档。

| 文件 | 条数 | 含义 |
| --- | ---: | --- |
| [Solved.jsonl.gz](exports/Solved.jsonl.gz) | 306 | 首跑成功轨迹 |
| [Recovered.jsonl.gz](exports/Recovered.jsonl.gz) | 52 | 修复成功分支的最终轨迹 |
| [Unrepaired.jsonl.gz](exports/Unrepaired.jsonl.gz) | 52 | 与每条成功修复配对的原失败首跑；同题可能重复 |
| [Resampled.jsonl.gz](exports/Resampled.jsonl.gz) | 47 | 成功的独立重采样轨迹 |

## 异常与公开副本

- `hdmf-dev__hdmf-790` 的 4 条修复分支均被原有工作树重放一致性检查阻止，未修改检查，单列 `Replay blocked`，官方评分留空。全体 42 题的指标保留该题为分母，表示观测到的端到端成功；同时给出排除该题后的 41 题同题对比。
- `jelmer__dulwich-1073` 首跑因文件编辑工具读取 `/proc` 下管道而阻塞。两次运行超时且恢复输入不一致；经实验发起人确认停止重复恢复，标记为首跑工具异常、未评分，不进入失败题比较。最终是 399 份原生完成记录加 1 份经确认的异常结案记录，并非 400 题都有官方评分。
- 公开副本遮去了 URL 中的用户名/密码和 API 密钥形态字符串。本地原始记录没有被改写；受影响的公开补丁、轨迹不再与原始字节完全相同。官方评分对应**原始文件**，原始和发布版哈希均记录在清单中。不要把脱敏后的补丁直接当作原始评分输入。
- 原始 `replay_inventory.json`、官方 outcome 内的 patch hash 和 [validation.json](report/validation.json) 反映发布前的原始记录。发布副本使用 `tools/extract.py` 和发布清单校验；脱敏不改变成功/失败、配对关系或统计分母。

## 校验、查看和重算表图

在本目录执行（解压约需 2 GB 空间）：

```bash
# 标准库即可：校验归档和每个成员，并检查敏感字符串形态
python tools/extract.py --verify-only

# 全量解压到 extracted/；也可用 --case hdmf-dev__hdmf-790 只查看一题
python tools/extract.py

# 需要 matplotlib；不调用模型，不重跑测试
python tools/report.py extracted/run extracted/exports --output regenerated
```

解压工具只接受清单中的普通文件，拒绝绝对路径、路径穿越、链接、重复和额外成员。归档验证后，会把解压目录中的异常元数据路径转换为本机路径，并保留 `.original` 副本；发生脱敏时，相应文件校验字段使用发布版哈希。压缩归档保持不变。

发布前对原始记录检查了 708 份官方评分、801 份轨迹/补丁、257 条修复来源链接及 825 个独立调用 task id；四类 JSONL 的计数和 Recovered/Unrepaired 配对均通过核验。发布副本另做了逐成员校验和完整统计重算。

公开副本完整核验结果见 [publication_validation.json](publication_validation.json)。
