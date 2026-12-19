# 外部题单 external4000_v1

冻结的是抽样结果。400 道原题沿用原双补丁验收记录，新增 3,600 道题仅检查来源和元数据，没有本地重跑测试、采集轨迹或微调。

## 文件

- tasks.csv 汇总 4,000 道题。每题的唯一键是 GitHub 数字仓库 ID 和 PR 号，sequence 为本版序号。
- swe_rebench_v21_3000.jsonl 的前 400 条保持原顺序，之后 2,600 条为新增。validation 区分旧验收与新增元数据检查。按 revision 和 instance_id 从原始数据集取任务。
- swe_gym_1000.jsonl 为独立的 Python 题单。source_index 是指定版本 train 分片内从零开始的行号。SWE-Gym 源表不提供相同格式的镜像摘要，汇总表中的该列留空。
- language_counts.csv 汇总各语种题量。reserves.csv.gz 按来源和语言排列候补，候补不计入正式题量。后续若需替换，应另建版本并保留本版。
- sources.json 记录数据版本和分片哈希。exclusions.json 记录三个评测集、仓库 ID 和旧名。gym_repositories.json 记录 GitHub 身份。certificate.json 与 SHA256SUMS 用于复核。

## 抽样规则

SWE-rebench 复用 Table 16 对共同语言的配额算法和固定排序，不再选入前次验收淘汰的 391 题。数据源没有 Ruby，两个 C++ 候选上次均已淘汰，1 个名额转给 Python。C 语言在这次抽取后还剩 1 道同语言候补。
SWE-Gym 排除原 400 题已覆盖的 3 个仓库，新增 SWE-rebench 任务避开 SWE-Gym 的仓库。两组各自排除 Verified、Multilingual、Pro v1 的仓库及已知旧名，并按 GitHub 仓库 ID 交叉检查。SWE-Gym 在余下候选中按固定哈希顺序选取前 1,000 题。

保留的旧题已经过开发实验，报告新题上的表现时可用 cohort 字段单独区分。