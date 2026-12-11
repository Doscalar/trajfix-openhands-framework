ReBench400 实验结果与统计口径
已结案：400/400；原生完成记录 399；用户确认的未评分首跑异常 1；提交：72ac3103152f5b159ced184d50a4f4e1a3657695
请求模型：deepseek-flash；服务返回模型名：ali/deepseek-v4.1-flash-1017, deepseek/deepseek-flash
协议：每题首跑 1 次；可评分的首跑失败题有 4 条独立修复分支，每条最多 2 轮；另做 4 次独立从头重采样。
首跑通过 S=306；进入比较 F=42；未提交或尚无初始判定=52。
其中首跑工具异常 1 题，保留原协议并按用户决定停止重复恢复；不进入修复/重采样分母。
按题至少一次成功：修复 22/42 (52.4%)；重采样 18/42 (42.9%)。
按独立分支/尝试成功：修复 52/168 (31.0%)；重采样 47/168 (28.0%)。
待定对比案例：0；重放环境异常：1 题、4 条分支。
环境异常按用户确认的原协议单列，官方结果和测试计数留空，不作为模型测试失败。
全体 F 的通过率表示实际观测到的端到端成功率；同时提供排除重放异常题后的同题对比。
排除重放异常后的同题分母 F'=41：修复 22/41 (53.7%)；重采样 17/41 (41.5%)。
基础设施中断记录：9 次，原始回包已归档；未完成逻辑尝试的重试单独列入 interrupted_attempts.csv。
模型调用数、token 数和请求耗时只统计留存回执，不包含没有留存回执的 SDK 重试。
cases.csv：400 题逐题结果；attempts.csv：各逻辑尝试及修复轮次；summary.csv：总体与分语言统计。
comparison.csv：同题对照分类；environment_errors.csv：环境异常明细；interrupted_attempts.csv：中断记录及已记录用量。
success_rates.png：总体/可比较同题通过率；comparison.png：同题结果分布；resampling_curve.png：累计重采样成功率；by_language.png：分语言比较。
四类 JSONL 条数：Solved=306; Recovered=52; Unrepaired=52; Resampled=47
Recovered 和 Unrepaired 已按题号与配对轨迹 ID 核对。已完成尝试的轨迹、补丁和官方日志位于 cases；未评分中断只保留实际产生的记录，不伪造完整轨迹或测试结果。
原始记录：extracted/run
JSONL 快照：extracted/exports
复现表图：python tools/report.py extracted/run extracted/exports
本报告不包含微调结果。
