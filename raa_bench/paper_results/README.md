# 论文逐条结果

在仓库根目录运行 `python3 raa_bench/scripts/reproduce_results.py` 可重算 README 的表格。

| 文件 | 记录内容 |
| --- | --- |
| `gcm.json` | GCM-Bench 主实验与三个消融面板的条件、样本 ID、有效回复和正确性标签 |
| `human.json` | 48 对输入的自动评分与四位评审员的匿名最终标签（`r1`–`r4`） |
| `fdb_v1.json` | 200 个 FDB v1 Case 在两个条件下的有效回复、质量分和首词时延 |
| `fdb_v1_inputs.json` | FDB v1 官方输入的 SHA-256、打断标注和用户语音边界 |

GCM-Bench 的区间按场景重采样，FDB v1 的区间按 Case 配对重采样。

人工评估的多数结论要求至少三人同票。配对成功率以两组都有多数结论的输入为分母。
