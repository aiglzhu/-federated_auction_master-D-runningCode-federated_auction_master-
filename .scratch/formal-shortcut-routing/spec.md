# Formal 环境共享路线 Shortcut

Status: resolved

formal_cd 与 formal_cainiao 保持现有日期、时间窗、包裹数、EV 数和算法组不变。
环境私有规划内核在精确插入前统一执行几何、载荷和 deadline Shortcut，正式默认每个平台每包裹保留 64 辆 EV；仅当首轮没有精确可行项时确定性扩展到 128 辆。候选集合内及最终提交继续使用精确道路距离和完整路线可行性验证。

Shortcut 必须由所有本地算法、FLTA、本地 matcher 与跨平台私有 feasibility 共用，不得由某个算法单独实现。成都和上海正式地图均按无向图语义复用以 pickup 为源的精确距离树。四个平台的私有规划可并行计算，但结果按 canonical platform 顺序合并。

## 验收

- formal 数据规模、地图中心缩减、时间窗和实验组不变。
- 正式默认使用 `balanced-shortcut-v1`，K=64，rescue K=128；保留显式 exact 审计模式。
- 精确可行性与 route-version 提交检查仍是最终权威。
- manifest 记录 Shortcut 模式和参数，旧 exact 输出不被当成相同实验身份复用。
- 重点测试覆盖稳定 shortlist、route-prefix 容量、rescue、formal runtime 接线和无向距离复用。
- README 与 ADR 同步。
