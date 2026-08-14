---
status: accepted
partially-supersedes: ADR-0005 state and learning
---

# 私有本地边际净收益与逐项信用归因

保留 ADR-0005 的反向 Vickrey、匹配即入账、净收益和隐私合同，但以七维状态和有序逐项转移取代六维状态与 batch-shared return。原因是原状态只能表达 LOCAL 是否可行，不能区分不同精确插入成本；同时将一个平台批次的总利润广播给全部动作会混淆 LOCAL、WAIT 与 RELEASE 的经济贡献。

## 状态

主策略状态为 7 维：原有 5 个本地特征、1 个私有本地边际净收益特征和 1 个联邦 cross-value `z`。新增特征定义为当前 sequential shadow 中实际会选择的最佳精确可行插入净收益 `f_tau - theta * delta_d`，除以 `fare_normalization_scale` 后截断到 `[-1, 1]`；该尺度必须覆盖配置中的最大单票 fare，不得将所有可行 LOCAL 饱和为 `1`。LOCAL 不可行时编码为 `0`，动作 mask 始终是可行性的唯一权威。

该特征只读取 sequential shadow 已枚举的 insertion evidence。状态编码不得新增最短路径查询、第二套 planner 或重复插入枚举；LOCAL 后为剩余包裹刷新 shadow evidence 属于既有顺序决策语义。该值不得进入公开描述符、bid、auction、联邦输入或公开审计产物。

## 有序逐项转移

物理 batch 仍是 epsilon 时钟、replay 采样和等权 loss 聚合的单位，包裹决策顺序及 shadow route 更新保持不变。batch 内每个 item 分别保存自己的 `(state, action, reward, next_state, episode_done)`：非尾项后继是应用当前动作后出现的下一个实际 item state；尾项后继是下一非空物理 batch 的首状态；只有 episode 不再存在后继策略状态时才 terminal。

LOCAL 净收益归对应 LOCAL item，origin cross 净收益归触发成交的 RELEASE item，WAIT 或未成交 RELEASE 的直接经济收益为零。物理屏障上没有原平台 item provenance 的 serving cross、drop-off 或其他经济收益形成 `tail_residual`，恰好一次加入批尾 interval；不得再次平均或广播给 batch 内所有 item。`gamma=1` 使前序动作通过 suffix return 感知后续收益及保留容量带来的 serving 机会。

每个平台必须逐 episode 满足：

```text
economic_profit
  = predecision_uncontrolled_profit
  + sum(item_economic_reward)
  + sum(tail_residual)
```

旧 checkpoint 与 shared-return replay 不兼容，必须通过 schema/config lineage fail-fast；主路径不保留双模式开关。

## Rejected alternatives

- 不以新增特征替换 normalized fare：fare 与 LOCAL 净收益分别支撑 RELEASE 和 LOCAL 价值判断。
- 不将 serving 收益从学习目标删除：平台策略对剩余容量有间接控制，完整平台净利润仍是目标。
- 不恢复 Candidate BID/SKIP learner，也不引入反事实环境重放：两者会改变机制或显著增加路线与拍卖计算。
