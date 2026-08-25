---
status: accepted
supersedes: ADR-0006 replay tail residual and ordered successor clauses
---

# Item-owned WAIT continuation and non-action platform profit

## Decision

真实平台 PnL 继续由 settlement/ledger 负责。逐项 DDQN economic credit 只接受有唯一 own-parcel action provenance 的 `LOCAL` 或 origin-side `RELEASE` attribution；`WAIT` 的 direct economic credit 为零。serving-side cross utility、drop-off operational utility 和未来无法唯一归属 own action 的经济量进入 `non_action_platform_profit`，不得写入 replay transition。

每条 item transition 显式保存 successor state、successor parcel identity 和物理 bootstrap steps。`WAIT(parcel_i)` 的非终止 successor 必须是同一 parcel 下一次真实决策状态；重复 WAIT 形成同 parcel continuation chain。physical batch 仍是 replay sampling 和 equal-loss weighting 单位，但不再定义所有 action 的 successor 因果关系。

训练期可使用按 nonempty-batch clock 衰减的 WAIT optimistic behavior prior。prior 只调整 `explore=True` 时的非随机 greedy action score；epsilon random branch、environment reward、replay、Double-DQN target、target network、evaluation greedy policy 和 FL 输入均不受影响。LOCAL reference 只来自平台自身已确认的 LOCAL direct attribution，并转换到 DDQN normalized-return units。

## Consequences

- serving profit 仍完整进入平台经济统计、model selection 和 cooperation audit，但不会污染某个 LOCAL/WAIT/RELEASE action value。
- WAIT 的长期价值由 same-parcel successor 的正常 Double-DQN bootstrap 学习，而不是伪造未来 LOCAL reward。
- 旧 tail-residual replay、ordered-WAIT successor 和旧 checkpoint lineage 不兼容，必须通过 schema/lineage fail-fast。

## Rejected alternatives

- 不把 serving profit 删除出平台目标，因为它仍是平台真实 PnL。
- 不把 `LOCAL - penalty` 写入 WAIT reward，因为这会改变 Bellman objective。
- 不用 batch shared reward、QMIX、VDN 或 centralized coordinator 解决本轮问题。
