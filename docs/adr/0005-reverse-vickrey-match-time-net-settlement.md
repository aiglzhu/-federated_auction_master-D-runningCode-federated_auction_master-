---
status: accepted
supersedes: ADR-0004
---

# 反向 Vickrey 竞价 + 匹配即入账的净收益结算

以 `paper/MinerU_markdown_Main_(1)_2086267783102898176.md` 为机制权威，替换 ADR-0004 的“前向合作费 + 完成时结算”。学习目标是每个平台最大化其净经济收益（`economic_profit`）。

## 竞价（反向 Vickrey，bid 仅用于排序）

- 候选平台 `P` 对公开包裹 `τ` 的报价为 `bid(P,τ) = f_b + (1 − q_P)·μ·f_τ`，其中 `q_P = α_P·ξ_P + β_P·ξ̄_P ∈ [0,1]`。
- `μ = 0.3` 是 sharing rate；`f_b` 是基础支付；`α_P + β_P ≤ 1`。
- `ξ_P`（潜在服务质量）由包裹所在区域的可用 EV 与总可用 EV 的比例构造，区域级、不暴露精确位置；`ξ̄_P`（历史服务质量）按平台自身实时完成表现更新。
- 报价随质量升高而下降：`q_P` 越大 `bid` 越低，越容易中标。这是对论文 Eq. 2 渲染（`f_b + q_P·μ·f_τ`）的符号修正，以实现“高服务质量更易中标”。
- 最低 `bid` 中标；支付 `p` = 次低 `bid`（单候选时 `p = bid`）。
- 参与门槛：候选在包裹区域存在可行插入，且该插入绕行成本 `ϑ·Δd ≤ f_b`，才参与竞价；不对所有包裹空投报价。

## 结算（匹配即入账，净收益）

严格私有 feasibility 保证匹配成功即一定完成，因此在 assignment 点恰好一次结算，不必等到 `COLLECTED`：

```text
LOCAL（原平台自己 EV 承接）:  local reward    = f_τ − ϑ·Δd(τ, v_local)
CROSS origin（release 方）:   origin reward   = f_τ − p
CROSS serving（winner 承接方）: serving reward = p − ϑ·Δd(τ, v_winner)
```

- `ϑ` 为单位里程能耗成本，`Δd` 为插入造成的额外绕行距离。LOCAL 与 serving 都内嵌 `ϑ·Δd`，reward 本身是净收益，不再“记录里程、末尾再扣”。
- 一笔跨平台交易合计 welfare = `(f_τ − p) + (p − ϑ·Δd) = f_τ − ϑ·Δd`，与 LOCAL 相同，跨平台只做再分配、不改变单票总福利。
- 承接正利润由 `p ≥ f_b ≥ ϑ·Δd` 保证；单候选时 `p = bid`，不存在“单候选利润为 0”的问题。
- WAIT、到期未服务、冲突的 economic profit 为 0，仅保留诊断。

## 状态与学习

> 本节关于六维状态与 batch-shared return 的决定由 ADR-0006 取代；本 ADR 的反向 Vickrey、匹配即入账、净收益和隐私合同继续有效。

- DDQN 状态为论文 Eq. 7 的 6 维：5 本地（时间、归一化 fare、紧迫度、分量平均紧迫度、供需压力比）+ 1 联邦 cross-value `z`。
- 移除 `OwnReleaseHistoryLedger` / `release_history`（论文状态不含），移除 `CandidateDDQN`（bid 不学习）。
- 模型选择与报告以净收益 `economic_profit_mean` 为唯一主指标；诊断分改名 `decision_outcome_score`，不作为 RL return。
- 主模式 `gamma=1.0` 有限时域，epsilon 时钟按每个 nonempty physical decision batch 推进一次。

## 与旧机制的差异（迁移边界）

本 ADR 取代 `cooperation-fee-v1`（`offer_base_ratio` / `offer_quality_weight_ratio` / 静态 `q=0.5` / `clearing_cooperation_fee` / `Modeled Execution Cost`）。旧 checkpoint 不得在新机制下加载；需 bump economics contract version 与 checkpoint schema lineage。
