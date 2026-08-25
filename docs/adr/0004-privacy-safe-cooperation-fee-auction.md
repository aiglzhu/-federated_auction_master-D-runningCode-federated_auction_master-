---
status: accepted
supersedes: ADR-0003
---

# 隐私安全的合作费拍卖与完成时经济确认

核心机制采用前向合作费拍卖：服务平台获得 fare 并向原平台支付 `clearing_cooperation_fee`；`cooperation_fee_offer = fare * (offer_base_ratio + offer_quality_weight_ratio * static_service_quality)`，只由 fare、federation-wide 静态服务质量和全局 ratio 构造，主机制固定 `static_service_quality = 0.5`，按高 offer 获胜，单候选按 origin reserve 清算、多候选按 runner-up 与 reserve 的较大值清算。`Modeled Execution Cost = kappa * fare`；配置端点与清算公式保证每个 committed CROSS contract 的 origin utility 为 fee、serving utility 为 `fare - fee - modeled cost`，且两者均达到严格正的参数化 margin；该保证不使用、也不声称等同于准确路线成本或真实全生命周期运营净利润。

公开阶段只使用最小 `Public Lot Descriptor` 和冻结 offer；`Screened Bidder` 必须先在本地完成容量、deadline、路线的精确私有 feasibility，才成为 `Candidate Platform`。准确路线只产生不透明的 feasible/commit evidence 与 route-version 原子校验，不能进入 offer、清算或经济合同；没有候选或 commit stale 时本 batch no-trade，包裹留在 `CROSS_POOL`，不重报价、re-clear、补贴或按真实成本调整。

`Cross Assignment` 只冻结 `Cross Economic Terms`，LOCAL/CROSS 都在实际 `COLLECTED` 时通过唯一 `EconomicProfitDelta` 恰好一次确认经济利润；WAIT、expiry、terminal-unserved、冲突和 assignment 为零经济利润，只保留诊断。论文主学习模式使用 batch-level team return、`gamma=1.0` 的 terminal 截断与每平台每个 nonempty physical decision batch 最多一次的 epsilon 时钟；正式路线 profile 保持 exact，任何 approximate profile 使用独立 fingerprint。smoke 仅验证合同、生命周期和学习闭环，不作为收敛、真实盈利、truthfulness 或严格激励相容的证据。
