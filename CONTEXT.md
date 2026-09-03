# Federated Auction Logistics

本项目研究多个众包物流平台在不共享完整运营状态的前提下，通过联邦学习与跨平台拍卖改善包裹供需不平衡。

## Language

**Platform（平台）**:
拥有独立包裹、EV、路线、运营状态和学习状态的物流参与方。
_Avoid_: Worker, client

**Federation（平台联盟）**:
参加联邦学习与跨平台包裹分配的全部平台集合。
_Avoid_: Global platform

**Batch（批次）**:
由统一逻辑时钟界定的任务决策时间窗；所有平台在批次结束时同步进入跨平台阶段。
_Avoid_: Thread step, wall-clock interval

**Local Assignment（本地分配）**:
由包裹所属平台将包裹分配给本平台 EV 的决策。
_Avoid_: Private auction

**Deferred Parcel（延期包裹）**:
仍由原平台持有、并在后续批次继续参与本地三动作决策的包裹。
_Avoid_: Released parcel

**Released Parcel（释放包裹）**:
已不可逆地离开原平台决策集合、进入跨平台匹配池等待完成或过期的包裹。
_Avoid_: Deferred parcel, public copy

**Cross Pool（跨平台匹配池）**:
跨批次保存所有尚未完成或过期的释放包裹，并在每个批次结束时组织候选筛选与拍卖的集合。
_Avoid_: Origin waiting queue

**Origin Platform（原平台）**:
最初拥有并释放某个包裹的平台。
_Avoid_: Winning platform

**Serving Platform（服务平台）**:
通过跨平台拍卖获得包裹并负责派遣本平台 EV 完成服务的平台。
_Avoid_: Origin platform

**Candidate Platform（候选平台）**:
对某个释放包裹已在本地完成私有精确可行性验证的非原平台；只向跨平台阶段返回可行/不可行与不透明 commit evidence。
_Avoid_: Screened bidder, released platform

**Screened Bidder（筛选竞价者）**:
在公开批次描述符下通过独立 eligibility 筛选、但尚未证明私有路线可行的非原平台。
_Avoid_: Candidate platform, verified candidate

**Cross Assignment（跨平台分配）**:
将释放包裹从跨平台匹配池原子地转移给服务平台并冻结合作合同事实的结果；它本身即确认净经济利润。
_Avoid_: Release decision

**Public Lot Descriptor（公开包裹描述符）**:
跨平台 eligibility 所需的最小公开包裹信息：fare、不可反推的 lot token、模糊 region、batch 与 version。它不包含节点、准确位置、距离、路线、插入方案、车辆状态、真实成本或私有可行性证据。
_Avoid_: Public route evidence, public cost record

**Fare（订单收入）**:
客户订单产生的合同收入；它是公开模糊 offer 和冻结经济合同的收入基数。
_Avoid_: Cooperation fee, operating profit

**Bid（报价）**:
候选平台对某个公开包裹给出的反向 Vickrey 报价，只用于排序（最低报价中标）；`bid = f_b + (1 - q_P)·μ·f_τ`，`q_P` 越高报价越低、越容易中标。
_Avoid_: Asking price, cooperation-fee offer

**Payment（支付 p）**:
原平台支付给中标服务平台的金额；反向 Vickrey 下为次低报价，单候选时等于中标者自身报价。
_Avoid_: Clearing cooperation fee, self-payment amount

**Sharing Rate（分成比例 μ）**:
原平台在报价中分配的收入分成比例，主模式 `μ = 0.3`。
_Avoid_: Revenue-sharing ratio, offer base ratio

**Travel Cost（行驶成本 ϑ·Δd）**:
单位里程能耗成本 `ϑ` 乘以插入包裹造成的额外绕行距离 `Δd`；LOCAL 与 serving 收益都直接内嵌该成本。
_Avoid_: Modeled execution cost, fare-ratio cost

**Cross Economic Terms（跨平台经济合同）**:
在 CROSS assignment 时冻结的 fare、winning bid、payment p、travel cost、双方净收益、参与方与合同版本。
_Avoid_: Repriced settlement, dynamic payment

**Economic Profit（经济利润）**:
在匹配（assignment）成功时恰好一次结算的净货币收益；LOCAL=`f_τ−ϑ·Δd`、origin=`f_τ−p`、serving=`p−ϑ·Δd`。WAIT、expiry、terminal-unserved、冲突为 0。
_Avoid_: Action reward, diagnostic score

**Origin Economic Profit（原平台经济利润）**:
原平台可唯一归因到自身包裹决策的经济利润：LOCAL 净收益 `f−c` 与 origin cross 净收益 `f−p`；是 RL 学习目标的等价对齐指标（= Σfare + 机会损失回报）。
_Avoid_: Full platform PnL, action reward

**Potential Service Quality（潜在服务质量 ξ_P）**:
由包裹所在区域的可用 EV 与总可用 EV 的比例构造的区域级质量；用于报价折扣，不暴露精确位置。
_Avoid_: Static service quality, exact-location quality

**Historical Service Quality（历史服务质量 ξ̄_P）**:
由平台自身实时完成表现更新的服务质量；用于报价折扣，质量越高报价越低。
_Avoid_: Static service quality, dynamic quality ledger

**Federated Cross-Value（联邦跨平台价值）**:
基于动作前授权上下文估计的、释放包裹给原平台带来的归一化最终收益。
_Avoid_: Global observation, bidding policy

**Private LOCAL Marginal Net Utility（私有本地边际净收益）**:
当前平台在批次内顺序状态下，以最佳精确可行插入承接包裹所得到的净收益；它只属于原平台私有策略状态，不得进入公开描述符、报价、拍卖或联邦特征。
_Avoid_: Public route value, cross bid input

**RL Opportunity Loss（RL 机会损失）**:
origin-side 决策的 learning credit：LOCAL committed=`−c`（冻结执行成本）、WAIT=`0`、RELEASE 成交=`−p`（冻结 payment）、过期/终局未服务=`−f`（包裹自身 fare）；serving/drop-off 收入永不进入。
_Avoid_: Absolute net profit, shaping penalty

**Non-action Platform Profit（非动作平台利润）**:
平台真实经济利润中没有唯一对应某个原平台包裹动作的部分，例如服务其他平台包裹或 drop-off operational utility；它进入平台 PnL 和 reconciliation，但不进入任何 origin DDQN reward。
_Avoid_: Tail residual credit, dropped platform profit

**Batch-Shared Successor（批次共享后继）**:
一个 physical decision batch 内所有 parcel action 共用的下一状态：当前平台下一个非空决策批次的首个真实 encoded state；episode 结束为 terminal（None）。
_Avoid_: Per-item successor, ordered chain bootstrap

**Batch-Shared Target（批次共享目标）**:
每个 physical batch 只计算一次的 Double-DQN target `R + (1−done)·Q−(s′, argmax Q(s′))`（gamma=1），并复制给 batch 内全部 parcel action；batch 内 loss 先求 mean，sampled batches 再等权 mean。
_Avoid_: Per-parcel target, item-order discount, bootstrap steps

**Training Performance Profile（训练性能剖面）**:
 仅在显式开启 profiling 时收集的低开销计数与聚合耗时，包括决策批次、状态编码、路线规划、action selection、Q argmax、CPU 转换、replay 完成和 trainer step；默认关闭且不得改变训练语义。
_Avoid_: Per-sample logging, wall-clock-driven learning behavior

**Resource-Contention Component（资源竞争分量）**:
当前平台的精确可行 parcel--EV 二分图中包含待决策包裹的连通分量；七维 DDQN 状态中的平均紧迫度、资源压力和私有本地边际净收益随 batch 内顺序动作更新。
_Avoid_: Whole-batch aggregate, cross-platform fleet

**Shortcut Candidate Set（捷径候选集）**:
在固定 physical Batch frame 和当前平台私有 `PlatformPlanningSnapshot` 中，通过服务范围空间索引、车辆状态与重复包裹、route-prefix capacity、直线距离 deadline lower bound 粗筛后形成的 EV 候选集合；formal balanced mode 每个平台每个包裹 first K=64，首轮精确插入无可行项时确定性扩到 rescue K=128。候选内仍做精确路网、完整路线投影和 route version/evidence 校验，不向公开 `Public Lot Descriptor` 暴露。
_Avoid_: approximate route evidence, public candidate list

**Station（站点）**:
所有平台采用同一组静态位置定义、但动态队列和占用状态由各平台分别持有的物流位置。
_Avoid_: Shared station inventory
