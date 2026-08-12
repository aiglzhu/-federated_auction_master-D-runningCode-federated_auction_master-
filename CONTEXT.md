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
将释放包裹从跨平台匹配池原子地转移给服务平台并冻结合作合同事实的结果；它本身不确认经济利润。
_Avoid_: Release decision

**Public Lot Descriptor（公开包裹描述符）**:
跨平台 eligibility 所需的最小公开包裹信息：fare、不可反推的 lot token、模糊 region、batch 与 version。它不包含节点、准确位置、距离、路线、插入方案、车辆状态、真实成本或私有可行性证据。
_Avoid_: Public route evidence, public cost record

**Fare（订单收入）**:
客户订单产生的合同收入；它是公开模糊 offer 和冻结经济合同的收入基数。
_Avoid_: Cooperation fee, operating profit

**Cooperation-Fee Offer（合作费 offer）**:
筛选竞价者愿意在获得 CROSS 服务权后向原平台支付的最高合作费；其数值仅由 fare、静态服务质量和全局 ratio 决定。
_Avoid_: Cost-derived offer, route-cost bid

**Clearing Cooperation Fee（清算合作费）**:
获胜服务平台最终向原平台支付的合作费；它由冻结的 cooperation-fee offers 和原平台 reserve 决定。
_Avoid_: Self-paying fee, legacy settlement amount

**Modeled Execution Cost（参数化执行成本）**:
按冻结的 fare-ratio 会计模型计算的成本，用于经济合同和利润报告；它不是准确路线成本或真实全生命周期运营成本。
_Avoid_: True route cost, incremental insertion cost

**Cross Economic Terms（跨平台经济合同）**:
在 CROSS assignment 时冻结的 fare、modeled execution cost、winning offer、clearing cooperation fee、双方 margin、参与方与合同版本。
_Avoid_: Repriced settlement, dynamic payment

**Economic Profit（经济利润）**:
由实际服务完成恰好一次确认的唯一货币账本增量；WAIT、expiry、terminal-unserved、冲突和 assignment 本身不产生经济利润。
_Avoid_: Action reward, diagnostic score

**Decision Outcome Score（决策结果诊断分）**:
描述 WAIT、冲突、边界或其他非货币决策结果的诊断量，不是经济利润或 Q-value。
_Avoid_: Profit, reward target

**Static Service Quality（静态服务质量）**:
在主机制中 federation-wide 固定且公开的服务质量标量，用于模糊 offer；它不是由历史完成记录动态更新的信誉。
_Avoid_: Dynamic quality ledger, learned reputation

**Federated Cross-Value（联邦跨平台价值）**:
基于动作前授权上下文估计的、释放包裹给原平台带来的归一化最终收益。
_Avoid_: Global observation, bidding policy

**Resource-Contention Component（资源竞争分量）**:
当前平台的精确可行 parcel--EV 二分图中包含待决策包裹的连通分量；六维 DDQN 状态中的平均紧迫度和资源压力只在该分量内计算，并随 batch 内顺序动作更新。
_Avoid_: Whole-batch aggregate, cross-platform fleet

**Station（站点）**:
所有平台采用同一组静态位置定义、但动态队列和占用状态由各平台分别持有的物流位置。
_Avoid_: Shared station inventory
