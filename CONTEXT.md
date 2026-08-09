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
在当前批次对某个释放包裹至少存在一辆精确可行 EV 的非原平台。
_Avoid_: Released platform

**Cross Assignment（跨平台分配）**:
将释放包裹从跨平台匹配池原子地转移给服务平台的结果。
_Avoid_: Release decision

**Federated Cross-Value（联邦跨平台价值）**:
基于动作前授权上下文估计的、释放包裹给原平台带来的归一化最终收益。
_Avoid_: Global observation, bidding policy

**Resource-Contention Component（资源竞争分量）**:
当前平台的精确可行 parcel--EV 二分图中包含待决策包裹的连通分量；六维 DDQN 状态中的平均紧迫度和资源压力只在该分量内计算，并随 batch 内顺序动作更新。
_Avoid_: Whole-batch aggregate, cross-platform fleet

**Station（站点）**:
所有平台采用同一组静态位置定义、但动态队列和占用状态由各平台分别持有的物流位置。
_Avoid_: Shared station inventory
