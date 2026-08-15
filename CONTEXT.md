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

**Decision Outcome Score（决策结果诊断分）**:
描述 WAIT、冲突、边界或其他非货币决策结果的诊断量，不是经济利润或 Q-value。
_Avoid_: Profit, reward target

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

**Item Economic Reward（逐项经济收益）**:
可由某个原平台包裹动作直接、唯一证明来源的经济利润；LOCAL 净收益归对应 LOCAL，origin cross 净收益归触发交易的 RELEASE。
_Avoid_: Shared batch reward, decision outcome score

**Non-action Platform Profit（非动作平台利润）**:
平台真实经济利润中没有唯一对应某个原平台包裹动作的部分，例如服务其他平台包裹或 drop-off operational utility；它进入平台 PnL 和 reconciliation，但不进入任何 own-parcel replay transition。
_Avoid_: Tail residual credit, dropped platform profit

**Item-owned Successor（逐项归属后继）**:
每条 DDQN item transition 自己持有的下一决策状态及 successor identity；WAIT 的非终止后继必须是同一 parcel 的下一次真实决策状态，不能由物理批次顺序推断。
_Avoid_: Shared batch successor, ordered WAIT successor

**Ordered Platform Return（平台有序回传）**:
 同一物理决策批次内，LOCAL/RELEASE 的非终止 successor 必须指向 transition 序列中的下一项；跨批次尾项必须显式指向下一非空批次的首个真实行为状态。WAIT 使用 Item-owned Successor 的 same-parcel continuation 规则。
_Avoid_: Implicit batch-neighbor bootstrap, synthetic bootstrap state

**Training Performance Profile（训练性能剖面）**:
 仅在显式开启 profiling 时收集的低开销计数与聚合耗时，包括决策批次、状态编码、路线规划、action selection、Q argmax、CPU 转换、replay 完成和 trainer step；默认关闭且不得改变训练语义。
_Avoid_: Per-sample logging, wall-clock-driven learning behavior

**WAIT Optimistic Prior（WAIT 乐观先验）**:
仅在训练期、WAIT 合法且先验权重大于零时用于行为选择的临时 optimistic anchor；不改变环境 reward、replay reward、Double-DQN target、网络输出或 evaluation policy，并按 nonempty batch clock 衰减到零。
_Avoid_: Synthetic WAIT reward, evaluation bonus

**Resource-Contention Component（资源竞争分量）**:
当前平台的精确可行 parcel--EV 二分图中包含待决策包裹的连通分量；七维 DDQN 状态中的平均紧迫度、资源压力和私有本地边际净收益随 batch 内顺序动作更新。
_Avoid_: Whole-batch aggregate, cross-platform fleet

**Station（站点）**:
所有平台采用同一组静态位置定义、但动态队列和占用状态由各平台分别持有的物流位置。
_Avoid_: Shared station inventory
