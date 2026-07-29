# 2026-07-29 代码审查报告

## 1. 审查范围与结论

本报告审查提交 `6e4e30f855256235013046e3b41eb65ddaadf056` 的当前生产路径，重点覆盖：

- 仿真物流环境的构建、推进、复用、参数化和阶段输出；
- DDQN 的状态、动作、奖励、跨平台拍卖、联邦学习和双边收益；
- 多平台在统一全局时钟下独立训练，以及联邦知识对本地策略的补充；
- 路由、缓存、容器、重复计算、CPU/GPU 使用和实验吞吐；
- 现有测试、真实成都 smoke 数据、benchmark 和已有实验产物。

`legacy/` 只用于确认迁移边界，不作为生产实现评价对象。论文
`paper/Main (4).pdf` 只作为公式和设计背景参考；当论文、项目旧计划和当前实验目标冲突时，以本次明确的实验目标为准。本次没有修改任何生产代码。

总体结论如下。

| 审查项 | 结论 | 核心判断 |
|---|---|---|
| 仿真推进与严谨性 | 基本满足 | 单一世界、单一时钟、完整 action barrier、影子状态结算、原子发布和隐私边界都很清楚，测试覆盖也强。 |
| 环境复用与参数化 | 部分满足 | 环境内核通过 Protocol/依赖注入可复用，但生产装配器仍固定成都七列订单、预计算 Region/Station 和统一随机车队；部分配置只是“声明了但没有实现”。 |
| 各阶段终端信息 | 不满足 | 组件刻意静默，非 TTY 运行期间没有阶段输出，入口只打印最终 JSON；不能满足“每个阶段均有终端信息”。 |
| DDQN 状态/动作/奖励 | 部分满足 | 三动作闭环、Double-DQN、replay、target network 均完整，但独立 parcel 动作存在资源耦合和信用分配问题，`WAIT=0` 与折扣会产生拖延负惩罚的激励。 |
| 累计合作提高胜率 | 不满足且当前方向相反 | 当前历史指标是滑窗完成率，不是累计任务数，并且质量越高会使 reverse auction 的 bid 越高、胜率越低；每个 episode 还会清空该历史。 |
| 原平台/合作平台收益拆分 | 账本满足，训练目标不满足 | settlement 已分别计算 origin/serving utility，但训练 reward、TensorBoard 和最终 summary 排除了 serving utility，且合作平台没有可学习的参与动作。 |
| 多平台独立训练 | 基本满足 | 每个平台拥有独立 online/target/optimizer/replay/RNG；所有平台基于同一冻结 frame 决策，一个 joint step 只推进一次全局时钟。 |
| FL 作为全局知识补充 | 结构满足、信息量不足 | FL 是隐私安全的知识表示而非其他平台实时状态，这一边界合理；但当前授权输入过粗，同一 frame 中同价 parcel 通常得到相同 embedding。 |
| 性能优化 | 部分有效 | CSR、KD-tree、反图多源最短路和 source-tree LRU 有效；精确路线仍被多层重复投影/验证，生产规模基准缺失，逐 parcel GPU 推理目前明显低效。 |
| 论文实验就绪度 | 尚未达到 | 仓库内只有 2 episode、CPU、smoke 级产物，没有 held-out 数据、学习曲线、多 seed 置信区间或关键消融，不能据此修改论文结论。 |

最需要先处理的不是局部代码风格，而是四个实验语义问题：

1. 明确定义“平台 local 收益”并让 serving 合作收益真正进入可控的 RL 目标；
2. 重做累计合作/服务质量到胜率的映射，修正当前相反的单调方向；
3. 建立 train/validation/test 数据与车队划分，避免在同一任务实例上评估；
4. 冻结可验证的 MDP、收益账本和实验指标后，再进行状态、奖励和性能调参。

---

## 2. 分级问题清单

### [P1] 1. RL 的 local 收益目标排除了合作平台 serving 收益

**证据**

- settlement 将 serving 收益写入合作平台账本：
  `env/utils/SettlementUtils.py:848-860`。
- `decision_attributable_ledger_total()` 明确排除了
  `serving_cross_utility_amount`，把它放入 non-decision ledger：
  `utility.py:359-383`。
- Trainer 的 episode reward 只累计自己 pickup 的 decision outcome 和 boundary penalty，
  没有累计 `PlatformStepResult.ledger_delta.serving_cross_utility_amount`：
  `training/Trainer.py:1545-1563`。
- greedy summary 也采用同一不完整口径：
  `training/Experiment.py:878-897`。
- 当前 DDQN 只控制自己 pickup 的 `LOCAL/WAIT/RELEASE`；其他平台释放任务后，candidate
  platform 自动生成 intent，没有 `BID/SKIP` 或资源报价动作
  （`flta/Privacy.py:1461-1565`；`docs/0726_update.md:59-61`）。

当前数据流是：

```mermaid
flowchart LR
    A["Origin DDQN: LOCAL / WAIT / RELEASE"] --> B["RELEASE 进入跨平台拍卖"]
    B --> C["候选平台自动提交 intent"]
    C --> D["Auction + settlement"]
    D --> E["Origin utility 进入 DDQN reward/summary"]
    D --> F["Serving utility 只进入 ledger/receipt"]
    F -. "未进入 RL 目标" .-> G["合作平台 DDQN"]
```

**影响**

当前标为 `platform_reward_totals`、TensorBoard reward 和 DDQN 优化目标的值，不是平台完整
local profit。平台即使通过服务其他平台任务获得大量收益，训练统计也看不到；同时 DDQN
没有动作可以主动权衡“接外部任务的收入”与“占用本地 EV 的机会成本”。这直接不满足本次
“local 收益包括参与跨平台合作收益”的要求。

**修改目标**

先冻结两个不同概念，禁止继续共用一个 `reward_total` 名称：

1. `platform_profit_total`：完整账本总额，至少包含 local、origin-cross、
   serving-cross、operational utility 和所有 penalty，用于论文主指标和最终 summary；
2. `action_attributable_reward`：可归因到具体 RL 动作的训练信号。

若要求 agent 主动最大化 serving 收益，推荐增加 candidate-side 的可学习
`BID/SKIP`（或等价的资源参与）决策，并把 serving profit、实际增量路线成本和机会成本
归因给该决策。仅把 serving 收益平均摊到所有 origin parcel transition 虽然实现简单，
但因果信用很弱，不应作为首选。

**验收标准**

- 每个 step 满足
  `platform_profit_total == platform_ledger_total(ledger_delta)`；
- origin 和 serving receipt 能分别追溯到收益分量，二者不重复计数；
- 合作平台接受/拒绝外部任务是可控动作，或文档明确承认它是不可控外生收入；
- TensorBoard、JSONL、manifest 同时输出收益分解和完整总收益；
- 构造“只获得 serving 收益”的测试场景时，该平台的完整收益和训练目标均按设计变化。

### [P1] 2. “累计合作越多，胜率越高”尚未实现，当前确定性方向相反

**证据**

`ServingQualityLedger` 当前保存最近 `window_size` 个 cross award，并计算：

```text
completed awards / awards
```

它是滑窗完成率，不是累计分享/合作任务数；`1/1` 与 `100/100` 得分相同
（`flta/Auction.py:190-318`）。`Environment.reset()` 每个 episode 又将其重置
（`env/Environment.py:1060-1068`）。

当前 bid 公式为：

```text
bid = basic + (potential_component + beta * historical_quality)
              * sharing_ratio * fare
```

见 `utility.py:92-116`。Auction 按 bid 升序排序并选择最低者
（`flta/Auction.py:55-80`）。因此在其他量固定且无 DP noise 时，历史质量或潜在服务质量
越高，bid 越高，胜率反而越低。

本次数值诊断使用默认 `basic=2`、`ratio=0.7`、`fare=10`、
`potential=0.25`、`beta=0.5`：

| historical quality | bid |
|---:|---:|
| 0.0 | 3.75 |
| 0.5 | 5.50 |
| 1.0 | 7.25 |

由于最低 bid 获胜，该表与目标现象严格相反。联邦 sample count 只影响模型聚合权重，
并不进入 auction winner 计算；不能用“FL 样本更多”解释为“胜率更高”。

**影响**

论文实验如果直接画“历史贡献/质量—胜率”曲线，会得到错误方向或被 DP noise 掩盖。
而且当前计数语义混合了“为别人完成任务”“自己向联盟释放任务”和“服务完成率”，无法回答
究竟是哪一种合作贡献带来激励。

**修改目标**

先定义三个不可混用的 ledger：

- `shared_out_count`：平台作为 origin 向联盟有效释放的任务数；
- `served_for_others_count`：平台为其他 origin 成功完成的跨平台任务数；
- `service_reliability`：完成 cross award 的质量/完成率。

本次目标中的“累计分享任务”必须明确选择前两者之一。若意图是奖励实际合作贡献，建议以
`served_for_others_count` 为主，同时单独报告 `shared_out_count`，并用饱和变换避免
无限强化头部平台，例如：

```text
contribution = log(1 + count) / log(1 + count_cap)
reputation   = lambda * service_reliability
             + (1-lambda) * contribution
```

在 reverse auction 中，正向 reputation 不能继续以正号增加 bid。可以改成受边界约束的
cost discount，或直接改为“成本越低、质量/贡献越高则 score 越高”的 winner score。
无论选择哪种方式，机制都已不再是论文原始 reverse-Vickrey 公式，必须重新检查 payment、
individual rationality、预算边界和 DP 后的性质，不能沿用原证明措辞。

**验收标准**

- 关闭 DP noise、固定 fare/成本/资源时，贡献计数增大不得降低 winner priority；
- 开启 DP 后以固定随机协议做 Monte Carlo，估计胜率对贡献计数单调不减，并报告置信区间；
- 质量差的平台不能仅靠刷任务数永久垄断，必须有质量门槛、衰减或上限；
- ledger 的跨 episode 生命周期可配置并写入 checkpoint/manifest；
- 同时输出 `potential quality`、累计贡献、可靠性、effective bid/score 和实际 win rate。

### [P1] 3. 训练和评估复用同一任务分区与初始车队

**证据**

`build_experiment_runtime()` 只调用一次 `Environment.prepare_from_config()`，预先固定任务
partition 和初始车队（`training/Experiment.py:264-305`、
`env/Environment.py:777-834`）。`Environment.reset(seed)` 只重置 clock、arrival stream、
inventory、runtime 和 episode ID，然后从同一个 `_parcels` 与
`_initial_runtime_by_vehicle_id` 恢复（`env/Environment.py:1045-1080`）。

Trainer 周期评估仍调用同一个 environment 的 `run_episode()`，只更换 evaluation seed
（`training/Trainer.py:1240-1281`）。本次诊断用 seed `101` 和 `202` reset 同一个真实
smoke runtime，四个平台的 5 辆 EV 初始节点和 ID 完全一致，partition fingerprint 也不变。

**影响**

周期 evaluation 实际测的是同一批任务、同一初始车队上的无探索回放，不是 held-out
泛化性能。对于论文，这会高估策略效果，无法区分记忆固定任务分布和学到可迁移策略。

**修改目标**

- 在数据准备层明确生成 train/validation/test 三个互斥 manifest；
- 优先按日期/源文件划分，避免同一订单的空间邻近副本泄漏；
- evaluation 使用独立 prepared environment、独立任务 fingerprint 和可配置车队 seed；
- 训练期间周期 eval 固定 validation 集，最终只在 test 集运行一次；
- 支持跨日期、跨需求强度、跨车队规模的 OOD 场景。

**验收标准**

- train/validation/test source record ID 集合两两不相交；
- 三者 partition fingerprint 不同并写入实验 manifest；
- 同一 seed、同一 split 可复现；不同 split 不允许静默回退到训练数据；
- 论文表格报告至少 5 个 master seed 的均值、标准差/95% CI，而不是单次 smoke 值。

### [P1] 4. 生产装配器没有兑现配置中声明的数据集、Region 和 Station 可替换性

**证据**

底层 `Environment.from_components()` 是可复用的，但唯一生产装配器
`prepare_from_config()` 固定调用：

- GraphML road graph；
- `load_precomputed_regions_and_stations()`；
- `read_canonical_orders()`；
- 固定的 task partitioner；
- 统一随机 station 车队生成器。

见 `env/Environment.py:777-834`。

与此同时，配置公开了未被生产装配读取的枚举：

- `regions.generation_method = precomputed | graph_partition | grid`；
- `stations.generation_method = precomputed_region_centers | region_centroid | demand_medoid`。

见 `config.py:154-192`。README 也承认这些 schema 尚未实现
（`README.md:315-318`）。数据集配置实际上只允许成都七列 schema、GCJ-02 到 WGS84
（`config.py:195-228`），reader 直接按严格七列解析并固定坐标变换
（`env/utils/TaskUtils.py:364-484`）。CLI 只暴露 mode、method、seed、smoke、output、
checkpoint 和 TensorBoard，无法加载一份外部实验配置
（`run_experiment.py:20-103`）。

EV 数量、速度、容量、服务半径等已经参数化，但生产初始分布始终是“每个平台独立、在所有
station 上均匀随机抽取”（`env/Environment.py:2740-2780`），无法配置热点、历史车队快照
或平台异质分布。

**影响**

当前环境内核可复用，但从命令行到生产数据装配的完整路径仍是成都专用的。更换数据集、地图、
Region 生成方式或车队分布，需要改生产代码而不只是改参数。更危险的是，配置接受了某些
generation method，却仍静默使用 precomputed 文件，实验 manifest 可能记录一个并未实际
生效的配置。

**修改目标**

- 引入窄接口 `DatasetAdapter`、`RegionBuilder`、`StationBuilder`、
  `FleetInitializer`，由生产 factory 根据显式类型选择；
- 未实现的枚举应立即 fail fast，不能接受后忽略；
- 增加 `--config`（JSON/YAML/TOML 任选一种）并在 manifest 保存解析后的完整快照；
- 地图格式、字段映射、CRS transform 和数据 schema 由 adapter 负责；
- 默认成都 adapter 保持现有行为，避免重写已验证的环境内核。

**验收标准**

- 至少一个 tiny synthetic adapter 和成都 adapter 通过同一环境契约测试；
- 更换地图/数据集/车队初始化无需修改 `Environment.step()`；
- 每个声明可选的 generation method 有实现测试，否则从公开 schema 中移除；
- manifest 同时记录 adapter 名称、版本、输入 fingerprint 和生效后的参数。

### [P2] 5. 联邦 embedding 的 task-level 信息不足，难以形成有效的“全局观测补充”

**证据**

`ConfiguredAuthorizedFeatureEncoder` 明确省略 Region，8 个输入只有：

- 时间桶；
- fare；
- 本地 backlog；
- idle/spare fraction；
- station queue 汇总；
- 本平台 release history 均值。

见 `flta/FLTA.py:381-495`。默认所有 pickup fare 又相同，因此同一平台、同一 frame 的多个
parcel 通常产生完全相同的 authorized features 和 federated embedding；deadline slack、
候选 region、局部供需和跨平台可匹配性都不能区分。

联邦训练样本也只来自本平台自己的 `RELEASE` outcome
（`training/Trainer.py:2343-2408`），没有合作平台 serving contribution/收益样本。

**影响**

DDQN 确实接收了一个 FL embedding，但它对“当前哪个 parcel 更适合 release”提供的信息
可能接近平台级常量。架构上满足“补充知识”，实验上未证明该补充比 constant/zero embedding
更有用。

**修改目标**

在不暴露其他平台实时状态和精确位置的前提下，增加可审计的 task-level 特征，例如：

- deadline slack/time-to-expiry；
- 本地可行 EV 数、最小增量距离等归一化摘要；
- 经隐私评估的 coarse demand/region token；
- 历史上相似任务的 cross success/return 摘要；
- 候选侧 serving outcome 和资源机会成本的合法训练标签。

任何 region-aware 特征都必须先更新威胁模型和隐私测试，不能为了准确率直接把精确节点或
可逆位置编码送入 FL server。

**验收标准**

- 同一 frame 的不同任务在合法条件下可以产生不同 embedding；
- 做 `no-FL`、constant embedding、clear FL、masked FL 和新增特征消融；
- 报告 cross success AUC/校准误差、最终平台收益和隐私边界，而不只报告训练 loss。

### [P2] 6. `WAIT=0` 与 `gamma<1` 会奖励拖延负终局

**证据**

`WAIT_CONTINUES`、`NO_VALID_BIDDER`、`PRIVACY_ENCODING_FAILED` 的即时 reward 均为 0，
过期和终局未服务才给 `-10`（`utility.py:286-302`、
`env/Environment.py:1241-1256`）。DDQN 默认 `gamma=0.95`
（`config.py:484-525`）。

若一个任务最终必然受到 `-10`，延迟 10 个 step 后的现值是
`-10 * 0.95^10 = -5.987`。在其他信号不变时，反复 WAIT 比立即暴露失败更“划算”。

**影响**

策略可能学到拖延损失，而不是及时 local/release；deadline feature 虽能提供状态差异，
但不能消除奖励函数本身的折扣偏置。

**修改目标**

通过实验选择并明确一种处理：

- 每 step holding/waiting cost；
- deadline 递增风险成本；
- 按真实经过秒数的 time-aware discount；
- 对最终 penalty 做 undiscounted/潜势函数修正；
- 将服务时延直接纳入 platform profit。

同时把 DDQN reward 的尺度策略写清楚。当前
`reward.normalization_scale` 只用于 release history/FL target
（`training/Trainer.py:447-469`），DDQN replay 仍保存 raw reward
（`flta/DDQN.py:426-466`），与 `README.md:369` 的“DDQN 奖励归一化”描述不一致。

### [P2] 7. 同一平台多 parcel 的独立动作近似没有显式处理资源耦合

**证据**

所有 parcel 基于同一个 frozen platform observation 独立调用 Q network
（`flta/FLTA.py:784-818`），环境随后统一解决同一 EV、route 和 capacity 的冲突。
每条 replay transition 只保存该 parcel 的三动作和自己的 outcome reward，但 next state
由该平台所有 parcel 的联合动作共同决定（`training/Trainer.py:2255-2341`）。

**影响**

这避免了 `3^N` 联合动作空间，是合理工程折衷；但对单条 transition 来说，其他 parcel
的动作成为未显式建模的同策略干扰，局部 reward 也不能表达“为更高价值任务保留 EV”的
平台级机会成本。高 backlog 时可能频繁产生 local resource conflict。

**修改目标**

优先评估“同一 frame 内按 deadline/价值排序的自回归决策 + 私有 shadow resource state”，
使后一个 parcel 看见前面已保留的 EV/capacity；或采用参数共享的 permutation-invariant
encoder 加受约束 action selection。不要直接回到指数级 joint action。

应新增以下指标：

- 每 frame 同平台 action conflict rate；
- 被同平台其他动作改变结果的 proposal 比例；
- conflict penalty 与 backlog/平台数的关系；
- 独立并行、顺序 shadow、greedy 三种决策器的吞吐和收益消融。

### [P2] 8. 论文实验的 DP 随机性不受 `master_seed` 完整控制

**证据**

环境服务为每个平台使用 `secrets.token_bytes(32)` 创建 HMAC DP RNG provider
（`training/Experiment.py:479-484`），checkpoint 明确不序列化 runtime private provider
（`flta/Privacy.py:128-166`、`README.md:540-541`）。

本次用完全相同的 config、数据、greedy policy 和 episode seed `4242` 构建两个 runtime：

- action counts 相同；
- outcome counts 相同；
- 平台 reward totals 不同。

两次结果分别为：

```text
run 1: P1=15.6297, P2=-28.4825, P3=-40.3686, P4=45.5606
run 2: P1=15.6297, P2=-28.4825, P3=-35.1622, P4=28.1611
```

差异来自 runtime secret 导出的 DP noise/payment，而不是策略动作。

**影响**

安全运行中使用操作系统熵是合理的，但论文复现实验不能声称仅凭 master seed 和 checkpoint
即可重现精确结果；resume 后的 DP 轨迹也不等于不中断训练的轨迹。

**修改目标**

分离两种明确模式：

- `secure_runtime`：继续使用 OS entropy，不承诺逐位复现；
- `research_reproducible`：从专用、明确标记为不具生产安全性的实验 seed 派生 DP stream，
  或在私有审计产物中保存可重放 noise schedule。

manifest 必须记录模式、provider 名称和不可逆 key/noise fingerprint，绝不能把真实生产
secret 写入公开产物。

### [P2] 9. 阶段终端可观测性不满足要求

**证据**

`run_experiment.py` 明确规定组件静默并只在结束时打印一次 JSON
（`run_experiment.py:131-142`）。`TerminalProgress` 只在 TTY 创建单行 tqdm，非 TTY
完全没有 live 输出（`training/utils/ProgressUtils.py:20-102`）。JSONL 虽有
training/evaluation/checkpoint 事件，但图加载、Region/Station、订单解析、partition、
EV 初始化、服务装配、episode、FL round 等构建阶段没有统一终端事件。

**影响**

加载大地图或默认 10,000 个任务时，用户可能长时间只看到空终端；失败时也难以判断卡在数据、
图、路线预热还是训练。

**修改目标**

保留“组件不直接 print”的良好边界，在顶层引入唯一 `StageReporter`：

```text
[START] graph_load ...
[DONE ] graph_load nodes=... edges=... elapsed=...
[START] dataset_parse ...
[DONE ] dataset_parse records=... rejected=... elapsed=...
...
```

TTY 下阶段消息与单行进度条协调；非 TTY 下输出行式 start/done/fail；JSONL 同步记录相同
stage ID、耗时、计数和配置 fingerprint。日志频率应按阶段/episode/FL round，而不是每个
parcel 打印。

### [P2] 10. 路由正确性检查存在可合并的重复投影和全量候选开销

**证据**

`InsertionPlanner.enumerate_feasible()` 已计算：

- base route projection；
- current-to-pickup service distance；
- 每个 insertion 的 proposed projection。

随后同一个 planner 内部调用 `FeasibilityChecker.is_feasible()`，又重新计算 service
distance、proposed projection 和 base projection
（`env/utils/RouteUtils.py:171-245`、`env/utils/RouteUtils.py:347-460`）。

环境 cross 阶段先对全部 bindings/candidates 调用一次
`verify_cross_intents()`，随后每个 lot 又调用一次
（`env/Environment.py:1305-1342`）。逐 lot 重验证最新 world 是必要的，但第一次全局调用
与第二次精确可行性验证的职责没有拆开，可能重复昂贵路径检查。

此外，每个 candidate receipt 把平台所有 cross-capable EV ID 都带给 truth kernel
（`flta/Privacy.py:1551-1562`），没有候选上限；`insertion_candidate_limit` 也是在完整
枚举和检查之后才截断，不能减少前面的计算。

本次 12 pickup/平台、5 EV/平台的 smoke 仍记录了 `8,739` 次 truth revalidation。
默认配置是 1,000 pickup 和 100 EV/平台，因此不能根据 smoke 命中率推断生产规模已足够快。

**修改目标**

- 在同一信任域内生成不可变 `RouteProjectionEvidence`，planner 计算一次、checker 验证字段；
- 只在 settlement/truth 边界对 canonical world 做独立重算；
- 把全局 cross 调用拆成廉价 schema/ownership preflight 和逐 lot 最新 world exact check；
- 用安全下界先筛 candidate EV，再做精确 insertion，保证不误删可行解；
- 通过 profiling 决定 source-cache 容量和是否缓存 `(route_version, current_time, stops)` 投影；
- 保留原子结算和 winner 最新世界重验证，不以性能名义删除正确性屏障。

### [P2] 11. 当前 GPU 路径是“可选设备”，还不是高效 GPU 训练

**证据**

默认 `training.device="cpu"`，校验只检查非空字符串
（`config.py:630-669`）。当前机器有 NVIDIA GeForce RTX 5060 Ti，
PyTorch 能识别 CUDA，但：

- policy 对每个 parcel 单独调用 `select_action()`；
- 每次创建 3 个 feature tensor 和 1 个 mask tensor；
- 每次只前向 1 条状态；
- 每次 `.argmax().item()` 都产生 CPU/GPU 同步。

见 `flta/FLTA.py:784-818`、`flta/DDQN.py:616-677`。Replay optimize 也从 Python
dataclass tuple 逐次重新组 tensor（`flta/DDQN.py:756-833`）。

本次相同 1,000 条合成状态的微基准：

| 路径 | CPU | CUDA |
|---|---:|---:|
| 当前接口逐条 `select_action` 1,000 次 | 29.829 ms | 529.119 ms |
| 网络一次 batch forward 1,000 条 | 0.079 ms | 0.176 ms |

这不是端到端吞吐结论，但清楚表明当前 CUDA 路径被小 kernel、tensor 构造和 `.item()` 同步
主导；直接把配置改成 `cuda` 可能比 CPU 更慢。

**修改目标**

1. 增加 `select_actions_batch()`，一次编码一个平台当前 frame 的全部 parcel；
2. 一次完成 mask、argmax 和结果回传；
3. replay 改为预分配/struct-of-arrays 或批量 collate，减少 Python 对象转换；
4. 再评估 pinned memory、non-blocking transfer、AMP 和多平台 CUDA stream；
5. 输出 resolved device、batch size、host-to-device 时间、kernel 时间和 GPU 利用率。

道路图、SciPy Dijkstra 和 Python 仿真仍是 CPU 工作负载。应先消除路线重复计算和批量化神经
网络，不能以“尽可能 GPU 化”为由重写成熟的稀疏图内核。

### [P2] 12. 当前 benchmark 和产物只能证明 smoke 闭环，不能证明训练效率或实验效果

**证据**

`benchmarks/benchmark_environment.py` 固定调用 `smoke_experiment_config()`：
12 pickup、12 drop-off、5 EV/平台、2 training episode
（`benchmarks/benchmark_environment.py:480-549`）。性能测试只验证 report schema 和
regression 比较函数，没有自动运行默认/中/大规模场景
（`tests/test_performance_protection.py:35-157`）。

本次 benchmark：

```text
joint steps                    90
step mean / p95                17.518 / 28.832 ms
DDQN update mean / p95          1.434 / 1.664 ms
shortest-path cache hit rate   99.855%
truth revalidations             8,739
semantic guards                barrier/feasibility/privacy 均通过
```

仓库现有可解析 manifest 全部是 `total_episodes=2`、`device=cpu` 的 smoke 产物。epsilon
在 smoke 中固定为 1，不能证明 DDQN 学到优于随机/greedy 的策略，也没有学习曲线、多 seed
统计或 FL 消融。

**修改目标**

建立至少三档、同机可比较的 workload：

- tiny：CI 语义保护；
- medium：日常性能回归；
- paper/default：真实平台数、任务数、EV 数和训练 horizon。

报告 wall time 分解、每秒 environment step/decision/transition、cache miss、route
projection、truth revalidation、峰值内存、GPU 利用率和完整收益。性能优化必须同时通过
semantic guard，不能只比较总时间。

### [P3] 13. 部分 routing 参数只存在于 schema，容易造成无效实验

`routing.top_k_ev`、`routing.landmark_count` 和
`routing.enable_lower_bound_pruning` 没有生产读取点；只有
`candidate_ev_limit` 实际用于策略/greedy shortlist
（`config.py:324-340`，全仓生产引用检查）。README 已提示这一点
（`README.md:377-379`），但配置快照仍会记录它们，容易被误当成实验变量。

目标是“实现并测试”或“从公开实验配置移除”二选一。任何不生效的参数都不应进入论文消融。

---

## 3. 已验证的良好设计

### 3.1 环境内核边界清楚

`Environment.from_components()`/`from_prepared()` 接收 matcher、sanitizer、bidder、
auctioneer 和 serving-quality tracker，而不是依赖 DDQN 或 greedy 的具体类
（`env/Environment.py:707-774`、`env/Environment.py:836-871`、
`env/Domain.py:1374-1442`）。因此底层物理环境可以替换算法，这一点符合“环境不应针对某个
算法”的目标。

`Environment.step()` 的主要顺序是：

1. 校验所有平台、所有 waiting pickup、同一 frozen frame 的完整 action barrier；
2. 克隆 inventory、arrival stream、vehicle runtime 和 clock；
3. 先统一结算本地 proposal；
4. 再处理 `WAIT`、`RELEASE`、隐私过滤、candidate intent 和 auction；
5. 移动车辆并处理 pickup/drop-off/station 事件；
6. 在影子 clock 上只推进一次；
7. 生成下一 frame，最后一次性发布全部状态。

关键实现位于 `env/Environment.py:1135-1549`，barrier 位于
`env/Environment.py:1566-1611`，唯一物理时钟位于
`env/Environment.py:309-375`。异常发生在发布前时，真实世界不会部分提交。

现有测试还覆盖了以下高风险边界：

- action barrier 失败不调用协议、不改变状态；
- stale route 在最新 shadow state 上重规划；
- local/cross 冲突不部分提交；
- cross lot 按最新 world 逐个重验证并可重新拍卖；
- privacy schema 不泄漏 route、EV 和精确位置；
- 输入映射顺序不影响 joint result；
- checkpoint 只允许在 episode boundary。

这部分不是当前主要重构对象，应优先保留现有 API 和不变量。

### 3.2 路由基础设施的优化方向正确

`RoadNetwork` 已将有向图转为 SciPy CSR，并使用：

- `cKDTree` 批量 map matching；
- 有界 source-tree LRU 缓存完整单源 Dijkstra 结果；
- 反向 CSR 的多源 Dijkstra 预计算最近可达 station；
- 不可达路径显式返回，不做在线网络 fallback。

对应实现见 `env/utils/GraphUtils.py:89-218`、
`env/utils/GraphUtils.py:330-424`。本次 smoke benchmark 的最短路缓存命中率达到
`99.855%`，说明该优化在小规模重复源点负载上是有效的。

### 3.3 多平台独立训练和联邦版本屏障完整

每个平台分别创建 `PrivateDDQNAgent`，各自持有 online network、target network、
optimizer、replay、探索 RNG 和 replay RNG（`training/Experiment.py:313-329`、
`flta/DDQN.py:498-574`）。Trainer 在同一 frozen frame 上收集所有平台动作，统一环境结算后：

- 分平台写入各自 replay；
- 分平台调用各自 `optimize()`；
- 不共享完整 DDQN；
- 只在 episode boundary 执行 cross-value federation；
- 新 federated version 在下一 episode 激活，episode 内锁定版本。

实现见 `training/Trainer.py:1490-1543`、`training/Trainer.py:1690-1840`。
这与“全局时钟下各自独立训练、接受 FL 知识补充”的总体架构一致。

### 3.4 双边收益在 settlement 账本中已经拆开

跨平台成交时，当前代码分别计算：

```text
origin utility  = parcel fare - payment
serving utility = payment - true private bid
```

并分别写入 `origin_cross_utility_amount` 和
`serving_cross_utility_amount`，同时生成 origin/serving 两种 receipt
（`env/utils/SettlementUtils.py:835-891`、
`env/Domain.py:1191-1220`）。`EventMetricAggregator` 也能用完整 ledger 计算平台总收益
（`env/utils/MetricUtils.py:115-136`）。

因此“分成两部分”的底层数据结构是清晰的；问题出在训练和报告没有使用完整账本，而不是
settlement 没有拆账。

---

## 4. 对四项审查要求的详细回答

### 4.1 仿真物流环境

环境推进逻辑清晰且严谨，尤其是：

- 一个 `Environment` 拥有唯一 `GlobalClock`；
- 每个平台只拿到私有 observation；
- 所有平台在同一 frame 完整决策后才推进；
- local、cross、movement、boundary 的顺序固定；
- 通过 shadow state 和最后发布实现事务式 step；
- Protocol 使物理环境不绑定 greedy/DDQN。

需要改的是生产装配、参数生效验证和阶段观测，而不是推倒环境内核：

- 数据集 adapter、Region/Station builder、fleet initializer 尚未抽象；
- CLI 没有外部配置入口；
- 某些配置被接受但忽略；
- 每个 episode 固定复用同一任务/车队；
- 非 TTY 没有阶段终端信息。

### 4.2 DDQN、联邦学习、累计合作和收益

三动作 DDQN 是项目相对论文的明确扩展，代码闭环是完整的，但实验语义尚未闭合：

- 状态包含时间、fare、capacity、backlog、fleet、route、queue 和本地可行性，作为首版是
  合理的；
- 动作空间避免了指数级联合动作，但资源耦合尚未建模；
- reward 能区分 local、origin cross、conflict、expiry，但缺 waiting cost、serving
  cooperation reward 和实际机会成本；
- FL 只学习 origin RELEASE outcome，不能表达合作平台累计贡献；
- 当前 serving quality 到 reverse-auction bid 的符号与目标胜率方向相反；
- settlement 双边拆账清楚，但训练和报告只使用 origin decision 一侧。

论文中的 bid、DP、payment 可以保留为 baseline；如果实验结果要求“贡献越多胜率越高”，
就应明确这是项目新机制，并以实验与新性质验证为准，而不是强行维持论文公式。

### 4.3 多平台独立 RL 训练

“按平台数创建独立 agent，在统一全局时钟下同时决策、各自训练”已经实现且边界清晰。
FL knowledge 也以 frozen embedding 补充私有 DDQN，没有泄漏其他平台实时状态。

当前不清晰之处是训练目标：

- 代码中的 DDQN reward 是“origin pickup 决策可归因收益”；
- 用户要求的是“完整 local profit，包括作为 serving platform 参与合作的收益”；
- 自动 bidder 又使 serving 收益缺少可归因动作。

因此不能只在变量名或 summary 上加 serving utility；必须先决定 candidate participation
是否进入 RL action space，再定义平台级 profit 与动作级 reward 的关系。

### 4.4 仿真与训练性能

已有效的措施：

- CSR Dijkstra；
- source-tree LRU；
- KD-tree map matching；
- nearest station 反图预计算；
- immutable snapshot、映射和有界 replay；
- smoke benchmark 与语义 guard。

主要剩余瓶颈：

- state encoder、matcher、truth kernel 之间重复精确路线计算；
- planner 内部重复 projection；
- candidate bidder 对所有 cross-capable EV 做 truth check；
- 同一 frame current/next state 重复编码；
- 逐 parcel GPU tensor 构造和同步；
- benchmark 规模远小于默认实验。

优化顺序应是：先 profile 生产规模，再消除算法级重复，再批量神经网络，最后才是 AMP、
CUDA stream 或更激进的并行化。

---

## 5. 建议修改目标、计划与步骤

### 阶段 0：冻结实验契约与指标

1. 写出唯一的 `platform_profit` 恒等式及各分量符号；
2. 区分 platform-level profit 与 action-attributable reward；
3. 定义累计合作到底是 `shared_out` 还是 `served_for_others`；
4. 明确 quality、contribution、potential supply 对 winner priority 的期望单调方向；
5. 明确 research reproducibility 与 secure runtime 两种随机模式；
6. 建立 train/validation/test manifest 契约。

在这些定义确认前，不建议先调 DDQN hidden size、gamma 或 auction 权重，因为目标函数仍会
变化。

### 阶段 1：先修正收益闭环和合作机制

1. 在 summary/JSONL/TensorBoard 输出完整账本和收益分解；
2. 增加 candidate-side participation 决策，或明确选择其他可控的 serving 策略；
3. 将 serving 收益、实际增量路线成本和机会成本归因到对应动作；
4. 增加累计贡献 ledger，定义跨 episode/reset/checkpoint 生命周期；
5. 修正 winner priority 的方向；
6. 为 deterministic monotonicity、DP win probability 和账本恒等式写测试；
7. 若改变 auction/payment，重新验证 IR、budget、profitability 和隐私性质。

### 阶段 2：建立可信的论文评估协议

1. 按日期/源文件生成互斥 train/validation/test split；
2. 每个 split 使用独立 task/fleet fingerprint；
3. 增加 random、greedy、no-FL、clear-FL、masked-FL、无贡献奖励等 baseline/ablation；
4. 至少运行 5 个 master seed；
5. 输出 learning curve、完整收益分解、任务完成率、延迟、冲突率、win rate 和贡献曲线；
6. 用验证集调整 state/reward/auction 参数，只在最后报告 test 集。

### 阶段 3：修改 MDP，而不是只调超参数

1. 增加 holding/deadline cost，消除 WAIT 折扣套利；
2. 统一 DDQN reward normalization 或修正文档与配置名称；
3. 加入 privacy-safe task-level FL 特征；
4. 评估自回归 shadow-state 动作，减少同平台资源冲突；
5. 为 origin 与 candidate 两类动作建立清晰 transition/credit；
6. 通过实验选择 reward 权重，记录每次修改对行为分布和收益分量的影响。

### 阶段 4：补齐环境参数化与阶段输出

1. 抽取 dataset/region/station/fleet adapter；
2. 保留成都 adapter 作为默认实现；
3. 删除或 fail-fast 尚未实现的配置枚举；
4. 增加外部 config 文件入口和 resolved config dump；
5. 增加统一 `StageReporter`；
6. 为 synthetic map/dataset 和非 TTY stage output 增加集成测试。

### 阶段 5：按 profile 优化性能

1. 建立 medium/paper workload 基线；
2. 统计 route projection、source Dijkstra、truth check 的调用和耗时；
3. 引入同信任域 projection evidence，消除 planner 内重复计算；
4. 分离 cross schema preflight 与逐 lot exact revalidation；
5. 实现安全 EV shortlist/lower-bound pruning；
6. 批量 local/authorized encoding 和 DDQN action selection；
7. 改进 replay batch collate；
8. 在 CPU/CUDA 上分别复测，再决定 AMP、pinned memory 和 CUDA stream；
9. 每项优化都同时运行全量测试、privacy/barrier/feasibility guard 和数值等价测试。

---

## 6. 建议的最终验收矩阵

| 目标 | 必须通过的验收 |
|---|---|
| 环境算法无关 | 同一 environment contract 可注入 greedy、DDQN 和测试 stub；`Environment.step()` 不导入具体算法。 |
| 数据/地图/EV 可配置 | 成都与 synthetic 两套 adapter 不改环境代码即可运行；车队分布和异质平台参数进入 manifest。 |
| 全局时钟正确 | 每个 joint step 恰好一次 clock advance；任何 barrier/settlement 异常均不发布部分状态。 |
| 阶段输出 | TTY 单行进度 + 阶段 start/done；非 TTY 行式阶段日志；失败含 stage、耗时和原因。 |
| 完整 local 收益 | 逐 step/episode 的完整收益等于 ledger 分量之和，包含 origin 和 serving 两侧。 |
| 合作贡献正向激励 | 固定其他变量时，累计贡献增加使 deterministic priority 不降，DP 下估计胜率单调不减。 |
| RL 可控性 | 每一项进入 action reward 的收益均能追溯到 agent 可控动作；不可控收入只进入报告账本。 |
| FL 有效性 | 新 embedding 能区分合法的 task-level 情况，并在多 seed 消融中优于 constant/no-FL。 |
| 评估无泄漏 | train/validation/test record ID 互斥、fingerprint 不同，最终 test 不参与调参。 |
| 可复现性 | research 模式同 config/seed/checkpoint 复现同轨迹；secure 模式显式声明不逐位复现。 |
| 性能 | medium/paper workload 有固定基线；优化后吞吐改善且所有语义 guard 不退化。 |
| GPU | 以批量推理/更新为单位比较 CPU/CUDA；记录真实 device、利用率和传输/同步开销。 |

---

## 7. 本次验证记录

### 7.1 自动检查

在已有 `bench` Conda 环境执行：

```text
/home/sxh/miniconda3/envs/bench/bin/python -m pytest tests -q --capture=no
396 passed, 1 warning in 17.74s

/home/sxh/miniconda3/envs/bench/bin/python -m ruff check \
  config.py utility.py run_experiment.py env baseline flta training tests benchmarks
All checks passed
```

warning 来自 protobuf 对 `datetime.utcfromtimestamp()` 的弃用提示，不是本项目断言失败。
系统默认 Python 缺少 SciPy/Ruff，且其 Windows TEMP 与 pytest capture 组合发生过临时文件
异常；切换到仓库现有完整环境并按 README 使用 `--capture=no` 后，全量测试通过。

### 7.2 性能和语义诊断

真实成都 smoke benchmark 的结果已列于第 2.12 节。所有临时 benchmark/诊断产物写入
`/tmp/flta-review-0729.Z1autt/`，没有写入生产代码目录。

额外执行了：

- historical quality 到 reverse-auction bid 的确定性方向诊断；
- 不同 reset seed 下 prepared task/fleet 是否变化的诊断；
- 相同 config/seed 构建两个 runtime 的 DP 可复现性诊断；
- CPU/CUDA 逐条推理与 batch forward 微基准；
- 全仓生产引用检查，确认未生效的 routing 配置。

### 7.3 如何理解“396 个测试全部通过”

这些测试有力证明了当前代码所声明的 barrier、隐私、路线可行性、原子结算、checkpoint 和
DDQN/FL 版本契约没有明显回归；这也是本报告认为环境内核总体严谨的主要依据。

但测试同时忠实固化了当前项目契约，例如：

- serving utility 被定义为 non-decision ledger；
- serving quality 被定义为滑窗完成率；
- candidate bidder 自动参与；
- evaluation 复用 prepared environment；
- smoke benchmark 固定 2 episode。

因此“测试通过”不能证明这些契约满足本次新的实验目标。修改时应先为新的收益、累计合作、
数据划分和性能目标增加失败测试，再改变实现。
