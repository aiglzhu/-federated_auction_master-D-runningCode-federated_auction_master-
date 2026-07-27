# Federated Auction 环境与 FLTA 重构实施计划

> 更新时间：2026-07-26
> 当前状态：需求与架构计划，尚未执行代码重构或 dataset 迁移。
> 执行本计划时使用 `superpowers:executing-plans`，逐任务实施并在每个质量门停下复核。

## 0. 目标、依据与实施原则

### 0.1 总目标

从现有项目中重新建立一套可复用、可验证的多平台物流仿真与训练框架：

1. 仿真环境的构建、推进、路线规划、可行性检查和统一结算与具体算法解耦。
2. 全系统只有一个共享物理世界、一个道路网络、一个 Region/Station 集合和一个全局时钟。
3. 每个平台拥有独立数据、EV、任务状态、模型、优化器、经验回放和随机数流。
4. 每个平台使用私有 DDQN 对自己的 waiting pickup parcel 执行 `LOCAL / WAIT / RELEASE` 三动作决策。
5. 所有平台在同一时刻生成动作；本地部分分别处理，所有 `RELEASE` 任务进入一次统一的隐私保护 auction。
6. 联邦学习只学习可迁移的跨平台价值/结果知识，并把知识表示输入各平台的私有 DDQN；不直接平均完整 DDQN。
7. 精确位置、其他平台 EV、路线、任务和历史始终不能进入某平台的策略观测。
8. 论文中的位置混淆、差分隐私竞价、reverse Vickrey、adaptive fusion 和 pairwise masking 按可核验公式实现。
9. 训练期间终端只显示一条可原位刷新的进度信息。

一句话架构：

```text
一个 Environment
+ N 个私有 PlatformEnvironment
+ N 个私有 DDQN
+ 一个统一 Auction
+ 一个 masked federated cross-value model
```

### 0.2 规范优先级

出现冲突时按以下顺序决定行为：

1. 本文记录的用户已确认业务规则。
2. 已确认的三动作 DDQN 设计：`LOCAL / WAIT / RELEASE`。
3. `paper/Main (4).pdf` 中可以由公式和 Algorithm 直接核验的部分。
4. 旧项目代码仅作为数据格式和实现思路参考，不作为行为兼容目标。

当前论文草稿存在内部冲突，计划必须显式处理：

- 正文 III-B、图 3 和式 (10)–(12) 描述的是 FA2C。
- Algorithm 4 的文字又称 local DDQN，但没有定义 DDQN online/target network、replay 或 Double-DQN target。
- Actor 参数 `theta` 与 encoder 参数 `omega` 的聚合描述前后不一致。
- Algorithm 3 对 winner/payment 的公式编号引用有误。
- Eq. (3) 没有定义单 bidder 的 payment。

因此，本计划采用以下口径：

- DDQN、三动作、replay、target network 和联邦 cross-value model 是本项目的明确扩展。
- 论文只作为位置混淆、DP bid、auction、masking 和 adaptive fusion 的直接依据。
- 不把项目补全内容伪称为论文原始定义。
- 单 bidder 时暂定 `payment = 该 bidder 的扰动 bid`，作为项目边界约定；若论文后续版本给出 reserve rule，先更新公式测试再改变实现。

项目相对论文 Algorithm 4 的主要偏差台账：

1. 论文是“所有 local residual 自动公开，candidate 再做 bid-or-not”；项目改为 origin DDQN 对每个 pickup 选择 `LOCAL/WAIT/RELEASE`。
2. 首版没有第二个 bidder RL；非 origin active platform 按静态参与条件自动生成 sealed intent。
3. 论文聚合 Actor；项目只联邦聚合 cross-value shared backbone，完整 DDQN 始终私有。
4. 项目在 auction 排序前用不可见 truth kernel 做精确 platform/EV 可行性过滤，修改了 candidate set 和 payment 机制。
5. 为支持非等权 masked aggregation，项目先计算 `sample_count * shared_delta` 再加 pairwise mask。
6. 为消除同一 LSH signature 对应多 Region 的解码歧义，origin 显式提交抽中的 obfuscated Region ID，server 用 signature lookup 验证。
7. 以上偏差均需单独实验和性质验证，不能直接继承论文对原机制的理论结论。

### 0.3 Karpathy 原则在本计划中的落实

- 先冻结不变量、接口和验收标准，再写实现。
- 采用替代式重构，不在旧逻辑上继续叠加条件分支。
- 生产模块按职责聚合，但不创建 `CommonUtils.py` 一类万能文件。
- 环境不依赖 DDQN、FL、baseline 或具体 auction 实现。
- 对论文缺失或矛盾处明确标注“项目扩展”，不静默猜测。
- 每个阶段先写失败测试，再实现最小闭环。
- 在正确性和隐私边界通过前，不做多进程或大规模性能优化。

### 0.4 本计划包含

- 恢复被 `.gitignore` 隐藏而当前工作区缺失的完整 `dataset/`。
- 新建唯一配置源 `config.py` 和唯一公式源 `utility.py`。
- 以 `env/Environment.py` 为主入口重建通用环境。
- 在 `env/utils/` 按图、任务、路线、动力学、结算和指标六类职责聚合工具。
- 建立算法 Protocol，通过依赖注入接入 baseline 与 FLTA。
- 在 `baseline/` 首先实现 Greedy。
- 在 `flta/` 实现私有 DDQN、隐私保护 auction、联邦 cross-value learning 和方法总入口。
- 建立多平台同步训练、checkpoint、evaluation 和单行进度显示。
- 建立单元、集成、隐私、不变量、复现性和小规模性能测试。

### 0.5 本计划暂不包含

- Greedy 以外的 baseline 只保留接口和配置位，不先实现。
- 不引入多进程、Ray、消息总线、actor framework 或分布式仿真。
- 不宣称 LSH、MD5 或 pairwise mask 提供论文没有证明的密码学安全性。
- 不实现论文没有给出协议的 participant dropout recovery；首版缺少任一联邦参与者则 abort/retry 该轮。
- 不做完整 DDQN 参数 FedAvg，不共享 Q head、target network、optimizer 或 replay。
- 不在新实现通过验收前删除旧入口和旧 `flta/` 文件。

---

## 1. 已冻结的业务不变量

### 1.1 Station、drop-off 与 EV

1. `Station` 是全局共享物理设施，不属于任何平台。
2. station 的静态位置全局共享；drop-off inventory 的唯一逻辑地址是
   `(station_id, origin_platform_id)`。
3. P1 的 EV 到任一 station 后，只能领取
   `queue[(station_id, "P1")]` 中的 drop-off。
4. EV 的平台归属固定，station 归属不固定，不设置永久 `home_station`。
5. EV 返站时选择道路距离最近的可达 station，不得按“有货 station”筛选。
6. drop-off 没有 deadline，使用 `deadline_s=None`，不得用极大整数代替。
7. drop-off queue 按 `(arrival_time_s, parcel_id)` FCFS。
8. 单次到站最多装载 `min(dropoff_load_target, 当前可用容量, 当前 queue 长度)`；不足目标也立即出站。
9. 同一 EV 装入的 drop-off route 顺序必须保持 queue 的 FCFS 相对顺序。
10. 多辆 EV 同站到达时按 `(station_arrival_time_s, vehicle_id)` 执行原子事务。
11. EV 到站事务固定为：

   ```text
   卸下全部 onboard pickup
   → 尝试装载此刻已在 `(本 station, EV 的 origin platform)` 队列中的 drop-off
   → 立即 StationDeparted
   ```

12. station 当前没有本平台 drop-off 时，EV 仍立即出站；本次返站只完成 pickup 卸货。
13. 后续 drop-off 到货不得唤醒、召回或重新调度已经出站的 EV。
14. 初始化是唯一例外：释放 `arrival_time_s <= start_time_s` 的任务后，初始 EV 可执行一次 load/depart；release cursor 必须避免首步重复释放。
15. 零装载 `StationDeparted` 后 EV 立即进入 `IDLE`，可以在下一 decision frame 接受 pickup，但不注册 station waiting listener。
16. `StationDispatcher` 只由初始化或新的 `StationArrived` event 触发；EV 坐标仍等于 station 不构成再次 dispatch 条件。
17. 若 EV 已在时刻 `t` 完成 arrive/unload/load/depart，则同一 boundary 新释放的 drop-off 不得追溯装入该 EV。

### 1.2 容量和服务语义

1. 首版每个 parcel 固定占用一个容量单位。
2. drop-off 完成后立即释放一个容量单位。
3. pickup 到达位置即 `COLLECTED` 并占用一个容量单位。
4. pickup 一直占用容量，直到 EV 返回 station 卸货。
5. EV 仅在“容量已满，且车上及剩余路线中都没有 drop-off”时进入 `RETURNING`。
6. pickup/drop-off 到达即服务完成，不额外加入装卸处理时间。
7. 仿真自然结束时，不足一车且未触发返站的 onboard pickup 可以保留为 terminal inventory；不得为清空车辆强制返站。

### 1.3 路线、插入和可行性

1. pickup 必须满足 `arrival_time_s <= deadline_s`；恰好等于 deadline 合法。
2. pickup 可插入已有 route stop 之间，但所有已有 stop 的相对顺序不得改变。
3. EV 正在行驶的 active leg 目标被锁定，新 stop 不能插到其前面。
4. feasibility 必须同时检查：

   - 道路可达；
   - service radius；
   - 每一段 route 的精确到达时间；
   - 新 pickup deadline；
   - 已接受 pickup 的 deadline；
   - route 全过程容量；
   - locked active leg；
   - 已有 stop 相对顺序。

5. service radius 使用 EV 当前可路由位置到 pickup 的精确道路距离。
6. Haversine、landmark、ALT 等只允许作为不会误删可行解的下界剪枝。
7. 不可达即不可行，不允许在线网络查询作为 fallback。
8. 插入规划只产生 proposal，不直接修改真实路线；最终由统一结算重新验证。

### 1.4 数据与 parcel 生命周期

1. 同一原始订单只能成为一个平台的一种 parcel。
2. 平台之间、pickup/drop-off 之间必须全局互斥。
3. 各平台数据量受配置控制，使用独立随机数流和可持久化 manifest。
4. pickup 生命周期分为两条 assignment 分支：

   ```text
   FUTURE
   → WAITING
   → LOCAL_ASSIGNED
   → COLLECTED
   → UNLOADED
   ```

   ```text
   WAITING
   → PUBLIC_THIS_STEP
   → CROSS_ASSIGNED
   → COLLECTED
   → UNLOADED
   ```

   `PUBLIC_THIS_STEP` 无有效 winner 时回到 `WAITING`；未分配任务也可以从 `WAITING` 转为 `EXPIRED`。

5. `PUBLIC_THIS_STEP` 是当步只读视图，不是新 owner，也不是持久 queue。
6. origin platform 始终持有 parcel 权威 lifecycle。
7. 跨平台 serving platform 只持有 assignment、route stop 和 onboard parcel ID 引用。
8. 跨平台 pickup 在 station 卸载后只做归档和容量释放，不转化为任何平台的 drop-off。
9. 仅未分配且 `deadline_s < current_time_s` 的 pickup 过期；等于当前时刻仍允许本步决策。
10. drop-off 永远不进入 DDQN、public pool 或 auction。
11. 成都 `order_*` 每行严格为七列，字段依次为
    `(raw_id, start_ts, end_ts, start_lng, start_lat, end_lng, end_lat)`。
    `start_*`/`end_*` 分别表示历史行程起点/目的地；第 6、7 列是目的地经度和纬度，
    数据中不存在 parcel deadline 列。
12. `end_ts`（即原始 `trip_end`）只是历史行程结束时刻，解析时仅跨过该字段；
    它不得参与校验后的任务语义、时间窗口过滤、排序、抽样、去重、canonical
    ID、平台划分或 deadline 生成。修改甚至破坏该字段，不得改变任务结果。
13. `raw_id` 不是唯一键。`canonical_order_id` 统一定义为
    `source_partition + ":" + sha256(semantic_content)`，其中
    `semantic_content` 是确定性编码后的
    `(raw_id, start_ts, start_lng, start_lat, end_lng, end_lat)`，明确排除
    `end_ts`；相同
    canonical ID 在进入候选池前只保留一份。
14. 数据坐标系必须由配置显式声明：成都源坐标默认为 `GCJ-02`，道路图坐标为
    `EPSG:4326`，只允许使用配置指定且经测试的 `gcj02_to_wgs84` 转换。读取时校验
    经度/纬度顺序、有限值和合法范围；CRS 缺失、不匹配或转换不受支持时直接失败，
    不允许静默当成同一坐标系或交换经纬度。
15. 去重后只建立一个全局候选池，由纯划分函数一次性、全局无放回地分配到
    `(origin_platform_id, parcel_type)`。平台之间以及 pickup/drop-off 之间不得重叠；
    每个平台拥有独立任务 ownership，并使用由 platform ID 派生的独立 RNG 选择
    active-region 集合；active-region 集合允许跨平台重叠，但任务 ID 不得重叠。
    support 冻结后以 `canonical_order_id capacity = 1` 的统一容量匹配同时满足全部
    `(platform, parcel_type)` quota；不得用平台顺序贪心造成“存在全局解却报告供给
    不足”。结果不得依赖平台、文件或记录遍历顺序。
16. 先冻结全局 `PartitionManifest`，再 materialize parcel。pickup deadline
    仅由纯函数根据 `arrival_time_s`、`canonical_order_id`、`master_seed` 和
    `config.py` 的 fixed/uniform 规则生成；drop-off 始终为 `None`。deadline
    不得反向参与候选池、去重、抽样或划分。
17. 系统只有一个覆盖全部平台和两类任务的 `PartitionManifest`，以及一个按
    `(arrival_time_s, canonical_order_id)` 稳定排序的全局 `ArrivalStream`。
    stream 通过单一 cursor 将到期任务恰好释放一次到其 origin platform；
    drop-off 依据目的地 Region 的 station 进入
    `(station_id, origin_platform_id)` queue。

### 1.5 三动作状态机

动作固定为：

```python
class ParcelAction(IntEnum):
    LOCAL = 0
    WAIT = 1
    RELEASE = 2
```

仅 origin platform 对自己的 `WAITING` pickup 决策：

```text
WAITING --LOCAL 且统一结算可行--> LOCAL_ASSIGNED
WAITING --LOCAL 不可行/冲突-----> WAITING
WAITING --WAIT-------------------> WAITING
WAITING --RELEASE---------------> PUBLIC_THIS_STEP
PUBLIC_THIS_STEP --auction 成功--> CROSS_ASSIGNED
PUBLIC_THIS_STEP --无 winner-----> WAITING
WAITING --deadline 已过---------> EXPIRED
```

强制规则：

- `LOCAL` 失败不得静默改为 `RELEASE`。
- `RELEASE` 失败不得静默改为 `LOCAL`。
- `WAIT` 不公开任何 parcel descriptor。
- 只有显式 `RELEASE` 集合进入当步 public snapshot。
- `RELEASE` 是唯一跨平台 RL 动作，首版不存在第二个 bidder `bid-or-not` RL。
- 对每个 `RELEASE` parcel，所有满足静态参与条件的非 origin active platform 自动生成 sealed candidate intent。
- 静态参与条件只包括“平台启用、非 origin、支持该 obfuscated region、自己的 snapshot 中至少有 cross-capable EV 的宽松预检查”；不得读取 exact coordinate 或其他平台状态。
- origin platform 不得为自己的 `RELEASE` parcel 生成 intent；伪造的 origin intent 必须拒绝。
- 若除 origin 外没有有效 bidder，则按 zero-bidder 处理并回到 origin backlog。
- 每个 pickup 产生一个三动作决策，避免 `3^N` 联合动作空间。
- 同一平台多 parcel 推理使用同一个冻结快照；所有 proposal 在私有 shadow state 上统一解决资源冲突。
- action mask 只屏蔽结构上不合法的动作，不把“可能收益较低”伪装成非法动作。

---

## 2. 隐私边界和“global observation”的准确含义

### 2.1 DDQN 的实际输入

本文不把联邦知识称为其他平台实时 `global state`。准确接口为：

```text
DDQN input
= local_observation
+ own_release_history
+ federated_knowledge_embedding
```

其中：

- `local_observation`：本平台当前 parcel、EV、route、capacity、queue、backlog、时间等私有状态。
- `own_release_history`：仅包含本平台过去 `RELEASE` parcel 的收益、成功率、payment、等待/失败等结果。
- `federated_knowledge_embedding`：联邦 cross-value model 的共享知识在本平台本地、基于允许特征计算出的 learned latent。

不采用“server 每个 step 聚合并广播其他平台实时统计”的设计，因为这会与“不能观察其他平台任何状态”冲突，也不属于论文给出的 FL 协议。

### 2.2 联邦 cross-value model

每个平台用自己的 `RELEASE` 历史训练本地 cross-value estimator，预测：

- 跨平台匹配成功概率；
- 预期 origin utility；
- 预期 clearing payment；
- 预期等待/延迟风险；
- 可选的紧迫度或失败风险表示。

共享 backbone 的授权输入只允许：

- obfuscated Region ID；
- time bucket；
- 归一化 fare；
- 本平台自己的 supply/backlog 摘要；
- 本平台 own-release rolling history。

exact coordinate/node、其他平台实时统计、其他平台 ID-level outcome、raw Q/policy/replay 均不得作为联邦样本字段。

联邦服务器只聚合共享 backbone 的 masked update。广播后，各平台在本地生成 `federated_knowledge_embedding`。以下内容始终私有：

- DDQN local encoder；
- DDQN Q head；
- DDQN target network；
- cross-value private calibration head；
- optimizer state；
- replay；
- 原始 observation/action/reward；
- 本平台未 mask 的模型更新。

### 2.3 可见性矩阵

| 角色 | 允许看到 | 禁止看到 |
|---|---|---|
| Origin policy | 自己 parcel 精确位置；自己 EV/route/queue/backlog；自己 release 历史；联邦知识表示 | 其他平台 EV、parcel、route、queue、动作、bid、历史 |
| Candidate platform（award 前） | 相同的 sanitized public descriptor；自己的 EV/route/capacity | 精确坐标、road node、其他平台状态、其他 bidder 原始/扰动 bid |
| Auction server | secure signature、解码后的 obfuscated region、白名单 public metadata、DP-noised bid components、归一化 public serving-quality score | 精确位置、EV/route、原始敏感 bid components、平台 raw history、其他平台模型/replay |
| FL server | round metadata、sample count、masked aggregate | 单个平台 raw delta、transition、observation、action、reward |
| Internal winner Dynamics capability | atomic commit 成功后执行所需的精确 pickup 位置 | policy result、loser、auction server 和其他平台均不得获得 |
| Simulator truth kernel | 用于仿真校验的完整真值 | 真值对象不得穿过 policy、auction server 或 FL server 接口 |

### 2.4 Public descriptor 白名单

位置维度只公开论文 Algorithm 1–2 得到的 `obfuscated_region_id`，不公开真实坐标或真实 road node。

首版 descriptor 冻结为：

```python
@dataclass(frozen=True)
class PublicParcelDescriptor:
    parcel_token: str
    obfuscated_region_id: str
    fare_amount: float
    decision_frame_id: str
```

说明：

- `parcel_token` 是当步 opaque token，不允许通过命名反推 origin 或坐标。
- `fare_amount` 是论文 auction 所需非位置字段。
- deadline 只用于 origin 侧位置混淆和 truth kernel 精确可行性检查，不默认广播。
- 若后续算法确实需要增加公开字段，必须先更新白名单、隐私测试和论文偏差说明。

server-facing bid 与 private receipt 必须物理拆分：

```python
@dataclass(frozen=True)
class SealedBidIntent:
    intent_token: str
    parcel_token: str
    bidder_platform_id: str
    noisy_potential_component: float
    noisy_beta: float
    privacy_query_id: str
    decision_frame_id: str


@dataclass(frozen=True)
class CandidatePrivateReceipt:
    intent_token: str
    bidder_platform_id: str
    true_potential_component: float
    true_beta: float
    private_candidate_vehicle_ids: tuple[str, ...]


@dataclass(frozen=True)
class OpaqueAuctionLot:
    parcel_token: str
    fare_amount: float
    decision_frame_id: str


@dataclass(frozen=True)
class ServingQualitySnapshot:
    ledger_version: int
    scores_by_platform_id: Mapping[str, float]
```

`CandidatePrivateReceipt` 不提供通用 serializer，不进入日志、Auctioneer 或任何其他平台结果。truth validation 后的 `VerifiedSealedIntent` 只能给 server-facing payload 增加 opaque eligibility proof/token，不能增加 route、EV 或位置。
`OpaqueAuctionLot` 和 `ServingQualitySnapshot` 由可信 Environment/server ledger 构造，不能采用 bidder payload 中的同名字段。

Eq. (17) 所需的 `public_historical_quality_score` 不属于 parcel descriptor，而是 auction server 按 serving platform 维护的归一化 reputation scalar：

```text
public_historical_quality_score
= completed_awarded_cross_pickups_in_window
 / max(1, awarded_cross_pickups_in_window)
```

- 取值裁剪到 `[0, 1]`，窗口和 cold-start 值来自 `config.py`。
- 论文没有给出该历史质量的窗口/冷启动公式；上述定义属于项目补全。
- 数据只来自已提交的 settlement ledger，不接收平台 raw release history。
- 该 score 只供 server 计算 Eq. (17)，不向其他平台广播。
- origin 的 `own_release_success_rate` 与 serving platform 的该 score 是两个不同变量，禁止共用名称。
- 同一 decision frame 的全部 lot 使用同一个冻结 score snapshot；只有整步成功后，
  immutable `ServingQualityTracker` 才统一登记新 cross award 与实际
  `CROSS_ASSIGNED -> COLLECTED` 事件并推进 ledger version。

### 2.5 位置混淆与精确可行性的协调

论文的 region obfuscation 不能证明精确道路可行。为同时满足隐私和 deadline 保证，采用：

1. origin 独占精确位置。
2. origin 生成 obfuscated region descriptor。
3. candidate 只基于 descriptor 和自己的私有状态生成 sealed bid intent。
4. `SettlementUtils` 的 simulator truth kernel 在不泄露真值的前提下，以精确位置、canonical shadow route、容量和 deadline 复核候选，只返回 opaque eligibility/delta capability。
5. `Auction.py` 不接触 exact location/EV route，只在当前已验证的 opaque candidate intent 中计算 winner/payment。
6. `SettlementUtils` 根据 auction result 构造 atomic delta；commit 失败则回滚且任何 candidate 都不获得位置。
7. commit 成功后，`Environment` 才把 winner-only execution capability 交给内部 movement/dynamics；exact location 永不进入 auction server。

truth kernel 是仿真实现边界，不得在论文或代码注释中冒充现实密码学协议。

---

## 3. 精简后的目标目录

```text
.
├── config.py
├── utility.py
├── run_experiment.py
├── env/
│   ├── __init__.py
│   ├── Environment.py
│   ├── Domain.py
│   └── utils/
│       ├── __init__.py
│       ├── GraphUtils.py
│       ├── TaskUtils.py
│       ├── RouteUtils.py
│       ├── DynamicsUtils.py
│       ├── SettlementUtils.py
│       └── MetricUtils.py
├── baseline/
│   ├── __init__.py
│   └── Greedy.py
├── flta/
│   ├── __init__.py
│   ├── FLTA.py
│   ├── DDQN.py
│   ├── FederatedLearning.py
│   ├── Privacy.py
│   └── Auction.py
├── training/
│   ├── __init__.py
│   ├── Trainer.py
│   └── utils/
│       ├── __init__.py
│       └── ProgressUtils.py
├── benchmarks/
│   └── benchmark_environment.py
├── docs/
│   ├── 0726_update.md
│   └── simulation_environment.md
└── tests/
    ├── env/
    │   ├── conftest.py
    │   ├── test_domain_and_graph.py
    │   ├── test_task_partition.py
    │   ├── test_route_feasibility.py
    │   ├── test_station_and_vehicle_dynamics.py
    │   ├── test_environment_barriers.py
    │   └── test_privacy_boundary.py
    ├── baseline/
    │   └── test_greedy.py
    ├── flta/
    │   ├── test_ddqn.py
    │   ├── test_privacy_and_auction.py
    │   ├── test_federated_learning.py
    │   └── test_flta_integration.py
    ├── training/
    │   └── test_trainer_and_progress.py
    ├── e2e/
    │   └── test_multi_platform_training.py
    ├── test_config.py
    └── test_utility.py
```

与旧版计划的文件映射：

| 旧规划文件 | 新归属 |
|---|---|
| `env/models.py`、`env/contracts.py` | `env/Domain.py` |
| `env/clock.py`、`env/platform_env.py`、`env/simulation.py`、`env/factory.py` | `env/Environment.py` |
| `env/road_network.py`、`env/regions.py` | `env/utils/GraphUtils.py` |
| `env/datasets.py` | `env/utils/TaskUtils.py` |
| `env/feasibility.py`、`env/insertion.py` | `env/utils/RouteUtils.py` |
| `env/dynamics.py` | `env/utils/DynamicsUtils.py` |
| `env/settlement.py` | `env/utils/SettlementUtils.py` |
| `env/metrics.py` | `env/utils/MetricUtils.py` |

### 3.1 每个生产文件的职责

#### `env/Environment.py`

包含：

- `Environment`：唯一顶层环境 facade，负责 `from_config/reset/observe/step/done`。
- `PlatformEnvironment`：一个平台的私有动态状态容器。
- `GlobalClock`：唯一仿真时间。
- `Environment._prepare_decision_frame()`：私有方法，执行 release/expire 并构造同一 `(time, environment_frame)` 的 raw frozen observation。

只负责：

- 构建；
- barrier；
- 调用注入的 Protocol；
- 原子提交；
- movement；
- 返回结果。

禁止：

- 实现 Dijkstra；
- 写 bid/utility 公式；
- 写 DDQN tensor 逻辑；
- 写加密、masking；
- 直接 import `baseline`、`flta` 或 `training`。

#### `env/Domain.py`

集中领域 enum、frozen dataclass、event、snapshot、action/result 和 Protocol：

- `ParcelType`、`ParcelStatus`、`VehicleStatus`、`StopType`、`ParcelAction`；
- `Parcel`、`Vehicle`、`Station`、`RouteStop`；
- `PlatformObservation`、`ParcelDecisionObservation`、`PickupPlanningRequest`、
  `PolicyDecisionContext`；
- `PlatformActionBatch`、`LocalAssignmentProposal`；
- `PublicParcelDescriptor`、`OpaqueAuctionLot`、`ServingQualitySnapshot`；
- `SealedBidIntent`、`CandidatePrivateReceipt`、`CandidateIntentBundle`；
- `Assignment`、`SettlementLedger`、`JointStepResult`；
- `ParcelDecisionPolicy`、`LocalMatcher`、`ReleaseSanitizer`、`CrossBidder`、`Auctioneer`、`RoutePlanningService` Protocol。

`Domain.py` 只定义数据和契约，不实现算法。

最小 Protocol 签名和基数必须冻结为：

```python
class ParcelDecisionPolicy(Protocol):
    def decide(self, context: PolicyDecisionContext) -> PlatformActionBatch: ...


class RoutePlanningService(Protocol):
    platform_id: str

    def feasible_insertions(
        self,
        parcel: PickupPlanningRequest,
        own_planning_state: PlatformPlanningSnapshot,
    ) -> tuple[RouteInsertionOption, ...]: ...


class LocalMatcher(Protocol):
    def plan(
        self,
        local_actions: PlatformLocalActionView,
        own_shadow_state: PlatformPlanningSnapshot,
        planning: RoutePlanningService,
    ) -> tuple[LocalAssignmentProposal, ...]: ...


class ReleaseSanitizer(Protocol):
    platform_id: str

    def sanitize(
        self,
        own_release_view: OwnReleaseTruthView,
    ) -> tuple[PublicParcelDescriptor, ...]: ...


class CrossBidder(Protocol):
    platform_id: str

    def build_intents(
        self,
        public_snapshot: SanitizedPublicSnapshot,
        own_planning_state: PlatformPlanningSnapshot,
    ) -> tuple[CandidateIntentBundle, ...]: ...


class Auctioneer(Protocol):
    def settle(
        self,
        lots: tuple[OpaqueAuctionLot, ...],
        verified_opaque_intents: tuple[VerifiedSealedIntent, ...],
        serving_quality: ServingQualitySnapshot,
    ) -> tuple[OpaqueAuctionAward, ...]: ...
```

基数和隔离规则：

- `LocalMatcher`、`ReleaseSanitizer`、`CrossBidder` 都按 `platform_id` 注入；实现可以无状态，但调用时永远只收到该平台 snapshot。
- 全局只有一个 `Auctioneer`，只收到 truth kernel 已标记可行的 opaque/noisy intents。
- `ParcelDecisionPolicy` 由 Trainer 调用，不由 Environment 调用。
- `Auctioneer` 不接收 `Parcel`、`Vehicle`、exact coordinate、route 或 truth-store capability。
- `OpaqueAuctionLot` 只由 Environment 从已认证 descriptor 绑定 `(parcel_token, fare_amount, frame_id)`；`ServingQualitySnapshot` 只由 server ledger registry 构造。bidder 不得自报或覆盖 fare/quality。
- `CandidateIntentBundle.server_payload` 是可交给 Auctioneer 的 `SealedBidIntent`；`private_receipt` 保存计算 true private bid 所需的私有分量和候选引用。truth filter 得到 valid candidate count 后，SettlementUtils 才按 Eq. (2) 的单/多 candidate 分支计算 true private bid。receipt 只能由 owning platform/SettlementUtils 使用，禁止序列化或传入 Auctioneer。

#### `env/utils/GraphUtils.py`

包含：

- GraphML/road network 加载和 schema 校验；
- directed edge length 标准化；
- shortest path/distance cache；
- Region 构建与 node-to-region 索引；
- Station 生成、nearest reachable station 索引；
- landmark/可证明下界辅助结构。

#### `env/utils/TaskUtils.py`

保持为一个文件，对外只提供四组紧凑接口：

```python
def read_canonical_orders(...) -> tuple[CanonicalOrder, ...]: ...
def build_partition_manifest(...) -> PartitionManifest: ...
def materialize_parcels(...) -> tuple[Parcel, ...]: ...

class ArrivalStream:
    @classmethod
    def from_parcels(cls, parcels: tuple[Parcel, ...]) -> "ArrivalStream": ...

    def release_through(self, current_time_s: int) -> ReleasedParcelBatch: ...
```

- `read_canonical_orders` 负责成都七列 schema、CRS 转换、语义 hash、去重和
  时间窗口过滤；不解释 `end_ts`（`trip_end`）。
- `build_partition_manifest` 从统一候选池做全局无放回划分、独立 platform/region
  随机数流、数量/稀疏性校验，并持久化唯一全局 manifest；不同平台的 active-region
  集合可以重叠，canonical order ownership 不可重叠。
- `materialize_parcels` 在 manifest 冻结后，以纯函数生成 pickup deadline，
  将 drop-off 映射到目的地 Region 的 station 和
  `(station_id, origin_platform_id)` queue。
- `ArrivalStream` 是全局稳定有序流；单一 cursor 保证初始化和后续 step 不重复释放。
- 解析、hash、采样等辅助函数保持为本文件私有实现，不再拆分数据子包。

不得处理匹配、路线或 reward。

#### `env/utils/RouteUtils.py`

包含：

- `RouteProjector`；
- `FeasibilityChecker`；
- `InsertionPlanner`；
- `RoutePlanningService` 实现；
- active-leg lock、capacity、deadline、service-radius 检查。

规划函数必须无副作用，输出 proposal 和证据。

#### `env/utils/DynamicsUtils.py`

包含：

- `StationInventory`；
- `StationDispatcher`；
- `VehicleDynamics`；
- FCFS 装载；
- EV 精确 movement；
- pickup/drop-off 完成；
- return-to-nearest-station；
- station unload/load/depart 原子事务。

不得执行 auction 或 RL。

#### `env/utils/SettlementUtils.py`

包含：

- local proposal 冲突解决；
- truth-kernel cross feasibility；
- canonical shadow route；
- stale proposal 重验证；
- assignment 原子 commit；
- lifecycle、route、capacity、ledger 一致性检查。

不得包含具体 DDQN、auction 公式或 privacy 算法。

#### `env/utils/MetricUtils.py`

包含只读事件消费和指标聚合：

- 完成数、过期数、等待时间；
- local/cross utility；
- origin/winner utility；
- auction welfare；
- capacity、deadline 和 lifecycle invariant counters。

不得回写环境，也不得自行打印终端。
privacy/FL round audit 分别留在 `Privacy.py`、`FederatedLearning.py` 和 `Trainer.py`，避免 `env/` 反向依赖算法层。

#### `baseline/Greedy.py`

实现公开 Protocol：

- 对每个 pickup 比较当前可行 local proposal 的净效用；
- local 可行且满足贪心阈值时选 `LOCAL`；
- 否则按配置选择 `WAIT` 或 `RELEASE`；
- 使用同一 `RoutePlanningService`，不得读环境内部对象；
- tie-break 全部稳定化。

#### `flta/DDQN.py`

包含：

- `PrivateDDQNAgent`；
- online Q network；
- target Q network；
- 每平台独立 replay buffer；
- epsilon-greedy；
- action mask；
- Double-DQN update；
- checkpoint state。

不得包含 auction、pairwise mask 或环境推进。

#### `flta/FederatedLearning.py`

包含：

- `CrossValueNetwork`：shared backbone + private calibration head；
- `FederatedClient`；
- `FederatedServer`；
- round/version/participant 校验；
- weighted aggregation；
- adaptive fusion；
- federated knowledge embedding 生成。

不得读取其他平台原始数据。

#### `flta/Privacy.py`

包含：

- deadline-aware L2LSH location obfuscation；
- paper-compatible MD5 signature；
- DP bid component sanitizer；
- pairwise PRG masker；
- private DP query nonce/domain separation；
- client-only pairwise shared-key derivation；
- privacy accountant/audit record。

MD5 仅用于论文兼容摘要，不标注为现代加密。

#### `flta/Auction.py`

包含：

- `PaperAuctioneer`；
- candidate collection barrier；
- 仅用已加噪分量、fare 和 public serving-quality score 重建 Eq. (17) bid；
- opaque verified intent 排序；
- lowest-bid winner；
- reverse Vickrey payment；
- zero/single/multiple bidder 规则；
- auction result attribution。

实现 `Auctioneer` Protocol，只处理 opaque/noisy scalar 与 token；不执行 truth validation、canonical route planning、atomic commit 或 exact-location grant，也不持有全局可变环境对象。

#### `flta/FLTA.py`

方法 facade，负责组合：

```text
Private DDQN
+ CrossValue federated knowledge
+ Location privacy
+ DP auction
```

不复制底层算法。

#### `training/Trainer.py`

包含：

- `MultiPlatformTrainer`；
- 所有平台的同步 action collection；
- transition enqueue barrier；
- 各平台独立 local update；
- federation schedule；
- checkpoint/evaluation；
- reproducibility manifest。

#### `training/utils/ProgressUtils.py`

包含唯一 `TerminalProgress`。只有 `Trainer` 可以创建和更新它。

### 3.2 Protocol 与具体实现映射

| Protocol | Greedy/通用路径 | FLTA 路径 |
|---|---|---|
| `ParcelDecisionPolicy` | `baseline.Greedy.GreedyParcelPolicy` | `flta.DDQN.PrivateDDQNAgent` |
| `LocalMatcher` | `baseline.Greedy.GreedyLocalMatcher` | 首版复用同一 `GreedyLocalMatcher`，后续可替换 |
| `ReleaseSanitizer` | 复现实验也使用 `flta.Privacy.PaperReleaseSanitizer`；非隐私消融使用显式 `RegionOnlySanitizer` | 每平台一个 `PaperReleaseSanitizer` |
| `CrossBidder` | 使用同一 paper auction bidder，保证只比较决策算法 | 每平台一个 `flta.Privacy.PaperCrossBidder` |
| `Auctioneer` | `flta.Auction.PaperAuctioneer` | `flta.Auction.PaperAuctioneer` |
| `RoutePlanningService` | `env.utils.RouteUtils.RoutePlanningServiceImpl` | 同一实现 |

Greedy baseline 只替换 `ParcelDecisionPolicy/LocalMatcher`，默认使用与 FLTA 相同的 auction 环境；否则比较结果会同时混入不同机制。

### 3.3 单向依赖

```text
config.py + utility.py + env/Domain.py
                 ↓
              env/utils/*
                 ↓
          env/Environment.py
                 ↑
        injected Protocol implementations
          ↙                    ↘
 baseline/Greedy.py          flta/*
                                ↑
                         training/Trainer.py
```

强制规则：

- 任一 `env/utils/*` 不得 import `Environment`。
- `env/` 不得 import `baseline/`、`flta/`、`training/`。
- `flta/` 不得直接访问 `PlatformEnvironment.__dict__` 或 truth store。
- 所有算法只通过 `Domain.py` 的 frozen snapshot、Protocol 和 planning service 工作。
- 不同时保留 `environment.py`/`Environment.py` 大小写别名；Linux 下严格使用计划名称。

---

## 4. 唯一配置源 `config.py`

所有实验可变参数进入带注释的 frozen dataclass，不再由 JSON、magic number 和函数默认值多头定义。

建议配置树：

```python
@dataclass(frozen=True)
class PathConfig: ...

@dataclass(frozen=True)
class GraphConfig: ...

@dataclass(frozen=True)
class RegionConfig: ...

@dataclass(frozen=True)
class StationConfig: ...

@dataclass(frozen=True)
class DatasetConfig: ...

@dataclass(frozen=True)
class ParcelConfig: ...

@dataclass(frozen=True)
class EVConfig: ...

@dataclass(frozen=True)
class RoutingConfig: ...

@dataclass(frozen=True)
class GreedyConfig: ...

@dataclass(frozen=True)
class SimulationConfig: ...

@dataclass(frozen=True)
class RewardConfig: ...

@dataclass(frozen=True)
class AuctionConfig: ...

@dataclass(frozen=True)
class PrivacyConfig: ...

@dataclass(frozen=True)
class DDQNConfig: ...

@dataclass(frozen=True)
class FederatedConfig: ...

@dataclass(frozen=True)
class TrainingConfig: ...

@dataclass(frozen=True)
class ProgressConfig: ...

@dataclass(frozen=True)
class ExperimentConfig:
    paths: PathConfig
    graph: GraphConfig
    regions: RegionConfig
    stations: StationConfig
    dataset: DatasetConfig
    parcel: ParcelConfig
    ev: EVConfig
    routing: RoutingConfig
    greedy: GreedyConfig
    simulation: SimulationConfig
    reward: RewardConfig
    auction: AuctionConfig
    privacy: PrivacyConfig
    ddqn: DDQNConfig
    federated: FederatedConfig
    training: TrainingConfig
    progress: ProgressConfig

    def validate(self) -> None: ...
```

必须集中定义并注释的关键变量：

- Region 数量、边界、生成 seed；
- station 数量/生成方式；
- `platform_num`；
- 每平台 pickup/drop-off 数量和 active region 数；
- 成都订单 schema、source/graph CRS 和唯一允许的坐标转换；
- EV 数量、速度、容量、service radius、drop-off load target；
- step/start/end time；
- pickup deadline 生成范围；
- 图 cache 和 candidate 上限；
- Greedy 的最小 local 净效用与 WAIT/RELEASE deadline-slack 阈值；
- auction `f_b / mu / alpha / beta / serving-quality window / cold-start score`；
- DP `epsilon_a / sensitivity / private RNG key reference / query nonce schema`；
- LSH `hash_count / bucket_width / landmark_count / location_obfuscation_time_threshold_s`；
- DDQN hidden dims、gamma、learning rate、batch size、buffer size、epsilon schedule、target sync；
- FL local episodes、round interval（首版按 episode boundary）、shared dimension、fusion beta/delta、
  participant set、secure-aggregation toggle、minimum nonzero contributors、
  int64 finite-ring quantization scale、pairwise-key provider；
- reward 的 `local_conflict / expiry / terminal_unserved` penalty 和归一化尺度；
- tqdm enable/mininterval；`dynamic_ncols=True` 是固定 UX 规则，不作为实验变量；
- master seed、checkpoint/evaluation interval。

`validate()` 至少检查：

- 正数、非负数和概率范围；
- `platform_num >= 2`；
- `0 < epsilon_a`；
- `0 <= gamma <= 1`；
- `start_time_s < end_time_s`；
- deadline 范围合法；
- 容量和 load target 合法；
- 各 seed domain 不复用；
- 成都订单 schema 固定为七列，source/graph CRS 与转换组合受支持；
- 生产模式不得把 pairwise shared secret 或 DP private RNG key 写入配置快照、manifest 或日志；
- FL participant 与 platform ID 一致；
- 数据请求量不超过互斥数据池；
- 路径存在性和输出目录可创建性。

---

## 5. 唯一公式源 `utility.py`

所有论文公式、DDQN target、联邦权重、adaptive fusion 和 reward 分解以纯函数实现；调用方不得复制公式。

### 5.1 公式接口

```python
def travel_cost(extra_distance_km: float, cost_per_km: float) -> float: ...

def local_net_utility(
    fare_amount: float,
    extra_distance_km: float,
    cost_per_km: float,
) -> float: ...

def potential_service_quality(
    available_evs_in_region: int,
    total_available_evs: int,
) -> float: ...

def paper_private_bid(
    basic_fare_amount: float,
    revenue_sharing_ratio: float,
    parcel_fare_amount: float,
    true_potential_component: float,
    true_beta: float,
    public_historical_quality_score: float,
    valid_candidate_count: int,
) -> float: ...

def laplace_scale(sensitivity: float, epsilon: float) -> float: ...

def paper_dp_bid(
    basic_fare_amount: float,
    revenue_sharing_ratio: float,
    parcel_fare_amount: float,
    noisy_potential_component: float,
    noisy_beta: float,
    public_historical_quality_score: float,
) -> float: ...

def reverse_vickrey_payment(
    sorted_valid_bid_amounts: Sequence[float],
) -> float: ...

def origin_platform_utility(
    fare_amount: float,
    noisy_payment_amount: float,
) -> float: ...

def winning_platform_utility(
    noisy_payment_amount: float,
    true_private_bid_amount: float,
) -> float: ...

def auction_social_welfare(
    fare_amount: float,
    true_private_bid_amount: float,
) -> float: ...

def double_dqn_target(
    reward: Tensor,
    done: Tensor,
    gamma: float,
    online_next_q: Tensor,
    target_next_q: Tensor,
    next_action_mask: Tensor,
) -> Tensor: ...

def federated_sample_weight(local_sample_count: int, total_sample_count: int) -> float: ...

def adaptive_fusion_weight(parameter_distance: float, beta: float, delta: float) -> float: ...

def decision_attributable_reward(...) -> float: ...

def normalize_decision_reward(
    raw_reward_amount: float,
    normalization_scale: float,
) -> float: ...

def decision_attributable_ledger_total(
    ledger_delta: PlatformLedgerDelta,
) -> float: ...

def nondecision_ledger_total(ledger_delta: PlatformLedgerDelta) -> float: ...

def platform_ledger_total(ledger_delta: PlatformLedgerDelta) -> float: ...
```

`paper_private_bid` 的敏感分量固定为 `A = alpha * xi` 与 `B = beta`；
多 candidate 使用 `f_b + (A + B * xi_bar) * mu * fare`，单 candidate
使用项目边界规则 `f_b + mu * fare`。不得把已经乘过 `xi_bar` 的值再次作为
`true_beta` 传入。

项目对 potential quality 的首版操作化定义是：

```text
potential_service_quality
= available_cross_capable_evs_in_obfuscated_region
 / max(1, total_cross_capable_evs_of_platform)
```

这是项目扩展，不是论文给出的显式公式。`serving_historical_quality` 使用第 2.4 节 server-visible score；`origin_release_success_rate` 只进入 origin 自己的 history/FL 输入，二者不得混用。

### 5.2 公式来源与偏差台账

| 计算 | 口径 | 来源 |
|---|---|---|
| local utility | `fare - theta * extra_distance` | Paper Eq. (1) 及其后的 edge-weight 定义 |
| potential quality | obfuscated Region 中 cross-capable EV 占本平台 cross-capable EV 比例 | 项目操作化定义；论文只说明依赖当前 EV 空间分布 |
| private bid | 单 candidate：`f_b + mu*f`；多 candidate：`f_b + (alpha*xi + beta*xi_bar)*mu*f` | Paper Eq. (2) |
| DP components | 每个敏感分量加 `Lap(Delta/epsilon_a)` | Paper Eq. (16) |
| DP bid | `f_b + (A_tilde + B_tilde*xi_bar)*mu*f` | Paper Eq. (17) |
| winner | 当前有效候选中的最低扰动 bid | Paper Algorithm 3 的实际语义 |
| multi-bidder payment | 第二低扰动 bid | Paper Eq. (3) |
| single-bidder winner/payment | 仍按 Eq. (17) 形成 noisy bid，并以自身 noisy bid 支付 | 完整项目约定；论文 Eq. (2)/(3) 未闭合该组合 |
| origin utility | `fare - payment` | Paper Eq. (4) 后定义 |
| winner utility | `noisy_payment - true_private_bid` | Paper Eq. (4) 后定义；项目显式区分 true/noisy bid |
| welfare | `fare - true_private_bid` | Paper Eq. (4) |
| adaptive fusion | Eq. (13) 的 sigmoid 数值形式 | 论文用于 Actor；本项目迁移到 cross-value shared backbone |
| pairwise mask | 两两 PRG 正负 mask | Paper Eq. (14)；私密 key 协议由项目补全 |
| weighted-before-mask | `sample_count * delta` 后再 mask | 项目为 weighted secure aggregation 的协议补全 |
| truth eligibility | exact route/capacity/deadline 过滤后再 auction | 项目扩展，会改变 candidate set/winner/payment |
| DDQN target | online argmax、target evaluate | 项目扩展 |
| 三动作 reward | 仅 decision-attributable ledger | 项目扩展 |

truth-kernel eligibility 与 platform/EV 联合选择不是论文原机制，因此论文 Theorem 2 关于 truthfulness、individual rationality 和 profitability 的结论不能自动继承。实验报告只能陈述已测试的运行性质，除非另行给出修改后机制证明。

Adaptive fusion 必须按以下公式实现：

```text
distance_i = ||theta_i^r - theta_g^r||_2
alpha_i = 1 / (1 + exp(beta * (distance_i - delta)))
theta_i^(r+1)
= (1 - alpha_i) * theta_i^(local,end)
+ alpha_i * theta_g^(r+1)
```

其中论文作用对象是 Actor，本项目作用对象为 cross-value shared backbone。`distance == delta` 时 `alpha_i == 0.5`；`beta > 0` 时距离越大，global fusion weight 越小。

### 5.3 Reward 冻结规则

平台 step ledger：

```text
delta_platform_utility
= local assignment utility
+ origin cross utility
+ serving cross utility
+ drop-off operational utility（若配置启用）
+ expiry_penalty_amount
+ local_conflict_penalty_amount
+ terminal_unserved_penalty_amount
```

三个 `*_penalty_amount` 字段保存已经带符号的非正数；ledger 直接相加，
禁止再次取负而把 penalty 变成正奖励。

每个 pickup 决策产生一条 transition。首版 reward 分解：

1. `LOCAL` 成功：该 parcel 的 local net utility。
2. `RELEASE` 成功：该 parcel 的 origin utility。
3. `WAIT_CONTINUES / NO_VALID_BIDDER / PRIVACY_ENCODING_FAILED`：即时 0，parcel 继续等待。
4. `LOCAL_RESOURCE_CONFLICT`：计配置的 `local_conflict_penalty_amount`，parcel 继续等待。
5. malformed、stale、duplicate、跨 frame/platform action 是调用契约错误：整个 step 在 commit 前失败，不推进世界，也不写 replay；不得把程序错误转换成 RL penalty。
6. 下一 decision boundary 过期时，`expiry_penalty_amount` 回填到导致该状态的上一条 pending transition；不得为 `EXPIRED` parcel 伪造新 action。
7. episode 在 parcel deadline 前结束而 parcel 仍 `WAITING` 时，把 `terminal_unserved_penalty_amount <= 0` 写入它的最后一条 pending transition并令 `done=True`；没有任何历史 action 的 terminal parcel 只进 metrics，不伪造 transition。
8. serving utility、drop-off utility 等没有对应三动作因果归属的收益只进入 nondecision ledger/metrics，不均摊到无关 parcel transition。
9. `sum(decision rewards) == decision-attributable ledger`；再加 `nondecision residual` 后才等于完整 platform ledger。

必须使用显式 `DecisionOutcomeCode`，至少包含：

```text
LOCAL_COMMITTED
CROSS_COMMITTED
WAIT_CONTINUES
NO_VALID_BIDDER
PRIVACY_ENCODING_FAILED
LOCAL_RESOURCE_CONFLICT
EXPIRED
TERMINAL_UNSERVED
```

同一个 parcel/frame 只能有一个 outcome code，避免“无 bidder”和“冲突失败”重复计 reward。

在实现 DDQN 前，必须用手算 fixture 冻结每个分量、正负号、发生时刻和归一化；不得在 Trainer 中临时添加 reward。

---

## 6. 环境主接口和同步 step

### 6.1 主接口

```python
class Environment:
    @classmethod
    def from_config(
        cls,
        config: ExperimentConfig,
        local_matchers: Mapping[str, LocalMatcher],
        release_sanitizers: Mapping[str, ReleaseSanitizer],
        cross_bidders: Mapping[str, CrossBidder],
        auctioneer: Auctioneer,
    ) -> "Environment": ...

    def reset(
        self,
        seed: int | None = None,
    ) -> Mapping[str, PlatformObservation]: ...

    def step(
        self,
        actions: Mapping[str, PlatformActionBatch],
    ) -> JointStepResult: ...

    @property
    def done(self) -> bool: ...
```

`reset()` 和 `JointStepResult.next_platform_observations` 只返回环境 raw observation。Environment 不持有模型、embedding、federated round 或 model version。

环境 observation/action 携带：

```text
environment_id
episode_id
decision_frame_id
current_time_s
platform_id
```

Trainer 在环境外构造：

```python
@dataclass(frozen=True)
class PolicyDecisionContext:
    raw_environment_observation: PlatformObservation
    own_release_history: OwnReleaseHistory
    federated_knowledge: FrozenFederatedKnowledgeBatch
```

`FrozenFederatedKnowledgeBatch` 绑定 `frame/platform/round/model version`，
并以不可变 `Mapping[parcel_id, FrozenFederatedEmbedding]` 精确覆盖本平台当步
全部 waiting pickup。不同包裹的 authorized features 不得共用一个 batch 级
embedding；空任务平台仍保留 round/model version 以参加 Trainer barrier。

Environment 只校验 platform 集合和 environment frame；Trainer/FLTA 校验同一步所有 policy context 的 FL round/version。过期、跨 frame、跨 platform 或混合 policy version 的 action 必须在各自责任层拒绝，不能自动修正。

### 6.2 reset 初始化顺序

```text
加载一次 road network
→ 构建一次 Regions/Stations/index/cache
→ 加载、CRS 转换并去重一次统一订单源
→ 全局无放回划分并冻结唯一 PartitionManifest
→ 划分后 materialize pickup/drop-off，构建唯一全局 ArrivalStream
→ 构建 N 个 PlatformEnvironment
→ 为每个平台用独立 RNG 生成 EV
→ 构建 GlobalClock
→ 释放 arrival_time_s <= start_time_s 的任务一次
→ 初始 EV 执行 station load/depart
→ 固化 release cursor
→ _prepare_decision_frame(start_time_s)
→ 返回首个 raw frozen observations
```

`_prepare_decision_frame(t)` 的唯一顺序：

```text
release arrival_time_s <= t 且 cursor 尚未处理的任务
→ 将 deadline_s < t 的未分配 pickup 标为 EXPIRED
→ 将 expiry/release event 写入本次 boundary result
→ 冻结 raw observation 和 decision_frame_id
```

它只在 `reset()` 和上一 `step()` 尾部调用。不得在已经收到当前 frame action 后再次 release 或重新生成 observation。

### 6.3 一个 step 的强制时序

一个 step 的决策时刻为 `t`，movement 覆盖：

```text
(t, min(t + step_size_s, end_time_s)]
```

在进入 `Environment.step()` 前，当前 raw observation 已由上一次 `_prepare_decision_frame(t)` 冻结。Trainer 先在环境外执行：

```text
raw environment observations
→ 组合 frozen own history + fixed FL knowledge version
→ N 个私有 policy 同时输出 LOCAL/WAIT/RELEASE
→ 收齐完整 PlatformActionBatch
```

模型在 action collection 前后不变由 Trainer 保证；Environment 尚未被调用，因此 world 也不变。

`Environment.step(actions_for_current_frame)` 的完整时序：

```text
0. Validate current action barrier
   - platform ID 集合必须精确等于本环境 platform set。
   - 每个 action 的 environment/episode/frame/time 必须匹配当前冻结 frame。
   - 只验证和复制 intent；此阶段不修改 canonical world。

1. Private local provisional planning
   - WAIT 留在 origin backlog。
   - LOCAL 交给该平台 LocalMatcher，在私有 shadow state 上规划。
   - RELEASE 只生成 privacy gateway 输入。
   - LOCAL 失败留 backlog，不自动 RELEASE。

2. Public descriptor barrier
   - 仅合并全部显式 RELEASE。
   - origin 运行 location obfuscation。
   - 所有 candidate 收到内容相同的 sanitized public snapshot。
   - exact location 不进入 snapshot。

3. Simultaneous sealed bid collection
   - 每个非 origin active platform 的 CrossBidder 只结合 sanitized descriptor 和自己的私有状态。
   - 首版没有第二个 RL action；满足静态参与条件的 candidate 自动形成 intent。
   - candidate 本地计算 sensitive bid components 并加独立 Laplace noise。
   - Environment 将 bundle 拆成 server-facing noisy payload 与 platform-private receipt；
     true private bid components/候选 EV 引用只留在 private receipt。
   - origin intent 必须拒绝。
   - 收齐本轮 sealed intents 前不得产生 winner。

4. Truth validation and opaque auction
   - public parcel 按 (deadline_s, arrival_time_s, parcel_id) 稳定结算。
   - SettlementUtils truth kernel 用 exact coordinate 和 canonical shadow route 复核 eligibility，
     且 eligibility 计算不得读取或排序 noisy bid。
   - 每处理一个 parcel 都重新验证容量、deadline 和现有 route。
   - 只把 trusted OpaqueAuctionLot、ledger-derived ServingQualitySnapshot
     和 verified opaque/noisy intents 交给 Auctioneer。
   - Auctioneer 在有效集合中取 lowest noisy bid。
   - 多 bidder 取第二低 noisy payment；单 bidder 取自身 noisy bid；零 bidder 返回 origin backlog。
   - 最低 noisy bidder 不可行时，先过滤，再在剩余有效集合重新计算 winner/payment。

5. Atomic commit and winner capability
   - SettlementUtils 根据 opaque award 构造 local/cross atomic delta。
   - local 与 cross assignment 一次写入真实 lifecycle、route、capacity 和 ledger。
   - 一个 parcel 最多 commit 一次。
   - winner utility 由 SettlementUtils 使用 winner private receipt 与 valid candidate count
     计算 true private bid 后得到；Auctioneer 永远看不到该值。
   - commit 失败时完整 rollback，任何 candidate 均不得获得 exact location。
   - commit 成功后，Environment 才把 winner-only exact-location execution capability
     交给内部 Dynamics；该 capability 不进入 Auctioneer 或 policy result。

6. Movement
   - 所有 EV 推进到 clamped target time。
   - 处理 drop-off、pickup、return 和 station 原子事务。
   - station 无货仍立即出站，后续到货不 wake。

7. Result attribution
   - origin 只收到自己的 parcel 结果和 origin utility。
   - serving platform 只收到自己的 assignment 与 winner utility。
   - 任何平台不接收其他平台原始 action、bid 或 route。

8. Advance and prepare next frame
    - 全部结算和 movement 后才推进 GlobalClock 到 t_next。
    - 调用 _prepare_decision_frame(t_next)：先 release/expire，再冻结 next raw observations。
    - 时刻 t_next 已完成 StationArrived 原子事务的 EV 不得追溯装载此时才 release 的 drop-off。
    - JointStepResult 明确返回 next_platform_observations 和 boundary expiry events。
    - 禁止把半结算状态写进 replay。
```

### 6.4 确定性顺序

以下规则不是实验旋钮：

- waiting pickup 决策顺序：`(deadline_s, arrival_time_s, parcel_id)`。
- station queue：`(arrival_time_s, parcel_id)`。
- station 同时到达 EV：`(station_arrival_time_s, vehicle_id)`。
- public settlement：`(deadline_s, arrival_time_s, parcel_id)`。
- 相同距离/bid/deadline：使用稳定的 `platform_id / vehicle_id / parcel_id` 字典序。
- 反转 platform mapping 的遍历顺序不得改变结果。

---

## 7. DDQN 设计

### 7.1 每个平台完全私有的对象

每个平台分别拥有：

- online Q network；
- target Q network；
- optimizer；
- replay buffer；
- epsilon schedule；
- exploration RNG；
- checkpoint；
- local normalization statistics；
- private local encoder/Q head。

禁止对象 alias，禁止把所有平台 transition 放入同一 replay。

### 7.2 网络输入与输出

推荐双分支：

```text
z_local = LocalEncoder_i(local_observation, own_release_history)
z_fed   = stop_gradient(
            FederatedClient_i.encode(
              authorized_features,
              frozen_behavior_version
            )
          )
Q_i     = PrivateQHead_i(concat(z_local, z_fed))
```

输出固定为三个 Q value：

```text
Q(LOCAL), Q(WAIT), Q(RELEASE)
```

DDQN 本地策略只接收本平台 observation。`z_fed` 是 learned knowledge，不包含其他平台当步原始状态。

首个生产 feature schema 冻结为：

- private local encoder 使用本包裹的 time/fare/capacity、本平台 backlog/fleet/
  load/route/station queue，以及从同一 frozen snapshot 只读计算的 directed
  nearest distance、可行 EV 比例、最小 exact insertion extra distance 和
  deadline slack；不足 `local_feature_dim` 的尾部显式补零；
- federated authorized encoder 只使用当前全局时钟位置、按
  `parcel.pickup_fare_amount` 归一的 fare、本平台 backlog/idle/spare
  capacity/station queue 和 own-release history；
- authorized encoder 不接收 all-platform mapping，也不使用 exact
  coordinate/node/region、parcel deadline 或其他平台状态。策略决策前不得调用
  release sanitizer，因此 WAIT/LOCAL 不会推进 location-obfuscation query；
- 每个平台 encoder 对象不得 alias；基础字段数超过配置维度时必须拒绝，不能
  截断。

梯度所有权冻结为：

- DDQN loss 只更新该平台 `LocalEncoder_i + PrivateQHead_i`。
- DDQN backward 不得更新 cross-value shared backbone/private calibration head。
- cross-value outcome/value loss 只更新该平台 federated client working copy/private head，不得更新 DDQN。
- replay 中的 embedding 与 model version 是行为时冻结值，不得重算覆盖。

### 7.3 Double-DQN target

```text
a* = argmax_a Q_online(s', a) over legal next actions
y  = r + gamma * (1 - done) * Q_target(s', a*)
```

使用 Huber loss，target 分支无梯度。先采用 uniform replay；不在首版增加 prioritized replay。

### 7.4 Replay schema

```python
@dataclass(frozen=True)
class DDQNTransition:
    platform_id: str
    parcel_id: str
    local_observation: ...
    own_release_history: ...
    federated_embedding: ...
    action: ParcelAction
    reward_amount: float
    next_local_observation: ...
    next_own_release_history: ...
    next_federated_embedding: ...
    done: bool
    action_mask: ...
    next_action_mask: ...
    environment_time_s: int
    decision_frame_id: str
    behavior_federated_round_id: int
    behavior_federated_model_version: int
```

版本规则：

- 首版只在 episode/reset boundary 激活新 federated version；整个 episode 使用同一 behavior version。
- 所有非 terminal transition 的 `s`、真实下一 action state `s'` 使用同一 FL version。
- step 中途不得 federation。
- 历史 transition 使用当时冻结的 embedding，不用当前模型重算并覆盖。
- replay 可限制最大 FL version age；淘汰规则必须配置化并记录。
- terminal/expired parcel 必须 flush pending transition。

`done` 以 parcel decision episode 定义：

- `LOCAL_ASSIGNED / CROSS_ASSIGNED / EXPIRED / simulation terminal`：`done=True`。
- `WAIT / LOCAL conflict / RELEASE no-winner`：`done=False`。
- assignment 后该 parcel 不再有三动作决策，不等待 `COLLECTED/UNLOADED` 才终止。
- 下一 boundary 过期时，将 penalty 写入上一条 pending transition，再以 `EXPIRED` next state 完成它。
- simulation terminal 时，将 `terminal_unserved_penalty_amount` 写入仍 waiting parcel 的最后 pending transition并完成；不得以零成本丢弃。

### 7.5 更新 barrier

```text
所有平台 action 已收齐
→ Environment 完整 step
→ 所有平台 transition 全部 enqueue
→ P1...PN 分别 local optimize
→ episode terminal 时 flush pending transitions
→ 若到 federation episode interval，再进入 FL round
→ 新 federated version 只在下一 reset 后激活
```

P1 的本地梯度更新在 federation 前不得改变 P2 的任何参数。

---

## 8. 联邦 cross-value learning

### 8.1 联邦对象

联邦学习的对象是跨平台结果/价值知识的 shared backbone，不是完整 DDQN。

本地训练样本只来自该平台自己的 `RELEASE` 历史，例如：

```text
(authorized parcel/region/time features,
 own release-history context)
→ (matched?,
   origin utility,
   clearing payment,
   waiting/delay outcome,
   normalized discounted cross return,
   normalized release-value/policy change)
```

平台可以知道自己的 release 结果，但看不到具体由哪家平台的哪辆 EV、哪条路线造成结果。
绝对 Q value 和 raw policy vector 不上传；标准化 value/policy-change 只作为本地辅助 target，server 仍只接收 masked model update。

首版 cross-value target 固定为 6 个命名量：`matched`、normalized
`origin_utility / clearing_payment / waiting_delay / cross_return /
policy_change`。共享 backbone 产生 latent，平台私有 calibration head 输出
上述 6 项；本地 loss 使用 matched logit 的 BCE 与其余 5 项的 SmoothL1
之和。该 loss 是项目操作化定义，不冒充论文公式。

客户端模型状态明确分成 active behavior、round working 与 staged
personalized 三份物理独立对象。round 内训练和收到 broadcast 都不得改写
active behavior；只有下一 episode/reset boundary 才激活 staged model。
all-zero sample round 只消费 round ID，不生成 staged model，也不递增 model
version。

### 8.2 一个 federation round

```text
1. 固定 participant_set、logical round_id、base_model_version 与本次唯一
   public `round_nonce`。nonce 由本次进程执行期新生成的 OS-random execution
   nonce 与单调递增 attempt counter 共同构成；每次 checkpoint restore 必须
   轮换新的 execution nonce，不得恢复旧前缀用于派生 mask。
2. 每个平台持久保存上一轮 personalized behavior backbone theta_i^r，
   并从 theta_i^r 创建本轮 federation working copy。
3. 使用本轮自己的有效 cross sample 训练 working shared backbone + private head，
   得到 theta_i^(local,end)。
4. 每个平台先只提交 exact-schema readiness：
   `platform_id / round_id / base_model_version / round_nonce /
   quantization_scale / sample_count`；
   此阶段不得派生 mask，也不得创建或发送 tensor payload。
5. server 在 upload 前验证完整固定 cohort、逐平台 metadata/sample count 与
   `secure_min_contributors`。若 `0 < nonzero_contributors < threshold`，
   attempt 立即 abort，客户端恢复训练前 optimizer/model binding，Trainer 保留
   cross samples 供后续 round 重试；server 从未收到本次 masked tensor。
6. 初始 broadcast 携带 server 的 Ed25519 public verification key；每个
   `FederatedRoundSpec` 对 round/base/nonce/quantization scale/cohort 与 upload
   commitment 做签名，客户端在创建 working copy 前验证 provenance。
   `begin_round` 时 server 已公开本 attempt 随机 upload token 的
   domain-separated SHA-256 commitment。preflight 通过后 server 才返回不携带
   各平台 count/raw value 的 count-free bearer authorization/token；客户端在
   PRG 调用前验证 token、commitment 与 signed active spec 完整匹配。
   authorization 禁止序列化和明文 repr。
7. 为使 server 端更新有共同参考点，平台形成
   delta_i = theta_i^(local,end) - theta_g^r。
8. 先计算 u_i = sample_count_i * delta_i，再用配置的统一 scale 执行
   round-to-nearest 定点量化 `q_i = Q_scale(u_i)`；越过按 participant count
   推导的安全 int64 bound 时 fail closed，禁止 clip/wrap raw update。
9. 获得 authorization 后才在 `Z/(2^64 Z)` 上对 q_i 加 Eq. (14) pairwise
   full-ring masks。
10. server 只收 masked payload、sample_count 和 round metadata；每个平台
    sample_count 必须逐项等于已通过 preflight 的 snapshot。
11. participant 缺失、重复、stale/future version/nonce、shape/dtype 不一致则
   本次 attempt 原子失败；不推进 committed round/model version。retry 使用同一
   logical round/base version，但必须使用全新的 `round_nonce`，旧 nonce 永久拒绝。
12. 若 total_sample_count == 0，preflight 允许完整 cohort 上传纯 mask；server
    仍先验证所有纯 mask 逐 tensor 抵消，再执行
   no-op；不除零、不递增 model version。
13. aggregate 内的 contributor 阈值复查仅是 defense-in-depth；真正避免
    honest-but-curious server 先观察到单方 payload 的边界是步骤 4–6 的
    upload-before preflight。
14. 否则先在有限环内令 masks 精确抵消，再安全解码并计算：

    delta_g ~= Q_scale^-1(sum(q_i)) / sum(sample_count_i)
    theta_g^(r+1) = theta_g^r + delta_g

15. server 广播绑定 accepted `round_nonce` 的新 shared backbone/version。
16. distance_i 固定使用训练前的
    ||theta_i^r - theta_g^r||_2；
    客户端按 Eq. (13) 将 theta_i^(local,end) 与 theta_g^(r+1) 自适应融合，
    得到并持久化 theta_i^(r+1)。
17. 新 personalized behavior backbone 在下一 episode reset 才生效。
```

无本地样本的平台：

- 仍在固定 participant set 中提交 masked zero update 和 `sample_count=0`；
- 不得直接退出，否则 pairwise masks 无法抵消。

### 8.3 Pairwise masking 边界

论文 Eq. (14) 的 mask：

```text
u_i = sample_count_i * delta_i
q_i = Q_scale(u_i)

masked_q_i
= q_i
+ sum(PRG_full_ring(K_ij, round/version/nonce/scale/tensor/domain), j < i)
- sum(PRG_full_ring(K_ij, round/version/nonce/scale/tensor/domain), j > i)
  mod 2^64
```

每个 `FederatedClient` 注入 client-only `PairwiseKeyProvider`：

```python
class PairwiseKeyProvider(Protocol):
    def derive_mask(
        self,
        peer_platform_id: str,
        round_id: int,
        base_model_version: int,
        round_nonce: str,
        quantization_scale: int,
        tensor_name: str,
        shape: tuple[int, ...],
        dtype: str,
    ) -> Tensor: ...
```

接口只返回当前域的 mask，不暴露 `K_ij` 原值或可序列化 key handle。生产 provider 由客户端私有 key store/预配对密钥支持；测试 provider 才允许由固定 test secret 构造。

要求：

- `K_ij == K_ji` 是客户端 i/j 之间的私密共享密钥，server、manifest 和日志均不得持有。
- mask stream 使用 HMAC-SHA256 counter-mode PRG，以 `K_ij` 为秘密根，输出
  全 `int64` ring 均匀 word，并域分离
  `round_id / base_model_version / round_nonce / quantization_scale /
  tensor_name / shape / dtype / seed_domain`；不得从 master seed 或 auction DP
  RNG 派生。
- quantization scale 必须逐项绑定 signed RoundSpec、readiness、authorization、
  MaskedUpdate 与 PRG domain；任一 client/server scale 不一致均原子拒绝，不得
  用各自本地默认值静默编码/解码。
- production `round_nonce` 必须包含 OS-random execution nonce 与单调 attempt
  counter；每次新进程/restore 均生成新 execution nonce。旧 checkpoint 只能保存
  旧 nonce 作审计，绝不能恢复旧前缀继续派生；counter-only nonce 禁止用于生产。
- 浮点 update 不直接加 bounded float mask；必须先量化到有限环。server-facing
  masked payload 只允许 `torch.int64`，aggregate 后才按统一 scale 解码。
- canonical sorted platform ID 决定正负号，两端必须生成逐元素相同 mask。
- 固定普通 seed 仅允许在显式测试模式使用。
- FL mask RNG 与 auction DP RNG 完全分域；
- server 不接收任一 raw delta；
- server 仅凭公开 metadata 无法重建单方 mask；
- ring aggregate 必须精确等于量化后的明文 aggregate；解码结果与原始浮点
  weighted-delta aggregate 的误差不得超过可计算的 round-to-nearest 量化界；
- 首版没有 dropout recovery，缺一参与者必须 abort；
- 该机制只能表述为论文兼容 secure-aggregation masking，不能宣称抵抗任意串谋。

安全口径限定为 fixed cohort、诚实客户端、honest-but-curious server：
server 仅凭公开 metadata 不能重建单方 PRG mask。`sample_count` 与最终
aggregate 仍公开；首版不抵抗 malicious update、server 与客户端串谋、dropout、
错误 key provisioning，也不实现 key agreement/authentication。同进程仿真依赖
接口隔离而非进程级内存隔离。Ed25519-signed RoundSpec 与 upload
commit-reveal capability 防止普通调用者用伪造公开字段绕过 API 顺序，但不认证
malicious client readiness/sample count，也不把 honest-but-curious server
提升为 Byzantine-safe 协议。
`secure_min_contributors >= 2` 必须在 tensor
upload 前通过 readiness barrier 执行；它避免 honest server 收到可直接还原的
单一贡献者 payload，但不构成任意串谋安全证明。aggregate 内复查阈值只用于
发现协议违规，不能替代 upload 前门控。

### 8.4 两时间尺度

- 一个 episode 内冻结 behavior cross-value model。
- 每个平台先进行配置数量的完整本地 episode 与 DDQN 更新。
- 联邦知识以更慢频率更新。
- federation 只在 episode boundary 发生，新版本只在下一 reset 生效。
- 禁用 FL 时，系统必须退化为 N 个独立 DDQN + 同一 auction，不改变环境语义。

“同时训练、训练相互独立”的准确表述：

> 各平台的数据、replay、模型实例、优化器和本地梯度更新相互隔离，并在同一仿真时钟下同步推进；auction outcome 和 federated knowledge 是明确的协调点，因此整体训练并非统计独立。

---

## 9. 论文隐私与 auction 的实现顺序

### 9.1 Location obfuscation：Algorithm 1–2

1. origin 独占精确 pickup coordinate。
2. 计算 deadline-aware 半径：

   ```text
   R_tau
   = min(location_obfuscation_time_threshold_s,
         deadline_s - current_time_s)
     * max_travel_speed_km_per_s
   ```

3. 对 Region landmark 使用论文 L2LSH：

   ```text
   h_j(c) = floor((a_j^T c + b_j) / bucket_width)
   a_j ~ Normal(0, I)
   b_j ~ Uniform(0, bucket_width)
   ```

   `location_landmark_count` 必须等于全局 `region_count`，即每个
   Region 恰好使用一个全局 station/预计算中心作为 landmark；不得只抽取部分
   Region 造成无法编码。

4. 得到 signature collision Region 集合。
5. 使用带 query nonce 的 privacy RNG 从 collision 集合均匀抽取混淆 Region。
6. 对抽中的 Region landmark 使用论文 Eq. (15) 的 MD5 signature。
7. 为消除论文“同一 signature 对应多个 Region、server 无法知道 origin 抽中哪个”的协议缺口，
   origin 提交 `(obfuscated_region_id, secure_signature, fare)`。
8. server lookup 只验证 `obfuscated_region_id` 属于该 signature 的 sorted Region set，
   不再自行猜测/二次抽样；验证失败则 privacy encoding 失败。
9. server 对 candidate 只广播 sanitized descriptor。

论文未定义的边界采用以下项目规则：

- LSH signature distance 冻结为整数 bucket vector 的 L1 距离：

  ```text
  d_hash(c, z) = sum_j |h_j(c) - h_j(landmark_z)|
  ```

- collision set 为空时，在半径内选择 `d_hash` 最小的 Region；并列时用同一 privacy RNG。
- 半径内也没有 Region 时，本次 `RELEASE` privacy encoding 失败，parcel 回 `WAITING`，不得退回公开真实 Region。
- 一个 signature 对应多个 Region 时，在候选中均匀抽样，而不是选择容器中的第一个。
- deadline 已过时禁止进入 obfuscation；
- winner 的 exact-location grant 只在 atomic commit 成功后。

需要 L2LSH golden vector、MD5 golden digest、empty-collision 和 multi-region 抽样测试。
“origin 显式提交抽中的 obfuscated Region + server 验签”是 Algorithm 2 的项目协议修复，必须进入论文偏差报告。

### 9.2 DP bidding：Eq. (16)–(17)

candidate 本地敏感向量：

```text
S_P = (alpha_P * xi_P, beta_P)
```

分别加独立 Laplace noise：

```text
A_tilde = alpha_P * xi_P + Lap(Delta_1 / epsilon_a)
B_tilde = beta_P          + Lap(Delta_2 / epsilon_a)
```

论文复现模式冻结：

```text
Delta_1 = Delta_2 = 1
alpha_P * xi_P in [0, 1]
beta_P in [0, 1]
```

输入超出归一化范围必须在 client 侧拒绝，不能静默裁剪后仍声称复现论文。其他 sensitivity 仅能作为显式 ablation，并写入偏差 manifest。

server 计算：

```text
DPBid
= f_b
+ (A_tilde + B_tilde * public_historical_quality_score)
  * mu * parcel_fare
```

规则：

- `RELEASE` 是唯一 RL 决策；所有满足静态参与条件的非 origin active platform 自动生成 intent。
- origin platform 不得竞拍自己的 parcel。
- lowest valid noisy bid wins；
- 多 bidder payment 为第二低 noisy bid；
- 单 bidder 仍按 Eq. (17) 形成 noisy bid，并以自身 noisy bid 支付（完整项目约定）；
- 零 bidder 返回 origin backlog；
- winner utility 使用 `noisy_payment - true_private_bid`，welfare 使用 `fare - true_private_bid`；
- 首版不私自 clipping，以复现论文；若增加 clipping，必须作为明确实验开关和论文偏差记录；
- 每次 query 的两个 Laplace 分量由 private DP RNG key 与
  `(episode_id, decision_frame_id, parcel_token, platform_id, query_index, component_A_or_B)`
  域分离生成；同一 parcel 再次 RELEASE 也不得复用噪声。
- 每个已经产生噪声的 intent 都计入 accountant，即使随后被 truth kernel 判为不可行。
- 在尚未冻结向量 adjacency/L1 sensitivity 证明前，accountant 按两个分量保守组合记录至多 `2 * epsilon_a`/intent；不得把整个训练过程只报告为单次 `epsilon_a-DP`。

### 9.3 跨平台可行性

所有 candidate intent 必须先经过 `SettlementUtils` truth-kernel 精确校验，再由 `Auctioneer` 对 opaque valid set 排序：

- exact pickup road node 可达；
- service radius；
- pickup deadline；
- 已接受 pickup deadline 不受影响；
- active leg lock；
- route capacity；
- 当前 canonical shadow route；
- 同一步前面已成交任务造成的状态变化。

proposal stale 时应重新规划，而不是只因 signature 变化直接丢弃。

额外机制约束：

- eligibility 只由真值可行性决定，不得读取 noisy bid 数值或排名。
- truth kernel 记录 pre/post-validation candidate count，但不向 Auctioneer 暴露淘汰原因、EV 或 route。
- 所有候选可行时，结果必须与纯 DP reverse Vickrey 一致。
- 最低 noisy bidder 不可行时，移除后在剩余有效集合重算 winner/payment。
- 该过滤会改变论文原 candidate set 和 second price；不得声称修改后机制自动保持论文 Theorem 2 的 truthfulness/IR/profitability。

---

## 10. 单行 tqdm 与训练输出

当前旧入口重复输出的直接原因包括：

- `TrainBidPolicy.py` 同时有外层 episode tqdm 和每 episode 的内层 tqdm；
- 训练循环内还有普通 `print()`；
- `tqdm` 存在重复 import。

新规则：

1. 整个训练进程只由 `MultiPlatformTrainer` 创建一个 `TerminalProgress`。
2. `Environment`、DDQN、FL、auction、privacy、各平台 trainer 不得 import `tqdm`。
3. 进度条设置：

   ```text
   position=0
   dynamic_ncols=True
   leave=True
   mininterval=config.progress.min_interval_s
   file=sys.stderr
   ```

4. `total` 固定为 `training.total_episodes`，只在一个完整 episode 结束时 `update(1)`。
5. round、episode 内 env step、P1...PN reward、epsilon、loss、match rate 只更新 postfix snapshot；`TerminalProgress` 使用 monotonic clock 按 `mininterval` 节流 refresh，结束时强制一次 final refresh + close。
6. 运行中不使用普通 `print()` 和 `tqdm.write()` 打断单行。
7. 详细日志写结构化文件，训练 logger 不配置 stdout/stderr `StreamHandler`；训练结束后只输出一次最终摘要。
8. 非 TTY 环境禁用 live bar，只写日志和最终摘要，避免产生逐刷新新行。

必须测试：

- 一次训练只构造一个 tqdm；
- 除 `ProgressUtils.py` 外组件层无 tqdm import，所有组件层无 print；
- TTY 更新使用 `\r` 覆盖且每次刷新不新增 `\n`；
- non-TTY 禁用 live bar；
- 异常退出正确 close，不残留半行。

---

## 11. 分阶段实施任务

以下任务是执行顺序，不允许跳过前置质量门。每个任务遵守：

```text
写失败测试
→ 运行并确认失败原因正确
→ 最小实现
→ 运行目标测试
→ 运行已完成阶段回归
→ 记录 commit
```

### Phase A：基线与数据

#### Task 1：记录重构基线

**Files**

- Create: `output/initialization/0726_refactor_base_commit.txt`
- Do not modify source code.

**Actions**

```bash
mkdir -p output/initialization
git rev-parse HEAD > output/initialization/0726_refactor_base_commit.txt
git status --short
```

`output/` 保持 ignored。后续旧代码审计必须相对该 commit，而不是仅看当前 diff。

#### Task 2：完整恢复 dataset

**Source**

```text
/mnt/d/BaiduNetdiskDownload/federated_auction_master(1)/federated_auction_master/dataset/
```

**Destination**

```text
dataset/
```

**迁移规则**

- 只补缺失文件；
- 不覆盖目标已有文件；
- 不删除目标内容；
- dataset 保持 `.gitignore` 管理，不提交大文件。

**Dry run**

```bash
rsync -rtvn \
  --ignore-existing \
  --itemize-changes \
  --chmod=D755,F644 \
  '/mnt/d/BaiduNetdiskDownload/federated_auction_master(1)/federated_auction_master/dataset/' \
  'dataset/'
```

预期只列出 63 个缺失文件，不出现删除或覆盖。

**执行**

```bash
rsync -rtv \
  --ignore-existing \
  --itemize-changes \
  --chmod=D755,F644 \
  '/mnt/d/BaiduNetdiskDownload/federated_auction_master(1)/federated_auction_master/dataset/' \
  'dataset/'
```

预期补充 `1,563,589,560` bytes。

**完整性**

```bash
diff -rq --strip-trailing-cr \
  'dataset/' \
  '/mnt/d/BaiduNetdiskDownload/federated_auction_master(1)/federated_auction_master/dataset/'
find dataset -type f | wc -l
find dataset -type d | wc -l
```

预期：

- `diff` 无输出；
- 89 files；
- 20 directories。

成都订单聚合指纹：

```bash
(
  cd dataset/Didichuxing/Chengdu/dataset
  sha256sum order_* | sha256sum
)
```

预期：

```text
141808927b558bf9dbd08959239f1b0a09db6457773a1831087450ac2034f271  -
```

**Commit**

- 无 dataset commit。

#### Task 3：建立最小 deterministic fixtures

**Files**

- Create: `tests/env/conftest.py`
- Create: `tests/env/test_domain_and_graph.py`

**Actions**

- 建立小型 directed road graph。
- 节点包含两个 station、drop-off、pickup、不可达分支。
- 距离、速度、deadline 可手算。
- fixture 不读真实 dataset，不依赖尚未实现的领域对象。

**Verify**

```bash
python -m pytest tests/env/test_domain_and_graph.py -q
```

### Phase B：配置、公式和领域契约

实现依赖例外：保留任务编号用于追踪，但先执行 Task 6 的 Domain enum/契约，
再执行 Task 5。原因是 reward 纯函数必须直接使用唯一的
`DecisionOutcomeCode`，不能在 `utility.py` 中复制字符串状态。

#### Task 4：建立唯一 `config.py`

**Files**

- Create: `config.py`
- Create: `tests/test_config.py`

**Actions**

- 实现第 4 节配置树和注释。
- 把旧 JSON/代码中的数值仅作为迁移输入，运行时以 `ExperimentConfig` 为唯一真源。
- 加入 validation、seed derivation 和配置快照序列化。

**Tests**

- 默认配置合法；
- 每类非法边界失败；
- 同 master seed 派生稳定且组件/platform seed 不同；
- snapshot round-trip；
- 代码扫描无关键 magic number 重复源。

#### Task 5：冻结 `utility.py` 和 reward

**Files**

- Create: `utility.py`
- Create: `tests/test_utility.py`

**Actions**

- 实现第 5 节纯函数。
- 用论文式 (1)–(4)、(13)、(16)、(17) 建立手算样例。
- 明确单 bidder 项目规则。
- 冻结 DDQN target 和 reward allocation。

**Tests**

- bid 越低获胜口径；
- multi/single bidder payment；
- DP scale；
- origin/winner/welfare 符号；
- online argmax + target evaluate；
- masked next action；
- decision reward 总和等于 decision-attributable ledger；
- decision-attributable ledger + nondecision residual 等于完整 platform ledger；
- adaptive fusion 在阈值处为 `0.5` 且随距离单调；
- true private bid 与 noisy bid 的 utility 不混用。
- `NO_VALID_BIDDER/PRIVACY_ENCODING_FAILED` 为 0、`LOCAL_RESOURCE_CONFLICT` 为唯一配置 penalty；
- terminal unresolved pickup 使用 `terminal_unserved_penalty`；
- 每 parcel/frame outcome code 唯一。

#### Task 6：建立 `Domain.py`

**Files**

- Create: `env/__init__.py`
- Create: `env/Domain.py`
- Extend: `tests/env/test_domain_and_graph.py`

**Actions**

- 实现领域 enum/dataclass/event/snapshot/action/result/Protocol。
- 核心跨模块对象禁止裸 dict。
- 所有时间/距离/速度/金额字段采用统一后缀。
- 冻结 owner/serving 身份和 lifecycle transition。
- 实现第 3.1 节六类 Protocol 的方法签名、platform 基数和 opaque payload。

**Tests**

- dataclass frozen；
- 非法 lifecycle transition 失败；
- drop-off 无 deadline；
- `ParcelAction` 数值稳定；
- public descriptor 无坐标/node/path/route 字段；
- `CandidatePrivateReceipt` 无通用 serializer，server-facing schema 不含 private components/EV IDs；
- assignment 同时保留 origin/serving；
- origin intent 结构上不可成为自己 parcel 的 candidate；
- `Auctioneer` Protocol 无 truth/EV/route 参数。

### Phase C：通用环境工具

#### Task 7：实现 `GraphUtils.py`

**Files**

- Create: `env/utils/__init__.py`
- Create: `env/utils/GraphUtils.py`
- Extend: `tests/env/test_domain_and_graph.py`

**Actions**

- 图加载/schema；
- shortest path/distance；
- Region/Station 生成；
- nearest reachable station；
- cache 与稳定 tie-break；
- 不可达结果。

**Tests**

- directed shortest path；
- cache 等价；
- Region 全覆盖且不重叠；
- station node 合法；
- nearest station 与 queue 是否有货无关；
- 不可达不做 online fallback。

#### Task 8：实现 `TaskUtils.py`

**Files**

- Modify: `config.py`
- Modify: `tests/test_config.py`
- Create: `env/utils/TaskUtils.py`
- Create: `tests/env/test_task_partition.py`

**Actions**

- 按字段名映射严格读取成都七列：
  `(raw_id, start_ts, end_ts, start_lng, start_lat, end_lng, end_lat)`；
  明确第 6、7 列是目的地
  坐标而非 deadline。
- 完全跳过 `end_ts`（`trip_end`）的任务语义；不得解析或用于过滤、排序、抽样、hash、
  划分或 deadline。
- 显式校验 `GCJ-02 → EPSG:4326` 配置、经纬度顺序/范围和转换结果，再做 road-node
  与 Region 映射。
- 使用排除 `end_ts` 的语义内容 hash 构造跨文件
  `canonical_order_id`，并在统一候选池中去重。
- 以与遍历顺序无关的确定性 RNG，从统一候选池一次性全局无放回划分；每个平台的
  pickup/drop-off ownership 和随机数流独立，active-region 集合独立抽取但允许重叠；
  用 source-capacity-one 的统一容量匹配联合满足所有平台/类型 quota。
- 先写唯一全局 `PartitionManifest`，再由纯函数 materialize parcel 和 pickup
  deadline；drop-off 映射到目的地 Region 的 station，并携带
  `(station_id, origin_platform_id)` queue key。
- 在同一 `TaskUtils.py` 中实现全局 `ArrivalStream`/单一 release cursor，不再拆分
  数据子模块。

**Tests**

- 七列字段映射正确，第 6、7 列作为目的地坐标；
- `end_ts`（`trip_end`）改值或不可解析都不改变 canonical order、manifest 或 deadline；
- 重复的非唯一 `raw_id` 不冲突，完整语义重复只保留一个 canonical ID；
- CRS 缺失/不匹配/非法坐标失败，显式转换结果可用于图索引；
- canonical ID 全局互斥；
- 平台之间无重叠；
- pickup/drop-off 无重叠；
- pickup/drop-off 共享候选及跨平台稀缺候选存在全局解时不得被顺序贪心误拒绝；
- 每个平台任务 ownership 独立，active-region 集合由独立随机流生成且允许重叠；
- 数量与稀疏性满足配置；
- 固定 seed manifest 相同；
- 文件、记录和平台遍历顺序不影响结果；
- manifest 冻结前不生成 deadline，deadline 改动不改变划分；
- uniform deadline 对同一 `(master_seed, canonical_order_id)` 稳定且仅在划分后生成；
- drop-off 的 station/owner queue key 为 `(station_id, origin_platform_id)`；
- 全局 ArrivalStream 在初始化/首步不重复 release。

#### Task 9：实现 `RouteUtils.py`

**Files**

- Modify: `env/Domain.py`
- Extend: `tests/env/test_domain_and_graph.py`
- Create: `env/utils/RouteUtils.py`
- Create: `tests/env/test_route_feasibility.py`

**Actions**

- 为 `VehicleSnapshot` 补齐 `speed_km_per_s`、`service_radius_km` 和
  `active_leg_remaining_distance_km`，并要求 active target 恒为首个 route stop；
- 新增只含私有路由事实的 `PickupPlanningRequest`，使 local/cross truth kernel
  不依赖仅允许 `WAITING` 状态的 RL observation；
- 用连续 `float` 秒和精确有向道路距离完成 route projection；
- 以同一个不可变 `RouteInsertionOption` 完成构造、验证与返回，禁止“验证一个插入点、
  提交另一个插入点”；RouteUtils 只枚举精确可行项，经济效用选择留给 matcher；
- deadline/capacity/service radius/active-leg lock；
- 已接受任务保护；
- proposal evidence、到达时间表、负载轨迹、增量距离和 route version；
- 图距离/path cache 只归 `GraphUtils.RoadNetwork`；不得缓存随 frame、load、
  route version 或 active-leg 进度变化的 feasibility；
- 全过程无副作用。

**Tests**

- 新 pickup deadline；
- 插入后已有 pickup 仍按 deadline；
- drop-off 无 deadline；
- 容量在每一 stop 后正确；
- locked stop 前不可插；
- service radius 用道路距离；
- unreachable 失败；
- active leg 使用剩余道路距离，不得从 stale current node 重算；
- deadline 和 service radius 边界相等时可行，到达时间不逐段取整；
- 最终 proposal 必须来自已验证集合，route version 变化后统一结算必须重验；
- planner 不修改 canonical route。

#### Task 10：实现 `DynamicsUtils.py`

**Files**

- Create: `env/utils/DynamicsUtils.py`
- Create: `tests/env/test_station_and_vehicle_dynamics.py`

**Actions**

- movement/event；
- pickup/drop-off 容量变化；
- RETURNING 条件；
- nearest station；
- station 私有 inventory；
- unload/load/depart 原子事务。

**重点回归**

- P1 EV 只读 P1 queue；
- 跨 Region 返最近 station；
- 满载且无 drop-off 才返站；
- 空 queue 到站仍立即出站；
- 后续 drop-off 不唤醒/召回已出站 EV；
- 零装载 `StationDeparted` 后 mode 为 `IDLE` 且无 station listener；
- dispatcher 只由初始化/新 `StationArrived` event 触发；
- EV 在 `t` 已 departed 后，`t` boundary 新 release 的 drop-off 不得追溯装车；
- 初始化 EV 可装 `start_time` 已到货 drop-off；
- public pickup 卸载不生成 drop-off。

#### Task 11：实现 `SettlementUtils.py` 与 `MetricUtils.py`

**Files**

- Create: `env/utils/SettlementUtils.py`
- Create: `env/utils/MetricUtils.py`
- Extend: `tests/env/test_environment_barriers.py`

**Actions**

- local conflict resolution；
- canonical shadow route；
- truth-kernel validation；
- atomic assignment commit；
- ledger；
- 事件驱动 metrics。

**Tests**

- 一个 parcel/EV route 不重复 commit；
- stale proposal 重新规划；
- 当前 parcel 结算会影响下一 parcel；
- eligibility 与 noisy bid 数值/排序独立；
- truth kernel 只向 Auctioneer 输出 opaque verified intent；
- commit 失败 rollback 且不生成 winner execution capability；
- origin/serving ledger 归因；
- metrics 无副作用；
- lifecycle/route/capacity 原子一致。

### Phase D：主环境与 baseline

#### Task 12：实现 `Environment.py`

**Files**

- Create: `env/Environment.py`
- Create: `tests/env/test_environment_barriers.py`
- Create: `tests/env/test_privacy_boundary.py`

**Actions**

- `Environment.from_config/reset/step`；
- N 个 `PlatformEnvironment`；
- 唯一 clock；
- `_prepare_decision_frame()` 在 reset/上一 step 尾执行 release→expire→freeze；
- 两道 action/auction barrier；
- atomic settlement 和 movement；
- privacy-safe result filtering。
- 在真实 `flta/Privacy.py/Auction.py` 尚未实现前，测试使用 `tests/env/conftest.py` 中最小 deterministic Protocol doubles；生产 `env/` 不得为测试反向 import `flta/`。

**Barrier tests**

- 所有 action 使用同一 `(t, environment frame)`；
- `step()` 不在收到 action 后再次 release 或重建 observation；
- action validation/working-copy 阶段 canonical world 不变；
- public view 恰好等于 `RELEASE`；
- `WAIT`、`LOCAL` 失败、drop-off 不公开；
- 所有 sealed intent 收齐前无 winner；
- platform iteration order 不影响结果；
- `s'` 在 movement/clock 后经过 next release/expire 才冻结；
- boundary expiry event 可回填 pending transition。

**Privacy tests**

- local observation 无其他平台状态；
- raw environment observation 不含任何其他平台 history；
- public descriptor 无 exact location/node/path/route；
- 所有 candidate 收到相同 sanitized snapshot；
- loser 永远拿不到 exact location；
- winner 只在 atomic commit 成功后获得内部 execution capability；
- commit failure 时所有 candidate 均无 grant；
- policy/auction server 无 truth store 引用。

#### Task 13：实现 Greedy baseline

**Files**

- Create: `baseline/__init__.py`
- Create: `baseline/Greedy.py`
- Create: `tests/baseline/test_greedy.py`

**Actions**

- 实现 `GreedyParcelPolicy` 和 `GreedyLocalMatcher` 两个公开 Protocol；
- 使用注入 planning service；
- 稳定排序；
- 不读取环境内部状态；
- 无 FL 时使用固定 zero/neutral knowledge embedding；
- 默认复用与 FLTA 相同的 sanitizer、cross bidder 和 auctioneer。

**Tests**

- 可行且正净效用选择 LOCAL；
- local 不可行时按明确阈值 WAIT/RELEASE；
- Greedy 不能访问其他平台；
- 相同输入和 seed 决策相同。

**Phase D quality gate（环境 + Greedy policy/matcher contract）**

```bash
python -m pytest tests/test_config.py tests/test_utility.py tests/env tests/baseline -q
```

该 gate 使用 deterministic Protocol doubles 验证 Environment 与 Greedy policy/matcher，不声称此时已有生产 privacy/auction cross runtime。通过后才开始神经网络、privacy 和 FL。

### Phase E：DDQN

#### Task 14：实现私有 DDQN 与 replay

**Files**

- Create or replace: `flta/DDQN.py`
- Create: `tests/flta/test_ddqn.py`

**Actions**

- 三输出 Q network；
- online/target；
- action mask；
- per-platform replay；
- epsilon-greedy；
- Double-DQN update；
- checkpoint。

**Tests**

- 手算 target；
- target 无梯度；
- legal action argmax；
- P1 transition 只进 P1 replay；
- 网络/optimizer/replay/RNG 无 alias；
- P1 update 不改变 P2；
- DDQN backward 不改变任何 cross-value 参数；
- cross-value update 不改变 DDQN 参数；
- WAIT→WAIT、RELEASE-no-winner→WAIT 的 `done=False`；
- LOCAL/CROSS assignment、EXPIRED、simulation terminal 的 `done=True`；
- expiry penalty 回填上一 pending transition，不伪造 expired action；
- terminal 前最后一次 WAIT/RELEASE-no-winner 回填 terminal-unserved penalty；
- replay embedding/version 不被当前模型重算覆盖；
- target sync schedule；
- fixed seed action/update 可复现。

### Phase F：论文 privacy 与 auction

#### Task 15：实现位置混淆与 DP

**Files**

- Create or replace: `flta/Privacy.py`
- Extend: `tests/flta/test_privacy_and_auction.py`

**Actions**

- Algorithm 1–2；
- L2LSH；
- collision Region 抽样；
- MD5 signature；
- Laplace bid components；
- privacy accountant；
- private DP RNG key、query nonce 和 domain separation；
- `PaperReleaseSanitizer`、每平台 `PaperCrossBidder`。

**Tests**

- exact location 永不序列化到 public payload；
- 固定 seed 可复现；
- 不同 seed domain 独立；
- L2LSH/MD5 golden vector；
- L1 hash-distance empty-collision fallback 与 multi-region 均匀抽样；
- origin-submitted obfuscated Region 必须属于 server signature lookup set；
- Laplace scale；
- paper mode 的 `Delta_1=Delta_2=1` 与两个敏感分量 `[0,1]` 校验；
- A/B 分量独立；
- 同一 parcel 再次 RELEASE 使用不同噪声；
- raw sensitive components 不离开 client；
- `CandidatePrivateReceipt` 不可序列化且不进入 Auctioneer；
- public historical quality 只来自 server ledger score；
- accountant 对被 truth filter 的 intent 也计数；
- accountant 按未证明向量 adjacency 时的保守 composition 记录。

#### Task 16：实现统一 DP auction

**Files**

- Create or replace: `flta/Auction.py`
- Extend: `tests/flta/test_privacy_and_auction.py`

**Actions**

- 实现纯 `PaperAuctioneer`；
- 只接收 verified opaque/noisy intents；
- 以 Eq. (17) 从 noisy components 和 public score 计算 noisy bid；
- reverse Vickrey；
- stable tie-break；
- zero/single/multiple bidder attribution；
- 不访问 truth、EV、route 或 exact location。

**Tests**

- lowest noisy bid winner；
- second-lowest payment；
- single/zero bidder；
- `{3,5,8}` 的 winner/payment 手算；
- singleton utility 使用 true private bid 而非 noisy bid；
- origin forged intent 拒绝；
- fare 和 public quality 只来自 trusted lot/ledger snapshot，bidder 伪造同名字段无效；
- Auctioneer 接口/结果递归扫描无 exact location、EV 或 route；
- Auctioneer 不接收 true private bid/components，winner ledger 在 SettlementUtils 用 private receipt 与 valid candidate count 计算；
- 所有候选可行时，Environment truth-filtered 结果与纯 auction 一致；
- 最低 noisy bidder 不可行时由 SettlementUtils 过滤后，在剩余集合重算；
- release 失败返回 origin backlog；
- drop-off 永不进入 auction。

**Phase F production Greedy cross-loop gate**

Paper sanitizer、cross bidder 和 Auctioneer 完成后，首次建立生产级 Greedy 跨平台闭环：

```bash
python -m pytest \
  tests/baseline/test_greedy.py \
  tests/flta/test_privacy_and_auction.py \
  -q -k "greedy_cross_loop"
```

该 integration fixture 必须使用与后续 FLTA 相同的 paper auction services；Task 22/23 再补生产 CLI smoke。

### Phase G：联邦知识

#### Task 17：实现 cross-value model 和 federation

**Files**

- Create or replace: `flta/FederatedLearning.py`
- Create: `tests/flta/test_federated_learning.py`

**Actions**

- shared backbone/private head；
- local outcome loss；
- persistent personalized local training + global-reference weighted model delta；
- round/version contract；
- adaptive fusion；
- knowledge embedding。

**Tests**

- 仅 shared backbone 可聚合；
- Q head/target/private head 不改变；
- 各平台 cross-value backbone/private head/optimizer 无对象 alias；
- P1 cross-value local train 在 federation 前不改变 P2；
- broadcast 后每个平台 backbone 值可相同但对象不同；
- personalized start、global-reference delta/sample weight/global update 手算正确；
- adaptive distance 使用 pre-training personalized 与 current global；
- all-zero sample round no-op 且 version 不递增；
- adaptive fusion 权重、单调性和手算结果正确；
- stale/duplicate/future version 拒绝；
- broadcast version 一致；
- FL disabled 时可退化。

#### Task 18：实现 pairwise secure-aggregation masking

**Files**

- Extend: `flta/Privacy.py`
- Extend: `flta/FederatedLearning.py`
- Extend: `tests/flta/test_federated_learning.py`

**Actions**

- weighted delta 后加 mask；
- 固定 participant set；
- 增加 readiness → count-free authorization → masked upload 两阶段门控；
- 增加 per-attempt upload-token commitment/reveal capability，伪造公开字段
  不得绕过 preflight；
- 初始 broadcast 固定 Ed25519 verifier，客户端验证 signed RoundSpec provenance；
- 阈值不足时在任何 mask 派生/上传前 abort，并保留未消费的 cross samples；
- client-only `PairwiseKeyProvider` + shared key + full-int64-ring KDF/PRG；
- fixed-point quantize → modulo `2^64` mask/sum → safe decode；
- OS-random execution nonce + monotonic attempt counter，abort/retry/restore 永不
  复用 mask 域；
- payload schema 审计。

**Tests**

- pairwise masks 逐元素抵消；
- 单个 masked update 不等于 raw update；
- 两端由同一 `K_ij` 生成相同 mask，canonical ID 决定符号；
- server-facing object/config snapshot/checkpoint/manifest/log 无 pairwise key 或 seed；
- server 仅凭公开 metadata 不能重建 individual mask；
- 不同 round/tensor 的 mask 不同；
- ring aggregate 精确等于量化后的明文 aggregate，解码值在量化误差界内逼近
  原始浮点 aggregate；
- full-ring mask 不泄漏 bounded-magnitude interval，server payload 强制 int64；
- readiness/auth exact schema，authorization 不泄露各平台 count/raw value；
- matching 公开字段但 token/commitment 不合法的 authorization 在 PRG 前拒绝；
- forged RoundSpec/signature 与 client/server quantization scale mismatch 原子拒绝；
- 单一有效 contributor 在 mask derive/upload 前被拒绝；
- update 的逐平台 sample count 必须等于 readiness snapshot；
- missing participant abort；
- all-zero samples no-op；
- 跨 server run 与 retry 的 nonce 均不同；
- wrong shape/dtype/version abort；
- FL payload 不含 raw transition/individual delta。

### Phase H：方法组合与联合训练

#### Task 19：实现 `FLTA.py`

**Files**

- Create or replace: `flta/FLTA.py`
- Create: `tests/flta/test_flta_integration.py`

**Actions**

- 组合 private DDQN、cross-value knowledge、privacy gateway 和 auction；
- 将 knowledge embedding 注入 DDQN observation；
- 不复制下层公式；
- 支持 `FLTAMode` 配置闭集：

  ```text
  DDQN + region-only non-DP auction（FL off）
  DDQN + location obfuscation + DP auction（FL off）
  DDQN + location obfuscation + DP auction + FL（masking off，仅限受控消融）
  DDQN + location obfuscation + DP auction + FL + masking
  ```

四种模式依次为 `REGION_NON_DP_NO_FL`、`PRIVATE_DP_NO_FL`、
`PRIVATE_DP_FL_CLEAR`、`PRIVATE_DP_FL_MASKED`。配置中的
`federated.enabled/secure_aggregation_enabled` 必须与模式完全一致，禁止用
任意布尔组合形成未定义实验。

每个 ablation 都必须提供明确 `ReleaseSanitizer/CrossBidder/Auctioneer`，`RELEASE` 永远不能变成“没有 matcher 的永久 no-winner”。
由于平台没有固定 Region 归属，所有启用的 `CrossBidder` 必须覆盖全部全局
Region；精确 service radius、capacity、route 和 deadline 仍由 candidate 私有
预检查与 truth kernel 判定。sanitizer 与同平台 bidder 必须共享唯一 private
parcel-token registry，且不同平台 registry 不得 alias。

**Tests**

- 三动作到 local/wait/release 的完整映射；
- 同 episode 固定 behavior FL version；
- 只 `RELEASE` 触发 auction；
- origin 不为自己的 RELEASE 生成 intent；
- DDQN 不接收其他平台实时状态；
- `PolicyDecisionContext.own_release_history` 只包含该平台自己的 RELEASE 结果；
- full privacy payload 审计。

#### Task 20：实现同步 MultiPlatformTrainer

**Files**

- Create: `training/__init__.py`
- Create: `training/Trainer.py`
- Create: `tests/training/test_trainer_and_progress.py`

**Actions**

- 将 raw environment observation + own history + 按 parcel 冻结的
  federated knowledge batch 组成 N 个 `PolicyDecisionContext`；
- 同时调用 N 个私有 policy 并收齐 action；
- 一次 environment step；
- 全部 transition enqueue 后再各自 optimize；
- 只在配置的 episode boundary 执行 federation；
- federation 先收齐 readiness/sample count；通过 contributor barrier 后才允许
  `build_update`，阈值不足时保留各平台 cross sample buffer 并原子 abort；
- episode/reset；
- checkpoint/evaluation；
- manifest 和 seed audit。
- checkpoint 持久化旧 execution nonce、attempt counter、last committed nonce
  与已消费 nonce 信息只作审计；active federation
  attempt/readiness/authorization 存在时禁止创建 checkpoint。resume 必须构造
  新 server 执行期并生成全新的 OS-random execution nonce 与 Ed25519 signing
  key，绝不能恢复旧 nonce 前缀或序列化 server/private key；客户端从新 server
  的 initial broadcast 绑定新 public verifier。因此即使回滚到更旧的 quiescent
  checkpoint，下一个 PRG 域也从未使用。

**Tests**

- environment 每 global step 只推进一次；
- N 平台同时决策；
- action collection 前后 model/world 均不变；
- 混合 FL version 的 policy action batch 在 Trainer 层拒绝；
- Environment 不持有 embedding、FL round 或 model version；
- replay enqueue barrier；
- local updates 独立；
- federation 不推进 clock；
- contributor 阈值不足时未调用 pairwise PRG、未产生 masked payload，且样本未丢；
- nonterminal transition 的 `s'` 与下一实际 action state 使用同一 behavior version；
- 新 knowledge version 只在下一 episode reset 激活；
- checkpoint/resume 后 round nonce 不复用；
- 模拟“masked upload 后、下一 checkpoint 前崩溃”，从旧 checkpoint resume
  仍轮换 execution nonce，不能复用已暴露 mask；
- checkpoint resume 数值一致。

#### Task 21：实现唯一单行 progress

**Files**

- Create: `training/utils/__init__.py`
- Create: `training/utils/ProgressUtils.py`
- Extend: `training/Trainer.py`
- Extend: `tests/training/test_trainer_and_progress.py`

**Actions**

- 唯一 `TerminalProgress`；
- 删除新训练路径中所有 nested tqdm/普通 print；
- TTY 原位刷新；
- non-TTY 禁用 live bar；
- monotonic-clock mininterval 节流；
- 详细日志落盘且无 stdout/stderr StreamHandler。

**Tests**

- `test_one_training_run_constructs_exactly_one_tqdm`；
- `test_only_progress_utils_imports_tqdm_and_components_do_not_print`；
- `test_tty_updates_use_carriage_return_without_per_update_newline`；
- `test_non_tty_disables_live_bar`；
- `test_exception_path_final_refreshes_and_closes_bar`。

### Phase I：入口、真实数据和最终验收

#### Task 22：建立新实验入口

**Files**

- Create or replace: `run_experiment.py`
- Create: `tests/e2e/test_multi_platform_training.py`

**Actions**

- 从 `config.py` 构建 Environment；
- 选择 `greedy` 或 `flta`；
- 写配置/partition/seed/model version manifest；
- 支持 train/eval；
- 不从旧 JSON 隐式覆盖配置。

#### Task 23：真实数据小规模闭环

**场景**

- 4 platforms；
- 每平台独立 pickup/drop-off 子集；
- 少量 EV；
- 短时间窗口；
- 固定 master seed；
- 至少运行两个 episode，并让一次 federation 发生在 episode boundary；
- 至少一个 local、wait、release、auction win/fail、return/unload 场景。

**Verify**

```bash
python run_experiment.py --mode train --method greedy --smoke
python run_experiment.py --mode train --method flta --smoke
python run_experiment.py --mode eval --method flta --smoke
```

检查：

- 一条进度显示；
- 无其他平台状态泄漏；
- 数据 manifest 无重叠；
- global clock 只推进一次；
- 每平台 replay/model 独立；
- auction/FL barrier 正确；
- episode 内 knowledge version 固定，下一 reset 才激活新版本；
- 所有 accepted pickup deadline 可行；
- station 空队列 EV 仍出站且不被后续任务唤醒。

#### Task 24：全量质量门

```bash
python -m pytest tests -q
python -m pytest tests/env/test_privacy_boundary.py -q
python -m pytest tests/flta/test_privacy_and_auction.py -q
python -m pytest tests/flta/test_federated_learning.py -q
python -m pytest tests/e2e/test_multi_platform_training.py -q
```

静态审计：

```bash
test "$(rg -l 'from tqdm|import tqdm' env flta baseline training | sort)" \
  = "training/utils/ProgressUtils.py"
! rg -n "(^|[^[:alnum:]_])print\\(|tqdm\\.write|StreamHandler" \
  env flta baseline training
! rg -n "rl_settings\\.json|config/.*\\.json" \
  env flta baseline training run_experiment.py
```

要求：

- tqdm 只在 `ProgressUtils.py`；
- 允许的终端最终摘要集中在入口，运行中组件无 print；
- `PublicParcelDescriptor`、`SealedBidIntent`、FL payload、loser result 的递归 schema/serialization 测试中无真值字段；
- coordinate/route 允许存在于 origin privacy adapter 和 env truth kernel，不能用全仓零匹配 `rg` 代替边界测试；
- manifest/log 无 pairwise secret、DP private RNG key；
- 新运行路径不读取旧 JSON；
- 所有测试通过。

#### Task 25：性能保护

仅在正确性通过后执行：

- shortest path cache hit rate；
- insertion candidate cap；
- truth-kernel revalidation 次数；
- 每 step wall time；
- DDQN update time；
- federation serialization/masking time；
- dataset memory usage。

基准不得通过跳过 feasibility、privacy 或 barrier 改变语义。

**Files**

- `benchmarks/benchmark_environment.py`：真实四平台 smoke 性能报告；
- `tests/test_performance_protection.py`：报告 schema、深层内存计量与基线比较；
- `env/utils/RouteUtils.py`：接通
  `routing.insertion_candidate_limit`，保留全量精确可行候选中的最优 N 个。

**Verify**

```bash
python benchmarks/benchmark_environment.py \
  --output-root /tmp/fa2c-benchmark \
  --report /tmp/fa2c-benchmark/report.json
python benchmarks/benchmark_environment.py \
  --output-root /tmp/fa2c-benchmark-next \
  --baseline /tmp/fa2c-benchmark/report.json
```

wall time 仅与同一机器、同一依赖环境生成的 baseline 比较；CI 的稳定门禁是候选
上限、缓存统计有效、truth revalidation 非零、三类语义 guard 为真，以及
`joint_step_count == clock_advance_count`，不得使用跨机器绝对耗时阈值。

#### Task 26：文档和旧实现迁移

**Files**

- Create: `docs/simulation_environment.md`
- Create: `requirements.txt`（或等价可复现依赖清单）
- Update: `README`
- Audit: legacy `Platform.py`、`TrainBidPolicy.py`、旧 `flta/*.py`、旧 JSON。

**Actions**

- 文档化环境 API、三动作、隐私矩阵、训练时序和配置。
- 显式声明运行依赖及最低兼容版本；至少覆盖 `torch`、`numpy`、图/数据依赖、
  `tqdm` 与 Ed25519 所需 `cryptography`，并在干净环境执行 import smoke test。
- 明确论文复现部分与项目扩展部分。
- 新入口稳定后再列出旧文件的删除/归档清单。
- 删除旧文件属于单独、可审计任务，不在重构中顺手执行。

**Verify**

```bash
python -m pytest tests/test_installation_smoke.py -q
python -m pytest tests -q
python run_experiment.py --mode train --method greedy --smoke
python run_experiment.py --mode train --method flta --smoke
python run_experiment.py --mode eval --method flta --smoke
```

旧配置清单仅包含 `config/experiment.json` 与 `config/rl_settings.json`；道路数据
目录中的 cache/summary JSON 是数据产物，不得随旧配置归档误删。

#### Task 27：核心路径瘦身与 TensorBoard（2026-07-27）

**状态：已实施**

- 旧 root 入口、旧 JSON、小写 FA2C `flta` 模块及其专属测试/benchmark 已从
  Git 跟踪树移除；本地恢复副本位于受忽略的 `legacy/`。
- `flta/__init__.py` 不再导出旧 engine 或 mutable models。
- 当前入口保持为 `run_experiment.py`，当前性能基准保持为
  `benchmarks/benchmark_environment.py`。
- 新 DDQN/FLTA trainer 可按 `TrainingConfig.tensorboard_enabled` 或 CLI
  `--tensorboard` 写入 episode 级 reward、step 和联邦版本。
- TensorBoard resume 以 checkpoint 后下一 episode 作为 `purge_step`，清理
  崩溃后重跑产生的陈旧同-step scalar。
- Checkpoint behavioral fingerprint 排除输出/监控字段，并兼容 schema 7
  full-snapshot fingerprint 和 schema 8 旧格式的 TensorBoard 开关；迁移时
  保留原 `environment_id`，维持隐私随机上下文可复现，并在 schema 2 环境
  checkpoint 中记录 generated-identity provenance；早期 schema 1 重存产物
  仅对规范的自动 ID 使用兼容回退，并在反序列化后重验全部持久化字段。
- JSONL、manifest、checkpoint 仍是审计和恢复来源；TensorBoard 只承担实时
  可视化。
- 根 `README` 已补齐 step、数据、全部配置字段、训练/评估/恢复、TensorBoard
  和最简/正式命令。

**新增验收**

```bash
python -m pytest tests/test_core_layout.py -q --capture=no
python -m pytest tests/test_installation_smoke.py -q --capture=no
python -m pytest tests/training/test_trainer_and_progress.py -q --capture=no
python run_experiment.py --mode train --method flta --smoke \
  --tensorboard --output-root output/tensorboard-smoke
tensorboard --inspect \
  --logdir output/tensorboard-smoke/tensorboard
```

---

## 12. 验收矩阵

| 需求 | 生产责任 | 关键验收 |
|---|---|---|
| 单一环境/时钟 | `Environment.py` | 每 global step 只推进一次 |
| 平台私有状态 | `PlatformEnvironment` | observation 无跨平台字段 |
| 三动作 DDQN | `DDQN.py` | `LOCAL/WAIT/RELEASE` 稳定映射 |
| 仅 RELEASE 公开 | `Environment.py` | public set 精确相等 |
| 统一 auction | `SettlementUtils.py` + `Auction.py` | truth filter 与 opaque sorting/payment 分离 |
| exact deadline 保证 | `RouteUtils.py` + `SettlementUtils.py` | 所有 accepted pickup 可行 |
| drop-off 无 deadline | `Domain.py` | `deadline_s is None` |
| P1 queue 隔离 | `DynamicsUtils.py` | P1 EV 不领取 P2 drop-off |
| 空站立即出站 | `DynamicsUtils.py` | IDLE、无 listener、不 wake、不 recall |
| station 就近 | `GraphUtils.py` | 不按 queue 是否有货筛选 |
| 数据互斥 | `TaskUtils.py` | manifest 全局无重叠 |
| local + FL knowledge | `DDQN.py` + `FederatedLearning.py` | 无实时他平台状态 |
| DDQN 私有 | `DDQN.py` | network/head/replay/optimizer 无 alias |
| 联邦 shared backbone | `FederatedLearning.py` | 仅 shared branch 融合，下一 episode 才激活 |
| masked aggregation | `Privacy.py` | masks 抵消且 server 无 raw delta/shared key |
| 位置混淆 | `Privacy.py` | public payload 无坐标/node |
| DP auction | `Privacy.py` + `Auction.py` | Eq. (16)/(17)、second price |
| 一行 tqdm | `ProgressUtils.py` | 同时只有一条最新进度 |
| 配置唯一 | `config.py` | 新路径不读旧 JSON |
| 公式唯一 | `utility.py` | 调用处无重复公式 |

---

## 13. Milestone 完成定义

### Milestone A：数据和基础规范

- dataset 与完整源一致；
- config/utility/Domain 测试通过；
- 论文冲突和项目扩展有台账。

### Milestone B：通用环境正确

- 图、任务、路线、动力学、结算模块通过；
- station 与 EV 业务规则通过；
- 单平台/多平台 barrier 和隐私 snapshot 通过。

### Milestone C：Greedy 环境闭环

- 一个共享 Environment + N 私有平台可运行；
- Greedy 使用公开 Protocol；
- Phase D 先通过 deterministic doubles；Phase F paper auction services 完成后才宣告生产 cross-loop；
- fixed seed 结果可复现。

### Milestone D：私有 DDQN

- 三动作、online/target/replay/action mask 通过；
- 各平台模型和训练状态完全隔离。

### Milestone E：隐私 auction

- location obfuscation、DP bid、truth validation、reverse Vickrey 通过；
- loser 和策略模型无法访问 exact location。

### Milestone F：联邦知识

- cross-value shared backbone 可 masked aggregate；
- private DDQN 不被平均；
- client-only shared key、version、all-zero no-op、barrier 和 adaptive fusion 通过。

### Milestone G：联合训练

- N 平台同步决策、一次环境推进、分别本地更新；
- auction 和 FL 只在规定 barrier 协调；
- behavior knowledge 在 episode 内冻结，新版本只在 reset 激活；
- 单行进度、checkpoint、evaluation、smoke tests 通过。

### Milestone H：最终可复现

- 全量测试通过；
- dataset/config/seed/partition/model version manifest 齐全；
- 真实数据小规模两次运行结果一致；
- 所有 accepted assignment 通过 lifecycle、capacity、route、deadline 和隐私审计。

---

## 14. 实施时禁止的捷径

- 不把所有本地未匹配 pickup 自动公开。
- 不把 `LOCAL` 失败自动改写为 `RELEASE`。
- 不把联邦模型输出描述成其他平台实时 global state。
- 不做完整 DDQN FedAvg。
- 不共享 replay、optimizer、target network 或 raw transition。
- 不让 Environment 持有 FL model/version/embedding；由 Trainer 组合 policy context。
- 不在 episode 中途激活新 federated knowledge version。
- 不把 serving/drop-off residual 均摊给无关 parcel action。
- 不向 candidate/loser 暴露 exact coordinate、road node 或 route。
- 不让 Auctioneer 访问 truth store、private receipt、EV 或 route。
- 不从公开 round metadata 直接派生 pairwise mask；必须以客户端间私密 `K_ij` 为根。
- 不仅凭 Region center 宣称 deadline 可行。
- 不在 `Environment.py` 中实现图算法、auction 公式或 tensor 更新。
- 不在 `TaskUtils.py` 中做匹配。
- 不在 `RouteUtils.py` 中 commit 状态。
- 不在 `DynamicsUtils.py` 中做 auction。
- 不让后续 drop-off 唤醒空站后已出站 EV。
- 不嵌套 tqdm，不让组件层 print 打断进度。
- 不在代码可运行前删除旧实现。
- 不在正确性验收前做并行化和投机优化。

本计划完成后的预期系统语义是：

```text
共享物理世界与统一时钟
+ 平台私有数据/状态/三动作 DDQN
+ 本地同时决策
+ RELEASE 的 region-only 隐私公开
+ 一次统一 DP reverse auction
+ 精确但不可见的 truth validation
+ 平台私有 replay/梯度更新
+ 慢速 masked federated cross-value knowledge
```
