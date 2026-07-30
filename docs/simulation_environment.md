# 多平台 EV 仿真环境与训练框架

## 1. 文档范围

本文说明当前生产路径的模块职责、环境 API、EV/station 业务规则、三动作
DDQN、隐私拍卖、联邦学习、实验入口和旧实现迁移边界。更细的设计依据和逐任务
验收记录见 `docs/0726_update.md`。

当前设计有三个不可破坏的边界：

1. `Environment` 是唯一物理世界和时钟所有者；
2. 平台策略只能读取自己的 observation、自己的历史和联邦知识表示；
3. 只有 `RELEASE` 进入跨平台公开与 auction，精确真值只在 origin adapter
   和环境 truth kernel 内出现。

## 2. 目录与责任

```text
config.py                         全部可调配置、seed 派生和配置快照
utility.py                        论文公式、DDQN target、奖励与效用纯函数
run_experiment.py                 唯一命令行实验入口

env/
├── Environment.py                Environment/PlatformEnvironment/GlobalClock
├── Domain.py                     不可变实体、协议、观测和结果契约
└── utils/
    ├── GraphUtils.py             有向图加载、最短路缓存、Region/Station 索引
    ├── TaskUtils.py              原始订单读取、互斥数据分割、arrival stream
    ├── RouteUtils.py             精确路线投影、deadline/容量可行性、插入
    ├── DynamicsUtils.py          EV 移动、取派完成、返站、卸载和装载
    ├── SettlementUtils.py        本地/跨平台 truth revalidation 与原子提交
    └── MetricUtils.py            基于事件的累计指标

baseline/
└── Greedy.py                     greedy policy 与 local matcher

flta/
├── DDQN.py                       每平台私有 Double-DQN、replay 和 checkpoint
├── FLTA.py                       本地编码、三动作策略与联邦知识接入
├── Privacy.py                    位置混淆、DP intent、签名和 pairwise mask
├── Auction.py                    仅接收 opaque payload 的 reverse Vickrey
└── FederatedLearning.py          cross-value 客户端/服务器和安全聚合

training/
├── Experiment.py                 生产服务装配、train/eval 与产物管理
├── Trainer.py                    同步多平台训练和 episode-boundary federation
└── utils/ProgressUtils.py        唯一 tqdm/JSONL/TensorBoard 输出入口
```

大写 `flta/*.py` 是当前实现；旧小写 FA2C 模块已从跟踪树归档，见第 13 节。

## 3. 构建和推进

生产装配由 `training.Experiment.build_experiment_runtime` 完成。环境也可以通过
以下接口独立复用：

```python
prepared = Environment.prepare_from_config(config)
environment = Environment.from_prepared(
    config=config,
    prepared=prepared,
    local_matchers=local_matchers,
    release_sanitizers=release_sanitizers,
    cross_bidders=cross_bidders,
    auctioneer=auctioneer,
    serving_quality_tracker=serving_quality_tracker,
)

observations = environment.reset(seed=seed)
observations = environment.observe()
result = environment.step(actions_by_platform)
```

`PreparedEnvironment` 只加载一次道路网络、Region、Station、任务分区和初始
车队。`Environment` 不依赖 DDQN、greedy 或具体 auction 实现，只依赖
`Domain.py` 中的协议。

每个 frame 的顺序固定为：

```mermaid
flowchart LR
    A["冻结同一 frame 的各平台 observation"]
    B["各平台同时产生 LOCAL / WAIT / RELEASE"]
    C["校验完整 action barrier"]
    D["本地 proposal 独立规划并统一提交"]
    E["RELEASE 位置混淆并收集全部 sealed intents"]
    F["truth filter → opaque auction → winner 再验证"]
    G["统一移动 EV、处理到达与 station"]
    H["发布各平台私有结果，时钟推进一次"]
    A --> B --> C --> D --> E --> F --> G --> H
```

任一平台缺 action、frame 不一致、组件违反隐私契约或提交前验证失败时，不发布
半完成的新世界。

## 4. 数据、Region、Station 与平台

- 道路网络使用 Chengdu GraphML 的有向边；distance 和 path 接口分离。
- Region 与物理 Station 是全局资源，不属于任何平台。
- 每个平台从统一订单源获得互斥的 pickup/drop-off 子集；manifest 记录源
  record ID、platform ID、seed 和 fingerprint。
- 每个平台独立选择活跃 Region，并随机生成自己的 EV；不同平台数据、车队、
  DDQN、replay、optimizer 和随机数发生器不共享可变对象。
- pickup deadline 由 `ParcelConfig` 生成，绝不把数据文件的第三列当 deadline。
- drop-off 的 `deadline_s` 恒为 `None`。

`StationInventory` 的逻辑队列键是：

```text
(station_id, origin_platform_id)
```

因此 P1 EV 到达任一物理 Station 后，只能装载该 Station 的 P1 queue；P2
任务不会被 P1 EV 领取。队列按 arrival time 和稳定 parcel ID 实现 FCFS。

## 5. EV 业务状态

容量采用占用量语义：

- 派送一个 drop-off：`load_count` 减少，释放容量；
- 取到一个 pickup：`load_count` 增加，占用容量；
- 到 Station：卸下全部 onboard pickup，再从本平台 queue 装载 drop-off。

当 EV 已满且当前路线不再包含 drop-off 时，环境向最近可达物理 Station 插入
return stop。Station 选择不受 Region 或 queue 是否有货限制，所以 EV 可以
跨 Region 返站。

到站后的关键规则：

1. 先卸下 pickup；
2. 只从 `(station_id, ev.platform_id)` queue 按 FCFS 装载；
3. 若没有可装载 drop-off，EV 仍立即完成这次到站流程并变为 `IDLE`；
4. 不创建 listener/waiter，也不因后续 drop-off 到货召回或“唤醒”该 EV。

这里的“出站”表示结束 station 服务、可继续被正常调度；不要求凭空生成一段
无目标行驶路线。

## 6. 路线插入和可行性

`RouteUtils.InsertionPlanner` 只在已有 stop 相对顺序不变的前提下插入一个
pickup。若 EV 正在行驶，当前 active leg 的首 stop 被锁定，不能把新任务插到
它之前。

每个候选都使用精确有向道路距离重新投影：

- 新 pickup 必须在自己的 deadline 前到达；
- 已接受 route 中所有 pickup 仍必须在各自 deadline 前到达；
- 每个 stop 后的负载必须位于 `[0, max_capacity]`；
- pickup 必须在 EV service radius 内；
- 不可达路线直接判为不可行；
- station return 之后不能继续插 pickup。

`routing.insertion_candidate_limit` 只限制返回给下游的候选数量。规划器仍检查
所有插入位置，再保留精确最优的 N 个，因此不会用截断遍历来跳过 deadline 或
容量验证。

策略生成的 option 不是最终授权。`SettlementEngine` 在本地提交、cross bidder
资格过滤和 winner commit 时基于最新 canonical world 再验证；并发冲突时可以
重规划或拒绝，不会执行 stale route。

## 7. 三动作 DDQN

动作编号是稳定公共契约：

| 编号 | 动作 | 含义 |
|---:|---|---|
| 0 | `LOCAL` | 请求本平台 matcher 将 pickup 插入本平台 EV |
| 1 | `WAIT` | 当前 frame 不分配，下一 frame 重新决策 |
| 2 | `RELEASE` | 进入位置混淆、DP bidding 和统一 auction |

每个平台的 `PrivateDDQNAgent` 独立拥有 online network、target network、
optimizer、replay、exploration RNG 和 checkpoint state。DDQN 输入为：

```text
本平台当前 observation
+ 本平台自己的 RELEASE 历史
+ 联邦 cross-value model 在本地允许特征上生成的 knowledge embedding
```

knowledge embedding 不是其他平台的实时 global state。DDQN 不接收其他平台
EV、parcel、route、queue、动作、bid 或 ID-level history。

## 8. 本地阶段、跨平台阶段与训练

训练时所有平台共享一个 episode/barrier，但模型更新互相独立：

1. 对同一 frame 同时编码各平台私有状态；
2. 各私有 DDQN 同时决定三动作；
3. 环境先处理 local proposal，再统一处理所有 RELEASE；
4. 环境一次发布所有平台结果；
5. 各平台只把自己的 transition 写入自己的 replay 并独立 optimize；
6. 每个 step 只推进一次全局时钟。

`MultiPlatformTrainer.run_federation_round()` 只允许在 episode boundary 调用，
且不推进环境时钟。配置达到 `federated.round_interval_episodes` 时：

- 各平台用自己的 RELEASE outcome 样本训练本地 cross-value working copy；
- readiness barrier 完整后才授权上传；
- 上传的是 shared backbone 的量化 masked delta，不是完整 DDQN；
- server 看不到 raw client delta 或 pairwise secret；
- 新知识版本在下一 episode 开始时统一激活，episode 内版本保持冻结。

缺少所需 contributor 时该轮 abort；当前没有把 participant-dropout recovery
包装成已实现能力。

## 9. 隐私矩阵

| 边界 | 允许读取/传递 | 禁止读取/传递 |
|---|---|---|
| Origin local policy | 自己 pickup 精确位置、自己 EV/route/queue、自己历史、FL embedding | 其他平台实时状态 |
| Origin release sanitizer | 自己选择 RELEASE 的完整 parcel truth | 其他平台 truth |
| `PublicParcelDescriptor` | opaque parcel token、obfuscated Region、fare、frame ID | parcel ID、坐标、road node、deadline、route、EV |
| Candidate platform | 公共 descriptor、自己的 planning state | origin 精确位置、其他 bidder 状态 |
| Auction server | opaque lot、已验证 noisy intent、公开 serving quality | private receipt、true bid 分量、vehicle/route、坐标 |
| Environment truth kernel | 精确 parcel、vehicle、route、deadline | 不向 auction/public 回传真值 |
| FL server | readiness、masked shared delta、sample count | raw delta、完整 DDQN、replay、optimizer、pairwise key |

Manifest 和 JSONL 日志不得保存 pairwise shared secret、DP private RNG key 或
其他 runtime capability。

Task-level FL feature schema v2 只允许归一化 deadline slack、本平台可行 EV
比例、本平台最小增量距离/时间摘要、origin/candidate role，以及本平台相似历史的
success/return 摘要。类型不提供 exact node、坐标、route、parcel ID 或其他平台
状态字段；candidate 无法获得的项目编码为 `0`，并由独立 availability mask 区分
“不可用”和真实零值。前 8 个业务特征固定，随后是 6 个逐字段 mask，剩余维度只补零。

## 10. 配置、公式与可复现性

所有新路径参数只在 `config.py` 定义。主要 section：

| Section | 内容 |
|---|---|
| `PathConfig` | 数据、图、Region/Station、输出路径 |
| `GraphConfig` | 图字段和 shortest-path source cache |
| `RegionConfig` / `StationConfig` | 全局数量和构建方式 |
| `DatasetConfig` | 时间窗口、平台任务数量、稀疏分布、坐标转换 |
| `ParcelConfig` | pickup deadline policy、fare、capacity units |
| `EVConfig` | 每平台 EV 数、速度、容量、范围、drop-off 装载目标 |
| `RoutingConfig` | EV shortlist、top-K、插入候选上限、landmark |
| `RewardConfig` / `AuctionConfig` | reward ledger 与拍卖参数 |
| `PrivacyConfig` | LSH/MD5 兼容参数、DP epsilon/sensitivity |
| `DDQNConfig` | 网络、replay、epsilon、target sync |
| `FederatedConfig` | shared model、轮次、adaptive fusion、安全聚合 |
| `TrainingConfig` / `ProgressConfig` | episode、评估、checkpoint、单行进度 |

TensorBoard 默认关闭；`TrainingConfig.tensorboard_enabled` 控制是否写入
episode scalar，`PathConfig.tensorboard_log_dir` 控制输出根目录。JSONL 仍是
完整结构化审计日志。Checkpoint 使用排除输出/监控字段的 behavioral
fingerprint；schema 7 full-snapshot fingerprint 以及 schema 8 旧格式的
TensorBoard 开关保留显式迁移兼容。旧格式恢复后沿用原 `environment_id`，
避免改变依赖 frame identity 的隐私随机上下文；schema 2 环境 checkpoint
同时记录 generated-identity provenance，拒绝无关的显式环境 lineage。早期
schema 1 重存产物没有 marker，只允许规范的 `environment:<20 hex>` 自动 ID
进入兼容回退。反序列化后必须重新校验 schema allowlist、ID、fingerprint、
episode counter 和 marker。

`utility.py` 是公式唯一来源，包含 local/cross utility、论文 bid/DP bid、
reverse-Vickrey payment、adaptive fusion、DDQN target 和 ledger 合计。调用
模块不应复制这些公式。

`ExperimentConfig.master_seed` 按用途和 platform ID 派生独立 seed。运行输出
保存配置 fingerprint、partition fingerprint、seed audit、模型/联邦版本和
process audit，以支持同配置复验。

## 11. 命令、checkpoint 和产物

```bash
# Greedy 对照
python run_experiment.py --mode train --method greedy --smoke \
  --output-root output/smoke

# 私有 DDQN + DP auction + masked FL
python run_experiment.py --mode train --method flta --smoke \
  --tensorboard --output-root output/smoke

# 另一终端启动实时面板
tensorboard --logdir output/smoke/tensorboard --port 6006

# 从上述 smoke checkpoint 评估
python run_experiment.py --mode eval --method flta --smoke \
  --output-root output/smoke

# 显式 checkpoint
python run_experiment.py --mode eval --method flta \
  --checkpoint /absolute/path/to/trainer.pt
```

典型产物：

- `manifests/*-partition.jsonl`：数据互斥与来源审计；
- `manifests/*-experiment.json`：配置、模型版本和最终摘要；
- `manifests/*-trainer.json`：训练 seed、版本和 barrier audit；
- `logs/*.jsonl`：结构化事件；
- `checkpoints/*/trainer-episode-*.pt`：环境、DDQN、历史和 FL 数值状态。
- `tensorboard/flta-train/events.out.tfevents.*`：episode 级 reward、step 和
  联邦版本 scalar。

运行中只显示一条自动覆盖的 tqdm 进度行；最终 JSON 摘要由
`run_experiment.py` 打印。

性能报告：

```bash
python benchmarks/benchmark_environment.py \
  --output-root /tmp/fa2c-benchmark \
  --report /tmp/fa2c-benchmark/report.json

python benchmarks/benchmark_environment.py \
  --output-root /tmp/fa2c-benchmark-next \
  --baseline /tmp/fa2c-benchmark/report.json
```

耗时只应与同一机器、同一依赖环境的 baseline 比较。稳定门禁还要求候选上限
未超出、cache 有统计、truth revalidation 非零，以及 feasibility/privacy/
barrier guard 全为真。

## 12. 论文复现与项目扩展

下表避免把项目补全内容误称为论文原始机制：

| 类别 | 当前实现 |
|---|---|
| 论文直接依据 | Algorithm 1–2 位置混淆、Eq. (15) 兼容 MD5、Eq. (16) DP noise、Eq. (17) noisy bid、最低 bid winner、第二价 payment、Eq. (13) adaptive fusion、Eq. (14) pairwise mask |
| 论文未闭合的边界约定 | 单 bidder 以自身 noisy bid 支付；collision/fallback、serving-quality 冷启动与窗口、runtime key/capability 协议 |
| 项目扩展 | `LOCAL/WAIT/RELEASE` 三动作 DDQN、WAIT 语义、truth-kernel exact feasibility、跨平台 winner 的 route commit、cross-value shared backbone、完整 DDQN 私有、episode-boundary knowledge activation |

truth-kernel 过滤会改变候选集合、winner 和 payment；因此论文针对原机制的
truthfulness、individual rationality 或 profitability 结论不能自动迁移到本
项目扩展，除非另行给出证明。

MD5 仅用于论文兼容 signature，不宣称现代密码学安全性。Pairwise masking 只
按当前威胁模型描述，不宣称抵抗任意串谋。

## 13. 旧实现归档结果

旧实现已从 Git 跟踪树移除，并在当前工作副本的受忽略 `legacy/` 下保留本地
恢复副本。长期恢复来源是 Git 历史。

| 旧对象 | 当前用途/问题 | 迁移目标 |
|---|---|---|
| `Platform.py` | 旧连续 batch/固定 bid-or-not 入口，读取 `experiment.json` | `run_experiment.py --method greedy|flta` |
| `TrainBidPolicy.py` | 旧 FA2C、嵌套 tqdm、直接 print、TensorBoard/Matplotlib | `training/Trainer.py` + JSONL + 单行进度 |
| `config/experiment.json` | 旧环境/auction 配置 | `config.py` typed dataclasses |
| `config/rl_settings.json` | 旧 FA2C 超参数 | `DDQNConfig`、`FederatedConfig`、`TrainingConfig` |
| `flta/auction.py` | 旧公开 auction | `flta/Auction.py` |
| `flta/data.py` | 旧初始化和 `pytz` 数据流 | `env/utils/TaskUtils.py` |
| `flta/engine.py` | 旧 batch world | `env/Environment.py` |
| `flta/federated.py` | 旧 FA2C/Actor 聚合 | `DDQN.py` + `FederatedLearning.py` |
| `flta/matching.py` | 旧 schedule 插入和 home-station 返站 | `RouteUtils.py` + `DynamicsUtils.py` |
| `flta/models.py` | 旧可变实体 | `env/Domain.py` |
| `flta/monitoring.py` | 旧 dashboard | `ProgressUtils.py` + JSONL/TensorBoard |
| `flta/privacy.py` | 旧简化混淆 | `flta/Privacy.py` |
| `flta/router.py` | 旧无向 router | `env/utils/GraphUtils.py` |
| `benchmarks/benchmark_simulation_hotpaths.py` | 旧 FA2C 热路径基准 | `benchmarks/benchmark_environment.py` |
| `tests/test_flta.py`、`tests/test_performance_regressions.py` | 旧路径回归保护 | 归档旧实现时同步迁移/删除 |

`flta/__init__.py` 不再导出旧 `FLTAEngine` 或旧 mutable models。当前唯一
入口是 `run_experiment.py`，当前性能基准是
`benchmarks/benchmark_environment.py`。

数据目录下的 cache/summary JSON 是道路数据产物，不属于旧配置 JSON，不能随
上述归档误删。不要把本地 `legacy/` 重新加入 import path 或 Git 跟踪树。
