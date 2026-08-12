# Federated Auction Simulation

面向多平台 EV 取派任务的同步仿真与训练框架。每个平台独立训练
`LOCAL / WAIT / RELEASE` origin DDQN；在 contribution-aware 机制中还独立训练
`BID / SKIP` candidate DDQN。平台只能观察本地状态、自己的历史和联邦
cross-value 知识表示；只有 `RELEASE` 包裹进入统一隐私拍卖。

## 0. 2026-08-09 论文方法对齐与运行说明

本轮以最新方法正文为准，并以 `paper/111.md` 作为状态输入的详细定义。实验段尚未
同步修改，因此 README 只记录已经落地并通过测试的代码行为，不把 smoke 或单次性能
验收结果写成论文实验结论。

### 0.1 本轮主要修改

- 四个平台共享道路、Region 和 Station 位置，但使用显式互斥、稳定轮转的数据源映射；
  各平台独立维护 observation、EV、路线和 step 状态，只在 cross 阶段交互。
- 所有平台使用同一全局物理时钟和 batch barrier。提前完成的平台等待其余平台，整个
  联合 step 成功后才统一推进一次时钟。
- origin DDQN 输入固定为 6 维：5 个顺序本地特征
  `[T, fare_norm, urgency, mean_urgency, demand_capacity_ratio]` 加 1 个联邦
  cross-value 标量。包裹按 deadline、arrival、ID 稳定排序，并在 shadow route 上
  逐个更新容量和可行动作 mask。
- `LOCAL` 使用精确贪心路线插入；只要车辆容量和 deadline 可行，同一 EV 可以连续插入
  多个包裹。默认不使用 KM 匹配。
- `RELEASE` 后包裹立即离开 origin 决策流并进入持久 cross pool；未立即匹配时继续留在
  池中，完成时回传实际 origin 收益，过期时回传零收益。
- 联邦模型只学习论文定义的单一 cross-value 标量，主流程使用清文 FedAvg。加密、解密
  和 DP masking 不属于本轮主流程实现要求，正式默认模式为
  `region_non_dp_fl_clear`。
- DDQN replay 单位改为已完成的物理 batch。一个 batch 内的有序状态/动作共享结算收益
  和下一非空 batch 的首状态；Huber loss 先在 batch 内平均，再在采样 batch 间平均。
- 四个平台的状态构建、动作推理、DDQN 更新、FL 本地训练和 cross bidder 路线规划均可
  并行；拍卖验证、结算、结果发布和全局时钟仍按固定平台顺序执行，以保证可复现。
- 最短路径使用有界共享缓存，并复用路线投影、插入证据和 truth revalidation 结果。
  `candidate_ev_limit` 与 `insertion_candidate_limit` 默认均为 `None`，即默认执行精确
  全量搜索；只有显式设置正整数时才启用近似预筛选。
- 所有正式默认值集中在 `arguments.py`，`config.py` 负责类型、约束、序列化与派生关系；
  命令行可重复使用 `--set DOTTED.PATH=JSON_VALUE` 覆盖任意已声明字段。
- 训练与评估同时写 TensorBoard、CSV 和 PNG：训练按 episode，评估按同步物理 step；
  输出 P1--P4 对比和按分子/分母加权汇总的 `ALL`，并记录 RELEASE（`a=2`）比例、
  origin cross 收益占比与 cross economy 收益占比。

DDQN replay checkpoint 的结构版本已升级为 2。旧版逐包裹 replay checkpoint 会被明确
拒绝，不能直接恢复到当前批级训练逻辑。

### 0.2 Conda 环境

Windows 上推荐直接使用仓库中的环境定义：

```powershell
conda env create -f environment.yml
conda run -n flta-win python -m pytest -q
```

若环境已经存在，可更新并重新验证：

```powershell
conda env update -n flta-win -f environment.yml --prune
conda run -n flta-win python -m pytest -q
```

运行环境固定 `setuptools<82` 与 `tensorboard>=2.16,<2.21`；本轮不升级到
TensorBoard 2.21+。可用
`conda run -n flta-win python -c "from torch.utils.tensorboard import SummaryWriter; import tensorboard; print(tensorboard.__version__)"`
确认安装边界。

本轮最终全量结果为 `598 passed`。

### 0.3 查看最终配置并启动训练

先检查 smoke profile 解析后的完整配置和覆盖审计，不启动训练：

```powershell
conda run -n flta-win python run_experiment.py `
  --mode train --method flta --smoke `
  --print-resolved-config
```

运行四平台真实数据 smoke：

```powershell
conda run -n flta-win python run_experiment.py `
  --mode train --method flta --smoke `
  --output-root output/update-0811/smoke-60
```

运行 512 包裹的单轮验收配置（4 平台，每平台 64 pickup、64 drop-off、10 辆 EV；
它不是轻量 smoke，也不应用于正式训练结论）：

```powershell
conda run -n flta-win python run_experiment.py `
  --mode train --method flta --smoke `
  --output-root output/update-0811/acceptance-512 `
  --set dataset.max_source_records=10240 `
  --set dataset.pickup_count_per_platform=64 `
  --set dataset.dropoff_count_per_platform=64 `
  --set dataset.active_regions_per_platform=10 `
  --set dataset.pickup_window_duration_s=600 `
  --set dataset.dropoff_window_duration_s=600 `
  --set ev.vehicles_per_platform=10 `
  --set routing.candidate_ev_limit=null `
  --set routing.insertion_candidate_limit=null `
  --set simulation.end_time_s=26400 `
  --set training.total_episodes=1 `
  --set training.max_steps_per_episode=40 `
  --set training.evaluation_interval_episodes=1 `
  --set training.checkpoint_interval_episodes=1 `
  --set federated.round_interval_episodes=1
```

恢复训练时显式传入 checkpoint：

```powershell
conda run -n flta-win python run_experiment.py `
  --mode train --method flta --smoke `
  --checkpoint output/update-0811/smoke-60/checkpoints/flta-train/trainer-episode-000003.pt `
  --output-root output/update-0811/smoke-60
```

### 0.4 正式默认设置摘要

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `simulation.platform_num` | 4 | 同步训练平台数 |
| `dataset.pickup_count_per_platform` | 100 | 每平台 pickup 数 |
| `dataset.dropoff_count_per_platform` | 25 | 每平台 drop-off 数；正式默认合计约 500 包裹 |
| `derived.total_parcels` | 500 | `platform_num * (pickup_count_per_platform + dropoff_count_per_platform)`；写入 resolved config 与 manifest |
| `ev.vehicles_per_platform` | 10 | 每平台 EV 数 |
| `ev.vehicle_capacity` | 5 | 单车容量 |
| `simulation.step_size_s` | 20 | 全局物理时钟步长 |
| `training.cpu_workers` | 4 | 平台级并行工作线程数 |
| `training.torch_cpu_threads` | 1 | 每个 Torch CPU 计算线程数 |
| `ddqn.local_feature_dim` | 5 | 顺序本地状态维度 |
| `ddqn.release_history_dim` | 0 | RELEASE 历史不进入 Q 网络 |
| `ddqn.federated_embedding_dim` | 1 | 联邦 cross-value 标量维度 |
| `ddqn.batch_size` | 64 | 每次均匀采样的已完成物理 batch 数 |
| `ddqn.replay_capacity` | 100000 | 每平台保存的物理 batch 上限 |
| `federated.round_interval_episodes` | 10 | FL 聚合间隔 |
| `federated.local_epochs` | 1 | 每轮本地训练 epoch |
| `routing.candidate_ev_limit` | `None` | 精确枚举全部 EV |
| `routing.insertion_candidate_limit` | `None` | 精确枚举全部插入位置 |
| `training.total_episodes` | 1000 | 正式训练 episode 数 |
| `training.device` | `cuda` | 正式默认训练设备；无 CUDA 时需通过 `--set` 改为 `cpu` |
| `training.tensorboard_enabled` | `True` | 写入 episode 与评估 step 指标 |
| `training.plot_enabled` | `True` | 输出 CSV 与 PNG 曲线 |
| `training.plot_smoothing_window` | 10 | 移动平均和滚动标准差窗口 |

Workload 与输出目录按用途隔离：`smoke-60` 是四平台 `12+3/平台=60 total` 的快速验证；
`standard-500` 是正式默认 `100+25/平台=500 total`；`stress-2000` 是
`400+100/平台=2000 total` 的性能压力 profile。`--smoke` 只选择前者，不能与
`--config` 或 stress 覆盖混写。每次先运行 `--print-resolved-config`；其
`config_resolution.source`、`derived.total_parcels`、mechanism/economics 版本与显式
output root 共同标记 manifest 的 workload identity。

本机 512 包裹单轮验收中，40 个 joint step 与 40 次时钟推进完全一致；训练和评估的
80 次 step 调用总 wall time 约 10.74 秒，平均约 134.29 ms，P95 约 252.43 ms，
最短路径缓存命中率约 99.956%。该结果只用于确认流程与性能保护，不代表正式论文结果。

默认 `paper_baseline` 不启用可选的 contribution-aware candidate DDQN。该遗留模式的
延迟 winner 收益归因不属于当前论文主方法，正式实验不要在未单独验证前切换到该模式。

## 0.5 2026-07-29 审查与改造状态

2026-07-29 的历史审查、实施计划和 ADR 保留在本地 `docs/` 目录；该目录从
2026-08-09 起不再纳入 Git，当前可复现入口与默认设置以本 README 为准。

实施状态：Phase 0–8 的代码闭环已完成；Phase 9 已提供可复现实验矩阵、artifact
完整性门禁和 final-test 隔离。真实多 seed 论文结果仍必须由正式算力运行后填写，
当前文档不把 synthetic/smoke 结果写成论文结论。

| 项目 | 当前状态 |
|---|---|
| 环境全局时钟、action barrier、影子状态和原子发布 | 已实现并有测试保护 |
| 完整 origin/serving 收益报告 | 已实现；七分量 ledger 与动作 reward 分开输出 |
| strict JSON 完整配置与 resolved-config 审计 | 已实现；未知/未生效字段 fail-fast |
| candidate-side `BID/SKIP` RL | 已实现每平台独立二动作 DDQN、终止样本归因、replay 与 checkpoint |
| 累计合作贡献正向影响获胜概率 | `contribution_aware_v1` 已实现；10k paired-DP 分析呈单调上升，默认仍保留 paper baseline |
| 独立 train/validation/test 输入与 fleet | 已实现 held-out source、独立 fleet、detached validation、显式 one-shot final-test |
| 数据/地图/Region/Station/fleet adapter 与阶段输出 | 成都与 synthetic adapter、异构平台 fleet、统一 StageReporter 已实现 |
| 路由去重、批量 DDQN 和端到端 GPU 优化 | 路由证据复用、batch action、batch replay collate 已实现；当前机器无 CUDA，激进 CUDA 优化未启用 |
| 多 seed、held-out 论文实验 | runner 与 artifact gate 已实现；真实正式运行和论文统计仍待执行 |

实施顺序固定为：不变量与基线仪表 → 完整收益报告 → 配置/划分/复现 → 累计合作
ledger → 版本化拍卖 → candidate-side RL → reward/FL/资源耦合 → 环境参数化与阶段输出
→ 性能优化 → 论文实验。每个阶段的修改点、测试、planned commit、实际 SHA 和回滚信息都在
本地 `docs/0729_update.md` 的台账中维护；通过对应质量门前，不把计划能力描述为当前能力。

## 1. 当前项目结构

```text
config.py                         全部 typed 配置、seed 和配置快照
utility.py                        效用、bid、payment、reward、DDQN target 等公式
run_experiment.py                 唯一命令行入口

env/
├── Preparation.py                成都/synthetic 环境准备 adapter
├── Environment.py                唯一物理世界、全局时钟和同步 step
├── Domain.py                     实体、观测、动作和结果契约
└── utils/
    ├── GraphUtils.py             有向道路图、Region/Station、最短路缓存
    ├── TaskUtils.py              原始订单、互斥平台分割、arrival stream
    ├── RouteUtils.py             路线投影、插入、容量和 deadline 可行性
    ├── DynamicsUtils.py          EV 移动、取派、返站、卸载和装载
    ├── SettlementUtils.py        本地/跨平台复核和原子提交
    └── MetricUtils.py            生命周期和效用指标

baseline/Greedy.py                greedy 对比算法
flta/DDQN.py                      每平台私有 Double-DQN
flta/FLTA.py                      三动作策略和本地/跨平台编排
flta/Privacy.py                   位置混淆、DP bid、签名和 masking
flta/Auction.py                   版本化 baseline / contribution-aware auction
flta/FederatedLearning.py         cross-value 联邦学习与安全聚合
training/Experiment.py            实验装配、train/eval 和产物
training/Trainer.py               同步多平台训练与 episode barrier
training/utils/ProgressUtils.py   单行 tqdm、JSONL、TensorBoard
training/utils/MetricPlotUtils.py CSV、平台对比曲线、移动平均与波动阴影
experiments/run_paper_matrix.py   多 seed RL/FL 对照矩阵与 artifact 门禁
```

旧 FA2C 入口、小写 `flta` 模块及其专属测试/基准已从 Git 跟踪树移除。本机保留
在被忽略的 `legacy/` 中，长期恢复以 Git 历史为准。

历史仿真说明、重构依据和审查台账仍保存在本地被忽略的 `docs/` 目录；仓库对外说明
以本 README、`arguments.py` 的正式默认值和 `run_experiment.py --help` 为准。

## 2. 安装与数据准备

要求 Python 3.11 或更高版本。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell 激活命令为：

```powershell
.\.venv\Scripts\Activate.ps1
```

`requirements.txt` 会在 Windows 条件安装 `tzdata`，供
`ZoneInfo("Asia/Shanghai")` 使用；Linux/macOS 通常使用系统 IANA 时区库。

Chengdu 原始订单不会提交到 Git。默认目录必须为：

```text
dataset/Didichuxing/Chengdu/dataset/
├── order_20161101 ... order_20161110   train
├── order_20161111 ... order_20161120   validation
└── order_20161121 ... order_20161130   test
```

正式默认配置要求以上 30 个精确文件。smoke 仍保持四个平台数据互斥：P1--P4
分别读取 `01/02/03/04` 作为 train、`11/12/18/14` 作为 validation、
`21/22/23/24` 作为 test；所有平台共享同一套 Station 和道路位置。

默认还使用以下已跟踪道路数据：

```text
dataset/Didichuxing/Chengdu/roadnetwork/chengdu.graphml
dataset/Didichuxing/Chengdu/roadnetwork/regions/region_nodes.data
dataset/Didichuxing/Chengdu/roadnetwork/regions/region_centers.data
```

在 Bash 中检查输入：

```bash
test -d dataset/Didichuxing/Chengdu/dataset
test -f dataset/Didichuxing/Chengdu/roadnetwork/chengdu.graphml
test -f dataset/Didichuxing/Chengdu/dataset/order_20161118
ls dataset/Didichuxing/Chengdu/dataset/order_* | head
```

PowerShell 等价检查为：

```powershell
Test-Path 'dataset/Didichuxing/Chengdu/dataset' -PathType Container
Test-Path 'dataset/Didichuxing/Chengdu/roadnetwork/chengdu.graphml' -PathType Leaf
Test-Path 'dataset/Didichuxing/Chengdu/dataset/order_20161118' -PathType Leaf
Get-ChildItem 'dataset/Didichuxing/Chengdu/dataset/order_*' |
    Select-Object -First 10
```

## 3. 最简运行命令

没有成都数据时，先运行不读取任何外部输入的 synthetic 全闭环：

```bash
# 两个平台、2 个 episode；包含 origin/candidate DDQN、FL、checkpoint 和 validation
python run_experiment.py \
  --mode train \
  --method flta \
  --synthetic \
  --output-root output/synthetic-run

# 使用训练 checkpoint，在 validation split 上无探索评估
python run_experiment.py \
  --mode eval \
  --method flta \
  --synthetic \
  --output-root output/synthetic-run
```

准备好成都数据后运行四平台真实数据 smoke：

```bash
python run_experiment.py --mode train --method greedy --smoke
python run_experiment.py --mode train --method flta --smoke

# 自动读取上一条命令生成的 smoke checkpoint
python run_experiment.py --mode eval --method flta --smoke
```

`--synthetic`、`--smoke` 和 `--config PATH` 是互斥的 base profile。`--smoke` 会运行
完整的四平台快速验证 profile，不能与 `--config` 组合；选定 base 后可使用 `--set`（以及
`--master-seed`、`--output-root`、TensorBoard 开关）覆盖字段。Synthetic 用于安装、
CI 和流程演示；两者都不代表论文正式实验规模。阶段信息写 stderr，唯一最终 JSON 写 stdout。

## 4. 环境构建与 `step` 逻辑

`training.Experiment.build_experiment_runtime()` 依次完成：

1. 根据 `dataset.adapter` 显式选择 `chengdu` 或 `synthetic`；
2. 构建有向路网、全局 Region 和物理 Station；
3. 读取/生成 train、validation、test 三个互斥任务池；
4. 为每个 split 独立分区，并按平台默认值或 `ev.platform_overrides` 生成 EV；
5. 构建一个共享物理世界及各平台私有 `PlatformEnvironment`；
6. 注入 greedy 或 FLTA 所需的 matcher、privacy、auction 和 trainer。

环境本身与算法解耦，也可通过
`Environment.prepare_from_config()` 和 `Environment.from_prepared()` 独立构建。
成都 adapter 保留 GraphML、七列订单、CRS 转换和预计算 Region/Station 契约；
synthetic adapter 生成 tiny directed graph 和确定性任务池。两者只负责准备不可变输入，
都不持有或推进全局时钟。

CLI 统一输出以下阶段的 `[START] / [DONE] / [FAIL]` 事件，并将同一 schema 写入
`logs/stages.jsonl`：

```text
config_resolve → graph_load → region_build → station_build
→ dataset_parse → split_build → platform_partition → fleet_init
→ runtime_assemble → episode_train/episode_evaluate
→ federation_round → checkpoint_save → finalize
```

一次联合决策由以下 barrier 组成：

```text
冻结同一 frame
  → 所有平台基于各自私有 observation 同时决策
  → 校验完整 action barrier
  → 每个平台按 deadline/价值稳定顺序在私有 shadow fleet 上生成本地 proposal
  → 校验完整 action barrier，并按确定顺序统一提交本地 proposal
  → 汇总所有 RELEASE，候选平台作 BID/SKIP，再统一 privacy filter 与 auction
  → 移动全部 EV，处理取件、派送、返站、卸载和装载
  → 释放下一时刻到货、处理 deadline/terminal 边界
  → 原子发布各平台私有结果
  → 全局时钟只推进一次
```

`Environment.step(actions_by_platform)` 要求平台集合完整，所有 action 必须引用
同一个 frame。函数先在 world、station inventory、arrival stream 和 EV
runtime 的工作副本上结算；只有整个 frame 成功才替换 canonical state，因此
不会向部分平台发布半完成结果。

训练层只在 `Environment.step()` 返回权威结果后更新批级 replay：

```text
同平台物理 batch 的有序 state/action/mask
  → 联合环境 step
  → 计算该 batch 的累计结算收益 R_i,b
  → 等待下一非空物理 batch 的真实首状态
  → 将整个已完成 batch 写入本平台 origin replay
  → 批内动作共享 DDQN target，loss 先批内平均

RELEASE 的联邦授权 context
  → 持久 cross pool / auction / 服务完成或过期
  → 用实际 origin 标量收益或零收益生成 FL 样本

每个平台分别 optimize online network
  → 按间隔同步 target network
  → episode 结束后才允许 FL round / validation / checkpoint
```

可选 `contribution_aware_v1` 的 candidate `BID/SKIP` learner 不属于当前论文主流程；
默认 `paper_baseline` 不创建该 learner。

三动作含义固定：

| 编号 | 动作 | 行为 |
|---:|---|---|
| 0 | `LOCAL` | 尝试插入本平台 EV 路线 |
| 1 | `WAIT` | 本 frame 不分配，下一 frame 重新决策 |
| 2 | `RELEASE` | 只公开授权 descriptor，进入持久 cross pool 等待匹配与完成 |

## 5. EV、Station 与路线业务规则

- Station 是全局物理资源，EV 不固定归属某个 Station 或 Region。
- Station 的逻辑队列以 `(station_id, origin_platform_id)` 隔离；P1 EV 只能
  领取该 Station 的 P1 drop-off queue。
- Drop-off queue 采用 arrival time + 稳定 parcel ID 的 FCFS 顺序。
- EV 完成 drop-off 后释放容量，完成 pickup 后占用容量。
- EV 满载且剩余路线没有 drop-off 时，返回最近可达 Station，可以跨 Region。
- 到站先卸下全部 onboard pickup，再从本平台队列装载 drop-off。
- 如果该队列为空，EV 仍结束本次 Station 服务并进入 `IDLE`；不会注册监听器，
  也不会被后续 drop-off 到货“唤醒”。
- Drop-off 没有 deadline；pickup 必须在自身 deadline 前到达。
- 新插入 pickup 不得破坏已接受 pickup 的 deadline、路线顺序或容量约束。
- 策略候选不是最终授权；本地提交、cross bidder 和 winner commit 均按最新
  truth state 重新做精确有向最短路可行性验证。

## 6. 数据集格式、切分与复现

Chengdu `order_*` 每行必须恰好七列：

| 列 | 含义 | 当前用途 |
|---:|---|---|
| 0 | raw order ID | 参与 canonical ID |
| 1 | start epoch seconds | 转为 `Asia/Shanghai` 当日到达秒数 |
| 2 | trip end/time 字段 | 明确忽略，不作为 deadline |
| 3–4 | pickup 经度、纬度 | pickup 任务位置 |
| 5–6 | drop-off 经度、纬度 | drop-off 派送目的地 |

读取和分割规则：

1. `train_source_files`、`validation_source_files`、`test_source_files` 必须是
   非空、互斥的精确文件名；缺失文件或跨 split 复用立即失败，不使用 glob 或回退。
2. 只保留配置时间窗内的严格七列记录，GCJ-02 坐标转换为 WGS84；忽略的 trip-end
   不参与 ID。
3. 内容语义 hash 不含源文件名，用于跨文件、跨 split 泄漏检查；canonical ID
   额外带源文件名，用于来源审计。
4. 每个 split 独立按语义 hash 确定性截取至 `max_source_records`。该 cap 发生在
   map-match 前；随后才剔除超过 `max_map_match_distance_m` 的记录。
5. 每个 split 使用独立 partition seed 和 fleet seed，分别生成 task partition、
   EV fleet 与 prepared fingerprint；validation/test 不会回退到 train。
6. split 内所有平台先独立选择稀疏活跃 Region，再从该 split 的全局候选池无放回分配；
   同一个 canonical order 最多属于一个平台且只作为一种 parcel type。
7. Pickup deadline 在分割完成后按 `ParcelConfig` 生成；Drop-off 根据目的 Region
   落到全局 Station 的平台私有队列。
8. `train` 只激活 train；`eval` 重建隔离的 validation mutable stack；`test`
   只有显式 `--allow-final-test` 才能激活，且同一 method/output root 已存在 test
   manifest 时拒绝重复执行。三个 split 的 source/ID/fingerprint 均写入 sidecar。

修改 seed 会改变确定性分割；相同输入、配置和 seed 必须得到相同 partition
fingerprint。若候选数量、活跃 Region 或可地图匹配记录不足，构建会明确失败，
不会悄悄复用其他平台数据。

## 7. DDQN 与联邦训练流程

每个平台私有持有 online network、target network、optimizer、replay 和探索
RNG。DDQN 的输入为：

```text
本平台 local observation
+ 本平台自己的 RELEASE 历史
+ 联邦 cross-value model 生成的 knowledge embedding
```

knowledge embedding 不是其他平台的实时状态。平台看不到其他平台 EV、路线、
queue、parcel 坐标、动作、bid 或 ID-level history。

平台数量由 `simulation.platform_num` 决定。所有平台处在同一个全局时钟和物理
frame 中，但网络、optimizer、replay、探索 RNG 与 RELEASE history 均按平台私有。
每个平台的学习目标是最大化自己的 action-attributable local return：

```text
origin DDQN return
  = 本平台 LOCAL / WAIT / RELEASE 可归因 reward

candidate DDQN return
  = 本平台 BID / SKIP 可归因 serving reward

经营报告 platform_profit_total
  = local + origin-cross + serving-cross + operational - penalties
```

因此“本地收益”包含该平台作为合作方获得的 serving 收益，但 candidate 收益只进入
做出该 `BID/SKIP` 的本平台 replay，不会广播到所有 origin transition。经营金额保留
原单位；写入 DDQN replay 前统一除以 `reward.normalization_scale`。

一个训练 episode 中：

1. 四个平台共享物理 frame/barrier，但各自编码和选择动作；
2. 环境统一结算后，各平台只写自己的 replay；
3. 各平台 origin DDQN 与候选侧 `BID/SKIP` DDQN 分别 optimize，互不共享完整模型参数；
4. 每次跨平台结果生成本平台的 cross-value sample；不上传 EV、路线、精确坐标、
   parcel ID 或完整 DDQN；
5. 达到联邦间隔时，仅在 episode boundary 本地训练 shared cross-value 模型并
   上传 delta；
6. readiness barrier 完整后执行 clear 或 pairwise-masked aggregation；
7. 聚合知识以 task role、deadline slack、可用性 mask、本地可行 EV 比例、局部
   增量距离/时间和本平台相似历史为输入，作为下一 episode 的全局知识补充；
8. 新联邦版本在下一 episode 开始统一激活，episode 内版本不变化；过旧 replay
   按 `ddqn.max_replay_version_age` 丢弃。

默认 `flta_mode=PRIVATE_DP_FL_MASKED`。四个封闭消融模式为：

| 模式 | 位置/bid 隐私 | 联邦学习 | Pairwise masking |
|---|---|---:|---:|
| `REGION_NON_DP_NO_FL` | Region-only / 无 DP | 否 | 否 |
| `PRIVATE_DP_NO_FL` | 混淆位置 / DP bid | 否 | 否 |
| `PRIVATE_DP_FL_CLEAR` | 混淆位置 / DP bid | 是 | 否 |
| `PRIVATE_DP_FL_MASKED` | 混淆位置 / DP bid | 是 | 是 |

## 8. 如何修改配置

`config.py` 是配置 schema 的唯一真相源。CLI 可通过 `--config PATH` 读取一份完整的
schema 10 JSON 快照，但不会读取旧 `rl_settings.json` 等历史配置。先从 typed 默认值
导出完整快照，再修改需要的字段：

```python
from pathlib import Path

from config import ExperimentConfig

Path("experiment.json").write_text(
    ExperimentConfig().to_json() + "\n",
    encoding="utf-8",
)
```

```bash
python run_experiment.py \
  --mode train \
  --method flta \
  --config experiment.json \
  --output-root output/experiment-01 \
  --master-seed 20260727 \
  --tensorboard
```

外部 JSON 必须包含完整快照，且字段名、基础类型和枚举值必须精确匹配；未知字段、
缺失字段、重复 key、非有限数以及尚未实现的公开选项会立即失败。`--config`、
`--smoke` 与 `--synthetic` 互斥。只有显式给出的 `--master-seed`、`--output-root`、
`--tensorboard` 或 `--no-tensorboard` 才覆盖 JSON 值；experiment/trainer
manifest 的 `config_resolution` 会保存源文件内容 SHA-256、resolved config
fingerprint 和逐字段 override，不保存本机源文件路径。

程序化运行仍可使用 `dataclasses.replace`，不要在模块之间复制常量：

```python
from dataclasses import replace
from pathlib import Path

from config import ExperimentConfig
from training.Experiment import (
    ExperimentMethod,
    RunMode,
    build_experiment_runtime,
    execute_experiment,
)

base = ExperimentConfig()
output_root = Path("output/experiment-01").resolve()
config = replace(
    base,
    master_seed=20260727,
    paths=replace(
        base.paths,
        output_root=output_root,
        checkpoint_dir=output_root / "checkpoints",
        manifest_dir=output_root / "manifests",
        training_log_path=output_root / "logs/training.jsonl",
        tensorboard_log_dir=output_root / "tensorboard",
    ),
    dataset=replace(
        base.dataset,
        pickup_count_per_platform=2_000,
        dropoff_count_per_platform=3_000,
    ),
    ev=replace(base.ev, vehicles_per_platform=150),
    training=replace(
        base.training,
        total_episodes=2_000,
        device="cuda",
        tensorboard_enabled=True,
    ),
)
config.validate()

runtime = build_experiment_runtime(
    config=config,
    method=ExperimentMethod.FLTA,
)
summary = execute_experiment(runtime=runtime, mode=RunMode.TRAIN)
print(summary.to_dict())
```

修改 `platform_num` 时，必须同步修改
`federated.participant_platform_ids`；修改 Region 数时，必须同步提供相同数量的
预计算 Region/Station，并令 `privacy.location_landmark_count` 相等。始终先调用
`config.validate()`。

## 9. 参数速查

### 9.1 根配置、路径和图

| 参数 | 默认值 | 意义/约束 |
|---|---:|---|
| `master_seed` | `20260717` | 所有 graph/data/EV/DDQN/FL 随机流的根 seed |
| `random_mode` | `secure_runtime` | OS 熵；复现实验显式改为 `research_reproducible` |
| `flta_mode` | masked FL | 选择上表四个封闭隐私/联邦组合 |
| `paths.dataset_root` | Chengdu dataset | 原始 `order_*` 根目录 |
| `paths.graph_path` | `chengdu.graphml` | 有向道路图 |
| `paths.region_nodes_path` | `region_nodes.data` | 预计算 Region 节点 |
| `paths.station_centers_path` | `region_centers.data` | 预计算 Station |
| `paths.output_root` | `output/` | 运行产物根目录 |
| `paths.checkpoint_dir` | `output/checkpoints` | trainer checkpoint |
| `paths.manifest_dir` | `output/manifests` | partition/experiment/trainer manifest |
| `paths.training_log_path` | `output/logs/training.jsonl` | JSONL 基准路径 |
| `paths.tensorboard_log_dir` | `output/tensorboard` | TensorBoard run 根目录 |
| `graph.source_edge_length_attribute` | `length` | GraphML 有向边长度字段 |
| `graph.source_node_x_attribute` | `x` | GraphML 节点经度字段 |
| `graph.source_node_y_attribute` | `y` | GraphML 节点纬度字段 |
| `graph.shortest_path_source_cache_size` | `64` | 有向单源最短路 LRU 容量 |

`regions.generation_method`、`regions.bounds` 和
`stations.generation_method` 保留了未来生成方式的 schema，但当前生产装配只
读取 `precomputed` / `null` / `precomputed_region_centers`。strict JSON
加载器会拒绝其他值，避免配置被静默忽略。

### 9.2 数据、Parcel、EV 与仿真

| 参数 | 默认值 | 意义/约束 |
|---|---:|---|
| `regions.region_count` / `stations.station_count` | `50 / 50` | 必须与预计算文件一致 |
| `dataset.adapter` / `schema_name` | `chengdu` / `didi_chengdu_order_v1` | 也可成对选择 `synthetic` / `synthetic_order_v1` |
| `dataset.train_source_files` | `order_20161101…10` | train 精确源文件集合 |
| `dataset.validation_source_files` | `order_20161111…20` | validation 精确源文件集合 |
| `dataset.test_source_files` | `order_20161121…30` | test 精确源文件集合 |
| `dataset.max_source_records` | `100000` | 确定性候选池上限 |
| `dataset.pickup_count_per_platform` | `100` | 每平台 pickup 数 |
| `dataset.dropoff_count_per_platform` | `25` | 每平台 drop-off 数 |
| `derived.total_parcels` | `500` | `platform_num * (pickup + drop-off)`；不是每平台数量 |
| `dataset.active_regions_per_platform` | `10` | 每平台稀疏活跃 Region 数 |
| `dataset.sparse_sampling_concentration` | `0.7` | 稀疏 Region 抽样集中度，必须大于 0 |
| `dataset.pickup_window_start_s` | `25200` | pickup 窗口从 07:00 开始 |
| `dataset.pickup_window_duration_s` | `900` | pickup 窗口 15 分钟 |
| `dataset.dropoff_window_start_s` | `25200` | drop-off 窗口从 07:00 开始 |
| `dataset.dropoff_window_duration_s` | `900` | drop-off 窗口 15 分钟 |
| `dataset.max_map_match_distance_m` | `1000` | 坐标到道路节点最大距离 |
| `dataset.timezone` | `Asia/Shanghai` | epoch 转本地到达时间 |
| `parcel.pickup_deadline_policy` | `fixed` | `fixed` 或 `uniform` |
| `parcel.pickup_deadline_min_s` | `900` | 相对到达时间的最小 deadline |
| `parcel.pickup_deadline_max_s` | `900` | 相对到达时间的最大 deadline |
| `parcel.pickup_fare_amount` | `10` | pickup fare |
| `parcel.dropoff_fare_amount` | `0` | drop-off fare |
| `parcel.capacity_units_per_parcel` | `1` | 每件占用容量 |
| `ev.vehicles_per_platform` | `100` | 每平台独立 EV 数 |
| `ev.speed_km_per_s` | `0.02` | EV 速度，约 72 km/h |
| `ev.vehicle_capacity` | `20` | 最大占用单位 |
| `ev.service_radius_km` | `30` | pickup 本地/跨平台服务范围 |
| `ev.dropoff_load_target` | `15` | 到站 FCFS 装载目标，不得超过容量 |
| `ev.initial_distribution` | `uniform_station` | 也可用 `weighted_hotspot` 并提供 `station_weights` |
| `ev.platform_overrides` | `()` | 按平台完整覆盖数量、容量、速度、半径、装载目标和初始分布 |
| `simulation.platform_num` | `4` | 至少 2；决定 `P1...Pn` |
| `simulation.start_time_s/end_time_s` | `25200 / 27000` | 默认 07:00–07:30 |
| `simulation.step_size_s` | `20` | 每次联合 step 推进秒数 |

成都 adapter 的 `schema_name/source_crs/graph_crs/coordinate_transform` 固定为
Chengdu v1、GCJ-02→WGS84；synthetic adapter 不读取这些路径。weighted hotspot
的权重个数必须与实际 Station 数相同。平台 override 会同时作用于 EV snapshot、
路线服务约束、origin 特征归一化和 candidate fleet 特征。

### 9.3 路由、Greedy、Reward 与 Auction

| 参数 | 默认值 | 意义/约束 |
|---|---:|---|
| `routing.candidate_ev_limit` | `10` | 策略精确评估前的 EV shortlist |
| `routing.insertion_candidate_limit` | `64` | 完整检查后保留的最佳插入数 |
| `greedy.min_local_net_utility_amount` | `0` | LOCAL 最低净效用 |
| `greedy.release_deadline_slack_threshold_s` | `300` | 低 slack 时倾向 RELEASE |
| `reward.travel_cost_per_km` | `0.1` | 路程成本 |
| `reward.wait_delay_penalty_amount` | `-0.5` | WAIT 训练 shaping；不进入经营收益，并受折扣安全边界校验 |
| `reward.local_conflict_penalty_amount` | `-1` | 本地资源冲突惩罚 |
| `reward.expiry_penalty_amount` | `-10` | pickup 过期惩罚 |
| `reward.terminal_unserved_penalty_amount` | `-10` | 终局未服务惩罚 |
| `reward.dropoff_operational_utility_amount` | `0` | drop-off 完成运营效用 |
| `reward.normalization_scale` | `20` | DDQN/release history 奖励归一化 |
| `auction.mechanism` | `paper_baseline` | `paper_baseline` 或 experimental `contribution_aware_v1` |
| `auction.basic_fare_amount` | `2` | 论文 bid 基础 fare |
| `auction.revenue_sharing_ratio` | `0.7` | origin/serving 收益分成参数 |
| `auction.potential_quality_weight` | `0.5` | 当前 potential serving quality 权重 |
| `auction.historical_quality_weight` | `0.5` | 历史 serving quality 权重；两者总和 ≤ 1 |
| `auction.contribution_aware_quality_weight` | `0.1` | 新机制候选质量 bonus 权重 |
| `auction.contribution_aware_reliability_weight` | `0.1` | 新机制公开服务可靠性 bonus 权重 |
| `auction.contribution_aware_contribution_weight` | `0.1` | 新机制有界累计贡献 bonus 权重；三项总和 ≤ 1 |
| `auction.min_service_reliability` | `0.5` | 新机制候选最低公开服务可靠性 |
| `auction.serving_quality_window_size` | `100` | 历史质量滑窗 |
| `auction.serving_quality_cold_start` | `0.5` | 无历史时质量 |

`paper_baseline` 保留原 Eq. (17) 排序与 reverse-Vickrey payment。显式选择
`contribution_aware_v1` 时，现有 `paper_dp_bid` 仅作为 noisy reserve/cost proxy，
不解释为精确 EV 路线成本；noisy potential 经 `[0,1]` 后处理后，与公开 reliability
及 bounded contribution 形成不超过 lot fare 的 bonus，再按 effective cost 升序。
支付采用受 lot fare 约束的 threshold payment，并保证相对于该 raw proxy 的 serving
IR。该机制仍为 experimental；`benchmarks/analyze_auction_monotonicity.py`
使用 common-random-number Laplace draws 输出贡献分桶胜率与 Wilson 95% CI。
10,000 次本机分析验证了当前默认权重下胜率随有界贡献单调上升，但不替代 held-out
多 seed 收益实验。

旧的 `routing.top_k_ev`、`routing.landmark_count` 和
`routing.enable_lower_bound_pruning` 未进入生产 matcher，已从 schema 16 删除；
旧 JSON 必须删除这些字段后重新冻结。当前有效的公开路由边界只有
`candidate_ev_limit` 和 `insertion_candidate_limit`。

### 9.4 Privacy、DDQN 与联邦学习

| 参数 | 默认值 | 意义/约束 |
|---|---:|---|
| `privacy.epsilon_a` | `1.0` | bid local-DP epsilon；越小噪声越大 |
| `privacy.potential_component_sensitivity` | `1.0` | potential bid 分量敏感度；论文模式固定为 1 |
| `privacy.historical_component_sensitivity` | `1.0` | history bid 分量敏感度；论文模式固定为 1 |
| `privacy.paper_reproduction_mode` | `True` | 锁定论文敏感度约束 |
| `privacy.lsh_hash_count` | `8` | 位置 signature hash 数 |
| `privacy.lsh_bucket_width` | `0.02` | 位置 signature bucket 宽度 |
| `privacy.location_landmark_count` | `50` | 必须等于全局 Region 数 |
| `privacy.location_obfuscation_time_threshold_s` | `120` | 位置混淆时间阈值 |
| `ddqn.local_feature_dim` | `32` | 本地 observation 编码维度 |
| `ddqn.release_history_dim` | `8` | RELEASE 历史编码维度 |
| `ddqn.release_history_window_size` | `100` | 保留自己的 RELEASE outcome 数 |
| `ddqn.federated_embedding_dim` | `16` | 联邦知识维度 |
| `ddqn.hidden_dims` | `(64, 64)` | online/target MLP 隐层 |
| `ddqn.gamma` | `0.95` | 折扣因子，范围 `[0,1)` |
| `ddqn.learning_rate` | `1e-3` | DDQN optimizer 学习率 |
| `ddqn.batch_size/replay_capacity` | `64 / 100000` | batch 与每平台 replay 容量 |
| `ddqn.warmup_transitions` | `1000` | 开始更新前的 transition 数 |
| `ddqn.epsilon_start` | `1.0` | epsilon-greedy 初值 |
| `ddqn.epsilon_end` | `0.05` | epsilon-greedy 终值 |
| `ddqn.epsilon_decay_steps` | `100000` | 线性探索衰减步数 |
| `ddqn.target_sync_interval_steps` | `500` | target network 同步间隔 |
| `ddqn.gradient_clip_norm` | `5` | 梯度范数裁剪 |
| `ddqn.max_replay_version_age` | `2` | 允许 replay 落后联邦版本数 |
| `federated.enabled` | `True` | 是否启用 cross-value federation；须与 mode 一致 |
| `federated.secure_aggregation_enabled` | `True` | 是否使用 pairwise-masked aggregation |
| `federated.participant_platform_ids` | `P1...P4` | 必须与生成的平台 ID 完全一致 |
| `federated.round_interval_episodes` | `10` | episode-boundary 联邦间隔 |
| `federated.local_epochs` | `1` | cross-value 本地训练轮数 |
| `federated.shared_input_dim` | `14` | 带角色与可用性掩码的任务级 shared 输入维度 |
| `federated.shared_hidden_dims` | `(64,)` | shared backbone 隐层 |
| `federated.shared_embedding_dim` | `16` | shared 输出维度，须等于 DDQN 联邦维度 |
| `federated.authorized_time_bucket_size_s` | `300` | 授权公共时间桶 |
| `federated.learning_rate` | `1e-3` | cross-value 学习率 |
| `federated.fusion_beta` | `1` | adaptive fusion 温度/缩放参数 |
| `federated.fusion_delta` | `2` | adaptive fusion 差异阈值 |
| `federated.secure_min_contributors` | `2` | 安全聚合最少贡献者 |
| `federated.secure_quantization_scale` | `1e9` | masked delta 定点量化尺度 |

`privacy.dp_rng_provider_name` 与
`federated.pairwise_mask_provider_name` 只记录 runtime provider 名称；配置和
manifest 绝不保存私钥、pairwise secret 或 RNG key material。

### 9.5 训练、监控与终端

| 参数 | 默认值 | 意义/约束 |
|---|---:|---|
| `training.total_episodes` | `1000` | 训练总 episode |
| `training.max_steps_per_episode` | `None` | 非空时作为终止保护 |
| `training.checkpoint_interval_episodes` | `50` | checkpoint 周期 |
| `training.evaluation_interval_episodes` | `50` | 无探索评估周期 |
| `training.device` | `cuda` | PyTorch device；无 CUDA 时显式覆盖为 `cpu` |
| `training.tensorboard_enabled` | `True` | 是否创建 TensorBoard writer |
| `training.tensorboard_flush_secs` | `10` | event 刷盘周期 |
| `training.plot_enabled` | `True` | 是否输出训练/评估 CSV 与 PNG |
| `training.plot_smoothing_window` | `10` | 移动平均与滚动标准差窗口 |
| `progress.enabled` | `True` | 是否允许 TTY 进度行 |
| `progress.min_interval_s` | `0.2` | 单行 tqdm 最小刷新间隔 |

非 TTY 环境自动禁用 live bar。TTY 中同一时刻只保留一条自动覆盖的进度行；
组件不得直接 `print`，最终 JSON 摘要只由入口输出。

## 10. TensorBoard 配置

项目没有接入 W&B；当前实时监控统一使用 TensorBoard。

第一终端启动 FLTA 训练：

```bash
python run_experiment.py \
  --mode train \
  --method flta \
  --smoke \
  --tensorboard \
  --output-root output/tensorboard-smoke
```

第二终端启动面板：

```bash
tensorboard \
  --logdir output/tensorboard-smoke/tensorboard \
  --port 6006
```

浏览器访问 `http://127.0.0.1:6006/`。事件文件位于：

```text
output/tensorboard-smoke/tensorboard/flta-train/events.out.tfevents.*
```

完整经营收益和动作训练信号使用不同 tags。当前稳定 scalar tags：

```text
train/platform_profit_total
train/platform_profit/P1 ... train/platform_profit/Pn
train/platform_profit_breakdown/<component>/P1 ... Pn
train/action_reward_total
train/action_reward/P1 ... train/action_reward/Pn
train/release_action_rate/P1 ... Pn, ALL
train/origin_cross_revenue_share/P1 ... Pn, ALL
train/cross_economy_revenue_share/P1 ... Pn, ALL
train/global_steps
train/federated_model_version
eval/platform_profit_total
eval/platform_profit/P1 ... eval/platform_profit/Pn
eval/platform_profit_breakdown/<component>/P1 ... Pn
eval/action_reward_total
eval/action_reward/P1 ... eval/action_reward/Pn
eval/release_action_rate/P1 ... Pn, ALL
eval/origin_cross_revenue_share/P1 ... Pn, ALL
eval/cross_economy_revenue_share/P1 ... Pn, ALL
eval_step/after_episode_<NNNNNN>/action_reward_increment/P1 ... Pn, ALL
eval_step/after_episode_<NNNNNN>/action_reward_cumulative/P1 ... Pn, ALL
eval_step/after_episode_<NNNNNN>/platform_profit_increment/P1 ... Pn, ALL
eval_step/after_episode_<NNNNNN>/platform_profit_cumulative/P1 ... Pn, ALL
```

训练指标以 episode 为横轴；每次完整 evaluation 另用局部同步物理 step（从 0 开始）
记录增量与累计曲线，并以 `after_episode` 隔离命名空间。JSONL、manifest 和 checkpoint
仍是完整审计/恢复来源。`--tensorboard` 只对 FLTA 路径产生 event；greedy 不创建 RL
dashboard。由 checkpoint 恢复到同一 log directory 时，
writer 从下一个 episode 设置 `purge_step`，会隐藏 checkpoint 之后的陈旧点，
避免崩溃重跑产生重复 step。

静态文件位于 `output/<run>/plots/flta-train/`（单独执行 eval 时为 `flta-eval`）：

```text
train_episode_metrics.csv
train_{action_reward,platform_profit,release_action_rate,...}_by_episode.png
eval_after_episode_<NNNNNN>_step_metrics.csv
eval_after_episode_<NNNNNN>_{action_reward,platform_profit,...}_by_step.png
```

CSV 每个 episode/step 为每个平台及 `ALL` 各写一行，并保留原始收益分量、比例分子、
分母和最终比例。PNG 同时画原始淡线、窗口为 10 的移动平均和真实滚动标准差阴影；
不会人为添加随机噪声。训练图在 evaluation、checkpoint 和正常结束时刷新，评估图只在
完整 evaluation 结束后一次写入。可用以下覆盖关闭或调整：

```powershell
conda run -n flta-win python run_experiment.py `
  --mode train --method flta --smoke `
  --output-root output/no-static-plots `
  --set training.plot_enabled=false `
  --set training.plot_smoothing_window=20
```

RELEASE action rate 定义为 `release_count / decision_count`。origin cross 收益占比为
`max(origin_cross, 0) / (max(local, 0) + max(origin_cross, 0))`；cross economy 收益
占比为正的 origin-cross 与 serving-cross 收益之和除以正的 local、origin-cross、
serving-cross 和 drop-off operational 收益之和。分母为 0 时比例写 0，同时 CSV/TB
保留分子与分母，避免把未定义值误当作有效收益。`ALL` 先汇总分子和分母再相除，绝不
平均四个平台的比例。

`platform_profit_total` 是论文与经营报告主指标，等于 local、origin-cross、
serving-cross、drop-off operational utility 以及三类 penalty 的权威 ledger
总和。`action_reward` 是可归因训练信号：包含 `LOCAL / WAIT / RELEASE`
origin DDQN 收益，并在启用 `contribution_aware_v1` 时加入同平台候选
`BID/SKIP` 动作获得的 serving utility；不会把 serving 收益广播给无关 origin
replay transition。drop-off 等不可直接归因项仍只进入完整 profit ledger。

JSON artifact 使用 `profit_report_schema_version=1`，稳定字段为
`platform_profit_totals`、`platform_profit_breakdowns` 和
`action_reward_totals`。兼容字段 `platform_reward_totals` 只是
`action_reward_totals` 的弃用别名，并由 `deprecated_aliases` 显式声明；不得将其解释
为完整平台收益。

## 11. 正式训练、评估与恢复

正式实验推荐先导出并冻结一份完整 schema-20 JSON，再用同一文件训练、验证和
最终测试：

```bash
python - <<'PY'
from pathlib import Path
from config import ExperimentConfig
Path("experiment.json").write_text(
    ExperimentConfig().to_json() + "\n",
    encoding="utf-8",
)
PY

python run_experiment.py \
  --mode train \
  --method flta \
  --config experiment.json \
  --tensorboard \
  --output-root output/experiment-01
```

训练会在一个共享全局时钟下运行配置数量的平台；每个平台独立更新 origin/candidate
DDQN，按 episode 间隔进行 FL、validation 和 checkpoint。指定 checkpoint 可继续训练：

```bash
python run_experiment.py \
  --mode train \
  --method flta \
  --config experiment.json \
  --tensorboard \
  --output-root output/experiment-01 \
  --checkpoint output/experiment-01/checkpoints/flta-train/trainer-episode-000500.pt
```

冻结 checkpoint 后在 validation 上评估：

```bash
python run_experiment.py \
  --mode eval \
  --method flta \
  --config experiment.json \
  --output-root output/experiment-01 \
  --checkpoint output/experiment-01/checkpoints/flta-train/trainer-episode-001000.pt
```

只有 reward、机制、FL feature、超参数和 checkpoint 全部冻结后才运行 test：

```bash
python run_experiment.py \
  --mode test \
  --method flta \
  --config experiment.json \
  --output-root output/experiment-01 \
  --checkpoint output/experiment-01/checkpoints/flta-train/trainer-episode-001000.pt \
  --allow-final-test
```

`--mode test` 缺少 unlock 会失败；同一 method/output root 已存在
`*-test-experiment.json` 时也会拒绝重复测试。若是新的预注册研究，应使用新的
output root，而不是覆盖旧 test artifact。

多 seed、RL/FL/auction 对照矩阵：

```bash
# 先检查 run IDs 和尚未实现的预注册消融，不训练
python -m experiments.run_paper_matrix \
  --synthetic \
  --output-root output/paper-matrix \
  --dry-run

# 正式成都 profile 可改为 --config experiment.json
python -m experiments.run_paper_matrix \
  --config experiment.json \
  --output-root output/paper-matrix \
  --seeds 20260717,20260718,20260719,20260720,20260721 \
  --flta-modes region_non_dp_no_fl,private_dp_fl_clear,private_dp_fl_masked \
  --mechanisms paper_baseline,contribution_aware_v1
```

其中 FLTA + `paper_baseline` 是 origin-only DDQN，FLTA +
`contribution_aware_v1` 启用 candidate `BID/SKIP` DDQN；no-FL、clear FL 和
masked FL 由 `flta_mode` 控制。Runner 对每个 manifest 检查 config/data/code/
metric schema，并在 `matrix-summary.json` 保存 run ID、artifact fingerprint、
收益和合作指标。尚无生产实现的 random policy、constant embedding、旧不安全
WAIT reward 和 independent selector 会明确列为 unsupported，不会用近似实现冒充。

新 checkpoint 使用独立的 behavioral fingerprint。数据输入、平台数、网络
结构、seed 和会改变仿真/学习的参数必须一致；输出目录、JSONL/TensorBoard
路径、进度条和 TensorBoard 开关不影响兼容性。因此恢复时可以新增
`--tensorboard`，也可在 eval 中关闭它。schema 16 将 adapter、异构 fleet 和
train 精确源文件集合绑定到 checkpoint identity；旧配置/checkpoint 不承诺自动迁移，
应使用当前完整 schema 重新验证或生成 checkpoint。加载兼容旧格式后保留原
`environment_id`，确保依赖 frame identity
的隐私随机上下文可复现；重存后的环境 checkpoint 会记录 generated-identity
provenance，避免把无关的显式环境 ID 当作迁移 lineage 接受。对本分支早期
无 provenance 的 schema 1 重存产物，只兼容规范的
`environment:<20 位小写十六进制>` 自动 ID。每次加载都会重新校验 schema、
ID、fingerprint、episode counter 和 provenance marker，不能依赖 pickle
绕过构造期验证。
Checkpoint 包含环境、各平台 origin/candidate DDQN 与 replay、release history 和联邦数值状态，
但不持久化 runtime 私钥。

`secure_runtime` 每次装配都从操作系统熵创建 DP 和安全聚合密钥；
`research_reproducible` 才从 `master_seed`、用途域和平台身份确定性派生。公开
manifest 只记录模式、provider 名和不可逆 material fingerprint，不包含密钥。

典型产物：

```text
output/experiment-01/
├── checkpoints/flta-train/trainer-episode-*.pt
├── logs/flta-train.jsonl
├── logs/stages.jsonl
├── manifests/flta-train-partition.jsonl
├── manifests/flta-train-validation-partition.jsonl
├── manifests/flta-train-test-partition.jsonl
├── manifests/flta-train-data-splits.json
├── manifests/flta-train-experiment.json
├── manifests/flta-train-trainer.json
└── tensorboard/flta-train/events.out.tfevents.*
```

## 12. 测试与性能门禁

```bash
# 全量测试
python -m pytest tests -q --capture=no

# 静态检查
python -m ruff check \
  config.py utility.py run_experiment.py \
  env baseline flta training experiments tests benchmarks

# tiny-v1：4 平台、12+12 任务/平台、5 EV、2 个训练 episode
python benchmarks/benchmark_environment.py \
  --profile tiny-v1 \
  --repetitions 5 \
  --output-root /tmp/flta-benchmark-tiny \
  --report /tmp/flta-benchmark-tiny.json

# medium-v1：4 平台、24+24 任务/平台、10 EV、4 个训练 episode
python benchmarks/benchmark_environment.py \
  --profile medium-v1 \
  --repetitions 5 \
  --output-root /tmp/flta-benchmark-medium \
  --report /tmp/flta-benchmark-medium.json

# 与同机器、同 profile/config/data/software context 的基线比较
python benchmarks/benchmark_environment.py \
  --profile tiny-v1 \
  --repetitions 5 \
  --output-root /tmp/flta-benchmark-tiny-next \
  --baseline /tmp/flta-benchmark-tiny.json
```

性能报告只允许在相同机器、Python/PyTorch/CUDA、profile、config 和数据
fingerprint 下比较；context 不一致会直接拒绝，不能把跨机器绝对毫秒数作为
回归门。报告包含每次运行及 5 次运行的 median/p95、DDQN/route/truth/FL
调用画像、RSS/CUDA 峰值和 `structural_semantic_fingerprint_v1`。该结构指纹
验证 workload、partition、全局时钟/barrier 与 FL commit，不包含安全随机
DP bid、winner、payment、reward 或 masking token；完整轨迹复现要等显式的
research-reproducible RNG 模式。基准不会关闭 deadline、truth revalidation、
privacy 或同步 barrier。

## 13. Legacy 恢复边界

以下对象已归档：旧 `Platform.py`、`TrainBidPolicy.py`、旧 TensorBoard 操作
记录、`config/experiment.json`、`config/rl_settings.json`、小写
`flta/*.py`、旧 benchmark/tests 和对应旧优化计划。

本机 `legacy/` 受 `.gitignore` 保护，不会进入提交。其他机器需要旧实现时应从
归档前 Git commit 恢复，不应重新把大小写两套实现混入当前 import path。
数据目录中的道路 cache、summary JSON、地图脚本和可视化文件不是 legacy
配置，不在删除范围。
