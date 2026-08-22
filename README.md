# Federated Auction Simulation

多平台 EV 取派任务的同步仿真与训练框架。平台使用
`LOCAL / WAIT / RELEASE` 三动作 DDQN，并通过联邦 cross-value 与跨平台拍卖处理
`RELEASE` 包裹。训练与单方法评估入口是 `run_experiment.py`；共享环境的 baseline
对比实验入口是 `python -m experiments.run_suite`。

> 当前 README 只说明可复现的安装、配置和运行方式。正式研究结论必须来自固定配置、
> 多个训练 seed、固定 validation panel 和一次性 held-out test；smoke、synthetic 与
> 单次训练曲线不能作为收敛证据。

## 1. 安装

推荐在 Windows PowerShell 中使用仓库的 Conda 环境：

```powershell
conda env create -f environment.yml
conda run -n flta python run_experiment.py --help
```

环境已存在时更新：

```powershell
conda env update -n flta -f environment.yml --prune
```

要求 Python 3.11。默认环境包含 PyTorch 2.5.1、CUDA 12.1、TensorBoard、NumPy、
SciPy、NetworkX、Matplotlib、Rich 和 tqdm。

## 2. 成都数据

原始订单不提交到 Git。先将30个原始订单文件放在：

```text
dataset/Didichuxing/Chengdu/dataset/
├── order_20161101 ... order_20161110   train
├── order_20161111 ... order_20161120   validation
└── order_20161121 ... order_20161130   test
```

同时需要成都 OSM 道路数据：

```text
dataset/Didichuxing/Chengdu/roadnetwork/map_ChengDu
```

> 0816 后成都主 adapter 改为读取 `roadnetwork/map_ChengDu`，构建无向最大连通图；
> 固定参考订单 `order_20161101` 生成 100 个 legacy-grid Region 和 100 个 Station。
> `regions/region_nodes.data` 和 `regions/region_centers.data` 仅保留给历史测试，
> 不再作为主路径前置条件。

Region/Station 的空间边界生成后保持不变。订单先按坐标剔除边界外记录，再进入
配额采样和地图匹配；不会为了容纳某一批订单动态扩大地图范围。每个平台在每个 split
使用显式的 2--3 天源文件。平台数超过 4 时按 P1--P4 周期复用数据池，例如
P1/P5/P9 共用一组源文件，但在加载阶段进行稳定互斥分配，平台之间不会获得同一订单。

生成带 `tag/fare/capacity` 的确定性 v2 数据。相同 seed 与原始文件会逐字节复现：

```powershell
conda run -n flta python dataset/prepare_chengdu_parcel_v2.py `
  --source-root dataset/Didichuxing/Chengdu/dataset `
  --output-root dataset/Didichuxing/Chengdu/parcel_v2 `
  --seed 20250308
```

默认训练读取 `parcel_v2/`。原始7列会保留，派生文件追加 `tag,fare,capacity`；
`metadata.json` 记录生成规则、实际比例和源文件 SHA-256。`tag=0` 为 pickup，fare
为10.00–15.00；`tag=1` 为 drop-off，fare 为0；容量均为2–10。

PowerShell 快速检查：

```powershell
Test-Path dataset/Didichuxing/Chengdu/dataset/order_20161101
Test-Path dataset/Didichuxing/Chengdu/dataset/order_20161130
Test-Path dataset/Didichuxing/Chengdu/parcel_v2/metadata.json
Test-Path dataset/Didichuxing/Chengdu/parcel_v2/order_20161130
Test-Path dataset/Didichuxing/Chengdu/roadnetwork/map_ChengDu
```

以上只检查代表性路径；完整的 30 个订单文件与配置约束由配置解析阶段统一校验。

## 3. 先检查解析后的配置

`--print-resolved-config` 输出完整配置与 override 审计，然后退出，不启动训练：

```powershell
conda run -n flta python run_experiment.py `
  --mode train --method flta `
  --print-resolved-config
```

当前默认 workload 为 4 平台、每平台 `400 pickup + 100 drop-off`，共 2000 个包裹，
训练 500 episodes。建议每次实验显式指定独立的 `--output-root`。

## 4. 训练命令

当前正式默认：

```powershell
conda run -n flta python run_experiment.py `
  --mode train --method flta `
  --output-root output/formal-2000
```

没有 CUDA 时显式切换到 CPU：

```powershell
conda run -n flta python run_experiment.py `
  --mode train --method flta `
  --output-root output/formal-1600-cpu `
  --set 'training.device="cpu"'
```

标准规模：4 × `(100 + 25)` = 500 个包裹：

```powershell
conda run -n flta python run_experiment.py `
  --mode train --method flta `
  --output-root output/standard-500 `
  --set dataset.pickup_count_per_platform=100 `
  --set dataset.dropoff_count_per_platform=25
```

压力规模：4 × `(400 + 100)` = 2000 个包裹：

```powershell
conda run -n flta python run_experiment.py `
  --mode train --method flta `
  --output-root output/stress-2000 `
  --set dataset.pickup_count_per_platform=400 `
  --set dataset.dropoff_count_per_platform=100
```

快速真实数据闭环：

```powershell
conda run -n flta python run_experiment.py `
  --mode train --method flta --smoke `
  --output-root output/smoke
```

没有成都数据时运行 synthetic 闭环：

```powershell
conda run -n flta python run_experiment.py `
  --mode train --method flta --synthetic `
  --output-root output/synthetic
```

`--config PATH`、`--smoke` 和 `--synthetic` 是互斥的 base profile。CLI 允许在
smoke/synthetic 后继续使用 `--set`，但不要用这种方式生成正式 standard/stress
实验；它会混合 profile 语义。

## 5. `--set` 配置覆盖

语法为 `--set DOTTED.PATH=JSON_VALUE`，可重复使用。路径必须存在，值只能是 JSON
标量或标量数组，不能是 object；同一路径不能重复覆盖，也不能覆盖 `schema_version`。
PowerShell 中的字符串 JSON 建议放在单引号内：

```powershell
conda run -n flta python run_experiment.py `
  --mode train --method flta `
  --set training.total_episodes=50 `
  --set training.tensorboard_enabled=false `
  --set 'training.device="cpu"' `
  --set routing.candidate_ev_limit=null `
  --print-resolved-config
```

常用覆盖：

| 目的 | 设置 |
|---|---|
| 修改 episode 数 | `--set training.total_episodes=500` |
| 使用 CPU | `--set 'training.device="cpu"'` |
| 关闭 TensorBoard | `--set training.tensorboard_enabled=false` |
| 修改 pickup/drop-off | `--set dataset.pickup_count_per_platform=...` |
| 修改到达窗口 | `--set dataset.arrival_window_start_s=...`、`--set dataset.arrival_window_end_s=...` |
| 修改仿真终点 | `--set simulation.end_time_s=...` |
| 修改车辆数 | `--set ev.vehicles_per_platform=...` |
| 精确枚举全部候选 EV | `--set routing.candidate_ev_limit=null` |
| 限制候选 EV 数 | `--set routing.candidate_ev_limit=10` |

`--output-root`、`--master-seed`、`--tensorboard/--no-tensorboard` 已是专用覆盖项，
不要再用 `--set` 重复覆盖对应路径。

窗口使用半开区间，且必须满足：
`simulation.end_time_s >= dataset.arrival_window_end_s + parcel.pickup_deadline_max_s`。
例如将窗口改为08:00–10:00时，应同时设置：

```powershell
conda run -n flta python run_experiment.py `
  --mode train --method flta `
  --set dataset.arrival_window_end_s=36000 `
  --set simulation.end_time_s=36900 `
  --print-resolved-config
```

也可使用完整、严格 schema-versioned JSON 配置：

```powershell
conda run -n flta python run_experiment.py `
  --mode train --method flta `
  --config path/to/config.json `
  --print-resolved-config
```

## 6. 恢复、验证与最终测试

从 checkpoint 恢复训练时，配置必须兼容：

```powershell
conda run -n flta python run_experiment.py `
  --mode train --method flta `
  --output-root output/formal-1600 `
  --checkpoint output/formal-1600/checkpoints/flta-train/trainer-episode-000250.pt
```

当前 DDQN 使用 `6` 个私有本地特征、`1` 个联邦 cross-value，以及逐 item replay
收益归因。旧状态或 shared-return replay checkpoint 会 fail-fast；本轮训练必须新建 run。

在 validation split 上无探索评估：

```powershell
conda run -n flta python run_experiment.py `
  --mode eval --method flta `
  --output-root output/formal-1600 `
  --checkpoint output/formal-1600/checkpoints/flta-train/trainer-episode-000500.pt
```

held-out test 需要显式解锁，并应使用新的冻结输出目录：

```powershell
conda run -n flta python run_experiment.py `
  --mode test --method flta --allow-final-test `
  --output-root output/formal-1600-test `
  --checkpoint output/formal-1600/checkpoints/flta-train/trainer-episode-000500.pt
```

只有 smoke/synthetic 的 FLTA eval/test 可省略 `--checkpoint`：程序会按当前 profile 的
`training.total_episodes` 构造固定终点路径，不会搜索较早 checkpoint。此时必须复用训练时
相同的 `--output-root` 和相关覆盖。default 或 `--config` 实验应显式传入 checkpoint。

## 7. 当前关键默认值

DDQN 使用 **batch-shared opportunity-loss return**（update-0817）：一个 physical
decision batch 就是一个 RL transition envelope——batch 内所有 parcel action 学习
同一个 batch-level reward 与同一个 successor（下一个非空平台批次的首个真实状态；
episode 结束为 terminal）。RL 目标是 origin-side 机会损失最小化，而非绝对净收益：

```text
LOCAL committed            r = -c      （c = 冻结的真实执行成本）
WAIT                       r = 0
RELEASE 成交               r = -p      （p = 冻结的反向 Vickrey payment）
过期 / 终局未服务           r = -f      （f = 该包裹自身 fare）
batch reward R = Σr / 20   （REWARD_NORMALIZATION_SCALE=20）
```

- 真实经济账本不变：LOCAL 净收益 `f-c`、RELEASE 净收益 `f-p`、serving 侧
  `p-c^S` 与 drop-off 效用仍按 authoritative settlement 进入平台 economic profit；
  serving/drop-off 收入**永不进入** origin DDQN reward。
- 等价性：origin pickup 集合与 fare 由环境确定，因此最大化 origin 经济利润
  ⇔ 最小化机会损失（`origin_profit = Σfare + G^RL`），episode 结束时逐平台
  reconciliation 校验该等式。
- `gamma=1.0`（契约强制）：所有 reward 都是非正成本，任何 gamma<1 都会产生
  "晚付同样成本更划算"的延迟套利。
- 不再有任何 shaping：无 WAIT 惩罚、无 RELEASE 机会惩罚、无 WAIT optimistic
  prior；动作权衡由 reward 本身学习，exploration 保持普通 epsilon-greedy。

Double-DQN target（整个 batch 只计算一次，然后复制给 batch 内所有 item）：

```text
Y = R + (1 - done) * Q_target(s', argmax Q_online(s', a))
```

| 项目 | 默认值 |
|---|---:|
| dataset / schema | `chengdu` / `didi_chengdu_parcel_v2` |
| 平台数 / Region / Station | 4 / 100 / 100 |
| 每平台 pickup / drop-off | 400 / 100 |
| 总包裹数 | 2000 |
| 每平台 EV / 单车容量 | 10 / 50容量单位 |
| pickup fare / 包裹容量 | 10.00–15.00 / 2–10 |
| 需求时间窗 | `[08:00, 09:00)` |
| 仿真窗口 / step | 08:00–09:15 / 20 s |
| pickup deadline | 固定900 s |
| episodes | 500 |
| validation / checkpoint | 每 50 episodes |
| validation panel seeds | `(0, 1, 2)` |
| FL round / local epochs | 10 episodes / 1 |
| DDQN gamma | `1.0`（机会损失契约强制，无折扣套利） |
| RL 目标 | origin 机会损失：LOCAL=-c / WAIT=0 / RELEASE=-p / 失效=-f |
| epsilon | `1.0 → 0.05`，35,000 nonempty batches |
| device / master seed | `cuda` / `20260717` |
| 默认输出根 | `output/chengdu_1h_4platform_10ev_500p_v2` |

## 8. 输出

每个 `--output-root` 下按 method/mode 命名或分子目录保存：

```text
checkpoints/   FLTA train checkpoint（达到保存间隔时）
logs/          train/eval/test JSONL 与阶段事件
manifests/     resolved config、数据划分和实验元数据
plots/         CSV 与 PNG 指标（plot_enabled=true 时）
tensorboard/   TensorBoard events（tensorboard_enabled=true 时）
```

查看 TensorBoard：

```powershell
conda run -n flta tensorboard --logdir output/formal-2000/tensorboard
```

## 9. Baseline 对比实验

对比套件实现于 `baseline/Methods.py` 和 `experiments/`，支持以下方法：

| 方法 | 本地阶段 | 跨平台阶段 |
|---|---|---|
| `localsum` | batch 内一次贪心匹配 | 同 Region 中可用 EV 最多的平台承接 |
| `rl-capa` | 非 RL CAPA 动态阈值划分 local/release 池 | 复用现有隐私竞价，不启用 FL |
| `mra` | MRA round-based 匹配 | 与 LocalSum 相同 |
| `impgta` | 使用带权重和噪声的未来真实订单作为预测 | 与 LocalSum 相同 |
| `fed-ltd` | 稀疏 KM/Hungarian，本地匹配后处理残差二分图 | 同 Region 候选 EV 中随机选择一次 |
| `flta` | 当前 FLTA 策略和本地匹配 | 当前隐私竞价与联邦机制 |

baseline 只能替换 parcel 决策、本地匹配和跨平台选择机制。环境时钟、batch 推进、
路径规划、车辆状态、任务生命周期、结算和收益账本仍由同一个 `Environment` 执行。
每个点位只准备一次数据；所有方法使用相同的 point seed、订单划分和准备结果指纹，
然后分别在全新的等价环境实例上运行。没有竞价的算法统一使用
`sharing_rate * fare` 作为跨平台 payment。

### 9.1 实验点位

`small` 用于快速门禁，窗口为 `[08:00, 09:00)`；`formal_cd` 使用
`[08:00, 22:00)` 和固定 720 秒 pickup deadline。`formal` 仍是兼容别名，解析后
统一记录为 `formal_cd`。`parcel_num` 表示全平台 pickup 总数，drop-off 总数按
pickup 的 `3/7` 确定性生成。

| 轴 | small | formal |
|---|---|---|
| `parcel_num` | 100, 200, 300, 400, 500 | 5k, 20k, 50k, 100k, 200k |
| `ev_num` | 5, 10, 15, 20, 30 | 1k, 2k, 3k, 4k, 5k |
| `capacity` | 10, 20, 30, 40, 50 | 20, 30, 50, 80, 100 |
| `platform_num` | 2, 3, 4 | 2, 4, 8, 12, 16 |
| `serving_range` (km) | 0.5, 1.0, 1.5, 2.0, 2.5 | 1, 2, 5, 10, 20 |

`default` 是额外的单点门禁流程。small default 使用 300 pickup、10 EV、容量 30、
4 平台和 1.5 km；formal_cd default 使用 20,000 pickup、2,000 EV、容量 50、
4 平台和 5 km。正式实验默认只跑一个 master seed；需要时可用 `--master-seeds`
显式传入多个 seed。

### 9.2 运行

先检查全部正式点位，不加载地图或模型：

```powershell
conda run -n flta python -m experiments.run_suite `
  --preset formal_cd --experiment all `
  --output-dir output/baseline-experiments/formal-dry-run `
  --max-workers 2 --dry-run
```

运行 small 单点门禁：

```powershell
conda run -n flta python -m experiments.run_suite `
  --preset small --experiment default `
  --output-dir output/baseline-experiments/small-default
```

运行全部正式流程：

```powershell
conda run -n flta python -m experiments.run_suite `
  --preset formal_cd --experiment all `
  --output-dir output/baseline-experiments/formal `
  --max-workers 2
```

点位级并行限制为 `1` 或 `2` 个 worker，默认 `1`；FLTA 算法调用始终串行，避免
同时加载多个模型造成 OOM。Rich 进度条默认以 10 Hz 自动刷新；非交互环境可使用
`--no-progress`。仓库中的 `model/flta-episode-000350.pt` 来自 expiry-zero reward
实验，当前 `expiry=-fare` lineage 会主动拒绝加载。新 FLTA 权重必须从包含当前 reward
schema 的训练提交生成；评估仍通过 `torch.load(weights_only=True)` 加载纯 tensor
artifact，不恢复训练环境、optimizer 或 replay。

### 9.3 指标与产物

- OP：`local(fare-cost) + origin_cross(fare-payment) + serving_cross(payment-cost)`。
- AR：进入 `LOCAL_COMMITTED` 或 `CROSS_COMMITTED` 的唯一 pickup 数 / pickup 总数。
- BPT：非空平台 batch 的本地决策与匹配时间；报告 mean、sum、median、p95 和 count。

每个流程均输出 `summary.json`、`metrics.csv`；每个算法、点位保留 `metrics.json`
和 `platform_timeseries.csv`。五个非 default sweep 各输出 OP、AR、BPT 三张独立的
六算法对比图，共 15 张。只有 default 输出平台收益时间图：每个算法分别输出总收益、
本地收益、分享订单收益、承接订单收益四张图，共 24 张。每张图将 P1--P4 与
`average` 五条曲线画在同一个坐标轴，横轴使用 `HH:MM` 真实时间；720 秒 deadline
排空阶段可使 formal_cd 曲线延伸至 22:12。绘图不修改原始逐 step CSV，而是每
6 个 20 秒 step 将累计收益做首尾差，得到该 2 分钟窗口内的收益；`average` 是同一
2 分钟窗口四个平台收益之和除以 4。raw seed 目录不重复生成 PNG。

仓库已用真实成都 `small/default` 点位完成六算法闭环；该结果只用于实现门禁，不能替代
formal 全点位实验，也不能据此宣称某算法在全部规模上最优。
