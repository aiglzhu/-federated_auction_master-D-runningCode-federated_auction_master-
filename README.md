# Federated Auction Simulation

多平台 EV 取派任务的同步仿真与训练框架。平台使用
`LOCAL / WAIT / RELEASE` 三动作 DDQN，并通过联邦 cross-value 与跨平台拍卖处理
`RELEASE` 包裹。唯一命令行入口是 `run_experiment.py`。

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
SciPy、NetworkX、Matplotlib 和 tqdm。

## 2. 成都数据

原始订单不提交到 Git。先将30个原始订单文件放在：

```text
dataset/Didichuxing/Chengdu/dataset/
├── order_20161101 ... order_20161110   train
├── order_20161111 ... order_20161120   validation
└── order_20161121 ... order_20161130   test
```

同时需要以下道路数据：

```text
dataset/Didichuxing/Chengdu/roadnetwork/chengdu.graphml
dataset/Didichuxing/Chengdu/roadnetwork/regions/region_nodes.data
dataset/Didichuxing/Chengdu/roadnetwork/regions/region_centers.data

> 0816 后成都主 adapter 改为读取 `roadnetwork/map_ChengDu`，构建无向最大连通图；
> 固定参考订单 `order_20161101` 生成 100 个 legacy-grid Region 和 100 个 Station。
> 上面两行预计算 CSV 仅保留给历史测试，不再作为主路径前置条件。
```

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
Test-Path dataset/Didichuxing/Chengdu/roadnetwork/chengdu.graphml
Test-Path dataset/Didichuxing/Chengdu/roadnetwork/regions/region_nodes.data
Test-Path dataset/Didichuxing/Chengdu/roadnetwork/regions/region_centers.data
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

DDQN 使用 platform-level ordered return：同一平台批次内所有 item 顺序 bootstrap，
批次经济与策略惩罚只落在批尾 transition，WAIT 通过后续 LOCAL 价值获得 credit；
RELEASE 额外承担批次级机会惩罚，只作为临近 deadline 或本地不可行时的备选。
学习奖励与平台经济利润分开记账。对顺序 item `j`：

```text
r_j = (economic_j + action_penalty_j) / 20
```

- `economic_j`：LOCAL 的本地净收益，或回填到原 RELEASE 的 origin CROSS 净收益；
- `action_penalty_j`：WAIT 每次 `-0.5`，本地冲突 `-1`，过期/终局未服务 `-10`；
- 服务其他平台、drop-off 等无法直接归因到 origin 动作的经济增量属于 non-action platform profit，进入平台 PnL reconciliation，不进入任何 item reward；
- action penalty 进入 DDQN reward，但不计入平台 economic profit。

Double-DQN target 定义为：

```text
y_j = r_j + (1 - done_j) * gamma^delta_steps_j * Q_target(s'_j, argmax Q_online)
```

其中 `gamma=0.95`。同一决策帧中的非尾 item 使用 `delta_steps=0`，batch 尾部使用实际跨越的 20 秒仿真步数；因此折扣只表示物理时间，不依赖同一 batch 内 parcel 的排列位置。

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
| DDQN gamma | 0.95（仅跨物理仿真步；同帧 item 不折扣） |
| WAIT 延迟惩罚 | 每次 WAIT `-0.5`，按批次汇入 platform policy penalty |
| RELEASE 机会惩罚 | 每次 RELEASE `-4.0`，批次级 shaping，不计入 economic profit |
| epsilon / WAIT prior | `1.0 → 0.05`，两者共享 35,000 nonempty batches 同步衰减 |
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
