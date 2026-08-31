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

Region/Station 的空间边界生成后保持不变，不会为了容纳某一批订单动态扩大地图范围。
固定配额 workload 先在该边界内建立候选池；`formal_cd` 则读取选定 split 的完整
schema-valid 时间窗，再把不在中央 inset 服务区或无法在 1000 m 内 map match 的
pickup/drop-off 记录记入 audit 并排除。每个平台在每个 split 使用显式的 2--3 天源
文件；平台数超过 4 时按 P1--P4 周期复用源组，并以稳定互斥分配保证平台不重复获得
同一订单。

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

对比套件实现于 `baseline/Methods.py` 和 `experiments/`。六个方法共享同一个
`Environment` 的时钟、Batch、路线规划、生命周期和经济账本：

| 方法 | 本地阶段 | 跨平台阶段 |
|---|---|---|
| `localsum` | deadline 顺序的贪心插入；失败订单留在本地 `WAIT` 队列 | 无；LocalSum 永不进入 Cross Pool |
| `impgta` | 未来真实订单按 accuracy 采样、加有界零均值噪声，再按容量/费用门控贪心匹配 | 全 federation 同 Region、非原平台的 opaque EV 中均匀随机一次 |
| `mra` | reference 多轮最小报价匹配 | 与 ImpGTA 相同的 global same-Region random |
| `rl-capa` | CAPA Eq.6 容量/绕行效用与动态阈值；不使用 RL | 非联邦 EV 报价/拍卖 |
| `fed-ltd` | Batch 内 KM/Hungarian；未分配订单与残余 EV 组成 residual pool | residual same-Region EV 中均匀随机一次 |
| `flta` | 仅使用显式 checkpoint 的在线 weights-only 推理；无训练、探索或隐式模型 | 保留 FLTA 的现有竞价流程 |

每个跨平台订单每个 Batch 最多尝试一个 EV。失败后订单只留在 Cross Pool，下一
Batch 按该方法重新抽样/竞价；同一 Batch 不换 EV、不 fallback，也不返回本地阶段。
随机方法的 payment 固定为 `sharing_rate * fare`（默认 `0.3 * fare`）。

### 9.1 实验点位与时间

`small` 使用固定配额 demand window `[08:00, 09:00)`；`formal` 是兼容别名，解析
后统一记录为 `formal_cd`。`formal_cainiao` 与 `formal_cainiao_long` 保留各自的
历史固定配额契约。

`formal_cd` 是无配额的正式成都 workload，时间和数据语义固定如下：

- 订单时间按 `Asia/Shanghai` 的真实本地时间读取，窗口是半开区间
  `[13:00, 14:00)`，不做全天压缩或重映射；每个 pickup 的 deadline 是到达时间加
  `720 s`，因此仿真 horizon 延伸到 `14:12`。
- 只读取命令指定的 `--dataset-split`。窗口内所有 schema-valid pickup/drop-off
  记录先按 semantic/canonical ID 全局去重；不使用 `parcel_num` 配额、reservoir、
  固定比例或随机抽样。
- 全天订单 bounds 生成固定的 11 个分界点（10×10 cells）legacy grid，服务区再按
  `0.415` inset 裁成中央区域。pickup 与 drop-off 的服务点都必须落在该中央服务区内，并在
  `1000 m` 内 map match 到路网；其余行不进入 workload，但会在 `window_audit` 中
  分别记录 raw、duplicate、outside-service-region、unmappable 和 accepted 数量。
  中央裁剪会有审计排除，这是控制 formal 运行速度的有意取舍，不是输入损坏。
- 订单平台归属与 `master_seed` 无关，且保持全局 union 不变：2 平台合并为
  `P1 <- group1 + group3`、`P2 <- group2 + group4`；4 平台保持四个 base group；
  8/12/16 平台在同一 modulo-4 family 内按稳定 canonical ID 轮转。平台之间不
  重复获得订单。

`formal_cd` 只有 5 个 flow：`default`、`ev_num`、`capacity`、`platform_num` 和
`serving_range`。因此 `--experiment all` 展开为 5 个 flow、21 个点
（1 个 default 加 4 个五点 sweep），不接受 `parcel_num` flow 或 override。
`ev_num` 表示每个平台的 EV 数，联邦总数为 `ev_num × platform_num`；`parcel_num`
仅作为旧消费者的兼容字段，等于该点实际接受的 `pickup_total`，不是输入配额。

formal_cd 的 axis preparation 只建立一次选定 split 的最大 accepted pool，各点输出
实际 pickup/drop-off 总数、每平台 counts、EV counts、source mapping、context/road
fingerprint 和逐类型 `window_audit`；不要把实际数量误读为预设比例。比较时保持
split、source mapping、seed 和 canonical fingerprint 不变。

`formal_cainiao` 使用 `[13:00, 14:00)`、`600 s` deadline（最晚 `14:10`）；
`formal_cainiao_long` 使用 `[08:00, 22:00)`、`600 s` deadline（最晚 `22:10`）。
订单全部 `ASSIGNED` 或 `EXPIRED` 时任何 preset 都可提前结束。

| 轴 | small | formal_cd | formal_cainiao | formal_cainiao_long |
|---|---|---|---|---|
| `parcel_num` | 100, 200, 300, 400, 500 | 不支持；输出实际 `pickup_total` | 500, 1k, 2k, 5k, 10k | 500, 1k, 2k, 5k, 10k |
| `ev_num`（每平台） | 5, 10, 15, 20, 30 | 1k, 2k, 3k, 4k, 5k | 100, 150, 200, 300, 500 | 100, 150, 200, 300, 500 |
| `capacity` | 10, 20, 30, 40, 50 | 20, 30, 50, 80, 100 | 20, 30, 50, 80, 100 | 20, 30, 50, 80, 100 |
| `platform_num` | 2, 3, 4 | 2, 4, 8, 12, 16 | 2, 4, 8, 12, 16 | 2, 4, 8, 12, 16 |
| `serving_range` (km) | 0.5, 1.0, 1.5, 2.0, 2.5 | 1, 2, 5, 10, 20 | 1, 2, 4, 8, 10 | 1, 2, 4, 8, 10 |

`default` 是单点门禁流程：small default 为 300 pickup、10 EV、容量 30、4 平台、
1.5 km；formal_cd default 为每平台 2,000 EV、容量 50、4 平台、5 km，pickup、
drop-off 和 `parcel_num` 均以实际 accepted 结果为准；formal_cainiao default 为
5,000 pickup、200 EV、容量 50、4 平台、4 km；
formal_cainiao_long default 为 10,000 pickup、200 EV、容量 50、4 平台、4 km，
arrival window 为 `[08:00, 22:00)`。

### 9.2 命令

先查看真实 CLI 参数（不会启动仿真）：

```bash
python -m experiments.run_suite --help
```

首次运行正式点位前先做 manifest-only preflight。cold cache 会在独立的 axis
prepare worker 中解析道路、扫描所选 split、地图匹配并建立 maximum pool；cold path
会先扫描边界再进行第二遍解析/分区；父进程
只接收小 manifest，不加载完整 context，也不运行任何 baseline。再次运行相同命令
会显示 `cache=hit`，`--rebuild-data-pool` 可显式重建 canonical pool：

```bash
python -m experiments.preflight --preset formal_cd --experiment all --dataset-split test --output-dir output/baseline-experiments/formal_cd-preflight
python -m experiments.preflight --preset formal_cd --experiment all --dataset-split test --output-dir output/baseline-experiments/formal_cd-preflight --rebuild-data-pool
python -m experiments.preflight --preset formal_cainiao --experiment all --dataset-split test --output-dir output/baseline-experiments/formal_cainiao-preflight
python -m experiments.preflight --preset formal_cainiao_long --experiment default --dataset-split test --output-dir output/baseline-experiments/formal-cainiao-long-preflight
```

small 快速闭环（WSL/Linux，一行；`default` 只跑一个门禁点；省略 checkpoint
时 FLTA 记录 `unavailable`，其余 baseline 继续）：

```bash
python -m experiments.run_suite --preset small --experiment default --dataset-split test --output-dir output/baseline-experiments/small-quick --max-workers 2 --flta-max-workers 1
```

已实际完成一次真实成都 `small/default` 闭环：上述 process CLI（`--no-progress`、
`--max-workers 2`、`--flta-max-workers 1`）退出码为 0，5 个 baseline 成功，FLTA
因未提供 checkpoint 标记 `unavailable`，summary、logs、progress、metrics 均已生成；
由于 `default` 只有一个点，实际 effective workers 为 1，该单点不生成 sweep PNG。
正式运行需按 preset 支持的 flow 执行 `--experiment all`；`formal_cd` 的 `all` 只
包含 5 个 flow、21 个点。

`formal_cd` 的 manifest-only preflight 会在独立 worker 中扫描所选 split 的真实
`[13:00,14:00)` 窗口、建立中央服务区/map-match 后写出 actual totals、每平台 counts、
source/context/road fingerprints 与 `window_audit`；这些数量不是预设 quota，也不
应通过 `parcel_num` override 改写。

small 全量各轴运行使用 `--experiment all`（Windows/WSL 也使用同一参数形式）：

```bash
python -m experiments.run_suite --preset small --experiment all --dataset-split test --output-dir output/baseline-experiments/small-full --max-workers 2 --flta-max-workers 1
```

formal 全量比较（WSL/Linux，一行；checkpoint 必须是已经验证过的 weights-only
文件；`formal_cd` 的 `all` 不包含 `parcel_num`）：

```bash
python -m experiments.run_suite --preset formal_cd --experiment all --dataset-split test --output-dir output/baseline-experiments/formal-full --max-workers 4 --flta-max-workers 1 --checkpoint model/flta-episode-000200.pt
python -m experiments.run_suite --preset formal_cainiao --experiment all --dataset-split test --output-dir output/baseline-experiments/formal-cainiao-full --max-workers 4 --flta-max-workers 1 --checkpoint model/flta-episode-000200.pt
```

单独运行 `formal_cainiao_long` 的 FLTA default（200 EV、4 个 Platform、10,000
pickup；先完成上面的 preflight）:

```bash
python -m experiments.run_suite --preset formal_cainiao_long --experiment default --methods flta --dataset-split test --output-dir output/baseline-experiments/formal-cainiao-long-default --max-workers 1 --flta-max-workers 1 --checkpoint model/flta-episode-000200.pt --no-progress
```

只检查点位生成、不加载数据或 checkpoint：

```bash
python -m experiments.run_suite --preset formal_cainiao_long --experiment default --output-dir output/baseline-experiments/formal-cainiao-long-dry-run --dry-run
```

Windows PowerShell 对应的一行命令：

```powershell
conda run -n flta python -m experiments.run_suite --preset small --experiment all --dataset-split test --output-dir output/baseline-experiments/small-full --max-workers 2 --flta-max-workers 1
conda run -n flta python -m experiments.run_suite --preset formal_cd --experiment all --dataset-split test --output-dir output/baseline-experiments/formal-full --max-workers 4 --flta-max-workers 1 --checkpoint "model\flta-episode-000200.pt"
```

检查全部 formal 点位并写入 `points.json`（不加载地图、checkpoint 或模型）：

```bash
python -m experiments.run_suite --preset formal_cd --experiment all \
  --output-dir output/baseline-experiments/formal-dry-run \
  --max-workers 2 --dry-run
```

small/quick 门禁运行（不传 checkpoint；因此 FLTA 只会记录 unavailable）：

```bash
python -m experiments.run_suite --preset small --experiment default \
  --output-dir output/baseline-experiments/small-quick --no-progress
```

formal 逻辑/非 FLTA 数值运行（不需要 checkpoint）：

```bash
python -m experiments.run_suite --preset formal_cd --experiment default \
  --methods localsum rl-capa mra impgta fed-ltd \
  --output-dir output/baseline-experiments/formal-logic --max-workers 2
```

formal 六方法数值运行必须显式传入已经验证过的 weights-only checkpoint：

```bash
python -m experiments.run_suite --preset formal_cd --experiment all \
  --methods localsum rl-capa mra impgta fed-ltd flta \
  --checkpoint model/flta-episode-000200.pt \
  --output-dir output/baseline-experiments/formal-numeric --max-workers 2
```

多 master seed 运行（均值与 95% CI 只在至少两个 seed 时生成）：

```bash
python -m experiments.run_suite --preset small --experiment capacity \
  --master-seeds 20260717 20260718 20260719 \
  --output-dir output/baseline-experiments/small-capacity-3seed \
  --max-workers 2 --no-progress
```

可用 `--methods localsum mra` 等方式只选择需要的方法；不要把未实现的名称写入
列表。当前正式实验使用显式参数
`--checkpoint model/flta-episode-000200.pt`。省略 `--checkpoint` 不会自动搜索模型：
FLTA summary 只写 `status=unavailable` 和 reason。

### 9.3 参数设置

| 参数 | 作用与当前约束 |
|---|---|
| `--preset` | `small`、`formal_cd`、`formal_cainiao`、`formal_cainiao_long`（`formal` 仅兼容别名）；决定点位、时间与 deadline 契约 |
| `--experiment` / `--axis` | named flow：`default`、`parcel_num`、`ev_num`、`capacity`、`platform_num`、`serving_range` 或 `all`；`formal_cd` 仅支持 `default`、`ev_num`、`capacity`、`platform_num`、`serving_range`；`--axis` 只兼容单 flow |
| `--methods` | 一个或多个 `localsum rl-capa mra impgta fed-ltd flta`；默认全部六个 |
| `--master-seed` | 单个 master seed（默认 `20260717`）；决定可复现的点 seed 与算法内部随机性；formal_cd 的订单读取/平台分配不依赖它 |
| `--master-seeds` | 空格分隔的多个 master seed；用于独立重复运行并生成跨 seed 均值/CI |
| `--checkpoint` | FLTA 显式 weights-only checkpoint 的绝对/相对路径；缺失、不兼容或省略都标记 unavailable。当前 CLI 没有 `--checkpoint-episode` 参数；请传入解析后的 checkpoint 文件或目录路径 |
| `--max-workers` | 同一 axis 内并行点位数，默认 `2`；每个点位只准备/加载一次环境，点内算法保持串行，并为每个算法隔离 runtime cache。64 GB 主机建议从 `4` 开始，观察单点峰值后最多提高到 `5` |
| `--flta-max-workers` | 同时加载 FLTA checkpoint 的上限，默认 `1`；有足够 GPU/显存时可显式提高，但不能超过 `--max-workers` |
| `--rebuild-data-pool` | 忽略有效 canonical cache，重新建立当前 selected split 的 axis maximum pool |
| `--output-dir` | 必填；写 summary、CSV、raw seed 目录、aggregate 结果和 plots |
| `--no-progress` | 关闭 Rich Live；不改变实验数据或 BPT |
| `--dry-run` | 仅写 `points.json`；不会加载 dataset、base config 或 checkpoint |
| `--base-config` | 可选的已验证实验 config 路径；未传时使用 runner 默认配置 |
| `--dataset-split` | built-in process 仅支持 `validation`、`test`（默认 `test`）；`train` 仅供 custom legacy runner 或 preflight 使用 |

preflight 使用同样的 `--preset`、`--experiment`、`--dataset-split`、
`--output-dir`、`--master-seed`、`--base-config` 和 `--rebuild-data-pool` 参数，
但没有 `--methods`、`--checkpoint` 或算法运行阶段。固定配额 preset 验证 exact
pickup/drop-off/EV prefix；`formal_cd` 额外输出真实窗口的 accepted totals、每平台
counts 和逐类型 audit。

baseline 内部 `BaselineConfig` 默认值不是 CLI 独立参数：
`utility_balance_gamma=0.5`、`omega=0.7`、`sharing_rate=0.3`、
`future_horizon_s=300`、`future_weight=0.8`、`future_accuracy=0.8`、
`future_noise_ratio=0.1`，以及 MRA 的 `mra_base_price=2.0`、
`mra_sharing_rate=0.5`、`mra_alpha=0.5`、`mra_beta=0.5`。当前
`--base-config` 能真实控制的相关 ExperimentConfig 字段包括
`auction.sharing_rate`（以及 runner 使用的其他正式 config 字段）；它目前不会
把 `mra_*` 或 `future_*` 这些 BaselineConfig 内部字段变成可配置项。不要把这些
内部默认值写成不存在的 CLI 参数。

### 9.4 指标、输出与图

- **OP**：authoritative ledger 中 LOCAL `fare-cost`、origin CROSS
  `fare-payment`、serving CROSS `payment-cost` 三部分之和。
- **AR**：唯一 pickup 进入 `LOCAL_COMMITTED` 或 `CROSS_COMMITTED` 的次数除以所选
  demand window 内的实际 pickup 总数（`formal_cd` 为 `[13:00, 14:00)`）；重试、
  release 和重复事件不会重复计数。
- **BPT**：非空平台 Batch 的本地决策与最终路线匹配时间；不包含候选发布、随机
  选择、竞价、payment、Rich 刷新或绘图时间。输出 mean、sum、median、p95、count。

目录结构示例：

```text
output-dir/
├── .cache/road/                    # immutable road arrays + manifest/fingerprint
├── .cache/<preset>/<axis>-<split>/ # axis maximum context + manifest
├── .cache/*-prepare.stdout.log     # axis worker stdout
├── .cache/*-prepare.stderr.log     # axis worker errors/traceback
├── preflight.json                  # manifest-only preflight summary (if requested)
├── summary.json                  # 状态、OP/AR/BPT、CI metadata、artifact paths
├── metrics.csv                   # 点位级汇总；unavailable 的数值列为空
├── raw/seed-<seed>/<point>/<method>/ # 每个 seed 的原始 metrics/CSV/平台 plots
├── aggregate/<point>/<method>/       # 多 seed 汇总 metrics.json/CSV/平台 plots
└── *.png                              # sweep OP/AR/BPT PNG
```

`metrics.csv`、`platform_timeseries.csv`、`profit_timeseries.csv` 和每个 raw seed 的原始
数值永不平滑或重写。default 点会额外输出：

- `profit_timeseries.csv`：按 120 s（2 min）窗口的每个平台和 `ALL` 行；包含
  `local_profit`、`origin_cross_profit`、`serving_cross_profit`、`op`、
  `origin_op` 以及三个对应的 rate。每个平台的 rate 分母是本行 `op`；`ALL` 先
  汇总三个利润分量，再计算 OP 和 rate；`op=0` 时 rate 为 0。
- `platform_origin_op.png`：不含 serving profit 的 origin OP 曲线。
- `platform_profit_rates.png`：local、origin-cross、serving-cross 三个 rate 的三联图。

`platform_timeseries.csv` 仍保留原有累计 20 s 样本；上述 2 min 数据是独立派生产物。
平台图只以稀疏淡色 marker 标出 raw 观测值，主曲线先做展示专用的高斯平滑，再用
SciPy PCHIP 连接平滑点；图例中的 `platform mean` 是不加权的平台均值，rate 图的
`ALL (federation)` 是联邦 aggregate。原始点值和 CSV 不会被改写。点数不足或 SciPy
不可用时退化为平滑后的折线。
Sweep 图同样保留 raw marker，并在多 seed metadata 提供 CI 时绘制 mean 的 95% CI
阴影（`1.96 * sample_std / sqrt(n)`）；单 seed 不生成或伪造 CI。累计 matched/AR
输入若下降会直接报错，绝不会通过 clamp 修复，也不要求不同 sweep 轴上的 AR 单调。
展示用 smoothing/shape-preserving 或线性连接只作用于绘图副本；原始点值、CSV、
summary 和 seed 标准差不被改写，也不通过平滑制造收益趋势。

FLTA unavailable 时 summary 只包含 `status`/`reason` 与方法 metadata，不写数字
曲线；对应 CSV 数值列为空，绘图自动排除该方法。Rich Live 的 Batch 面板显示
`simulated time`、`Batch N/max` 与百分比、`matched+expired/total`、Local Waiting、
Cross Pool、累计失败跨平台次数、OP、AR、BPT 和 wall runtime。

真实成都 `small/default` 闭环已通过，但该结果只用于实现门禁，不能替代 formal 全点位、
多 seed 实验，也不能据此宣称某算法在全部规模上最优。

### 9.5 Preflight 与故障排查

preflight 表格会列出 selected split、每个平台每种 task type 的
`required/available`（固定配额 preset）、formal_cd 的 actual totals/counts 与
逐类型 `window_audit`、Region/Station fingerprint、Station 最大 snap distance、
cache 状态以及 context/road artifact 路径。退出码为非零时先查看对应的
`.cache/*-prepare.stderr.log` 和 `preflight.json`，不要混用 split；formal_cd 的
中央服务区排除是预期的审计结果，不应通过 parcel quota 规避。固定配额 preset 若
`required > available`，再按报出的 split/platform/type 检查源文件、
`MAX_SOURCE_RECORDS`、地图匹配距离和 canonical maximum pool；修复输入后重跑同一
命令，必要时加 `--rebuild-data-pool`。

运行套件的点位日志、`progress.json`、`events.jsonl` 和结果都在各 point 目录内；
父进程只维护 `split_status.json` 和 Rich/non-TTY 汇总。缺少或不兼容的 FLTA
checkpoint 不会中止 baseline：该方法只写 `status=unavailable`/`reason`，其余五个
方法继续运行。若需要 FLTA 数值，显式传入已验证的 checkpoint
`model/flta-episode-000200.pt`，并先用 preflight 确认
数据 fingerprint。

### 9.6 Lossless exact-work performance benchmark

运行固定的 synthetic route-planning workload（seed `17`、固定图/订单/车辆/options，
`max_workers=2`）：

```bash
python -m benchmarks.lossless_experiment_performance \
  --rounds 5 --output output/lossless-performance/report.json
```

命令先 warm-up 1 轮，再对 baseline 和 optimized 各测 5 轮；报告使用 nearest-rank
median/p90，并分别记录 `shortest_distance` API calls、source-tree misses、pair-cache
hits/misses、route projections、checker calls 和进程 peak RSS。两种变体必须保持相同
workload/options/seed 和语义 fingerprint；报告范围明确为
`synthetic-planning-only`，不伪造 lifecycle、ledger、OP 或 AR。

报告中的 `timing` 是 `two-worker synthetic wall envelope`，包含 executor、fixture、
serialization、fingerprint 和 counter assembly；它不是 formal BPT，也不是
authoritative environment timing。`acceptance` 会用实际 aggregate counters 与 median
计算两项 gate：exact API calls 至少减少 30%，median runtime 至少改善 20%，并分别给出
实际百分比、target、`passed` 和 `overall_passed`。

性能门禁是至少减少 30% exact `shortest_distance` API calls，以及小 workload median
runtime 至少改善 20%。runtime 只属于 benchmark 报告，绝不作为 pytest timing 断言；
未达门禁时先检查 counters、profile 和内存，再在完全同语义的范围内重跑。禁止通过
修改 workload、seed、deadline、worker 数、精确性、Top-K/region approximation 或
incremental projection 追门槛。
