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

### 2.1 Cainiao/LaDe 上海数据

原始输入不提交到 Git，放在以下路径：

```text
dataset/LaDe/Shanghai/pickup/pickup_sh.csv
dataset/LaDe/Shanghai/delivery/delivery_sh.csv
```

转换只选择 `ds=2026-06-19, 06-21, 06-25, 06-26`，输出为本地生成、不可提交的
`dataset/LaDe/Shanghai/parcel_v2/order_20260619`、`order_20260621`、
`order_20260625`、`order_20260626` 和 `metadata.json`。精确转换命令：

```bash
python dataset/LaDe/Shanghai/convert_to_parcel_v2.py
```

转换器使用 `pickup_time`/`delivery_time` 的 `Asia/Shanghai` 时间，保留原始事件秒数，
pickup 为 `tag=0`、delivery 为 `tag=1`；坐标是 WGS84 / `EPSG:4326`，不做 GCJ-02
变换。`metadata.json` 记录源文件 SHA-256、行数、日期不一致审计、schema 和生成规则。
成都的 `parcel_v2` 也属于本地生成输出；原始输入和生成数据均不要提交。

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
  --set 'routing.shortcut_mode="exact"' `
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
| formal 全车精确候选审计 | 完整 config 中设置 `routing.shortcut_mode="exact"`（候选上限字段仍保留） |
| baseline 的旧候选上限 | `--set routing.candidate_ev_limit=10`；该字段只影响 greedy baseline，不替代 formal shared shortcut |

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
后统一记录为 `formal_cd`。两个正式 preset 都是 test-only 的 window-all workload，
不做 parcel sampling，不接受 `parcel_num` flow 或 override；`ev_num` 始终表示每个
Platform 的 EV 数，联邦总数是 `ev_num × platform_num`。

正式数据契约如下。`default`、`ev_num`、`capacity`、`serving_range` 使用四个平台的
21–24 日基线；`platform_num` 使用独立平台日，P1--P16 依次绑定 1–16 日，每个平台
只读取自己的一天，不复用日期。

| preset | source mapping | demand window / deadline tail | service inset | road / CRS / parser |
|---|---|---|---:|---|
| `formal_cd`（`formal` 别名） | baseline=`order_20161121`–`24`；`platform_num`=`order_20161101`–`16`（P1–P16 一日一平台） | `[13:00,14:00)` / `14:12`（720 s） | 0.415 | `map_ChengDu`；GCJ-02→WGS84；`legacy-chengdu-v1` |
| `formal_cainiao` | `order_20260619`、`21`、`25`、`26` | `[09:00,10:00)` / `10:10`（600 s） | 0.275 | `osm_shanghai_drive.graphml`；WGS84 `EPSG:4326` identity；`osm-shanghai-v1` |

两者均以全天数据边界建立 11 个 grid 分界点（10×10 cells），再取中央 inset；pickup
和 drop-off 都必须在服务区内并在 `1000 m` 内 map match。窗口是 Asia/Shanghai 的真实
半开本地时间，保留原始到达秒数；窗口内记录按 semantic/canonical ID 去重，并在
`window_audit` 记录 raw、duplicate、outside-service-region、unmappable、accepted。

正式 preset 的五个 flow 完全相同：`default`、`ev_num`、`capacity`、`platform_num`、
`serving_range`；所以 `--experiment all` 是 5 个 flow、21 个点，不含 parcel-count
图或 parcel flow。轴值与默认值为：

| 轴 | `formal_cd` | `formal_cainiao` |
|---|---|---|
| `ev_num`（每平台） | 100 / 200 / 300 / 400 / 500；默认 300 | 20 / 50 / 100 / 200 / 300；默认 100 |
| `capacity` | 10 / 20 / 30 / 40 / 50；默认 30 | 20 / 30 / 50 / 80 / 100；默认 50 |
| `platform_num` | 2 / 4 / 8 / 12 / 16；默认 4 | 2 / 4 / 8 / 12 / 16；默认 4 |
| `serving_range` (km) | 2 / 3 / 4 / 5 / 6；默认 4 | 1 / 2 / 4 / 8 / 10；默认 4 |

`parcel_num` 仅在 resolved output 中作为兼容字段，等于实际 `pickup_total`，不是
输入配额。`pickup_total`、`dropoff_total`、`parcel_total`、各 Platform counts、
`ev_num`/`ev_total`、source mapping、fingerprints 和 `window_audit` 都以运行时
manifest/preflight 为准。当前 raw inputs、解析器和 inset 下，最终代码的 cold-cache
default preflight 实测审计基线为：

- `formal_cd` baseline：`37,962 pickup + 16,547 dropoff = 54,509`；P1/P2/P3/P4 分别为
  `9,454+4,100`、`9,393+4,007`、`9,542+4,129`、`9,573+4,311`。
- `formal_cd/platform_num` 的 16 日最大点：`149,484 pickup + 66,015 dropoff = 215,499`；
  P1–P16 分别为 `8,548+3,733`、`8,852+3,954`、`9,474+4,224`、
  `9,270+4,039`、`9,795+4,444`、`9,377+4,127`、`9,344+4,218`、
  `9,141+4,045`、`9,198+4,106`、`9,064+3,925`、`9,822+4,329`、
  `9,646+4,320`、`9,211+4,109`、`9,313+4,026`、`9,530+4,093`、
  `9,899+4,323`。
- `formal_cainiao`：`4,486 pickup + 676 dropoff = 5,162`；P1/P2/P3/P4 分别为
  `984+141`、`1,139+75`、`1,170+220`、`1,193+240`。

这些数字是当前数据/解析器版本的 sanity-check 基线，不是硬编码 quota，也不应作为
parcel sampling 输入；未来 raw data 或 parser 变化时，仍以当次 runtime preflight
manifest 为权威。

正式 preset 的 routing profile 与数据契约分开记录；下表不改变上面的日期、窗口、实际
包裹数量、EV/flow 轴或地图中央 inset：

| preset | `routing.shortcut_mode` | 首轮候选 K | rescue/total K |
|---|---|---:|---:|
| ordinary / synthetic | `exact` | 全部 EV | — |
| `formal_cd` / `formal_cainiao` | `balanced-shortcut-v1` | 64（每 Platform/每包裹） | 128 |

每个 private parcel query 先经过服务范围空间索引、车辆状态/重复包裹、route-prefix
capacity 和直线距离 deadline lower bound 粗筛，再确定性排序候选；首轮 64 个 EV 的
精确插入全部失败时才一次性扩到 128。shortlist 内仍使用精确路网和完整路线投影，最终
commit 仍校验 route version 与 evidence。FLTA 在一个 physical Batch 内固定 shortlist，
只刷新 shortlist 内发生 shadow-route 变化的 EV；边从非空变空时至多一次 rescue。

成都与上海 formal 图均为无向图，精确插入距离复用 pickup-source exact tree；有向图保持
有向最短路语义，不作对称假设。该机制的范围与边界见
[ADR-0011](docs/adr/0011-environment-owned-approximate-route-shortcut.md)。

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
python -m experiments.preflight --preset formal_cd --experiment all --dataset-split test --output-dir output/baseline-experiments/formal-full
python -m experiments.preflight --preset formal_cd --experiment all --dataset-split test --output-dir output/baseline-experiments/formal-full --rebuild-data-pool
python -m experiments.preflight --preset formal_cainiao --experiment all --dataset-split test --output-dir output/baseline-experiments/formal-cainiao-full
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
正式运行需按 preset 支持的 flow 执行 `--experiment all`；两个 formal preset 的
`all` 都只包含 5 个 flow、21 个点。

两个 formal preset 的 manifest-only preflight 会在独立 worker 中扫描各自的真实窗口、
建立中央服务区/map-match 后写出 actual totals、每平台 counts、source/context/road
fingerprints 与 `window_audit`；这些数量不是预设 quota，也不应通过 `parcel_num`
override 改写。preflight 与 run 使用同一 `--output-dir` 时复用 canonical cache；冷缓存
会建立一次 axis maximum pool，重复命令应显示 `cache=hit`。

small 全量各轴运行使用 `--experiment all`（Windows/WSL 也使用同一参数形式）：

```bash
python -m experiments.run_suite --preset small --experiment all --dataset-split test --output-dir output/baseline-experiments/small-full --max-workers 2 --flta-max-workers 1
```

formal 全量比较（WSL/Linux，一行；checkpoint 必须是已经验证过的 weights-only
文件；两个 formal preset 的 `all` 都不包含 `parcel_num`）：

```bash
python -m experiments.run_suite --preset formal_cd --experiment all --dataset-split test --output-dir output/baseline-experiments/formal-full --max-workers 4 --flta-max-workers 1 --checkpoint model/flta-episode-000200.pt
python -m experiments.run_suite --preset formal_cainiao --experiment all --dataset-split test --output-dir output/baseline-experiments/formal-cainiao-full --max-workers 4 --flta-max-workers 1 --checkpoint model/flta-episode-000200.pt
```

需要全车精确候选召回的 formal audit，应传入一份完整、当前 schema 的 `--base-config`，
其中 `routing.shortcut_mode` 显式为 `"exact"`；`routing.shortcut_candidate_ev_limit` 和
`routing.shortcut_rescue_ev_limit` 仍须保留为 schema 字段，exact mode 不用它们限制候选：

```bash
python -m experiments.run_suite --preset formal_cd --experiment all --dataset-split test \
  --base-config path/to/complete-formal-exact-config.json \
  --output-dir output/baseline-experiments/formal-exact-audit --max-workers 2 --flta-max-workers 1 \
  --checkpoint model/flta-episode-000200.pt
```

`--base-config` 路径必须指向完整的严格 schema-versioned JSON；不要只提供一个含
`shortcut_mode` 的片段。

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

`formal_cd/default` 未显式传入 `--methods` 时只运行 `localsum` 和 `flta`；显式传入
`--methods` 仍按调用者选择的方法运行。默认点的收益按每 3 个 Batch（60 s）汇总，
并额外生成 `AVG` 平台平均收益行和 `avg_op_timeseries.png`：

```bash
python -m experiments.run_suite --preset formal_cd --experiment default --dataset-split test --methods localsum flta --output-dir output/baseline-experiments/formal-cd-default-local-flta --max-workers 2 --flta-max-workers 1 --checkpoint model/flta-episode-000200.pt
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
| `--preset` | `small`、`formal_cd`、`formal_cainiao`（`formal` 是 `formal_cd` 的兼容别名）；决定点位、时间与 deadline 契约 |
| `--experiment` / `--axis` | named flow：`default`、`parcel_num`、`ev_num`、`capacity`、`platform_num`、`serving_range` 或 `all`；两个 formal preset 仅支持 `default`、`ev_num`、`capacity`、`platform_num`、`serving_range`；`--axis` 只兼容单 flow |
| `--methods` | 一个或多个 `localsum rl-capa mra impgta fed-ltd flta`；默认 formal_cd/default 为 `localsum flta`，其他 flow 为全部六个 |
| `--master-seed` | 单个 master seed（默认 `20260717`）；决定可复现的点 seed 与算法内部随机性；formal_cd 的订单读取/平台分配不依赖它 |
| `--master-seeds` | 空格分隔的多个 master seed；用于独立重复运行并生成跨 seed 均值/CI |
| `--checkpoint` | FLTA 显式 weights-only checkpoint 的绝对/相对路径；缺失、不兼容或省略都标记 unavailable。当前 CLI 没有 `--checkpoint-episode` 参数；请传入解析后的 checkpoint 文件或目录路径 |
| `--max-workers` | 同一 axis 内并行点位进程数，默认 `2`；每个点位只准备/加载一次环境，各方法按点内顺序运行并为每个算法隔离 runtime cache；它不控制点内 Platform policy 并行。64 GB 主机建议从 `4` 开始，观察单点峰值后最多提高到 `5` |
| `--flta-max-workers` | 同时加载 FLTA checkpoint 的上限，默认 `1`；有足够 GPU/显存时可显式提高，但不能超过 `--max-workers` |
| `--rebuild-data-pool` | 忽略有效 canonical cache，重新建立当前 selected split 的 axis maximum pool |
| `--output-dir` | 必填；写 summary、CSV、raw seed 目录、aggregate 结果和 plots |
| `--no-progress` | 关闭 Rich Live；不改变实验数据或 BPT |
| `--dry-run` | 仅写 `points.json`；不会加载 dataset、base config 或 checkpoint |
| `--base-config` | 可选的已验证实验 config 路径；未传时使用 runner 默认配置 |
| `--dataset-split` | built-in process 仅支持 `validation`、`test`（默认 `test`）；两个 formal preset 只支持 `test`，并在 CLI/preflight/process/worker 边界拒绝 train/validation；custom runner 可保留既有 split 行为 |

点位进程并行与点内平台并行是两个独立层次：完整 config 的
`training.cpu_workers`（默认 `4`）限制同一点位内各 Platform 的私有 policy 与 local
matcher planning；baseline policy、FLTA policy 和 Environment 内的 local matcher 都使用
该上限。所有平台结果在 physical Batch barrier 后按 canonical platform order 合并，
settlement 与 clock advancement 不在 worker 中执行。`--max-workers` 只决定同时运行
多少个点位进程，不会改变 `training.cpu_workers` 或 shortcut 的 K；
`--flta-max-workers` 只控制同时加载 FLTA checkpoint 的数量。

preflight 使用同样的 `--preset`、`--experiment`、`--dataset-split`、
`--output-dir`、`--master-seed`、`--base-config` 和 `--rebuild-data-pool` 参数，
但没有 `--methods`、`--checkpoint` 或算法运行阶段。固定配额 preset 验证 exact
pickup/drop-off/EV prefix；两个 formal preset 额外输出真实窗口的 accepted totals、每
平台 counts 和逐类型 audit。运行时 manifest 是 formal 实际数量的权威来源。

运行时 resolved config/manifest 同时记录 `routing.shortcut_mode`、
`routing.shortcut_candidate_ev_limit` 和 `routing.shortcut_rescue_ev_limit`；检查 formal
结果时应以这些字段确认使用的是 balanced 默认还是 exact audit。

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
- **avg_op**：`overall_profit / platform_count`，表示所有平台的平均收益；`ALL` 行的
  `op` 仍是联邦总收益，`AVG` 行的 `op`/`avg_op` 是平台平均收益。
- **AR**：唯一 pickup 进入 `LOCAL_COMMITTED` 或 `CROSS_COMMITTED` 的次数除以所选
  demand window 内的实际 pickup 总数（成都 `[13:00, 14:00)`、Cainiao `[09:00, 10:00)`）；
  重试、release 和重复事件不会重复计数。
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

`metrics.csv`、`platform_timeseries.csv`、`platform_metrics.csv`、`profit_timeseries.csv` 和每个 raw seed 的原始
数值永不平滑或重写。`formal_cd` 的 default 点会额外输出：

- `profit_timeseries.csv`：`formal_cd` 按 60 s（每 3 个 Batch）窗口、Cainiao 按默认
  120 s（2 min）窗口输出每个平台和 `ALL` 行；formal_cd 另外输出 `AVG` 行。包含
  `local_profit`、`origin_cross_profit`、`serving_cross_profit`、`op`、`avg_op`、
  `origin_op`、`matched_success_fare`、`profit_upper_bound` 以及三个对应的 rate。每个平台的 rate 分母是本行 `op`；`ALL` 先
  汇总三个利润分量，再计算 OP 和 rate；`AVG` 的 `op`/`avg_op` 是平台平均收益；
  `op=0` 时 rate 为 0。
- `platform_metrics.csv`：记录每个平台最终的 `op`、`ar`、`bpt` 和成功匹配包裹的
  `matched_success_fare`，并附加 `AVG` 行；`AVG` 对平台指标做算术平均。
- `avg_op_timeseries.png`：formal_cd 的 `AVG` 平台平均收益随时间变化曲线。
- `platform_origin_op.png`：不含 serving profit 的 origin OP 曲线。
- `platform_profit_rates.png`：local、origin-cross、serving-cross 三个 rate 的三联图。

`platform_timeseries.csv` 仍保留原有累计 20 s 样本，并增加累计成功匹配 fare 以及
每个平台的 `op`、`ar`、`bpt` 字段；上述窗口数据是独立派生产物。
平台图只以稀疏淡色 marker 标出 raw 观测值，主曲线先做展示专用的高斯平滑，再用
SciPy PCHIP 连接平滑点；图例中的 `platform mean` 是不加权的平台均值，rate 图的
`ALL (federation)` 是联邦 aggregate。原始点值和 CSV 不会被改写。点数不足或 SciPy
不可用时退化为平滑后的折线。
Sweep 图的 EV 横轴标签是 `EVs per platform`，formal 成都时钟覆盖 `13:00–14:12`，
Cainiao 覆盖 `09:00–10:10`，按约 10 分钟自适应刻度显示；图中使用实际
pickup/drop-off/parcel counts，不生成 parcel-count figure。Sweep 图同样保留 raw marker，
并在多 seed metadata 提供 CI 时绘制 mean 的 95% CI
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
`required/available`（固定配额 preset）、两个 formal preset 的 actual totals/counts 与
逐类型 `window_audit`、Region/Station fingerprint、Station 最大 snap distance、
cache 状态以及 context/road artifact 路径。退出码为非零时先查看对应的
`.cache/*-prepare.stderr.log` 和 `preflight.json`，不要混用 split；formal 数据的
中央服务区排除是预期的审计结果，不应通过 parcel quota 规避；Cainiao 的窗口和实际
pickup/drop-off 计数同样以 manifest 为准。固定配额 preset 若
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
