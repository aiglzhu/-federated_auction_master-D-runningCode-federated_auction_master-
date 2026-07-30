# 0729 Review Remediation Implementation Plan

> **For Codex:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to
> implement this plan task-by-task.
>
> 更新日期：2026-07-30
> 审查基线：`6e4e30f855256235013046e3b41eb65ddaadf056`  
> 当前状态：**CODE_COMPLETE——Phase 0–9 的实现、最小验证、训练入口和实验 runner 已完成；CP-903/904 仍 BLOCKED 于真实多 seed held-out 运行，不能用 synthetic/smoke 代替论文结论。**
> 直接依据：[0729 代码审查](0729_review.md)  
> 历史架构依据：[0726 更新计划](0726_update.md)

## 0. 执行约定

### 0.1 目标

在保留当前环境内核正确性的前提下，依次完成以下闭环：

1. 把平台完整 local profit 与动作训练 reward 明确分开，并完整输出 origin/serving
   两侧收益；
2. 建立无数据泄漏、可复现的 train/validation/test 实验基础；
3. 让累计合作贡献在新版本拍卖中对获胜优先级产生有界、可验证的正向影响；
4. 让合作平台拥有可学习的 `BID/SKIP` 决策，使 serving 收益进入可控的本地训练目标；
5. 逐项验证并改进 `WAIT` reward、task-level FL knowledge 和同平台资源耦合；
6. 补齐数据、地图、Region、Station、EV、配置文件和阶段终端输出的参数化；
7. 以真实 profile 为依据消除路线重复计算并批量化 DDQN，之后再决定是否启用更激进的
   CUDA 优化；
8. 最后运行多 seed、held-out、带消融和置信区间的论文实验。

目标架构不变：

```text
一个共享 Environment 和 GlobalClock
+ N 个平台私有 observation / policy / replay / optimizer
+ 一套版本化跨平台 auction mechanism
+ 平台私有训练、联邦 cross-value knowledge
+ 可审计的双边 settlement ledger
```

### 0.2 计划制定批次的边界（已完成）

2026-07-29 的计划制定批次只允许：

- 新建本计划；
- 在 README 增加 review/计划入口、当前状态和实施记录规则。

该批次不允许：

- 修改生产代码、配置默认值、测试或 benchmark；
- 把任何 `PLANNED` 项写成 `DONE`；
- 创建业务实现 commit；
- 根据 2-episode smoke 结果修改论文结论。

当前用户已在后续任务中明确授权执行代码修改、测试与提交；实施仍必须遵守本计划的阶段
依赖、`OPEN` 决策门和全局停止条件。

### 0.3 状态标记

| 状态 | 含义 |
|---|---|
| `OPEN` | 尚未冻结，必须在对应阶段质量门前决策 |
| `PLANNED` | 目标和步骤已规划，但尚未修改代码 |
| `IN_PROGRESS` | 已开始实施，必须记录分支/提交/测试 |
| `BLOCKED` | 停止条件触发，不得进入下一阶段 |
| `DONE` | 代码、测试、产物和文档质量门全部通过 |
| `REJECTED` | 经实验或设计审查明确不采用 |

实施者每次只推进一个 commit point；提交前必须把本文件相应台账从 `PLANNED`
更新为 `IN_PROGRESS`，提交和质量门通过后再更新为 `DONE` 并填写 SHA。

## 1. 规划原则与路线选择

### 1.1 三种路线

| 路线 | 优点 | 主要风险 | 结论 |
|---|---|---|---|
| 按 P1/P2/P3 严重度修复 | 直观 | 会把收益、拍卖、评估和 RL 混在大提交中 | 不采用 |
| 按子系统并行修改 | 开发吞吐高 | 各子系统会依据不同的收益和数据口径实现 | 只允许阶段内并行 |
| 按语义依赖推进 | 每阶段可验证、可回滚 | 阶段数较多 | **采用** |

采用的顺序是：

```mermaid
flowchart LR
    P0["P0 不变量与基线仪表"] --> P1["P1 完整收益报告"]
    P1 --> P2["P2 配置、划分与复现地基"]
    P2 --> P3["P3 累计合作 ledger"]
    P3 --> P4["P4 版本化合作拍卖"]
    P4 --> P5["P5 Candidate-side RL"]
    P5 --> P6A["P6A WAIT / reward"]
    P5 --> P6B["P6B Task-level FL"]
    P5 --> P6C["P6C Shadow resource action"]
    P6A --> P7["P7 环境参数化与阶段输出"]
    P6B --> P7
    P6C --> P7
    P7 --> P8["P8 性能优化"]
    P8 --> P9["P9 论文实验与结论"]
```

收益报告可以先修，因为它不改变 action、auction 或训练轨迹；累计合作和新拍卖必须等
held-out split 与复现模式完成后再调参。

### 1.2 必须保留的不变量

以下已有设计不得因本计划退化：

- 一个共享物理世界和一个 `GlobalClock`；
- 所有平台对同一 frozen frame 完成 action barrier 后，时钟只推进一次；
- local/cross proposal 先在 shadow state 结算，成功后原子发布；
- 环境通过 Protocol/依赖注入接入算法，不导入具体 DDQN/greedy；
- winner 只在 atomic commit 后获得内部 exact-location execution capability；
- 其他平台的 EV、route、queue、parcel exact location 和 ID-level history 不进入策略观测；
- settlement 的 origin/serving receipt 不重复计数；
- 每个性能优化都继续通过 barrier、privacy、feasibility 和 ledger guard。

### 1.3 先冻结的定义

平台完整收益只来自权威 ledger：

```text
platform_profit_total
  = local_utility_amount
  + origin_cross_utility_amount
  + serving_cross_utility_amount
  + dropoff_operational_utility_amount
  + waiting_cost_amount（仅当它被定义为真实经营时延成本时）
  + expiry_penalty_amount
  + conflict_penalty_amount
  + terminal_unserved_penalty_amount
```

符号沿用 ledger：收益为正、成本/penalty 为负。`waiting_cost_amount` 是否存在由
DEC-007 决定；如果选择的只是训练加速用 potential shaping，它不得写入
`platform_profit_total`。

必须同时保留两个不同指标：

- `platform_profit_total`：论文主指标和经营收益，等于完整 ledger；
- `action_attributable_reward`：可追溯到特定 origin/candidate 动作的训练信号。

不得继续使用一个含义不完整的 `platform_reward_totals` 同时代表二者。

### 1.4 需要在阶段质量门冻结的设计决策

| ID | 决策 | 推荐默认 | 状态 | 必须提供的证据 |
|---|---|---|---|---|
| DEC-001 | 完整收益是否包含 shaping | 不包含 | `DONE` | 账本恒等式测试 |
| DEC-002 | “累计分享任务”的主口径 | `served_for_others_completed_count`；completed 对应 cross pickup `COLLECTED`，另报 `shared_out_committed_count` | `DONE` | 幂等 lifecycle ledger |
| DEC-003 | 贡献如何归一化 | opportunity normalization + `log1p`/cap；可靠性单列 | `DONE` | 边界与单调测试 |
| DEC-004 | 新 winner 规则 | 版本化 quality-adjusted effective cost，不覆盖论文 baseline | `DONE` | 单调性、IR、预算、payment 与 paired-DP 分析 |
| DEC-005 | Candidate 决策形式 | 每平台独立二动作 `BID/SKIP` head/replay；报价仍由机制计算 | `DONE` | terminal serving credit tests |
| DEC-006 | Candidate 决策可见信息 | sanitized descriptor + 本平台私有资源摘要 + 合法 FL knowledge | `DONE` | privacy schema/negative tests |
| DEC-007 | WAIT 修复 | 折扣安全 delay shaping，与经营收益分离 | `DONE` | tiny MDP 枚举 |
| DEC-008 | FL task-level 空间信息 | 只加入不可逆的本地摘要和 availability mask，不加入 exact/coarse location token | `DONE` | feature schema v2 与 privacy tests |
| DEC-009 | 多 parcel 动作 | deadline/价值稳定排序 + 私有 shadow resource state | `DONE` | shadow route/version tests |
| DEC-010 | split 单位 | 日期/源文件优先，canonical ID 二次防重 | `DONE` | CP-202：三集合互斥、独立 fleet 与 fingerprint |
| DEC-011 | 随机模式 | `secure_runtime` 默认；`research_reproducible` 显式启用 | `DONE` | CP-204：secret 不入 artifact；research DP/pairwise 流可复现 |
| DEC-012 | 配置文件格式 | 先只支持 strict JSON，避免引入额外依赖 | `DONE` | CP-201：unknown/ignored field fail-fast，resolved config 可审计 |
| DEC-013 | Adapter 抽象边界 | 成都和 tiny synthetic 共用显式窄 Protocol/factory | `DONE` | synthetic contract + 成都 smoke |
| DEC-014 | GPU 目标 | 以端到端吞吐为准，不以“运行在 CUDA”作为成功 | `REJECTED` | 当前环境无 CUDA；保留显式 device 配置，不启用无证据优化 |

`OPEN` 决策未满足证据时，不得以默认机制提交；可以保留为显式 experimental flag。

## 2. Review 问题到实施阶段的追踪

| 修改 ID | Review 问题 | 优先级 | 负责阶段 | 最终可验证结果 |
|---|---|---:|---|---|
| CHG-001 | serving 收益未进入完整 local profit 报告/目标 | P1 | P1、P5 | 完整收益守恒，candidate 收益可归因 |
| CHG-002 | 累计合作与胜率方向相反 | P1 | P3、P4 | 贡献增大时 priority 不降，DP 胜率有 CI |
| CHG-003 | train/eval 复用任务与车队 | P1 | P2 | split 互斥、独立 fleet、test 不参与调参 |
| CHG-004 | 数据/Region/Station/EV 装配仍成都专用 | P1 | P7 | 成都/synthetic 通过同一环境 contract |
| CHG-005 | FL embedding 缺少 task-level 信息 | P2 | P6B | 同 frame 不同任务可合法地区分，有消融 |
| CHG-006 | `WAIT=0` 与折扣产生拖延激励 | P2 | P6A | tiny MDP 不再偏好无意义 WAIT |
| CHG-007 | 多 parcel 独立动作忽略资源耦合 | P2 | P6C | 冲突率下降且不产生指数动作空间 |
| CHG-008 | DP 随机性不受实验 seed 完整控制 | P2 | P2 | 安全/研究模式可区分且各守契约 |
| CHG-009 | 各阶段终端输出缺失 | P2 | P7 | TTY/non-TTY/JSONL 同 stage schema |
| CHG-010 | 路由和 truth check 重复 | P2 | P8 | 调用数和耗时下降，语义 fingerprint 不变 |
| CHG-011 | GPU 逐 parcel 推理低效 | P2 | P8 | batch inference/collate 后再比较 CPU/CUDA |
| CHG-012 | benchmark/产物只有 smoke 证据 | P2 | P0、P8、P9 | tiny/medium/paper 三档与多 seed 结果 |
| CHG-013 | routing 参数存在但不生效 | P3 | P7、P8 | 实现并测试，或从公开配置移除 |

## 3. 全局质量门与提交规则

### 3.1 每个 commit 的固定步骤

1. 从本计划选择一个 commit point，把状态更新为 `IN_PROGRESS`；
2. 先添加最小失败测试并确认失败原因就是目标缺口；
3. 实现通过该测试所需的最小修改；
4. 运行本阶段 targeted tests；
5. 运行静态检查和全量测试；
6. 行为变更额外运行固定 validation pilot；性能变更额外运行同机 before/after；
7. 更新 README、本计划的修改台账、commit SHA 和测试证据；
8. `git diff --check` 通过后才提交；
9. 提交必须是 green commit，不提交“仅有失败测试”的中间状态。

### 3.2 通用命令

当前已验证的 Python 环境为：

```bash
PYTHON_BIN=/home/sxh/miniconda3/envs/bench/bin/python
```

每个阶段至少执行：

```bash
$PYTHON_BIN -m pytest tests -q --capture=no
$PYTHON_BIN -m ruff check \
  config.py utility.py run_experiment.py \
  env baseline flta training tests benchmarks
git diff --check
```

性能阶段使用同机、同依赖、同数据 profile 比较：

```bash
$PYTHON_BIN benchmarks/benchmark_environment.py \
  --output-root /tmp/flta-benchmark-before \
  --report /tmp/flta-benchmark-before/report.json

$PYTHON_BIN benchmarks/benchmark_environment.py \
  --output-root /tmp/flta-benchmark-after \
  --report /tmp/flta-benchmark-after/report.json \
  --baseline /tmp/flta-benchmark-before/report.json
```

临时产物只写 `/tmp` 或配置的 ignored `output/`；不提交 dataset、checkpoint、
TensorBoard event 或大体积原始结果。

### 3.3 全局停止条件

出现以下任一情况，阶段状态改为 `BLOCKED`，不得用调宽测试阈值绕过：

- `platform_profit_total` 与 ledger 分量和不一致；
- validation/test 与 train canonical ID 有交集；
- secure runtime 的 key/noise schedule 出现在 manifest/checkpoint；
- contribution 增加会降低 deterministic winner priority；
- 新机制产生负 payment、无界补贴、系统性负 serving utility，且没有明确实验定义；
- candidate reward 无法追溯到一个可控 `BID/SKIP` 动作；
- shaping 被计入真实平台收益或同一成本被重复计数；
- privacy descriptor 新增可逆 exact location/route/EV 信息；
- 性能优化改变 barrier、winner、route feasibility、ledger 或 privacy fingerprint；
- paper test 在调参期间被读取或重复使用。

## 4. Phase 0：不变量、机制版本与行为前基线

### 4.1 阶段目标

只冻结不会因实验调参改变的恒等式和边界；记录任何行为修改前的语义与性能基线。
不得在本阶段冻结新的 reward 权重、贡献公式或 auction payment。

### 4.2 目标文件

- Modify: `utility.py`
- Modify: `env/Domain.py`
- Modify: `training/Experiment.py`
- Modify: `benchmarks/benchmark_environment.py`
- Modify: `tests/test_utility.py`
- Modify: `tests/test_performance_protection.py`
- Create: `docs/experiment_contracts.md`
- Modify: `README.md`

### 4.3 具体步骤

#### Task P0.1：收益与实验契约

1. 在 `docs/experiment_contracts.md` 写出第 1.3 节的完整收益恒等式、训练 reward
   边界、split 不泄漏规则、secure/research 模式边界；
2. 在 `env/Domain.py` 定义 JSON-safe 的收益分解契约，字段与
   `PlatformLedgerDelta` 一一对应，不复制计算公式；
3. 在 `utility.py` 增加唯一的 breakdown/total 纯函数；
4. 保留旧 `decision_attributable_ledger_total()` 作为 origin action 分析函数，
   但修正文档，禁止把它称为完整平台收益；
5. 在 `tests/test_utility.py` 增加所有分量正负组合、零值和精度测试。

Targeted test：

```bash
$PYTHON_BIN -m pytest tests/test_utility.py -q --capture=no
```

#### Task P0.2：机制和 artifact schema 版本

1. 为 auction mechanism、reward schema、FL feature schema、checkpoint 和 experiment
   artifact 分别记录版本号；
2. 未识别版本 fail fast，不静默按当前默认解释；
3. manifest 输出代码 commit、resolved config fingerprint、机制版本和数据 split；
4. 增加旧版本明确 load/reject 的测试，不承诺无限期兼容所有旧 checkpoint。

#### Task P0.3：行为前 benchmark

1. 先扩展 benchmark report：environment step、decision、transition、route projection、
   truth revalidation、Dijkstra/cache、DDQN inference/update、FL、峰值内存；
2. 新增 tiny 与 medium profile；medium 必须大于当前 smoke 且能在开发机重复运行；
3. 报告硬件、Python、PyTorch/CUDA、数据和 config fingerprint；
4. 同一 profile 重复至少 5 次，保存 median/p95 和语义 fingerprint；
5. 不以跨机器绝对毫秒数作为 CI 硬阈值。

### 4.4 提交点

| Commit ID | 建议消息 | 内容 | 状态 |
|---|---|---|---|
| CP-001 | `test: freeze profit split and experiment invariants` | 收益恒等式、schema 和 contract tests | `DONE`（`ebf9c99fa0319e9b61b4645668dc7d7548e21540`） |
| CP-002 | `feat: version experiment behavior and artifacts` | 机制/收益/FL/artifact 版本 | `DONE`（`28b4662b4a6af72b0f9d4e19e7dcdadbcc9fbbbb`） |
| CP-003 | `perf: record tiny and medium behavior baselines` | 仪表、profile 和修改前基线 | `DONE`（`f342ea631a24bb841e87ec22171aae8be96644c4`） |

### 4.5 退出条件

- 现有 396 个测试继续通过；
- 完整收益恒等式有唯一实现；
- tiny/medium 基线包含语义 fingerprint 和机器信息；
- 尚未改变 action、winner、payment、reward 或 FL feature。

## 5. Phase 1：完整平台收益报告，不改变训练行为

### 5.1 阶段目标

先修正“看不见 serving 收益”的报告缺口，但不把不可控 serving 收益广播给现有 origin
parcel transition，也不改变自动 bidder。

### 5.2 目标文件

- Modify: `training/Trainer.py`
- Modify: `training/Experiment.py`
- Modify: `training/utils/ProgressUtils.py`
- Modify: `env/utils/MetricUtils.py`
- Modify: `tests/training/test_trainer_and_progress.py`
- Modify: `tests/env/test_metric_utils.py`
- Modify: `tests/e2e/test_multi_platform_training.py`
- Modify: `README.md`

### 5.3 具体步骤

1. 将 `EpisodeTrainingResult` 和 `ExperimentRunSummary` 拆为：
   `platform_profit_totals`、`platform_profit_breakdowns`、
   `action_reward_totals`；
2. 若为兼容旧消费者暂留 `platform_reward_totals`，必须标成 schema-versioned deprecated
   alias，并在下一 checkpoint/artifact 大版本移除；
3. Trainer 每 step 累计完整 `PlatformLedgerDelta`，同时保留现有动作 reward 累计；
4. JSONL、最终 JSON、manifest、TensorBoard 输出相同字段名和单位；
5. 增加“平台只获得 serving 收益”的集成场景，验证完整收益变化而 origin replay
   transition 不变；
6. 验证 step、episode、run summary 三层总额都等于 receipt/ledger 汇总；
7. README 明确当前 DDQN 仍只优化 origin action reward；candidate 可控性在 P5 实现。

Targeted tests：

```bash
$PYTHON_BIN -m pytest \
  tests/test_utility.py \
  tests/env/test_metric_utils.py \
  tests/training/test_trainer_and_progress.py \
  tests/e2e/test_multi_platform_training.py \
  -q --capture=no
```

### 5.4 提交点

| Commit ID | 建议消息 | 内容 | 状态 |
|---|---|---|---|
| CP-101 | `feat: report complete platform profit breakdown` | result/summary/JSONL/TensorBoard | `DONE`（`904caecc66c6aac6e21d4d1187a78ac468455c55`） |
| CP-102 | `docs: distinguish platform profit from action reward` | README 与契约说明 | `DONE`（SHA 在下一台账提交回填） |

### 5.5 退出条件

- serving-only 场景能在所有 artifact 中看到收益；
- 原有 DDQN action/replay 数量和 greedy/FLTA winner fingerprint 不变；
- 任何图表都不再把 incomplete origin reward 标成完整 local profit。

## 6. Phase 2：外部配置、held-out 划分与随机复现地基

### 6.1 阶段目标

在修改合作机制前，先保证所有参数、数据 split 和随机模式可审计、可复现。配置文件入口
在本阶段先实现；完整 adapter 抽象留到 P7，避免为尚不存在的实现建立插件系统。

### 6.2 目标文件

- Modify: `config.py`
- Modify: `run_experiment.py`
- Modify: `env/utils/TaskUtils.py`
- Modify: `env/Environment.py`
- Modify: `training/Experiment.py`
- Modify: `training/Trainer.py`
- Modify: `flta/Privacy.py`
- Modify: `tests/test_config.py`
- Modify: `tests/env/test_task_partition.py`
- Modify: `tests/e2e/test_multi_platform_training.py`
- Modify: `tests/training/test_trainer_and_progress.py`
- Modify: `README.md`

### 6.3 具体步骤

#### Task P2.1：Strict JSON 配置

1. 增加 `--config PATH`，只接受 JSON；
2. 从 JSON 严格构造 typed dataclass；未知字段、类型错误、未实现枚举立即失败；
3. CLI 显式 flag 只覆盖配置文件对应值，并记录 override；
4. manifest 保存 resolved config、source config hash 和 override 列表；
5. 当前未生效的 generation/routing 字段先 fail fast 或移出公开 schema。

测试：

- unknown key、拼写错误和 unsupported generation method 失败；
- config → snapshot → config round-trip；
- CLI override 优先级稳定；
- resolved snapshot 与运行时实际对象一致。

#### Task P2.2：Train/validation/test manifest

1. 在读取原始记录后、平台 partition 前，按源日期/文件生成互斥 split；
2. canonical ID 作为二次去重与泄漏保护；
3. 分别生成 task partition、fleet seed 和 prepared environment；
4. training 只使用 train，周期 evaluation 只使用固定 validation；
5. final test 需要显式命令/flag，只允许在配置冻结后执行；
6. 三个 split 的 source IDs、canonical IDs 和 fingerprint 写入 manifest；
7. 不足数据时明确失败，不允许 validation/test 回退到 train。

测试：

- 三个 ID 集合两两不交；
- 同 split + seed 得到相同任务/fleet；
- 不同 split 的任务和 fleet fingerprint 不同；
- evaluation 前后 train environment、replay、optimizer 和 RNG 不变；
- final test 次数和使用时机有审计记录。

CP-202 当前实现记录：配置 schema 9 已改为显式、互斥的
`train/validation/test_source_files`；source/canonical/semantic 三层泄漏检查、
各 split 独立的 bounded source pool、partition/fleet seed、prepared fingerprint、
三份 partition manifest 与完整 `*-data-splits.json` sidecar 已落地。当前执行角色仍为
train；validation 隔离和 final-test barrier 明确留在 CP-203。config、task
partition、artifact、trainer 与 e2e 定向门禁共 `182 passed`（1 个既有 protobuf
deprecation warning）；提交 SHA 待本提交完成后回填。

#### Task P2.3：安全与研究随机模式

1. 增加显式 `secure_runtime` 与 `research_reproducible`；
2. secure 模式继续使用 OS entropy，仍是默认值，不承诺逐位复现；
3. research 模式从专用 experiment seed 派生 DP stream 和必要的私有随机流；
4. manifest 只记录 provider、模式和不可逆 fingerprint；
5. checkpoint 不保存 secure secret；research 模式保存可验证但不泄漏生产 key 的状态；
6. 分别声明 CPU 同版本精确复现和 GPU/跨版本统计复现的边界。

PyTorch 官方说明同一 seed 也不能保证跨 release、跨平台或 CPU/GPU 完全相同，因此 manifest
必须固定软件与设备环境，不能只保存 `master_seed`
（[PyTorch Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)）。

### 6.4 提交点

| Commit ID | 建议消息 | 内容 | 状态 |
|---|---|---|---|
| CP-201 | `feat: load and persist resolved experiment config` | strict JSON、override、fail-fast | `DONE`（`2b942082162696e522e4608d30ab26671e19a6ad`） |
| CP-202 | `feat: add held-out experiment split manifests` | split、独立 prepared env/fleet | `DONE`（`782ca8b80b8c464b71f060bf30234117ab59804b`） |
| CP-203 | `feat: isolate validation and final test execution` | detached validation stack 与真实 split 审计；one-shot final-test 由 CP-901 完成 | `DONE`（`02bf27d…`、`247c777`） |
| CP-204 | `feat: add explicit research reproducibility mode` | secure/research RNG contract | `DONE`（`02bf27d9132611be4ad5a1723c6bb1c5223f3678`） |

### 6.5 退出条件

- train/validation/test 无任何 ID 重叠；
- 相同 research config/seed/checkpoint 在同一 CPU 软件栈复现相同 DP 流和轨迹；
- secure 模式仍使用 OS entropy，公开 artifact 无 secret；
- 后续机制参数只能使用 validation 选择，不能读取 final test。

## 7. Phase 3：累计合作贡献 ledger，只观测不改 winner

### 7.1 阶段目标

先建立可靠、可持久化的累计合作事实，再让它影响拍卖。P3 完成后，论文 baseline 的 winner
和 payment 必须完全不变。

### 7.2 目标文件

- Modify: `env/Domain.py`
- Modify: `flta/Auction.py`
- Modify: `env/Environment.py`
- Modify: `env/utils/SettlementUtils.py`
- Modify: `training/Trainer.py`
- Modify: `training/Experiment.py`
- Modify: `tests/flta/test_privacy_and_auction.py`
- Modify: `tests/env/test_environment_barriers.py`
- Modify: `tests/training/test_trainer_and_progress.py`

### 7.3 具体步骤

1. 将当前 `ServingQualityLedger` 拆成不可混用的事实：
   - `shared_out_committed_count`；
   - `served_for_others_awarded_count`；
   - `served_for_others_completed_count`；
   - `service_opportunity_count`；
   - `service_reliability`；
2. 推荐以完成的 `served_for_others_completed_count` 作为主贡献，award/count 只做诊断；
3. 每个 assignment/event 只计一次，重复 lifecycle event 幂等；
4. campaign ledger 跨 training episode 和 checkpoint 持续，但 train、validation、test
   各自拥有独立实例；
5. evaluation 默认只读冻结 snapshot，不得反向污染 train ledger；
6. 提供 `log1p`/cap 和 opportunity-normalized 派生值，但本阶段不接入 winner；
7. summary/JSONL/TensorBoard 输出 raw count、normalized contribution、reliability 和机会数；
8. checkpoint round-trip、resume 和旧 schema 迁移/拒绝均有测试。

### 7.4 测试点

- `1/1` 与 `100/100` 的 reliability 相同但累计贡献不同；
- 相同质量、不同 fleet/opportunity 的 normalized contribution 不因规模直接失真；
- count 达到 cap 后边际增益递减；
- 低可靠性平台不能只靠无限 count 获得无界 reputation；
- train → validation → train 不改变训练 ledger；
- checkpoint 前后 count、version、seen assignment IDs 相同；
- `paper_baseline` 的 winner/payment golden tests 不变。

### 7.5 提交点

| Commit ID | 建议消息 | 内容 | 状态 |
|---|---|---|---|
| CP-301 | `feat: persist cumulative cooperation contributions` | ledger、生命周期、幂等性 | `DONE`（`b4815f513be561370d0c389e1e53a5e8a5cac8bb`） |
| CP-302 | `feat: report contribution and reliability metrics` | JSONL/TensorBoard/summary cooperation metrics | `DONE`（`a08837d`） |

### 7.6 退出条件

- 累计事实可跨 episode/resume 复现；
- split 间完全隔离；
- winner/payment 与 P2 baseline 完全一致。

## 8. Phase 4：版本化 contribution-aware auction

### 8.1 阶段目标

保留 `paper_baseline`，新增显式机制版本。贡献和服务质量必须提高 winner priority，
但不能以无界补贴、负支付或牺牲最低服务质量为代价。

### 8.2 目标文件

- Modify: `config.py`
- Modify: `utility.py`
- Modify: `flta/Auction.py`
- Modify: `flta/Privacy.py`
- Modify: `env/utils/SettlementUtils.py`
- Modify: `tests/test_utility.py`
- Modify: `tests/flta/test_privacy.py`
- Modify: `tests/flta/test_privacy_and_auction.py`
- Modify: `tests/env/test_environment_barriers.py`
- Create: `benchmarks/analyze_auction_monotonicity.py`
- Modify: `README.md`

### 8.3 机制设计步骤

1. 保留当前最低 noisy bid + reverse-Vickrey payment 的 golden baseline；
2. 在新版本中将 private/noisy cost 与 potential quality、reliability、bounded contribution
   分开表示，不继续用正号把高质量加到“越低越好”的 bid 上；
3. 比较两种等价排序表示：
   - 推荐候选：
     `effective_cost = noisy_cost - bounded_quality_bonus
     - bounded_reliability_bonus - bounded_contribution_bonus`，按升序；
   - `quality_bonus - cost` 后按 score 降序；
4. winner ranking 与 payment 分开定义和测试；不得因排序形式相近就沿用旧 payment 证明；
5. 明确 tie-break、单 bidder、reserve、payment 上下界、origin budget 和 serving IR；
6. 使用质量门槛、cap/衰减和 opportunity normalization 防止刷量与头部锁定；
7. DP 使用共同随机数做成对单调性测试：相同 noise draw 下增加贡献不得降低 priority；
8. 再用固定 seed Monte Carlo 报告贡献分桶的 win probability 与置信区间；
9. validation pilot 检查“正向但非垄断”；未达到要求时保留 experimental，不升级默认。

Scoring auction 文献把价格与非价格质量通过预先定义的 scoring rule 共同用于 winner
选择；这支持“成本与质量分开建模”，但不自动证明本项目的新 payment/IR 性质
（[Asker & Cantillon, 2008](https://doi.org/10.1111/j.1756-2171.2008.00004.x)）。

### 8.4 测试点

```text
固定 cost/fare/resource/noise：
contribution ↑  => winner priority 不下降
reliability ↑   => winner priority 不下降
private cost ↑  => winner priority 不上升
低于质量门槛    => 不能仅靠 count 获胜
达到 contribution cap 后边际影响趋近 0
```

还必须测试：

- origin utility 与 serving utility 分开且不重复；
- payment 有限、非负并满足配置边界；
- 相同输入与 seed 的排序稳定；
- DP accountant、descriptor 白名单和签名上下文不退化；
- baseline 与新机制能在同一实验矩阵中并存。

### 8.5 提交点

| Commit ID | 建议消息 | 内容 | 状态 |
|---|---|---|---|
| CP-401 | `feat: add versioned contribution-aware auction ranking` | 新 score/effective cost，不动 baseline | `DONE`（`b4815f513be561370d0c389e1e53a5e8a5cac8bb`） |
| CP-402 | `feat: validate contribution-aware payment boundaries` | payment、IR、budget、tie-break | `DONE`（`b4815f513be561370d0c389e1e53a5e8a5cac8bb`） |
| CP-403 | `test: verify dp contribution win-rate monotonicity` | paired noise + Wilson CI Monte Carlo 工具 | `DONE`（`a08837d`）；10k draws 单调 |

### 8.6 退出条件

- deterministic priority 单调；
- DP win-rate 曲线在预设区间内单调不减并报告 CI；
- payment/IR/budget 全部通过；
- 多 seed validation 没有由 fleet size 或邀请机会造成的伪效果；
- `paper_baseline` 继续可运行和比较。

## 9. Phase 5：Candidate-side `BID/SKIP` RL 与完整本地目标

### 9.1 阶段目标

让合作平台主动决定是否参与服务外部任务。现有 origin
`LOCAL/WAIT/RELEASE` 动作不变；candidate action 使用独立二动作空间，避免把两个角色硬塞进
同一个 head。

### 9.2 推荐的最小设计

```text
每个平台
├── Origin DDQN: LOCAL / WAIT / RELEASE
│   └── origin-action replay
└── Candidate DDQN: BID / SKIP
    └── candidate-action replay

两者：
- 都只看本平台私有状态和允许的 federated knowledge；
- 分别接受可归因 reward；
- 完整经营结果统一由 platform_profit_total 报告。
```

Candidate DDQN 只决定参与，不直接输出任意价格；bid/effective score 仍由已验证机制根据私有
成本和公开参数生成。这样能控制 action 空间并保留 payment 边界。

### 9.3 目标文件

- Modify: `env/Domain.py`
- Modify: `env/Environment.py`
- Modify: `flta/DDQN.py`
- Modify: `flta/FLTA.py`
- Modify: `flta/Privacy.py`
- Modify: `training/Experiment.py`
- Modify: `training/Trainer.py`
- Modify: `tests/flta/test_ddqn.py`
- Modify: `tests/flta/test_flta_integration.py`
- Modify: `tests/env/test_environment_barriers.py`
- Modify: `tests/env/test_privacy_boundary.py`
- Modify: `tests/training/test_trainer_and_progress.py`
- Modify: `tests/e2e/test_multi_platform_training.py`

### 9.4 具体步骤

#### Task P5.1：领域和隐私契约

1. 定义 `CandidateParticipationObservation`、`CandidateAction.BID/SKIP`、
   action mask、decision record 和 outcome record；
2. 冻结决策时刻：candidate 收到 sanitized descriptor 后、生成 sealed intent 前；
3. observation 只含 sanitized descriptor、本平台私有资源摘要、自己的合作历史和合法
   federated embedding；
4. action barrier 按 lot 收齐候选平台决定；stale/duplicate/wrong-platform 仍在 commit 前失败；
5. `SKIP` 不生成 intent，不消耗 privacy budget；
6. `BID` 才进入现有 privacy/bid/truth validation 流程；
7. winner exact location grant 和原子回滚规则不变。

#### Task P5.2：Candidate DDQN

1. 先为二动作 mask、Double-DQN target、replay isolation 和 checkpoint 写失败测试；
2. 实现每平台私有 candidate online/target/optimizer/replay/RNG；
3. 可共享经过审计的 encoder trunk，但 optimizer/replay/checkpoint 必须明确归属；
4. exploration 与 origin policy 使用独立派生 RNG；
5. episode 内 federated version lock 规则与 origin 一致；
6. checkpoint schema bump，测试 resume 与旧 schema 明确迁移/拒绝。

Double DQN 用 online network 选择 next action、target network 评估该 action，以降低标准 DQN
的过估计问题；本阶段不得退化为同一 target 做选择和评估
（[van Hasselt, Guez, & Silver, 2016](https://doi.org/10.1609/aaai.v30i1.10295)）。

#### Task P5.3：Serving reward 归因

1. committed winner 的 candidate transition 接收
   `serving_cross_utility_amount` 及明确的执行失败/机会成本；
2. loser/skip 不得获得 winner serving utility；
3. 不把平台级 serving 收益平均广播到同 frame 的所有 origin parcel；
4. 延迟执行结果需要 pending transition 时，使用 assignment ID 幂等回填；
5. 验证所有 action-attributable rewards 的总和与完整 ledger 的差异仅来自明确标记的
   non-action operational 项；
6. 同时记录 candidate accept rate、win rate、serving profit、资源占用和后续本地机会成本。

### 9.5 最小端到端测试

构造一个 origin task、两个 candidate：

- P2=`SKIP`、P3=`BID` 时只有 P3 intent；
- P3 不可行时无 partial commit、无 exact-location grant；
- P3 获胜时只有其 candidate transition 得到 serving 归因；
- origin 和 P3 ledger 各自守恒；
- checkpoint/resume 后动作 RNG、pending transition 和 FL version 正确；
- 一个 joint step 仍只推进一次全局时钟。

### 9.6 提交点

| Commit ID | 建议消息 | 内容 | 状态 |
|---|---|---|---|
| CP-501 | `feat: add candidate participation domain decisions` | observation/action/barrier/privacy | `DONE`（`8fbc8cd88c7646a47cecf7f8a48ad85112ec9521`） |
| CP-502 | `feat: train private candidate participation policies` | 二动作 DDQN/replay/checkpoint | `DONE`（`09de8cd`） |
| CP-503 | `feat: attribute serving profit to candidate actions` | terminal transition 与 local objective | `DONE`（`09de8cd`） |

### 9.7 退出条件

- 每个 serving reward 都能追溯到一个可控 candidate action；
- 完整 local profit、origin reward、candidate reward 三者名称和口径清楚；
- privacy、atomicity、clock、FL version 和 checkpoint tests 全部通过；
- validation pilot 证明 candidate policy 至少不是始终 BID/SKIP 的退化策略，否则不升级默认。

## 10. Phase 6A：修正 WAIT 折扣激励与 reward 尺度

### 10.1 阶段目标

只修改 reward；不同时改变 FL feature 或多 parcel action selector，以便通过消融解释结果。

### 10.2 目标文件

- Modify: `config.py`
- Modify: `utility.py`
- Modify: `training/Trainer.py`
- Modify: `flta/DDQN.py`
- Modify: `tests/test_utility.py`
- Modify: `tests/flta/test_ddqn.py`
- Modify: `tests/training/test_trainer_and_progress.py`
- Create: `tests/flta/test_reward_micro_mdp.py`

### 10.3 具体步骤

1. 建立 tiny finite MDP，枚举“立即失败”和“WAIT k 次后失败”的 discounted return；
2. 分开比较：
   - 真实经济 holding/delay cost；
   - time-aware discount；
   - 不进入经营账本的 potential-based shaping；
3. 若采用固定 step holding cost，至少验证它消除
   `-P` terminal penalty 在 `gamma<1` 下被延迟折扣的套利；
4. 若采用 potential shaping，终局 potential 必须为 0，且不改变
   `platform_profit_total`；
5. raw ledger amount 只用于经营报告；写入 replay 的 normalized action reward
   统一除以 `normalization_scale`；
6. TensorBoard 同时报 raw/normalized，不再让配置名与实现不一致；
7. 在 validation 上比较动作比例、等待时长、完成率、完整收益和 tail latency。

Potential-based shaping 在满足特定势函数形式时可以保持最优策略不变；任意手工 shaping
没有该保证，因此必须把它与真实经营成本分开
（[Ng, Harada, & Russell, 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)）。

### 10.4 提交点

| Commit ID | 建议消息 | 内容 | 状态 |
|---|---|---|---|
| CP-601 | `test: expose discounted terminal wait incentive` | tiny MDP 与尺度 contract | `DONE`（`c1a4149`） |
| CP-602 | `fix: remove discounted wait incentive` | 固定 WAIT shaping 并保持 profit 分账 | `DONE`（`c1a4149`） |
| CP-603 | `fix: normalize ddqn action rewards consistently` | replay/logging/doc 一致 | `DONE`（`a08837d`） |

### 10.5 退出条件

- tiny MDP 不偏好无意义拖延；
- shaping 与真实 profit 分离；
- 单因素 validation 通过后才与 P6B/P6C 组合。

## 11. Phase 6B：增强 privacy-safe task-level FL knowledge

### 11.1 阶段目标

使同 frame 中不同 parcel 得到有信息量的 FL embedding，同时不引入其他平台实时状态或可逆
exact location。

### 11.2 目标文件

- Modify: `env/Domain.py`
- Modify: `flta/FLTA.py`
- Modify: `flta/FederatedLearning.py`
- Modify: `training/Trainer.py`
- Modify: `tests/flta/test_flta_integration.py`
- Modify: `tests/flta/test_federated_learning.py`
- Modify: `tests/env/test_privacy_boundary.py`
- Modify: `docs/simulation_environment.md`

### 11.3 具体步骤

1. 先版本化 authorized feature schema；
2. 首批只加入本平台可直接计算的：
   - deadline slack；
   - 本地可行 EV 数比例；
   - 最小增量距离/时间的归一化摘要；
   - parcel role（origin/candidate）；
   - 本平台相似历史的 success/return 摘要；
3. coarse region/demand token 必须先更新 threat model 并证明不可逆到 exact node；
4. origin release outcome 与 candidate serving outcome 使用显式 role/label schema，
   不把两个目标混成同一个未标记 scalar；
5. feature 不允许引用其他平台当步 EV、route、queue、bid 或 task IDs；
6. checkpoint/manifest 保存 feature schema/version；
7. 做 zero/constant/no-FL/clear/masked/new-feature 消融；
8. 除 loss 外报告 AUC、校准误差、完整收益和 privacy tests。

FedAvg 的核心是各 client 在本地数据上计算更新、server 聚合更新，而不是集中原始数据；
本项目仍应保持这一边界
（[McMahan et al., 2017](https://proceedings.mlr.press/v54/mcmahan17a.html)）。

### 11.4 提交点

| Commit ID | 建议消息 | 内容 | 状态 |
|---|---|---|---|
| CP-611 | `feat: version task-level federated feature schema` | schema/threat model/checkpoint | `DONE`（`09de8cd`） |
| CP-612 | `feat: add privacy-safe task-level federation features` | 本地摘要、role labels 与 availability masks | `DONE`（`09de8cd`） |
| CP-613 | `test: add federated knowledge ablation contracts` | schema/privacy contract 与矩阵能力审计完成；真实多 seed 结果留 CP-903 | `DONE`（`247c777`） |

### 11.5 退出条件

- 合法不同任务能产生不同 embedding；
- privacy negative tests 拒绝 exact location/route/other-platform fields；
- 多 seed validation 中至少有一个预注册主指标优于 constant/no-FL，且报告不确定性；
- 否则新 feature 保持 experimental。

## 12. Phase 6C：同平台 shadow-resource 顺序决策

### 12.1 阶段目标

降低同一 frame 多 parcel 共享 EV/容量造成的冲突，同时避免 `3^N` 联合动作空间。

### 12.2 目标文件

- Modify: `env/Domain.py`
- Modify: `flta/FLTA.py`
- Modify: `baseline/Greedy.py`
- Modify: `training/Trainer.py`
- Modify: `tests/flta/test_flta_integration.py`
- Modify: `tests/baseline/test_greedy.py`
- Modify: `tests/e2e/test_multi_platform_training.py`
- Modify: `benchmarks/benchmark_environment.py`

### 12.3 具体步骤

1. 记录当前 independent selector 的 conflict rate、proposal invalidation 和吞吐；
2. 定义纯私有 `PlatformDecisionShadowState`，只预留本平台 EV/capacity/route，不修改环境；
3. 按 `(deadline, economic priority, stable parcel_id)` 确定性排序；
4. 前一个动作只更新 policy shadow，后一个 parcel 重新编码合法的本地可用资源；
5. 所有平台仍在同一 world frame 上独立决策，环境 action barrier 不变；
6. 检查输入 mapping/record 遍历顺序不影响最终稳定排序；
7. 比较 independent、shadow sequential、greedy 的冲突率、收益和 decisions/s；
8. 如果吞吐代价超过预注册阈值且收益无改善，保留 independent baseline。

### 12.4 提交点

| Commit ID | 建议消息 | 内容 | 状态 |
|---|---|---|---|
| CP-621 | `feat: add private shadow-resource action selection` | 顺序 selector 与不变量 | `DONE`（`a08837d`） |
| CP-622 | `test: compare parcel conflict selectors` | 不再把 unsafe independent selector 暴露为生产开关；真实收益比较留正式矩阵 | `REJECTED` |

### 12.5 退出条件

- 不创建指数级 action space；
- joint clock/barrier 和平台间同时性不变；
- conflict rate 明显下降，且 validation 收益/吞吐达到预注册门槛。

## 13. Phase 7：环境装配参数化与阶段终端输出

### 13.1 阶段目标

让已验证的 `Environment.step()` 保持不动，把生产准备流程改为可替换的窄接口；统一顶层阶段
报告，不让组件散落 `print()`。

### 13.2 目标文件

- Create: `env/Preparation.py`
- Modify: `env/Environment.py`
- Modify: `env/utils/GraphUtils.py`
- Modify: `env/utils/TaskUtils.py`
- Modify: `config.py`
- Modify: `training/Experiment.py`
- Modify: `training/utils/ProgressUtils.py`
- Modify: `run_experiment.py`
- Create: `tests/env/test_preparation_adapters.py`
- Modify: `tests/test_config.py`
- Modify: `tests/training/test_trainer_and_progress.py`
- Modify: `tests/test_installation_smoke.py`
- Modify: `README.md`

### 13.3 Adapter 步骤

1. 先实现 tiny synthetic 与现有成都路径的同一 contract test；
2. 有两个真实实现后，抽取最窄的：
   - `GraphLoader`；
   - `DatasetAdapter`；
   - `RegionBuilder`；
   - `StationBuilder`；
   - `FleetInitializer`；
3. 使用显式 factory/match，不建立动态 plugin registry；
4. 成都 adapter 保持七列解析、CRS、预计算 Region/Station 和现有 fleet 行为；
5. synthetic adapter 使用 tiny directed graph、可控任务与 fleet，用于 CI；
6. fleet 至少支持 uniform station、weighted hotspot 和 snapshot 三种明确配置；
7. 平台可覆盖车辆数、容量、速度、服务半径和初始分布；
8. 每个声明的 generation method 要么有 contract test，要么从 public schema 移除；
9. adapter 名称、版本、输入 hash、地图 CRS、字段 mapping 和生效参数写入 manifest；
10. 更换 adapter 不得修改 `Environment.step()`。

### 13.4 StageReporter 步骤

统一 stage ID：

```text
config_resolve
graph_load
region_build
station_build
dataset_parse
split_build
platform_partition
fleet_init
runtime_assemble
episode_train
episode_evaluate
federation_round
checkpoint_save
finalize
```

1. `StageReporter` 由 CLI/Experiment 顶层持有；
2. 组件通过 callback/event 返回计数，不直接打印；
3. TTY：阶段 start/done 与单行 tqdm 协调；
4. non-TTY：每个阶段输出独立 `[START]`、`[DONE]`、`[FAIL]` 行；
5. JSONL 使用相同 stage ID、elapsed、counts、fingerprint；
6. fail event 包含 stage、异常类型和已耗时，不吞异常；
7. CLI 默认将 stage stream 写入 stderr，最终 machine-readable JSON 独占 stdout；
8. 禁止每 parcel/route 打印，频率只到 stage/episode/FL round。

### 13.5 测试点

- 成都与 synthetic 通过相同构建/step/clock/ledger contract；
- unknown adapter/generation method fail fast；
- snapshot fleet ID/平台归属/初始路线可复现；
- StringIO 模拟 TTY/non-TTY，检查 start/done/fail 顺序；
- reporter disabled 时无输出；
- CLI 最终 JSON 仍可被机器解析，stage stream 与 final payload 不混淆。

### 13.6 提交点

| Commit ID | 建议消息 | 内容 | 状态 |
|---|---|---|---|
| CP-701 | `feat: add synthetic environment assembly` | 第二实现与 contract tests | `DONE`（`247c777`） |
| CP-702 | `refactor: extract narrow environment preparation adapters` | 成都与 synthetic factory | `DONE`（`247c777`） |
| CP-703 | `feat: configure heterogeneous platform fleets` | uniform/weighted fleet init、平台覆盖与 manifest | `DONE`（`247c777`）；无来源契约的 snapshot mode `REJECTED` |
| CP-704 | `feat: report simulation lifecycle stages` | stderr/JSONL、FL/checkpoint stage | `DONE`（`247c777`） |
| CP-705 | `fix: reject ineffective public configuration fields` | 删除未生效 routing 字段、未知配置 fail-fast | `DONE`（`247c777`） |

### 13.7 退出条件

- 换数据、地图和 fleet 不改环境推进代码；
- 每个公开参数都能证明已生效；
- 构建、训练、评估、FL、checkpoint 每阶段都有终端事件；
- 组件没有新增散落 `print()`。

## 14. Phase 8：以 profile 为依据的性能优化

### 14.1 阶段目标

先减少算法级重复，再批量化神经网络；只有端到端 benchmark 证明收益后才启用 AMP、
pinned memory、CUDA stream 或 compile。

### 14.2 优化顺序

#### P8.1 路由 projection evidence

目标文件：

- `env/utils/RouteUtils.py`
- `env/utils/SettlementUtils.py`
- `tests/env/test_route_feasibility.py`
- `tests/env/test_environment_barriers.py`

步骤：

1. profile planner 内 base/proposed projection 与 service distance 的重复次数；
2. 在同一信任域生成 immutable `RouteProjectionEvidence`；
3. checker 校验 evidence 的 route version、time、stops 和输入 fingerprint；
4. settlement/truth 边界仍对 canonical world 独立精确重算；
5. 对所有 route feasibility 结果做 before/after 等价测试。

Commit：`CP-801 perf: reuse trusted route projection evidence`

#### P8.2 Cross preflight 与 candidate shortlist

目标文件：

- `env/Environment.py`
- `flta/Privacy.py`
- `env/utils/RouteUtils.py`
- `config.py`
- `tests/env/test_environment_barriers.py`
- `tests/flta/test_privacy.py`

步骤：

1. 将全局 cross check 拆为廉价 schema/ownership preflight；
2. 每 lot 仍按最新 world 做 exact revalidation/re-auction；
3. 用不会误删可行解的距离下界筛 EV，再做 insertion；
4. 使 `top_k_ev`、`landmark_count`、`enable_lower_bound_pruning` 真正生效并测试，
   否则删除；
5. candidate receipt 只携带已证明必要的候选 ID，不再默认全 fleet；
6. 记录 shortlist recall、exact checks、revalidation 和 winner fingerprint。

Commit：`CP-802 perf: prune cross candidates with safe lower bounds`

#### P8.3 Batch DDQN inference

目标文件：

- `flta/DDQN.py`
- `flta/FLTA.py`
- `tests/flta/test_ddqn.py`
- `tests/flta/test_flta_integration.py`
- `benchmarks/benchmark_environment.py`

步骤：

1. 增加 `select_actions_batch()`，一次构造同平台同 frame 的 state/mask tensor；
2. 一次 forward/argmax 后批量返回 action，避免逐 parcel `.item()`；
3. CPU 与 CUDA 在 exploration 关闭时动作完全一致；
4. exploration 用明确的 per-item RNG 流，batch 与 serial 语义一致；
5. 记录 tensor construction、H2D、forward、synchronization 和 decisions/s；
6. 小 batch 下 CUDA 比 CPU 慢时自动选择 CPU 需要显式、可记录，不静默切换。

PyTorch 官方性能指南明确把 `.item()`、CPU/GPU copy 等列为会导致同步的操作；因此本项目应
先批量化并减少同步，再讨论 GPU
（[PyTorch Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)）。

Commit：`CP-803 perf: batch private ddqn action selection`

#### P8.4 Replay collate 与 update

目标文件：

- `flta/DDQN.py`
- `tests/flta/test_ddqn.py`
- `benchmarks/benchmark_environment.py`

步骤：

1. profile Python dataclass → tensor 时间；
2. 用批量 collate 或有界 struct-of-arrays，避免每次逐对象重建；
3. 保持 replay sampling RNG、version filter 和 transition schema；
4. 比较 CPU/CUDA update throughput、峰值内存和数值误差；
5. 只有 batch 足够、端到端收益稳定后，单独试 AMP/compile。

Commit：`CP-804 perf: batch replay collation and ddqn updates`

### 14.3 性能验收

每个 `perf:` commit 必须：

- 使用相同 commit 之外的 config、split、seed、机制和机器；
- 至少 5 次 warm run，报告 median/p95；
- 完整语义 fingerprint 相同；
- 全量测试和 privacy/barrier/feasibility/ledger guard 通过；
- medium workload 目标指标有统计稳定改善；
- 若只改善微基准但降低端到端 steps/s，则回滚。

### 14.4 提交点总表

| Commit ID | 建议消息 | 状态 |
|---|---|---|
| CP-801 | `perf: reuse trusted route projection evidence` | `DONE`（`44a267a`） |
| CP-802 | `perf: prune cross candidates with safe lower bounds` | `REJECTED`；缺少不误删可行解的证明，未生效公开参数已由 CP-705 删除 |
| CP-803 | `perf: batch private ddqn action selection` | `DONE`（`2dcd350be72067d0af5d5cd94059c4209028078f`） |
| CP-804 | `perf: batch replay collation and ddqn updates` | `DONE`（`247c777`）；128×64 CPU collate 微基准约 `1.22x` |
| CP-805 | `perf: enable validated cuda training optimizations` | `REJECTED`；本机 `torch.cuda.is_available() == False`，不启用未经验证的 AMP/compile/stream |

## 15. Phase 9：论文实验、统计门与结论更新

### 15.1 预注册实验矩阵

至少包含：

| 维度 | 必须对照 |
|---|---|
| 策略 | random、greedy、origin-only DDQN、candidate DDQN |
| 拍卖 | `paper_baseline`、contribution-aware |
| 隐私/FL | no-FL、constant embedding、clear FL、masked FL |
| Reward | 原始、选定 WAIT 修复 |
| 多 parcel | independent、shadow sequential |
| 数据 | validation、最终 held-out test、至少一个 OOD demand/fleet profile |
| 规模 | tiny、medium、paper/default |

### 15.2 指标

主指标：

- 每平台和总体 `platform_profit_total`；
- local/origin-cross/serving-cross/operational/penalty 分解；
- 完成率、过期率、平均与 p95 服务时延；
- candidate accept/win/complete rate；
- contribution 分桶的 win probability 与 95% CI；
- 平台间收益分布与最差平台收益。

诊断指标：

- origin/candidate action distribution；
- conflict rate、proposal invalidation；
- FL AUC、校准误差、sample count、round/version；
- environment steps/s、decisions/s、updates/s；
- route projection、truth revalidation、cache hit、峰值内存、GPU utilization。

### 15.3 运行协议

1. 所有 config、hypothesis、主指标、停止规则和 seed 列表在 test 前冻结；
2. 行为阶段先做固定 validation 的 3–5 seed pilot；
3. 正式结论优先采用至少 10 个 independent master seeds；算力受限时最少 5 个，但必须
   预先声明限制并用 CI/功效说明精度，若 CI 过宽则追加预先定义的 seed，不挑选“好看”的
   seed；
4. 报告均值、标准差和 bootstrap 95% CI；多场景比较优先报告 robust aggregate；
5. test split 只在机制、reward、feature 和超参数全部冻结后运行；
6. raw artifacts 保存 config/data/code fingerprint，论文表格可追溯到 run IDs；
7. 大体积 raw result 不进 Git，只提交小型 manifest、汇总表和生成脚本。

深度 RL 结果在少量运行下具有明显统计不确定性，不能只比较单个 mean/median；
应报告区间估计和稳健汇总；文献并不保证某个固定 seed 数量对所有问题都足够
（[Agarwal et al., 2021](https://papers.nips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)）。
对随机 seed、实现细节、baseline 和统计显著性的完整报告也是可复现 RL 实验的基本要求
（[Henderson et al., 2018](https://doi.org/10.1609/aaai.v32i1.11694)）。

### 15.4 论文结论升级条件

只有同时满足以下条件，才能把某个修改写成论文主结论：

- 对应 contract/unit/integration/privacy tests 全部通过；
- held-out 多 seed 方向稳定；
- 95% CI 和 effect size 已报告；
- baseline、消融和失败案例齐全；
- 没有使用 test 调参；
- 机制性质只声明本项目实际验证的范围，不继承不适用的论文证明。

### 15.5 提交点

| Commit ID | 建议消息 | 内容 | 状态 |
|---|---|---|---|
| CP-901 | `feat: add reproducible paper experiment matrix` | runner、run IDs、validation/final-test barrier | `DONE`（`247c777`） |
| CP-902 | `test: enforce experiment artifact completeness` | split/config/code/metric schema gate | `DONE`（`247c777`） |
| CP-903 | `docs: report validated multi-seed experiment results` | 需要真实成都多 seed 长运行 | `BLOCKED`；不以 synthetic/smoke 伪造 |
| CP-904 | `docs: align paper claims with held-out evidence` | 仅在 CP-903 门禁通过后 | `BLOCKED` |

## 16. 分阶段测试矩阵

| 测试层 | 关键测试 | 负责阶段 |
|---|---|---|
| Pure unit | profit identity、score 单调、DDQN target、reward micro-MDP | P0、P4、P5、P6A |
| Contract | adapter、feature schema、artifact schema、mechanism version | P0、P2、P6B、P7 |
| Environment integration | action barrier、atomic rollback、one clock advance | 全部行为阶段 |
| Ledger integration | origin/serving receipt、幂等累计、checkpoint | P1、P3、P5 |
| Privacy negative | exact location/route/EV/other-platform 字段拒绝 | P4、P5、P6B |
| Reproducibility | split、fleet、RNG、resume、eval isolation | P2、P3、P5 |
| Statistical | DP win curve、多 seed CI、FL/reward 消融 | P4、P6、P9 |
| Performance | tiny/medium/paper、CPU/CUDA、memory/call counts | P0、P8、P9 |
| Documentation | README 状态、配置字段、artifact 示例 | 每个完成阶段 |

任何 statistical test 不应使用独立随机抽样的脆弱单次阈值作为普通 CI 单元测试。
单元层优先 common-random-number/paired deterministic property；正式 Monte Carlo 输出
置信区间并作为实验 artifact。

## 17. 修改点台账

实施时在此表追加实际文件、测试和 SHA；不得覆盖历史记录。

| 修改 ID | 计划修改 | 主要文件 | 计划测试 | 计划提交 | 状态 | 实际 SHA/备注 |
|---|---|---|---|---|---|---|
| CHG-001 | 完整收益与 candidate 信用归因 | `utility.py`, `Trainer.py`, `Experiment.py`, `DDQN.py` | utility/trainer/e2e | CP-101、CP-501~503 | `DONE` | CP-101 完成收益报告；`09de8cd` 完成 candidate terminal transition 与 serving utility 本地归因 |
| CHG-002 | 累计贡献与正向 winner priority | `Auction.py`, `utility.py`, `Privacy.py` | auction/statistical | CP-301~302、CP-401~403 | `DONE` | `a08837d` 补齐 artifact 指标和 paired-DP/Wilson 分析；10k draws 单调 |
| CHG-003 | held-out split 与独立 fleet | `TaskUtils.py`, `Experiment.py` | task partition/e2e | CP-202~203、CP-901 | `DONE` | `247c777` 增加 test split unlock 和同 output/method one-shot barrier |
| CHG-004 | preparation adapters | `Preparation.py`, `Environment.py` | adapter/install smoke | CP-701~703 | `DONE` | `247c777` 成都/synthetic factory、异构 uniform/weighted fleet |
| CHG-005 | task-level FL | `FLTA.py`, `FederatedLearning.py` | FL/privacy/ablation | CP-611~613 | `DONE` | schema v2、role/mask、本地摘要和矩阵能力审计完成；经验主张留 CP-903 |
| CHG-006 | WAIT/reward scale | `utility.py`, `Trainer.py`, `DDQN.py` | reward micro-MDP | CP-601~603 | `DONE` | `c1a4149` 修复 WAIT；`a08837d` replay 统一归一化 |
| CHG-007 | shadow resource decisions | `Greedy.py`, `Environment.py` | shadow route/version | CP-621~622 | `DONE` | `a08837d` 顺序 shadow state；不保留 unsafe independent 生产开关 |
| CHG-008 | secure/research RNG | `config.py`, `Privacy.py`, `Experiment.py` | reproduce/checkpoint | CP-204 | `DONE` | `02bf27d91326…`；secure runtime 使用 OS entropy，research 模式按 domain/platform 可复现且 artifact 不含 secret |
| CHG-009 | StageReporter | `ProgressUtils.py`, `Experiment.py`, `Trainer.py` | terminal/JSONL/synthetic flow | CP-704 | `DONE` | `247c777` 覆盖 build/train/eval/FL/checkpoint/finalize，stdout 保持单一 JSON |
| CHG-010 | projection/preflight/shortlist | `RouteUtils.py`, `Environment.py` | feasibility/equivalence | CP-801~802 | `DONE` | route evidence 已复用；额外 lower-bound pruning 因无安全证明 `REJECTED` |
| CHG-011 | batch inference/replay/GPU | `DDQN.py`, `CandidateDDQN.py` | DDQN/candidate/e2e + microbench | CP-803~805 | `DONE` | batch inference + replay collate；collate 约 1.22x；CUDA 不可用故 CP-805 `REJECTED` |
| CHG-012 | workload 与论文实验 | `benchmark_environment.py`, `experiments/run_paper_matrix.py` | artifact/synthetic flow | CP-003、CP-901~904 | `IN_PROGRESS` | runner/gate 已完成；真实多 seed 结果与论文更新 `BLOCKED` 于 CP-903/904 |
| CHG-013 | 无效 routing 参数 | `config.py` | strict config | CP-705、CP-802 | `DONE` | schema 16 删除三个未生效字段 |

## 18. Commit 台账

### 18.1 本次文档工作

| Commit ID | 内容 | 当前工作区状态 | 实际 SHA |
|---|---|---|---|
| CP-DOC-001 | 新增 `docs/0729_review.md` | `DONE` | `cfdd1595ea3ddba9c0067e14e51657ee7422a33c` |
| CP-DOC-002 | 新增本计划并更新 README | `DONE` | `cfdd1595ea3ddba9c0067e14e51657ee7422a33c` |

两份文档和 README 使用一个独立 green 文档提交：

```text
docs: add 0729 review and remediation plan
```

### 18.2 阶段实施记录

| Commit ID | Date | Files | Tests | 状态 | 实际 SHA/备注 |
|---|---|---|---|---|---|
| CP-001 | 2026-07-29 | `env/Domain.py`, `utility.py`, `tests/test_utility.py`, `docs/experiment_contracts.md`, `docs/0729_update.md` | 30 targeted / 401 full passed；Ruff、`git diff --check` passed | `DONE` | `ebf9c99fa0319e9b61b4645668dc7d7548e21540` |
| CP-002 | 2026-07-29 | `artifact_schema.py`, experiment/trainer/DDQN/partition schema 边界及对应测试、`docs/0729_update.md` | 86 targeted / 420 full passed；Ruff、`git diff --check` passed | `DONE` | `28b4662b4a6af72b0f9d4e19e7dcdadbcc9fbbbb` |
| CP-003 | 2026-07-29 | `benchmarks/benchmark_environment.py`, `tests/test_performance_protection.py`, `README.md`, `docs/0729_update.md` | 14 targeted / 430 full passed；tiny/medium 各 5 次；Ruff、`git diff --check` passed；Phase 0 交叉审查 PASS | `DONE` | `f342ea631a24bb841e87ec22171aae8be96644c4`；干净报告为 `/tmp/flta-0729-phase0/tiny-clean-report.json` 与 `medium-clean-report.json`，均 `dirty=false`；tiny 结构指纹 `9d127395…`、90 steps/1 FL；medium `44a2d690…`、200 steps/2 FL；raw artifact 不提交 |
| CP-101 | 2026-07-29 | `utility.py`, `artifact_schema.py`, `MetricUtils.py`, `Trainer.py`, `Experiment.py`, `ProgressUtils.py` 及对应 utility/metric/trainer/e2e/schema 测试 | 87 targeted / 435 full passed；Ruff、`git diff --check` passed；规格 PASS、质量 APPROVED；tiny-v1 对 Phase 0 baseline 比较通过 | `DONE` | `904caecc66c6aac6e21d4d1187a78ac468455c55`；serving-only A/B 仅改变 P2 profit，不改变 action reward/replay/action input/update/audit；tiny 结构指纹保持 `9d127395…` |
| CP-102 | 2026-07-29 | `README.md`, `docs/experiment_contracts.md`, `docs/0729_update.md` | 文档字段与稳定 TensorBoard/JSON schema 对照；`git diff --check` passed | `DONE` | `aa5304412a9126bf8fef25ce7c7d4c0ebd201b8d`；完整 profit、origin action reward 与未来 candidate reward 的边界已明确 |
| CP-201 | 2026-07-29 | `config.py`, `run_experiment.py`, experiment/trainer manifest、artifact schema、README 及对应 config/CLI/trainer/e2e 测试 | 159 targeted / 482 full passed；Ruff、compileall、`git diff --check` passed；规格复审 PASS、质量 APPROVED | `DONE` | `2b942082162696e522e4608d30ab26671e19a6ad`；strict schema-8 JSON、raw source SHA-256、显式 override 审计和 programmatic/external inert-field fail-fast |
| CP-202 | 2026-07-29 | held-out source pools、独立 partition/fleet/prepared env、data-splits/partition manifests、README 与 benchmark 数据指纹 | config/task partition/artifact/trainer/e2e：182 passed（1 个既有 protobuf deprecation warning）；Ruff、`git diff --check` passed | `DONE` | `782ca8b80b8c464b71f060bf30234117ab59804b`；CP-203 detached validation 另行完成 |
| CP-203/204 | 2026-07-29 | detached validation runtime、validation split 执行、secure/research runtime randomness、schema/README | 116 config/random/schema tests + 3 detached-validation e2e passed；Ruff、`git diff --check` passed | `DONE` | `02bf27d9132611be4ad5a1723c6bb1c5223f3678`；final-test one-shot 留在 CP-901 |
| CP-301/401/402 | 2026-07-29 | campaign contribution ledger/checkpoint、versioned auction、payment boundaries、README | 240 combined targeted + 2 manifest schema tests passed；Ruff、`git diff --check` passed | `DONE` | `b4815f513be561370d0c389e1e53a5e8a5cac8bb`；默认 paper baseline 不变，新机制显式 experimental |
| CP-501 | 2026-07-29 | candidate BID/SKIP domain、privacy-safe batch barrier、immutable evidence | 16 privacy targeted passed；Ruff、`git diff --check` passed | `DONE` | `8fbc8cd88c7646a47cecf7f8a48ad85112ec9521` |
| CP-803 | 2026-07-29 | origin DDQN same-platform batch inference 与 serial RNG equivalence | 23 DDQN targeted passed；Ruff、`git diff --check` passed | `DONE` | `2dcd350be72067d0af5d5cd94059c4209028078f` |
| CP-601/602 | 2026-07-30 | WAIT shaping、reward config/schema、tiny discounted MDP | 152 targeted passed | `DONE` | `c1a414905705c2b97fc83d2d76e62856c0f25fa6`；WAIT shaping 不进入经营 profit ledger |
| CP-502/503/611/612 | 2026-07-30 | candidate DDQN/replay/checkpoint、serving reward 归因、task-level FL schema v2 与 threat model | 9 feature/candidate tests、1 contribution-aware e2e、113 config/schema tests；Ruff、compile、`git diff --check` passed | `DONE` | `09de8cd`；完整 FL ablation 留待 CP-613/Phase 9 |
| CP-302/403/603/621 | 2026-07-30 | cooperation artifact、paired-DP 分析、replay reward normalization、greedy shadow route state | 3 focused tests；10k paired draws 单调；Ruff、`git diff --check` passed | `DONE` | `a08837d554af395d0810d6bc97905d27a517f174` |
| CP-701~705/804/901/902 | 2026-07-30 | 成都/synthetic adapter、异构 fleet、StageReporter、schema 16、replay collate、final-test barrier、paper matrix、README | 198 core tests passed；synthetic train/eval/test 实跑；Ruff、`git diff --check` passed；collate microbench `1.22x` | `DONE` | `247c7773df70ebd2d77cc3e31b4869463487fedf`；CP-802/805 `REJECTED`，CP-903/904 `BLOCKED` |

### 18.3 实施 commit 记录规则

每次实施后填写：

| 字段 | 必填内容 |
|---|---|
| Commit ID | 本计划中的 `CP-*` |
| SHA | 完整或至少 12 位 SHA |
| Date | `YYYY-MM-DD` |
| Files | 实际修改文件，不照抄计划 |
| Tests | 命令、passed/failed、耗时 |
| Artifacts | manifest/benchmark/run ID |
| Decision | 对应 `DEC-*` 的最终状态 |
| Rollback | 单 commit revert 或 config version |

禁止：

- 一个 commit 同时改 profit schema、winner、candidate action 和 FL schema；
- 把 checkpoint schema bump 混进无关性能优化；
- 在性能 commit 中顺便改变默认机制；
- 在结果未通过 held-out 门禁前把 README 状态写成“已完成”。

## 19. 阶段完成记录模板

实施者完成一个 commit point 后复制以下模板到本节末尾：

```markdown
### YYYY-MM-DD — CP-XXX

- Status: DONE / BLOCKED / REJECTED
- Commit: <sha>
- Change IDs: CHG-...
- Decision IDs: DEC-...
- Files:
  - ...
- Tests:
  - `<command>` → `<result>`
- Artifacts:
  - `<path or run id>`
- Observed effect:
  - ...
- Remaining risk:
  - ...
- Rollback:
  - ...
```

业务实现与验证记录见 18.2 的实际 commit 台账；未完成项保留 `PLANNED/IN_PROGRESS`，不作为已验证论文结论。

## 20. 证据快速核验

### 20.1 研究问题

> 哪些外部研究或官方工程证据足以支持本计划对 DDQN、reward shaping、联邦学习、
> scoring auction、RL 统计评估和 GPU 批量化的实施顺序，同时不把外部结论误当成本项目
> 已验证结果？

### 20.2 核验结论

1. Double DQN 的关键不是名称，而是 online network 选择 next action、target network
   评估该 action；candidate head 必须保持同一 target contract
   （[van Hasselt et al., 2016](https://doi.org/10.1609/aaai.v30i1.10295)）。
2. 任意等待奖励或 shaping 可能改变最优策略；若目标是保留原经营目标，potential-based
   形式才有一般的 policy-invariance 保证。因此计划把 shaping 与真实 profit 分账，并要求
   tiny MDP 先验证
   （[Ng et al., 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)）。
3. 联邦学习的基本边界是本地数据留在 client、上传模型更新；这支持继续联邦 cross-value
   knowledge，而不是集中其他平台实时状态。只有当实现确实执行同一轮模型初始化、本地更新
   和按样本量聚合时才称为 FedAvg；否则应准确命名为“跨平台知识聚合”
   （[McMahan et al., 2017](https://proceedings.mlr.press/v54/mcmahan17a.html)）。
4. Scoring auction 可以联合价格和质量，但 scoring rule、equilibrium 和 payment
   性质相互关联；所以新 contribution score 必须版本化并重新验证 payment/IR，不能只改符号
   （[Asker & Cantillon, 2008](https://doi.org/10.1111/j.1756-2171.2008.00004.x)）。
5. 深度 RL 的高方差使单次或少量 seed 的 point estimate 不可靠；计划要求多 seed、
   区间估计、预注册和 held-out test
   （[Henderson et al., 2018](https://doi.org/10.1609/aaai.v32i1.11694)；
   [Agarwal et al., 2021](https://papers.nips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)）。
6. PyTorch 官方同时指出可复现性受 release/platform/device 限制，并建议避免 `.item()` 等
   CPU/GPU 同步；这支持“记录软件/设备边界、先批量化、再决定 CUDA 优化”的路线
   （[Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)；
   [Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)）。

上述证据只支持方法选择与测试要求，不证明本项目修改后一定提高收益、胜率或吞吐；这些结论
仍需 P4、P6、P8、P9 的本地实验。

### 20.3 搜索方法、纳入标准与局限

- 搜索日期：2026-07-29；
- 模式：deep-research `quick`；
- 来源：AAAI、PMLR、NeurIPS proceedings、期刊 DOI 页面、PyTorch 官方文档和作者/机构
  原始 PDF；
- 纳入：直接支持本计划决策的原始论文或官方文档；
- 排除：博客、二手教程、无法核验作者/venue/DOI 的来源；
- 局限：这不是系统综述；scoring auction 文献不直接覆盖本项目的 DP、动态 EV 资源和累计
  reputation 组合；PyTorch 性能建议也不能替代本机端到端 benchmark；
- AI disclosure：本节使用 AI 辅助检索与归纳；所有列出的来源均通过正式论文页、DOI 或
  官方文档页面核验。

## 21. 最终完成定义

整个计划只有在以下条件全部满足时才能标为 `DONE`：

1. CHG-001~013 全部 `DONE` 或有实验支持的 `REJECTED` 理由；
2. DEC-001~014 全部从 `OPEN/PLANNED` 转为 `DONE/REJECTED`；
3. 全量测试、静态检查、privacy/barrier/feasibility/ledger guard 通过；
4. 成都与 synthetic 两个 adapter 通过同一 contract；
5. train/validation/test 无泄漏，secure/research 模式边界清楚；
6. 完整 local profit 包含 origin 和 serving，candidate serving reward 可控可追溯；
7. contribution-aware 机制在 deterministic 和 DP 实验中满足正向、有界、非垄断目标；
8. FL/reward/shadow selector 各自有单因素、多 seed、held-out 消融；
9. medium/paper workload 的优化有端到端吞吐证据，GPU 结论基于批量路径；
10. README、配置说明、artifact schema 和论文结论与最终实现一致；
11. Commit 台账含实际 SHA、测试、artifact 和回滚信息；
12. 最终 test 只在冻结方案上执行，论文只报告可追溯结果与已知局限。

当前结论：代码修正阶段已完成；第 8、9、12 项要求真实多 seed
validation/test 统计，因此 CP-903/904 保持 `BLOCKED`，整个“论文结论阶段”不能误标
为 `DONE`。解锁方式是运行 README 中的 `experiments.run_paper_matrix` 正式命令，
保留 `matrix-summary.json` 与各 run manifest，再据此更新论文结论。
