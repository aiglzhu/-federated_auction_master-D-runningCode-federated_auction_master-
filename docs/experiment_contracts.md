# 实验契约

本文件冻结 2026-07-29 改造期间必须保持的收益与实验边界。除非先更新机制
版本、迁移说明和对应测试，否则后续提交不得静默改变这些定义。

## 1. 完整平台收益

一个 `PlatformLedgerDelta` 的完整平台收益恒等式为：

```text
platform_profit =
    local_utility_amount
  + origin_cross_utility_amount
  + serving_cross_utility_amount
  + dropoff_operational_utility_amount
  + expiry_penalty_amount
  + conflict_penalty_amount
  + terminal_unserved_penalty_amount
```

`platform_profit_breakdown()` 是七个分量到
`PlatformProfitBreakdown` 的唯一转换入口，`platform_profit_total()` 是 breakdown
的唯一求和入口，`platform_ledger_total()` 通过这两个函数计算单个 ledger delta。
跨 step/episode 合并只使用 `add_platform_profit_breakdowns()`，不复制分量公式。
`PlatformProfitBreakdown.to_dict()` 的字段名和顺序与上述 schema 一致，并且只返回可
JSON 序列化的普通 `dict`。

## 2. Profit 与 action-attributable reward

完整 `platform_profit` 用于平台经营收益核算和实验报告。当前
`decision_attributable_ledger_total()` 只归因于 origin pickup action，包括：

- local 和 origin-cross utility；
- expiry、conflict 和 terminal-unserved penalty。

它不包含 serving-cross 或 drop-off utility，因为当前 origin pickup action
不能因果控制这些分量。因此 action-attributable reward 不是完整平台收益，
不得用前者替代平台收益报告。奖励归一化和未来的 shaping 也只属于学习信号，
不得回写 profit ledger。

若未来增加 candidate-side action，必须为其建立独立、可追溯的信用归因，
并验证所有 action attribution 与完整 profit 的关系；不得把 serving 收益
无差别广播给无关 origin transition。

当前 `profit_report_schema_version=1` 在 episode、training run、实验 summary、
JSONL、TensorBoard 和 manifest 中分别输出：

- `platform_profit_totals`：完整经营收益；
- `platform_profit_breakdowns`：逐平台七分量；
- `action_reward_totals`：当前可归因 origin 动作训练信号。

`platform_reward_totals` 仅为 `action_reward_totals` 的弃用兼容别名，JSON artifact
必须同时写出 `deprecated_aliases` 映射。它不得被用于命名完整 local profit 图表。

## 3. 数据 split 与目标泄漏

train、validation 和 test 必须按稳定 ID 在任何拟合、历史统计或状态构造之前
划分。以下信息不得从 validation/test 回流到训练：

- parcel outcome、reward、serving result 或未来 lifecycle event；
- 基于 held-out 数据拟合的归一化量、质量统计、FL embedding 或策略参数；
- test 阶段产生的 replay、梯度或在线参数更新。

状态和联邦知识只能包含决策时刻因果可用的信息。每次实验必须记录 split
fingerprint、配置 fingerprint、seed/domain audit 和模型版本。当前代码尚未
完成 held-out split 的部分属于后续实施项，不能因本契约而宣称已经解决。

## 4. Secure 与 research/reproducible 模式

两种模式必须显式标记且不可混用：

- **Secure 模式**：DP RNG 和 secure aggregation 的秘密来自运行时安全熵；
  原始 key 不序列化、不写入配置、checkpoint、manifest 或日志。同一公开
  config/seed 不保证逐位复现依赖秘密随机性的结果。
- **Research/reproducible 模式**：只有显式启用时才可注入确定性测试/研究
  provider，以获得可重复的受控实验。artifact 必须记录该模式，但仍不得记录
  原始秘密；该模式不具备生产安全声明。

加载 checkpoint 或比较实验时必须核验模式。任何自动从 secure 降级为
research 的行为都属于错误。本阶段只冻结边界，不新增模式开关。

## 5. Waiting cost 与 shaping

当前七字段 schema 不含 waiting cost。只有当 waiting cost 被定义为真实、可审计
且不会重复记账的经营成本时，才可以通过显式 schema/机制版本升级加入未来
profit。用于改善学习的时间惩罚、potential shaping 或其他辅助奖励始终单独
记录，永不进入 platform profit。
