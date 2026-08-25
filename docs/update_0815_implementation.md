# update_0815 实施记录

## 计划与请求边界

`C:/Users/songxh/Desktop/update_0815.md` 是本轮技术计划，提供实施阶段、语义 contract、测试和提交建议；用户请求是按该计划修改当前项目、完成验证并提交。计划中的“建议参数”和“建议 commit message”作为已确认的实施选择执行，未把计划外的 QMIX、batch joint-value 网络或资源协调器加入本轮。

## Phase 0 基线

- 本地 HEAD：`d0728f8986de55f85c96b9d742f1d258de85f231`。
- 计划文档记录的审查基线为 `75e4009771dcd60e2ec6c263edc6e0b23dc8ac4b`，两者不一致；本记录以本地 HEAD 为准。
- 默认 Python 导入 PyTorch 时 abort；项目可用的 `flta-win` 环境通过基线测试。
- 基线测试：`tests/item_credit/test_economic_attribution.py`、`test_replay_contract.py`、`test_settlement_attribution.py`、`test_state_contract.py`，共 16 项通过。
- 基线已确认旧语义：serving-side profit 进入 tail residual；WAIT successor 由 ordered batch/tail 推断。

## 已实施语义

- replay transition 删除 `raw_tail_residual_amount`，改为 item-owned successor metadata、successor parcel identity 和 bootstrap steps。
- serving/drop-off non-action platform profit 保留在 ledger/PnL，独立于 own-action replay credit；未分类经济 residual fail-fast。
- `FLTAPlatformPolicy.encode_states()` 在每个 frame context 建成后正式用于 pending WAIT resolution；WAIT successor 为 same-parcel state，重复 WAIT 可形成 continuation chain，消失/终局 WAIT 以 terminal transition 收束。
- WAIT optimistic prior 默认启用，按 15,000 个 nonempty batches 从 1 衰减到 0；只影响训练 greedy behavior score，使用 normalized-return units，evaluation 和 TD target 不使用。
- rolling LOCAL reference 使用平台自身 LOCAL direct attribution 的 EWMA，并写入 DDQN checkpoint；schema/lineage 已升级以拒绝旧语义 checkpoint。

## 验证记录

已通过：

```text
conda run -n flta-win python -m pytest \
  tests/item_credit/test_wait_transition.py \
  tests/item_credit/test_economic_attribution.py \
  tests/item_credit/test_replay_contract.py \
  tests/item_credit/test_settlement_attribution.py \
  tests/item_credit/test_state_contract.py
```

共 21 项通过。覆盖 serving credit isolation、same-parcel WAIT、repeated WAIT、terminal WAIT、action mask/RNG/clock/environment 不变、prior decay/checkpoint restore 与 prior 不改变 raw network output。
