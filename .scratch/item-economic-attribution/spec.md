# Item-level economic attribution

Status: complete

## Goal

在不改变 FLTA 当前 parcel 顺序、shadow route 更新、物理 batch epsilon 时钟和平台净利润目标的前提下：

1. 为 origin DDQN 增加私有本地边际净收益特征；
2. 将 batch-shared target 改为有序 item target；
3. 将无 item provenance 的平台收益作为 batch tail residual 恰好一次计入；
4. 保持完整经济利润逐 episode 严格守恒。

## Frozen decisions

- 状态为 `6 local + 1 federated z`，新增本地特征追加在原五维之后。
- `local_margin = clip((fare - travel_cost(best_cached_insertion)) / fare_scale, -1, 1)`；LOCAL 不可行时为 `0`，mask 才表示可行性。
- 特征仅读取 sequential shadow 已缓存的 insertion options，读取过程新增 planner/shortest-path 调用数必须为零。
- 物理 batch 继续作为 replay envelope；每个 item 有独立 reward、successor 和 episode terminal。
- LOCAL 与 origin CROSS 是直接 item reward；serving CROSS、drop-off 和其他无 item provenance 收益进入 tail residual。
- 非尾 item successor 是下一实际 item state；尾 item bridge 到下一非空物理 batch，或在 episode terminal 关闭。
- 不保留旧 shared-return 配置开关；旧 checkpoint 必须显式拒绝。
- 只恢复本功能所需的最小受跟踪测试，不恢复旧完整测试套件。

## Delivery units

每个单元必须先通过定向测试或文档校验，再独立提交：

1. 领域词汇、ADR 与本 spec；
2. 最小受跟踪测试入口；
3. 私有本地边际净收益特征和 schema 迁移；
4. item-level replay/target；
5. environment provenance、Trainer tail residual 和经济守恒集成；
6. 定向回归、性能保护与最终一致性审查。

## Acceptance

- 同一输入与行为锁下，修改前后 parcel 决策顺序不变。
- 读取新增特征不增加 insertion enumeration、planner 或 shortest-path 调用。
- 每个 item 使用自身 reward 与 sequential successor，不再复制 batch target。
- `item rewards + tail residual + predecision == EconomicProfitDelta.total`。
- serving 收益只进 tail residual，不伪装为 origin item 的直接收益。
- 私有路线、距离、成本或边际收益不进入公共/拍卖/联邦接口。
- 旧 checkpoint 因新状态/replay schema fail-fast。

## Verification (2026-08-14)

- `tests/item_credit`：13 passed，覆盖 7 维私有网络输入、逐 item target、延迟
  RELEASE 回填、账本守恒、checkpoint schema 7 和联邦四维授权边界。
- 本地边际特征与 settlement attribution 均有 planner/shortest-path fail-fast 测试；
  特征读取前后路网 cache 不变。
- Synthetic FLTA 完成 2 episodes 训练、schema 7 checkpoint 保存/恢复及 validation
  eval；最终两平台 `economic_reconciliation_errors` 均为 `0.0`。
- 定向 Ruff、`py_compile` 与 `git diff --check` 通过。
