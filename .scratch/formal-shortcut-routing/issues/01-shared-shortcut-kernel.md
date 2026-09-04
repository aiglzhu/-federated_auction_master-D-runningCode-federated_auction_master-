# 共享 Shortcut 候选内核

Type: task
Status: resolved

在环境路线模块中实现稳定的私有 EV 候选粗筛、K=64/128 策略和计数；配置正式默认并增加聚焦测试。

## Comments

- Implemented in `a234987`, with correctness and provenance follow-ups through `da51ba2`.
- Spec and code-quality reviews passed after focused route/config/formal-worker tests.

## Answer

The shared selector now provides exact and `balanced-shortcut-v1` modes,
formal K=64/rescue=128 defaults, serving-range KD-tree lookup, active-leg
geometry, route-prefix capacity screening, stable ranking and profiler counts.
