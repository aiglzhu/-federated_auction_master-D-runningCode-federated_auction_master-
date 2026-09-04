# 平台并行、文档与基准

Type: task
Status: resolved
Blocked by: 02

按 canonical 顺序并行平台私有规划，更新 ADR/README，运行聚焦测试和短 benchmark，并提交各阶段结果。

## Comments

- Baseline platform policy planning landed in `bfacc2e`; FLTA already used the
  same CPU-worker-bounded platform barrier.
- Environment local matcher planning joined the same canonical barrier in
  `1d9bac8`.
- Routing profile, exact audit, dataset invariants and the accuracy tradeoff
  are recorded in `2026fab`, `d1f1f51` and ADR-0011.

## Answer

Private Platform policy and Environment local matcher work now run concurrently
up to `training.cpu_workers`, then rejoin in canonical Platform order before
shared settlement and clock advancement.  A synthetic 800-EV structural benchmark
reduced exact EV evaluations and pickup-source batch queries from 800 to 64;
its observed median was 0.009178 s in exact mode and 0.001940 s in balanced
mode.  These timings describe only that synthetic planning workload, not
formal BPT.
