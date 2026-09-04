# 精确距离复用与正式路径接线

Type: task
Status: resolved
Blocked by: 01

让所有规划调用者使用共享候选内核；无向图中复用以 pickup 为源的距离树，保留精确提交验证。

## Comments

- Shared planning wiring landed in `9044d51`, with semantic fixes through
  `eeb4173`.
- Undirected pickup-source distance reuse landed in `8cf38fe`.
- Final review closed repeated FLTA rescue and settlement stale-replan gaps in
  `ebc8bb2`.

## Answer

Every formal local and cross-platform feasibility path now enters the shared
EV shortlist before exact insertion planning.  Chengdu and Shanghai reuse one
exact pickup-source shortest-path tree for parcel-adjacent route segments;
directed graphs retain their original directional queries.  Final options keep
full exact route evidence and route-version validation.
