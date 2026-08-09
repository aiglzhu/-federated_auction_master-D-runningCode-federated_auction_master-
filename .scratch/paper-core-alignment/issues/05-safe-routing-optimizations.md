# 路线计算等价优化

Status: ready-for-human

消除重复跨平台验真，增加精确可行性短路、版本绑定插入证据缓存、base-route memo 和安全下界剪枝；近似 Top-K 默认关闭。

## Comments

- 已实现精确插入复用、并发最短路径 miss 合并和安全预筛选；近似上限默认关闭。
