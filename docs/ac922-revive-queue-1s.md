
## 生产闭环确认（12-27 夜）

- **F1/F3 已随谱系上产**：`rolling`/`schedule` 签名 3 处在 dd0eb96 生产树的
  `src/engine/lm/conv_tier.rs`，e97341a7 是 49f985b 的祖先。bin-1227i 即含修复。
- **首窗实测**（21:08-21:40 自然流量）：暖路 `hydrate_ms` max=80ms、sum=80ms —
  暖请求不再交 1.01s 复活税（旧口径 hydrate≈1013ms 是 revive 定时器税，已由
  e97341a7 的滚动表+scope-thread 重叠消除）。冷窗 hydrate 分布由
  bytecurve-watch-v3 的 hyd_sum/hyd_max 小时样本继续积累（4h+ 后出曲线）。
- **票 B 状态：已闭环**（修复在上产谱系、暖路税实测归零）。剩余观察项并入 v3 采样线。
