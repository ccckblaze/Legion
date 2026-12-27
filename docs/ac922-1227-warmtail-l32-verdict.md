# 1227 暖尾归因、R1 判负与 l32 生产采纳（2026-12-27 夜间授权窗）

关联：ac922-1227-prod-curve.md（切换与深窗曲线）、ac922-revive-queue-1s.md（F1/F3）、
ac922-t1-warm-tax-decomposition.md（旧 4.2s 税口径）。

## 一、R1（LEGION_DEBUG_TAILS_AT_ADMIT=0）判负

- dev GPU3/4 双臂暖尾全等：pass2 墙钟 0.38s（臂1）vs 0.39s（臂2），差异在噪声内。
- 7.8s 级 `refilled at a step's start` 只出现在 PCIe 外置扩展板（无 C2C，host 读放大）；
  生产 NVLink 岛全程 0 次。该 debug 路径非生产暖尾把手。
- 处置：不上生产，不留 env 开关。票关闭。

## 二、暖尾税重新归因（1227 生产自然流量）

1227 起 prefill p50 已降至 0.20-0.25s——旧口径"每轮 4.2s 暖路税"（12-24/12-26 归因文档）
在 1227 上消失，归因修正为三项残留：

1. **revive 后 miss 尾重算**：cached≥95% 但 miss>500 token 的群，prefill 9.2-9.3s（两 boot 同形）。
   受控孤立实测 3.2-4.0s（hot 4.1 / idle330 后 4.0 / 3.9，无空闲附加税）。
2. **并发互挤**：自然流量下 9-10s = 3.2s 重算 × 与并发 decode 互挤的放大。
   该群 tg 同步塌到 5.4-5.9（两 boot 一致）——重算行与解码行抢步。
3. **F1/F3 复活税修复已在生产树**（57650c16 有案：滚动表+字面展开、sidecar 缓存），
   hydrate queue p50 1013ms 判据在 1227 boot 上以 queue p50 0.01-0.15s 体现。

即：**剩余暖尾不是复活定时器，也不是盘，是重算与解码的步序争用**——层 2 轮转窗的目标群。

## 三、l32（--long-batch-tokens 16384→32768）生产 A/B 与采纳

- 受控探针：hot-tail 4.1→3.3s、revive 4.0/3.9→3.2/3.2s（−19~22%）；
  深窗 n2 74.8/77.1、n4 112.8/112.0、n8 131.6（与 1227 基线持平，无回退）。
- 切换后 boot（pid 3481886，legion-6-20261227-041025-l32.log）至今：
  0 panic、0 revive_abort；decode roofline 98-100%（旧态步率约束下 26% 等待）。
- 自然流量对照（注意两 boot 并发密度不同，16384 期 18.2 条/30s vs l32 期 23.1）：

| 口径 | 16384 boot | l32 boot |
| --- | --- | --- |
| warm(≥95%) tg p50 | 25.3 | 19.8（密度高 27%，非回归证据） |
| warm tg p90 | 59.5 | 43.1 |
| warm-miss>500 prefill p50 | 9.22 | 9.31（同形，未动） |
| queue p90 | 1.69s | 0.94s |

- 判读：p90 收敛与 queue 改善方向正确；p50 差异被并发密度污染，以受控探针为准。
  **已采纳为 canonical**（/tmp/argv-prod.nul，切换前备份 argv-prod.nul.bak-16384）。
- fb5 时代"l32 待生产 A/B"挂账至此闭环。E3（8192 收窄）判负维持。

## 四、次日（09:00 后自然流量）复盘判据

- 暖 deep tg p50 ≥20→22+（对齐并发密度归一后的曲线档）。
- warm-miss>500 群 prefill 是否从 9.3s 收敛（该群 = 层 2 把手的直接计量对象）。
- queue p90 <1s 维持；零 panic / revive_aborts=0。

数据源：legion-6-20261227-021913-restored.log、legion-6-20261227-041025-l32.log、
logs/d2w-1227-*.log、R1 双臂 dev 记录。

## 五、1227i boot（21:08 切产，面板 revive/preempt 字段首发）暖尾观察

- 生产已运行 bin-1227i @ dd0eb96c：request-done 行确认带 `hydrate_ms/preempt_ms`
  （上游 c53984a5 原版只计时不发射，前端 revive/preempt 段永远空白；本次修复闭环）。
- 30 分钟自然流量（48 reqs，14 暖）：queue p50=11ms 健康；**TG 呈双峰**——
  并发=1 的行 tg p50≈8.6-10.2，并发≥2 的批量行 tg 46.9-56.7（batch 摊薄每流计数的
  已知口径，聚合更高）。暖墙钟 wall p50=11.6s / p90=75.5s；hyd_sum=80ms（暖路几乎
  不吃 revive 税，revive 税集中在冷窗入场）；pre_sum=0（本窗无抢占）。
- `--paged-piece-shadow` 的 stage-graph capture refused（CUDA 901→err 2 两次，
  13:16/13:19）在 1227h/1227f boot 同形出现，属已知"capture refused costs nothing"
  回退：图照常无 replay 执行，请求零失败、零 abort。非 1227i 回归，不动。
- 4h+ GB/token 长样本线已切至 bytecurve-watch-v3（30 分钟采样，动态解析 :8090 owner
  日志，含 warm/cold 分位与 hyd/pre 税累计）；判"字节膨胀=回归还是暖机暂态"待其长窗。

## 六、暖路 prefill 计时学口径修正（1227i boot，123 条暖样本）

- **墙钟秒 ≠ 计算秒**（PP 并行度使每流的 prefill_seconds 含等待）：线性拟合
  `prefill_s ≈ 0.9 + unc/215 tok/s`（混流态）；同 boot 单流空车道探针
  unc=80,070 → 94.5 s = **847 tok/s**，3 条冷请求全部 >500 tok/s（fast=3, slow=0）。
- 结论：**暖尾 2.86s 税的大头不是固定开销，是并发混流下的算力排队**——
  与层 2 "lent step 串行化"同根。固定件仅首 token 前的 ~0.9s（revive 检查 +
  首图 replay），已接近地板。把手排序不变：轮转窗修复 > staging 预取 > 配置整形。
- `preempt_ms` 本窗全零：无抢占税，decode 段的等待全部来自步共享而非被逐出批。
