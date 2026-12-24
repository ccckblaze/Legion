# 聚合 TG 不乘算的根因裁决（12-24 生产日志并发分桶，2026-12-24）

## 数据口径
- 源：`legion-6-20261224-125243.log`（bin-bump-1225b / c97f3f6e，6 卡生产，当日 04:52Z 起 ~14h）。
- 样本：982 条带 decode 的请求（completion_tokens≥20，decode_tok_s>0）。
- 并发 c 用 decode 相位区间 `[end-decode_s, end]` 对请求区间中点的重叠计数，非分钟均值（修正此前"峰值16"为窗口均值的高估）。
- `GBtok = decode_model_gb / completion_tokens`，其中 decode_model_gb 为**全局归因**（整个 step 的模型字节摊给该行），故 per-row 真实字节 = GBtok / c。

## 分桶结果（中位数）
| 桶 | n | tg | GBtok(全局) | 推定 link | roofline% |
|---|---|---|---|---|---|
| c1 | 146 | 24.09 | 5.01 | 1.34 | 16.9 |
| c2 | 315 | 14.81 | 11.18 | 1.74 | 22.5 |
| c3-4 | 503 | 13.43 | 13.79 | 1.51 | 22.4 |
| c5-8 | 4 | 9.54 | 22.93 | 2.91 | 23.2 |
| c9+ | 14 | 8.45 | 36.26 | 0.52 | 56.4 |

- log(tg) 对 c 的线性衰减斜率 −0.092/流（半衰期 7.5 流）；GBtok 对 c 斜率 +2.75 GB/流；link 对 c 斜率 −0.15（≈0）。
- 按窗口分层复核：160-300K 窗 c1 tg=24.6 GBtok=4.95；c2-4 tg=13.4 GBtok=13.4；c5+ tg=9.0 GBtok=24.7。64-160K 同形。pt<64K 的 c9+ 桶（浅窗高并发）roof 55.8%、gbs=499——是 KV 字节小、撞不到 roof 的对照组。
- `decode_model_gb_s` 全场 p50=200 / p90=245 GB/s。

## 裁决（三层，按证据强度）
1. **per-row 字节恒定，全局字节随 c 线性放大**：GBtok/c ≈ 4.8-5.6 跨桶恒定 ⇒ 每行各自付 5.0 GB/token（专家流 + KV host gather + MTP 2-pass verify 摊分），**没有跨行共享**。这是聚合不乘算的乘法项根因，也是 §54 行边际教训的定量重述。
2. **搬运带宽封顶**：`decode_model_gb_s` p50=200 GB/s，与暖路 DRAM 流权重实测 210-243 GB/s 同档，且跨 c 桶基本持平（148→205）⇒ 引擎聚合吞吐 ≈ 200 GB/s ÷ 5.0 GB/行-token ≈ **40 tok/s 字节池上限**。roofline 22% 是 HBM roof 口径，不是 host 链路边际——C2C 与 host DRAM 才是封顶面。
3. **rider 时隙共享是加性项**：link 斜率≈0、roof 跨 c 不涨 ⇒ 无带宽余量被调度浪费，也说明 decode 批内各行同一步共享步时隙（每步一批行各出 1 token，行多了步时不变、每行 pass 数被摊薄）。层 2 轮转窗在此之上仍有 ~10-20% 可回收，**不是乘算把手**。

**结论**：把聚合 TG 推向 2× 以上的唯一把手是**砍 per-row 字节常数 5.0 GB/token**，其中最大可动成分是 MTP verify 遍数（spec-k 2 = 每 token 2 次主干 pass）与专家 host 流驻留缺口。

## 行动表（按性价比）
- **T1 暖路 3.5-4.2s prefill 段税（最大单点把手）**：cached≥95% 的深窗请求，未命中尾部中位仅 579 token，但 decode 段（归因窗口含状态复活/回填）p50=3.5s。revive 1.01s 税已结案入树；剩余为回填重验与状态上传。把手=`--prefix-cache-interval 8192` 降粒 + 回填 per-step 预算（fill_per_step 上游已默认 8，见 stage-0 文档）+ #598 resume-prefix 在我们 PP+host-tier 形态的适配评估。目标：把 c2-4 档的 tg 13.4 抬向 c1 档 24 的同时保持并发。
- **T2 MTP-under-deep-window 定价 A/B（dev 外置板）**：fb3 已证 `--mtp-window 32768` 在 26K 窗 revive 工况无差；现测 200K 深窗 MTP 是否负定价（`--spec-k 1` vs `--spec-k 2`，同源 conv-disk，warmwave 双轮）。若 −1 pass 的 tg 增益 > 接受率损失，则生产切 spec-k 1，per-row 字节 −~40%。
- **T3 SLO 旗标 A/B（dev）**：上游 `--itl-target`/`--ttft-target`（serve.rs:1435,1444）未在生产启用；它直接优化"每行每步的时隙公平"，与裁决 3 同题。判据：c2-4 档 tg 分布 p25 抬升、queue p90 不恶化。
- **T4 C 票（窗间 KV staging 预取）重新定性**：本裁决表明深窗 host-wait 26% 不是主要乘算把手（带宽已封顶而非闲置），C 票收益上限=把 5.0 GB/行-token 中的 KV gather 摊薄或提前隐藏，降级为 wall time 整形项，排在 T1-T3 之后。
- **不做**：轮转窗（层 2）继续挂账——裁决 3 显示其为加性非乘算；tier-TQ 暂缓（质量债）；loop 全族已判废。

## 工具/数据修正记录
- `conc_bucket.py`（ac922:/tmp/）：字段级宽松提取，Python 3.6 兼容；此前整行正则与组号错位两次失败已修。
- warmwave.py md5 判据无效问题已修（reasoning_content 纳入提取）；同源码双臂输出天然一致，等值判据以数值路径不变为准，md5 仅作回归哨兵。
