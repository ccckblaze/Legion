# 层 2 · 轮转窗与并发承载力设计（2026-12-27）

目标口径（用户裁定）：不降输出质量（bit 中性优先），总 wall time 最优，冷长请求不集体超时；并发形态不靠固定常数拍板，而是"可测的最大深窗承载力（窗大小 × 数量）+ 承载内的动态调度"，理想态零手调。

## 一、现状调度模型（代码事实，1227b 树）

- `produce()`（`src/engine/lm.rs`）三类步：解码步、借出步（`big = lent && !lent_short`，长 prompt 蹭解码窗）、独立长步（micro 链）。rider = 解码行共用长步的一个 micro；`shared_step` 一格约束（#1375）。
- `LongPrompts`（`lm.rs:2437` 起）：`min_tokens 2048 / batch_tokens 65536 / alone_tokens 262144 / micro 4096 / micro_per_stage 2.0 / lent_step_cap usize::MAX`。生产 argv 覆写：`--long-batch-tokens 32768 --long-pipeline-micro 3072`（后者经 `LEGION_LONG_MICRO` 口径）。
- 已有帽链（重要，轮转窗不必新造）：`cap_lent_steps()`（`lm.rs:2629`）把 `batch_tokens/alone_tokens/lent_step_cap` 一并压到帽；调用点 `lm.rs:3045`（keep-vram-free 逼到最小 micro 时）、`6109/6116`（`--tp 2` 的 `PAIR_LENT_STEP`）。`Worker::capped()`（`lm.rs:13075`）再按当前借出帽裁 micro。
- `--pipeline-auto`（#1467，`lm.rs:2265/9218/13701`）：lone prompt 用最少步数、到达即停，micro 由每卡剩余 VRAM 定容（`pipe_auto::cap`）。生产 6 卡 PP 形态已吃到该行为。
- 专家侧：`tier_pass` 每步 host-tier 预算、`fill_per_step`（`src/residency/experts.rs:1118`，上游默认 8）限每步 RAM→VRAM 回填层数。

## 二、SLO 旗标与 groups=6 的不兼容（前提修正）

`src/engine/lm/slo.rs`（#628）实装在线步时模型 + ITL 预算 + TTFT 风险优先，但 `check()`（`slo.rs:57`）在 `--pipeline-groups > 1` 时直接拒载——理由：分组流水下"一步"不再对应单流的 ITL。生产 `--pipeline-groups 6` ⇒ **上游 SLO 不可用**，其能力必须由我们的层 2 机制覆盖，或走 groups=1 对照臂（会失去流水并行，仅作测量用）。

## 三、证据汇总（决定设计参数）

1. **聚合不乘算的构成**（`docs/ac922-aggregate-serial-bundle-1224.md` → `ac922-aggregate-serial-bottleneck-1224.md`）：per-row 字节 ≈5.0 GB/token 跨并发恒定（各流无共享）；全局字节随 c 线性放大（斜率 +2.75 GB/流）；聚合上限 = DRAM/C2C 字节池 ≈200 GB/s ÷ 5 GB ≈ **40 tok/s 深窗池**；rider 时隙共享是**加性**项（c1→c2 聚合 ×1.23，c3-4 ×1.95，来自每步固定成本摊薄，非乘算把手）。
2. **轮转窗净收益**（`docs/ac922-lent-window-verdict.md`）：解码占空比 ~24%；lent 窗内暖行 tg p50 4.8 vs 干净 11.2；restore 后 refill 15-20 s 级联。轮转窗目标 = 占空比 40%+，判据在裁决文档 §行动。
3. **暖路税**（`docs/ac922-t1-warm-tax-decomposition.md`）：`prefill ≈ 2.0 s + 0.0036 s×tail`，尾斜率比冷本体贵 1.9×（回填/验证随步付）。立票 R1：resume 判定后即发 host→VRAM 预填，不等首步。
4. **时序预取判负**（`docs/ac922-qsa-window-prefetch-1226.md`）：深窗 top-k 一步同层重合 0.55（<0.85 结案线），C 票（窗间 KV staging 预取）结案。KV host-wait 只剩常驻预算化或降字节两条路。
5. **1227b boot 初判**（05:38-05:58Z 窗，93 条 decode 请求，样本尚小）：c5-8 tg p50 **19.9**（1225b 同桶 9.5 的 2.1×）、c9+ 8.7、slope_log_tg −0.084/流（与 1224 的 −0.092 同档）；c5-8 桶 roof p50 已到 105%——**深窗并发下 HBM roofline 已被触及**，与"C2C/字节池封顶"不矛盾（roof 口径含 HBM 侧重复计数）。冷启动期 c1 桶 5.8 是回填未暖伪影。结论待早峰样本复核。

## 四、设计：轮转窗 = 帽 + 旋转调度（复用既有帽链）

**机制**（全部 bit 中性，只动步边界，不动数值路径——同 `slo.rs` 的 determinism 声明口径）：

- **W1 借出步帽转正**：给 `lent_step_cap` 一个 CLI 旗标（现仅 `--tp 2`/keep-vram-free/`LEGION_LONG_MICRO` 间接触发）。默认沿用现行为（无帽）。帽值语义 = 单借出步最大 tokens，直接决定占空比：窗越小，解码步插得越密，暖行 tg 谷值抬升，冷窗总时长略增（步边界开销）。
- **W2 多窗旋转**：`LongPrompts` 现按到达序服务借出请求；旋转 = 每借出步后把该请求移到队尾（round-robin over lent requests），K 个冷窗并行推进时各窗 TTFT 上界从 Σ 变为 ~K×单步——这正是"避免集体超时"的把手。**判据先行**：per-row 字节恒定 ⇒ K 窗并行的聚合 prefill 速率 ≈ 单窗（字节池共享），makespan 与串行相同；差别全在**公平性**（最大单请求等待从 Σt_i 降到 ~t_max+ε）与每步固定成本摊薄（加性 ~20-30% 上限）。因此 W2 的收益定位 = 超时整形，不是吞吐。
- **W3 承载力自适应（用户理想态）**：不配 K。用 `slo.rs` 的 `StepModel` 思路（最小二乘在线拟合步时，含 rows/positions/prompt-chunk 项）反解：给定 ITL 目标（从暖行 tg 分布自标定，而非用户输入）与字节池余量（`decode_model_gb_s` 对 DRAM roof 的占空），每步决定"还能塞几个 micro / 该不该让解码步插队"。实现顺序 = 先 W1 手动 A/B 定形，再把帽值变成 StepModel 的输出。
- **R1（并行推进）**：resume 即预填。revive 判定产生后，在队列侧异步下发该会话 KV/专家 host→VRAM 回填，首步不等。靶 = 2.0 s 固定段 + 0.0036 斜率里的回填分量。
- **P1 · PP↔TG overlap**（用户方向）：借出/micro 步（PP）执行期间，copy stream 提前为下一解码窗筹备专家 slab / 状态；反向在解码步为下一个 micro 筹备。与 W1 共享同一判据结构（步时模型预测空隙 ≥ 传输时长才下发）。

**不做的**：轮转窗的"乘算"预期（证据 1 已否）；C 票预取遮蔽（证据 4 已结案）；tier-TQ（质量债暂缓）；loop 全族（判废）。

## 五、验收

- 门禁顺序：greedy 逐位对拍（same bits）→ 三门禁 → deepprobe → 空闲切生产 → 带流量观察。
- W1 判据：lent 窗内暖行 tg p50 ≥ 8（谷值抬升）、others≥2 档 tg 中位 0.3-4 → ≥15、210K 冷窗 ≤484 s、queue p90 <5 s、`revive_aborts=0`、panic=0。
- W2 判据：冷风暴窗（≥3 冷窗同到）内最大单请求 prefill 完成时间 vs 现状（串行 Σ）下降；聚合 tok/s 不降。
- W3 判据：与 W1 最优手动臂差 ≤5%，且冷风暴尾（queue max）改善。
- 回滚：`bash /data/work/legion/switch-prod-bin.sh /data/work/legion/bin-1227/legion`。

## 六、实施排期（dev = GPU3/4 外置板，bit 中性可并行编）

1. W1 旗标 + bootfacts（Rust 侧小件，0.5 d）→ dev 三臂（无帽 / 8192 / 4096）冷风暴复放。
2. R1（回填先行队列侧，0.5-1 d）→ dev 暖波复放对拍 + 尾 prefill 斜率复测。
3. W2 旋转（`LongPrompts` 队序，0.5 d）+ 冷风暴整形 A/B（`--prefill-slots 2` 保留）。
4. W3 StepModel（1-2 d，借 `slo.rs` 件重组为 groups>1 可用形态；上游兼容性另议，不擅发 PR）。
5. P1 overlap 与 C 票残留合并评估（KV gather 走常驻预算化路线，非预取路线）。
