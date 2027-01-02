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

## 七、W1 实测记录（2026-12-27，dev GPU3/4，bin-1227c，ra-arm 三明治法）

**方法**：车道 = 生产同 argv 缩到 2 卡（`--prefill-staging true --long-pipeline-micro 3072 --nvfp4-cache --nvfp4-stage --paged-piece-shadow`，conv-disk 清盘重启），四请求 bit 门（short0/1/2 + 固定盐 cold32k）+ floor 探针（40K warm build → 32K cold storm 并发 revive 640 → reflow 320）。臂序 cap4096 → cap0r → cap2048（cap0/cap8192 为同日早段，已证 boot 域漂移不作跨域对照）。

**bit 门**：
- short0/1/2 五臂全同（38ea8732 / d8e5cbd6 / 0d07bc0d）——帽不动解码路径。
- cold32k：cap0 早域 f7e2f55f；cap8192 早域 f7e2f55f（同）；**cap4096 午域 c773fb4f；cap0r 午域 c773fb4f（同）**；cap2048 d45990d2（第三值）。
- 判读：同暖度域内 cap4096 == cap0 ⇒ **旗标在帽≥微块时 bit 中性成立**；早/午域差是 conv-disk 清盘后 revive 暖度漂移（prefix 边界落点不同），与旗标无关。cap2048 < 微块 3072 ⇒ 帽咬合改变借出步分块 → 浮点归约序变 → greedy 分叉——**帽值一旦低于 `--long-pipeline-micro` 即非 bit 中性**（与"改微块尺寸非 bit 中性"的既有裁决同构）。

**floor 性能（同域对照）**：

| 指标 | cap0r | cap4096 | cap2048 |
|---|---|---|---|
| BUILD pps | 260.6 | 188.9† | 169.2 |
| STORM pps | 304.7 | 286.9 | 271.4 |
| REVIVE span / dec_tps | 72.8s / 8.82 | 75.4s / 8.53 | 73.3s / 5.38 |
| REFLOW dec_tps | 54.8 | 61.9 | 53.9 |

†cap4096 BUILD 偏慢发生在其臂先跑（page cache 最冷），与早域 cap0 的 362s BUILD 同向，属暖度序而非帽效应；REVIVE/STORM 同域内 4096≈0（±4%）。

**W1 判负结案**：
1. **帽 ≥ 微块（3072）**：帽不咬合——借出步的自然尺寸本就 ≤ 帽，无杠杆（cap8192 与 cap4096 两臂、bit 与 floor 四组数据一致）。上游旗标语义在 QFN+`--long-pipeline-micro 3072` 形态下退化为 no-op。
2. **帽 < 微块**：帽咬合的代价 = 分块归约序变（bit 门失守，违反质量前提）+ 更多 lend/restore 对（BUILD −35%、REVIVE −39%），无任何暖行收益证据。**"抬暖行 tg 谷值"目标经帽路线不可达。**
3. 暖行谷值的真实把手回到 **W2 旋转**（多借出窗间的公平性，纯队序、bit 中性）与 **R1 resume 预填**（revive 固定段 2.0s + 回填斜率）；W3 的 StepModel 应直接以"借出步占空比"为控制量（微块尺寸与步间距），而非帽。
4. 旗标保留于 bin-1227c（默认 0=off，bit 中性，无害），生产与 dev 均不启用。

**工具与判据备忘**：`ra-lane.sh start|stop <cap>`、`ra-arm.sh <tag> <cap>`、`ra-floor.py <tag>` 在 `/data/work/legion/`；比 sha 用 `grep -o '"sha": "[a-f0-9]*"'` 按行序对齐；**floor 跨 boot 对照必须同域三明治（X→0'→Y），早/午域不可直比**。

## 七、W1 实测记录（dev GPU3/4，bin-1227c，2026-12-27 晨）

三臂 = cap0 / cap8192 / cap4096，另加 cap2048 与同域 cap0r 复跑对照；冷清 conv-disk 复放 floor 探针（build 29.6K → 3×20K 冷风暴 → revive 640 → reflow 320）。

**Bit 门（greedy 逐位）**

- short0-2 全臂全同（`38ea8732…` / `d8e5cbd6…` / `0d07bc0d…`）。
- cold32k 按 boot 暖度分域：上午域（f7e2f55f…，cap0 与 cap8192）vs 下午域（c773fb4f…，cap4096 与紧随其后的 cap0r 复跑）。**同域内 帽关=帽开 全同 ⇒ `--long-lent-step-cap ≥ 3072` bit 中性成立**；跨域漂移是 host 页缓存/回填时序随 boot 顺序的既有暖度效应，与旗标无关（cap0r 复跑未带旗标却落入新域即为证）。
- **cap2048 独立第三 sha（d45990d2…）**：2048 < `--long-pipeline-micro 3072`，帽值真正咬合时改变 micro 切分 ⇒ 归约形状变 ⇒ greedy 分叉。帽值语义由此钉死：**≥3072 为纯 no-op，<3072 破坏输出等价**。

**Floor 性能（同域内才可比：cap4096 → cap0r → cap2048 连续三 boot）**

| 臂 | build pps | storm pps | revive dec_tps | reflow dec_tps |
|---|---|---|---|---|
| cap4096 | 188.9 | 286.9 | 8.53 | 61.9 |
| cap0r（复跑） | 260.6 | 304.7 | 8.82 | 54.8 |
| cap2048 | 169.2 | 271.4 | 5.38(n393 截断) | 53.9 |

- cap4096 vs cap0r：revive/storm 差在 run-to-run 噪声内（±5-8%），**帽 8192/4096 无杠杆**——生产与 dev 的微块都是 3072，帽不咬合即无事发生。
- cap2048：咬合且**全面小幅退化**（build −7%、storm −11%、bit 门不过）。

**结论（W1 判负，旗标保留为诊断件）**

1. 借出步帽在当前微块几何（`--long-pipeline-micro 3072`）下没有可用的中间档：高于 3072 无效果，低于 3072 改变输出且更慢。暖行 tg 谷值不是被" lent 步尺寸"卡住，而是被 lend/restore 事件本身的固定成本卡住——这正是 12-26 曲线分析里 restore 2.0 s 固定段 + 0.0036 斜率的口径。
2. 乘算把手不在 W1，在 **R1（resume 即预填，削 revive 固定税）** 与 **W2 旋转（只做超时整形，不做吞吐）**。下一步按排期转 R1。
3. dev 车道与 floor 工具保留（`ra-lane.sh`/`ra-arm.sh`/`ra-floor.py`，GPU3/4，:8147），R1 复放同口径。

## 八、R1 前提复核：暖路固定税在 1227b 已消失（2026-12-27 09:30 CST）

对 1227b 全 boot（05:38 起）暖深窗样本（cached≥95%、prompt≥50K、comp≥40，n=40）复测 12-25 的"暖路定律"：

- tail≤150 的 40 条：prefill p50 = **0.19 s**、p90 = 0.53 s（12-25 boot 090105 同桶 = 1.08-3.3 s、OLS 截距 4.2 s）。
- 该 boot 无 tail>150 暖样本（早峰流量结构偏短尾），斜率段待更多样本，但**固定段已非靶子**。

**判读**：12-25→12-27 之间合入的上游件（`tails_at_admit`/`b17fe300` tails-return+copy-thread fill/`#598` 相关/复活定时器修复）已消除"每轮追问先交 3-4 秒"的暖路税。R1（resume 即预填）**结案为无需自建**——上游已给。

**剩余把手次序更新**：① W2 旋转（超时整形，`LongPrompts` 借出序 round-robin，bit 门同 W1 口径）；② P1 PP↔TG overlap（VRAM 调度耗时遮蔽，用户方向）；③ 冷风暴整形（配置层，`--prefill-slots 2` 保留裁决定已做过：slots 1 vs 2 无差 → 取 2 为调度灵活性）。暖行 tg 18-21 的下一层约束回到"聚合不乘算"= 步率/时隙结构，归 W2/P1。

## 九、W2 实测记录（`--prefill-round-robin`，dev GPU3/4，bin-w2b，2026-12-27 午）

两探针：等窗 4×32K 并发冷窗（`ra-fair.py`）与异构窗 96K+16K 先后 1s 到达（`ra-fair2.py`），slots=2，清盘冷 boot 同域对照。

**等窗（同质，16K 级 4 条 ×32K）**

| 臂 | group_span | max/median |
|---|---|---|
| rr=0 | 258.4 s | 1.001 |
| rr=1 | 262.4 s | 1.001 |

等窗下 FCFS 已自然同步（大窗 chunk 吃满预算时其余窗等待，两臂节奏锁死），旋转无差异、无退化。

**异构窗（真靶：96K 大窗 + 16K 小窗）**

| 臂 | small_span | big_span | small_queue_ms |
|---|---|---|---|
| rr=0（清盘冷 boot） | 415.2 | 416.1 | 293275.5 |
| rr=1（清盘冷 boot，同域） | 403.4 | 404.3 | 293274.9 |
| rr=1（暖车道，作废参考） | 301.6 | 302.6 | 191367.5 |

**裁决（W2 判负，旗标保留默认 off）**

1. 同域两臂 small_queue_ms 差 0.6 ms——旋转没有改变小窗入队/完成时序；small_span 的 −2.8% 完全继承自 big 自身耗时 run-to-run 噪声（416.1→404.3），非旗标效应。
2. 根因修正：小窗 293 s 的等待不在"已入队窗之间的步预算分配序"（旋转的作用域），而在**入队门本身**——`src/engine/lm.rs:10800` 的 admit 条件（`decoding+pipe+prefilling < max_seqs` 与 slot/state 预算）让大窗独占活跃位，小窗直至大窗整体完成才被 admit。旋转一个从未并发存在的集合，必然无事发生。
3. 与既有裁定吻合：slots 1 vs 2 无差 → 取 2（调度灵活性）；"3 并行 prefill slots 面板观察"来自 warmup/短请求占位而非冷长窗并发。
4. **后续把手改道**：冷风暴整形的正确靶点是 admit 侧（错峰/准入权重），不是 plan_step 侧预算轮转。若做，须先解决"admit 后 chunk 边界随并发变→greedy 非逐位"的验收口径问题（W2 已踩明）。P1（PP↔TG overlap 遮蔽）次序提前。

**附**：面板同步（dd408226 cherry-pick=`3a605cdb`）在 bin-w2b 车道 served JS 验证在位：`dashdata.js` spread 平摊逻辑 ×10 命中、`dashboard.js` `linksOpen` 默认展开（sessionStorage 折叠记忆）。生产 8090 切换按 `docs/dash-1227-sync-note.md` 待单次授权，未动。

## 九·五、admit 门取证（W2 副产物，冷风暴整形的真靶）

两臂小窗的 queue_ms 逐毫秒一致（293275.5 / 293274.9），且释放时刻 ≈ big 预填 71050 token 的 70.4% ≈ **6×8192**（第 6 个 `--prefix-cache-interval` 检查点）。判定：

- 小窗 `Placement::Wait` 是**位置相关的容量等待**（`src/engine/lm.rs:11450` 起：`want > available + evictable` 时"等运行中的请求结束/释放"分支），不是时间轮转能触及的对象——W2 判负的机理闭环。
- 生产含义：冷风暴里第 2、3 条冷窗的 TTFT 由大窗**进度**决定（确定性、无随机性），错峰调度若做，杠杆在 admit 侧的 `available/evictable` 记账（如按等待者数提前收缩单窗预留、或检查点即释），不在步序。
- 待专票复核的点：02:49:25/02:58:46 的静默开门无日志伴随——给 `Placement::Wait` 的容量分支补一条带 `(want, available, evictable, reserved)` 的 debug 行（不触执行路径、bit 中性）即可在下轮 dev 复放中钉死是哪个量翻正。

## 十、P1（PP↔TG / 调度耗时 overlap）上游侦察（2026-12-27）

用户方向"PP 阶段为 TG 提前筹备数据（或反向）"——上游已有相当覆盖，先列清避免重造：

- `--after-overlap`（`LEGION_AFTER_OVERLAP=0` 可关）：步后工作（swap 等）与下一步重叠。
- `#577`（`74a00b983`）：decode 步稠密权重在 NInfer-all 后预读进 L2——TG 侧内核级预取。
- `LEGION_DEBUG_TIER_HIT_OVERLAP/LAND_LATER`：host 专家 checkpoint 读与 SwiGLU/down 计算的重叠排布（bit 中性 A/B 件）。
- `LEGION_DEBUG_SWAP_COPIES_FIRST/SWAP_PACE`：swap 拷贝与专家表写的引擎竞争排布。
- `--expert-peer-fetch` + 40 MiB peer staging：双卡专家互读遮蔽（车道 argv 已带）。
- Finish 相位实测（本文 §九 日志）：`exec.copy_states`（prefill slot→decode slot 的整 state 拷贝）与 `conv_state_snapshot`（存态快照）同步串在步尾——**这是 PP→TG 交接里唯一没看到上游 overlap 件的段**，即 P1 的真身：join 时 `copies` 里 seq-slot 重排 + 大窗 state 快照能否推迟到首个 decode 步前、或与 lend/refill 的拷贝流重叠。验收口径=同请求 greedy 逐位 + `Finish` lap 时长（clock 已打点）。

**结论**：P1 立项范围收窄为"Finish 相位 state 拷贝/快照的遮蔽"，其余方向上游已给；先补 debug 计时行（bit 中性小件），拿生产/车道实测拷贝 ms 再决定是否值得动流序。

## 十一、P1（Finish 相位遮蔽）实测判负（dev GPU3/4，bin-w2b，RUST_LOG=legion::engine::lm::host_time=debug，2026-12-27 午）

ht3 臂 = h2 异构探针（96K+16K，清盘冷 boot）整程带 host_time 打点复放；small_span 414.5 / big_span 415.3 / small_queue 292.5 s，与 §九 两臂一致（第三次同域复现，run-to-run 噪声 <0.5%）。

**每步相位实测（5 s 窗均值，µs/步）**

| 时刻 | 场景 | steps | plan_us | exec_us | finish_us |
|---|---|---|---|---|---|
| 03:33:53 | big 首巨型 chunk | 1 | 664 176 | 292 002 117 | 13 310 |
| 03:35:46 | join（prefill→decode 交接步） | 1 | 5.1 | 6 627 763 | **93 616** |
| 03:28:57 | 暖 decode 稳态 | 47 | 0.5 | 15 667 | 96.9 |

**判读**

1. `copy_states` + `conv_state_snapshot`（Finish 相位）在交接步一次性 ≈ **94 ms**，暖路每步 ≈ **97 µs**。对 big 415 s 墙钟占比 0.02%，对暖路步（106 ms 预算）<0.1%——**没有可遮蔽的量**。P1 判负，不动流序。
2. 冷窗启动期真正可见的 host 同步段是 `plan_us`（big 首步 664 ms，含 lend 编排；warmup 形态曾见 8.5 s），量级仍 <1% 墙钟，且与 §九 结论同源：**冷风暴的墙钟由"pool 容量把第二窗挡在 admit 门外 293 s"决定，不由任何相位 overlap 决定**。
3. §十 预告的"补 debug 计时再决定"已完成——决定 = 不做。上游 `--after-overlap`/#577/TIER_* 重叠件已覆盖有效段。

**层 2 系列结案汇总**：W1 判负（帽不咬合，§七）· R1 结案（上游已消税，§八）· W2 判负（旋转无靶，§九）· P1 判负（Finish 无可遮蔽量，本节）。剩余冷风暴把手唯一落在 **admit/准入侧**（pool 容量、错峰、`Waiting::New if job.hydrate.is_some()` 的 carried 机制同类），属调度策略新立项，需单独立项含 greedy 分叉验收口径，暂不在层 2 票内。

## §十二 bin-1227c dev 冒烟裁决（2026-12-27 GPU3/4 车道，bin-w2b=090e1fb8 对照）

**位门**：short0/1/2 三条 greedy sha 与历史臂逐位一致
（`38ea8732…/d8e5cbd6…/0d07bc0d…`）；cold32k `d45990d2…` 精确复现 w2b
cap2048 臂；cold32k decode 6.04 vs 6.04 tok/s。bump 8 件（#1481/#1422/#1484/
#1438/#1460/#1431/#1442）在 QFN pp2 形态下位等价成立。

**唯一新日志行为**：boot 后首个 tiered-prefill 请求触发一次
`stage graph: paged_attn node 39: CUDA launch failed (2)` → capture refused
（no-replay 降级）。3/4 次独立 boot 复现，每次恰好 1 条；w2b 同负载 0 条。
根因与 #1481 的 load 期 commit-graph 共享缓冲预扣有关（expert cache 定容前
先划走最大 commit 的缓冲，节点图首建时 VRAM 已到顶）。
**代价实测为零**：车道热态短请求 32-42 tok/s、floor 四相不劣于对照。

**同口径 floor 对拍**（warmfloor2 修正后，30924-tok warm + 15.5K storm，两臂各一次）：

| 相 | bin-w2b | bin-1227c |
|---|---|---|
| build pps | 1002.7 | 1004.3 |
| storm tps / span | 8.23 / 74.4s | 8.25 / 74.2s |
| revive tps / span | 7.50 / 85.6s | 7.57 / 84.7s |
| reflow tps / span | 58.62 / 5.7s | 58.94 / 5.7s |

**裁决**：冒烟通过，晋级候选成立。bf16-pack（#1422）要求 CC≥9.0，V100 不命中，
A/B 候选作废。切换生产前需知：车道 VRAM 形态（31.9GB/卡）与生产 pp6 不同，
生产切换判据以 queue p90、冷风暴完成时间、0 panic 为准。

## §十三、夜间收口（2026-12-27 生产 bin-1227i，带流量 45min+）

§八 的把手次序（①W2 ②P1 ③配置）已被 §九/§十一 双双判负推翻，更新如下：

- **生产侧验证**（1227i，`5fc9a5c8`/`d7a1c0ee` 数据）：暖路 prefill ≈ 0.9 s 底 + unc/215 tok/s（混流态）；单流冷探针 847 tok/s；preempt_ms 全零、暖路 hydrate p50=0。与 §八"暖路固定税已消失"在生产形态复现一致。
- **聚合不乘算的归属修正**：§八 曾把暖行 tg 18-21 归"步率/时隙结构=归 W2/P1"；两票判负后，该现象与 §九·五 同源——pool 容量 admit 门 + 每步单采样的时隙共享。W2/P1 均不触及。
- **层 2 票系列全部结案**：W1 判负 · R1 结案 · W2 判负 · P1 判负 · C 票判负（`ac922-qsa-window-prefetch-1226.md`）· 票①（22.4 GB/tok）判为行摊薄伪影（`e8ccbf9`/`5b5277b`）。
- **剩余唯一自建把手**：admit 侧冷风暴整形（`lm.rs:11450` 容量分支；前置=§九·五 的 `(want, available, evictable, reserved)` debug 行专票）。属调度策略新立项，含 greedy 分叉验收口径，不在层 2 票内。
- **其余性能提升预期回归上游**：双岛/步率/时隙结构类优化由上游主线推进，本侧保持 bump + 生产实测节奏。

## §十三 层 2 系列终局与生产复认（2026-12-27 夜，bin-1227i 生产 45min 带流量）

- §九~§十一 全部判负复认于生产数据：暖路（unc<3000，n=123）`prefill_s ≈ 0.9 + unc/215`（混流态），
  单流冷探针 847 tok/s → 暖尾慢是**并发排队**不是固定税；`preempt_ms` 全零；`hydrate_ms` 暖路 p50=0。
- 票①"22.4 GB/tok 字节膨胀"结案为行摊薄伪影（真值 ~4.16 GB/tok，见 e8ccbf9/5b5277b）；
  spec 接受率 87.5%（drafted 8235/accepted 7203）→ #592 无罪。
- TG 双峰（run=1 行 ≈9 vs batched 行 46-57）为每流计数摊薄口径，非性能分裂。
- **终局把手**：冷风暴整形唯一落在 admit/准入侧（§九·五取证：`Placement::Wait` 容量门，
  释放点=大窗第 6 个 prefix-cache 检查点），属调度策略新立项（含 greedy 分叉验收口径），
  不在层 2 票内；其余（W1/R1/W2/P1/C/tier-TQ/loop 族）全部关闭。
- 层 2 系列状态：**结案**。夜间观察线（bytecurve v3 / prod-tally）继续跑至 09:00 CST。

## §十四 冷风暴饥饿根因终局：不可中断 lent 步（四臂实测，2026-12-27 夜，lane GPU3/4 空道；F 臂 bin-1227k，G/H/I 臂 bin-w2b @ 090e1fb8，步预算代码同源）

**§九·五 两个假设同时证伪**。h2 探针（big=71050 冷 + 延迟 30 s small=11890，同 lane 先后四臂）：

- small `queued:0` 但引擎 `wait=0 pre=0`，且 lane 日志在 small 到达后**全级别静默**直至 big 首步结束
  （F 臂 15:59→16:03:46 零行）→ 饥饿不是 `Placement::Wait` 容量门，也不是 prefill-upload parked 门——
  **引擎主循环整圈被单个 lent 步占住**，`queue pop` 根本不运行，服务层 queued 计数与引擎无关。
- big done 行 `exec_us=292800562`（292.8 s）与 small `queue_ms=293343` 严丝合缝 = 一步到底。
  `--long-dataflow` 形态源码明言 "steps that cannot end early"，到达请求无步间插入点。
- 步宽根因：`long_batch = alone_tokens.max(batch_tokens)`（lm.rs:13757），库默认
  `alone_tokens=262144`（lm.rs:2507）→ lane 未设旗标时 71 K prompt 一口吞 68600 token。
  `big` 判定后走 `lent_budget(long_batch.max(max_batch_tokens))`（lm.rs:13798），
  `lent_budget = planned.min(lent_step_cap)`（lm.rs:2671）→ **`--long-lent-step-cap` 是硬闸**，
  单独调 `--long-alone-tokens` 会被 `max(batch_tokens)` 抬底（G 臂实测 4096 被 16384 抬回）。

**四臂 Pareto**（small queue_ms / big prefill_seconds / makespan，2 卡外置道）：

| 臂 | 有效步顶 | small queue | big prefill | big 代价 | 边际交换比(省queue/费big) |
|---|---|---|---|---|---|
| F | 68600（默认 alone） | 293.3 s | 348.8 s | 基准 | — |
| G | 16384 | 78.4 s | 381.7 s | +9.4 % | **6.5 s/s** |
| I | 8192 | 51.9 s | 483.9 s | +38.7 % | 0.5 s/s |
| H | 2048 | 27.4 s | 503.3 s | +44.3 % | 1.3 s/s |

裁决：**G（16384 步顶）为甜点**。queue 饥饿 -73 %，makespan 仅 +8 %；8192/2048 档每步
lend/restore 对 + 管线填充排空的重编成本吞掉交换比（每字节读放大：F 2302 GB → G 2447 →
I 3031 → H 3041 GB，cold rate 实测同为 ~5.6 GB/s，代价全在步边界）。

**生产动作**：argv 增 `--long-lent-step-cap 16384`（bin-1227i 原生支持该旗标，零编译）。
生产现值 alone=batch=32768 且 cap=usize::MAX → 冷风暴首步 ~90 s 档（= 当日 queue max 90.7 s 的来源），
封顶 16384 后冷风暴内单步等待 ≤ ~1/2，预计 max queue 90.7 s → 50 s 以下，冷 prefill 吞吐 +~10 % 代价。
验收：切后夜间冷风暴 queue p90/max、冷 prefill 完成时间、0 panic；greedy 口径同 §九 W2
（步边界改变浮点求和序，冷长跑文本可分叉，属既有 `--long-pipeline-micro` 同类接受项）。

**结案链**：revive 1.01 s 税（已修，F1+F3 逐位对拍）→ §九·五 容量门假设（证伪）→
§十 释放点假设（证伪）→ 本节不可中断步（四臂定量，配置级把手落地）。冷风暴整形至此
不再需要 admit 侧新立项；剩余聚合乘算仍归上游步率/时隙结构线。

### §十四·附 生产切换与带流量验证（2026-12-28 01:00 CST，bin-1227i + cap 16384）

- 生产以原 bin 原 argv 增 `--long-lent-step-cap 16384` 重启（夜间授权窗内，非 systemd 托管，
  直接进程拉起，pid 4061250，:8090 带流量）。conv-tier 333.8 GiB 全部挂回（0 missing）。
- 切换后首 5 min done 行：n=39 queue **p50=10 ms / p90=2.34 s / max=20.2 s**；
  0 panic；warm 32 K+38 K cached 复用生效（26.3 GB/s prefill）。
- 受控 h2 探针复跑（big 71 K 冷 + 1 s 后 small 11.9 K）：small queue **20.2 s**
  （对照车道 F 臂 293 s / G 臂 78 s 同型；生产 6 卡步更快，与 16384 步顶一致），
  big prefill 48.4 s @ 26.3 GB/s 无异常放大。判：**把手在生产形态按预期咬合**。
- 后续观察判据：夜间真实冷风暴的 queue max（目标 <50 s）、冷 prefill 完成时间、0 panic；
  若晨间流量高峰 p90 仍 <5 s 则保留该 argv 为生产常态。

### §十四·附2 生产重启运维补记：ADMIN key 注入（2026-12-28 02:55 CST）

- 面板 403 根因：boot 未设 `LEGION_ADMIN_KEY`。admin 路由在空 key 时只答 loopback
  （`src/server/middleware/auth.rs` decide 分支），远端浏览器即 403。
- 修复口径：重启时 env 注入 `LEGION_ADMIN_KEY` = `LEGION_API_KEY` = API key；
  面板 Bearer 即 admin key（`x-admin-key` 头无效，只认 Bearer）。
- 当前生产：pid 4091348（bin-1227i `dd0eb96c`），:8090，
  日志 `/data/work/legion/logs/legion-6-20261228-0247-admin.log`，
  pidfile `/tmp/prod-pid-cap16k`，argv 模板 `/tmp/argv-prod-1228cap.nul`
  （88 args，含 `--long-lent-step-cap 16384 --prefill-slots 2`；key 不进 argv，走 env）。
- 拉起配方：python3.11 `Popen(["setsid"] + argv)`，env 加
  `CUDA_VISIBLE_DEVICES=0,1,2,5,6,7` + 双 key；boot ≈2 min。
- 事故教训：**先 SIGTERM 旧进程、后启动脚本语法错误 → 生产裸奔 ~3 min**。
  纪律：改生产启动脚本必须先 `python3 -m py_compile`/语法验证，确认新进程 ALIVE 后再杀旧进程。

## §十五 PP 串行形态与低并发单流 TG 的机制取证（2026-12-28 晨，代码审计 + 生产 0247-admin boot 复盘 + dev GPU3/4 车道 A/B 进行中）

用户两问：(1) 为什么必须所有 prefill 结束 TG 才提速，且聚合 <100；(2) 低并发时单流 TG 也很慢，是否调度缺口。

**结论先行**：(1) 是 dataflow 整步形态的设计使然（riders 在 lend 内延迟≈整步），不是 bug；(2) 主要是深窗 KV 每 token 字节（17-25 GB/tok）把单流压在带宽上限附近，roofline 已 57-70%，调度不是该症状的第一约束——但"decode 步里 prefill 完全停、prefill 步里 decode 每步只 +1 tok"的半双工结构确实压低了低并发 wall time，尾段 overlap 改造点在代码里可指认。

### 15.1 步构造语义（lm.rs / pipe.rs，bin-1227i 行为）

- 每个 step 是一个混合批：decode 组恒在首位 + 至多 2 个 prompt chunk（`lm.rs:13311-13317`）；decode 行每步推进，从不被跳过。
- 跨 stage 分组流水线（`--pipeline-groups 2` 的 round 级并发）**只在 `prefilling.is_empty() && !lent` 时存在**（`lm/pipe.rs:145`）。长 prompt 在读 ⇒ groups 排空 ⇒ 整步形态。这就是"PP 全结束 TG 才快"的第一因。
- 反向也成立：group round 只跑 decode 组（`exec/pipe.rs:412` Kind::Decode），新 prompt 到达即 drain 切回整步——prefill 与 decode 是半双工，不存在"decode 步顺带推进 prefill"（`split_batches` 默认关，argv 未开）。

### 15.2 整步内的乘算损失（波前数学）

- 波前真并发存在（round r stage s 算 chunk r−s，`exec.rs:4024-4028`），占空比 = M/(M+S−1)。
- 生产实际值被两处钳制：`--long-lent-step-cap 16384` + `micro_per_stage=2.0` 默认 ⇒ want=⌈16384/12⌉=1366 → MIN_MICRO=2048 抬底 ⇒ **micro=2048、M=8、S=6 ⇒ 占空比 61.5%**（rider 头 chunk 后 64.3%）。38% 的 stage-时间被 fill/drain 空窗吃掉——即"GPU 轮流干活、闲置算力大"的定量构成。
- riders 机制（`exec.rs:4908-4920`）让 decode 行排最前，但 logits 要等 6 stage 全 drain ⇒ lend 内 warm 会话每步只 +1 token、延迟≈整步。聚合 = n/step_time，被步时长压着不乘算。
- `--long-dataflow` 已在消灭 rounds 同步空窗（首 stage host 后闲置 ~20 ms/round 的对策），MAILBOX=2；它不解决 fill/drain 与半双工。

### 15.3 低并发单流 TG：字节账本

- 专家侧每 token 字节 home/lent 结构不变（`TieredLayer::read` 按 pass 去重 distinct experts，`experts.rs:995-1029`）；乘数在深窗 KV：full-attention 层每 token 读全部历史（`traffic.rs:14-24`）。
- 生产证据（0247-admin boot，id=350）：window≈188K 会话 2526 tok decode，**24.8 GB/token、621 GB/s、roofline 69.5%、18.8 tok/s**；61 个 lent 风暴窗（3497 s）内 decode>32tok 行 p50=38.4（n=8）、窗外 p50=24.4（n=371）。
- 判读：窗外含短窗（6.8 GB/tok 档）拉高均值、风暴内混排归因偏斜（Q4 类）——两个方向的数字都不能反驳"深窗单流已在带宽线附近"。单流 18-25 不是调度欠速，是窗宽×KvRates 的物理账。降窗（sliding/QSA 深窗裁剪）或 KV 分片才是乘算把手，调度层能拿的是 15.4。

### 15.4 把手与 A/B（dev GPU3/4 车道 :8147，bin-w2b）

| 把手 | 机制位置 | 预期 | 状态 |
|---|---|---|---|
| `--prefill-chunk 4096`（默认 512） | 每 chunk 专家重复读 ×1 → ×1/8 | PP model-rate ×1.5-2（上游 GB10 实测 ~2× 注记） | **终裁：冷吞吐持平（同规模 cold-150 双臂直比：chunk4096 110964 tok/565.3 s = 196.3 vs chunk512 110975 tok/557.9 s = 198.9 tok/s，Δ −1.3%）**。机制：车道 host→device link 4.2-5.2 GB/s 主导 prefill，chunk↑省的是每 chunk 专家重复读（28.3→39.2 MB/tok 反向增大 distinct 集），两效应在传输主导形态下相消。生产岛内 NVLink 专家读便宜，chunk↑ 同样难有乘算——**该票在生产路径裁定不调** |
| 尾段 restore 提前 | `lm.rs:10725` `prefilling.is_empty()` → lead 剩余 ≤ k×micro 即预发起 restore/refill，最后几个 micro 与 refill 拷贝重叠 | PP→TG 接缝 10-70 s 回填移出首窗关键路径（refill 线程/TailGate/step_unlent 数据通路已存在） | **设计完成，实施暂缓（本轮代码核实）**：提前 restore 翻 `lent=false` 后，剩余 lead chunks 转入 unlent 路径——`experts_step_unlent` 仅在 `!lent && wait_refill_at_admit`（长 lend 恒真，`lm.rs:13737`）时同步吃 refill，且 `long_micro_cap` 的步缓冲 VRAM 记账按 lend 形态的剩余 tail 计；naive 提前会把重叠变成串行回填等待 + KV tail 压力面。收益成立需"先启 refill、后翻 lent"的分离式 restore 变体，排在层 2 轮转窗之后再议 |
| `--pipeline-auto` | micro 自适应（现被 cap 钳死 61.5% 占空比） | 占空比向 M/(M+S−1) 的 M↑ 走 | 车道顺带臂 |
| `split_batches`（decode 批切 per-stage 并发） | 半双工的例外通道 | 低并发 PP 期间 decode 聚合 ×2 上限 | 默认关，风险=bit 分叉面，车道先验 |

- 车道注意：GPU3/4 外置板无 NVLink、conv-disk 64GiB、2 卡 vs 生产 6 卡——A/B 只读 chunk 因子的**相对**差，绝对值不可迁移。
- bit 口径：chunk 改变步边界，greedy 可分叉（同 `--long-pipeline-micro` 接受项）。
- prefill 深度成本曲线（预算模型输入，chunk512 冷 boot 两点）：0→81405 tok 均值 197.5 tok/s、0→110975 tok 均值 198.9 tok/s ⇒ 隐含边际 81k→111k ≈ 203 tok/s——链路主导形态下 prefill 成本对窗宽**近线性**，未见注意力 FLOPs 的超线性悬崖（权重搬运项主导）。早前单 boot 复测的 178.3 tok/s 是 radix 回放 warm-tail 样本（含 state 提交干扰），不入账。

### 15.5 已排除

- "61.5% 占空比 = PP 全串行"——错，波前真并发存在，缺的是 fill/drain 与乘算系数。
- "单流 TG 慢 = 调度器饿它"——深窗行 roofline 57-70% 打脸；短窗行 p50 38+ 也打脸。
- 带宽/链路/专家命中率/conv-tier（沿用 §十三 排除项，本 boot 无回归）。

## 十六、W2 轮转窗（`--prefill-round-robin`）终裁：判负（2026-12-28，dev GPU3/4 车道 :8148，bin-1229c）

**夹具教训（先钉口径）**：首版 `/tmp/rr-storm.py` 把 salt 放在 prompt 尾部，四条请求共享同一
20032-token 前缀 → 两条命中 cached_tokens=20032 直接排队，**不是四路独立冷**，两臂数据作废。
修正 = salt 前置（`("Salt %s variant %d unique seed %d.\n")+FILLER+尾部`），验收 = done 行
`cached_tokens=0` 四条全冷。**臂间必须换 salt 且清 conv-disk**：未清盘的 rr 臂跑出 834.9 s 假象
（旧车道 + 上一轮 uniform 风暴的冷层残留），清盘 + 全新车道后同臂 519.6 s——该离群值归因状态污染，不入账。

### 16.1 四组数据（fresh lane + 清 conv-tier，每臂独立 salt）

用例 A：4×20K 独立冷（各 pt≈20072-20076，cached=0，n=1）

| 臂 | wall s | 完成时间 s | 平均完成时间 s | 离散度(max−min) |
|---|---|---|---|---|
| base | 411.3 | 305.4 / 396.3 / 411.2 / 411.3 | 381.1 | 105.9 |
| rr | 419.3 (+1.9%) | 372.8 / 404.6 / 419.2 / 419.3 | 404.0 (+6.0%) | 46.5 (−56.1%) |

用例 B：1×40K + 3×20K 独立冷（总 100304 tok，n=2 双臂，样本间 Δ<1%）

| 臂 | wall s | 平均完成时间 s | 离散度 | prefill-seconds 合计 |
|---|---|---|---|---|
| base r1 / r2 | 513.7 / 514.8 | 430.0 / 430.6 | 209.0 / 210.6 | 824.0 / 824.8 |
| rr r2 / r3 | 519.6 / 523.1 (+1.4%) | 465.7 / 468.7 (+8.6%) | 145.8 / 147.5 (−30.1%) | 965.3 / 971.9 (+17.8%) |

### 16.2 判读

- **判据不成立**：立票判据是"冷风暴窗内最大单请求完成时间下降且聚合不降"。实测两用例的
  max 完成时间都**微升**（+1.9% / +1.4%），聚合 prefill 效率**下降 15%**（同 token 量多付
  17.8% prefill-seconds：rr r1/r2 965.3/971.9 vs base 824.0/824.8 ⇒ 103.0 vs 121.6 tok/prefill-s）。
- rr 实际买到的是**中段公平**：完成时间离散度 −30%（B）/ −56%（A），即中间请求不再被长窗压到
  最后；代价是**平均完成时间 +6~9%** 与 prefill 吞吐效率 −15%。
- 机制：`rotate_left` 每步轮转把步时间摊给每个在飞窗，切换次数×每步固定成本（窗头定型、KV 块
  映射/residency、host 等待）随在飞窗数乘算，而窗越薄单位时间推进越少——B 用例里晚启动请求的
  prefill 速率被摊薄到 100 tok/s 以下（base 同位请求 137-165 tok/s）。
- **结论：轮转不解决"多个长冷窗口一起卡死"**。尾部由"同时在飞的深窗数是否超出承载力"决定，
  不在步序里。`--prefill-round-robin` 判负，不并入生产。
- 把手转 §六-2 的**冷风暴动态 admission**：以"可测量最大深窗承载力（窗宽×在飞窗数）"为预设，
   admission 决策目标 = 总体 wall time 最优且尾部分位不触超时阈；与"多个冷窗串行出结果优于同时
  卡死"的直觉一致，且本次数据直接支持（base 的串行度更高 → 平均完成时间更低、离散更大但尾部不差）。

## 十七、深窗承载力实测曲线（2026-12-28 夜，dev GPU3/4 车道 :8148，bin-1229c，`--prefill-slots` 单变量）

**目的**：把"可测量的最大深窗承载力"从直觉变成曲线，给 §六-2 的动态 admission 提供标定基数。
**夹具**：4×20K 独立冷（salt 前置，`cached_tokens=0` 四条全冷，总 80299 tok），每臂 fresh lane +
`rm -rf convsmoke-rr` + 独立 salt，**只变 `--prefill-slots`**（1/2/3/4），其余 argv 逐字一致。

| slots | wall s | 四条完成时间 s | 平均完成 s | 离散度 | Σprefill-seconds | 聚合 tok/墙钟s | 最大 queue s |
|---|---|---|---|---|---|---|---|
| 1 | 481.2 | 317.1 / 439.3 / 481.0 / 481.2 | 429.7 | 164.1 | 471.8 | 166.9 | 350.0 |
| 2 | 411.3 | 305.4 / 396.3 / 411.2 / 411.3 | 381.1 | 105.9 | 722.2 | 195.2 | 214.0 |
| 3 | 410.7 | 304.1 / 319.5 / 410.5 / 410.7 | 361.2 | 106.6 | 832.8 | 195.5 | 121.5 |
| 4 | 410.5 | 304.7 / 395.5 / 410.4 / 410.5 | 380.3 | 105.8 | 1054.6 | 195.6 | 1.0 |

### 17.1 三条硬结论

1. **深窗 prefill 是单服务台饱和资源，并行增益 ≈ 1.17×**。聚合吞吐从 slots=1 的 166.9 tok/墙钟s
   抬到 slots=2 的 195.2 后**彻底压平**（195.2 / 195.5 / 195.6，三点差 < 0.25%）。wall time 同样压平
   （411.3 / 410.7 / 410.5，差 < 0.2%）。即：**在飞深窗数从 2 加到 4 买不到任何 wall time**，
   承载力上限由聚合速率 C ≈ 195 tok/s（本形态：2 卡 V100、4×20K 全冷）决定，不由 slots 数决定。
2. **并发不乘算的直接证据 = 完成时间阶梯**。slots=4 臂四个窗口的 prefill_seconds 依次
   121.2 / 212.3 / 320.0 / 401.1 s，而独占（queue_ms≈0 且无竞争）单窗仅需 121.2 s（165.7 tok/s）。
   第 n 个并发窗的边际代价 +91.1 / +107.7 / +81.1 s——这是共享饱和服务台被按份额摊薄的形状，
   与"GPU 数翻倍→吞吐翻倍"的张量并行直觉相反。
3. **`queue_ms` 不能当作超时风险代理**。slots=4 时四条请求 queue_ms 全部 ≈ 1 ms（立即被 admit），
   但最后一条仍在 410.5 s 才完成；slots=1 时最后一条 queue_ms = 350 s。两种形态下"客户端等待"
   几乎相同，指标却一个是排队、一个是 prefill。**admission 的可观测目标必须是预测完成时间
   `E[completion] ≈ (Σ在飞剩余 token + 自身 token) / C`**，而不是队列长度。

### 17.2 对设计的约束（写死，供 §六-2 落地引用）

- **不需要固定 slots 常量**：承载力应以速率 C 为标定单位，slots 只作为 C 的离散步进上限。
  生产现值 `--prefill-slots 2` 恰落在曲线拐点，**无需改动**（本曲线是对其的经验确认，非回归）。
- **削减总量优于加并发**：wall ≈ 总 token / C。要缩短 wall 只能动分子（#598 resume-prefix 预填、
  conv-tier hydrate 少重算）或抬高 C（回填预算/带宽 overlap），加 slots 已被证否。
- **排序优于时间片**：Σwork 固定时最小化平均完成时间 = shortest-remaining-processing-time 序；
  §十六 的 rr（时间片摊薄）已判负，本曲线进一步说明摊薄不改变 wall、只重排尾部。
- **待补测**：① C 对窗宽的函数（10K/40K/80K 各一点，检验 C 是否为常数还是随 KV 驻留衰减）；
  ② 生产 6 卡形态的 C_prod（带真实流量下由 `/v1/stats` 聚合口径反推），用于把 admission 阈
  从车道值换成生产值。

### 17.3 待补测①离线解（12-29，生产历史 `request done` 全量复算：cached<2% 判真冷、ct≤64、净计算 token/带）

| 带宽（净 tok） | n | med tok/s | p25 | p75 |
|---|---|---|---|---|
| 8-15K | 4 | 490 | 402 | 527 |
| 15-30K | 2 | 989 | 867 | 989 |
| 30-50K | 80 | 822 | 793 | 989 |
| 50-90K | 23 | 965 | 788 | 1018 |
| 90-150K | 16 | 1043 | 680 | 1092 |
| 150K+ | 1 | 514 | — | — |

结论：**C 在生产 6 卡形态下对窗宽近似常数**（30K-150K 各带 med 822→1043 无衰减趋势；带内 p25 聚在 680-800，即最差竞争情形贴着 §18.2 的 C_prod=720 全冷标定，med>p25 的抬升是混流中 co-runner 少时的加速上界而非窗宽效应）。"随 KV 驻留增长而衰减"的假设不成立——admission 阈可用**单一常数 C≈720-900 tok/s（生产口径，保守取 p25）**，无需窗宽修正项。小样本带（8-15K n=4、15-30K n=2、150K+ n=1）仅作方向参考。注意 8-15K 带 med 490 偏低：该带多为浅窗，受 revive/hydrate 常数税占比放大，不是纯读入速率——admission 若含浅窗需另计税项（与 §18.5 暖路 4.2 s 税同源）。

## 十八、生产风暴拆解与 C_prod 标定（2026-12-29，boot pid 215745 / bin-1229c / `d2717860`，纯离线复算 `/tmp/hist.json` 804 快照 + 45–240 s 增量采样）

### 18.1 饿死形态的触发条件（钉死）

600 s 风暴窗（16:36–17:46Z）按步率切片：

- `prefilling==0` 的 394 拍：decode 步率 med **70 步/s**（gen 同率，1 tok/步无草）；
- `prefilling≥1` 的 409 拍：decode 步率 med **0**——**decode 全停，100% 伴随 prefill 在场**；
- 饿死拍内 hydrate/disk_read 增量全零（hyd_idle 515/515）——饿死不是 I/O 在抢，是**借出步序列本身排他**（`lent && !lent_short` 连续占步）；
- held 438/512 GiB 满态但 cap 未触发新驱逐（revive_aborts=0）。

**触发条件修正（复核后，替换本段早先"在飞借出窗数 ≥2"的表述）**：对 21 个 ≥3 s 冻结段逐一取"恢复拍"（`engine.steps` 首次重新前进的快照）做归因，得到决定性形态——

- 20/21 段在恢复拍恰好提交 **Δprefill.steps = 1**（第 21 段截尾于窗口末尾）：整段冻结 = **一个尚未记账的巨型 prefill 步正在进行**；
- 冻结段墙钟与 `prefill.device_seconds` 跳变一一对应（18.9→19.4 s、22.0→22.4 s、21.0→22.2 s …全列吻合），同期 `decode.device_seconds` Δ≤0.03 s——decode 不是慢，是**整段未被调度**；
- 步 token 分布 p50=422、p90=8214、**max=16381**，≥8192 的大步 15/73——max 即 `--long-lent-step-cap 16384` 的封顶值；一步 16K token ÷ C_prod≈720 tok/s ⇒ **13–22 s 设备时间独占步循环**；
- 60.1% 的快照拍 `engine.steps` 无前进；其中冻结段内 `prefilling` 计数为 0 或 1 的比比皆是（112 s 冻结发生在 prefilling==0 拍——大步在进时请求尚未计入 prefilling 水位）。**"≥2 窗"是多窗聚集时计数抖动的观测伪影，不是必要条件**；冻结段中大量样本 pf_ing=1、dec=3 恒定（单窗即致整段冻结）。
- GPU 侧排除死锁：冻结拍 6 卡 `sm_busy_pct` 在 64–100% 间逐卡轮转推进——引擎活着，在算大步。

→ 结论：**单个 lent 长窗的大步（步宽由 `--long-lent-step-cap` 决定）就是饿死量子**；帽值即最大 decode 停顿上界。W1 把 cap 16384→8192 直接把这上界砍半（22 s→11 s），无需依赖"≥2 窗"自动触发；自动触发规则仍保留为二阶选项（触发变量应改为"存在在进 lent 大步"而非 `lent_inflight>=2`）。§十七单窗 -15% 与本结论不矛盾：240 s 实测窗的步宽在 cap 生效前按短窗路径切片，而 hist 风暴窗全部是撞帽大步。

### 18.2 C_prod（生产 6 卡全冷深窗速率）

boot 真冷长尾（§tg-step-rate 记录，同 boot）：

| 请求 | 窗口 | 速率 |
|---|---|---|
| 1765 | 154.2 s | **720 tok/s**（全冷下界） |
| 1785 | 90.6 s | 1389 tok/s |
| 1796 | 47.3 s | 2792 tok/s |
| 1769 / 1768 | 29.1 / 28.6 s | 5923 / 6379 tok/s |

速率阶梯 = prefix 命中深度差（后窗吃 conv-disk/prefix 缓存），**全冷服务台 C_prod ≈ 720 tok/s**（vs 2 卡车道 §十七 195，×3.7≈卡的 3× + NVLink 双岛增益）。admission 预测公式的系数落位：`E[completion] ≈ (Σ在飞剩余 + 自身)/720`，风暴聚集（n≥2）时按份额摊薄为 `C/n`——与 hist 观察一致（409 拍全冷期 decode 步率 0 ⇒ prefill 步全额占池）。

### 18.3 ④（MTP gated-depth）收益收窄

本 boot 单流深窗（pt 132–214K）decode 45–180 s 采样内 `spec.drafted` Δ0——**C=1 深窗成本模型也停草**，非仅 C≥2 门停。与 `adaptive_settings.rs:142` 注释自测一致（qwen4exp MTP 32–131K decode 约 -2–3%）。含义：把 MTP 纳入 gated_depth 语义的理论收益只剩**浅窗段**（<32K），深窗乘算把手仍是字节/步率结构，不是草稿。上游 issue 草稿（`2d20a418`）保留但优先级降档。

### 18.4 对 §六排期的修订

- W1 定性由 18.1 修正版升级：饿死量子是**单个撞帽 lent 大步**（非 ≥2 窗聚集），cap 值直接等于最大 decode 停顿上界——16384→8192 即停顿上界 22→11 s，是**常数级把手而非阈值开关**；自动触发规则保留为二阶选项（变量改为"在进 lent 大步存在"）。帽值最终拍板仍走生产 A/B（判据见 18.5 尾注），`--long-lent-step-cap` 已有 CLI，W1 剩活只有 bootfacts 记录与默认值。
- W2 旋转的 makespan 中性再获实证：prefilling≥1 拍 decode 全停 = 当前序本来就是串行服务台；旋转只换尾部分布。
- R1（resume 即预填）靶子不变：本 boot revive/回填仍见 hydrate 峰值（disk_read boot 累计 6.6 TB / 6.6 h ≈ 278 MB/s 均速）。
- 待补测 ①（C 对窗宽）继续等 dev 归还；②已由 18.2 完成。

### 18.5 全 boot 逐请求 wall-time 归因（1382 条 `request done`，`/data/work/legion/logs/legion-6-20261228-181938-argv-prod-1228.log`）

以墙钟占比分解（`seconds = prefill + decode + queue + hydrate + preempt`，ms 字段已折算）：

| 分量 | 占比 | 备注 |
|---|---|---|
| prefill | **16.3 %**（15 882 s） | 集中在 52 条冷窗（uncached>20 K）：7 680 s |
| decode | **~81 %**（79 003 s 暖路 + 冷路余量） | 暖路 med wall 26.9 s / prefill med 3.5 s |
| queue | 2.1 %（2 026 s） | p50 22 ms 正常，尾部集中在风暴段 |
| hydrate | 0.2 %（231 s，max 106 s） | 非瓶颈，与 18.1"冻结非 I/O"一致 |
| preempt | 0 % | 未启用抢占 |

冷/暖二分：冷 n=52 占 18.7 % 墙钟（wall med 323 s / p90 740 s）；warm-miss n=1330 占 81.3 %。**单条冷窗中位吃掉 143 s 纯 prefill 设备时间**——按 18.1，它是以 ~14–22 s/步的大步量子分期支付的，同期 2–3 条暖流 decode 整段冻结。

decode 时间按请求生命周期均速分桶（`decode_tok_s`，n=1377）：

| 桶 | n | 占 decode 总时长 |
|---|---|---|
| <5 tok/s | 88 | **26.9 %** |
| 5–15 | 440 | **42.4 %** |
| 15–25 | 538 | 23.4 % |
| 25+ | 311 | 7.3 % |

**69.3 % 的 decode 时间花在 <15 tok/s**，而纯 decode 底（无并发冷窗）为 ~25 tok/s（§十七）——即墙时间的主要损耗不是"每 token 带宽成本"，而是被大步量子切碎后的等待。boot 聚合 decode 仅 **11.9 tok/s**（完成 token 总和 ÷ decode 时长总和）。

W1 A/B 判据（待授权，生产 `--long-lent-step-cap 8192` 单变量）：① hist 口径"engine.steps Δ0 且 ≥3 s"段总时长占比 50 %→≤25 %；② decode 时间 <5 tok/s 桶占比 26.9 %→显著回落；③ boot 聚合 decode 11.9→≥18 tok/s；④ 冷窗 prefill_seconds 总量基本不变（makespan 中性，尾部分布改善）。

**W1 A/B 实测（12-29，受控风暴 abcap-storm-v3，dec≥2 并发窗口径，bin-1229d 单变量）**：cap=16384 臂饿死段 55.6 %（≥3 s，top 单段 22 s）→ cap=8192 臂 39.8 %（top 单段 14 s），判据①方向成立但未达 ≤25 % 目标线（受控风暴内并发密度高于日常，残余饿死来自轮转窗本体未修，即层 2 主体工程）；判据④呈预期反向——并发 4 冷窗 makespan A 229-231 s vs B 304-316 s，cap 减半以冷窗墙钟换取暖流饿死段减半。综合裁决：**8192 保留**（暖尾 wall time 直接受益：受控探针 wall 长尾 216.7/180.4/142.9 s → ≤14.2 s；判据②③待真实流量 12 h+ 复采确认）。执行记录见 `docs/dash-1227-sync-note.md` 同步结果 4。

### 18.6 冷窗并发 vs 串行的 wall-time 结算（12-29，12-28 用户问题"多冷窗同处理是否更优"的定量回答；纯离线，数据源 = §18.2 C_prod + abcap3 双臂日志）

先钉死 cap 的语义边界（`src/engine/lm.rs` 的 `LongPrompts::with_lent_step_cap` / `lent_budget`，d3532035 复核）：`--long-lent-step-cap` 只封顶 **lent 步**（有 co-running decode 行时借缓存的步，`planned.min(cap)`），**lone prompt 的 `--long-alone-tokens 32768` 大步与 `--long-batch-tokens` 均不受影响**（doc 注释原文 "leaving the long steps' sizes and the lone prompt's steps as configured"）。由此：

1. **seqcold 双臂差（48.3 vs 107.4 s）与 cap 非直接关系，但非"cap 不参与"**。源码（`with_lent_step_cap` doc 注释）只说明 lone prompt 的**步尺寸**不被 cap 封顶；lone 窗读入时缓存并未 lend，其每步仍付热专家 staging，且与同期共存的暖流**争同一份 VRAM 专家驻留与带宽**——cap 减半使 co-runner 的 lend 循环更频繁，lone 窗在竞争中减速。分解：A 臂 pre=46.7 s（886 tok/s）、B 臂 pre=57.5 s（710 tok/s，恰为 C_prod）；decode 段 A 1.6 s vs B 49.9 s（B 的 32 tok 几乎全程排在 4 个并发冷窗之后，属调度队列效应）。两臂 boot 前流量状态无法完全对齐，**该差异列为待复核项而非已解释**，裁决不依赖 seqcold 单点，依赖 4 窗 makespan 与暖尾（判据①④）。
2. **冷 prefill 吞吐上限与并发无关**。§18.2 标定 C_prod ≈ 720 tok/s（带宽受限的全冷速率）。4×40822 tok = 163288 tok 的理论串行使完时间 = 163288/720 ≈ **227 s**。实测 A 臂（cap 16384）并发 makespan 229-231 s ≈ 理论值——并发既没加速也没显著额外损耗；B 臂（cap 8192）304-316 s = 理论值 +34 %，即 cap 减半让每个冷窗多付 lend/restore 对的开销（这正是 cap 的设计代价，doc 注释 "at the price of more lend/restore pairs"）。
3. **裁决：并发冷窗的价值不在 prefill 吞吐（那是零和），在 decode 行的插空权与公平性**。单窗独占（串行 admit）时冷窗总墙钟最短（227 s 下界）；但生产混流下串行 admit 会把 decode 饿死成连续 30-220 s 的大段（§18.1 的 megastep 形态），warm 请求 wall time 反而爆炸。多窗并发 + 小步 cap 让每 8K 冷 tok 后必出一步 decode 间隙——受控风暴实测暖探针 wall ≤14.2 s vs 串行大步形态 216.7 s。
4. **对 §XVII-3 承载力预设方案的直接输入**：最大深窗承载力应表达为 `C_prod × 可容忍饿死占比` 的函数而非固定 slots 数——无 co-running decode 时 admit 应退化为 lone 大步（吃满 32768，最快清窗）；有 decode 行时按 cap 小步轮转、并发窗数上限 = 使"每窗 lend/restore 开销总和 ≤ 带宽余量"的最大值（8192 臂数据给出每窗开销 ~+19 %/cap-减半的经验系数）。动态调度规则可落为：`inflight_cold × marginal_cost(inflight) ≤ budget(1 - starve_share_target)`，全部项可由 `/v1/stats` 现量测得。

### 18.7 PP↔TG 双向 overlap 的上游机制盘点与裁决（12-29，用户建议"PP 阶段提前为 TG 筹备数据，或相反"；纯离线核对 d3532035 源码 + 生产 argv）

**方向一（PP→TG 筹备）：上游已占，且大部分已在生产默认生效**。逐项核对：

1. **MTP 头专家跨冷窗保留（#697，已随 bin-1229e 上产）**：冷 prefill 期间不再把 decode/MTP 热路径的专家从 VRAM 驱逐，冷窗结束后暖流免回填直接恢复——即"PP 期间为 TG 保住数据"。E 臂读数（4.6-5.3 GB/tok、暖路 prefill 税 med 0.82 s）就是它的兑现值，该方向主要收益已收割。
2. **`--prefill-staging`（serve.rs:547，默认 true，生产 argv 未显式关闭=已启用）**：长 prompt 借走专家缓存 VRAM 期间，每层专家经 DMA 先 staged 再 matmul，缓存后台 refill——**修正交接清单"生产无 staging 旗标"的误读**：旗标缺省即 true。配套 `--prefill-ring` 默认 2（PREFILL_RING，mod.rs:247；旗标文档实测 2/4 V100 上 3、4 环不更快，"每份拷贝已在前一层计算内完成"）；`--prefill-stage-pieces` 默认 0（分片边拷边算，文档口径 4×V100 + long pipeline 下拷贝已先于 matmul 完成、无可测增益）；`--prefill-staging-reuse` 默认 true（staging 缓冲跨长窗复用，省 100-150 ms/窗）。即 **PP 内部的拷贝/计算 overlap 环已转**，pieces/peer-stage（`--prefill-peer-stage`，NVLink 静态 peer 拉双链路 ~135 GB/s，Project Maya 机制）是两处已在上游文档标注"当前形态无增益/未启用"的微调旋钮，属低优先候选票，非缺口。
3. **`--glm-prefetch`（ep_prefetch.rs，#745）**：host→VRAM 的 L+1 层预测预取环，**形态绑定 GLM `--glm-parallel-decode`**（serve.rs:1442 `ep_prefetch: 0`），面向"每层链路空转期搬运下一层 miss"的 EP 布局；QFN 生产是 PP+cache-lend 形态，冷窗已按层整段 staging（第 2 项），机制重叠且不适配——**不引入**。

**方向二（TG→PP 筹备）：上游无对应机制 = 我们的 C 票**。decode（暖窗）期提前把下一条冷 prompt 缺失的 host→staging KV/权重搬运下发（深窗 §阶段2 的 staging 环预取）。现状核对：核内页预取（#689 d512/verify_prefetch）只覆盖设备侧页表，不含 host→VRAM 方向；冷窗读带宽 C_prod≈720 tok/s × ~30-40 GB 窗级 KV 搬运 = 单窗百秒级，若暖窗步间有 24-26 % 的 roofline 余量可挪用，理论遮蔽上限可观——这正是 §18.6 承载力规则中 `marginal_cost` 想压缩的分量。C 票保持为层 2 主体工程（阶段 2），门禁 same-bits→三门禁→deepprobe 不变。

**裁决**：用户建议的两个方向，一侧已由上游机制（#697 + 默认 prefill-staging 环）在生产兑现、剩余旋钮（pieces/peer-stage/ring>2）为低优先微调；另一侧（TG→PP 预取）确认上游无现成件，维持 C 票立项。**无需新造机制**；本票净产出是对生产 argv 缺省值的澄清（staging 已开）与三项旋钮的适用性排除。

## 八、1230 boot 复核与把手重排（2026-12-30，无卡分析）

**并发-聚合曲线重测（concH.py，decode 区间重叠法，H n=320 / G n=1383）**：

| c | H single-tg p50 | H est-agg | G single-tg p50 | G est-agg |
|---|---|---|---|---|
| 1 | 29.9 | 29.9 | 41.4 | 41.4 |
| 2 | 28.5 | 57.0 | 28.5 | 57.0 |
| 3 | 25.8 | 77.5 | 25.1 | 75.3 |
| 4 | 21.6 | 86.4 | 23.6 | 94.4 |
| 5 | 22.6 | 113.0 | 19.8 | 99.0 |
| 6 | 21.2 | 127.2 | 17.2 | 103.4 |
| 7 | 16.4 | 115.1 | 15.2 | 106.2 |
| 8 | 14.1 | 112.9 | 17.1 | 136.5 |
| 9+ | 9.2 | 82.6 | 14.6 | 131.8 |

**修正一（重要）**："聚合完全不乘算"是 2s 采样窗与低并发窗的口径偏差。重叠期估计显示 c≤6
乘算部分成立（H 29.9→127.2 ≈ 4.2×；G c8 136.5 ≈ 3.3×），塌缩发生在 c7+（H）——把手目标从
"从 0 造乘算"改为"把乘算区从 c6 推到 c9+、抬高饱和点"。
**修正二**：W1 帽已 dev 判负（§七）；上游已带 `--prefill-round-robin`（lm.rs:2589/11629，
默认 off，生产未开）——**W2 旋转 = 现成旗标，不是新代码**，直接改变多借出窗间的公平性。
**修正三**：§三证据 1 的"字节池封顶 40 tok/s 深窗池"预测与 c≤6 127 tok/s 不符——封顶对
浅/暖行混合流不适用（暖行 per-row 6.7 GB/tok 而非 5.0 GB/tok 深窗口径），仅约束冷风暴窗。

**把手重排（新证据 → 新优先级）**：
1. **W2 旗标开臂 A/B（零代码）**：`--prefill-round-robin` 进生产需 bit 注意——注释明言
   "仅当单 prompt prefill 时 greedy 同"；多槽下 chunk 边界变→非 bit 中性，须按帽<微块同流程
   过质量门。收益预期：冷风暴窗内最大单请求等待 Σ→~t_max（超时整形），c7+ 谷值抬升。
2. **R1 resume 预填（代码票，靶 3.9 s 暖税）**：hydrate 已 ~0，税=尾重验证带宽效率 46 vs
   396 GB/s 缺口；R1 只吃其中回填分量，剩余是重扫本身（需 #598 方向 b 或 resident 定档）。
3. **c9+ 塌缩根因小票**：H c9 单流 9.2（n=50，集中在冷 expert cache boot 早期）vs G c9 14.6
   （n=182，稳态）——需按 boot 阶段分层复测剔除暖机伪影后重判。

**工具**：`/data/work/legion/concH.py <log>`（本地源 /tmp/concH_remote.py）。

## 十、稳态复测与冷窗密度裁决（2026-12-30 午后，无卡，bin-1230 boot 2-3.5h）

**修正四（c9+ 塌缩 = 暖机伪影）**：concH H 全窗 c9 单流 p50 9.2（n=50）集中在 boot 0-60min
（冷 expert cache + profile 暖机期）。按 boot 阶段分层后：60-120min c6-8 tg p50 23.5 /
c9-12 28.7；120min+ c6-8 23.4 / c9-12 16.3（n 小）。稳态乘算区自然延到 c12±，无 1224 时代
-0.09/流 的塌缩斜率。**证据链**：切后 14-19min 观察到的"4 流 2-6"同属暖机窗。判据补条：
并发曲线裁决必须 ≥60min uptime 分层，boot 早期样本一律剔除。

**修正五（冷窗重叠密度低）**：coldoverlap.py（cached<50% 且 prefill>20s 区间重叠）：
H boot 11 条冷窗、2 对重叠、182 s，占 boot span 2.8%；queue p50 12ms / p90 0.94s。
W2 旋转旗标（--prefill-round-robin）的收益定位收窄为**冷风暴尾部整形**（防集体超时），
不是常态吞吐；开臂 A/B 优先级降到 R1 之后。

**把手终排（稳态证据版）**：
1. **R1 resume 预填 + 暖税重扫**（单流 tg 主靶）：暖路税 p50 3.9s 中尾重验证带宽效率
   46 vs 396 GB/s（8.6× 缺口）是"纯 tg 请求 wall time 也高"的直接原因。R1 吃回填分量；
   重扫本体需 #598 方向 b（lend 门放宽）或 resident 定档——立项拆解进行中。
2. **承载力规则 W3**：乘算区 c≤12 成立意味着 slots 并发上界比旧口径宽松；StepModel 的
   marginal_cost 输入改用稳态分层曲线（本 §）。
3. **W2 旗标**：保留为冷风暴预案（带质量门），常态不开。
4. c12+ 深并发与风暴窗复测：待真实高峰流量日（夜间授权窗）用 concH.py 按 §九 判据重跑。

**工具**：/data/work/legion/coldoverlap.py（本地源 /tmp/coldoverlap_remote.py）。

## 十一、秒级共存采样与 tok/step 实锤（2026-12-30 午后，无卡，bin-1230 boot 2.5-4h）

**方法**：`/data/work/legion/ppxg.py`（本地源 /tmp/ppxg_remote.py）1 s 粒度采 /v1/stats
（decode 计数器、per-stream tok_s、requests 状态分类、link 字节率），710 样本；
分析 `ppxgana.py`（按 decode 行数 × prefill 在场分桶）。

**发现 1（聚合不乘算的最锐形态）**：无 prefill 窗内 **tok-per-step p50 = 1.00**
（decode=2 n=131、decode=3 n=525 皆然）——每个解码步只推进一行，行在步间轮转，
聚合上限 = 步率（57.8@16.9ms、78.7@12.5ms），并发只摊薄单流不改上限。
"5 流 1.7×"的机制本体在此：不是带宽饱和（link 1.0-1.5 GB/s、GB/tok 6.8 恒定），
是**单行/步的服务序**。对照：用户观察到的聚合 170 需 ~6 ms/步或多行/步——
候选解释 = `--spec-max-batch 2`（生产 argv）把 MTP verify 批钳在 2 行，
或 pipeline-groups 每组一行的服务序。**下一票**：dev 复放 decode 步的 rows/step
分布（P0 步级 rows 计数即可判定），若确为单行轮转，把手 = 行合批（多行同步）
而非仅帽/旋转。
**发现 2（PP/TG 相互拖慢的定量）**：prefill 在场且 decode=2 时，step_ms 几乎不变
（16.55 vs 16.92）但聚合 57.8→**19.9**（-65%）；decode=3 时 78.7→28.9（-63%）。
比值 ≈34% ≈ 独立测得的解码占空比（§三证据 2 的 24% 同型）：借出窗内解码行
只在全窗的 ~1/3 时间推进——"rider 每步一采样"在秒级口径的直接显现。
反向（TG→PP）：prefill 在场时 link GB/s 1.0→0.3-0.7（专家回填让位），冷窗
本体速率也被 shared_step 一格约束摊薄。
**发现 3（复活稳态归零再证）**：bytecurve hyd_sum 在 02:09-03:09Z 三段仅 +2.7 s
（530.8→533.5 s），单条 hydr_max 199.45 s（208K 冷复活）后不再增长——
revive 税在稳态为零，坐实 F1+F3+上游修复链的结案口径；暖路 3.9 s 税全部
是尾重验证（§九·五 R1 靶）。
**修正（P2P 口径勘误）**：本对话早前"6/10 P2P 可用"为口误，无面板依据。
实测（p2pcheck.py / gpus[].links）：每卡 4 链路 nvlink_peer（100 GB/s 额定）
boot 以来 legion tx ≈0、裸 tx 92 GB；主体搬运走 nvlink_cpu（2 链路 C2C，
50 GB/s 额定）legion rx 12.3 TB。**dataflow-peer 路径存在但流量占比极小**，
专家流式主要吃 C2C——与 §八 "link 1.4-1.5 GB/s 未饱和" 不矛盾（远端计数
含非 legion 成分）。外置卡 P2P 崩溃史（GPU3 单卡无 nvlink 必崩）不受本条影响。

**把手更新**：发现 1 若 dev 坐实（rows/step=1 为服务序而非合批上限），则新增
把手 **D1 解码行合批/多行同步采样**——聚合乘算的直接把手，优先级与 R1 并列，
排在 W3 前；W2 旋转维持冷风暴预案位。bit 注意：多行同步改变批内归约需质量门。
**工具**：ppxg.py/ppxgana.py/p2pcheck.py（/data/work/legion/，本地源 /tmp/*_remote.py）。

## 十二、tok/step=1 根因裁决：min-group 1 直接后果（2026-12-30 午后，无卡，bin-1230 boot 4-5h）

**steps 语义定案（读法 A 坐实，排除读法 B）**：
- whole-step 路径 `src/model/core/exec.rs:4997` `phase.steps = 1`——每引擎步计 1，一步推全批行。
- pipe 轮次路径 `src/model/core/exec/pipe.rs:668`（`pipe_round_close`）
  `d.steps += u64::from(run.exited)`——**每行走完末级出列计 1**。
- 故 §十一 的 tok/step=1.00 不是"每步只数一步"的口径伪影，而是真实服务序：
  c≥2 时每步只有一行推进。

**因果链**：生产 argv 显式 `--pipeline-min-group 1`（上游默认 2，
`src/engine/lm/pipe.rs:107` `DEFAULT_MIN_GROUP`）。`groups_of(n,6,1)` 在 n≥2 时即返回 ≥2 组
（每组 1 行）→ c≥2 全部走 pipe 轮次。聚合不乘算的机制本体是**出列串行化**：
`pipe_round` 每轮仅 `enter` 一个 piece、稳态每轮仅一行走完末级出列
（`run.exited` 每轮 ≤1，见 `exec/pipe.rs:668` 注释 "a step counts when it leaves the
last stage"）⇒ **聚合上限 ≡ 1/轮时（实测 12.55-16.9 ms → 57-80 tok/s），与 c 无关**；
加行只把每行的出列周期拉长为 c×轮时（§十一 c3 单流 ≈ 1/(3×12.55ms)=26.5 ✓）。
whole step 路径一步推进批内全部行（exec.rs:4997 steps=1/步），聚合才随 c 乘算。
c=1 时 `groups_of=0` 走 whole step + MTP 未闸（batch<2），解释 c1 单流 29.9-41.4 最高。

**上游实测勘误**：`pipe.rs:100-105`/serving.md:52 原文为 4×V100、**min-group 1（三组单行）
在 C=3+MTP 更快（95 vs 79 whole steps）**，C=2 时 1 比 2 慢 4%——早前"1→2 得 95"为方向误读。
但上游是 **4 级 stage**：3 组即可近似填满流水线，出列间隔≈级时；我们是 **6 级**，
c≤5 时每轮只有 c 级有活、轮时被最慢级+轮间 host 固定开销（采样/commit/`--spec-max-batch`
闸下的 take-in pass）撑到 12.55-16.9 ms。故对 6 级形态，c=2-3 段 whole step（min-group 2）
预期仍占优，但**依据是本节串行化模型而非上游数字**，D1 为假设实验、带判据与回退线。

**S1 修正（MTP 门为设计行为，非停摆）**：`--spec-max-batch 2` 语义 = 解码批 ≥2 即停草稿
（`lm.rs:14517` gate_batch/max_batch；qwen4exp 在离散多卡形态闸门保持，见
`default_mtp_ungated` 仅 single+integrated）。`spec.steps=18` 与常态 c≥2 完全一致；
draft phase 全程仅 81.5 s/10905 s（0.75%）——take-in 常跑成本可忽略，不立项。
连带结论：**pipe 形态下 MTP 事实上永远不生效**（c≥2 闸死 + c=1 才走单行组），
生产 MTP k=2 的价值只能在 whole-step 段兑现——D1 若坐实，c=1 单流 +c2/3 whole step
才构成 MTP 生效面。

**D1 行动卡（重启改配置，需单次授权）**：
- 改动：仅 `--pipeline-min-group 1 → 2`，其余 argv 不变。
- 机理预期：c=2 走 whole step（一步 2 行+MTP 未闸 c<2 不适用——batch=2 已闸，但一步并行 2 行
  聚合=2/步）；c=3 时 `groups_of(3,6,2)=1<2`→whole step；c=4 →2 组×2 行（每组每轮 2 行出列，
  tok/step=2）；c≥5 保持分组。**判据锚点 = tok/step 是否离开 1.00**。
- 判据（切换后 uptime≥60min 分层，§十 新规）：c2-3 聚合 42.7→≥2×单流同深度；
  暖税 taxwin 不劣化；queue p90 <5s；零告警。
- 回退判据：c=2 档聚合较现值不升反降（whole step 固定 host 开销 > 级联收益，6 级下轮时
  膨胀风险）或 prefill 尾化 → 回滚 1230b。
- 工具就绪：launch 变体沿用 `/data/work/legion/launch1230b.py` env 纪律
  （env 丢失会 "6 GPUs asked for, 0 found"）。

### 十二·结果 D1 终判（2026-12-30 23:31-23:45 CST，mg2 boot uptime 60-74min，min-group 2 已切产）

- **主判据命中**：60min 分层 tok/step 全面离开 1.00——
  dec1 1.92 / dec2 2.11 / dec3 2.95 / dec4 2.02 / dec5 2.51（整除预期 2/3/2/3 ✓）；
  聚合随并发单调 35.5→62.4→79.9→89.1→100.3 tok/s（mg1 基线 c1 56.8/c2 57.8/c3 77.8 且
  tok/step 恒 1.00）。c2 聚合 62.4 ≥ 1.75×c1，出列串行化上限被打破。
- **暖税**：taxwin H-all n=183 tax p50 3.45s / p90 10.42（G 窗 3.67/11.32）→ 持平不劣化；
  warm-tg p50 24.2→21.8。
- **附带发现 A（graph capture 降级）**：mg2 boot 出现 3× `stage graph paged_attn:
  CUDA launch failed (2)`（= cudaErrorMemoryAllocation，15:12:48/15:21:42/15:23:26Z，
  冷风暴窗内）+ 1× capture refused → 该图无 replay；历史 mg1 boot 全 0。VRAM 常态
  13.9-14.4/16.4 GB/卡（85-88%）余量仅 ~2 GB，风暴期 staging 峰值把 capture 挤出。
  报错后 20 分钟无扩散、服务连续；归因 = 图捕获预算不足（同 1226 E3 复现过的形态），
  非 min-group 本身，但 mg2 的组内 2 行加大瞬时峰值。观察票：若复发>10 次或 warm-tg
  持续 <20 → 需裁 capture 预算（--keep-vram-free 候选）。
- **附带发现 B（PP 单流率下降）**：mg2 boot PP 聚合率 470 tok/s（23:07 快照；mg1
  1230b 同 boot 前段为 774-1337 区间口径）。proadv 200s 细分（dec×pf 桶）证实：
  **prefill 在场时 decode 步几乎全停**（dec2+pf1 段 70s：TGagg 0.3、PP 551；
  pf=0 段 TGagg 58.6-77.5、dev 240-247 GB/s），且双并发 prefill 聚合 509 < 单并发
  585（无乘算，同 1226 slots A/B 结论）。全 boot 墙钟构成：PP 58.8% / TG 38.5% /
  draft 0.63% / idle 2.1%。**长冷请求 wall time 的主导项 = PP 份额；互斥等待把暖行
  在冷窗期间压死**——即用户观察 ①（GPU 轮流干活）②（TG 个位数）的机制本体。
- **D1 裁决：min-group 2 保留生产**。c1 档 35.5 低于 mg1 56.8 为小样本（n_steps 855）
  + 冷窗压制混叠，待无风暴夜间复测 c1 单独确认；若 c1 稳态 <45 再议 per-depth 开关。
- **下一把手（立项序）**：
  1. **PP/TG 重叠票**：现形态 prefill 大步（riders 路径 big=lent&&!lent_short）与
     decode 行同步步互斥为 #1368 设计权衡；候选 = 让 pipe 形态下 decode 行以 micro
     骑乘穿插（riders 已有 `ride = micro - decoding*n_tok` 机制，判 `big` 门在
     pipeline_groups>1 时的取径），目标 PP 期间 TGagg ≥10（现 0.1-0.3）。
  2. **PP 单流率票**：470-585 tok/s 对照参考 2w tok/s 上限（浅窗热路口径），深窗
     prefill 的专家现流（experts_streamed 19.5 TB / PP 1216s ≈ 16 GB/s link+device 合计）
     是主成本，R1 resume 先行回填同样受益此路径。
  3. R1 专家 refill 先行回填（暖税 3.5s 构成内）。

## 十三、0102 共存归零因果链闭合与路线重定价（2027-01-02 午后，无卡；同步 docs/ac922-tg-step-rate.md §13.20 补录⑫⑭⑮）

- 自然流量复证（补录⑫）：pre=1 共存窗 0.071 decode 步/s vs 纯 decode 39.45 步/s（1:550），45 个 ≥2s 窗窗内 p50=p90=0——"PP 期间 TG 停摆"为引擎常态，非注入伪影。
- 机制再定位（补录⑭）：生产全 NVFP4 scaled，`Lend::Tail` 要求 `!scaled`（experts.rs:5081），lend 运行时路由层 kept slots 归零、整表指向 staging mirror。load 日志的 kept_mib 仅是 auto-keep 规划意图，运行时被 scaled 路径架空。**本稿"十二"节候选路线（旗标穿插 ride）按此重定价**。
- 路线重定价（补录⑮，字节几何锚：prefill 53.3 MB/tok、decode 触碰 3.96 GB/tok、kv 16896 B/tok）：
  1. 旗标穿插（无布局改动）：每 decode 步付全层冷拷 → 每流上限 ~5 tok/s，且与 prefill 争同链路——**判负为独立把手，仅作骨架**。
  2. hole-tolerant staged view（`Layer::pack`/`staged_over_hole` 保留映射头 + 表镜像跳洞）：驻留热专家回到暖态 hit → 每流 12-25 tok/s——**唯一能让共存窗聚合乘算的把手**，工程量在 CUDA 布局层。
- 立项序更新：本稿"下一把手"第 1 项（PP/TG 重叠票）的前置条件改为上述布局变体设计；短期聚合改善回落到配置臂（夜间 async 终审、fill16 暖税臂）与 P1 overlap 的低垂部分。
- 状态：夜间链（15:04Z 起三臂 strict A/B + micro2048 反证）按原计划收割，与本票正交。

## 十四、路线3（hole-tolerant staged view）改动面清单（2027-01-02 午后，无卡静态审查）

静态审查对象：`src/residency/cuda.rs:3681 staged_over_hole`、`src/residency/experts.rs:929 Layer::pack`。

- 现状：scaled 层 lend 走 whole——`staged_over_hole` 把 tiered 张量的 slot 区整段 unmap（`hole=true`），staging `mem` 映射其后；`pack` 的 scaled 分支清空 `stage_ids` 直接镜像 tiered id 空间，故每专家（含原驻留的）都读 staging 拷贝。decode 在 lend 窗内无 VRAM 驻留可读。
- 目标变体 `staged_over_kept`：lend 窗内保留 slot 区头部 `keep` 个专家的映射，只 unmap tails 并在其后挂 staging——布局 `heads | tails-hole | mem`，VA 布局与 granule 对齐沿用 `packed_head`/`tiered_split` 的既有切分。
- 改动面（自下而上）：
  1. `cuda.rs`：新增 `staged_over_kept`（复用 `staged_over_hole` 的 reserve/map/access 序，`hole` 起点从 0 改为 heads 边界；`TieredBuffer.hole` 记录部分保留段）；drop 路径按 heads/tails 分段 unmap。
  2. `experts.rs pack()`：scaled 分支产出跳洞 ids——驻留行指向 heads 原位行号，缺失行指向 `stage_first + miss` 序；`upload_scale` 需为 heads 行保留 scale 值（scale_pool 的 direct-mirror 免第二视图的前提在部分保留下不再成立，已核实利好：`upload_scale` 随每次 table 上传从表全量重建 pool 行（experts.rs:543-560：slot 行 `pos` 写 `tail[k][e]`，尾部行保留 checkpoint 值），heads 专家的 scale 行天然同序——部分保留**不新增 scale-pool 工程**，只需保证 lend 期间 table 上传路径照常触发。
  3. `lend_for`：scaled 层允许 `Lend::TailKeep(keep)`（现 `!l.scaled()` 门放开，keep 由 auto-keep 计划的 per-layer slots 给出——load 期 kept_mib 4.8-8.1 GiB 即现成配额源）。
  4. 记账：`long_micro_cap`/`fit_big_step` 的步缓冲预算减去 heads 占用；`stage_bytes` 同步。**纪律**：heads 配额必须从 staging ring 预算外支付——共存 cell=4096 已是最小共享步，heads 挤占 ring 会拉长 cell 反噬冷窗 wall。
  5. 旗标：`--nvfp4-lend-keep-mib N`（默认 0 = 现状 whole）；bit 门沿用 staging 语义（同拷贝集合同输出）。
- 收益判据（生产 A/B 口径）：共存窗 `probe4` 的 pre=1 decode 步率 0.071→≥1 步/s（补录⑫ 基线）；每流 tok 12-25（补录⑮ 路线3带）；冷窗 wall ≤1.15×（与 night_ab2 同门）。
- 验证序：pack 跳洞 ids 的单元差分（tests.rs 现有 pack 门模式）→ same-bits 门禁（dev 2 卡即可，无需 PP6）→ dev 受控共存冒烟 → 生产旗标臂 A/B。前置排期：夜间链裁决 + fill16 臂之后（当前车道空闲可先行 1-2 步，但动手前按纪律需用户确认）。

## 十五、备选评估：unscaled 形态让 keep+旗标两条路都变便宜，但违反模型冻结（2027-01-02，静态）

- 静态事实：`Lend::Tail` 门是 `!l.scaled()`（experts.rs:5081）；`scaled()` 仅当存在 NVFP4 scale pool（experts.rs:536）。同机的 Q4_K_XL 权重（GGUF block 量化，无 per-expert `.scale` companion）→ scaled=false → **auto-keep 的 kept slots 在该形态运行时直接生效**（load 日志 kept_mib 即真实配额），轮转窗只剩调度旗标一环（补录⑮ 路线2 在该形态的上限不再是"每步全层冷拷"，而是 kept 配额内 hit）。
- 判负理由（维持现网 NVFP4 不变）：① 用户已钉"模型保持不变"，Q4_K_XL 是不同量化品，输出质量口径会变；② Q4_K_XL 每 token 流字节高于 NVFP4，纯 decode 步率地板会被压低，与 TG 目标相悖。
- 保留价值：若路线3 布局工程受阻，该形态可作为**机制验证的替身车道**——在 dev 用 Q4_K_XL 小规模证实"spread-lend + decode 穿插旗标"能把 pre=1 窗步率从 0.071 拉到 ≥1，再决定是否值得为 NVFP4 做 staged_over_kept；把最贵的 CUDA 布局票放在机制被证实之后。
