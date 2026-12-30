# R1：deep-window resume 预填拆解（2026-12-30，无卡，bin-1230 boot）

靶（T1 文档 `docs/ac922-t1-warm-tax-decomposition.md`）：暖路尾 prefill 斜率
0.0036 s/token ≈ 冷 prefill 本体 1.9×，固定段 2.0 s。立票问题：resume 判定后，
哪些数据搬运已经异步、哪些还串行堵在首步/尾步上。

## 一、conv-tier 状态 hydrate：已异步（无缺口）

`src/engine/lm.rs:12240-12340`（place 的 revive 分支）：
- **producer 线程预发**：`hydrate_budget` 配置注释（lm.rs:2209 区）明言
  "The disk reads and sha checks run ahead of the engine on the task's producer"
  ——盘读+SHA 校验不在引擎线程；F1（滚动哈希表）已砍 sha 本体。
- **引擎线程只付 copy**：`conv_hydrate_blocks(&refs, hydrate_fan)`——已批量化
  （"queued transfers per stage instead of ~98 synchronizes per block"，
  0.82 ms/1.27 GB/s 旧账已修）；`--conv-disk-hydrate-fan` 每 stage 一条线程。
- **budget=0 语义**：whole plan in one attempt；256/1024 实测同墙钟（12240 区注释），
   barrier ≈13 s/四条满窗行 的元凶不在 upload cadence。
- 部分完成 → `Placement::Revive` 再排队，不堵引擎。

结论：T1 的 2.0 s 固定段里 conv hydrate 残余 = take_ms（parked 表摘取）+ 一次批量
copy，且 `parked_ms` 已计入 `hydrate_ms` 报表（request-done 行）。**R1 不需要在
state hydrate 上加预取**——它已经是"resume 判定即发"。

## 二、专家缓存 refill：真实缺口在这里

- `Executor::refill_experts`（`src/model/core/exec.rs:6484`）→ `refill_unbacked`：
  把 `restore_experts_leaving`（KV tail lend 时清掉的 expert slot VRAM）重新回填。
- 引擎侧调用点仅两处：
  1. `lm.rs:11757`：**idle 路径**（`IDLE_REFILL_AFTER` 之后，job 等待循环里）——
     "expert cache refilled while idle" 日志即此处。
  2. `lm.rs:13937`：lend 归还 KV tail 之后（`!self.lent` 才 ref）。
- **缺口**：busy 时段一条 resume 深窗请求被 place 时，若它的 route 集里有
  unbacked slots（lend 期间被逐出的热专家），没有任何"resume 判定 → 先行回填"
  触发点；这些专家的字节要等尾段每步按 route 现走 host tier 流式（C2C ~1.4-1.5
  GB/s 有效口径），正是尾段 46 GB/s vs decode 396 GB/s 单价差的机制候选
  （§九 暖税本体=尾重验证带宽效率缺口）。
- 上游对照：#598 resume-prefix 保护（`docs/ac922-598-activation-check.md` 门审：
  激活条件 stages==2/tp_pair 或 stages==1+host tier；我们 PP6+host-tier 不命中）
  ——本拆解走其"方向 b"：**自研触发点，不改 #598 判据**。

## 三、R1 修复设计（立项口径）

1. **触发点**：place() 的 revive 计划定型处（conv hydrate 同位），当
   `!self.lent && self.can_lend` 且该 plan 的尾段 route 集含 unbacked slots →
   向 hydrate staging 线程（复用 `conv_hydrate_fan` 的 per-stage 线程池）下发
   `refill_unbacked_for(route_set)`；引擎线程不等。
2. **预算**：每步上限沿用 `--conv-disk-hydrate-budget` 同族旗标新开
   `--expert-refill-budget`（slots/attempt），与 lend 记账互斥检查（lent 期间禁发）。
3. **bit 中性**：回填只改"何时把已存在的字节放进 VRAM slot"，route/数值不动
   ——三门禁中的 same-bits 先例（verify_prefetch/d512_prefetch）同口径。
4. **判据**：dev 深窗夹具 taxwin 复测尾段斜率 3.6→≤2.2 ms/tok（冷本体价）；
   生产暖请求 prefill p50 3.5-4.2 s → ≤2.5 s。
5. **规模**：`refill_unbacked` 现签名全量回填；需先加按 slot 子集重载（sparse 层
   路由表查询已有先例，`nemochonk/sparse.rs`）。估 1-2 天含门禁。

## 四、风险与边界

- route 集预判依赖前一次 decode 的 route log（revive 时可取），深窗场景前缀
  路由稳定（hit_rate 0.982 佐证），预判失准退化为"白填"，不伤正确性。
- 与 D1（min-group 2）交互：whole step 段 batch 2-3 时步率更高，refill 抢占
  staging 线程的机会窗口更小——R1 上线应在 D1 判据落地后单独 A/B。
- c12+ 高峰未复测（§十 把手终排位次 4），回填带宽在风暴段的挤压需 deepprobe 观察。
