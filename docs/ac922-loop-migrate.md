# AC922 / Legion — loop 机制可迁移性评估（sushi / loopedqwen-next / 1Cat 参照，2026-12-13）

口径：本文只记录**逐条读码核实**的结论。每条给出证据位置；未在码上落地的说法一律标"未核实"。
性能结论沿用 `docs/ac922-nvfp4-loop-ops.md` §59.33（loop×MTP 每步账：verify 窗税在 mixer 通路）
与 §60.24（深窗 storm 是 prefill-bound，调度族无肉）两条已定档结论，不与它们冲突才立项。

---

## 1. 结论（修正后的性价比排序）

| 序 | 机制 | sushi 证据 | Legion 现状 | 迁移形态 | 数值 | 成本 | 需卡 |
|---|---|---|---|---|---|---|---|
| **P0** | 分组 LoRA 下投影合并 | `docs/qwen4-arch.md:312-327` | 每目标逐个乘（`src/model/qwen4/loopq4.rs:365-369`） | 载入期把**共享同一输入**的 A 矩阵纵向堆叠，运行时一次乘出多个下投影 |  bitwise 可保 | 1-2 天 | 收益判据要 4 卡；2 卡可冒烟 |
| **P1** | 确定性访问日程进预取 | `src/expert_stream/prefetch_ctl.zig:200`、调用点 `src/qwen4/arch.zig:180` | `visit_schedule` 全仓 0 命中；回顾侧 heat 已在 | 发布 `slot → (owner, visit_index, visits_total)`，前瞻按剩余次数计价 | bit 中性（只改驱逐次序） | 1 天 | dev 2 卡可判 |
| **P2** | 冷层深度形状显式化 | `src/qwen4/qwen4_prefix.zig:127` | 靠 `block_bytes` 副作用隔离，无专门计数 | 签名加 `loop` 字段 + 启动行报"因深度作废多少 GiB" | 无（元数据） | 半天 | 不占卡可写，boot 验证 |
| P3 | 折叠主干 folded_trunk | `6932ee7`、`src/encoder/qwen4_loop_fold.zig` | 无 | 离线 `W + Σ(a@b)` 后按原表示重量化 | **非 bitwise** | 周级 | 是 |
| P4 | MTP-under-loop | `src/qwen4/qwen4_qsa_state.zig:204-215`、`5e618d2` | **能力已在**：`--spec-draft` 重映射头（`src/engine/lm.rs:4892-4899` 的拒绝路径即边界） | 只借"回滚直写固定环槽、环索引代替拷贝"这一常数项 | bit 中性 | 2-3 天 | 是 |
| 不迁 | LoopCD-Hidden | `src/qwen4/qwen4_loop_rt.zig:402` | 加载即拒绝非零（`src/hf/loopq4.rs:150-155`） | — | — | — | — |

理由：P0 是唯一直接打 §59.33 已定位税项、又不需新 kernel、又不动权重字节的把手；且它的收益带（decode，发射受限）
与 §60.24 的结论（storm，prefill 受限）正交，不会撞同一堵墙。P1 是纯调度/记账层改动，最小且 bit 中性。
P2 是运维成本可观测化，不是数据正确性缺陷（见 §4.3）。

---

## 2. Legion 侧事实（读码 + 日志）

### 2.1 loop 的实现形状：槽位静态展开
- `src/hf/loopq4.rs:8-15`：`block_count` 变为 `core_end + (T-1)×core_len + (n_layer-core_end)`，核心层的**每张量按 slot 名再注册一遍**；一个 slot 的权重、KV cache、state 各自落在自己那级 stage 上（这是 `engine::lm::Layout` 的前提）。`core_start`/`core_end` 都必须是 `full_attention_interval` 的整数倍，以保证 slot 的层类型与物理层一致（`:352-357`）。
- `src/hf/loopq4.rs:520-531`（对已发布 GGUF 的路由）：**盘上字节不动** —— `core_end` 以上的 slot 是复用核心层 `file_index/offset/size` 的索引项；但 loader 仍给每个 slot 自己的常驻副本。故附加 pass 的代价 = 核心权重字节在常驻集里再计一次，"an arm's expert budget has to be measured against" 这句就是容量税的原始账。
- `src/hf/loopq4.rs:303`/`:313`：`slot()` / `phys()` 是这套编号的正反两个方向，全仓唯一使用者是 `src/hf/qwen4.rs:38`。

### 2.2 容量税已在码上解决，且有实测
- `src/cli/serve.rs:643-650`：`--loop-share-weights`（env `LEGION_LOOP_SHARE`），**`default_value_t = true`**。语义：附加 pass 读 owner pass 的权重与**已缓存专家**；sidecar 自身权重、bundle 的 per-pass adapter、以及**每层的 KV cache 与 state 仍按 slot**。原文判定："it moves capacity, not output"。边界：某 stage 若不跑该层别的 pass 就保自己的副本；`--no-loop-share-weights` 回到旧形状。
- `src/engine/lm.rs:4902-4921`：共享表由 **stage 切分**推导（`layout.loop_share(...)`），日志行 `loop share: an extra pass's backbone is not loaded twice tensors=<省下> gib=<省下>`。
- `src/residency/experts.rs:1819-1827`：共享槽"takes no entry, no arena rows and no VRAM slots of its own"；`:3096-3108` `slot_owner()` / `shares_slot()`；所有 tiered 访问经 `Self::lay(layers, &self.slot_owner, il)`（`:2671`、`:2692`、`:3134`、`:5679`、`:5688` 等）。
- 实测（历史 boot 日志）：`logs/legion-4-20261212-010924.log` `looped core: layers 48 -> 64 slots (2 x [16, 32) passes 2)` + `loop share: ... tensors=452 gib=22.5066`；`logs/legion-4-20261213-053825.log` `layers 40 -> 72 slots (3 x [12, 28) passes 3)` + `tensors=904 gib=16.1947`。⇒ 共享是**活路径**，省下的常驻字节可观，不是纸面开关。
- 共享度已判：`904 / 452 = 2.000` 精确且两模型核心层数同为 16 ⇒ 每个附加 pass 的骨干全部跳过，**无跨岛保副本回退**（推导见 §5.1）。

### 2.3 驱逐/热度侧：回顾已聚合，前瞻靠猜
- `src/residency/ssd_experts/cache.rs:1-30`：单层槽缓存 = LRU，`set_heat` 后按"每专家衰减路由计数"为主键、LRU 破平；`:253` `victim()`，`:275` `victim_ahead(next)`（保最快要用的）。
- `src/residency/experts.rs:3859-3865`：每条记录做 `record_capped(mine, heat_pass_cap)` → `counts[e] += 1` → `decay(self.decay)`。记录按 **slot** 产生、按 **owner** 落层 ⇒ **同一物理层的 T 次 pass 会把热进同一份缓存**，multiplicity 在回顾估计器里天然计入（生产 `--expert-heat-pass-cap 1` 见 argv，即每条记录最多 +1，T 条记录 → ≤T）。
- 缺的是**前瞻**：`plan_ahead`/`victim_ahead` 的 `next` 来自预测，而 loop 的剩余访问次数是编译期已知量。这正是 sushi `setVisitSchedule` 的作用域 —— `prefetch_ctl.zig:200` 注释："per-visit speculative pick storage only when `visit_layers != null`"，`docs/qwen4-arch.md:333` "Streamed packs publish the expanded visit schedule"，且**在 qwen4 流式路径上已接线**（`src/qwen4/arch.zig:180`），不是仅 DSV41。
- ⇒ P1 的正确表述不是"把访问次数进驱逐定价"（已在），而是**把确定的剩余次数进预取与前瞻**。

### 2.4 mixer 通路：Legion 已在用"和的分解"，方向相反
- `src/model/qwen4/loopq4.rs:12-14`（模块注记）：entry 的低秩积取**两个 GEMM**（`loop_entry_a1` / `loop_entry_a2`）而非对拼接做一次 —— 理由是一个 prompt chunk 的 `[2 × 8192, n]` 临时量半 GB，而"the sum of the two products is the same matrix"。构造点 `:365-369`，权重名 `:435-436`；mixer 单矩阵 `:461`。
- per-pass LoRA 以普通 `blk.{slot}.{proj}.weight.lora_a/_b` 张量落在附加槽与抬升的 coda 槽上（`src/hf/loopq4.rs:166-170`、`lora_folds`），即 ggml 的逐目标派发。
- ⇒ **P0 的数学合法性由 Legion 自己的注记给出**（积之和 = 和的积），但它现在被用于*拆分*以避临时量；合并只能合"**共享同一输入张量**"的目标 —— sushi 正是按组堆叠 A 矩阵：`qkv+z+a+b`、`q+k+v`、`mlp.gate+shared_gate+shared_up`（`docs/qwen4-arch.md:322-327`），且明确 `mlp.gate.lora_proj` 是**加在 top-k 之前的 router logits** 上（这一条决定合并后路由是否仍逐位相同：合并不改 logits，只改派发数）。
- 收益带判定：合并减少的是**发射数与中间张量**，在 decode（n=1..8，发射受限）有效；在 prefill（n 大，算力受限）近似无效。与 §60.24 的 prefill-bound 结论正交，不冲突。

### 2.5 MTP-under-loop：能力已在，边界明确
- `src/engine/lm.rs:4892-4899`：`--loop` + `--spec mtp` 且**未给** `--spec-draft` 直接拒绝，理由与 `src/hf/loopq4.rs:26-27` 一致 —— 模型自带 MTP 头编号 `blk.{n_layer}`，被附加槽越过；给 `--spec-draft <head.gguf>` 即可用 loop 核心做草案。生产侧的落实件即 `mtp-qfn-loop64-Q8_0.gguf`（`lane.env:195` 的 12-11 定档行）。
- ⇒ 本项**不是缺能力**。sushi 的差异在实现成本：`qwen4_qsa_state.zig:204` `LoopLayerExtra` + `:213-215` `rollback_gdn_peers`（附加 pass 的 GDN 槽随 pass-0 状态在草案部分接受时由 `rollbackQsaAux` 一并回滚），以及 `5e618d2` 把回滚**直写 Cooler 固定环槽、用环索引代替拷贝**。Legion 的附加槽是普通层槽，回滚机制本已覆盖；可迁的是那条常数项优化。
- 另一处对照：sushi 拒绝 `--loop` 与外部 `--drafter`/`--tp` 共存（`docs/qwen4-arch.md` 末段）⇒ "loop 必须关草稿"是**外部草稿**的实现边界，不是原生 MTP 的物理限制。

### 2.6 冷层与 loop 深度：隔离存在，但是副作用
- `src/engine/lm/conv_tier.rs:109-120`：`Signature{ model, pack, digest, quant, block_bytes, block_tokens }`；`:365-374` `sig_matches`（不等即 foreign）；条目按 `sha256(token ids)` 寻址，**键里没有层编号**。
- `src/engine/lm.rs:7120-7135`：`digest` = 各 KV 池 cell 字节串接，`block_bytes = exec.conv_block_bytes()`；`src/model/core/exec.rs:1547-1560`：后者是**各 stage KV 池之和**（含 MTP 头池），环层附加槽的 KV 在内。⇒ 深度改变槽数 → 每块字节改变 → 旧条目整体 foreign。
- ⇒ 结论：**跨深度污染在码上不可能发生**（好），代价是切深度 = 整层作废，且现有 `foreign` 计数把它与 re-quant、dims 变更混在一起、无从区分。sushi 的 `LoopKey{depth, digest}`（`qwen4_prefix.zig:127`，`:137-146` 用于 `diskLayoutKey`）解决的是**多深度并存各自可复用**，我们不需要并存，需要的是把隐式作废变成显式记账 —— 即 P2。
- 历史日志**判不了**这条：本 boot（`logs/legion-4-20261213-154005.log:46`）报 `live 110856 blocks 203.1 GiB (0 missing, 0 foreign entries 0.0 GiB)`，但该 boot 无 `--loop`（argv 核实），且近 10 次 4 卡 boot 均无 `looped core:` 行；而两次 loop boot 的冷层是空的（`conv tier: 0 blocks`）。⇒ 环层与 203 GiB 冷层从未在同一 boot 相遇。

---

## 3. 参照实现侧（Legion 的算术来源）

- `src/hf/loopq4.rs:8` 自述逐项目对齐 `refs/loopedqwen-next/src/looped_qwen_next/mlx_sidecar.py`。该参照里 LoopCD 的语义：
  - `mlx_sidecar.py:69` `self.loop_cd_omega = float(meta.get("loop_cd_omega", 0.0))`；
  - `infer_cache.py:1049`、`:1143` `apply_loop_cd=(loop_cd_omega != 0.0)`；`loop_math.py:518` `if float(omega) == 0.0` 短路。
- 两个在用 bundle 的 manifest 实测（`/data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2`、`/data/models/LLM/Looped-Qwen4-35B-A3B/mlx/default_t3`）：`loop_cd_omega = 0.0`（前者 `loop_cd_ref=first`/`global`/`coda_lora_layers=8`；后者 `per_stream`/`coda_lora_layers=0`）。
- ⇒ **Legion 拒绝非零并在 0 时不施加，与参照同源**；`src/hf/loopq4.rs:153` 那句注释 "the reference's LoopCD is off at 0" 是对的。

## 4. sushi 侧事实（含对上一轮清单的修正）

### 4.1 修正一：LoopCD 不是保真缺陷，是 sushi 的主动偏离
- `src/qwen4/qwen4_loop.zig:41-43`：`default_cd_omega = 0.25`，注释明说用于"`--loop` 启用而未显式给 `--loopcd-omega`、且 adapter manifest 留 `loop_cd_omega == 0`"；`qwen4_flags.zig:14` + `arch/flags.zig:196` 是注入点。
- ⇒ 同一个 bundle，sushi 跑 ω=0.25、参照与 Legion 跑 ω=0。清单里"LoopCD 近零成本、Legion 只是拒绝它"的表述需要修正为：**这是 sushi 自选的额外外推，不是 bundle 的训练/验证默认**（`docs/qwen4-arch.md:308-310` 的"validated schemas"一句把 `global` LoopCD 写进了默认校验组合，说明 sushi 的数值门是在 ω>0 下过的）。
- 附带成本（清单未提）：sushi 里 ω>0 时**非思考请求要跳过 prefix 缓存的查/写/提交**（`qwen4_sched.zig:257`、`:271`、`:371` 的测试名即此语义）⇒ 环外还有一笔缓存可用性账。

### 4.2 修正二：LoopCD 与 setVisitSchedule 都在 qwen4 路径原生存在
- 上一轮摘要把 LoopCD 记为"主体在 dsv41/"，实为误判：`qwen4_loop_rt.zig:402`（`LoopCD-Hidden on [B,L,hc*D]`，尊重 `cd_rms_mode`）、`:414`（`loopCdHiddenModeInto` 就地覆写）、`qwen4_loop_test.zig:630/:967`（CPU F32 独立参考对等、`:1025` thinking/non-thinking 必须不同）、`qwen4_flags.zig:220/:222`（`--loopcd-omega` 需 `--loop` 且 `depth>=2`）。
- `setVisitSchedule` 同理已在 qwen4 侧接线（§2.3）。⇒ 这两项的迁移成本**不因"仅 DSV41"上调**。

### 4.3 修正三：`--loop-share-weights` 已存在且默认开（清单未计入）
- 见 §2.2。清单里 P1 的前提"专家驻留未按访问次数计价"只在**前瞻侧**成立；容量税与回顾热度两项已被现有实现吃掉。

### 4.4 未核实的引用
- 清单称 1Cat 有"sm70 上自述 100% 无损的 MTP4/MTP5 轮次优化（−2.12..2.32 ms/轮）"。我在 `refs/1Cat-vLLM/docs/design/` 下**没找到该数字**；同族文档确实存在，可核对到的是 `sm70_flash_next_mtp4_default_profile.md:134`（28.0489 → 27.3963 ms/轮，+2.38% tok/s）与 `flashnext_mtp4_round12.md` 等。该条按"未核实"处理，不作为立项依据。
- 1Cat 侧可核到且与我们 NVFP4 线同题的两处（不属本票，记此备查）：
  - `docs/design/sm70_qwen38_nvfp4_decode.md:6-10`：可验收路径是"FP8 投影走 memory-neutral 的 QPN8 decode kernel、NVFP4 投影走 TurboMind W4A16、**不把 Marlin 回退计入结果**" —— 与我们 QPN 平移 0~-10% 的实测同一族。
  - `docs/design/sm70_qwen38_flash_next_nvfp4.md:6-18`：NVFP4 线上共享专家 sigmoid 门在 stream-overlap 阈值（256 行）以上被推迟、而消费者只在 320 行以上采集 ⇒ 中间区间门未采集，出现空回复。属**已知上游病症**，我们 NVFP4 深窗异常可作对照。

---

## 5. 判据与验证配方（按 §6 纪律）

### 5.1 共享完整性核对（不占卡，读日志）
**已判定：共享完整，无跨岛保副本回退**（16:2x CST 复核）。
- 证据：qfn t2（核心 `[16,32)` 16 层，1 个附加 pass）报 `tensors=452 gib=22.5066`；q4 t3（核心 `[12,28)` 16 层，2 个附加 pass）报 `tensors=904 gib=16.1947`。
- 算术：`904 / 452 = 2.000` 精确，且两者的层数同为 16 ⇒ **每个附加 pass 跳过 452 项骨干张量**，两次的每 pass 项数一致，没有任何一项因 stage 切分而退回自带副本（若有回退，q4 t3 的两 pass 量不会正好是 qfn t2 单 pass 量的 2 倍）。
- 每 pass 省下的字节不同（22.51 vs 8.10 GiB）与两模型每层权重量级差一致，非共享度差。
- ⇒ §1 表里那条"调切分边界使每核心全部 pass 同 stage"的假设把手**不存在**，不必再测；P0 保持首位。

### 5.2 P0 分组合并的验收
- 前置（不占卡）：数一次 loop decode 步里 loopq4 侧的下投影派发数（现按 target 逐个）→ 合并后按组数（预期 13 → 4-5 组）。
- 数值：先做**纯 bitwise 门**（合并前后同 prompt 同温度 greedy 输出 sha 一致）。若 ggml 的分块累加顺序改变导致不逐位一致，降级为确定性三跑 + KL/PPL + NIAH 三门禁；1K-token 段不得背书。
- 速度：暖路纯解码窗 C1/C2/C4 的 tg（deepprobe 分带），不在 storm 窗里判（§60.24：那里 prefill 占 93%，P0 打不到）。判据：qfn t2 单流 tg 相对非 loop 缺口的回收比例。

### 5.3 P1 前瞻预取的验收
- 运行时核对回顾侧（先证再改）：开 `LEGION_EXPERT_COUNTS`，比对 owner 层计数与 T×tokens 的比例；若比例≈T 则 §2.3 的"heat 已按 pass 聚合"成立，P1 只做前瞻；若明显小于 T，则说明记录在 loop 下未按 pass 产生，P1 升级为"先修回顾侧"。
- 速度：`hit_rate` 与 `swaps` 每步（同 boot 配对 ≥3 测取中位丢首）；深窗 tg 预期 +2~4% 量级（host 读专家份额收缩），不动 §60.24 的 61% 乘积段。

### 5.4 P2 的验收
boot 一次 loop、一次非 loop，比对 `conv tier: live ... foreign entries ... GiB`；预期后者把前者的条目全部报 foreign（因 `block_bytes` 变）。补丁判据：同一行能分出"因深度作废 X GiB / 因量化作废 Y GiB"。

---

## 6. 纪律

- 每条票独立验收，不与调度族（resident-budget / share / pipe / lend）混测 —— §60.24 已判其在深窗 storm 上无肉。
- 改 batch 形状或改派发合并的票一律走三门禁（确定性三跑 / 精度 KL-PPL / 漂移哨兵 + NIAH needledeep）；非 bitwise 的票（P3）另立质量案。
- 测量沿用配对协议：同 boot ≥3 测、丢首取中位；C4 及以上方差 8-9%，禁单样本结论；短窗不得为长窗背书。
- 4 卡生产窗口需先申请；测试实例只绑 `127.0.0.1:809x`，不复用 8090。

## 7. 与既有挂账的关系

- P0/P1 属于 §59.33 判定的 mixer 通路 + 专家驻留前瞻，是本评估里唯二能回收 q4 t3 −61% 中"非层数算术"残差的候选（层数算术本身约 −38~42% 是不可约的下界）。
- P3（folded_trunk）只有在 P0 之后残差仍显著时才升级，且在 NVFP4 上要多付一遍 dequant/requant 与反量化税（sm70 无 FP4 MMA 的既有账）。
- LoopCD、`loop-exit-cos`、`--loop-expert-weight` 字面量、loopedqwen fast/slow 判为不迁（理由见 §1 表与 §4.1/§4.3）。
