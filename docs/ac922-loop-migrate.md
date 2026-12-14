# AC922 / Legion — loop 机制可迁移性评估（sushi / loopedqwen-next / 1Cat 参照，2026-12-13）

口径：本文只记录**逐条读码核实**的结论，每条给证据位置；未在码上落地的说法一律标"未核实"。
与 `docs/ac922-nvfp4-loop-ops.md` 两条已定档结论对齐：§59.33（loop×MTP 每步账：verify 窗税在 mixer 通路）、
§60.24（深窗 storm 是 prefill-bound；resident-budget/share/pipe/lend 调度族在 storm 上无肉）。

## 0. 一句话结论

loop 的速度落差不是"层数算术 + 一些额外乘法"，而是 **带适配器的投影被六条融合快路整批否决**：
pass 0 跑完全融合的图，附加 pass 跑未融合的图（`src/model/qwen4/loopq4.rs:166-170` 说明适配器只落在附加 pass 的槽上，
"the reference runs pass 0 with the adapters off"）。所以本票的第一把手是**让带 LoRA 对的投影重新进入这些快路**，
而不是继续数派发型。

---

## 1. 修正后的性价比排序

| 序 | 机制 | 证据（Legion） | 迁移形态 | 数值 | 成本 | 需卡 |
|---|---|---|---|---|---|---|
| **P0** | LoRA 成员重新入融合快路 | `src/model/core.rs:2768`（joined 整批拒）、`:2948`（lmm 链）、`:3236`（epilogue 让位）、`:3361`（shared_q8）、`:5648`（融合 router 全拒） | 让 `joined`/`lmm`/`shared_q8`/router 承接成员的 `x@A@B`：共享输入的 A 纵向堆叠成**一次**下投影，B 按成员，批内累加顺序不变 | 目标 bitwise；不达标降级三门禁 | 2-4 天 | 资格判据 dev 2 卡看日志即可；tg 判据要 4 卡 |
| **P1** | 确定性剩余访问次数进预取前瞻 | `src/residency/ssd_experts/cache.rs:275` `victim_ahead(next)` 靠预测；`visit_schedule` 全仓 **0 命中** | 发布 `slot → (owner, visit_index, visits_total)`，预取深度按剩余 pass 数计价（sushi 已接线：`prefetch_ctl.zig:200` + `src/qwen4/arch.zig:180`） | bit 中性（只改驱逐次序） | 1 天 | dev 2 卡可判 |
| **P2** | 冷层深度作废显式记账 | `src/engine/lm/conv_tier.rs:109-120` `Signature` 无 loop 字段；隔离靠 `block_bytes` 副作用（`src/engine/lm.rs:7120-7135` + `src/model/core/exec.rs:1547-1560`） | 签名加 `loop` 字段 + 启动行按原因分报作废 GiB | 无（元数据） | 半天 | 不占卡 |
| P3 | MTP-under-loop 回滚常数项 | `src/engine/lm.rs:4892-4899` 的拒绝路径 = 边界；我们已用 `--spec-draft` 重映射头跑通 | 只借 sushi `5e618d2`："回滚直写固定环槽、环索引代替拷贝" | bit 中性 | 2-3 天 | 是 |
| P4 | 折叠主干 folded_trunk | sushi `6932ee7`、`src/encoder/qwen4_loop_fold.zig` | 离线 `W + Σ(a@b)` 后按**原表示**重量化 | **非 bitwise** | 周级 | 是 |

P0 与 P1 互不重叠（一个改图的执行形状，一个改驱逐次序），可并行分叉；P4 排最后是**有记录的否决**而非未探索（见 §3）。

---

## 2. P0 的机制账（本轮新发现，代码级）

### 2.1 站点：13 个，与 sushi 清单一一对应
`src/hf/loopq4.rs:770-784` 的 `LORA_SITES` 恰为 13 项：
`attn_qkv / attn_gate / ssm_alpha / ssm_beta / ssm_out`（GDN 组，共享输入）、
`attn_q / attn_k / attn_v / attn_output`（QSA 组，共享输入）、
`ffn_gate_shexp / ffn_up_shexp / ffn_down_shexp`（共享专家组）、
`ffn_gate_inp`（router，适配器**加在 top-k 之前**）。
⇒ sushi `docs/qwen4-arch.md:322-327` 的三个分组（`qkv+z+a+b`、`q+k+v`、`mlp.gate+shared_gate+shared_up`）
在 Legion 的命名下完全对齐，分组前提（同组共享同一输入张量）成立。

### 2.2 被否决的六条快路（每条都是实测过的损失，不是假想）
| 位置 | 快路 | 否决条件 |
|---|---|---|
| `core.rs:2768` | **joined GEMM**（多投影并批） | `if names.iter().any(\|m\| self.lora_pair(m).is_some()) { return None }` —— **一个成员带对，整批作废** |
| `core.rs:2948` | `lmm` 链融合（投影+归约成一条） | "A LoRA'd projection is not one `lmm` would run as is: the chain would compute it without the adapter" |
| `core.rs:3206` | 量化投影快路 | `quant && self.lora_pair(&full).is_none()` |
| `core.rs:3236` | **epilogue 融合**（把缩放/门并进 matmul 尾部） | "the epilogue fusion steps aside: the same two nodes, the sum taken after the LoRA" |
| `core.rs:3361` | `shared_q8`（同输入 FP8 量化复用） | `q.takes(w) && lora_pair(...).is_none()` |
| `core.rs:5648` | **融合 router**（joined pair / `router_mv` / BF16 wide / Legion copies） | `router = ... && lora_pair("ffn_gate_inp.weight").is_none()` ⇒ 回落到 ggml 链 |

关键耦合：`joined::takes(n)` = `ON && cuda && (1..=MAX_TOKENS).contains(&n)`（`src/model/core/joined.rs:316-318`）
⇒ joined 是 **decode 尺寸**的机制。上面的损失**全部落在 decode 带**，与 §60.24 的 storm=prefill-bound 正交，
不会撞同一堵墙 —— 这正是我们要的那类把手。

### 2.2.1 等价性论证（决定验收门强度，且划出后续刀的边界）
`src/model/core/joined.rs:13-27` 本仓自证 joined 与逐个 matmul **逐位等价**：
- decode 带："ggml-cuda runs an F32 matmul of at most `MAX_TOKENS` tokens with its vector kernel (`mmvf`)
  on every NVIDIA GPU, **one block per output row whose size depends only on the row length, so each row
  comes out as it does from the separate matmul**. Larger steps of F32 pairs go to cuBLAS, whose rounding can
  depend on the matrix shape: **they keep the separate matmuls**."
- prompt 带："In prompt steps cuBLAS runs these shapes **without split-K, so each output is one F32 sum over
  K in order and the halves keep the separate GEMMs' bits**"（`--joined-prompt-min-tokens 0` 回退）。
⇒ joined 返回的成员行 = 独立 matmul 的逐位相同结果。因此"**取 joined 的行 + 之后补 `B@(A@x)`**"这一形态
（`core.rs:3090` 的 `mm` 语义：`out + mul_mat(b, mul_mat(a, x))`，同 `x`、同序）在数值上等于改动前的图。
⇒ **P0 的验收门可以定成最强的一档：与旧二进制 greedy 逐位一致**（同 prompt、同深度、同参数），
失败即说明行的逐位前提不成立，用 `LEGION_DEBUG_LORA_JOINED=0` 一键回到旧图对照。

**由此得到后续刀的边界**（重要，省掉无用功）：
- **行合并类融合**（joined / MERGED：把多个投影沿行方向并成一块）→ 补加适配器**逐位安全**，可继续推广。
- **尾部合并类融合**（`:3236` 的 `mul_mat_add` epilogue、`:2948` 的 `lmm` 链、`:3361` 的 shared_q8 复用、
  `:5648` 的融合 router）→ 这些把**别的项**并进了 matmul 的尾部。
  `(w@x + res) + lora` 与 `(w@x + lora) + res` 是不同的浮点求和次序 ⇒ **不是 bitwise 改动**，
  必须走三门禁（确定性三跑 / KL-PPL+divprobe / needledeep NIAH）。代码在 `:3236` 让位正是为了守住这个次序。
⇒ 排期含义：P0 的第一刀只做 joined（bit 安全）；router/epilogue/shared_q8 三处各自单独立项、各带质量门，
其中 router（`:5648`）预期收益最高（每 token 24/32 个 router 在回落 ggml 链），但必须先过质量门。

### 2.3 每 token 的未融合投影数（可直接核对的量）
适配器落位规则（`src/model/qwen4/loopq4.rs:163-170`、`src/hf/loopq4.rs:796-800`）：核心的对**只在附加 pass 的槽上**
（pass 0 无适配器 ⇒ 未开 loop 时逐步 bitwise 不变），coda 的对 `coda_lora` **每 pass 都开**。

| 模型 | 核心层数 × 附加 pass | 核心未融合投影 | coda | 合计/token | 其中 router |
|---|---|---|---|---|---|
| qfn t2（`[16,32)`，coda_loras 8） | 16 × 1 | 208 | 8 × 13 = 104 | **312** | 24 |
| q4 t3（`[12,28)`，coda_loras 0） | 16 × 2 | 416 | 0 | **416** | 32 |

⇒ 这把 §59.33 的"mixer 通路税"从模糊的"未按行批处理"具体化为：**每 token 数百个投影在走未融合形状，
其中数十个 router 回落到 ggml 链**。也解释了为何 q4 t3 的落差远超 40→72 层的算术比。

### 2.4 P0 的做法与为什么它 bit 中性
- 现有语义：`Model::mm` 对带对的投影加 `x @ A @ B`，"the same two products, in the reference's order, over the same input"
  （`src/hf/loopq4.rs:788-790`）。
- 改法（不动权重字节、不动量化）：
  1. 组内共享输入 ⇒ **一次**下投影 `r = x @ [A_1|…|A_k]`（各 `A_i` 同 in-dim，横向堆成 `[in, Σr_i]`），
     切片 `r_i` 后各乘 `B_i`。每个成员的 in-dim 累加序列不变 ⇒ 逐位可保。
  2. 让 `joined` 把"成员带一对低秩"视为**批内附加列**而非整批拒绝（`:2768` 的那个 `any`）。
  3. `:3236` 的 epilogue 与 `:5648` 的 router 各自加"LoRA 项在融合尾部之后相加"的合法形态
     （代码已给出这个次序："the sum taken after the LoRA"）。
- 合法性来源是 Legion 自己的注记：`src/model/qwen4/loopq4.rs:12-14` 用"积之和 = 和的积"论证了拆分 entry GEMM，
  本改法是同一代数用于合并，方向相反但同一条理由。

---

## 3. 为什么折叠主干排最后（上游已否决，理由在码上）

`src/hf/loopq4.rs:792-796`（原文）："Nothing else about the projection changes, so the quantization the checkpoint
stored it in stays: **folding the pair into `attn_qkv.weight` instead would requantize a Q8_0 weight**
（these targets are Q8_0 and BF16 here, BF16 only in the FP8 base the reference describes）, and
**a merged copy of a replicated slot would cost the VRAM the expert cache lives on**."

两条理由各自的状态：
1. **重量化** —— sushi 的 `6932ee7` 正面接受它（"dequant → 加 → 按**原表示**重量化"，非 bitwise，过自家数值门）。
   我们若要跟，必须走三门禁 + NIAH；在 NVFP4 线上还叠加 `--nvfp4-cache` 的 scale 池账
   （`src/residency/experts.rs:1828-1836`：缓存栈另有一整套 per-expert F32 scale 行，折叠要同时改 scale 池）。
2. **容量** —— 对 Legion 是真代价：`--loop-share-weights` 已省下每附加 pass 452 张量 / 22.51 GiB（qfn）
   与 904 张量 / 16.19 GiB（q4），折叠即让这部分**按 pass 复制**回来（见 §4.2 的实测）。
   sushi 无此冲突，因为它是"一份权重、T 次访问"，Legion 是"槽位静态展开"。

⇒ 折叠主干的**上限高于 P0**（它一次性解除全部六条否决），但代价含"回吐已拿到的容量红利 + 非 bitwise + 周级"。
先做 P0：它解除的是否决的**触发条件**（有 lora_pair）而不是适配器本身，容量与量化都不动。

---

## 4. Legion 侧既有事实（评估的前提，均已核实）

### 4.1 loop = 槽位静态展开
- `src/hf/loopq4.rs:8-15`：`block_count` → `core_end + (T-1)×core_len + (n_layer-core_end)`；核心层每张量按 slot 名再注册；
  一个 slot 的权重/KV/state 属自己那级 stage（`engine::lm::Layout` 的前提）。`core_start`/`core_end` 必须同为
  `full_attention_interval` 的整数倍（`:352-357`）。编号正反函数：`slot()`（`:303`）/ `phys()`（`:313`），全仓唯一使用者 `src/hf/qwen4.rs:38`。
- `src/hf/loopq4.rs:520-531`：对已发布 GGUF **盘上字节不动**（高槽复用核心层 `file_index/offset/size`），
  但 loader 仍给每 slot 自己的常驻副本 —— 容量税的原始出处。

### 4.2 容量税已解决（默认开，且有实测）
- `src/cli/serve.rs:643-650`：`--loop-share-weights`（env `LEGION_LOOP_SHARE`）**`default_value_t = true`**；
  sidecar 权重、per-pass 适配器、每层 KV/state 仍按 slot；判定语 "it moves capacity, not output"；
  某 stage 不跑同层别的 pass 则保副本；`--no-loop-share-weights` 回旧形状。
- `src/engine/lm.rs:4902-4921`：共享表由 stage 切分推导，日志 `loop share: an extra pass's backbone is not loaded twice tensors=<省下> gib=<省下>`。
- `src/residency/experts.rs:1819-1827`：共享槽"takes no entry, no arena rows and no VRAM slots of its own"；
  `:3096-3108` `slot_owner()`/`shares_slot()`；tiered 访问一律经 `Self::lay(layers, &slot_owner, il)`。
- 实测：`logs/legion-4-20261212-010924.log` `layers 48 -> 64 slots (2 x [16, 32))` + `tensors=452 gib=22.5066`；
  `logs/legion-4-20261213-053825.log` `layers 40 -> 72 slots (3 x [12, 28))` + `tensors=904 gib=16.1947`。
- **共享完整性已判定**：`904 / 452 = 2.000` 精确、两模型核心层数同为 16 ⇒ 每个附加 pass 的骨干**全部**跳过，
  没有一项因两岛切分退回自带副本（若有回退，q4 t3 的两 pass 量不会正好是 qfn t2 单 pass 量的 2 倍）。
  每 pass 字节差（22.51 vs 8.10 GiB）与两模型每层重量级差一致。⇒ "调切分边界换共享"这条把手不存在。

### 4.3 专家驻留：回顾侧已按 pass 聚合，缺的是前瞻
- `src/residency/experts.rs:3859-3865`：每记录 `record_capped(mine, heat_pass_cap)` → `counts[e] += 1` → `decay(decay)`；
  记录按 slot 产生、按 owner 落层 ⇒ **同物理层 T 次 pass 的热进同一份缓存**。生产 `--expert-heat-pass-cap 1`（每条记录 ≤1，T 条 ⇒ ≤T）。
- `src/residency/ssd_experts/cache.rs:1-30`：LRU + 可选 per-expert 衰减路由热为主键、`:253` `victim()`、`:275` `victim_ahead(next)`。
- `visit_schedule`/`visit_layers`/`VisitSchedule` 在 Legion 全仓 **0 命中**。
- 运行时核对配方（先证再改）：开 `LEGION_EXPERT_COUNTS`（`experts.rs:5895`）比对 owner 层计数与 `T × tokens`；
  比值 ≈ T 则回顾侧成立、P1 只做前瞻；显著小于 T 则 P1 升级为"先修记录侧 multiplicity"。

### 4.4 P1 静态核对（2026-12-14，loop-mtp @22648ae，不占卡）

裁决 §4.3 的前提"先核对 multiplicity"静态完成，结论比分档预判更强：

1. **slot 映射无 multiplicity 问题**：`SsdExperts::new(layers)` 每物理层一份 cache + 一份槽位，
   loop 附加 pass 复用同一 slot（`src/hf/loopq4.rs` 高槽复用核心层 file_index 的同一口径）。
   回顾侧无需改记录，前瞻侧可直接在既有 `next`/`victim_ahead` 上做。
2. **比预判更严重的点**：ssd 驱逐路径根本不看热度。
   - `cache.rs::victim()` 有 heat 分支，但 `set_heat` 在生产侧**无 ssd 调用者**
     （仅 `ssd_experts/tests.rs`；`experts.rs` 的两处 `h.set_heat` 属 host-tier），
     `heat.is_empty()` ⇒ 生产退化为纯 LRU。
   - `victim_ahead()`（chunked 步的 later-piece 预测路径，loop 核心层每步必走）连 heat 项都没有：
     排序键 = (预测再访问时间, used)。`plan_ahead` 的文档口径是"每专家在 later pieces 中首个
     row"——对 loop 意味着**同一槽内同专家的本步重复访问不计价**：pass1 装入的专家，pass2
     到来前若被 pass3-占位者按预测挤掉，就是白读。
3. **修法（保持 bit 中性）**：`victim_ahead` 的排序键加 heat 项（与 `victim()` 同构：
   `(Reverse(next), heat 升, used 升)`），并给 ssd cache 接上与 host-tier 同源的路由热度
   （`predict()` 已在记 trace，热度可从同一 tally 取）。改动局限 cache.rs + ssd_experts.rs
   的 heat 注入点，驱逐次序变、数值路径不动。
4. **量判据（需 2 卡）**：loop boot 下核心层 `hit_rate`/`swaps` 每步配对（同 boot >=3 测丢首取中位）。
   若 ssd 线在 4 卡生产形状未启用（host-tier 才是主路径），本票降级为 host-tier 侧同款
   heat 空转检查——`host_tier::plan_ahead` 有 heat，先核它的数据新鲜度再动刀。

挂起：等 2 卡窗口（dev GPU2/5，冒烟+配对读数约 1 h）。

### 4.4 MTP-under-loop：能力已在，边界明确
- `src/engine/lm.rs:4892-4899`：`--loop` + `--spec mtp` 且无 `--spec-draft` 直接报错（自带头编号 `blk.{n_layer}` 被附加槽越过），
  给 `--spec-draft <head.gguf>` 即可用 loop 核心草案 —— 我们据此造的 `mtp-qfn-loop64-Q8_0.gguf`（`lane.env:195`）。
- sushi 侧不是"另一条能力"而是更省的回滚：`qwen4_qsa_state.zig:204` `LoopLayerExtra`、`:213-215` `rollback_gdn_peers`
  （附加 pass 的 GDN 槽随 pass-0 状态在草案部分接受时由 `rollbackQsaAux` 一并回滚）、`5e618d2` 回滚直写固定环槽。
- 对照：sushi 拒绝 `--loop` 与**外部** `--drafter`/`--tp` 共存（`docs/qwen4-arch.md` 末）⇒ "loop 必须关草稿"是外部草稿的边界，不是原生 MTP 的物理限制。

### 4.5 冷层与 loop 深度：隔离是副作用
- `Signature{model, pack, digest, quant, block_bytes, block_tokens}`（`conv_tier.rs:109-120`），条目按 `sha256(token ids)` 寻址，**键内无层编号**；
  `:365-374` 不等即 foreign。`digest` = 各 KV 池 cell 字节串接、`block_bytes = exec.conv_block_bytes()`（`lm.rs:7120-7135`），
  后者 = 各 stage KV 池之和（`exec.rs:1547-1560`）⇒ 深度变则每块字节变 ⇒ 旧条目整体 foreign。
- ⇒ 跨深度污染在码上不可能发生（好），代价是切深度 = 整层作废且**无归因计数**（`foreign` 与 re-quant/dims 变更混报）。
- 历史日志判不了这条：本 boot（`logs/legion-4-20261213-154005.log:46`）`live 110856 blocks 203.1 GiB (0 missing, 0 foreign entries 0.0 GiB)`
  但该 boot 无 `--loop`，近 10 次 4 卡 boot 均无 `looped core:` 行；两次 loop boot 的冷层是空的（`conv tier: 0 blocks`）。
  ⇒ 环层与 203 GiB 冷层从未在同一 boot 相遇。

---

## 5. 对参照与上游清单的修正

### 5.1 LoopCD 不是保真缺陷（清单的一处误读）
- 参照实现（Legion 的算术来源，见 `src/hf/loopq4.rs:8`）在 ω=0 时不施加：
  `refs/loopedqwen-next/src/looped_qwen_next/mlx_sidecar.py:69`（manifest 缺省 0.0）、
  `infer_cache.py:1049`/`:1143`（`apply_loop_cd=(loop_cd_omega != 0.0)`）、`loop_math.py:518`（0 即短路）。
- 在用两个 bundle 的 manifest 实测均为 `loop_cd_omega = 0.0`（qfn `default_t2`：`core_exit`/`mul_ref_rms`/`global`/`coda_loras 8`；
  q4 `default_t3`：`core_exit`/`rms_match`/`per_stream`/`coda_loras 0`）。
- ω=0.25 是 **sushi 自己的 qwen4 默认**：`refs/sushi/src/qwen4/qwen4_loop.zig:41-43` + `qwen4_flags.zig:14` + `arch/flags.zig:196`，
  即"未显式给且 manifest 留 0"时代入。⇒ Legion 的 `loopq4.rs:150-155` 拒绝非零 + 注释"the reference's LoopCD is off at 0"与参照同源。
- 附带账（清单未提）：sushi 里 ω>0 时**非思考请求要跳过 prefix 缓存的查/写/提交**（`qwen4_sched.zig:257`/`:271`/`:371`）
  ⇒ 启用它除数值账外还有缓存可用性账。
- 结论：LoopCD 列为**可选质量/效率实验**（改输出、非 bitwise、与我们的参照不同源），不进迁移主线。

### 5.2 上一轮摘要的两处事实错误已纠正
- LoopCD 与 `setVisitSchedule` 都在 sushi 的 **qwen4 路径原生存在**（非仅 DSV41）：
  `qwen4_loop_rt.zig:402`（`[B,L,hc*D]` 上按 `cd_rms_mode` 施加）、`:414`（`loopCdHiddenModeInto` 就地）、
  `qwen4_loop_test.zig:630`/`:967`（CPU F32 独立参考对等）、`:1025`（thinking/non-thinking 必须不同）、
  `qwen4_flags.zig:220`/`:222`（需 `--loop` 且 `depth>=2`）。⇒ 这两项成本不因"仅 DSV41"上调。
- `LoopKey{depth, digest}` 在 `src/qwen4/qwen4_prefix.zig:127`（`:137-146` 给 `diskLayoutKey` 加盐）；
  dsv41 侧的同名结构字段不同（`dsv41_plan.zig:2780`，无 digest），引用时勿混。
- 6 个引用提交均真实：`6932ee7` / `5e618d2` / `03c3c11` / `f298fbf` / `ce4cfc8` / `f716c3f`（HEAD `da565b5`）。

### 5.3 未核实项
- 清单称 1Cat 有"sm70 上自述 100% 无损的 MTP4/MTP5 轮次优化（−2.12..2.32 ms/轮）"：
  我在 `refs/1Cat-vLLM/docs/design/` 下**未找到该数字**。同族文档存在，可核到的是
  `sm70_flash_next_mtp4_default_profile.md:134`（28.0489 → 27.3963 ms/轮，+2.38% tok/s）。按未核实处理，不作立项依据。
- 1Cat 侧可核到、与我们 NVFP4 线同题的两处（不属本票，备查）：
  - `docs/design/sm70_qwen38_nvfp4_decode.md:6-10`：验收路径 = FP8 投影走 memory-neutral 的 QPN8 decode kernel、
    NVFP4 投影走 TurboMind W4A16、**不把 Marlin 回退计入结果**（与我们 QPN 平移 0~-10% 的实测同族）。
  - `docs/design/sm70_qwen38_flash_next_nvfp4.md:6-18`：NVFP4 线上共享专家 sigmoid 门在 overlap 阈值（256 行）以上被推迟、
    消费者只在 320 行以上采集 ⇒ 中间区间门未采集，出现空回复。可作我们 NVFP4 深窗异常的**已知上游病症**对照。

### 5.4 `--loop-exit-cos`（逐 token 自适应早退）：适用条件在本项目当前不成立
- 证据：`refs/sushi/docs/flags.md:114`、`docs/usage-loop.md:50`、`src/model.zig:154-155`、
  `src/settings_resolve.zig:366`/`:397`。语义 = 比较相邻 pass 的隐藏态余弦相似度，**pass 2 已与
  pass 1 一致时跳过 pass 3**，同时保持附加 pass 的 KV 环同步；阈值 `0.95..1`（`1` = 关）。
- 门（上游自述）：仅 `supports_loop_exit` 的架构（现为 DeepSeek-V4.1 on Sushi Cooler），且
  **`--loop-depth < 3` 直接拒绝**。⇒ 我们的 qfn `t2` 无可减深度；只有 q4a3b `t3` 用得上。
- 数值性质：**改输出**（每 token 深度不同 ⇒ 隐藏态不同），非 bitwise，须过三门禁 + NIAH；
  且它减的是"层数算术税"里唯一可动的那一段，与 §2.6 记的 −52% 算术税同题。
- 裁决：**随 loop 解冻一并挂账**，不单独立项。解冻条件见 §2.6 判决条（bundle 侧深窗 EOS 偏置修掉 +
  mixer 按行批处理落地）。届时它是 q4a3b `t3` 档的第一把便宜刀（无权重改动、无新 kernel）。

### 5.5 Floodgates 掩码草案：作者自述无实测，且其自身账显示不是墙钟把手
- 证据：`refs/loopedqwen/docs/FLOODGATES_EXPERIMENT.md:3`（"full-model acceptance and throughput
  **not yet measured**"）、`:7`（Qwen 只重复 16/64 层，`T=3` 下浅通道仍付 64 vs 96 层访问，
  "speedup is not assured"）、`:53`（"No claim of a measured LoopedQwen speedup is justified until
  Gate 1 runs on hardware"）、`:49`（方向性门 = 对串行 ≥1.2× 中位配对加速，且**必须再与 MTP 同框比**）。
- 另需训练件（readout A/B + 位置偏移，冻结骨干），与我们"零训练优先"的取舍相冲。
- 裁决：**判为不迁**，留档不占队列。若将来 MTP-under-loop（P3）落地后仍要抬接受率，再回看该文档的
  Gate 0/1 协议作为验收模板。

---

## 6. 判据与执行顺序

1. **P0 资格判据（不占卡 → dev 2 卡，只需读日志）**：改后 boot 的 `node fuse` 行（`sum_gate=` / `weighted_gate=`，
   见 `logs/legion-4-20261213-053825.log:32`）在 loop 下应出现非零成员；joined 组数上升、router 走融合形态。
2. **P0 数值门（首刀只做 joined，按 §2.2.1 定成最强档）**：同 prompt、同深度、同参数下，`bin-lorajoined` 的
   greedy 输出与在役二进制**逐位一致**（sha 比对，≥3 条不同长度 prompt，含 8K/64K/满窗各一）；
   任一条不一致即判行的逐位前提不成立，`LEGION_DEBUG_LORA_JOINED=0` 复测定位后再决定是否降级为三门禁。
   1K-token 段不得为长窗背书（既有纪律）。
3. **P0 速度判据（需 4 卡窗口，先申请）**：qfn t2 相对 t1 的**每 token tg 缺口**回收比例；
   对照 §2.3 的 312 / 416 个未融合投影数预测上界。不在 storm 窗判（§60.24）。
4. **P1**：先做 §4.3 的 multiplicity 核对，再改前瞻；判据为 owner 层 `hit_rate`/`swaps` 每步（同 boot ≥3 测、丢首取中位）。
5. **P2**：改后 boot 一行能分报"因深度作废 X GiB / 因量化 Y GiB"。

## 7. 纪律

- 每票独立验收，不与调度族（resident-budget/share/pipe/lend）混测 —— §60.24 已判其在深窗 storm 上无肉。
- 测量沿用配对协议：同 boot ≥3 测、丢首取中位；C4 及以上方差 8-9%，禁单样本结论；短窗不得为长窗背书。
- 测试实例只绑 `127.0.0.1:809x`，不复用 8090；4 卡生产窗口需先申请；跑完 restore 并验 8090=200；
  测试 flag 不得进 `lane.env`。

### 2.4 P0 验证记录（2026-12-13，dev 2 卡，qfn NVFP4 + t2 bundle + MTP）

双臂 = 同一二进制 `LEGION_DEBUG_LORA_JOINED=0|1`（首轮 `bin-lorajoined`@84ab8fe+补丁；
复跑 `bin-ljprobe` 加一次性日志证明开关确实换图）。夹具 `eval/ljar.sh`：127.0.0.1:8096/8097，
每臂 fresh conv-tier，三段 prompt（84/1612/4800 tok，greedy）。

| 量 | joined=0 | joined=1 | 差 |
| --- | --- | --- | --- |
| 输出 sha256（三次独立跑） | 6a3cf519… | 6a3cf519… | 逐位一致 |
| short wall / tg | 8.277s / 11.60 | 8.273s / 11.60 | ≈0 |
| mid wall / tg | 11.775s / 4.08 | 11.773s / 4.08 | ≈0 |
| long wall / tg | 25.713s / 1.87 | 25.573s / 1.88 | wall −0.55% |
| prefill step0 | 4638.90 ms | 4625.78 ms | −0.28% |
| decode step0 | 147.72 ms | 147.89 ms | +0.11% |

probe 证据：arm0 日志 0 条 `lora joined`；arm1 1 条（`blk 32, 2 members`——适配器落位规则吻合，
首条 joined run 的三成员中两个带对）。

**判读（改判 §2.3 的量级预期）**：
- **bit 安全成立**（§2.2.1 论证的实测闭环），补丁可无质量门直接进生产二进制。
- **单流 decode 的"未融合投影税"在本形状是噪声级**。原因：V100 mmvf 每输出行一个 block，
  joined 只减节点数/launch 数，不改每行读写字节；148 ms 步时里专家流式占大头，
  每 token ~百次量级的 launch 差 (~µs×百) 撑不起可测带宽。§2.3 的"312 个未融合投影"
  估计的是**次数**，不是**时间占比**——此票的真实价值因此是**解锁性的**：
  loop 包重新进入行合并类融合快路（joined/MERGED），后续"按行批处理"的刀
  （多行窗、rider 批内）不再被 loop 适配器一票否决。
- 4 卡 C2/聚合速度档不再为此票单独开窗；判据并入 loop 上线生产后的常规 deepprobe 基线。

**遗留**：`:2948/:3206/:3236/:3361/:5648` 五处整批拒仍是 loop 下未走的快路，但按 §2.2.1
属尾部合并类，非 bitwise，各自单独立项（router `:5648` 预期收益最高）。

### 2.5 dev 2 卡四臂分解（2026-12-13，bin-ljprobe，qfn NVFP4，rows=1 greedy）

夹具 `eval/lj2.sh` + 单臂补跑（`{loop,noloop} × {MTP shared/loop64, 无草案}`）。
decode 步时取 `LEGION_DEBUG_STEP_TIMING` 的 rows=1 均值；tg 取 mid/long 两段（short 段被首请求预热污染，弃用）。

| 臂 | step_ms | tg mid | tg long | 说明 |
|---|---|---|---|---|
| nln（无 loop 无草案） | **40.8** | 5.38 | 2.59 | 地板 |
| ln（loop 无草案） | **63.5** | 3.93 | 1.84 | ×1.556 |
| nl（无 loop + MTP） | 94.3 | 4.08 | 1.87 | 草案 +53.5 ms/步、无产出 ⇒ **接受率≈0** |
| l（loop + MTP） | 134.6 | 4.07 | 1.88 | 两项税近似抵消的巧合 |

**读数**：
1. **loop 纯步税 ×1.556 = 层数算术 ×1.333 × mixer/HC 残差 ×1.17**（64/48 槽，`--loop-share-weights` 生效
   tensors=452/22.51 GiB 不双载）。decode tg 地板 −36%，其中**可回收面 ≈ 11 个百分点**（mixer 按行批处理，
   sushi 零新 kernel 形态）；算术部分不可回收。
2. **"l≈nl 的墙钟一致"不是 loop 无税**，是草案税（+43 ms/步）与 loop 红利（loop64 头在 2 卡形状上接受率
   略高）近似抵消。单变量比较必须两侧都关草案。
3. **2 卡 greedy 上 MTP shared 头是纯亏**（接受率≈0，nln 5.38→nl 4.08）。生产 4 卡的 +60% 红利
   （§50.9）在 2 卡不成立，勿以 dev 2 卡读数外推草案收益。
4. 夹具事故：`/tmp/wmmock.py 8099`（12-12 11:51 遗留 mock，绑 127.0.0.1）导致 ln 臂两次 bind 失败退出，
   `ss -tlnp` 预检已补进纪律；`eval/6cap.sh` 缺执行位导致 l4chain 首轮阶梯秒退（已修，chain2 复跑）。

### 2.6 4 卡无草案配对 + 悬崖复测（2026-12-13，bin-ljprobe，boot 16:59 B2）

**needledeep2（win 262144，DTOK=512，FRACS=0.25/0.5，tier fresh，无草案）**：
- frac 0.25：`ptok=261377 ok=False finish=stop wall=0.4s`（热重放空回复，**与 §59.15 同形的末形悬崖**）；
- frac 0.50：`ok=True finish=length wall=29.9s`。
⇒ **悬崖在无草案路径上复现（1/2）**，坐实 §59.30-L 臂的"草案非悬崖必要条件"读法：病在 loop 数值本身
（附加 pass 的深窗隐藏态把贪心首 token 顶向 EOS），不是 loop64 草案头、不是轮转/准入形状。
**质量结论维持：loop 不进生产**（§59.15 纪律：空回复是用户可见事故，先于速度）。

**速度阶梯（同 boot，两侧无草案）**：
两侧剥离全部草案旗标（B1 = lane.env 派生去 spec；B2 = B1 + `--loop default_t2 --loop-depth 2`），
同二进制 `bin-ljprobe`、各自 fresh tier、127.0.0.1:8099、8090 停流独占。

| 臂 | C1 tg | C2 聚合 (sum_tg) | C2 乘算比 | 满窗边 |
|---|---|---|---|---|
| B1 非 loop | 31.16* | 47.7 (23.88/23.79) | ×1.53 | PASS 2/2 |
| B2 loop t2 | **17.32** | **25.85** (12.90/12.95) | ×1.49 | C1 length 满 |

* B1 的 C1 形状 `finish=stop`（346/484，rate 仍有效）；B2 的 C1 满边缘。

**读数**：
1. **4 卡无草案 loop 税 = C1 −44.4%、C2 −45.8%**。2 卡步级地板是 −36%（§2.5），4 卡额外 ~8 个百分点
   （每卡层数 12 vs 16 下 mixer/HC 占比更高，方向与 §59.33 的"未按行批处理"一致，未再细分）。
2. **乘算行为 loop 与非 loop 同构**（C2/C1 ×1.49 vs ×1.53）——rider/lend 病不是 loop 引入的，loop 只是整体缩比例。
3. **MTP 在两条线上的增益不对称**：非 loop 31.16→46.4（+49%，§59.30-N 形），loop 17.32→21.23（+22.6%，s99）。
   loop64 草案头的接受率红利在附加 pass 上被稀释。
4. **判决（对用户 30% 门的直接回答）**：mixer 全回收的理论上限 ≈ 步级 −25%（层数算术），
   但 4 卡观测比步级地板再差 8-19 个百分点且来源未细分；即便全部追回，−25~−33% 也只贴门沿，
   **叠加未愈的深窗 EOS 悬崖（无草案臂 1/2 复现，质量事故级）——loop 维持不上生产，挂账结案**。
   重启条件（记入备忘）：bundle 侧修掉深窗 EOS 偏置（或采样侧 min-tokens 补丁）+ mixer 按行批处理落地并过三门禁，
   届时 qfn t2 预期 ≈ −30%，q4a3b t3 的算术税更重（−52% 级），收益优先级应重估。

**夹具修正（本次踩坑）**：`eval/6cap.sh` 缺执行位（chain1 四臂阶梯全秒退，已 `chmod +x` 并复跑）；
链2 脚本 `eval/l4chain2.sh`（无 needle 版）。B2 引擎日志 `f5/l4/engine-b2.log`，B1 `engine-b1.log`。

### 4.5 graph-key phys 去重定价（2026-12-14，静态）

`GroupShape`（`src/model/core.rs:633`）首字段即 `slot: usize`，且 kept graph 列表按
`Vec<(Vec<GroupShape>, KeptGraph)>` 精确匹配（`mtp_graphs.rs:58/154`）。⇒ loop 的核心层
每 pass 各建各的图：**t3 时同一物理层的 decode 图存在 3 份**（权重字节经
`--loop-share-weights` 共享了，图对象没有）。

- 成本面：每份图的 capture 时间（boot/重捕时付）、图内 device buffer（kept graph 持有
  compute buffers，见 `freeing.rs` 的 1.5-2 GiB/阶段口径）、graph 数 × NVML/驱动侧管理开销。
- 去重条件：键从 slot 换成 phys 需要图内张量指针与槽位解耦——`SsdLayer`（`ssd_experts.rs:668`）
  的 weights/scales 张量是按 (layer,mode) 建的，slot 复用时本就同张量；`lend_decode.rs`
  的失效规则按 shape 分组，也兼容。真正的刀口在 `capture.rs` 的 saved-state 捕获按
  `g.slot` 记账（seq 池按槽）——这是**运行时槽位**不是权重槽，不能去重。
- 结论：图去重收益 = 附加 pass 的 capture 与图 buffer 内存；不是每步算力。属"boot 期与
  VRAM 余量"票，不是 tg 票。若 P4/folded-trunk 之后 loop 图仍多份，再单独立项；
  现状先记价格，不动刀。

---

## 6. 结案（2026-12-14，用户裁定）

loop 线停止跟进：有证伪表明 loop 不提升模型质量/任务表现，§2.5/§2.6 的账也显示性能是净亏
（t2 每 token −36%、C1/C2 −44~46%）。P1（访程序列）、P3（MTP-under-loop）、P4（折叠主干）
全部取消，不再排期。本文档保留为已支付学费的记录：六条融合快路对 LoRA 的整批否决、
GroupShape 按 slot 建图、P2 的 loop 形状冷层分账（已合入 63.23 二进制，作为数据卫生保留，
不影响非 loop 路径）。

生产模型定档：qfn NVFP4 非 loop（bin-coinit → bin-6323 提升链）。
