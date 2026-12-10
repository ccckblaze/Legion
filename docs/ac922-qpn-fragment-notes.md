# AC922：QPN fragment-order 口径对照（Cat-vLLM #1747 vs 落点一）

纯读码票（路线建议 #1，2026-12-09 夜）。对象：`refs/1Cat-vLLM` @`b6a8328e7a`
（PR #1747，12-06 已在本地 checkout 的 --all 历史里）。目的只有一件：确认我们
NVFP4 线挂账的"落点一（host 锁页 arena 启动期就地重排，不产第二份 pack）"
在同族硬件（AC922/V100/POWER9）上有活的上游先例，并钉死字段级对齐。

## 1. 上游先例：in-place、byte-equal、无第二份 pack

- `vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py`
  模块头明示：权重"**permuted in place into mma.m8n8k4 fragment order at load
  time**"；`:380` 的 `re-permute ... in place (byte-equal permutation; shapes and
  footprint unchanged)`，且"**Every serving path below reads this layout; there is
  no checkpoint-layout copy left afterwards**"。
  ⇒ 姊妹线"要重排就得再备 65+ GiB 第二份 experts.bin"的前提在**按 arena 重排**的
  路线上同样不成立——上游用 Python 在 load 期就地做完，footprint 不变。
- 前置条件：`N % 32 == 0 且 K % 64 == 0`（`qpn_prepack` 显式校验）。我们专家矩阵
  的形状要逐一对这条（NVFP4 的 16-block 只保证 K%16，K%64 是新增约束，dev 侧先核）。

## 2. 字段对齐表（我们的锚：`csrc/sm70_turbomind/ops/nvfp4_qpn2_layout.cuh`）

| 字段 | 上游 `qpn_prepack`（Python，产出侧） | `nvfp4_qpn2_layout.cuh`（消费侧） | 判定 |
|---|---|---|---|
| 码序 | `[tile N/32][group K/16][lane 32]×8B` | QPN2 native：`(tile*groups_k16*32 + lane)*8` | **一致** |
| nibble 序 | 交织 `korder=[0,2,4,6,1,3,5,7, 8,10,12,14,9,11,13,15]`（配对 `(i,i+4)`=相邻-k B 片段对） | 头注"Both layouts use E2M1 nibbles ordered [0,2,4,6,1,3,5,7] per K=8" | **一致** |
| 行映射 col | `((lane>>2)&3)*8 + (lane&3) + (lane>=16)*4` | TurboMind 变体同款表达式（native 变体直接按 lane 平铺） | **一致** |
| scale | 独立 raster `[tile][group][lane 32]`（32 lane 广播同一字节） | 独立 sb（`g*32` 步进）或 **BundledScales：码+scale 捆进 288B/group stride**（256B 码 + 32B scale） | 上游存两平铺件；捆版是我们锚文件里的第三形态，密度相同 |
| 字节密度 | (256+32)/512 码 = **0.5625 B/码** | 同款数学 | **一致**（与 `block_nvfp4` 36B/64 值同密度 ⇒ slot 尺寸、缓存预算、`SLOT_COPY_DIRECT` 整块搬运假设全部不动） |

## 3. 与路线建议的一处口径差（记录，不纠结）

建议稿写的 ScaleMode 是 "NVFP4_FP8_16 / **FP8_BLOCK_128**"；代码实际是
`SCALE_NVFP4_FP8_16 = 0, SCALE_MXFP4_E8M0_32 = 1`（`skinny_moe_qpn_sm70.cu:45`）。
第二档是 **MXFP4 的 E8M0-per-32**，不是 FP8-block-128。对我们无影响：NVFP4 走
`SCALE_NVFP4_FP8_16` 分支，且 Python 侧 `scale_group=16` 默认即 NVFP4 形态。

## 4. 结论与下一步（对应路线 #2，不在本票动）

- 落点一的**上游存活先例成立**：in-place 启动期重排、字节等积、无第二 pack——
  "QPN2 重排档"从"周级赌注"改判为"有同族硬件先例的可验证路线"。
- 仍不改判死的部分：姊妹实测"现 pack 平移 = 0 到 −10%"照旧有效（那是**不重排**档）；
  重排档要过我们自己的前置——`STRATA_DECODE_TIMING`/Legion 等价窗口分解自证 61% 段，
  以及 K%64 形状核对。本票不启动开发。
- 若后续做 dev 原型，产出侧直接按 `qpn_prepack` 的字段序生成（与消费端 native+
  独立 sb 对齐），比 BundledScales 捆版少一个变体要维护。

## 5. 口径纠正（2026-12-10 读 Legion 侧消费端）：重排的 tile 必须跟我们 kernel 的 warp 分配，不是上游的

上面 §2 的判定是"上游产出侧 ↔ 上游消费侧（`nvfp4_qpn2_layout.cuh`）"两端的自洽，**没有核对
Legion 自己的读形**。补上，因为照抄 §2 的摆法会写出一份对我们 kernel 依然不连续的 pack。

- **我们的 mv（decode）读形**：`src/cuda/nvfp4_mm/common.cuh:629` 的行是
  `row = warp*16*MI + i*16 + h*8 + lane/4`（一个 warp 只覆盖 **8 行**，`lane/4`），而 `:645` 每
  lane 每次读 **2 字节**：`*(const uint16_t *)(rows[i][h] + 4 + 8*s + 2*(lane % 4))`——`+4` 跳过块
  首 4 个 scale 字节，`8*s` 是第 `s` 个 16 值 sub-block，`lane%4` 是该 sub-block 里本 lane 的
  4 个码。s 循环 4 次 ⇒ 每 lane 每块共 8 B，但**分成 4 条 2 B 指令**，每条 warp 事务落在
  8 个互不相邻的行窗口上（行距 `LDW`）。这就是姊妹口径里"8-byte lane 读散射"在本树的确切形状。
- **上游的读形不同构**：`Nvfp4Qpn2CodeReader` 是"lane = 一列（32 行 tile 内一行）、每 lane 每
  K16 组一次 `__ldcs(uint2)` 8 B"（`nvfp4_qpn2_layout.cuh:29-41`）。它的 `[tile N/32][group K/16]
  [lane 32]×8B` 之所以连续，是因为它的 warp 一次覆盖 32 行的同一 sub-block。我们的 warp 一次覆盖
  8 行的 4 个 quarter——**同一摆法在我们这里仍是 8 段散射**。
- 于是 dev 原型有两个形状，成本差一档：
  - **形状 A（照上游）**：要先把 mv 的片段分配改成"每 lane 一列 × uint2"（动 MMA 的 row↔lane
    映射，`common.cuh:629-645` 与 h/i 两层循环一起重写），布局照 §2。即
    `docs/ac922-nvfp4-fragment-order.md:129` 说的"改成每 lane 一列的内核"。
  - **形状 B（照自己）**：布局改成 **8 行 tile × sub-block-major**——`[tile8][block][sb][8 rows × 8 B]`
    加 scale `[tile8][block][8 rows × 4 B]`；kernel 只把 s 循环的 4 条 2 B 读换成 1 条 `uint2`
    读再寄存器内拆（`lane/4`、`lane%4` 的映射不动，MMA 不动）。单条 warp 事务 = 8×8 = 64 B 连续。
    密度守恒同样成立：每 (tile8, block) = 8×32 码 + 8×4 scale = 288 B / 512 值 = 0.5625 B/值，
    与 `block_nvfp4` 的 36 B/64 值同 ⇒ 槽字节（`slot_bytes = Σ t.nb()[2]`，
    `src/residency/experts.rs:2060`）与缓存预算不变。
  - 形状 B 是"只改地址算术"的那条，应当是首选原型。
- **两 kernel 共用同一份字节的账**：`pick_grouped`（`src/model/nvfp4_mm.rs:1437`）按每专家
  pairs 在 mv 与 grouped GEMM 之间选，pre-fill 与 decode 读同一 staged 字节。GEMM 侧
  （`common.cuh:35`）明确保**物理 k 序**、每 lane 每行一次 16-bit load。8 行×sub-block-major 之后
  GEMM 一行的 32 码字节散到 4 处，地址算术要跟着改（不是不可能，是**这笔票里第二条必须动的
  kernel**，§4 的"少一个变体"结论按形状 B 要重述为"一个布局、两条 kernel 的地址都改"）。
- **定价纪律**：形状 B 的收益就是"扇区"那一项（`docs/ac922-nvfp4-fragment-order.md:104` 估 32→9；
  按 8 行 tile 的算术应是 8 条事务 ×4 步 = 32 → 8）。R5n 已证反量化指令量不是约束（折叠 +1.8 %），
  所以这条票的全部价值 = 读形，必须先有 kernel 单测时间（`nvfp4_mm/bench`）再谈上生产；
  上游那 24 % 微基准来自"权重全驻 VRAM + 无 host-tier 流式"的工况，与我们不同题。
