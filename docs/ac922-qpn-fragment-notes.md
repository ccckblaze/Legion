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
