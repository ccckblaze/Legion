碎片序（fragment-order）就地重排：把 NVFP4 专家喂进 Volta HMMA 的方式改成内核自己的读序

状态：**从"主刀"降为"残值 + phase-4 的布局前置"**（2026-12-05，两道门都跑了）。

- **R5h 已答**：fused op 在 NVFP4 上**中性**——`out/r5h2/nvf4096f0` 与 `nvf4096f1` 的 tg、
  TTFT、MB/tok、host_share 全部同档（TTFT 66.35 vs 66.34），boot 日志对 fused 零留痕。
- **R5j 改了坐标系**：`LEGION_NVFP4_STAGE=1` 在 dev 2 卡跑通，prompt 步
  `pre_exp_host_gb=0`，专家 host 字节 **116.8 → 12.1 MB/tok**（UD 是 13.9）。也就是说
  重排要修的"投递寻址"被 staging 直接绕过去了：32K 冷 prefill 293 → 384 tok/s，
  而 staged 之后每 token 反而比 UD 少搬字节，仍慢 1.85× ⇒ **剩下的在算子里，不在字节里**。
- 本文继续有效的那部分：残余 12 MB/tok 的流式读、decode 未命中回填、以及 phase-4 若改写
  成"每 lane 一列"的内核，布局就该按本文摆。`tools/nvfp4_layout_probe.rs` 给出证据：
  plane 与 fragment 均逐位往返（2,369,216 值），每 warp 步扇区 32 → 18 → 9，
  密度恒等 0.5625 B/值。

勘误（同一分支已改）：probe rev1 的 `ggml_value` 用了 vLLM 的"顺序成对"nibble 约定
（byte0 = k0,k1），而 ggml 是 `byte j → 值 16s+j（低）/ 16s+8+j（高）`。rev1 两侧共用同一
错约定，所以它的往返"通过"了对 pack 格式的错误论断。rev2 以 `dequantize_row_nvfp4` 与
`Piece<T_NVFP4>` 注释为准重写，并把 fragment 的置换自检限制在物理 nibble 0..15。
参考实现：`refs/1Cat-vLLM/csrc/sm70_turbomind/ops/nvfp4_qpn2_layout.cuh`（读端，
`BundledScales` 的 288 B stride = 256 B 码 + 32 B scale，一组 16 值恰好一个 NVFP4 sub-block）与
`nvfp4_qpn2_sm70.cu` 的 `nvfp4_qpn2_prepack_codes_kernel` / `prepack_scales_kernel`（摆端）。

## 1. 为什么是"启动期把锁页 arena 就地重排"

- **不是第二份文件。** 姊妹线"重排要再要 65+ GiB 盘"的前提是按"重排产出一包新
  experts"想的。我们的 host 侧本来就是一份锁页 arena（`src/residency/cuda.rs:686-700`
  的自定义 ggml buffer type，按 NUMA 节点把路由专家切成 `host_arena_split`），
  GGUF mmap 只是数据来源。重排发生在 **mmap → arena 填充**这一步：写序换成碎片序，
  字节总量严格不变，只需按专家切片的有界 scratch。
- **密度恒等，槽位与搬运零改动。** QPN2 的 32 lane × 8 B 码 = 256 B / 512 值，
  加 32 B 捆定 scale = 0.5625 B/值，与 `block_nvfp4` 的 36 B / 64 值同密度。
  slot 尺寸、VRAM 预算、`expert_cache_mib`、host→C2C→VRAM 的整块 upload 路径全部不动；
  permute 每专家只付一次（boot/warm-up 期），驱逐-回填不再重复付费。
- **落点二否决（ingest kernel 现排）**：每次 miss 回填都重付 gather，且与整块
  coalesced upload 的快路打架。只配做 dev 原型，不进生产。
- **落点一只加启动时间**：67 GiB 的读置换在 POWER9 上约 1-3 分钟，可按层 lazy 摊进
  warm-up；启动自述会打 `nvfp4 layout=fragment` 与耗时。

## 2. 布局规范（从 refs 移植，含换算到本 pack）

QPN2 数组按 **[N/32 tile][K/16 group][lane uint2]** 排列；BundledScales 时每组
288 B = 256 B 码（32 lane × 8 B）+ 32 B scale（每 lane 一个 e4m3，管该列该组的 16 值）。

- lane↔列：`col = tile*32 + ((lane>>2)&3)*8 + (lane&3) + ((lane&16)?4:0)`。
- 字节内 nibble 序 **[0,2,4,6,1,3,5,7]**：物理 k 到逻辑 k 的置换
  `logical = (physical & 8) + ((physical & 3) << 1) + ((physical & 7) >> 2)`
  （`qpn2_logical_k`）。一个 uint2 = 一个 lane 在一个 K16 组里的 8 个 nibble 对。
- 换算到本 pack：NVFP4 的 UE4M3 sub-block scale 本来就管 16 值，`d[s]` 即该组的
  e4m3 字节，直接进捆定 scale；per-expert 标量（`blk.N.ffn_{gate,up,down}_exps.scale`，
  已在 fused scale pool，`src/residency/experts.rs:474/481/2134`）保持 epilogue 乘，
  与 P1 现行为一致。refs 的 `effective_scale = half(e4m3 × global)` 一次舍入的约定
  **不照搬**——我们 e4m3 在核内精确进 half2（E2M1×UE4M3 六位尾数，F16 精确），
  global 留在 epilogue，舍入面比 refs 更小。
- 内核读端一个 `__ldcs(uint2)` 就拿齐 HMMA B 片段：无跨行散射（姊妹 QPN2 的败因）、
  无核内 permute。warp 每步取 32 lane × 8 B = 256 B 连续，coalesced。

## 3. 我们侧的锚点（现成与要动的）

| 面 | 锚点 | 动作 |
|---|---|---|
| host arena | `src/residency/cuda.rs:809`（`arena_set`，GGUF mmap 落进锁页 arena 的唯一漏斗）、`:2207`（`tiered_set`，tiered buffer type 同构）| 就在这一步按 `LEGION_NVFP4_LAYOUT` 选 原样/重排；默认 `block`=现行为，按专家切片用有界 scratch |
| tiered/scale pool | `src/residency/experts.rs:74`（`nvfp4_fused`）、`:2204`（pool 分配门）| fragment 布局仅在 fused 车道合法，旗标合成一条门 |
| 算子选择 | `src/model/core.rs:5501/5518`（tiered 分支的 fused 门）| `supported_as` 增 NVFP4-fragment 规则（K%64、行距、`n_embd%256`）|
| 内核 | `src/cuda/moe_gemm.cu:449`（`Piece<T_NVFP4>`）、`:1749`（dispatch）、`:122/1363`（标量 epilogue）| 新增 `Piece<T_QPN2>`：lane 寻址 + uint2 load + 捆定 scale 取出；epilogue 不变 |
| 断言 | 启动自述 `expert_cache_mib`、`expert_host_mib` | fragment 车道必须与 block 车道逐 MiB 相同（密度恒等的哨兵）|

## 4. 阶段与验收

- **P0 布局单测（CPU，1 天）**：`block_nvfp4 → QPN2(+捆 scale) → F32` 的往返与
  `ggml-quants.c` 的 `dequantize_row_nvfp4` 逐值相等；置换式与 refs 的
  `test_nvfp4_qpn2_dequant.py` 口径对拍。device 上再验 HMMA 片段配对
  （我们的 tile↔k 映射与 vLLM 不同，配对必须自证，不许继承）。
- **P1 arena 重排（1 天）**：env `LEGION_NVFP4_LAYOUT=fragment`（默认 off=bitwise 不变），
  填充步置换 + 按层 lazy；启动打耗时与字节恒等哨兵。
- **P2 内核（1-2 天）**：`Piece<T_QPN2>` + dispatch；单测 = 同一批 (expert, x) 上
  block 车道与 fragment 车道对 F32 参考的误差同档。
- **P3 数值裁决（与 phase-4 P3 合并，1 天）**：R5e 的 fixture5 digest 分歧
  （`746c2d4e0ca2f745` @FUSED=0 vs `d788cf68a4affcba` @FUSED=1）**必须先裁决**——
  对 pack 的 F32 参考逐 logits 比，谁偏离谁改；然后 det×3 / KL / NIAH / acc 哨兵全套，
  1K-token 段不背书。这是 fused 车道能否存在的先决门，速度再快也不豁免。
- **P4 配对臂（4 卡，1 天）**：对照 = UD 产线同夹具（lone PP、tg 8/32/65K、123K C1/C2/C4、
  满窗 C2）。采纳线：prefill/tg/带内聚合全部进 UD 的 ±10%，三门禁绿，boot 归档。

## 5. 风险与回滚

- HMMA884 的 B-fragment 配对是本文唯一"必须自证不能继承"的点，P0 的 device 单测就是为它设的。
- `host_arena_split` 的 NUMA 落位保持：重排在各节点 slice 内做，不引入跨读。
- 回滚 = 去 `LEGION_NVFP4_LAYOUT`，重启即 bitwise 回到今天。

## 1b. 2026-12-05 修正：refs 的红利要拆成两块，大的那块不要布局

读 `refs/1Cat-vLLM/csrc/sm70_turbomind/ops/nvfp4_qpn2_sm70.cu` 的内核本体，它的速度由两件独立的事组成，
之前混为一谈：

1. **反量化代数**（`dequant_e2m1x8`:145、`fp8e4m3_to_half2`:105）。把一个 E2M1 码的 F16 位型写成
   `sign<<15 | 指数域落在 10..11 | 尾数位 9`，该位型恰好等于「码 × 2⁻¹⁴」；`e == 0`（E2M1 的次正规码
   0 和 0.5）自动落进 F16 次正规，**不需要任何特例**，于是一次精确的 ×2¹⁴ 重整 + 组 scale 就得到值，
   舍入次数与我们的现路径相同。8 个 nibble 只要 4 组 shift/mask（约 20 个整数指令 ≈ 3 ops/值）。
   我们的 `e2m1_bits`（`src/cuda/moe_gemm.cu:420`）逐码拼 `14 + e` 并带两处三目，约 13 ops/值。
   **这一块与字节摆法无关，任何布局下都能吃**，已单独落地（`Piece<T_NVFP4>::part` 改折叠，
   `tools/nvfp4_e2m1_fold_exact.rs` 是它的位级门：16 码 × 256 scale 全组合、随机 36 字节块的整条
   `part` 路，数值全等，唯一位型差异是码 8 的 ±0 —— 现路径本来就把 `-0` 归一成 `+0`）。
2. **布局**（`nvfp4_qpn2_layout.cuh` + `nvfp4_qpn2_prepack_codes_kernel`）。它买的是**读形**：每 lane 每
   K16 组一次 `__ldcs(uint2)` 拿齐片段，warp 每步 256 B 连续。折叠落地之后，布局的**残值**只剩两条：
   每 warp 步扇区 18 → 9，以及省掉折叠路为凑相邻对而做的 2 次 `__byte_perm`（每 4 值）。
   都比第 1 块小，排序照旧在 profile/trim/E1 之后。

两处口径修正（照抄上游会踩）：

- 本文原写作"`SLOT_COPY_DIRECT` 的整块搬运假设不用动" —— 那是 **Strata 的 env，Legion 树里没有**
  （`grep -rn SLOT_COPY_DIRECT src/` 空）。Legion 侧的同一假设是 residency cache 的整槽 upload，
  结论不变（密度恒等 ⇒ 槽尺寸与预算不变），但别按 Strata 的旗标名去找。
- refs 的 `effective_scale = half(e4m3 × global)` 一次舍入**不照搬**（本文 §2 已记）：我们 e4m3 在核内
  精确进 half2，global 留在 epilogue，舍入面比 refs 更小；`fp8e4m3_to_half2` 的位技巧（`&0x7f << 7`
  再乘 2⁸）会把 e4m3 的 NaN 字节带成 NaN half，而 ggml 与我们的 `ue4m3_half` 都把 NaN 读成 0，
  换写法时要保留这条 guard。
- 若真做启动期重排，**`arena_get` 与任何 CPU 侧读者会读到重排后的字节**（`src/cpu/` 的专家算子、
  `nvfp4_*_bench` 系列、质量探针）⇒ 布局必须是"仅 fused 车道合法"的合成门，不能只加一个 launcher 旗标。

## 2026-12-05 实测收口：折叠 +1.8 %，布局失去它在 prefill 上的最后理由

- 折叠已落地（`Piece<T_NVFP4>::part`），R5n 定价 **770 → 784 tok/s（+1.8 %，boot 漂移内）**：反量化的
  整数指令量不是约束。⇒ 布局那条路原本要省的"地址数学 + 扇区"更不可能是约束。
- 同一次 R5n 把坐标系换掉了：`LEGION_NVFP4_FUSED=1` 让同一 staged boot 的 32K 冷 prefill
  386 → 770（+98 %），4 路 11.5K 聚合 4.78 → 9.20。**之前"每字节 SM 工作量 = 1.85×"是拿未接 fused 的
  NVFP4 比已走 fused 的 UD 得出的**（`core.rs:2065` 的 `MoeKernel::Auto` 与 `moe_ffn::supported` 的
  scale-pool 门），不是 sm_70 的税。
- 于是本文的排序再降一档：**prefill 侧不再需要布局**；只有当 decode 侧改写为"每 lane 一列"的内核时，
  §2 的摆法才是那个内核的前置。启动期就地重排的可行性结论不变（专家字节确实在我们自己的锁页 arena 里，
  `arena_set` 是唯一漏斗），但那是"若将来改内核才用得上"的资产。

## 2026-12-12 收口：布局的战场在 decode 道；P2 工作单（读点清单 + 锚点更正）

两条新证据把排序钉死（fused 车道步级证据，docs/ac922-nvfp4-loop-ops.md §59.20 附注）：

- `MOE_FFN_MIN_TOKENS=64`（`src/model/core.rs:489`）⇒ decode/verify 步（n<64）**不进 fused 池**，
  走 `src/cuda/nvfp4_once.cu` 的 #836 每步一读 matvec；fused 的 `Piece<T_NVFP4>` 只吃 prompt 图。
- prompt 侧红利 phase-4 已兑现（386→770）；tg 的 61% 专家乘积段在 decode 道上 ⇒
  **布局残值全部体现在 nvfp4_once 的读形**，plane 是 bit 恒等的中间档，"每 lane 一列"是终形。

### 读点清单（重排后必须同步改址的全部消费者）

| 读点 | 现状 | plane 档动作 |
|---|---|---|
| `src/cuda/nvfp4_once.cu` mv 核（`b = vx[m] + i*stride_row_x + kbx`，12 处 `block_nvfp4`）| 36B 跨步：warp 每步 32 扇区 | codes `(kb*rows+r)*32`、scales 独立区 `(kb*rows+r)*4`；nibble 配对不变 ⇒ **逐 bit 恒等可宣称** |
| `src/cuda/moe_gemm.cu:457` `Piece<T_NVFP4>`（fused/P 道）| 同上 | 同构改址（rows 需入 dispatch 参数）；P 道不在热路径，可后置 |
| slot ingest（residency 整槽 upload）| 字节 1:1 | 不动（密度恒等 ⇒ 槽尺寸/预算不变，启动自述逐 MiB 相等作哨兵）|
| CPU 侧读者（`src/hf/nvfp4.rs` 解码参考、`src/model/qwen35/tiny.rs`、bench/探针）| 按 block 寻址 | boot 门：`Layout::get() != Block` 时拒绝或改址；默认 off = 现网 bitwise 不变 |
| arena 填充 | `src/weights.rs` Job/`Dest::Host` 直写（**更正**：§3 表里"arena_set 唯一漏斗"不成立，weights.rs 绕过 `arena_set`）| `repack_inplace` 挂在 Job 的 slab 落地后，按专家切片、scratch=1 slab；`src/residency/nvfp4_frag.rs` 已带三测（值恒等 + 置换不变量，含 640×2560/2560×640 实形）|

### 验收线（P2）

1. 换布局 boot 哨兵：`expert_cache_mib`/`expert_host_mib` 与 block 道逐 MiB 相等；repack 耗时入 bootfacts。
2. plane 道数值 = block 道逐 bit（tg 带 det×3 同 sha 即成立——plane 不移动 nibble 配对，只移动字节落位）。
3. 配对臂：同 boot `LEGION_NVFP4_LAYOUT=block|plane` 各跑 deepprobe 分带 + 2×满窗 C2，判据 tg 中位 +2% 起（扇区 32→18 的理论份额按实测裁决，不预设）。
4. fragment 档（每 lane 一列）等 plane 定档后再开：那是 mv 核的结构性重写，验收走 §4-P3 全链。

## 2026-12-12 第二更正：decode mv 道的读形已近最优，P2 降级为"重写前置资产"

读 `src/cuda/nvfp4_once.cu` 的装载环（`:291-318`）定形：每 warp 步 = `kb_lane = lane/2` 的
**16 个 K 方向连续块** × RPW 行，即每行一条 576 B 连续段（16×36 B，含各自 4 B scale 词）。
block 布局的 36 B 跨步**在 k 方向本来就是连读的**——warp 每步 18-19 扇区，理想 18。
§3 表的"32 → 18 → 9"扇区账是 `Piece`（lane=行）的读形，不适用于 mv（lane=k 块）。

⇒ 结论修正：
1. **plane/fragment 重排对现役 decode 道增益≈0**，不是中间档，是重写前置档。
   深窗 tg 的 host-wait（26%）是**串行等待形**（C2C 只吃到 roof 的 20-33%），
   对治把手在预取×并发（窗间专家预取）与轮转窗（层 2），不在寻址形。
2. P1 模块（`src/residency/nvfp4_frag.rs`，三测全绿）保留为资产：
   若 decode 将来改 mma 形态（"每 lane 一列"、m8n8k4 片段），fragment 布局是那个内核的前置；
   开火条件 = 先做步级测量证明 mv 的**装载扇区/指令**是 decode 时长的一阶项（现证据反对）。
3. 排序交还层 2（`can_lend`/`micro_for`/riders）与窗间专家预取。本票不动生产。
