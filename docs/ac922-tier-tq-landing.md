# tier-TQ（V-only 冷层 codec）P0 落地方案（读码核实版）

票面：`docs/ac922-revive-decode-fix.md` 尾章（f7fac466 parked proposal，V-only，按 2x 满窗现价）。
本文 = P0 读码结论：前提逐条核实 + 改动面文件清单 + 内核形状 + 设计分叉。基线分支 `coldtier`（dd1e160 起），生产形状对照 boot `legion-4-20261209-220127`。

## 1. 前提核实（全部成立，两处需修正票面表述）

**1.1 TurboQuant 原语现成，CPU 参考实现完整。**
`src/model/core/turboquant.rs`：`Layout{d,n_kv,bits}` 提供 `encode(seed, x, cell)` / `decode(seed, cell, rotated)` / `head(cell,h)`；`Cache{layout,seed}` 是算子侧描述；`cell_bytes(d,n_kv,bits)` 给线宽。编码 = 逐 head：范数 F16 + `R = H·D/sqrt(d)`（sign 由 seed 导出）旋转 + Lloyd-Max 2^bits 质心索引，索引按 bit-plane 打包（组 32 值 × bits 个 u32）。`head_ok`：d ∈ {64,128,256,512}，qfn head_dim=128 达标。
`src/model/core/kv_type.rs` 的 Tq3/Tq4 是 **HBM cache 类型**（`--cache-type-k/v`），与本票正交：本票 host/盘侧格式换成 tq4，**进 VRAM 一律解回 q8_0 原基行**，`KvTypes` 现档不动。

**1.2 字节账（V 半边）。**
q8_0 行 = `kv_row × 17/16` 字节；tq4 单元 = `d×n_kv×0.5 + n_kv×2` B，16B 对齐。逐层 V 省 ≈ 24-25%（K 保持 q8_0 ⇒ 每 token 全池省 ≈ 12%）。生产实测口径：`kv_bytes_per_token=19200`（q8_0 K+V，boot 自述行），host tier `host_gib=23.34`（boot 自述）⇒ V-only 档 host arena 同驻留预算省 ≈ 2.8 GiB，或同预算多驻 ≈ +13% tokens。代数账以 `KvTypes::bytes` 为准，代码即真值。

**1.3 host-tier 结构支持 V 分离。**
`src/model/core/state.rs:294` 起 host 张量按 cache 逐个建（K、V 独立），`KvTier`（:164）注释明示 host 块 = NUMA 就近 pinned 页经 C2C 以线速读（68.5 GB/s/V100）。`src/residency/cuda.rs:2096 tiered_rows` 建 VRAM slot + host 尾段同一虚拟地址域的两段式 buffer——**pool 张量的 VA 同时覆盖 VRAM 行与 host 行，核内透明**。
⚠ 修正票面：正因为 pool 是统一 VA，"host 物理页换 tq4 格式"不能只是换 arena 内容——pool 的 host 段 VA 必须**退出 q8_0 视图**（否则任何按 q8_0 行宽读 host 段的核都会踩错），V 的 host 侧要成为**独立线宽的张量**，进 VRAM 必经解码。⇒ codec 档强制 staging 路径（见 §3-a）。

**1.4 conv-tier 落盘直接读 host 字节——写流量红利自动成立。**
`src/engine/lm.rs:9150-9180`：dump 的 `Slice` 对 `b >= e.hbm` 的块走 `Some(h) … Mem::Host`（arena 裸指针 memcpy），**不经 D2H**。host V = tq4 后 blob 的 V 段自动继承 tq4 ⇒ 落盘写流量 −24% 成立。
但 VRAM 态块 dump 走 `Mem::Dev(e.device)` 拿 pool q8_0 行 ⇒ 同一 chain 的 blob 混两种 V 格式。**统一约定：blob 内 V 一律 tq4**——Dev 源块先 D2H 后 CPU 转码（`Layout::encode` 现成）或 GPU 转码后取回，一次性成本。格式隔离：`FORMAT 4→5`（`src/engine/lm/conv_tier.rs:50`，异格式忽略不删的语义现成，:42 注释即此纪律）。
hydrate 上载侧（boot 日志 `hydrate upload blocks=… upload_ms=…`，`ConvDiskCfg.restore`）对称加解码段：盘上 tq4 V → pool q8_0 行。

**1.5 确定性。**
编码/解码为定点位操作 + F16 范数 + 固定序 fwht 加法与查表比较，同输入逐位同输出。本票**不宣称 cold↔hot round-trip 恒等**（tq4≠q8_0 无损），宣称的是 **codec 自身确定性**——det×3 门兜底；换格式属非 bitwise，三门禁必走（既有纪律）。

## 2. 改动面清单

| 文件 | 改动 |
| --- | --- |
| `src/model/core/state.rs` | host V arena 线宽改 `turboquant::cell_bytes(d,n_kv,4)`；`KvPool` 记 per-cache codec；codec=on 且 staging 不可用时 fail-loud 拒开（不静默降级） |
| `src/residency/cuda.rs` | `tiered_rows`/`tiered_buffer` 的 V 调用侧：host 段独立线宽；pool 的 host 段 VA 不再进 q8 视图 |
| `src/engine/lm.rs` | host-tier 预算公式按 codec 后字节（:2302/:2508 `auto_host_blocks` 传参）；conv dump 的 V 段统一 tq4（Dev 源转码）；hydrate 上载 V 段 tq4→q8_0 |
| `src/engine/lm/host_tier.rs` | `budget_blocks`/`room_note` 的字节常数走 codec 表 |
| `src/engine/lm/conv_tier.rs` | `FORMAT 4→5`；blob 布局仅 V 段宽变（slices 序不动）；`Signature` 不加字段（格式号已隔离） |
| `src/cuda/tier_tq.cu`（新） | `tq_v_ingest`（host tq4 行 → VRAM q8_0 行）+ `tq_v_egress`（pool q8_0 行 → host tq4 行，驱逐时执行）；shape 见 §4 |
| `src/model/core/paged.rs` | `Tier` 消费点接受 V 源 arena 的独立线宽（stage copy 的 `bytes` 计算）；K 路径不动 |
| CLI（serve args） | `--kv-host-codec off|v-tq4`，**默认 off = 现网 bitwise 不变**；MTP draft ring 与滑窗 ring 排除（`is_ring` 已隔离 ring） |

`src/model/core/paged/tq.rs` 与 `src/cuda/turboquant.cu`（HBM tq 缓存算子）**本票不改**，作 ingest 位平面重排的 parity 参照。

## 3. 设计分叉（P1 拍板项）

**a. decode 侧 host V 读：裁决成立，ingest 必须在 decode 侧。**
读码定案（`src/model/core/paged.rs:1528`）：`staged(o) = o.n_tok > 1 && o.n_tok ×
(n_head / n_head_kv) > 64` —— **staging 只对 prefill 大步生效**，decode 步（n_tok=1）
一律走统一 VA 的 in-place 链路读。生产 `decode step timing` 行自带 `dec_kv_host_gb`
计量（本 boot 全 0：无深窗流量；§430 的 host-wait 账即来自该字段非零的年代）。
⇒ codec 档下 decode 的 host V 读必须换形：**把 decode 也纳入 piece/staging 机制**
（`paged::Tier` 的 piece 环已按 slot 组织，把 `paged_piece_copy` 的 memcpy 分叉成
`tq_v_ingest` 调用即可，K 仍 memcpy）。每步 launch 增量小（≤ 命中块数 × 每块一次
grid），换回的是 host→VRAM 链路字节 −24% 本体。P1 实施顺序：
① `staged()` 放宽 + piece 环复用；② `tier_ingest` 接 piece_copy 分叉；③
`dec_kv_host_gb` 换算断言（同流量下 V 分量应缩 t4/q8 比）。
**b. seed 约定。** 与 HBM tq 缓存一致：per-layer seed（同层 K/V 共享 R）。本票解码到原基后写 q8_0，注意力不见旋转基——seed 只需编码/解码两侧一致，取层索引即可。

**c. egress 执行侧。** GPU 编码（驱逐时数据还在 pool，`tq_v_egress` 直写 host arena）vs CPU 编码（Power9 单线程 fwht+查表，驱逐在引擎线程外可异步）。首选 GPU：驱逐路径本就有 DMA 占位，且 POWER9 CPU 编码在深窗风暴期与 restore 抢核。CPU 版保留为 conv-tier Dev 源块转码用（§1.4 已选 CPU 亦可，量小）。

## 4. 内核形状（`tier_tq.cu`）

行 = 一个位置 × 全部 kv head（`kv_row` 值 = d×n_kv）。块 = KV_BLOCK 行。
- **ingest**（grid=(slot, layer)，block=1 warp/head×n_kv）：每 warp 读 head 的 `d/32×4×bits` 字 bit-plane（coalesced 16B/lane 组），`index_of` 转置还原索引，`s = f16_of(norm)·inv_sqrt(d)`，查 `g[idx]` 得原基 f32（unrotate：d=128 七级 fwht + sign 表，寄存器完成），按 16 值组求 absmax → q8_0 block（scale F16 + 8×i8）写出。与 `src/cuda/turboquant.cu` 的位平面读法逐字段对齐做 parity 单测。
- **egress**（同 grid）：q8_0 行 → f32 → sign·fwht → bounds 比较出 idx → bit-plane 装配 + F16 范数写 host 行。
- 数值：f32 中间值、F16 范数舍入与 CPU 参考一致（`f16()` 半路进舍入一致即可）；parity 单测 = 同输入 CPU encode vs GPU egress 逐字节，CPU decode vs GPU ingest 逐字节。

## 4.5 P1 内核验收记录（2026-12-09 深夜，`tier-tq` 分支，dev 卡 2）

- nvcc（CUDA 12.4, sm_70, `-O3 --use_fast_math`）编过 `tier_tq.cu` ✓。
- `cargo test --release --features cuda --lib tier_tq`：**6/6 全绿**（CPU 5 条 +
  GPU parity 1 条，d∈{64,128,256} × n_kv∈{1,2,4} × 多行，poisoned-destination
  逐字节，pad 覆盖全 cell）。
- 修过的两处真问题：① CPU 参考 dequant 曾按 u8 读量化字节（内核的 `signed char`
  一直是对的）；② ingest 的 quant 除法须用**未舍入的 `amax/127`**（ggml 约定：
  f16 round-trip 只作存储 scale），用 round-tripped 值会在 .5 边界差 1 个 LSB。
- 构建环境勘误见第 7 节。

## 5. 验收（引用票面 v2，不改判）

单测绿（parity + shuffled pages）→ 冒烟单流 131K/262K tg ≥ 基线 −2% → 2x 满窗 C2 配对（off vs v-tq4，同 boot 3 测 × 2 boot，tg 中位 +2% 且摆幅不放大）→ 8x131K 驱逐-复活 wall 中位 ≤ 0.8x → 生产灰度仅加 flag，bootfacts 入 `lane.sh status`，30 min 日志对照。回滚 = 去 flag 重启；盘上旧件（FORMAT≤4）保留不读不删。
质量门：det×3 + KL/PPL 对 q8 现网 + NIAH 多深度 + acc 漂移哨兵（非 bitwise 宣称，deep 窗数值路径变）。

## 6. 量级

P1 双内核 + 单测 2 天；P2 引擎接线（state/residency/lm 三处）+ 冒烟 1 天；P3 conv-tier 同构 + 复活账 1 天。合计 4 天量级，与票面一致；§3-a 若判为"in-place 需 ingest 前置"再加 1 天 decode 侧接线。

## 7. 构建环境勘误（本分支实测，2026-12-09 22:4x）

coldtier tip 的 ggml pin 从 `670576c` bump 到了 `a05c992`（0.27.0）。用系统默认
gcc **8.5.0** 编，powerpc 路径报 `invalid parameter combination for AltiVec
intrinsic '__builtin_vec_lxvl'`（`ggml-cpu/arch/powerpc/quants.c` 的
`vec_xl_len`，:758/:944/:1111/:1336）。**不是 bump 阻塞**：仓库既有构建脚本
（`/data/work/legion/build-*.sh`）一律 `source /opt/rh/gcc-toolset-12/enable` +
`CUDACXX=/usr/local/cuda-12.4/bin/nvcc` + `CMAKE_CUDA_ARCHITECTURES=70`，
lxvl 的 builtin 签名在 gcc 9+ 合法，a05c992 在 toolset-12 下编译通过（与
670576c 同文件的 P9 段一致）。教训记两条：

- dev worktree 起编译必须复刻 build 脚本的环境行，裸 shell 会倒回 gcc 8.5。
- `legion-src-q4/third_party/ggml` 是本机留存的 `670576c` 源树（含 git 元数据），
  需要回退 ggml 时从它拷贝。

## 8. P2a 实施记录（conv-tier 盘上 v-tq4，2026-12-10）

改动面（提交 805d9420 + 185ef1d2，分支 `tier-tq`）：

- `src/model/core/state.rs`：`ConvTq`（池级段表：Raw / Vq8 按 `block_walk` 切段，逐行
  64×`egress_ref`/`ingress_ref`；Cache 直接构造 `bits:4`、seed=`source(il)`——
  `tq_cache()` 只认 tq 型，Q8_0 恒 None，不可复用）。V 不合格（head 宽、compact 粒）
  该层 raw 直通；池 V 型非 q8_0 整池 None。
- `src/model/core/exec.rs`：`ConvCodec`（stages 序 + mtp 尾的 parts 表）与
  `Executor::conv_codec()`；`core.rs` 导出。
- `src/engine/lm/conv_tier.rs`：`ConvDiskCfg.v_tq4`、`boot()` 参数、`Inner.codec`、
  `ConvTier::start(..., Option<Arc<ConvCodec>>)`、`codec()` 访问器；
  `dump_block` gather 后 encode（key/size/文件都是盘上字节，内容地址语义不变）；
  `queue_blocks` 的 pending 记盘上字节；`produce` 在 sha 验证后 decode——尺寸不符按
  Blob fault 退役该 blob，与损坏同口径，绝不半解码交给引擎。
- `src/engine/lm.rs`：boot 段建 codec、`Signature.block_bytes` 取转码后尺寸、启动自述行
  加 `codec {raw|v-tq4}`；flag 开但池不可编码 → `tracing::error!` 后按 raw 跑
  （容量杠杆，不拒 boot）。
- `src/cli/serve.rs`：`--conv-disk-codec off|v-tq4`（默认 off）。

与票面 v2 的两处偏差（核实后修正，票面作废口径以此为准）：

1. **不 bump FORMAT（4 保持）**。`scan` 的门本来就是 `e == live` 全 struct 相等，
   `Signature.block_bytes` 在列：codec 开的 boot 持收缩后的块尺寸，旧 q8 blob 尺寸不同
   → 自动按 foreign 不进索引；反向同理。bump 到 5 会误伤 codec=off 的全部 warm 件，
   而隔离早已由尺寸完成。旧票面"格式 magic 升位"由"签名尺寸围栏"替代，验收 §5 不变。
2. **mtp_kv 不设 raw 豁免**。票面"MTP draft ring 排除"说的是 P2b host 侧 `staged()` 的
   草案环——ring 从来不在 `block_walk`（`ring_layers` 已隔离），盘上 blob 与之无关。
   MTP 头自己的 KV 池就在 conv 块尾部（`kv_block_bytes` 含它），q8_0 V 就一并编码（白赚
   字节），F16 则 `conv_tq()` 自动 None 落 raw。两态都走同一段码。

验证（dev 卡 2，2026-12-10 01:1x）：`cargo test --release --features cuda --lib tq`
**10 passed / 0 failed（LIB_RC=0）**——P1 的 6 项 parity 之外新增
`conv_tq_codec_row_split`（段表行切分回环 + Raw 段不动 + 确定性）全绿；
`cargo check --release --features cuda --bins` 同步通过（BINS_RC=0，CLI 落地）。
下一步：off/on 两 boot 的功能实测——blob 盘上尺寸、签名互不索引、revive 后 det 口径。

### 8.1 P2a 双 boot 功能冒烟（DEV10，卡 2/5，port 8097，2026-12-10 00:43-00:55）

形状：qfn-nvfp4 lane.env 全量（tier 树剔除 4 个未有的旗标），ctx 65536，
`--spec mtp`，conv 目录 `/data/cache/conv-tier-tq10`，单条 22,377 tok 冷提示 + follow-up。

- boot #1（codec v-tq4）：自述行 `restore on, codec v-tq4`；盘上 367+1 件全部
  **1,150,976 B**，对生产 raw 件 **1,359,872 B** → **整块 −15.4%**（票面 −24% 说的是
  V 段本身；整块里 K 与 indexer 键不缩，摊薄后 −15.4% 与几何一致）。states 侧车
  118,038,536 B 原样（不经 codec，天然豁免）。
- boot #2（同目录同 codec，RAM 树已清）：`live 367 blocks ... 0 foreign`——签名自认；
  重发同提示 `hydrated blocks=349 tokens=22336`，`cached_tokens=22336/22377`，
  **墙钟 1.17 s vs 冷 126.98 s**（解码路径 = `ConvCodec::decode`→`conv_hydrate_block`，
  零 upload_fails，零 mismatch）；follow-up 再走一遍同链复活。
- boot #3（同目录去旗）：`live 0 blocks ..., 376 foreign entries 1.3 GiB held to the cap,
  codec raw`——**隔离成立**（raw boot 不索引 t4 件、cap 照计、全量重算 126.8 s）。

**冒烟抓出一个收养洞（修复 b886a976）**：blob 文件名只由 chain 定，raw boot 对
t4 boot 已占名的链走 `Linked::Already → adopt_block`，把 1,150,976 B 的文件记在
raw 签名（block_bytes=1,359,872）下——manifest 出现 367 条"签名说谎"的条目
（hydrate 到 `conv_hydrate_block` 尺寸门才会拒，白丢一次复活并刷 upload_fails）。
修法：`adopt_block` 先比 `raw.len() == sig.block_bytes`，不等即拒收养——链留空、
件留 foreign 权重。语义注记（非缺陷）：**一条链只有一个名字**，翻转 codec 保护的是
对方 manifest 的诚实，不承诺同链双格式并存；同链另一格式要重写只能等 LRU 清场。
若 P2b 要做 off/t4 并排 A/B，再给文件名加 codec 位（改动仅 `blob_path` 与
BlockEntry 一字段），本轮不做。

### 8.2 修复版三段复测 + state 侧签名误伤（5fc1992c）

复测（新目录 `conv-tier-tq10`，修复 `adopt_block` 后）：boot A(t4) 冷发 → 367 件全
1,150,976、manifest lies=0；boot B(raw) 重发同提示 → 全量重算 126.6 s、**零收养**
（census 里再无 raw-sig 条目，t4 条目以 foreign 身份骑过 flush，尺寸诚实）；
boot C(t4) 重启 → `live 359 ... 8 foreign entries 0.9 GiB`——块全认，**state 全飞**。

第二处洞（boot C 复活失败的根因，非速度问题）：state 侧车与 KV 块字节毫无关系，
但 `sig_matches` 拿同一个 `Signature.block_bytes` 一起门——boot B 把 8 件重签成
raw 尺寸后，boot C 的 `HydratePlan` 找不到边界 state（`j<=start`），**整单 hydrate
放弃**，359 块白-index。翻一次旗 = 丢光 warm states；生产上这等于 codec 上线即
复活归零。修向：state 侧另立 `sig_matches_state`——model/pack/digest/quant 全等照旧，
KV 块几何不参与（块侧围栏不受影响：那是唯一真正字节相关的身份）。

判据（重编后跑 A→B→C 同序列）：boot C 起服行 `live ~367 blocks ~8 states`（states
不再 foreign），重发同提示回 1.2 s 级复活。

复测结果（5fc1992c 重编后，2026-12-10 01:15-01:26，dev 卡 2/5，:8097，全同目录）——**三条判据全过**：

- **boot A2（t4）**：冷发 22,377 tok，cached=0，wall 128.83 s。盘上 census：367 件全部
  1,150,976 B，lies=0；states 8 件 ×118,038,536 B。
- **boot B2（raw）**：起服行 `live 0 blocks 8 states (367 foreign), codec raw`——块侧围栏
  按预期隔离 t4 条目；states 因新签名不含块几何而跨 boot 保留（这正是修复语义本身）。
  重发同提示全量重算 126.77 s、cached=0；盘上 census 仍 367×1,150,976，**无 1,359,872
  条目**——raw 写回在遇到同名 t4 链时被 `adopt_block` 尺寸门拒收：不覆盖、不虚记（洞1 修复
  的反向证明）。
- **boot C2（t4）**：起服行 `live 367 blocks 8 states 1.3 GiB (0 missing, 0 foreign), codec
  v-tq4`——**states 不再 foreign**（洞2 修复验收）。重发同提示：`conv tier: hydrated
  blocks=349 tokens=22336`，usage cached_tokens=22,336（99.8%），wall **1.155 s**
  （prefill 0.857 s）vs 冷 126.8 s = **−99.1%**。翻旗往返不再丢热态。

结论：P2a（conv-tier V 段 tq4 + 双签名门）在 dev 全链自证成立——整块 −15.4%、复活 1.2 s、
跨 codec 隔离与尺寸诚实双门都在盘上留了正面证据。下一步进入质量三门禁（det×3 + KL/PPL +
NIAH + acc 漂移，`eval/gate.sh`），过门后按票面 §验收 4 走生产灰度（off/on 各自 lane 记录，
30 min 日志对照）。
