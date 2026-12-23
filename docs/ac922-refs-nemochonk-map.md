# 参考仓 NemoChonk/Mistral5 适配机制对照（2026-12-22，refs bump 后精读）

范围：1Cat-vLLM、Strata(ncx)、sushi、seppia 四仓对 NemoChonk-Nano-95B-A7B (Mistral5 家族) 的
先行适配，映射到 Legion `src/model/nemochonk.rs` 路线的可移植项。全程中文，术语照上游原文。

## 一、1Cat-vLLM（Rust + SM70 + Mistral5 + MTP —— 与 Legion 最同构）

- `crates/onecat-models/src/mistral5/m8_pack.rs`：**Exact-FP16 M8-Packed HMMA884
  decode/verify 权重打包器**。自述 "Zero quantization, zero output distribution shift,
  800-835 GB/s HBM2"，载入期把权重按 m8n8k4 fragment 序重排（静态打包，`MIN_FREE_AFTER_STATIC_M8=5GiB`
  保底）。这就是我们 NVFP4 "翻案路径"（Volta 原生 fp16-MMA tile + fragment-order 重排 pack）
  的第二存活先例，且它证明**打包发生在载入期、每权重一次**，与运行时驱逐回填解耦。
- `crates/onecat-models/src/mistral5/mtp.rs` (758L) / `mtp_sync.rs` (747L) /
  `mtp_stochastic.rs` (527L)：内置 1 层顺序 MTP3（depth=3），prefill 同步 + K 步草案 +
  目标验证轮 + CUDA graph 捕获；控制缓冲从 scratch 细环切开（256B 对齐）。
  `mtp_stochastic.rs` 实现 Leviathan 无损随机采样草案（Top-32 INT8-QPN8 草案 logits，
  accept w.p. min(1,p/q) + residual 重采样）——**采样工况下草案不偏移目标分布**；
  Legion 的 MTP 只有 greedy 验证路径，无此件。
- `crates/onecat-plan/src/accel.rs`：SM70 五正交加速轴（GEMM/MoE/LM-Head/Comm/Spec），
  每轴 `AccelDecision{policy, active, reason}`，boot 打印 "SM70 Acceleration Matrix" 审计表。
  `MoeAccelPolicy::Mxfp4QpnOverlap` = NemoChonk MXFP4 的 SM70 专家 kernel（QPN=每核行数重叠）。
  可借鉴点是**形态**：所有 kernel 选择带 reason 落审计日志，Legion bootfacts 现在只落 flag 值。

## 二、Strata engine/src/nemochonk/ncx（C++/CUDA，arch 表按 sm 号定形）

- `ncx_arch.hpp` ArchClass::VOLTA (sm_70/72 → "nc-vast2") 条目，逐项：
  - `grouped_f16=true`：FP16 wmma grouped experts + FP16 cuBLAS trunk 做 prefill。
  - `trunk_dp=true`：单 token trunk GEMV 走 `__dp4a`（sm_70 原生）。
  - `expert_i8=2`：双平面 16-bit 激活 dp4a 专家 decode——V100 实测 **decode +14%、
    prefill +54%**（golden 92.09 / KL 0.0839）。
  - `cpu_on_pool_frac=0.40` / `cpu_off_pool_frac=0.35`：池内驻留 <40% 时开 CPU 专家；
    **≥35% 时关掉 CPU 专家 109.3→125.1 tok/s (+15%, 5/5 bit-identical)**——
    直接对照我们 host-tier 的 `--experts cache` 混合执行判据。
  - `spec_mtp=true, spec_gate=0.0, dcut=0.35`：MTP 每周期都起草，但草案链在
    头概率 <0.35 处截断（`ncx_dmtp.inc:629`：`pr.prob < m.dcut → break`）。
- `ncx_oldtc.cuh`：**Volta/Turing 无 TF32/BF16 tensor core 的 prefill 方案**——
  S8_K 权重反量化为 **FP16**（含逆 FWHT128）+ 激活 bf16→fp16，cuBLAS HGEMM FP32 累加，
  替代无 scratch 路径下"每 4 token 一遍全权重"的 GEMV 循环。权重保留 11 有效位。
- `ncx_oldtc_experts.cuh`：**grouped routed-expert prefill on FP16 wmma 16x16x16 FP32acc**。
  counting sort 按专家分组、每 work item ≤32 (token,expert) 对；权重 tile 解码一次进 shared
  memory（MXFP4/E8P/S3K→FP16），每 warp 每 k16 步跑 2×1 tile。自述动机：dp4a 逐对路径下
  每对重读重解码 6.3M 权重、10 对/token×512 专家 ⇒ ~20× 冗余。**非 bitwise（对照 dp4a），
  由 golden 校验**；选择只看 token 行数（T≥32），draft/plain prefill 一致。
- `ncx_fastmtp.inc`：`ncx ident` 工具——找 T 行验证窗与逐行单跑**失去 bit-identical 的行数**；
  与我们"验证窗宽 vs 逐位一致"的裁决口径同题，形态是现成 CLI。

## 三、sushi（Zig）与 seppia（CUDA）

- sushi `src/mistral5/`：arch/attn/lossless+stq pack；v1.11.0 bench 文档含 NemoChonk
  Nano/Flash 两档实测。
- seppia `src/models/nemochonk/`：gdp/gdp_wy/vision/wide_residual kernels + mtp.h；
  上游新件 #501（VRAM budget 单一事实源）、#503（MTP slot pool）——后者与我们
  "draft 挤占专家 slot（5006→4712）"同题，其池化口径可对照。

## 四、对 Legion nemochonk 的判定（按性价比）

1. **已核实无需移植**：Legion MTP 已有等价 dcut 机制——`--spec-p-min`（默认 0.5，
   非 --spec-fixed 时是深度策略可下调的天花板）与 `LEGION_SPEC_DRAFT_MIN_CONFIDENCE`；
   另有 `--spec-draft-lm-head N`（草案只打前 N 词表行，GB10 上每草案遍省 ~2ms）。
   NemoChonk 131k 头全额打分是本轮 MTP@C=4 负收益的直接嫌疑，臂上试验顺序：
   `--spec-draft-lm-head 65536` → `--spec-p-min 0.35`（对齐 Strata VOLTA dcut）→
   深度封顶 `k_max=2`。
2. **prefill FP16-TC grouped 专家**（对照 ncx_oldtc_experts）：Legion nemochonk CUDA 路
   prefill 目前每对读+反量化 MXFP4（pt=4096 冷 prefill 17.7s ≈ 230 tok/s）；ncx 在同代
   介质上报 prefill +54%（V100 SXM2-16G）。改动面 = 一个新 grouped wmma kernel + 
   counting-sort 配对，非 bitwise 走 golden。这是 NemoChonk 在 AC922 上**最大的单点把手**。
3. **m8_pack 形态的载入期重排**：若做 2，权重 tile 布局在 host arena 一次重排（我们
   NVFP4 落点一同款结论），回填仍整块搬运。
4. **CPU 专家开关阈值**（cpu_off_pool_frac=0.35）：Legion host-tier 目前是常开混合；
   高驻留时关闭 CPU 旁路是 bit 中性候选（ncx 自述 bit-identical）。
5. **不迁**：1Cat 的 CUDA graph 整步捕获（我们深窗形态不同题）；Leviathan 随机采样草案
   （生产全 greedy）。

## 五、待办接线

- NemoChonk prefill grouped-f16 原型：dev GPU3 车道，夹具=本轮 nc_ctest；判据 pt4096
  冷 prefill 17.7s → ≤11s，golden 三件套。
- MTP 臂试验 1（draft-lm-head）已在跑，见 ac922-nemochonk-mtp-v100.md 追加节。

## 追加 · strata-nvfp4 fork 上游（+1301 commits）与本主线 PP 瓶颈的对应

只借结论，不移植代码（该 fork 是 C++/Windows 优先的独立引擎）：

- `57709a791` QSA tile attention "每 chunk cell 的 KV 行只找一次"(-15%)：与我们 C 票
  （窗间 KV staging 预取）同题——长窗 prefill 的 KV 读是**串行冗余**而非带宽耗尽；
  它把冗余消在 kernel 内，我们消在 host→VRAM 传输层，两法正交。
- `2454e1c10` top-k sample kernel 批量化 strided bound reads (-8% @512K)：印证深窗
  选择路径同样吃"每次一小口"的读放大；Legion 对位在 `--qsa-scores-tc` 已吃到 TC 化。
- `1c36ac54b`/`334157f4b`/`f15005821` batch：并发 prompt read 默认化（stall 487→34 ms）、
  KV-stream 每层一次 launch（4×60K +3.5%）：对应我们"冷风暴串行推进"——多请求并发
  prefill 时把**每请求的 host 读流水化**是同一把手，Legion 对位件是 `--long-dataflow`
  族（生产 8092 lane 已带 --long-dataflow --long-dataflow-peer）。
- `ad272f4d8` Q4I SUBW 2x lanes（bitwise）与 `a09b49776` STRATA_SPEC_ADAPT
  （自述输给 --draft-conf 0.25）：后者是 MTP 自适应深度的反面教材——与本轮 NemoChonk
  MTP 负收益判读一致，成本门（dcut/p-min）比学习式控制器更稳。
- PLE SSD 默认化（`9fbb4f173`）：n-gram 表下沉盘层，与我们 conv-tier 同族，无冲突。
