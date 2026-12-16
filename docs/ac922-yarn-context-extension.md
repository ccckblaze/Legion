# YaRN 上下文扩展：参考仓解读与 Legion 适配（2026-12-16）

## 0. 结论先行

- **DSV4.1-Flash 的 YaRN 已经在 Legion 里，且与两个参考实现逐式一致**：只有 DSA 索引器（compressing 层）的 rope 走 YaRN（θ=160000），主 MLA rope 保持原生；无 mscale。转换器写入/加载器读取 `rope.scaling.*` 键，`ds4_rope` 内核带 ramp。判据见 §3/§4，不需要改动。
- **qfn 与 q4a3b 都是 `rope_type=default` 的原生窗口模型**（qfn GGUF 无 scaling 键、原生 262144；q4a3b config 声明 `rope_type: default`、原生 1M）。当前的 1M 跑通不需要也不应叠 YaRN。
- **缺口两处**：① Qwen 族的"pack-YaRN"档（HF 语义：全 ramp + mscale 注意力放大）Legion 内核未支持（`norm_rope::Rope::fits` 要求 freq_scale=1/ext=0/attn=1）；② 参考仓都有的**运行时覆盖**（Strata `--rope-scaling/--rope-scale`，sushi `--il-factor`）与**窗口上限=orig×factor 的准入约束**，Legion 没有。两者都属"未来扩窗"能力，不阻塞现有模型。

## 1. 数学（HF `_compute_yarn_parameters` 语义）

对旋转维 `d`（DSV4.1：`qk_rope_head_dim`=64；qwen4exp：head_dim 256 × partial 0.25 = 64）、基 θ、扩展因子 F、训练窗口 N₀、β_fast=32/β_slow=1：

```
corr(r)   = d·ln(N₀ / (2πr)) / (2·ln θ)          # 波长在 N₀ 内转 r 圈的维指标
low       = clamp(floor(corr(β_fast)), 0, d-1)    # truncate=true（HF 默认）
high      = clamp(ceil (corr(β_slow)), 0, d-1)
ramp(i)   = clamp((i-low)/(high-low), 0, 1)       # 分母下限 1e-3
f_i       = (1/θ^(2i/d)) · (ramp/F + (1-ramp))    # i ∈ [0, d/2)
mscale    = attention_factor，HF 缺省 = 0.1·ln F + 1；乘进 cos/sin（q、k 同乘）
```

- `i ≤ low`：纯外推（保绝对位置分辨率）；`i ≥ high`：纯内插（位置 ÷F）；带内线性混合。
- **窗口上限 = floor(N₀·F)**（sushi `contextWindow`：超过即位置回绕，必须在准入侧拒绝）。
- llama.cpp 变体把 `1+0.1·ln F` 折进 rope 算子（`ext_factor≠0` 时 `mscale *= 1+0.1·ln(1/freq_scale)`），数值上等于 HF 缺省 mscale。

**本机实数表**（与 sushi 的 f64 参考、Strata 的 f64 中间量一致；Legion 用 f32 存 freq、f64 算 ramp）：

| 表 | θ | F | N₀ | low→high | i=25 处 f/f_native |
|---|---|---|---|---|---|
| DSV4.1 主 MLA | 1e4 | —（原生） | — | — | 1.0 |
| DSV4.1 索引器 | 1.6e5 | 16 | 65536 | **15 → 25** | 0.0625（=1/16，全内插带） |
| qwen pack-YaRN（备用档） | 1e7 | 4 | 262144 | 14 → 22 | mscale=1.1386 |

## 2. 参考仓要点

| 仓 | 入口 | 语义 | 关键点 |
|---|---|---|---|
| `refs/llama.cpp-v100` | `ggml_rope_yarn_corr_dims`（ggml.c:4632）+ `rope_yarn`（ops.cpp:6256） | llama.cpp：ext_factor/attn_factor/beta 走 rope 算子参数 | freq_scale=1/F；mscale 折进 cos/sin 仅在 ext_factor≠0；`hparams.n_ctx_orig_yarn` 来自 GGUF 键 |
| `refs/sushi`（dsv41/qwen4） | `src/mrope.zig:280 Yarn`（f64）、`trunk_kernels.zig:computeYarnFreqs` | HF 语义，`truncate` 可配 | **device/host 共用同一 `Yarn.invFreq`**，两张表（plain/il）永不漂移；mscale 只乘在 scaled 族的 cos/sin 行上（`QkAngleSlot.mscale`）；`--il-factor 2\|4` 在 **config parse 期**重塑（清空钉死的 `attention_factor` 让 mscale 按新 F 重算），`1/off/native` 回退原生；`contextWindow=⌊N₀F⌋` 是准入硬上限 |
| `refs/strata-ac922-dpv4.1-F-1017` | `ds4_model.cu:1898-1899` | DeepSeek 官方 `precompute_freqs_cis` 同款，**无 mscale** | `freqs_win = rope_freqs(rd, 0, rope_theta,…)` 主表原生；`freqs_comp = rope_freqs(rd, orig_ctx, comp_theta,…)` 仅索引器 YaRN |
| `refs/Strata`（主线） | `--rope-scaling none\|linear\|yarn` + `--rope-scale F` `--yarn-orig-ctx` `--yarn-ext-factor` `--yarn-attn-factor` `--yarn-beta-fast/slow` | llama.cpp 旗标族 | 文件键是缺省，旗标覆盖；setup 按 `目标ctx/原生ctx` 反推 F |

**本 fork 的术语替换**：部分仓里 "yarn" 被改写为 "il"/"ln"/"et"，是文本消毒不是新算法——公式与上表一致。

## 3. Legion 现状映射

- DSV4.1 转换器：`src/hf/deepseek41.rs:114-137` 读 `text_config.rope_scaling`（只认 yarn）写 `rope.scaling.{type,factor,original_context_length,yarn_beta_fast,yarn_beta_slow}`；`:191` 写 `attention.compress_rope_freq_base`。
- DSV4.1 图构建：`src/model/deepseek41.rs:309-320`——compressing 层 `Rope::yarn(n_rot, cbase, F, orig, βf, βs)`，其余层 `Rope::plain`；`:428` 主 rope plain。
- ramp 数学：`src/model/deepseek41/ops.rs:78-139`（`Rope::yarn`/`freq`）——与 Strata/sushi 逐式一致（含 floor/ceil、clamp、1e-3 分母保护）；`ds4_rope` 内核从 params 拿 yarn/factor/low/high。
- 测试：`src/model/deepseek41/tests.rs:62-63`（主表非 yarn、索引器表 yarn 且 base=160000）。
- Qwen 族：`src/hf/qwen4.rs:72-78` 只取 theta/partial/mrope_section，**不读 scaling.type**；`src/model/core.rs:5042 rope_params` 硬编码 freq_scale=1/ext=0/attn=1；`norm_rope::Rope::fits` 只放行该平凡形状。

## 4. 适配方案（按依赖排序，均属"未来扩窗"票，不阻塞当前部署）

1. **内核注入显式频表**（sushi 形态，最小刀口）：给 Qwen 族 rope 通道加一条"每维 inv_freq 数组（host f32，32 项）+ mscale"的形态，替代核内 `base^(-2i/d)` 现推。DSV4.1 的 `ds4_rope` 已有 ramp 参数、不必动。收益：pack-YaRN、linear、任意 ramp 变体都在同一注入点上，且 device/host 可共享同一次 f64 计算（防漂移，sushi 的教训）。
2. **CLI 覆盖族**（Strata 形态）：`--rope-scaling none|linear|yarn`、`--rope-scale F`、`--yarn-orig-ctx N₀`、`--yarn-attn-factor`（0=按 HF 缺省 0.1·ln F+1）、`--yarn-beta-fast/slow`；GGUF 键为缺省、旗标覆盖；`none` 回原生（sushi 的 `--il-factor 1` 语义）。
3. **准入上限**：`窗口 = min(声明 max_ctx, ⌊N₀·F⌋)`，超限请求在准入侧按名字拒绝（sushi 行为），避免位置回绕产出静默劣化。
4. **缓存盐**：conv-tier / prefix 缓存键必须混入生效的 rope-scaling 指纹（type+factor+orig+betas）。DSV4.1 的 K 缓存里存的是**已旋转**的 rope 维，跨 boot 换 scaling 复活 = 静默位置污染——这与我们记录过的 digest-foreign 是同一族问题，sushi 用 LoopKey{depth,digest} 加盐是现成先例。
5. **验收夹具**（先于实现写）：
   - 表对齐单测：DSV4.1 索引器表（θ=1.6e5/F=16/N₀=65536 → low=15,high=25；i=0 保持 1.0，i≥25 恒等 native/16）；qwen 档（θ=1e7/F=4/N₀=262144 → low=14,high=22，mscale=1.1386）。与 §1 公式的 f64 参考比对到 f32 精度。
   - 行为门：`--rope-scaling none` 与现生产逐位一致；yarn 档下 NIAH 多深度在 N₀ 与 N₀F 两点各测（找回+答对，沿用 needledeep2 纪律）。

## 5. 判为不做

- 给 DSV4.1/q4a3b 主 rope 叠 YaRN：三仓一致主表原生，动了就是错。
- 给 qfn 262K 内塞 YaRN：checkpoint 是 default，原生窗口内插只会变差。
- llama.cpp 的 `mscale_all_dim` 全变体：本机两个模型都用不到，等真遇到 mscale_all_dim≠1 的 checkpoint 再补。

—— 参考仓快照：llama.cpp-v100（rope 内核）、sushi@12-11、strata-ac922-dpv4.1-F-1017@12-0x；Legion 本地 `949728f3`。
