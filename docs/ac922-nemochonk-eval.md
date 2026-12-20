# NemoChonk-Nano-95B-A7B-Preview 兼容评估（2026-12-21，零卡静态审计）

模型：/data/models/LLM/NemoChonk-Nano-95B-A7B-Preview（4 shards safetensors，63.28 GB，60861 张量，params.json 非 HF config，tekken 分词）。

## 几何与机制清单
- 主干：dim 3072 / 72 层 / n_heads 16 × head_dim 256 / n_kv_heads 1（MLA latent）/ vocab 262144 / max_position 1M / **nope**（无 RoPE）。
- **混合层型**：`hybrid_layer_pattern = M-M-M*E MEMEM*E …M-M-`（M=GDP 线性注意力层，E=MoE 层，72 位展开）——GDP 参数：n_qk_heads 24 / n_v_heads 24 / qk 128 / v 64 / conv_kernel 4 / output_gate mamba2 / **3 阶 Householder 变换** / softplus decay。
- MoE：512 专家 × top10 + shared 1；**expert_latent_dim 768**（专家内部低秩瓶颈 + latent RMSNorm）；shortcut_moe_pos1；NORMALIZED_SIGMOID 重归一 + router bias（score 空间）；routed_scale 3.16；mxfp4 fake-quant 已打包（converted: PackMxfp4RoutedExperts）。
- FFN：squared_relu（tanh clamp scale 16）。
- 残差：**wide_residual 3 流**（retention init 0.999 / max_forget 0.1，write_init_scale 0.01）。
- DSA：topk 2048 indexer（4 头 × 128，match_nope，fp8 indexer），**逐层 sharing 字符串**（off×5, full, off×5, full,…周期 10）——indexer KV 每 full 层共享。
- MTP：1 块 draft，depth 3，megatron norm，is_moe + nope + shortcut_moe，自带 DSA（fp8_kv_cache=false）。
- 量化：fp8_e4m3 块动态（block 32×1，ue8m0 scale）；attention projections 与 indexer q proj 也 fp8。
- 视觉塔：30 层 ViT（patch_merge，gelu_tanh）——文本服务可先不载。

## 对照 Legion 现状
- `src/hf/mod.rs` 注册 arch：qwen4_exp / qwen3_5 / deepseek_v41 / glm5_next / nemotron 族——**无匹配**。最近邻是 nemotron_h（mxfp4/nvfp4 堆叠）与 glm_dsa（DSA 头），但两者都不含：GDP-Householder 线性注意力、wide-residual 3 流、latent-768 专家、squared_relu、nope+match_nope DSA、逐层 sharing。
- 分词：tekken 已有（src/tokenizer.rs:119 RE_TEKKEN）——唯一现成件。

## 裁定
兼容 = 新转换器（hf/nemochonk.rs）+ 新模型路径（GDP/wide-residual/latent-MoE 三件均为新 kernel 面）+ DSA sharing 语义，**周级工程且 kernel 面在 sm_70 无任何参考实现**。当前生产主线（bump-1221 三门禁、层 2 轮转窗、C 预取、DS-V4.1 冒烟）优先级全部更高。
→ **挂账不启动**；若上游或参考仓（refs/）出现同族实现再复议。
