# NemoChonk-Nano-95B-A7B-Preview 兼容性评估（2026-12-19，静态调研）

模型：/data/models/LLM/NemoChonk-Nano-95B-A7B-Preview/
（Mistral 5 Nano Preview，Nemotron Coalition 联合预训练；95.2B 总参 / 6.7B 激活；4 shard safetensors，63.3 GB）

## 架构要素（params.json 实测）
- attention：DSA 稀疏注意力（indexer topk=2048、4 头×128、fp8_indexer、fp8_kv_cache；sharing 模式按层表，72 层中 5 层 full-sharing）
- 线性注意力：GDP（n_qk/v=24 头、qk128/v64、conv_kernel=4、mamba2 output_gate、num_householder=3、softplus decay）
- 残差：wide_residual（3 条残差流，retention init 0.999 / max_forget 0.1，reader/writer 逐层）
- MoE：512 路由专家 top-10 + 1 共享专家；expert_latent_dim=768（latent-rms-norm）、shortcut_moe_pos1、NORMALIZED_SIGMOID renorm、load-balancing bias；experts_fake_quant=mxfp4（PackMxfp4RoutedExperts=true）
- 其它：nope、squared_relu FFN（tanh clamp 16）、head_dim=256、n_kv_heads=1（MLA-like 单 KV 头）、vocab 262144（tekken n4-v6）、max_pos 1M、MTP depth=3 且 is_moe+dsa、vision encoder（30 层 ViT + patch_merge）、unemb logits fp32
- 量化：非专家权重 fp8_e4m3 block(1x32)+ue8m0 scales；路由专家 mxfp4

## sm70（V100/AC922）符合性
1. fp8_e4m3 / mxfp4 均无原生 MMA（需 sm89/sm100+）→ 全部要反量化 fp16 路径，与 NVFP4 线同题且更重（KV 也要 fp8 反量化、indexer fp8）。
2. n_kv_heads=1 + head_dim 256：KV 按 head 切分的 tp 形态退化为单头不可分——多卡 KV 只能复制（与 QFN 的 GQA 可分形态相反），复制税≈6× 每流 KV。
3. DSA topk=2048 块选择 + fp8 KV 冷层：现有 qsa/paged 原语部分对口，但 fp8 block scale 路径未接。
4. householder-3 GDP 与 wide-residual 3 流：Legion 无任何 kernel（nemotron_h.rs 是 GGUF 旧代 Mamba2 转换路径，不含 householder）。

## Legion 现有先例覆盖度
- DSA indexer：src/hf/deepseek41.rs、glm_dsa（部分对口，dtype 不同）
- 线性注意力：qwen4 GDN（gated delta net）有 mma kernel，但 GDP+householder 形状不同
- 专家流式驻留 / host-tier / conv-tier：架构无关，可全量复用
- 结论：这是**新 arch loader 周级工程**（loader+6 类 kernel+tekken 解码+vision），不是现有家族的参数适配。

## 裁决建议
- 本机 AC922 上该模型的性能形态（fp8→fp16 反量化、单 KV 头复制、fp8 KV 冷层）在 sm70 无速度红利，工程量>收益。
- 挂账不排：若后续要接，先决条件是 (a) 作者侧或姊妹线出 GGUF 转换（llama.cpp refs/llama.cpp-v100 的 nemotron 系转换器不含本代 spec），(b) 或我们做 fp8→q8_0 离线重量化再走现有 q8 路径（质量门全链）。
- 本轮不开展代码兼容；文档留档即结案。
