# NemoChonk-Nano-95B-A7B-Preview 兼容评估（2026-12-19）

模型=/data/models/LLM/NemoChonk-Nano-95B-A7B-Preview/，实为 Mistral 5 Nano（Nemotron
Coalition），95.2B 总参 / 6.7B 激活，1M 窗，4 shard safetensors 共 63.3 GB（MXFP4 专家 +
FP8 block128/32 主干 + ue8m0 scale），tokenizer=n4-v6 tekken.json（262K vocab）。

## 架构要点（params.json）
- 72 层，head_dim 256，n_kv_heads=1（MLA 式单 KV 头→QFN 式可分头不成立，KV 按 TP 复制侧
  与 DSV4.1 同题，需 latent 形态处理）。
- dsa：topk 2048、4 头、head_dim128、fp8_indexer+fp8_kv_cache，sharing 稀疏分布（7 的倍数
  层 full）——与 Legion dsv4/glm_dsa 的 lightning-indexer 同族。
- hybrid_layer_pattern M-M-M*EMEMEM*...：M=GDP 线性注意力层（n_qk/v_heads 24,
  qk128/v64, conv_kernel4, mamba2 output_gate, softplus decay, num_householder 3），
  E=DSA 全注意力层。
- moe：512 专家 top10 + 1 shared，expert_latent_dim 768（latent MoE），squared_relu
  ffn，shortcut_moe，NORMALIZED_SIGMOID renorm + load_balancing_bias。
- residual.wide_residual：num_residuals=3 多流残差 + retention 门（reader/writer
  logit）——对应 Legion 已有 GGML_OP_DSV4_HC_* 的 hyper-connection 机制族。
- mtp：1 层 depth3 MoE 头（带 dsa）；README 明言 vLLM 当前 mamba2+GDN 不支持 MTP。
- vision_encoder 30 层（1540px，patch14）——首轮不接。

## 与现有 loader 的映射
- 已有：DSA indexer/稀疏注意力（dsv41/glm_dsa）、HC 多流残差 op、MoE latent（qwen4 路线
  含 expert_latent）、mxfp4/nvfp4 量化族、tekken 先例（kimik3 用 tekken.json）。
- 缺口（按工作量）：1) GDP 线性注意力核（convNd+householder+mamba2 gate，可参照
  gated_delta_net*.cu 改写，但 householder 形式是新的）；2) params.json→GGUF 转换/直读
  loader（新架构键）；3) n4-v6 tekken 接线（kimik3 路径可复用）；4) MTP 头先不接。
- 结论：非小票——GDP+householder 是新 kernel 面，估计周级；建议先做 2/3（纯 I/O+词表，
  可让 dense 部分先跑），注意 VRAM：63.3 GB 权重 + 1M KV(FP8) 在 6x16GB 上 host-tier
  流式是主战场。

## 状态
评估完成，未动工。优先级低于 tier-TQ 配对与层2轮转窗主线。
