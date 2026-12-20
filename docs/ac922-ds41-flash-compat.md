# DeepSeek-V4.1-Flash-1214-NVFP4 兼容审计（2026-12-21）

- 模型：/data/models/LLM/DeepSeek-V4.1-Flash-1214-NVFP4（48 shards，399.5 GiB，model_type=deepseek_v41）。
- 转换器：src/hf/deepseek41.rs 在 bump-1221 树内（上游件，注释点名本模型验证过 fold 精确性）。
- `legion gguf check`（CPU-only，bin-1221）：**ok** —— 1010 张量（bf16 395 / f32 609 / nvfp4 120 / mxfp4 2…）+ Engram 层 {1,14} 表 1536×32 行哈希反量化全有限。输出留档 /data/work/legion-1221/ds41-check.out。
- YaRN：config rope_scaling yarn factor=16, beta_fast=32, beta_slow=1, orig=65536；转换器仅在 attention_factor==1 时放行（deepseek41.rs:~190），本 checkpoint 通过；模型侧 Rope::yarn 读全部四参数（src/model/deepseek41.rs:314）。
- 几何要点：40 层，kv_heads=1（MLA latent），head_dim=512，index_topk=512，384 路由专家×top6，shared=1，max_position=1M，dspark 3 层 MTP（在 ignore，MXFP4 保留原布局），engram 压缩词表 99092。
- 待办：4 卡冒烟（1,2,5,6，boot 期约 10 分钟，conv-tier 需新目录）；KV 形态为 latent 单向量 → tp 不可按 head 分（QFN 结论不适用，走 MLA 原生路径）；host 预算：expert_host 预计 ~110 GiB 级（engram 表大），与生产共存前先量 host_available。
