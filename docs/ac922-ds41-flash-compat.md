# DeepSeek-V4.1-Flash-1214-NVFP4 兼容审计（2026-12-21）

- 模型：/data/models/LLM/DeepSeek-V4.1-Flash-1214-NVFP4（48 shards，399.5 GiB，model_type=deepseek_v41）。
- 转换器：src/hf/deepseek41.rs 在 bump-1221 树内（上游件，注释点名本模型验证过 fold 精确性）。
- `legion gguf check`（CPU-only，bin-1221）：**ok** —— 1010 张量（bf16 395 / f32 609 / nvfp4 120 / mxfp4 2…）+ Engram 层 {1,14} 表 1536×32 行哈希反量化全有限。输出留档 /data/work/legion-1221/ds41-check.out。
- YaRN：config rope_scaling yarn factor=16, beta_fast=32, beta_slow=1, orig=65536；转换器仅在 attention_factor==1 时放行（deepseek41.rs:~190），本 checkpoint 通过；模型侧 Rope::yarn 读全部四参数（src/model/deepseek41.rs:314）。
- 几何要点：40 层，kv_heads=1（MLA latent），head_dim=512，index_topk=512，384 路由专家×top6，shared=1，max_position=1M，dspark 3 层 MTP（在 ignore，MXFP4 保留原布局），engram 压缩词表 99092。
- 待办：4 卡冒烟（1,2,5,6，boot 期约 10 分钟，conv-tier 需新目录）；KV 形态为 latent 单向量 → tp 不可按 head 分（QFN 结论不适用，走 MLA 原生路径）；host 预算：expert_host 预计 ~110 GiB 级（engram 表大），与生产共存前先量 host_available。

## Host 预算测算（2026-12-21 定案，纯算术）

- 路由专家：3×2304×5120 = 35.39 M 参数/专家 × 384 专家 × 40 层 = 543.7 G 参数。
  NVFP4 密度 4.5 bit/参数（4b 值 + 每 16 值一个 8b 块 scale）⇒ **306 GiB** host arena 下限。
- 检查点总量 399.5 GiB − 专家 306 ⇒ 非专家段 ≈ 93 GiB（MLA attention×40 bf16、shared 专家、
  词表 129280×5120 bf16、Engram 两层 mxfp4 表、dspark/MTP）。
- 对照：QFN 生产 expert_host=74.2→66 GiB（NVFP4），生产 DIMM 533 GiB、运行中 available ~170 GiB。
- **结论**：DS41 与 QFN 生产共驻 host 不可能（306 > 170）。可行形态二选一：
  ① 独占 boot（断生产流量后 4/6 卡起 DS41，expert arena 306 + trunk 93 ≈ 400 GiB < 533，可行）；
  ② 专家下沉 conv-tier（NVMe 6.4T 容量足够，读带宽实测 5.5 GB/s 并发合计）——
     decode 每 token 专家字节 ≈ 6×35.39M×0.5625 ≈ 119 MB/token，超 C2C 与盘双预算，
     仅 prefill 主导场景可考虑。默认走 ①。
- 冒烟判据（待用卡）：boot 完成 + 单流 8K 往返；VRAM 分配器对 40 层×384 专家 slot 记账无溢出。

## gguf check 复跑（bin-1221 实二进制）

- /data/work/legion/bin-1221/legion（戳 0c5a50d）`gguf check` RC=0：
  types bf16 395 / f32 609 / mxfp4 2 / nvfp4 120，1010 张量全过，Engram 3072 行反量化全有限，
  留档 ds41-check2.out（与原 ds41-check.out 同判）。

## 运行时单卡冒烟（配方与状态）

- 形态：外置板 GPU3 单卡（lane 1，:8094），`--gpus 1 --experts cache`。GPU3/4 与内岛无 C2C，
  跨岛 P2P 必崩（S 记录）；外置板 NVLink 曾发生 link retrain，掉线期双卡 TP 亦不可用——
  单卡形态是当前 dev 冒烟唯一稳态。
- host 预算：本 boot 独占时 host_available ~170 GiB < 306 GiB arena 下限 ⇒ 运行时冒烟须待
  生产让道（①独占 boot）或缩小驻留集验证功能路径（不验满 arena）。
- 判据：boot 完成 + 中文/算术往返 + QSA/MLA 无 NaN + MTP(dspark) 接受率 + 长窗 needle。
- 状态：**未跑**（gate1220 三门禁占卡中，2026-12-21 11:40）。
