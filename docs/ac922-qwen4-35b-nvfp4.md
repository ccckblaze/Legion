# Qwen4-35B-A3B-NVFP4 在 AC922/Legion 上的适配（2026-12-06 起，4 卡线）

## 0. 一句话结论

这个 checkpoint **不需要写转换器**：Legion 的 `src/hf/` 已经有 qwen4 族的 ModelOpt NVFP4 直读路径
（`src/hf/nvfp4.rs` + `src/hf/qwen4.rs::moe` 走 `nemotron_h::stack_nvfp4`），唯一的缺口是
`config.json` 的 `model_type` 叫 **`qwen4_moe`/`qwen4_moe_text`** 而不是 flash-next 的
`qwen4_exp`——已以 3 行分派别名补齐（commit `68a3fd9`，数值路径零改动，对既有模型无影响）。
启动方式：`serve --model /data/models/LLM/Qwen4-35B-A3B-NVFP4`（`model_path.rs:27` 认 safetensors 目录）。

## 1. 在机器上的东西

| 件 | 路径 | 体量 |
|---|---|---|
| NVFP4 checkpoint（HF，RadixArk） | `/data/models/LLM/Qwen4-35B-A3B-NVFP4/`（11 分片） | 44 G |
| UD-Q4_K_XL GGUF（2 分片）+ MTP Q8_0 + mmproj | `/data/models/LLM/Qwen4-35B-A3B-GGUF/` | 37 G |

checkpoint 自带 `model.visual.*`（333 tensor）与 `mtp.*`（31 tensor）⇒ 多模态塔和 MTP 头都在件里，
不必再找 mmproj。

## 2. 形状（config.json / GGUF 元数据实测，非推测）

| 项 | 35B-A3B | flash-next（对照） |
|---|---|---|
| architecture | `qwen4exp` | `qwen4exp` |
| transformer 层 / GGUF block_count | 40 / 41（含 MTP 块） | 48 / 48 |
| hidden / heads / kv heads / head_dim | 2048 / 16 / 2 / 256 | 2560 / 24 / 2 / 256 |
| linear:full 层比（`full_attention_interval`） | 3:1（30/10） | 3:1（36/12） |
| indexer | top_k 2048、ratio 4、4 heads×128 | 同 |
| experts | **256 选 8** + 1 shared，ffn 512 | 512 选 10 + 1，ffn 640 |
| hyper-connection | count 4，low_rank 256 | count 4，low_rank 320 |
| context_length | **1,048,576** | 262,144 |
| PLE | ngram 3、heads/ngram 8、base 1e7、parts 128、`ple_layer_ids [2]` | 同族 |
| vocab | 248,320 | 同 |

## 3. 容量算账（这题的真正看头）

**专家池字节**（NVFP4 = 0.5625 B/值，与 GGUF type 40 一致）：

```
每专家 3 个矩阵 × (512×2048 值) × 0.5625 B = 1.77 MiB
1.77 MiB × 256 专家 × 40 层 = 18.1 GiB      （flash-next：68 GiB）
```

⇒ **4 卡 = 每卡 4.5 GiB，整个专家池可以全驻 VRAM**。这是这台机器上第一次出现
"专家不用流式搬运"的工况：`hit_rate` 的定义性上限是 1.0，§69.16 那类驻留策略问题、
host-tier 投送税、`lend` 借槽交互在本模型上**结构上不存在**。

推论（必须实测证实/证伪，不预先记账）：
- tg 的矛盾从"投送"整体移到"算力"——sm_70 无 FP4 MMA 的反量化税成为唯一大头；
  于是 QPN2/fragment-order 那条被判死的路在本模型上**值得重新问一次**（驻留=100% 时
  姊妹的微基准条件才成立）。
- PP：每 token 专家流量从 ~1.3 GiB 量级降到纯 HBM 读，深窗冷算的带宽墙消失。
- 剩余 RAM 压力只有 KV：per-token host KV 与 flash-next 同量级（~20 KiB，kv 2×256×2×1B×10 层），
  ⇒ 262K×4 与今天同预算；1M 单流 ≈ 20 GiB host KV，RAM（559 G）装得下，但 `--resident-window-budget`
  与满窗夹具要按新窗长重标定。
- PLE ngram 表比 flash-next 小一个数量级（base 1e7×128 vs 3.2e8×160）⇒ mlock 压力大幅下降。

## 4. 命名面：两条路要走的东西不一样

| 路 | 现状 |
|---|---|
| **HF 直读**（本票选的） | 映射器已产出 Legion 名（`attn_qkv`/`attn_gate`/`ssm_alpha`+`ssm_beta`/`hc_*_down`+`_inject`），只差 arch 别名 ⇒ 已通 |
| **unsloth 的 35B GGUF** | 用了另一套（更新的）融合命名：`attn_qkv_gate`、`ssm_beta_alpha`、`hc_attn_down_inject`、`blk.N.nextn.*`（MTP 内联为第 41 块）。10 个模板名与 Legion 现有查找表不符 |

GGUF 路若要跑（拿 UD 做对照臂），需要的是**加载侧的别名/视图切分**（沿 `ne[1]` 的拼接，块对齐，
纯视图即可，无需重量化）：
`attn_qkv_gate [in, 8192+4096] → attn_qkv | attn_gate`、`ssm_beta_alpha [in, 2×32] → ssm_beta | ssm_alpha`、
`hc_*_down_inject [8192, 256+4] → hc_*_down | hc_*_inject`、`blk.N.nextn.* → blk.N` 的 MTP 块。
本票先用 HF 路，GGUF 别名挂账（它同时能把"UD 对照臂"从 37 G 磁盘件直接跑起来）。

## 5. 验收计划（顺序即优先级）

1. **冒烟**（1 卡不行，2 卡起，4 卡最省时间）：`--model <hf dir>` 载入通过 ⇒ 看 boot 自述的
   `expert cache layers= slots=` 是否覆盖全部 40 层、`hit_rate` 是否 ~1.0、KV/内存计划是否合理。
2. **能力门**：det×3、quant_quality、divprobe、NIAH 多深度、acc 漂移哨兵（模型变更必走，非 bitwise）。
3. **性能**：与 flash-next 同夹具（ladder 5 带 + 131K C1/C2/C4 + fullwindow），并把窗长上限
   从 262144 探到模型声明的 1,048,576（先确认 `--ctx-size` 与窗预算的形状不互相打架）。
4. **并发定档**：4 卡按"卡数=满窗并发数"的既有纪律重取（专家全驻后，并发预算的主要约束变成 KV）。

## 6. 风险与未决

- `stack_nvfp4` 在 256×40 = 10240 个 per-expert tensor 上的装载时间（首 boot 可能偏慢，需要看是否有 lazy 路径）。
- ModelOpt 的 `input_scale`（W4A4 的激活全局尺度）在本路线**被忽略**（sm_70 走 W4A16 反量化），
  与 flash-next 同口径，但要在 quant_quality 上确认与参考实现的差异方向。
- `vision_config` 是 35B 的原生塔，Legion 的 HF 视觉路径（`src/hf/vision.rs`）是否认这套名字未查。
- 1M 窗：`qwen4exp.context_length` 是元数据声明，真实可用长度要按 RoPE/scaling 与夹具实测确认，
  且与 `--resident-window-budget`/满窗判据（§S69 全部基于 262144）不能直接混用。

## 7. S69.18 boot 前审计（2026-12-06 凌晨，全部在冒烟之前用源码+索引钉死）

第 4 节的"唯一缺口是 model_type"**不成立**，索引核对又发现两个，且都在 boot 路径上：

1. **PLE n-gram 表跨文件**（`881de38`）。128 个 `ngram_embedding.shard_i.weight`
   （F8_E4M3 `[1250028,128]`，每片 152.6 MiB）散在 5 个 safetensors 分片（27/27/27/27/20），
   旧 `ple()` 强制"同文件+dtype+shape"直接报错。放宽为同 dtype+shape，跨文件时按索引序
   `gather`（每片一个 FileRange，物理拼接即索引序，故不需要单文件路径的 BLOCK_ORDER 元数据）；
   合并表 `[128, 1250028×128]` FP8 = 20.5 GiB，`gather` 自带逐字节守恒断言，错了当场报。
   单文件情形保留原零拷贝整段读。
2. **MTP 头是 fused 布局**（`e68c7d5`）。`hf_quant_config.json` 的 `exclude_modules` 含 `mtp*`：
   草稿头整体 BF16 不量化，且 expert 以 `mlp.experts.gate_up_proj [256,1024,2048]` +
   `down_proj [256,2048,512]` 融合存储（无 `.weight` 后缀、无 scale）；旧 `qwen4::moe()` 只认
   per-expert 命名（trunk 的形状）。移植 `qwen35.rs` 的 fused 分支：gate 取前 ff 行、up 取后
   ff 行（`gather_rows`），down 的字节序与 ggml `[ff,n_embd,E]` 天然一致（direct）。
   trunk 无 fused 键，NVFP4 路径零改动。

核对过、无需动的：tokenizer（248,044 真 token + 276 pad，GGUF 与 compat 同 id；chat_template
逐字节同）、`mtp.*` 的 31 个键名 vs `build_mtp` 期望、`fc_embedding/fc_hidden [2048,2048]` 方形
断言、`moe_intermediate_size 512 / num_experts 256 / top8` 与 fused 形状一致、`model_type`
分支（`open_mtp` 已认 `qwen4_moe`）。

**冒烟管线**（night5 之后自动接）：`bin-q4.new`（pwr9 分支，`881de38`+`e68c7d5`）→
`eval/q4smoke.sh` 经 `wprod bench` 起 :8097，`LEGION_STRIP` 剥掉 lane 基线里三个 flash-next
专属旗（`--spec-draft` 草稿件、`--expert-profile` 异模型画像、`--mmproj` 异塔），
`LEGION_NVFP4_STAGE=0` 沿用 f15 裁决；判据顺序 = 内存计划与 `expert cache slots`（全驻预期）
→ GEOMETRY-PASS → det×3 → ladder → 2×262K 满窗。`eval/night6.sh` 以 night5 的日志终标为门，
EXIT trap 无条件恢复生产并归档。

**本节未决**：MTP 头 fused 读入后 `hit_rate`/draft 接受率未测（q4smoke 的 mtp 行会给出第一批数）；
35B 的原生视觉塔（第 6 节第 3 条）与 1M 窗（第 4 条）仍是挂账，冒烟只跑到 262144。
