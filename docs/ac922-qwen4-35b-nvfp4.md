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

## 8. S69.19 冒烟与定档数据（2026-12-06 04:39-05:45 CST，4 卡 0/1/3/4，`bin-q4.new` sha `7cb6fb41`）

**一句话**：q4 的 trunk 专家此前完全没进 VRAM 缓存，缺的不是代码而是 env——`LEGION_NVFP4_CACHE=1`。补上以后 41 层 × 256 专家**全驻**（`hit_rate=1.0`、`swaps=0`），2×262144 满窗两行同时持边，聚合 62.2 tok/s。

### 8.1 三个开放问题的裁决

1. **`expert cache layers=1 slots=256 gib=1.5` 的根因**（上一节的疑点 1，已闭）。
   `src/engine/lm.rs:3778` 的 `find()` 有一条硬门：专家栈若带 `.scale` 伴生张量，而
   `nvfp4_cache()`（`src/residency/experts.rs:50`，读 `LEGION_NVFP4_CACHE`）不为 1，该层直接判
   `None`——不进缓存，每窗从 host 读。q4 的 trunk 由 `stack_nvfp4` 建成 `ffn_{gate,up,down}_exps.weight`
   + `.scale`，与 GGUF pack 同构（`ne()[2]==n_expert` 过 `whole` 判据；`.scale` 是
   `F32[n_expert]`，正是池要求的形状），于是 40 层全被拒，只剩 fused MTP 头那层 BF16 专家被认出：
   `layers=1`、每槽 6 MiB（=BF16 专家尺寸）、只在 stage 3。带 `CACHE=1` 重启即
   `expert cache layers=41 slots=10496 gib=18.375`（10496 = 41×256，**每专家一槽**），
   每卡 `expert_cache_mib` = 4320/4752/4320/5424。设计文档：`docs/ac922-nvfp4-residency.md`。
2. **GEOMETRY-PASS**（疑点 2，判据改锚）。这条自述行在本机 Legion 侧从未出现，生产 flash-next 的
   日志同样 0 条——它是 Strata 线的锚。Legion 的等价证据是窗成形行：
   `decode window formation ... veto_geometry=0`（整个冒烟期间几何从未否决过窗）。
3. **MTP 头是否真在跑**（疑点 3，已闭）。两处正交证据：带 spec 的臂里 `piped round timing ...
   verify=true` 出现 23 次；把 `--spec` 剥掉以后 `expert cache layers` 从 41 降到 40，说明头确实
   作为第 41 层注册进了缓存。装载路径无需 `--spec-draft` 文件，走 `mtp.*` 张量。

### 8.2 性能（4 卡 q4 NVFP4，`LEGION_NVFP4_CACHE=1`，ctx 262144）

| 档 | pp tok/s | tg tok/s | 备注 |
| --- | --- | --- | --- |
| `s2k_x1` 单行 2.9K | 509.7 | 76.0 | 有 spec；无 spec 臂 501.9 / 62.4 |
| 单行 11.5K | 554.7 | 73.3 | |
| 单行 28K | 571.2 | 71.2 | |
| 单行 46K | 578.2 | 73.0 | 深窗单流几乎不掉速 |
| 单行 89.6K | 577.3 | 54.5 | |
| `s8k_x4` 4×11.5K | 241-250 | 1.4 / 1.7 / 26.0 / 27.9 | 有 spec；无 spec 1.3 / 1.6 / 39.8 / 42.0 |
| `m33k_x2` 2×46K | 254 | 27.1 / 27.9 | 聚合 ≈ 55，近线性 |
| **2×262144 满窗** | 冷 pp 402.5 | **30.75 / 31.48（和 62.2）** | edge-exact，ttft 0.28/0.73 s，span 17.12 s |

对照：flash-next 在这台机器上是 6 卡深窗单流 65.35、4 卡短窗 C1/C2/C4 = 35.7/67.7/107.5。q4 只有
3B 激活参数，单流更快是模型形状，不是引擎红利；可比的结论是**并发标度**——2 路近线性、4 路出 rider。

### 8.3 两条缺陷

**D1 · 开着 spec 时 greedy 不可复现**（新，阻塞 q4 带 MTP 上生产）。
同一 prompt 连发 6 次：自由文本 6 个不同输出（数字/短事实答案稳定）。隔离：

- `--spec` 剥掉 ⇒ 6/6 逐字相同（`finish=stop`、tokens 一致）；
- 同夹具打在生产 flash-next（`--spec mtp` + GGUF Q8_0 头）⇒ 8/8 相同。

机制上游已写明，不是本项目的新 bug：`docs/serving.md:85`（`--spec-gate-cost-model`——序列数到
`--spec-max-batch` 以上时草稿步与验证步的批形不同，greedy 文本会变）与 `:86`（`--spec-row-cost`——
深度自适应本身改文本）。也就是**验证步的批形随自适应深度变化，而 q4 这条路上批形会改位**。
解法候选是现成旗标 `--spec-fixed`（help：fixed speculative depth, disabling acceptance adaptation
and the batch gate），待一次 boot 判定；同时读 `/metrics` 的
`legion_engine_spec_acceptance_rate` 给 fused 头定质。

**D2 · 4 路并发的轮转窗**（既有，非 q4 专属）。`s8k_x4` 两快两慢，且与 spec 无关（见上表两臂），
仍是 `lend`/`micro_for` 那条二开线：深窗把专家 VRAM 借给 KV ⇒ 轮转窗起不来 ⇒ 其余流降级 rider。
q4 这边多一个有利条件：专家全驻、`swaps=0`，借槽的动机本就存疑，值得作为该机制的干净试验台。

### 8.4 定档

q4 线可执行、可复现的形状 = 4 卡、`LEGION_NVFP4_CACHE=1`、`--spec` 关闭（D1 判定前回退此档）：
短窗单流 tg 62，深窗单流 54-73，2×满窗并发近线性，`hit_rate=1.0`。
开 spec 的增益（62 → 68-76，约 +10-20%）在 D1 结清前不进生产配置。

### 8.5 挂账（需要卡，按性价比排序）

1. `--spec-fixed` 判 D1 + `/metrics` 读接受率定 fused 头质量（一次 boot，10 分钟）。
2. `--n 4 --total 262144` 找并发极限（现测：2 路线性、4 路 rider；host KV tier 1179648 恰好容得下
   4×262144，值得知道它是饿死还是崩）。
3. q4 视觉塔：`/data/models/LLM/vision-test/mmproj-BF16.gguf` 在位，Legion 的 ggml merger 与
   Strata 的 GPU 编码不是同一实现，采纳前须实机 cosine + det 门。
4. 1M 原生窗（lane 定 262144，模型声明 1M）。
