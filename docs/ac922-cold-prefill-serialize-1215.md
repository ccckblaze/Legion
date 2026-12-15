# §60 dev 单卡冷 prefill 解剖：行打包红利与串行化机制（2026-12-15，GPU5，bin-6323.new@aafc945）

夹具：`eval/peakload.py` K×32.7K 全新冷行（LCG 修复后真冷，seed 900001+ 逐臂换新），
stagger 0.2s；lane 脚本 `eval/dev15.sh`（slots / chunk / batch / EXPERT_GIB / EXTRA_ARGS 参数化），
日志 `f5/dev15/boot-12*-s*.log`，输出 `f5/dev15/k{1,2}-*.out`。

## 1. "冷行互稀释"= prefill 串行化，非带宽/算力共享

- slots=2 与 slots=1 两臂 K=2 wall 几乎相同（190.5 vs 194.5 s），聚合 ≈332-335 tok/s = K=1 单流满速。
- 步形证据：两臂全程 `ride=0`，`step plan` 从未出现双 prompt 行同步；slots=2 下 req01 虽 6 s
  获准入（queue_ms=5972），但 95 s 无任何步计划——与 slots=1 的"准入闸外排队 94 s"只差记账位置。
- 一方 prefill 时另一方 decode 沦为 rider：0.72-0.84 tok/s（vs 单流 22.0）。
- **结论**：`--prefill-slots` 不产生并行 prefill 增益（batch=chunk 时每步只容一行）；
  冷错峰调度（串行序+提前准入+合批）对总 wall 是零成本，只消尾行 rider 期与集体超时。

## 2. 两个正交把手（dev 定量）

| 臂 (chunk/batch) | K=1 wall | K=2 wall | 聚合 t/s | 步形 |
|---|---|---|---|---|
| 2048/2048（生产旧形对照） | 96-99 s | 190.5 s | 332 | groups=1 |
| 2048/4096 | 96.6 s | **159.7 s** | **396 (+19%)** | groups=2×[2048,2048] |
| 4096/4096 | **79.5-80.8 s (+21%)** | — | — | groups=1×[4096] |
| 2048/4096 + pieces=4 | 96.7 s | 171.7 s | 368 | groups=2（见 §4） |
| 8192/8192 单卡 | 崩（CUDA0_Spill OOM） | — | — | 判死 |

- **行打包**（batch=2×chunk）：两条冷行共享引擎步，`groups=2 chunk_tokens=[2048,2048]`，
  步级 model_gb 恒定 72.6-73.2 GB/步、双行步 model_gb_s 掉到 7.6-7.8（单行 12.2-12.5）——
  每 token 权重流读字节减半成立，但步时 9.4 s vs 5.9 s（+59% 而非 +0%）：打包红利被
  "每行 gather/compute 增量"部分吃掉，净赚 +19%。
- **chunk 加大**（2048→4096）：单行 wall -21%，同款摊销（4096 行步 model_gb_s 7.6 vs 2048 行 12.3）。
  单卡上限：chunk 8192 的 prompt 缓冲 3589 MiB 越界，UM spill 后 cuMemCreate OOM 崩溃。
  生产 4 卡已是 4096+batch 8192——本 dev 账证明该生产形已同时吃到两个把手（micro 1024 流水另计）。
- 生产含义：dev 单卡的"串行化+打包损失"在生产多卡 pipeline 下形状不同，不能直接外推
  wall 数字；但"聚合 ≈ 串行和 + 打包摊销"的机制账两形一致。

## 3. 专家缓存形态与 prefill 速率无关（钉死）

- 基线形 expert_cache slots=0（`--no-expert-cache-fill-prompt-room` + KV 65536）。
- EXPERT_GIB=0.7（slots=142-147）K=1 wall 96.1 s ≈ 基线 96-99 s；`pre_exp_host_gb` 步级归零与否
  不影响速率（prefill 权重流读走 staging 路径，与 decode 的 cache 命中不同源）。
- FILL=1（expert cache 吃 prompt 计算空间）在本形直接不可用：MTP pass 的 210-220 MiB
  compute buffer 分配 CUDA0_Spill=0 失败（`--expert-cache-fill-prompt-room` 默认路径在
  KV 131072+MTP 形状下越界），维持 `--no-expert-cache-fill-prompt-room` 定档。
- KV 65536 形下 expert-cache-gib 上限 0.73（help 的 free_mib 账吻合）；KV 32768+EXPERT_GIB=0.7
  boot 时 cache 自动涨到 147 槽——两旋钮共享 free VRAM，做对照必须钉死一个。

## 4. `--prefill-stage-pieces` 判否（单卡，K=1/K=2 双测）

- pieces=4 双臂：K=1 96.7 s（无差），K=2 171.7 s（**+7.5% 不利**，vs 同形 p0 的 159.7 s）。
- help 自述"4 V100 long-prompt pipeline 下层拷贝已在 matmul 前完成（no gain measured）"
  与实测一致；单卡无 long pipeline 也吃不到——分片把整层 DMA 打散成 4 段，反增拷贝事务开销。
- 挂账改判：**pieces 不采纳**（单卡与 4 卡口径同判否）。12.3→118 GB/s 的 prefill/decode 流读差
  不是"逐层等待"可解，是 gather 步形/深 n_past 注意力段的固有项。

## 5. 对冷错峰立项（用户方向）的判据更新

- 串行化已被证实 ⇒ 错峰 = 重排串行序，无聚合代价；目标只剩两件事：
  1. 尾行 rider 期消除（准入即 decode 的行应能进快道而非 0.7 tok/s）——层 2 轮转窗病根，不变；
  2. 集体超时：queue_ms 与准入等待预算化（`--resident-window-starve` 收紧），错峰只是把
     "同时饿死"变"按序喂"，配合 `--admit-gather-ms 5`（已在产）足够。
- 深窗 K=2 聚合上限账：单卡打包形 396 tok/s 冷入速率；生产 4 卡 micro-pipeline 的
  K=2 冷入聚合应从 4 卡 boot 日志的 step timing `groups=*` 行直接读，不需 dev 外推。

数据文件：`f5/dev15/k2*.out`、`k1-*.out`、boot 日志同名族；lane 形 slots=2 chunk=2048
batch=4096 KV=65536 FILL=0 为后续对照基线。

## P4 `--prefill-stage-pieces 4`: judged NO

Arms: same shape as P1 (c2048 b4096 slots2), pieces=4, fresh seeds
(900011 K=1, 900012 K=2).

- K=1 96.7s (= baseline 96-99s), K=2 storm wall 171.7s vs P1 159.7s
  (-7.5% against).
- The per-step account kills the mechanistic hope: the packed steps'
  `model_gb` traces are byte-identical between pieces=0 and pieces=4
  (72.689200616 -> 72.972316136 GB, step_ms 9.16-9.65 both arms), and
  `pre_exp_host_gb` stays 0.0 - the whole-table copy already sat behind
  the layer's matmuls at chunk 2048 (help's own note: copies finish
  before their matmuls), so piece-splitting buys no overlap and only
  adds launch overhead.

The 12.3 GB/s single-stream prefill rate is therefore NOT the layer-copy
serialization this knob targets; it is the per-token expert matmul cost
of the streamed tables (each token pays the full routed-expert bytes at
an effective device-side rate ~90 GB/s ceiling with the fp4 dequant tax,
roofline 1.4%). Chunk 4096 (P2) moved it to 79.5s by raising the matmul
arithmetic intensity; pieces does not.

## Levers ranked (dev single-card, cold deep rows)

1. `--max-batch-tokens >= 2 x prefill-chunk` -> pack cold rows into
   shared steps: K=2 wall -16%, aggregate +19%, bit-identical rows.
2. `--prefill-chunk 4096` -> K=1 prefill +21% on the 16 GB card
   (VRAM: prompt buffer 1795 MiB; 8192 spills and dies on one card).
3. `--prefill-stage-pieces` -> NO (P4).
4. Cold-stagger admission -> near-zero cost while steps serialize anyway
   (P1 mechanism); value is timeout-shape (bounded last-row wait),
   not throughput.
