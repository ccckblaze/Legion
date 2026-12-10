# AC922 深风暴下的 agent 链地板：warm 行 15.5 s 首 token 等待的拆解（2026-12-10 生产 boot 11:16，bump1210 + ws90）

**结论先行**：09:41 崩溃 boot 与 11:16 修复 boot 的"暖行 tg 8.9-19、聚合 ~31 不乘算"里，
decode 侧其实正常（rider 行在风暴中仍 17-19 tok/s，ws90 的 gap 轮在工作）；
**真正的残余账在 prefill 步的粒度**：一条 210K 冷行以 8192-token 微块独走时，
每步 7.7 s（NVFP4 pp ~1060 tok/s × 8192 ÷ 竞争 ~2.2×），同窗任何 warm 行的
重验（只有几百个新 token）也要等 1-2 个步边界 ⇒ 每回合固定 +15.5 s，风暴期 admission 排队 6-110 s。

**修订（同日 13:36，mix4 四臂实测，见文末）**：步粒度归因**证伪**。风暴期 warm 行的
134-136 s 是 `--prefill-slots` 的准入闸（`lm.rs:7966` 的 `prefilling.len() < prefill_slots`），
不是步边界；把 slots 从 2 放到 4 后该等待从 134 s 降到 5 s，但 warm 行的
`queue_ms + 响应墙钟` 总量守恒（150 s → 155 s）——等待只是从队列搬进了 prefill。
**残余矛盾是冷 prefill 的每 token 引擎供给，不是调度形状**：层 0 的三个形状把手全部出局。

## 账目（日志 `logs/legion-4-20261210-111609.log`，UTC 04:33-04:51 窗）

- 冷行 prompt=210560 cached=0：prefill_seconds=442.1（04:33:13 起跑，04:40:35 出首 token），
  全程 `chunk_tokens=[..., 8192]`、`step_ms≈7.6-7.9`、model_gb/步 ≈ 610-665 GB（link 73-78 GB/s 未顶满）。
- agent 链 warm 行 n=157（cached>99%，缺 69-317 token）：
  - 静默时段：prefill_seconds 地板仍 ~15 s？— **不是**。风暴前 04:35-04:39 每行 15.02-15.69 s，
    与冷行 8192 大步同窗（step 387/388 = [46,8192]/[23,8192]）：warm 行自己的计算 ≈0.3 s，
    等的是步边界。两拍一窗即 15.5 s。
  - 排队账：queue_ms 6.1-6.7 s（静默，resident-window-budget pop 等）→ 风暴 98.2/100.5/110.5/111.7 s。
- decode 侧排除：`veto_lend=0 veto_shape=0`；04:47:16 起轮转窗成形（formed=1，max_decoding=4）；
  风暴内完成的行 decode_tok_s = 8.9/18.3/19.1/18.3 —— rider 病已由 ws90 压住，
  剩余低值（8.9）属于与冷大步共享步槽的那条。
- 纠正旧口径：`docs/ac922-rider-lane-plan.md` §0 判死的"每步一采样"确实是病根史，
  但 210K+ 档"聚合不乘算"现在钉死为 **单条冷 prefill 的步粒度独占 + admission 串行**，
  与 lend/轮转窗无关（veto_prefilling 账吻合：形成账在 04:44-04:47 全是 veto_prefilling=1..3）。

## 候选把手（按侵入度）

1. **混合负载下的 pp 让步**：warm 行在编时把冷行微块上限从 8192 收到 2048-4096
   （`--max-batch-tokens`/micro 族）。反面教材：`exec.rs:3043` "每块必读全部路由专家" ⇒
   缩块会放大冷行自身的墙钟（W1 的 512 教训），要按"有 warm 等待者才缩"的条件形态做。
   改 batch 形状 ⇒ 三门禁。
2. **admission 的 pop 地板**：静默时段 6.1-6.7 s 的 pop 等待与 revive 1.01 s 定时器同族
   （`docs/ac922-revive-queue-1s.md`，dev ladder 还挂着）——一并裁决。
3. **风暴整形已有旗标未扫参**：`--prefill-slots 2`（现产）对 210K 档是否应=1、
   `--admit-prefix-wait-ms 60000` 的 yielding 对异会话冷行是否该关掉——dev 配对臂。

## 与 tier-TQ 的关系

本票不动字节账。warm 重验的 host→VRAM KV 读回 + 风暴期刷盘是 tier-TQ V-only 的靶区
（−24% 搬运），两者正交；若 T 臂过门，本票的步粒度实验放在 T 定档之后做，避免双变量。

## 验证队列（dev 卡 2/5，T 臂收官后）

- 夹具：1×210K 冷 + 4×226K warm 链回合（每回合 +300 tok）同窗；
  读数：warm 行 prefill_seconds 分布、admission queue_ms、冷行 prefill 总墙钟。
- 臂 A：现产（8192/ps2/admit60s）；臂 B：`--max-batch-tokens 4096`；臂 C：B+`--prefill-slots 1`。
- 判据：warm 首 token p50 ≤ 8 s 且冷行墙钟劣化 ≤ 15%；改形状 ⇒ quant_quality+divprobe+NIAH。

## 四臂实测裁决（2026-12-10 13:04-13:36，4 卡 0/1/3/4，端口 8091，每臂全新 conv-tier）

夹具换成可复现的 `eval/stormturn.py`（`eval/mix4.sh <tag> [extra-args]`）：
A 一条 155K 冷行 → B 静默 warm 重验（对照，付 0）→ C 同时放入 2 条 155K 冷行 + ≤1 s 后发同一 warm 重验
→ D 风暴排空后再验一次。`max_tokens=40`，故 warm 行自身计算 ≈0.3 s，读数几乎全是等待。

| 臂 | 追加旋钮 | A 冷 wall (s) | B queue / wall | **C queue (s)** | **C wall (s)** | C 总 (q+wall) | D queue / wall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S0 | 现产（=lane.env：mbt8192 / lbt16384 / lpm1024 / ps2） | 106.1 | 8.4 ms / 2.72 | **134.02** | 150.36 | 284.4 | 32 ms / 2.67 |
| S1 | `--max-batch-tokens 4096` | 104.5 | 8.6 ms / 2.63 | 133.86 | 149.66 | 283.5 | 33 ms / 2.68 |
| S2 | `--long-batch-tokens 4096` | 105.6 | 8.6 ms / 2.76 | 135.86 | 151.15 | 287.0 | 36 ms / 2.66 |
| S3 | `--prefill-slots 4` | 104.8 | 8.4 ms / 2.69 | **5.02** | 150.26 | **155.3** | 2474 ms / 5.43 |

- **S1/S2 无差别**（C queue 133.9/135.9 vs 基线 134.0，A 冷 wall 三臂 104-106 s 同值）：
  缩 `--max-batch-tokens` 与 `--long-batch-tokens` 都不改风暴期的等待，与源码一致——
  长行走的是 `big = lent && !lent_short` 分支，其 `chunk`/`max_batch` 取 `long_batch`
  （`lm.rs:10324` 起），而 `--max-batch-tokens` 只进入 `else` 分支与 `fit::Sched.max_batch`。
  S2 把 `long_batch` 从 16384 压到 4096 也无效：说明等待不由步长决定。
- **S3 定位到闸**：C 的 queue_ms 由 134 s → 5.0 s，且释放时刻（S2 里 C 在 storm#1 完成
  05:25:14 后 1 s 被 admit）正对上 `prefilling.len() < self.prefill_slots`（`lm.rs:7966`）。
  warm 重验虽然只新增 78 个 token，但仍要占一条 prefill 槽，于是被两条冷行挡在门外。
- **但收益不成立**：C 的 `queue + wall` 从 150 s（S2：135.9 + 15.2）变 155 s（S3：5.0 + 150.3），
  只是等待换了名字——admit 之后它与两条冷行分食同一条流水的步预算，prefill_seconds
  从静默的 1.32 s 涨到 145 s 级。D 也出现 2.47 s 的残留排队。
  **风暴期内引擎供给守恒**，配置级 reshape 只是在 queue 与 prefill 之间搬运同一笔账。
- 副产：warm 行的对照基线钉住了——静默 155K 重验 = **queue 8 ms / wall 2.7 s / prefill 1.32 s**
  （`cached=155584`，conv-tier 复活后跨请求前缀命中），这条是后续任何调度票的地板读数。

## 下一步刀口（层 0 出局后）

1. **tiny-take 行的步份额**：warm 重验的新内容只有 78 个 token，却要排满整条长流水。
   二开形态是在 `Worker::step` 的 chunk 规划里给"剩余 prompt < 一个 KV_BLOCK 量级"的行
   留一个前置小步（不与冷行的 micro-chunk 争同一预算），判据 = C 的 `queue+wall` ≤ 20 s。
   它改 batch 形状 ⇒ 三门禁（quant_quality + divprobe + NIAH）。
2. **冷 prefill 的每 token 成本**：A 冷行 155617 tok / 104 s = **1496 tok/s**（三臂一致，稳定可复现），
   这是风暴的总量来源。低于 reshape 的收益上限，只能从 pp 本体（chunk 读专家的字节账、
   `prefill_link_gb_s` 未顶满的那部分）拿。
3. **崩溃账（缓解非根治）**：09:47 的真崩溃（`legion-4-20261210-020213.log`，无 reserve 的旧配置）
   仍是 deep-storm VMM OOM：device 3 `cuMemCreate` 804 MiB 失败 → `ggml-cuda.cu:109` abort。
   `--expert-cache-reserve-mib 2048` 后 11:16 boot 跑 1 h 47 m、四臂各 8 min 全绿（`alloc_fails=0`），
   但根因（深行 unstaged 步的 VRAM 峰值）未修，风险仍在，见 `docs/ac922-deepstorm-oom-abort.md`。

## 步账：为什么 reshape 只是搬运（S2 的 `LEGION_DEBUG_STEP_TIMING` 原始读数）

风暴窗（05:22:49-05:25:14）逐步读数，`groups=2 chunk_tokens=[1024, 8192]`，`decode_rows=0`：

| 步形态 | chunk | step_ms | model_gb/步 | MB/token |
| --- | --- | --- | --- | --- |
| 单行（step 0，无同窗冷行） | `[1024]` | 2563 | 145.8 | **142.4** |
| 双行（lead + rider） | `[1024, 8192]` | 5731-8009 | 653.5-665.6 | **71.6** |

两点线性拟合（同一批步，link 114 GB/s、roofline 9-13%，均未顶满）：

```
bytes_per_step ≈ 82 GB（每步固定成本：图的输入/输出、采样、专家缓存每步的记账）
                + 62 MB/token（边际：路由专家权重按 token 块流过 C2C）
```

- **固定成本按步付，不按行付**：所以步内的 token 越多越省。rider 行被
  `--long-pipeline-micro 1024`（`lm.rs:10374` 的 `micro_for` → `set_pipeline_micro`）
  钉在每步 1024 token，等于让它单独承担 82 GB 的固定成本 ⇒ 142 MB/token；
  同一步的 lead 以 8192 token 摊薄到 72 MB/token。这就是风暴里
  "lead 136 s 完成、rider 270 s 才完成"的全部来源。
- **推论（未测）**：把 `--long-pipeline-micro` 抬到 4096，双行步的 token 产出从 9216 升到
  16384，按上式每步 1088 GB ÷ 114 GB/s ≈ 9.5 s ⇒ 有效 **1720 tok/s（现 1589，+8%）**，
  而 2×155K 风暴的总墙钟 311232/1720 ≈ **181 s（现 270 s，−33%）**。
  收益量级来自"公平推进 + 固定成本摊薄"，不来自任何单行变快。
- **代价即护栏**：`--long-pipeline-micro` 同时是 unstaged 深窗的 OOM 上限
  （`lm.rs:10410` 的 AC922 注释：4099 token 的 unstaged 步要 1735 MiB，而当时各 stage 只有
  1722 MiB free ⇒ UM 溢出 ⇒ `cuMemCreate` abort）。抬 micro 必须有
  `--expert-cache-reserve-mib` 兜底，且 `long_micro_cap`（`lm.rs:9771`，#1216）会在装不下时
  自动回落到 ≥512 的最大可用值。**因此 S4 是一次判生判死的对照，而非安全票。**
- 排队闸（`lm.rs:7966` `prefilling.len() < prefill_slots`）与步账是两笔独立的账：
  放开 slots 只让 warm 行提前进入"按 rider 份额被摊薄"的状态，总量不变，故 S3 无收益。

## 下一轮验证队列（4 卡窗口，需让道）

- S4 = `--long-pipeline-micro 4096`（保持现产 ps2）：判据 = 风暴排空墙钟 ≤ 270×0.75 s
  且无 `cuMemCreate` OOM/无 UM 溢出（`alloc_fails=0`、`revive_aborts=0`）。
- S5 = S4 + `--prefill-slots 4`：判据 = warm 行 C 的 `queue+wall` ≤ 40 s（S0 为 150 s）。
- 采纳前：改 batch 形状 ⇒ `quant_quality` + `divprobe` + NIAH 三门禁；1K-token 段不得背书。

## 生产 boot 13:36（`legion-4-20261210-133622.log`，reserve+ws90 上线后，纯 warm 流量 n=30）

交还流量后 10 分钟的真实分布，与 mix4 的结论**不矛盾但换了主角**：

| 量 | p50 | min | max |
| --- | --- | --- | --- |
| `queue_ms` | **30 ms** | 5.5 | 5998 |
| `prefill_seconds` | **6.05 s** | 0.76 | 56.5 |
| `seconds`（墙钟） | 18.45 s | 2.88 | 108.0 |
| `decode_tok_s` | **37.4** | 17.9 | 58.8 |
| `decode_link_gb_s` | 14.0 | — | 26.0 |

- **admission 已经便宜**：queue p50 = 30 ms（mix4 里 134 s 的是"2×155K 冷行同窗"这一人造风暴；
  真实 agent 流量此刻 0 条冷行、30/30 条 warm）。**残余 TTFT 主体是 `prefill_seconds` 6.05 s。**
- 但这 6 s **与工作量无关**：新 token 数 64 的行有 0.76/0.83 s，也有 9.32 s；
  169 个新 token 的行 14.99 s。按 `prefill_model_gb` 重排即得同一形状：
  `newtok=64 → 30.1 GB`、`newtok=71 → 52.2 GB`、`newtok=169 → 39.6 GB`、`newtok=624 → 100 GB`
  ⇒ **每行每步约 30-90 GB 的固定专家流，边际 token 成本反而小**（470/735/234/160 MB per new token）。
  与 S2 步账（82 GB/步 + 62 MB/token）同源：warm 行的 prefill_seconds ≈ 它排到的那一个步。
- **并发极低，不是配置否决**：`decode window formation` 在 05:47 段是
  `veto_shape=27-31, formed=0, single_seq_steps=27-31, subgroup_steps=0`——
  等待者从未超过 1 条，所以 `groups_of` 成不了窗。按 `pipe.rs:151` 的口径这是工作流故事，
  不是 `--pipeline-min-group` 配错。**这条 boot 不能用来给聚合速度背书**（tg p50 37.4 是单流值）。
- **专家流仍在付 host 税**：hit_rate 0.814→0.861（爬升中，与"复活后回填 15-20 s"的旧账同形），
  swaps 每步 ~15 次，`decode_link_gb_s` 仅 14/26（C2C 占用 20-33%，远未顶）。
  所以每行每步那 30-90 GB 是**可以从命中率与驻留里拿回来的**，不是链路饱和。
- **一处可白捡的 5 s**：`05:41:45` 那条 61777 的 hydration 行
  `admission waited queue_ms=5998 pop_ms=5330 place_ms=667 first_pop_ms=5009 last_wait="kv-blocks" hydrated=true`
  ——`first_pop_ms=5009` 正对上我们自己设的 `--conv-disk-hydrate-gate-ms 5000`。
  另有两条纯 `last_wait="pop"` 的 4.2/5.3 s（pop 节拍）。gate 收紧到 500 ms 是一票零风险配置，
  但注意它保护的是"链被在飞 blob 切断"的正确性窗口，动它必须 paired 验 `revive_aborts` 与 mismatch。
  **撤回"零风险"（同日复核）**：`serve.rs:1665` 说明该 gate 的语义是"宁等不重算"——
  链被未链接的块切断时，把这行挡在窗外最多 5 s，让它 hydrate 完整链，
  否则它只复活半条链、**缺口回来重 prefill**。收紧 gate 把等待换成重算，不是白捡。
  这条 5998 ms 的行最终 `cached=58240 / prompt=61777`（缺 3537），说明 gate 是**起作用了**的。
  该改的是"为什么 writer 5 s 还没链接完"，不是把 5 s 调小。

### warm 行 prefill 的真实速率（本 boot 最重要的一张表）

`prefill_seconds` 对 warm 行（`cached>90%`，新 token 极少）的反常关系：

| 时刻 | prompt | new tok | `prefill_seconds` | 有效 tok/s |
| --- | --- | --- | --- | --- |
| 05:41:45 | 61777 | 3537 | 38.57 | **92** |
| 05:41:51 | 63289 | 1529 | 56.54 | **27** |
| 05:43:39 | 66160 | 372 | 22.41 | **17** |
| 05:44:26 | 67979 | 169 | 14.99 | **11** |
| 05:45:12 | 70123 | 71 | 9.32 | **7.6** |
| 05:42:23 | 65344 | 64 | 0.83 | **77** |
| 05:42:24 | 64384 | 64 | 0.76 | **84** |
| 冷行（对照） | 155617 | 155617 | 104 | **1496** |

- 同一形状的 05:41:35-46 窗里 `decode step timing` 是 **`rows=1 verify=true step_ms=30-50 ms`**
  （16 步抽样号 1440→1632 = 192 步 / 11 s）：引擎节拍本身没坏，warm 行是在**这几百个小步里**
  推进它的几百个 token。
- `pf ≈ (new tok ÷ 64) × 步时`：169 tok → 3 块 → 15 s；3537 → 56 块 → 38.6 s；
  71 → 2 块 → 9.3 s（该窗步更长）。**强烈提示每步只推进约一个 KV_BLOCK=64 token**，
  即 `lm.rs:10432` 的保底分支 `if budget == 0 && !prefilling.is_empty() { budget = KV_BLOCK }`
  ——warm 行在 batch 里被挤到最小推进份额，而每步的 30-90 GB 专家流是**按步**不是**按 token** 付的。
- 这条账一旦成立，生产头号问题就不是冷风暴、不是 admission、不是 NUMA，而是
  **"warm 行的 prefill 每步只走 64 token，却付整步的专家流"** ⇒ 每 token 成本是冷行的 16-60 倍。
- 判据实验（下一步，需要 4 卡）：单条会话 park→revive 专项夹具，在 `LEGION_DEBUG_STEP_TIMING`
  下直接读该窗每个步的 `chunk_tokens`，确认是否为 `[64]` 级；顺带读 `budget` 被谁吃掉
  （`decoding.len()*n_tok`、`micro`、还是 `unstaged_deep` 的 min）。

### 修正后的把手排序（据本 boot）

1. **降每行每步的固定专家流**（30-90 GB）：驻留/命中票（trim、reserve、profile 覆盖度）优先于任何调度票，
   因为它是 warm TTFT 的直接分子，且不改 batch 形状（无需三门禁）。

   **NUMA 落位已核，不是错配项**（2026-12-10 boot 自查，避免重复排查）：
   物理拓扑 `nvidia-smi topo -m` = GPU0/1/2 同岛 node0、GPU3/4/5 同岛 node8、跨组 SYS；
   生产 4 卡（物理 0,1,3,4）的逻辑 peer 配对为 `device0↔1 / device2↔3`，**每组都是同岛 NVLink2**，
   且启动自述 `--numa auto: GPUs on NUMA nodes 0,8: each GPU's threads and pinned host buffers
   on its own node, the rest first-touch`（`logs/legion-4-20261210-133622.log:2`）。
   代码侧对应 `residency/cuda.rs:494` 的 `alloc_node = device_numa_node(device)`，
   即 67.4 GiB 锁页专家 arena 与 KV host tier（`lm.rs:2825` 的 `tier_for`）都按各自 GPU 的节点分配。
   注意 `/sys/bus/pci/devices/*/numa_node` 在本机恒报 0（不可用作判据）。
   ⇒ **专家流的税不在节点归属，而在命中率**（本 boot 0.814→0.861 爬升中，swaps ~15/步，
   C2C 仅 14/26 GB/s）：该拿的是驻留量与 profile 覆盖度，不是再调 NUMA。
2. hydrate gate 5000 → 500（纯配置，paired 验正确性计数）。
3. S4/S5 步长臂仍排队——它打的是"冷风暴排空"，而冷风暴此刻不在生产里；优先级低于 1、2。

## W2/W3 裁决（2026-12-10 13:39-14:05，4 卡 0/1/3/4，:8091，`LEGION_DEBUG_STEP_TIMING=2`）

夹具 `eval/warmslow.sh <tag>` / `eval/warmslow.py` / 归因 `eval/wsattr.py`：一条 150K 字符深会话
冷入，随后每回合追加 ~1000 字符再答（`WS_COMPETE=1` 时另有一条无关冷深窗同窗竞争）。

- **W2（现产形状）**：每个 warm 回合恰好 **2 个 prompt 步** = `[704 或 768] + [3..56]`，
  每步 `model_gb ≈ 53-56 GB`，`prefill_seconds` 2.9-3.5 s。
  ⇒ **上一节末尾那个"budget 把 warm 行压到每步只走 64 token"的猜想否证**：warm 行拿到的是
  整块 chunk（704/768），不是 `lm.rs:10432` 的保底 64。它慢是因为**只有这两步、每步都贵**，
  不是因为被饿成许多小步。
- 成本口径自洽：warm **145 MB/token** vs 冷 **47.6 MB/token** = 3.0×，与两条路的速率
  241 vs 754 tok/s = 3.1× 精确吻合 ⇒ `prefill_model_gb / new_tokens` 是可信的单尺。
- **W3（`--prefill-even`）判负**：pf **−1~−5%**（boot 间噪声内），步结构完全不变（仍 `[704]+[29]`）。
  原因在码：`serve.rs:1423` 的 even 只改 **chunk 规划**（把"略超整数倍的长 prompt"切成等份），
  而 warm 余数步的 730 token < chunk，`even::even_take` 不触发。切点在别处，见下节。

## 步账修正：每步固定项来自"扫上下文"，不是"扫专家语料"（2 卡短窗对照）

夹具 `eval/anchor2.sh`（dev 2 卡 2/5，:8097，全新 conv-tier，请求间 20 s 空闲，逐步归因
`eval/an.py`）。同一形状只改 prompt 总长的 mod-64 余数：

| prompt tokens | 步切分 `chunk_tokens` | 每步 `model_gb` | MB/token |
| --- | --- | --- | --- |
| 15 | `[15]` | 0.0 | ≈0 |
| 64 | `[64]` | 5.3 | 83 |
| 704 | `[704]` | 98.6 | 140 |
| 768 | `[768]` | 100.4 | 131 |
| 1088 | `[1088]` | 166.4 | 153 |
| 1103 | `[1088] + [15]` | 166.4 + 0.0 | — |
| 770 | `[704] + [64] + [2]` | 98.6 + 4.6 + 18.4 | — |

- **短窗（ctx ≤ 1.1K）时每步固定项 ≈ 0**：15 token 的尾步 0.0 GB（它的专家在上一步已驻留）。
  所以 S2 那组 `82 GB/步固定 + 62 MB/token` 的两点拟合**不是普适常数**，它的"固定项"随上下文长，
  即 **QSA indexer 每步要扫已累积的 KV 才能定 top-k**。`lm.rs:11366` 那句注释在深窗成立、
  在短窗不成立。
- ⇒ **余数步的代价按上下文计价**：深窗（34K-155K）里那个 3-56 token 的尾巴要再付一次整轮索引
  扫描（W2：53-56 GB），短窗里基本免费。**要修的是深窗余数步，不是步数本身。**
- 顺带钉死一条暖路机制：同一文本的第二次请求 `prompt_tokens=768` 只有 `cached_tokens=704`
  ——恢复到的是**上一个整块边界**，最后 64 token 必重算（`saved` 只保块对齐状态，
  `--prefix-cache-states 24` 的保留数亦按块计）。所以"warm 回合天然至少两步"里，
  一个是必需的重算块，另一个才是可省的余数步。

## 二开靶点（据上两节，判据 = 深窗 warm 回合 2 步 → 1 步）

切点在 `src/engine/saved_states.rs:191 save_points` 与 `src/engine/lm/captures.rs:120 chunk_end`：

```
save_points():  points 里放一个 Kind::Anchor @ end = prompt_len / KV_BLOCK * KV_BLOCK
chunk_end():    只对 kind == SaveKind::Spaced 免切（依赖 Executor::can_capture_states）
                → Anchor 一律把 chunk 砍到该点，余数单独成步
```

- 现状：`arch.qwen35.state_captures() == true`（`src/model/qwen35/mod.rs:119`），
  `can_capture_states()` 还要求 `tp.is_none() && remote.is_none()` 且每 stage
  `saved.is_host() == rec.is_host() && saved.n_slots() > 0`（`model/core/exec/capture.rs:25`）
  ——生产 4 卡形状满足，所以 **Spaced 点已经不切步，只有 Anchor 切**。
- 刀形：把一个"**prompt 内最后一个整块 Anchor**"在 `end == prompt_len`（本步就把 prompt 跑完）
  时并入同步内捕获——即 `chunk_end` 的免切条件从 `kind == Spaced` 扩到
  `kind == Spaced || (kind == Anchor && at 是 prompt 尾块锚点 && 本步到达 prompt_len)`；
  `ask_captures`（`captures.rs:41`，其 `debug_assert_eq!(kind, Spaced)` 需一并放开）负责登记，
  并按 `lm.rs:10737` 的 `keep = kind != Spaced` 保住冷层快照语义。
- 收益计价（待 deepwarm 定量）：深窗 warm 回合省掉一个"只装余数、却付整轮索引扫描"的步，
  按 W2 的 53-56 GB/步 ⇒ 暖 prefill **−40~−50%**，直接抬 agent 链 TTFT。
- 风险与门禁：改的是 chunk 边界 ⇒ **非 bitwise**（`captures.rs` 顶部已自述"captured state 与在
  同点切出的状态不 bitwise 相同：matmul 的和依赖本步 token 数（stream-k）"），
  走 `quant_quality` + `divprobe` + `needledeep2` 三门禁；且要确认捕获到的尾块状态
  仍能被下一次同前缀请求恢复（`cached_tokens` 不应下降）。

## 深窗暖回合的逐步账（2026-12-10 14:20-14:27，dev 2 卡 2/5，:8097，全新 conv-tier）

夹具 `eval/deepwarm.sh d1` / `eval/deepwarm.py`（一条 53K token 深会话冷入 + 8 个暖回合，每回合
追加 ~458 token、答 64 token，回合间 25 s 空闲保证逐步归因不串窗），分析 `eval/an.py`：

| 回合 | prompt tokens | `chunk_tokens` | 每步 `model_gb` | 每步 `pre_exp_host_gb` | 每步 `step_ms` |
| --- | --- | --- | --- | --- | --- |
| A 冷 | 53120 | `[8192]×6 + [3968]` | 581-586 / 294 | 0.0 | ~7 s |
| T1 | 53577 (m64=9) | `[3904] [512] [9]` | 293.1 / 5.4 / **67.9** | 0 / 0 / **62.0** | — / 1.70 / 0.92 |
| T2 | 54035 (19) | `[448] [19]` | 5.4 / **73.8** | 0 / **62.0** | 2.65 / 1.40 |
| T3 | 54493 (29) | `[448] [29]` | 5.4 / **74.0** | 0 / **62.0** | 2.71 / 1.96 |
| T4 | 54951 (39) | `[448] [39]` | 5.4 / **74.0** | 0 / **62.0** | — / 0.84 |
| T7 | 56325 (5) | `[512] [5]` | 5.4 / **67.9** | 0 / **62.0** | — / — |

三条结论（都是对上一节的收窄）：

1. **暖回合的主体极便宜，尾巴极贵**：同一个回合里 448 token 的主步只花 **5.4 GB**
   （12 MB/token，专家全命中，`pre_exp_host_gb=0`），而紧跟的 **5-59 token 余数步花 67.9-74.0 GB**
   （**1.2-14 GB/token**，其中 **62.0 GB 是从 host 流专家**）。余数步的单位成本是主步的
   **100-1000 倍**，是深窗 warm TTFT 的第一号可消除项。
2. **上一节"每步固定项 ≈ 扫上下文"的读法不对**：`stage_mib` 显示主步 `[2590, 2526]`、
   余数步 `[34895, 35489]`，即余数步**每 stage 各读了 ≈34.9 GiB ≈ 整卷专家语料**，与 token 数无关。
   真正的形状是"**prompt 的最后一步重新扫一遍专家语料**"，而非"每步扫上下文"。
3. **单步暖回合也躲不掉，但量级不同**（同 boot 的另一批 8/57 token 单步请求）：
   `[8]` 一步 21.9 GB（`eh=17.0`），而**同一 prompt 重发**时 `[8]` 一步 **0.0 GB / 202 ms**。
   ⇒ 该扫描是**首次触达**（first-touch）成本，不是每步的固定税；重发完全免费。
   这排除了"引擎节拍本身要求每步扫卷"的解释，把矛盾指向**切分产生的那一步为何冷**。

- 计价（待折叠臂定档）：余数步 `step_ms` 0.84-1.96 s，占该回合 wall（5.5-6.5 s）的 **15-30%**；
  字节占 **74/79 = 94%**。若把余数并入主步，省的是"另一次 first-touch 扫卷"，
  按 3 的"重发免费"证据，省下的字节应当大部分能真的省掉。
- 4 卡形状未测（本轮只有 2 卡），差异在主步份额；折叠收益按同一机制推为**同向**。

## 口径更正三条（读后续小节前先换尺）

1. **`stage_mib` 是字节不是时间**：`lm.rs:10018` 取 `b.stages[s].prefill.total() / (1<<20)`。
   上一节把主步的 `[2590, 2526]` 读成"GPU 只算 5 ms"作废——它是**每 stage 各 2.5 GiB 的搬运量**。
2. **所有 `*_gb` 字段是该步增量**：`lm.rs:10005` 的 `b = exec.model_bytes().since(bytes_before)`，
   不是开机累计（这解释了为什么尾步的 62.0 每次一模一样）。
3. **混步字节会重复计价**：一个 step 的字节进该步内每条序列的 `prefill_model_gb`
   （源码 `lm.rs:10011-10015` 的 #46 注释自述"tail chunk's 3.5 s at 5.4 GB of prefill bytes and
   64 GB of link bytes unattributed"）。故 `eval/pfloor.py` 的"每请求 GB"是**步级上界**，
   只能用来排序，不能按请求折算。

## 折叠（fold）判负：暖回合的固定项与切分步数无关（2026-12-10 14:57-15:22，dev 2 卡 2/5，:8097）

三臂同夹具（53120 冷 + 8 暖回合，每回合 +458 token，GAP 25 s），I1/C 为对照（两遍复现一致）：

| 臂 | 形状 | 冷 prefill | 暖回合 wall | 暖回合首步 |
|---|---|---|---|---|
| C 对照（=I1，bin-bump1210 / bin-cutinstr） | 每回合 2 步 `[448]+[5-60]` | 53.7-57.0 s / 8 步 | 5.5-6.7 s | 2.52-2.79 s（5.4 GB，eh=0） |
| I2 `--prefill-keep-cache 4096` | 同 | **193.5 s / 16 步**（`kept=false free_mib=253`，每步 eh=496 GB） | 5.4-6.7 s（不变） | 2.53-2.78 s |
| R0 对齐臂（把 prompt 长度凑到 64 的整数倍） | **1 步** `cut="prompt-end" len=512` | 53.9 s | **5.5 s** | **2.87 s**（5.36 GB，eh=0） |

- **I2 出局**：`--prefill-keep-cache` 使冷 prefill **3.4× 变差**（借出的缓存留不住整层 ⇒ 每步重流
  496 GB），暖回合尾步一分不减。生产保持 `--prefill-keep-cache 0`（现网即此值）。
- **R0 判负折叠**：对齐确实做出真正的单步回合（`step plan` 只剩 `prompt-end` 一步），
  但回合 wall 5.5 s ≈ 两步的 5.5-6.7 s，首步 2.87 s 也**没有因为少一次切分而变便宜**。
  ⇒ 上一节"余数步单位成本是主步的 100-1000 倍 ⇒ 折叠可省 15-30%"的读法作废：
  切分只值 **0.7-1.0 s/回合**（两步→一步），**不值得动 `save_points`/非对齐 store**。
  二开靶点从 fold 撤下。
- 尾步的 62-74 GB 与 `stages=[32400, 32400]`（31.6 GiB/stage）不随 token 数变（5-59 token 全同），
  量级 ≈ 整卷专家语料；但它是**首触**成本（同 prompt 重发 = 0.0 GB / 202 ms），
  与本轮谁在借缓存无关。

### short-lend 同臂判负（同 boot 对偶，15:31-15:37）

`--short-prompt-tokens 0`（关掉短提示为 staging 而借专家缓存）：全 boot 的
`expert cache lent to a long prompt` 从对照的 **8 次 → 2 次**（只剩冷提示那两次），
暖回合 wall 却**一字不变**：6.3 / 6.9 / 5.7 / 6.0 / 6.2 / 5.5 s（对照 C：5.5-6.7 s）。
⇒ 借还缓存不是暖回合那 ≈2.6 s 首步 + ≈1 s 尾步的成因；dev 与生产两处证据一致
（生产 193 个请求只有 12 次 lend，与暖回合重合 0 次）。该靶点作废。

⇒ 暖回合的首步 5.36 GB 里 `pre_exp_host_gb=0`（全部来自 device），却花 2.5-2.9 s
⇒ **1.9 GB/s 的 device 侧速率说明它在等待而非搬运**；同期尾步 62 GB / 45 GB/s 才是真在跨链搬。
两者共同指向"深窗提示的专家工作集在步内被反复重建"，而非某一次可关掉的驱逐。

## 生产真流量的账：暖回合的 6× 劣化来自 decode 让路预算，不来自字节（boot 14:04，n=193）

`eval/pfconc.py`（按请求时间窗互相重叠计并发）：

| 暖回合（新增 ≤256 token） | n | prefill 中位 | wall 中位 | queue 中位 |
|---|---|---|---|---|
| 并发 0（引擎只有它） | 21 | **1.33 s** | 9.01 s | 7.3 ms |
| 并发 1-2 | 84 | **7.71 s**（5.8×） | 21.33 s | 39.2 ms |
| 并发 3-5 | 4 | 6.34 s | 48.79 s | 27.9 ms |

- 同一新增 token 分带在"并发 <3 / ≥3"下 prefill 中位几乎同价（65-128 带：7.19 vs 7.51）
  ⇒ **决定量是"有没有别的流在解码"，不是深度、不是新增 token 数、不是排队**。
- `expert cache lent` 全 boot 只有 12 次，与暖回合的时间重合数 = **0**（`eval/lendcheck.py`）
  ⇒ short-lend 不是生产暖回合的账主（dev 夹具里才是，见下一臂）。
- 嫌疑落点：`LEGION_DECODE_WALL_SHARE=90`（生产自 2026-12-09 起）。`lm.rs:11421-11446`：
  带 prompt 的步之后允许插入**总时长 = `step_ms × share/(100-share)` = 9× 该步**的 decode-only 轮次，
  条件是 `!prefilling.is_empty() && !decoding.is_empty()`——**恰好就是"并发 ≥1"那一档**。
  源码注释自述 90 是 `.min(90)` 的上限，且该开关**非 bitwise**（"fewer shared step sums per round"）。
  ⇒ 1.33 s 的真实提示工作被摊成 7.7 s 的 prefill 墙钟，与实测比值一致。

### 但先看这一 boot 的总量账（`eval/prodbill.py` + `eval/inflight.py`，93.7 min / 207 请求）

| 量 | 值 |
|---|---|
| 聚合产出 | **31.37 tok/s**（177,904 token / 93.7 min） |
| 计费墙钟 / 窗口 | 7543 s / 5622 s = **1.33 条流均值**；按 10 s 桶的在飞均值 **1.71**，峰值 4 |
| 在飞分布 | 0 条 10.5%｜1 条 26.3%｜2 条 **46.8%**｜3 条 15.3%｜4 条 1.2% |
| 墙钟去哪 | prefill 2102 s = **27.9%**｜decode 5441 s = 72.1% |
| 每请求解码 | p10 9.6｜**p50 23.0**｜p90 33.9 tok/s（4 卡空载地板 ≈ 36.8） |
| queue_ms | p50 27.2｜p95 1535.2（请求间空档 14.7% 的窗口，中位 2.2 s，最长 267 s） |

三条判读（互相矛盾的地方正是下一步要钉的）：

1. **本窗口的第一约束是供给并发，不是引擎调度**：在飞均值 1.71、46.8% 的时间只有 2 条、
   还有 10.5% 完全空闲——聚合 31.4 ≈ 1.7 × 18.5。**没有第三条流进来，改调度不产生吞吐。**
2. **每条流在被挤**：p50 解码 23.0 vs 空载地板 36.8 = **−38%**。这才是二开该吃的地方
   （轮转窗/rider 族），因为它是"有并发时每条都变慢"，与供给量无关。
3. **ws90 的既有证据不是白来的**：§69.23 的阶梯是 C8/131K（8 条流同窗），聚合 78→95→154；
   §69.21 在冷 storm 下 ws45 把 rider tg 抬 5×、代价 storm 墙钟 +19.5%。
   即 share>0 买的是**rider 的采样机会**，卖的是**下一个提示的入场时间**。
   本 boot 只有 1.71 条均值在飞，卖出的代价（暖回合 6× 拉长）没有被买回任何东西
   ⇒ **share 的最优值随并发数变化**，必须按"在飞 1-2 条"这一档重定，不能沿用 C8 的结论。

阶梯（dev 2 卡，同生产二进制 bin-bump1210，share = 90 / 45 / 0）：夹具 `eval/sharewall.py`
= 冷深提示独占一遍（pf0）→ 3 轮"2 条 1400-token 长解码流在飞时插入一次暖回合"；
读数 = 探针 `prefill_seconds`/wall、填充流 tok/s、以及三者之和的**聚合速率**。
判据：聚合不降而探针 wall 显著缩短的最低 share 即定档候选。
（夹具首版缺陷已修：填充流首版提示 438 token 就自己 EOS，探针没落在"并发解码中"，
改为强制 1400 行数字序列，实测每条 ≈70 s。）
- 代价面：这些轮次不是空转，是**在解码的行的有效产出**。所以这是一个 TTFT/回合时延 ↔ 聚合 tg 的
  权衡旋钮，必须用带填充流的阶梯定值，不能凭"TTFT 高"就归零。
  阶梯（dev 2 卡，同生产二进制，share = 90/45/0，夹具 `eval/sharewall.py`：
  冷深提示独占一遍 + 3 轮"2 条 1500-token 填充流解码中插入一次暖回合"）：
  读数 = 探针 `prefill_seconds`/wall、填充流 tok/s、三者之和的聚合速率。

## S72-S74 · 让路预算的形状门（2026-12-10 16:1x-16:4x，4 卡 0/1/3/4，`bin-wallgate` head `e6bd3ba`）

### 三件位（默认全 0 ⇒ 现网行为与字节不变）

- `LEGION_DECODE_WALL_SHARE_FILE=<path>`：**每个带 prompt 的步重读 share**。原来的 `OnceLock`
  是一臂一 boot，而本机同夹具 boot 间漂移 ±15 %，比 90 与 45 之差还大 ⇒ 阶梯只有塞进
  同一个 boot 才可比（同一份 tier、同一份缓存状态、同一份语料）。纯测量 plumbing。
- `LEGION_DECODE_WALL_MIN_ROWS=<rows>`：在飞解码行数不足就不发放预算（`lm.rs:8246`）。
- `LEGION_DECODE_WALL_CAP_MS=<ms>`：绝对帽，预算 = `min(step_ms·share/(100-share), cap_ms·rows)`。
  单测 `the_wall_budget_clips_per_row_and_not_per_step`。

### 量法两次翻车（写死在夹具里，别再踩）

1. **窗口吞吐是伪证**（S72，`eval/sharesweep.py`）：把"窗内 token ÷ 窗长"当聚合，share 90
   读到 95.7 tok/s > share 0 的 78.7——而它的探针是 32.3 s vs 6.3 s。后台是无源不进的空转计数：
   谁被拖得久，谁的分子就大。
2. **让每臂自选到达量也不可证**（S73，`eval/sharework.py` 第一版）：固定后台 10 000 tok，
   探针跑到后台耗尽 —— 90 用 120.8 s 清空后台只答了 4 个暖回合，0 用 238.8 s 答了 37 个。
   两臂做的功不同，墙钟不可比。改成**固定到达量**（`SW_PROBES` 个暖回合 + 定额后台），
   报"前台 makespan"和"总 makespan"两个数。
3. S74 首臂 `rows_med=1`：后台（4×1800）比 8 个探针先跑完，探针落在"无并发"形状上
   （wall 4.68 s，正是独占价）。固定到达量必须让**最慢那臂的后台也活过全部探针**。

### 生产天然账（`eval/warmstretch.py`，同一把尺复算四个 boot）

| boot（4 卡生产） | share | 暖回合 n | 独占 s/新 tok | 拥挤(co≥1) s/新 tok | 拥挤段占机器墙钟 |
|---|---|---|---|---|---|
| 12-09 22:01 | 90 | 23 | 0.0094 | 0.0615 | 1.9 % |
| 12-10 02:02 | 90 | 52 | 0.0072 | 0.0516 | 3.4 % |
| 12-10 11:16 | 90 | 175 | 0.0072 | 0.0638 | **45.5 %** |
| 12-10 14:04 | 90 | 144 | 0.0094 | 0.0614 | **26.9 %** |

- 6-8× 的每-new-token 劣化在四个 boot、两种流量形状上重现；`co=2`、`co=3+` 更差
  （0.151 / 0.094）。发放条件 `!prefilling.is_empty() && !decoding.is_empty()` 正好就是 co≥1 那一档。
- 分母口径：拥挤暖回合的 prefill 区间互相重叠，所以"超出模型的部分"是**请求-秒**（用户等了多久），
  机器-秒只能取区间并集（14:04 boot 上界 = min(1439, 1957) s）。

### S73 阶梯（4 卡，冷深提示 53 118 tok / 35.8 s 打底，后台 4×2 500 tok）

| share | 后台清空 | 答完暖回合 | 暖回合 wall 中位 | 暖回合 pf 中位 | 在飞行中位 |
|---|---|---|---|---|---|
| 90 | 120.8 s | 4 | **28.10 s** | 25.40 | 5 |
| 45 | 174.9 s | 20 | 8.47 s | 5.65 | 5 |
| 0 | 238.8 s | **37** | 6.13 s | 3.28 | 5 |

机器在三种设置下都把后台推到了 ~40-85 tok/s，差别在**这笔时间是从提示那里拿的还是从空转里拿的**：
独占时 4 行纯解码 ≈ 120 tok/s，带提示时 share 0 只有 41.9、share 90 抬到 82.8——
它买回的是"提示在飞时的行采样率"（§69.21 rider 病的对症药），卖的是下一个提示的入场时间（6-8×）。

### 定档（已上线，boot `legion-4-20261210-164428`）

- `lane.env`：`LEGION_DECODE_WALL_MIN_ROWS=8`，`SHARE=90` 保留；换件 `bin-wallgate`
  （head `e6bd3ba`，含 `66ef111` 面板 no-store 修复与 `0c0ac5d` 步计划 instrument）。
  备份 `lane.env.bak-1796892241`，回滚 = 删这两行重启。
- 为什么是 8 而不是"归零"：本机测到的**代价**在 1-5 行（S71 两行、S73 五行），测到的**收益**
  只在 §69.21/69.23 的 8 行纯冷 storm（rider tg 5×、C8 聚合 78→95→154）。6-7 行未测。
  门设在两个证据之间的最高已知代价之上，而不是凭手感归零——生产 12-10 的在飞分布里
  ≥6 行的窗口 = 0 %，所以现网等效 share=0，storm 来了救援还在。
- 交还后核查（只读）：新 boot 的拥挤暖回合 `s/新 tok` 应从 0.052-0.064 回到 ~0.009；
  `eval/warmstretch.py` 一把尺。质量门 `eval/qualLegion.py` 同 boot 已跑（换件必跑）。

## S75 · 生产 formation 账单：轮转窗不是当前的约束（`eval/formationbill.py`，boot 14:04 / 2 54 请求）

`lm/pipe.rs:252` 的判据是 `can = prefilling.is_empty() && !self.lent && exec.can_pipe()`，
引擎自己按秒冲刷账单（`LEGION_DEBUG_STEP_TIMING>0`，生产在采）。14:04 boot 的账：

| 项 | 值 |
|---|---|
| 冲刷窗口 | 2 666 个，其中 **97.2 % 的窗口里最多 1 行在解码**，2 行 2.8 %，≥3 行 0 % |
| 计入的步 | formed **75**｜single_seq_steps 47 820｜subgroup 0 |
| 否决项 | `veto_shape` 47 589（**99.4 %**）｜`veto_prefilling` 231（0.5 %）｜`veto_lend` **0**｜`veto_cache` **0**｜`veto_geometry` **0** |
| 只看 ≥2 行的 75 个窗口 | formed 75，`veto_prefilling` 3，`veto_shape` 93（= 那一步里其实只有 1 行） |

判读（这条推翻了一个承重假设，必须记账）：

1. **"深窗 `lend` ⇒ `can` 恒假 ⇒ 其余流沦为 rider" 在生产里不成立**：lend/cache 否决为 **0**，
   prefilling 否决只占 0.5 %。而只要有 ≥2 行同步解码，窗就成了（formed 75 / 75）。
   短-lend 那臂（§上）已经指过一次"账主不在 lend"，这里是同一件事的正面计数。
2. **聚合上不去的第一约束是供给，不是调度**：97.2 % 的窗口只有 1 行可组，`veto_shape` 就是
   "此刻没有第二行"。§S70 的在飞均值 1.71、46.8 % 时间在 2 条与此一致。
   ⇒ 二开的 `can`/`micro_for` 族要等**并发形状真的到 4-6 行**才有意义；现在动它，
   改的是一个生产里不发生的分支。
3. 那么 §59/§69 的"others≥6 时 tg 塌到 0.3-4.1"从哪来？它是在**合成深窗夹具**里量的
   （6-13 条同刻深行，`max_decoding` 远大于生产），机制应是"多行同窗的每行边际成本"
   （Volta QSA 多行打分 + 深行 gather），不是窗否决。
   ⇒ 待量的一票：**4 卡聚合 tg 随同窗行数的曲线（1..6 行，无 prompt 在飞）**——
   这条曲线才决定"满窗几路并发"的甜点位，也是 S73/S74 里 5 行只有 41.9 tok/s 的解释。
4. 本 boot（16:44 起，带门新件）同样全 `veto_shape`、1 行 100 % ——车道此刻没有并发，
   面板与账本都读不到多行形状。需要一次纯净 bench 才能出 3 的那条曲线（要提前报备）。

## S76 · 聚合 tg 随同窗行数的曲线（`eval/rowcurve.py`，生产 boot 16:44 / 定档配置）

形状 = 生产真正会遇到的形状：6 条**深会话**（46 K prompt，前缀已入 conv-tier），每行再解码
2 000 token；行数取引擎读数（`rows_eng_med` = 1.0 / 2.0 / 4 / 6，不是假定值），速率 = 该阶段
引擎 generated token ÷ 阶段墙钟。语料先冷建（每条 ≈33 s），阶段内不再付冷算。
boot 内 `decode wall rounds` 行数 = **0** ⇒ 四点全在"让路预算不发放"的形状上（见下面第 4 条）。

| 同窗行 | 聚合 tok/s | 每行 tok/s | 每行 vs 单行 | 阶段墙钟 s | 引擎单行 tg | `decode_mem_roofline_pct` | `decode_link_gb_s` | pf 中位 s |
|---|---|---|---|---|---|---|---|---|
| 1 | **52.6** | 52.6 | 1.00× | 38.0 | 57.6 | 26.2 % | 7.13 | 2.91 |
| 2 | 68.9 | 34.5 | 0.66× | 58.0 | 39.7 | 33.9 % | 7.9 | 2.90 |
| 4 | 86.9 | 21.7 | 0.41× | 92.1 | 23.8-24.8 | **76.9 %** | 13.3 | 3.75 |
| 6 | **111.0** | 18.5 | 0.35× | 108.1 | 19.7-21.8 | 74.6-75.2 % | 18.3 | 4.08 |

**判读**

1. **聚合到 6 行仍未见拐点**：边际 +16.3（第 2 行）、+9.0（3-4 行）、+12.1（5-6 行）tok/s/行——
   "再加一行"始终买到正收益，只是每行只值单行价的 17-23 %。所以 4 卡的并发上限**不由聚合极值决定**，
   而由每行的时延预算（agent 链对单步等待敏感）与**供给**决定；S75 的结论在此继续成立。
2. **§54 "每加一行 ≈1.5× 边际成本"在这里拿到了机制位置**：2→4 行 `decode_mem_roofline_pct` 从
   33.9 % 跳到 **76.9 %**，4→6 行它不再上升（74.6-75.2 %）而 `decode_link_gb_s` 仍从 13.3 抬到 18.3
   ——权重流式通道在 ≥4 行进入饱和带，此后每行分的是同一条管子。多行成本的来源是 top-k 专家并集
   与 KV gather 字节的并集撞带宽，不是"批了但批得慢"。
3. **与生产账自洽**：§S70 每请求解码 p50 = 23.0 tok/s，正落在本曲线的 4 行档（21.7-24.8）；
   生产聚合 31.4 = 1.71 条均值在飞 × 该行数的每行速率。塌方不需要用调度器解释。
4. **口径告警（下一步分臂）**：本 boot 已带 `LEGION_DECODE_WALL_MIN_ROWS=8`，故 1/2/4/6 四点都在门之下
   （纯形状曲线）。8/12 两点会跨过门，直接测会得到"形状 × 预算"的混合量。`min_rows` 是 `OnceLock`
   （每 boot 一次）、`share` 每步从文件重读（`lm.rs:11464`）⇒ `tools/ac922/rowcurve.sh` 在同一 boot 内
   先 share=0 扫 1..12，再 share=90 复测 ≥8 行，两份读数以同一缓存语料、同一 tier 状态配对。
   工装在 loopback + 独立 conv-tier 上起，端口 8095，绝不在 8090 起。
5. 客户端 `tps`（completion ÷ 含 prefill/ramp 的墙钟）≠ 引擎 `decode_tok_s`：表里两列分开给，
   聚合一律用引擎 token 数。单样本点，C≥4 档本机方差 ≈8-9 %，不据此定档。

## S77 · 行数曲线的后半段 + 让路预算的两臂（`eval/rowcurve.sh rcb`，bench 车道 8095 / 独立 conv-tier）

同一 boot 内两臂，同一 6 条 46 K 深会话（每行再解 2 000 tok），行数取引擎读数：
臂一 share=0（门不发放 = 纯形状），臂二 share=90 且 `min_rows=8`（门按定档触发）。

### 臂一 · 纯形状（4 卡，0/1/3/4）

| 同窗行 | 聚合 tok/s | 每行 tok/s | 边际 tok/s/行 | 聚合效率 | `mem_roofline` | `decode_link_gb_s` | pf 中位 s |
|---|---|---|---|---|---|---|---|
| 1 | 45.4 | 45.4 | — | 1.00× | 22.6 % | 6.8 | 2.68 |
| 2 | 60.6 | 30.3 | +15.1 | 0.67× | 32.2 % | 10.6 | 2.60 |
| 4 | 83.3 | 20.8 | +11.4 | 0.46× | 73.3-73.6 % | 17.0 | 4.36 |
| 6 | 109.0 | 18.2 | +12.9 | 0.40× | 72.4-75.0 % | 20.5-26.9 | 4.95 |
| 8 | 128.9 | 16.1 | +10.0 | 0.36× | 65.6-73.6 % | 26.8-31.8 | 5.11 |
| 12 | **149.9** | 12.5 | +5.2 | 0.27× | 41.8-72.9 % | 22.7-30.4 | 5.06 |

### 臂二 · share=90（门在 8 行以上发放）

| 同窗行 | 聚合 tok/s | vs 臂一 | 每行 tok/s | 阶段墙钟 | 引擎行数中位 | pf 中位 |
|---|---|---|---|---|---|---|
| 8 | 56.3 | **−56 %** | 7.0 | 284.2 | **3** | **32.29 s** |
| 12 | 41.9 | **−72 %** | 3.5 | 572.4 | 9 | 5.47 s（单条最高 445 s） |

发放实锤（引擎日志仅 2 行）：`decode wall rounds step_ms=8249 budget_ms=74241 rounds=267 rows=8 share=90 min_rows=8 cap_ms=0`。

**判读**

1. **聚合到 12 行仍单调**：边际 +15.1 / +11.4 / +12.9 / +10.0 / +5.2 tok/s/行——第一次腰斩在
   9-12 行档（+10.0 → +5.2）。所以"满窗几路"的上限**不由聚合极值决定**（加行一直有正收益），
   而由每行时延决定：12 行时每行 12.5 tok/s = 单行价的 27 %。甜点位随 SLA 移动，不随聚合曲线移动。
2. **成本是字节，不是窗**：`decode_link_gb_s` 从 6.8 一路抬到 31.8 GB/s（4.7×）而 `mem_roofline`
   在 ≥4 行钉在 65-75 % 带——加行的边际是 top-k 专家并集 + KV gather 的字节并集撞流式通道。
   §54 的"每加一行 ≈1.5×"与 §69 的"others≥6 塌到 0.3-4.1"在同一条曲线上各占一段：
   本夹具（每行自带提示回合）塌到 12.5，不是塌到 0.3——0.3-4.1 的合成档另有成因，仍未结案。
3. **让路预算在本机每一个"带提示"的形状上都是负资产**：2 行（S71 探针 8.2→34.5 s）、
   5 行（S73 暖回合 6-8×）、8/12 行（本臂聚合 −56 %/−72 %）。崩法有机制：预算是**步墙的乘数**，
   而在多行同时入场的形状上，携带 N 个提示的那一步本身已经 8.2 s ⇒ 一步买 74 s 轮次，
   轮次喂给的是窗里那几行，排队的是被饿住的提示（pf 5.1→32.3 s，单条 445 s）。
   崩溃签名 = `mem_roofline` 反而**跌到 14-18 %**（机器在轮次里空转，不在带宽上）。
   ⇒ 生产 `LEGION_DECODE_WALL_SHARE` 归 0；§69.21/69.23 的"storm 救援"在新量尺下从未复现，
   救援要回来只能带着 `LEGION_DECODE_WALL_CAP_MS`（预算 = min(乘数, cap×行)）重测，见挂账。
4. **boot 间漂移的分布有结构**：单行点 52.6（生产 boot）→ 45.4（bench boot）= −14 %，
   而 6 行点 111.0 → 109.0 = −2 %。低行数是计算/时延主导（漂移大），高行数是带宽主导（漂移小）
   ⇒ 跨 boot 比高档可用，比低档必须同 boot。

### 挂账（S77 之后，按性价比）

1. **满窗档的行数曲线**（249 K 行，1/2/3/4 行，同夹具同尺）——46 K 档的外推不能替它：
   每行字节随窗长线性，饱和带应更早到。已跑，见 S78。
2. **带帽救援臂**：`share=90` + `LEGION_DECODE_WALL_CAP_MS=100|250`，8 行档配对复测。
   判据 = 聚合回到臂一的 ≥90 %（≥116 tok/s）且 pf 中位 ≤8 s；否则救援这条机制在生产永久归 0。
3. **尺寸感知请求池**（用户提案，S75/S77 之后才有意义）：现有 `--resident-window-budget`
   按"每条 `prompt+max_tokens` 全额"记一个静态窗口和（`lm.rs:8011`，本机 1 310 720 tok），
   46 K 深行 12 条也只占 564 K，**从未触顶**——所以它现在既不限流也不塑形。
   提案的机制需要的是"真实占用"（VRAM 块 / host-tier 字节）而不是名义窗口和，外加
   小请求优先 + 大请求防饿死（`--resident-window-starve` 已有兜底位）。
4. §69.21/69.23 的 C8 冷 storm 救援在新量尺下未复现 ⇒ 那两节的数字要重标或标注适用条件。

## S78 · 满窗档（249 K）的行数曲线 + 生产重定档（`eval/rowcurve.sh rcw`，4 卡 / 8095 / 独立 conv-tier）

夹具同 S77，只把窗长换成生产满窗：4 条会话各 **249 118 prompt tok**（`RC_CHARS=800000` ÷ 3.262），
每行再解 2 000 tok，`min_rows=99` 故意把门焊死 ⇒ 纯形状。冷建实测：249 K **冷 prefill = 162 / 228 / 230 / 231 s**
（≈1.1-1.5 K tok/s，计算受限段，与 §层3 立项方案里 170-237 s 的口径一致）。

| 同窗行 | 聚合 tok/s | 每行 tok/s | 阶段墙钟 s | 引擎行数中位 | `mem_roofline` | `decode_link_gb_s` | pf 中位 s |
|---|---|---|---|---|---|---|---|
| 1 | 47.6 | 47.6 | 42.0 | 1 | 23.2 % | 7.0 | 0.4 |
| 2 | 58.8 | 29.4 | 68.0 | 2 | 32.4 % | 8.4 | 0.5 |
| 3 | 68.1 | 22.7 | 88.1 | 3 | 38.7 % | 10.0 | 0.6 |
| 4 | **81.6** | 20.4 | 98.1 | 4 | **70.9-71.1 %** | 13.0 | 0.5 |

同 boot 内这条曲线被跑了两遍（见下面第 5 条的事故说明）：冷建遍的行内 tg = 49.2 / 31.1-37.3 /
23.4-28.6 / 19.9-21.6，暖遍 = 52.8 / 31.1-31.6 / 23.4-26.0 / 21.2-21.7，两遍同档相差 ≤5 %。

**判读**

1. **窗长不买 decode 代价，行数才买**：满窗 4 行聚合 81.6 对比 46 K 档 4 行 83.3（S77 臂一）——
   差 2 %。也就是说把窗从 46 K 拉到 249 K，同样的行数几乎同样的聚合：每步的字节并集由
   top-k 专家集主导，KV 侧已在 host tier 流式，窗长的边际只是 gather 页数。
   ⇒ 4 卡的"深"不是速率税，"多行"才是。
2. **窗长的真实代价在入场**：249 K 冷 prefill 单条 162-231 s。§S70 的"93 % 墙钟在 prefill"
   不是被 decode 挤出来的，是满窗入场本身就这么贵。任何"提高聚合"的手段若以提高冷入条数为代价，
   净效果为负——这是尺寸感知请求池（挂账 3）必须计入的价格。
3. **`--resident-window-budget 1310720` 在满窗档第一次成为有效约束**：
   5 行 = 1.25 M < 1.31 M ≤ 6 行 = 1.50 M ⇒ 引擎现在最多同时收 **5 条满窗行**，第 6 条排队（starve 600 s 兜底）。
   46 K 档它从不触发（12 行才 564 K），这解释了为什么 S70 观察到的 queue 只出现在深会话入场时。
4. **甜点位（4 卡、share=0）**：满窗 **C1 = 47.6 tok/s**，**C4 = 81.6（每行 20.4）**。
   若产品口径要求每行 ≥20 tok/s，则 4 卡满窗的并发上限 = **4 行**；若只看聚合，加行仍有正收益
   （46 K 档到 12 行仍 +5.2/行），但每行会掉到 12-18 tok/s。
5. **纪律新增（本次踩到，写死）**：**不许覆盖正在运行的 shell 脚本**。本次在 rcw 运行中
   `cp tools/ac922/rowcurve.sh eval/`，bash 按字节偏移续读被替换的文件，导致脚本重跑一遍并把
   第二遍标成 `PASS1`（首轮标签 `GATE0` 已不在文件里）。数据仍可用只因为两遍都落进了引擎日志——
   采信前必须先核对日志。以后一律 `cp x.tmp && mv x.tmp target`（mv 换 inode，运行中的 fd 不受影响）。
   顺带一条外观问题：运行件自报 `git=0c0ac5d`，而形状门代码在 `e6bd3ba`——门确在件内
   （rcb boot 打出过 `min_rows=8` 的发放行），版本戳是构建期取旧值，记为外观债。

### 生产重定档（已上线，boot `legion-4-20261210-190432`）

`lane.env`：`LEGION_DECODE_WALL_SHARE` **90 → 0**（备份 `lane.env.bak-restore-*`，回滚 = 改回 90 重启）。
依据 = S71（2 行 探针 8.2→34.5 s）、S73（5 行 暖回合 6-8×）、S77（8 行聚合 −56 %、12 行 −72 %，
且发放后 `mem_roofline` 反跌到 14-18 %、单条 pf 445 s）。`MIN_ROWS=8` 保留但已无效（无预算可发放）。
交还核查：19:05 冒烟 60 tok 入 / 36 tok 出 = **42.5-43.7 tok/s**、queue 0.76 s、MTP 接受率 1.0、
`expert fused: a scaled (NVFP4) stack`、`/monitoring` 200 且 boot 块已跟到 190432（面板 `read_boot`
只在启动跑一次的旧 bug 已修：`follow_log` 随日志切换重读）。
