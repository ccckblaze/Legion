# SSD 冷层五条机制向 DRAM 线的迁移：逐条核实（2026-12-10 22:4x CST）

**背景**：`refs/MFlashKV` 的立项评估（判负结论见
`docs/ac922-mflashkv-coldtier.md`）之后，提出把它的五条机制搬到 DRAM/VRAM 边界，
目标是"SSD 作 DRAM 的补充池 + DRAM 侧异步化"。本文只做一件事：**逐条对着本仓源码核实**
哪些已经存在、哪些已被实测证伪、哪些真的是新活，避免把已有机制当新票再排一次。

## 结论速览

| # | 机制 | 判定 | 锚点 |
|---|---|---|---|
| 1 | 带预算的逐步预取（专家回填 / KV 回 VRAM） | **已实现**，是调参票不是编码票 | `experts.rs:2551`、`docs/debug-env.md:95-96` |
| 2 | 跨窗 KV 预取（预测下一窗页集） | **预测式判负**；存活形态=同窗批量下发，前置未审 | `docs/ac922-mflashkv-coldtier.md` §4 |
| 3 | 事件驱动唤醒（复活不等 tick） | **已结案，且病因不是 tick** | `docs/ac922-revive-queue-1s.md` §2 |
| 4 | 传输前压缩（codec 边界外移） | 维持挂账（吃质量债） | tier-TQ 方案 |
| 5 | 额度记账 / LRU / admission ledger | **已有**，介质无关 | `conv_tier.rs:1487` |

## 1 · 每步预算：已经有了，默认就开着

- `LEGION_DEBUG_RAM_FILL_LAYERS=<n>`（`src/residency/experts.rs:2579` 读，默认常量 `RAM_FILL_LAYERS = 8` 在 `:6117`）：
  每次 after-step 只搬运至多 n 个被回填层的 RAM 填充计划；`0` = 一次全部（round 27 之前的行为）。
- `LEGION_DEBUG_RAM_FILL_SYNC=1`：改由 after-step 自己拷（受上面的 n 约束），而不是由线程在自己的
  copy stream 上排队与步并行（`docs/debug-env.md:96`）。
- **两条都写着"Output does not change"** ⇒ 位级安全，是本表里唯一今晚就能扫的票。
- 也就是说：SSD 线"`--conv-disk-hydrate-budget` 同款每步恒定预算"的思路，在专家回填这条路上
  **早已按层计数落地**；缺的不是机制，是**定值**——`fill_per_step` 的 8 是作者默认，
  没人拿"回填期 hit_rate 爬升曲线 + rider 时长"这把尺量过。
- 待办（dev 2 卡，配对）：`{0,4,8,16,32} × SYNC{0,1}`，读数 = 复活后 hit_rate 曲线下面积、
  回填期 tg 谷值、`expert cache refilled` 的 `fill_ms/fill_left`（`experts.rs:5141-5157`，DEBUG 级）。
- **KV 回 VRAM 一侧确实没有等价预算位**：`--kv-slot-stage-rows`（默认 64，`lm.rs:2721`）
  只对 **≥64 查询行**的步做 stage，decode 步（1 行，MTP 时 k+1 行）走"就地读 + gather"，
  所以 host-mirror KV 没有"每步 MiB"口径。这一半是新活，但它属于下面的 #2，不是独立票。

## 2 · 跨窗预取：预测被我们自己的数据判负

SSD 线之所以要做深预取流水，是因为盘是 ms 级；提案里"agent 流量的下一窗页集高度可预测"
这一句，本机已经量过，答案是**不够可预测**：

| 粒度 | 相邻步重合率 lag-1 | 中位 | lag-8 |
|---|--:|--:|--:|
| pool（4 token）合并 12 层 | **67.0-68.0 %** | 75-78 % | 59-64 % |
| block（64 token，与 `KV_BLOCK` 同粒度） | **69.71 %** | 71.60 % | 58.67 % |

⇒ 按预测下发 = 每窗多搬 30-45 % 的字节，**且真正的 stall 留在那 30 % 未命中上**：
预取命中率和收益不是线性关系，错取的部分只是把 C2C 变成无用功。
（roof 占用 20-33 % 说明带宽有余量能吃下过-fetch，但"吃得下"≠"藏得住延迟"。）

**存活形态 = 同窗批量下发**：不预测，用本窗已经定型的 top-k 集合，把 (layer, pool) 缺失块
一次性排进 staging ring，与同窗的 dense/recurrent 计算重叠——这是 MFlashKV 真正赚到的那部分
（"选择时序前移 + 两阶段批量 I/O"），且**零预测误差**。

**这条前置今天已审结（2026-12-10 23:0x，源码）**：**窗头拿不到任何一层的选择**。

- `Model::qsa_prepare(pass, il, h)`（`src/model/qwen4.rs:2342`）把 indexer 的 query 算成
  `indexer.q_proj × h`，而 `h` 就是**第 `il` 层自己的输入隐状态**（`qsa_raw_keys:2360` 同理用 `h`）；
  打分 `scores_exact`/`top_k` 紧跟其后（`qwen4.rs:2508-2510/2569`），选择集合因此是
  **第 0..L−1 层跑完之后的量**。step 是一条被 stage graph 整段捕获的串行链，
  不存在"先把 12 层的选择问一遍再开算"的入口。
- 于是"窗头定型 + 同窗批量下发"只剩两种合法形态：
  1. **层内批量**：第 L 层 `top_k` 一返回，就把该层选中池的 host 缺失块一次性排进
     staging/gather，与本层剩余算子重叠——省的是"每次往返内的 tile 串行"，
     不是"12 次往返"。这正是现有核内页预取（`paged.rs:257` `verify_prefetch`、
     `:271` `d512_prefetch`，仅宽网格 prefill 路径）与 prefill 的 piece 机制
     （`src/cuda/paged_attn/dispatch.cu:69-103`）已经在做的事；**decode 侧确实没有对应物**
     （`src/model/core.rs:3490` 的 `scratch` 只在 `kv_stage_blocks > 0 && g.n_tok > 1` 时给，
     `--kv-slot-stage-rows` 默认 64 行以上才 stage，`:2721`）。
  2. **预测式跨窗**：已被 §2 的重合率实测判负（block 粒度 69.7%），不再复议。
- 定价工具到位（各管一半，别混）：**专家**侧 = 本轮新加的解码带字节台账
  （`docs/ac922-loop-line-audit.md` 6，每 1000 个解码 token 从 VRAM / 链路各读多少 MiB，
  INFO 级、常开）；**KV** 侧 = 既有 `decode step timing` 的 `kv_gb / kv_host_gb`
  （要 `LEGION_DEBUG_STEP_TIMING=1`，生产默认没有）。loop 臂曾量的"专家 host 读只占解码窗
  字节 0.9%"就是后者给的，若新尺在现产也落在个位数百分点，形态 1 的上限就在那儿，不必写内核。

（下文保留原始提问，作为判据的历史。）

但它有一个**未审的前置**：本机的 12 个稀疏层是否能在窗头就拿到全部选择？
`--qsa-attn-chain` 的记录按调用分层（每步 12 次调用、层间集合明显不同 ⇒ 合并 11.3-11.6 MiB/步
vs 分层 23.7 MiB/步），若第 L 层的选择依赖第 L-1 层的隐状态，窗头就没有全部答案，
批量下发只能做到"层内批量"，收益从"隐藏 12 次往返"缩为"隐藏每次往返内的 tile 串行"。
**下一步先审这条数据依赖（只读，半天），再决定要不要写内核。**

## 3 · 事件驱动唤醒：这一条已经结案，且病因不是定时器

提案写"DRAM 线复活还挂在 1.01 s 轮询定时器上"。`docs/ac922-revive-queue-1s.md` §2 已把这条推翻：
初版猜的写线程 `recv_timeout(1000ms)`（`conv_tier.rs:1030`）不在复活路径上；
真因是**状态 sidecar 的单线程纯标量 SHA-256**（118,038,536 B ÷ ~124 MB/s ≈ 0.95 s），
串行挡在 `produce()` 第一行。修法 **F1（滚动 16 字表 + 字面下标展开，`conv_tier.rs:2288-2293`）
与 F3（`std::thread::scope` 把状态件读+哈希丢到旁路线，`:1878`/`:2070`）均已入库**；
未实施的 F2（同 boot 自有写免哈希）需要用户拍板，因为它弱化完整性门。
⇒ 这条不用再做，但 **S79 之后的件里是否仍保持 queue p50 <100 ms 要在现产复核一次**（只读日志）。

## 4 / 5 · 压缩与记账：维持原判

- tier-TQ（V-only / K+V）= 质量债票，按既有方案挂账，不属于本轮。
- 额度记账已有：conv-tier 超限淘汰 = `conv_tier.rs:1487` `trim()` 纯 LRU（`last_used_ms`，现网 TTL=0），
  含 state 项的记账补丁已在生产件里（`ba740998` 是 `912a96b7` 的祖先）。

## "SSD 作 DRAM 补充池，让超长上下文不再 OOM"——当前限制项在哪

现网 4 卡的内存计划（`legion-4-20261210-223609` 同形状 boot 的自述）：

- VRAM：每卡 `kv_vram_mib≈1.7-2.3 GiB` + `expert_cache_mib≈6.2-7.8 GiB`，`kv_lent_mib=0`；
- host tier：`host_tokens=1,179,648`（≈23.3 GiB/节点分布 `nodes=[0,0,8,8]`），`kv_spill_tokens=0`；
- 盘：`--conv-disk 512 GiB`（现占用 ~71 GiB），TTL=0，LRU 淘汰；
- 真正卡住"更多满窗流同时驻留"的是 **`--resident-window-budget`（1,310,720 tok）与 host-tier 预算**，
  不是盘，也不是 RAM 总量（available ~330 GiB）。

⇒ 所以"再也不 OOM"的正确抓手是**准入预算的分层**（名义窗口和 vs 真实占用，见
`docs/ac922-agent-storm-floor.md` S77 挂账第 3 条：尺寸感知请求池），盘那一层已经够宽。
把 SSD 机制当成容量票来谈是对的（它已经给了 512 GiB），当成延迟票来谈则被 #2 的实测挡住。

## 不照搬的一条（与提案一致）

盘线独立异步任务队列（`--conv-disk-hydrate-tasks`）是 ms 级延迟 + I/O 并行的产物；
DRAM 读是 µs 级，另起线程池只会添调度抖动。本仓现状即如此：回填在 copy stream 上并行
（`LEGION_DEBUG_RAM_FILL_SYNC=0` 的一侧），而不是每请求一条任务线。
