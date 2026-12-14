# AC922：每次 conv-tier 复活多付 1.01 秒（已定案，2026-12-01）

**一句话**：这笔税不是定时器，也不是盘。是一个**单线程纯标量 SHA-256**在哈希 118 MiB 的
状态 sidecar：`118,038,536 B ÷ ~124 MB/s ≈ 0.95 s`，串行挡在 `produce()` 最前面。

## 1. 现场分布（boot `legion-4-20261201-103529`，4 卡生产，只读日志）

`eval/revive-queue.py` 的口径（准入时刻 = 日志戳 − `seconds` − `queue_ms`；hydrate 事件落在
[准入, 准入+queue] 区间内即归该组）：

| 组 | n | queue_ms p10 | p50 | p90 | max |
|---|---|---|---|---|---|
| hydrate 在排队区间内 | 205 | **1,008.8** | **1,013.8** | 7,078.7 | 30,040.4 |
| 无 hydrate | 55 | 0.7 | 7.1 | 159.7 | 889.5 |

- **税是那个紧带**，不是长尾：0.9-1.1 s 区间内 **162 / 205** 条，其**中位 prompt 只有 75 token**。
  同一组里 p90 的 7 s 长尾是另一件事——深窗请求的**准入排队**（`--resident-window-budget`，#418），
  与本票无关，别混（初版立案用"±2 s 邻域"分组时把它切在了门外，所以当时 p90 只有 1,019.9）。
- 税带内 `blocks=1 tokens=64` 与 `blocks=626 tokens=40064` 落在同一个常数上
  ⇒ **与字节数无关，排除"盘慢/带宽不够"**；而"0…1 s 均匀"才是 tick 的形状，实测在 1.01 s 上收紧
  ⇒ 也排除 tick。
- 对照：dev 空车道、无冷层命中的 58-token 请求 `queue_ms = 0.55-6.6 ms`。

现产 boot（`legion-4-20261201-122539`，换件前仍在跑）用同一把尺复算，税一分没少：

| 组 | n | p10 | p50 | p90 | max |
|---|---|---|---|---|---|
| hydrate | 57 | 1,009.0 | **1,017.2** | 1,055.8 | 1,119.1 |
| 无 hydrate | 115 | 5.1 | 17.2 | 35.1 | 5,678.1 |

0.9-1.1 s 税带内 **56 / 57**，中位 prompt 79 token ⇒ 这条线上车道每个小时都在为哈希排队；
本票的收益不是实验室数字，是直接对现网生效的（换件需一次重启，见 §8）。

## 2. 定案：税 = 状态 sidecar 的哈希，不是写线程 tick

初版立案猜的是"写线程 1 s tick"（`conv_tier.rs:1030` `recv_timeout(1000ms)`）。机制链后来不成立：

- `extra_dirty` 只有 **repair 路径**写（`:825` / `:838`），dump 走的是 `tx` 即时投递 ⇒ 复活
  不等 tick。
- 引擎自带的哈希在 `Sha256::compress`（原 `:1889` 起）：64 字 full schedule + 每轮数组下标，
  纯标量单线程。本机实测 **124 MB/s**；状态件 118,038,536 B ⇒ **0.95 s**，正是那个常数。
- 块侧走 8 线程池（`--conv-disk-verify-threads`），**只有状态 sidecar 这条路是单线程串行**，
  且排在所有块窗口之前：`read_state_verified`（`:1550`）在 `produce()` 第一行。
- 已排除：NVMe APST（PM1725b `default_ps_max_latency_us=100000`；`dd` direct 读 118 MB=0.04 s、
  `sha256sum` 同文件 0.39 s）；`--deterministic`/waves；idle `rx.recv` 块设计；`window_starve`（实设 600 s）。

## 3. 修法与取舍

| 刀口 | 做法 | 状态 |
|---|---|---|
| **F1 哈希本身** | 滚动 16 字消息表 + 按字面下标展开轮次，让表留在寄存器里 | 已实施（本节 §4） |
| **F3 sidecar 与块窗口重叠** | `produce()` 用 `std::thread::scope` 把状态件读+哈希丢到旁路线，主路照常出块；判定顺序不变（sidecar 优先于块） | 已实施 |
| **F2 同 boot 自有写免哈希** | 本 boot 写下的件跳过校验，常数 → ~0.05 s | **未实施**：它弱化的是完整性门（跨 boot 的位翻转/错命中的唯一防线），需用户拍板 |

## 4. F1 的实现纪律（本轮踩过一次，写死在这）

滚动表**必须逐位证明**，不能靠"数学上同式"上线：

- 尺度 = `parity.rs`：把改前（2671346）与改后（工作树）的 `Sha256` **原样抽出**并排跑，
  0..1200 全长度 + 4 KiB…118,038,536 B + 8 种分块步长（含链式 256 B 与整块）+
  两个已知摘要（`""`、`"abc"`）。**1219 例 0 失配**。
- 第三方真值：3 个线上真实 sidecar，`old = new = sha256sum` 逐个相等。
- 反例记录：第一版 harness 报"609 例全挂"，查下来是 **harness 自己的 bug**——`compress2`
  收尾写成 `let mut out=[0u32;8]` 再 `+=`，漏了 `h += IV`。同一条式子另两份转录（宏展开版、
  仓库版）都是对的，所以"矛盾"其实是尺坏了。**教训：尺先对真值，再谈被测件。**
- 形态选择（同一 sidecar，同一台机器，三轮取最优）：

| 形态 | MB/s | 相对 |
|---|---|---|
| 64 字表（改前） | 135 | 1.00 |
| 滚动 16 字表，`for i in 0..64` | 175 | 1.29 |
| 滚动表 + 16 分组循环 | 173 | 1.28 |
| **滚动表 + 字面下标展开（采纳）** | **224** | **1.66** |

  运行时槽位下标会把 16 个字挤到栈上；只有展开形态让 POWER9 把它留在寄存器里。
  `full digest` 口径下实测 **0.953 s → 0.529 s（1.80×）**。

## 5. 边界（诚实记账）

- 这台机器没有硬件 SHA 红利：`sha256sum` 302 MB/s、`openssl` 311 MB/s，都是软件实现；
  POWER9 的 VSX 没有 SHA-NI 等价物（矩阵辅助 MMA 是 POWER10 的，也不能拿来算 SHA）。
  224 MB/s 已在标量 SHA-256 的可用区间，剩余差距不值一提。
- 实测结果在 §7：深复活 **2182 ms → 1000 ms（−54%）**。剩余常数（~0.5 s 的 sidecar 哈希 +
  块窗口本身）只能由 F2 或更大的 verify 线程池继续压，前者待拍板，后者已被
  `--conv-disk-verify-threads` 默认 8 覆盖（深复活的块侧 1.0 s 里含盘 + 反序列化，不是纯哈希）。

## 6. 量尺

`eval/revive-queue.py <boot.log>`（本票落地时固化的工具）：按"hydrate 事件落在
[准入, 准入+queue_ms] 区间内"分组，打印两组的 queue_ms 分位数与 0.9-1.1 s 税带计数。

```bash
# 夹具：40K 冷算 -> 重启复活 -> 120 s 后同会话再复活；lane 固定 lane-rq.env
/root/runrq.sh /data/work/legion/bin-rq   rq1
/root/runrq.sh /data/work/legion/bin-ctfix ctl1
L=$(ls -t /data/work/legion/logs/legion-2-*.log | head -1)
python3 eval/revive-queue.py "$L"
bash eval/ct-verify-boot.sh 2 && bash eval/gate.sh 2 rq-boot
```

## 7. 实测（dev 2 卡车道，卡 2/5，同夹具同 tier 目录）

### 7.1 微型复活（生产税带的主力形状：`hydrated blocks=1 tokens=64`，续问 prompt 119）

| 臂 | `queue_ms` | 客户端墙钟 |
|---|---|---|
| ctl `bin-ctfix` | **1,017.68** | 1.943 s |
| rq `bin-rq`（F1+F3） | **583.30** | 1.602 s |

- ctl 侧复现了生产常数（生产 p50 = 1,013.8）⇒ 夹具形状对得上；
- 新件把这一格**移出 0.9-1.1 s 税带**（`revive-queue.py` 的 tax band 由 1/1 变 0/1），降幅 **−43%**；
- 这条路径 F3 帮不上（没有可重叠的块窗口），**收益全部来自 F1**：0.95 s 哈希 → 0.53 s，
  剩余 ~0.05 s 读盘 + 反序列化。

### 7.2 深复活（`hydrated blocks=626 tokens=40064`，118 MiB 状态件 + 626 块）

| 臂 | 样本 | 中位 | 均值 |
|---|---|---|---|
| ctl `bin-ctfix` | 2106.20 / 2113.95 / 2182.12 / 2209.63 / 2307.35 | **2182.12** | 2183.85 |
| rq `bin-rq`（F1+F3） | 964.86 / 1000.07 / 1111.00 | **1000.07** | 1025.31 |

- 两臂分布**完全不重叠**（rq 最大 1111 < ctl 最小 2106），符号检验 8/8 同侧；降幅 **−54%**。
- 与机制账吻合：ctl 侧 ≈ sidecar 0.95 s + 块窗口 1.1 s（串行）；rq 侧 ≈ max(0.53 s 哈希后, 1.0 s 块侧)
  ⇒ **和变最大值**。客户端墙钟 3.22 s → 2.25 s（−30%）。

### 7.3 三重证明（缺一不可，顺序即纪律）

1. **抽出并排跑**：改前/改后 `Sha256` 原样抽出的 harness，0..1200 全长度 + 4 KiB…118,038,536 B
   + 8 种分块步长 + 两个已知摘要 = **1219 例 0 失配**。
2. **第三方真值**：3 个线上真实 sidecar，`old = new = sha256sum` 逐个相等。
3. **仓内回归门**（新增，`conv_tier.rs` tests）：`sha256_vectors_hold_across_block_shapes`
   ——16 个跨块形/跨填充形长度的 FIPS 摘要 + 256 B 分块更新 == 一次性；
   `cargo test --release --lib conv_tier::` **11 passed**（含原有 `sha256_vectors` 与冷层完整性用例）。

### 7.4 门禁

`ct-verify-boot.sh 2` 四项 PASS（`refusals=0`、`stranded=0`、`revive_aborts=0`、`blobs_ok=1252`）；
`gate.sh 2` 全绿（det 同、acc 6/6、IMG sha 在、undecl PASS、`warn_err=0`、ARCHIVE-OK）。
落盘格式与摘要键**未变** ⇒ 无需 re-key、无需清盘。

### 7.5 附带收益（未单列量尺）

`sha256_hex` 在冷层有 13 个调用点，其中 4 个在**写路径**（`:1093`/`:1143`/`:1205`/`:1218`：
blob 键、manifest 键、state 键）。F1 同样让它们快 ~1.8×，即 dump/trim 的 host CPU 占用下降——
这与 §430 的"刷盘挤占解码窗"同题，留待生产换件后按 `/health` 的 `pending_bytes` 与窗内
`decode_mem_roofline_pct` 对照，不预支结论。

## 8. 现网复测（2026-12-03 01:20 CST，dev 2 卡 `bin-ff`，独立冷层 `/data/cache/conv-tier-ff`）

上一轮 ladder 被中断，这次把它跑完，并把尺指到**真实形状**上（`revive.py new/check`，
tag `ffdeep`，`win=40000` 字符 ⇒ prompt 10,725 tok、hydrate `blocks=167 tokens=10688`）：

| 量 | 立案值（12-01 生产） | 现值 |
|---|---|---|
| hydrate 组 `queue_ms` p50 | **1,013.8** | **587.6** |
| 0.9-1.1 s 税带命中 | 162 / 205 | **0 / 4** |
| 深复活 `queue_ms` | ~2,182（ctl 深臂） | **567.4** |
| 深复活客户端墙钟 | 3.22 s | **2.7 s**（cached 10,688/10,725 = 99.8%，`sha_match=true`） |

四个 hydrate 事件落在 **565-613 ms** 一条窄带里，`blocks` 从 1 到 167 都在同一条带上
⇒ 再次坐实机制是**定长的状态 sidecar**，不是块数、不是盘。F1+F3 已随 `e97341a7` 进生产树，
所以这笔降幅对现网即时生效，不需要另一次换件。

剩下的 ~0.5 s 只有两个去处：**F2**（同 boot 自有写免哈希，常数 → ~0.05 s，代价是放弃跨 boot
位翻转/错命中的唯一防线，待拍板），或把 sidecar 读也并入 `--conv-disk-verify-threads` 的线程池
（当前只有块侧并行）。在 F2 拍板前，本票按"已落地、税带已消"结案，不再占用队列。

**现网终验（2026-12-14 boot 145118，bin-coinit，n=32）**：tax band 0.9-1.1 s = **0/32**。
hydrate 组 queue p50=2005 ms 为深窗准入排队（--resident-window-budget 让位 prefill），
非复活定时器/哈希残留；浅请求组 p50=46 ms。本票彻底结案，余量归层 2（轮转窗）管辖。
