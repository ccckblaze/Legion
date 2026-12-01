# AC922：每次 conv-tier 复活多付 1.01 秒（已定案，2026-12-01）

**一句话**：这笔税不是定时器，也不是盘。是一个**单线程纯标量 SHA-256**在哈希 118 MiB 的
状态 sidecar：`118,038,536 B ÷ ~124 MB/s ≈ 0.95 s`，串行挡在 `produce()` 最前面。

## 1. 现场分布（boot `legion-4-20261201-103529`，4 卡生产，只读日志）

分组口径：请求准入时刻 = `done_ts − seconds − queue_ms`，该时刻 ±2 s 内有
`conv tier: hydrated …` 行即归 hydrate 组。

| 组 | n | queue_ms p10 | p50 | p90 | 中位 prompt |
|---|---|---|---|---|---|
| hydrate 在准入处 | 174 | **1,008.7** | **1,013.2** | **1,019.9** | 79 |
| 无 hydrate | 45 | 1.5 | 34.6 | 13,918.9 | 138,709 |

- hydrate 组 p10→p90 只有 11 ms 摆幅，**与 hydrate 的块数无关**（`blocks=1` 与 `blocks=626`
  落在同一个常数上）——这是"逐字节 CPU 活"的形状，不是 I/O 的形状，也不是 tick 的形状
  （tick 应给 0…1 s 均匀分布，不该在 1.01 s 上收紧）。
- 对照：dev 空车道、无冷层命中的 58-token 请求 `queue_ms = 0.55-6.6 ms`。
- 无 hydrate 组的 13.9 s 长尾是另一件事（`--resident-window-budget` 准入排队，#418），与本票无关。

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

### 4. F1 的实现纪律（本轮踩过一次，写死在这）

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

### 5. 边界（诚实记账）

- 这台机器没有硬件 SHA 红利：`sha256sum` 302 MB/s、`openssl` 311 MB/s，都是软件实现；
  POWER9 的 VSX 没有 SHA-NI 等价物（矩阵辅助 MMA 是 POWER10 的，也不能拿来算 SHA）。
  224 MB/s 已到标量 SHA-256 的可用区间，剩余差距不值一提。
- F1+F3 把深复活从 `sidecar + blocks` 的和变成两者的最大值：**预期深复活 queue ≈ 2.1 s → 1.1-1.3 s**，
  小复活 ≈ 0.95 s → 0.53 s。剩余部分要再降只能靠 F2。

## 6. 量尺与验收

```bash
# 夹具：/root/rq2.py（40K 冷算 → 重启复活 → 120 s 后同会话再复活），lane 固定 lane-rq.env
/root/runrq.sh /data/work/legion/bin-rq rq1     # 新件
/root/runrq.sh /data/work/legion/bin-ctfix ctl1 # 基线
# 读尺：boot 日志里的 queue_ms 与 "conv tier: hydrated"
L=$(ls -t /data/work/legion/logs/legion-2-*.log | head -1)
grep -E "conv tier: hydrated|queue_ms=[0-9]{3,}" "$L"
bash /data/work/legion/eval/ct-verify-boot.sh 2   # 完整性门：refusals / stranded
bash /root/qualgate.sh 2                          # det×3 + acc 哨兵
```

验收线：深复活 queue 中位 ≤1.4 s；`ct-verify-boot` 全 PASS；`refusals=0`、`stranded` 不升；
`det×3` 同 sha（F1/F3 只动 I/O 与哈希实现，不动任何张量）。
