# AC922：每次 conv-tier 复活多付 1.01 秒（立案，2026-12-01）

**一句话**：任何从冷层复活（hydrate）的请求，在引擎队列里等的时间不是 I/O 时间，
而是一个 **1 秒定时器**：`queue_ms` 的 p10/p50/p90 = **1008.7 / 1013.2 / 1019.9 ms**（n=174），
同期"无 hydrate"的请求 p50 只有 **34.6 ms**（n=45）。本 boot 复活 202 次 ⇒ 约 **204 秒**
纯粹花在等这个 tick 上。

## 1. 证据（boot `legion-4-20261201-103529`，4 卡生产，只读日志）

分组口径：请求的准入时刻 = `done_ts − seconds − queue_ms`，若该时刻 ±2 s 内有
`conv tier: hydrated …` 行即归 hydrate 组。

| 组 | n | queue_ms p10 | p50 | p90 | 中位 prompt |
|---|---|---|---|---|---|
| hydrate 在准入处 | 174 | **1,008.7** | **1,013.2** | **1,019.9** | 79 |
| 无 hydrate | 45 | 1.5 | 34.6 | 13,918.9 | 138,709 |

- hydrate 组里 `queue_ms` 落在 0.9-1.1 s 的 162 条，**中位 prompt 只有 76 token**，
  hydrate 的块数常常是 `blocks=1 tokens=64` ⇒ 与数据量无关，**排除"盘慢/带宽不够"**。
- 对照组（dev 空车道、无冷层命中）：58-token 请求 `queue_ms = 0.54-0.68 ms`。
- 无 hydrate 组的 13.9 s 长尾是另一件事（`--resident-window-budget` 准入排队，#418），
  与本票无关，别混。

工具：`eval/logband.py`（分带）、`eval/deepprobe.py`（同窗流数与 tg 同框）；
分组统计的一次性脚本在本文 §4，落地时要收进 `eval/`。

## 2. 嫌疑点（按可能性序）

1. **冷层写线程的 1 s tick**：`src/engine/lm/conv_tier.rs:1030`
   `rx.recv_timeout(Duration::from_millis(1000))`，而它在**循环顶部**才取走
   `extra_dirty`（`:1026`）；引擎侧在 `:825` / `:838` 只是把 shard 塞进 `extra_dirty`
   就返回。⇒ 若一次复活需要"刚被 dump 的那个 shard 的索引项"，它就得等写线程下一次醒来，
   期望值正好是 tick 的一半到一整秒，且**与字节数无关**——与 §1 的分布形状完全一致。
2. 次选：`HydrateTask` 的 `room` 条件变量（`:1773`）与 `take()`（"never blocks"）
   不构成 1 s 常数，形状不符，除非生产端根本没被唤醒。
3. 排除：NVMe APST 唤醒。`keep_awake.rs` 自述退出低功耗约 **2 ms**，且该机制只覆盖
   n-gram LUT 设备；1013 ms 不是它。

## 3. 修法（三条都小，选一条先试）

- **A（最小）**：`extra_dirty` 插入时 `notify`/投一个哨兵唤醒写线程，取消"等 tick"。
  语义不变（刷盘时机仍由 `last_flush` 的 2 s / 5 s 门决定），只改**可见性**。
- **B**：写线程的 timeout 在 `extra_dirty` 非空时取 10 ms，空时保持 1 s（改动同样只在 `:1030` 附近）。
- **C**：复活路径直接读索引，不等写线程登记（改动面最大，先不排）。

**数值口径**：A/B 只改 I/O 调度与索引可见性，不改任何张量 ⇒ 预期 bitwise 中性；
仍按既有纪律走 `det×3` + `acc` 哨兵 + `gate.sh`，并加一条**新的验收指标**：
`queue_ms` 的 hydrate 组 p50 从 ~1,013 ms 掉到 <100 ms，且 `CT-VERIFY` 的
`refusals=0 / stranded` 不升。

## 4. 复现与量尺（不需要新工具）

```bash
# 生产/dev 任一 boot：
python3 eval/logband.py logs/legion-4-<stamp>.log
python3 eval/deepprobe.py logs/legion-4-<stamp>.log
# 分组统计（本文 §1 的表，落地时收进 eval/revive-queue.py）：
#   准入时刻 = done_ts - seconds - queue_ms；±2s 内有 "conv tier: hydrated" 即 hydrate 组
```

dev 单臂（不占生产）：`lane.sh 2 restart` 后连发两条**同一条 ≥40K 会话**的追问
（第一条建层、第二条复活），第二条的 `queue_ms` 应落在 ~1,010 ms；
打上 A/B 补丁后同夹具应 <100 ms。这一步就是判生判死的唯一标准。

## 5. 收益的量级

- 每一次复活 −1 s：本 boot 202 次 ⇒ 约 204 s 的机器时间；
- 对 agent 循环（每轮都从冷层续会话）= **每轮少 1 秒 TTFT**，这是用户直接感知的；
- 不动 tg、不动精度、不动并发定档 ⇒ 与"质量换速度"红线无关。
