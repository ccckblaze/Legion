# AC922：每次复活 ~0.85 s 的账，落在 113 MiB 的定长状态件上

**一句话**：`--prefix-cache-states` 那个环只在**请求活着的时候**持有 recurrent state；请求结束、序列释放，
状态就只剩盘上那份 118,038,536 字节的 sidecar。于是**多轮 agent 的每一个后续轮次，都要重新读 + 校验 + 回灌
一次 113 MiB**，与这一轮实际新增多少 token 无关。实测这个常数在 0.85-0.93 s，而生产 det 夹具里
一条只有 68 token 的请求总共才跑 0.9 s——**税比活大**。

## 1. 现场（生产 boot `legion-4-20261201-232830`，4 卡，`bin-stept`）

把 `queue_ms` 与 hydrate 事件按请求对齐后，相关性是干净的二值：

| 请求形状 | `cached_tokens` | `queue_ms` |
|---|---|---|
| 冷入（tier 无命中） | **0** | **0.91 / 1.41 / 1.95 / 2.43 / 2.60 ms** |
| 复活（tier 命中一段） | 64 / 192 | **763 / 772 / 775 / 786 / 787 / 799 / 803 / 811 / 817 / 818 / 820 / 844 / 872 / 882 / 929 / 939 / 958 / 992 / 1041 / 1061 ms** |

`conv tier: hydrated blocks=1 tokens=64`：**1 个块、64 token 的复活**，也付 0.85 s 量级。
对照 §452 那次深复活（`blocks=626 tokens=40064`）也是同一量级 ⇒ **成本与负载字节无关**。

## 2. 排除掉的三条（都实测过，别再回头试）

- **不是 `stat()`**。`ConvTier::block()` 每次都做一次 `blob_path(...).exists()`，而 `plan()` 里的
  `chain_run` 按 `KV_BLOCK=64` 逐步走，一条 147,761 token 的 prompt 就是 **2309 次** `stat()`。
  本机实测 **9.1 µs/次（warm）/ 12.8 µs/次**，2309 次 = **0.02-0.03 s**。量级差 30 倍，不是它。
- **不是盘**。PM1725b direct 读 118 MB = 0.04 s（§452 已量）；且 0.9-1.1 s 税带内块数从 1 到 626
  都落在同一个常数上。
- **不是哈希不够快**——哈希确实是主项，但 **F1 已经把它从 0.953 s 压到 0.529 s**（1.80×，
  `docs/ac922-revive-queue-1s.md` §4），而生产件 `bin-stept` **已含 F1+F3**
  （`git merge-base --is-ancestor 67161da d026143` 成立，build 21:41 > 落地 14:46）。
  剩下的 0.85 s 就是"0.53 s 哈希 + 读/反序列化/回灌"，**不是 F1 没生效**。

## 3. 正账：sidecar 是定长的，而且是模型属性

盘上 `find /data/cache/conv-tier-prod -type f` 的体量分布只有两个值：

| 文件 | 字节 | 个数 | 含义 |
|---|---|---|---|
| `blocks/..` | 1,359,872（1.30 MiB） | **184,566** | 一个 64-token KV 块 |
| state sidecar | **118,038,536（112.6 MiB）** | 1,349 | **一个 resume point 的 recurrent state** |

⇒ 状态件 = `--prefix-cache-states` 环里的一份 slot，**大小与 prompt 长度无关**（GDN conv history +
delta-rule state + token history 都是定长 ring）。三臂日志直接对上：
`saved_states_mib` 4 slots = **453** → 113.2 MiB/slot；24 slots = **2721** → 113.4 MiB/slot。

所以每次复活的固定开销 = 读 118 MB + 软件 SHA-256 校验 118 MB + `conv_state_restore` 回灌。
**校验是完整性命门**（跨 boot 位翻转/错命中唯一的防线，见 §452 §3 的 F2 取舍），不能靠"少校验"蒙过去。

## 4. 两个修法：一个动门，一个不动门

| 刀口 | 做法 | 省多少 | 代价 | 判断 |
|---|---|---|---|---|
| **F2 同 boot 自有写免校验** | 本 boot 写下的 sidecar 跳过哈希 | ~0.53 s（哈希全部） | **弱化完整性门**：同 boot 内的页缓存/介质回读错误不再被发现 | 待用户拍板，不建议先动 |
| **C1 已校验 sidecar 的 LRU 缓存（推荐先做）** | `ConvTier` 里按 chain 缓存**校验通过后**的字节，`--conv-state-cache-mib` 定预算，默认 **0 = 现网逐字不变** | 命中即 **~0.85 s 全免**（只剩一次 113 MB memcpy ≈ 25-40 ms） | RAM。113 MiB/slot：2 GiB ≈ 18 个 resume point，本机 available 237 GiB | **不碰门，先吃这个** |

**C1 为什么正好打中 agent 形状**：一次 turn 结束、序列释放，但**盘上 sidecar 的 chain 是稳定键**。
下一轮 prompt = 上一轮 prompt + 新内容，它的 resume point 就是上一轮那个 anchor chain——
所以 C1 的命中率对"同一会话的连续轮次"接近 100%，对"N 个 agent 共享同一段深前缀"
（就是本文 §9 的分叉夹具）同样接近 100%。它补的正是 §452 那条老结论没覆盖的部分：
`--prefix-cache-states` 环救不了已结束的会话，C1 能。

**C1 不解决的问题（诚实记账）**：会话每轮**新增内容跨过下一个 8192 边界**时，resume point 前移、
chain 变、必 miss。所以 C1 的收益上限是"轮次之间没有推进整块边界的那些轮"。

## 5. 量尺与验收

```bash
# 现成夹具：6 题 × 3 遍，第 2、3 遍全是同一 chain 的复活，是最纯的 C1 命中样本
LB_API_KEY=... DETPORT=<port> python3 det3.py
cd /data/work/legion-src-tier && python3 eval/revive-queue.py <boot.log>
```

- 主判据：**hydrate 组 `queue_ms` p50 从 ~850 ms 降到 <150 ms**（off 臂必须逐字复现 850，
  证明是同一把尺）。
- 次判据：`/health` 的 `states_ok` 与 `blobs_ok` 增量比 = 命中率；`pending_bytes` 不涨。
- 质量：C1 只缓存**已校验通过**的字节，路径上没有任何数值改动 ⇒ 预期 **bitwise**（不是"非 bitwise
  走三门禁"，而是"应逐字相同，若不同即为 bug"）。仍跑 det×3 作为哨兵。
- 容量纪律：LRU 必须计入 conv-tier 的内存账，与 `--conv-disk-gib` 的 512 GiB 盘限分开口径。

## 6. 一句话给决策

§452 把复活税定成"标量 SHA-256"，并且已经把哈希做到了 1.66×；**剩下的 0.85 s 不是没修完，
而是修完之后的新地板**——地板的形状是"113 MiB 定长状态件 × 每次复活"。要再降，
要么给已校验的字节加一层 RAM（C1，不动完整性），要么免掉同 boot 的校验（F2，动完整性）。
**先做 C1。**
