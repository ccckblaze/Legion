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

## 7. 落地（`locked-4c-ctfix`，2026-12-02）

**代码形状**（提交 `b08c6e2`→`9259b45`，共 4 个）：

- `ConvDiskCfg::state_cache_mib` + `--conv-state-cache-mib`，**默认 0**；0 时 `put` 是 no-op、
  `get` 直接返回 `None`，所以默认二进制与 `bin-join` 逐字同路径（bitwise 宣称的根据）。
- `StateCache`：`VecDeque<(chain, key, Arc<Vec<u8>>)>` + 字节账，LRU。三个边界钉死在单测里
  （`state_cache_is_lru_and_holds_the_budget`）：touch 即前移、重复 put 不重复计量、
  单个状态大于总预算时**保留最新而不自我清空**（小预算不是"关"的第三种写法，0 才是）。
- 命中路径 = 一次 `Arc::unwrap_or_clone`（113 MiB ≈ 25-40 ms 的 memcpy）；
  未命中走 `read_state_verified` 原路，成功后 `state_remember` 回填。
- `trim`/`repair_state` 与 `drop_chain` 联动：tier 不再能命名这条链，缓存也不能替它留着 113 MiB。
- 遥测：`/health → conv_tier.state_cache_hit/miss`。**off 臂也计 miss**（`08d0aba`）——
  否则对照臂读出来是 `hit = miss = 0`，像"这轮没有复活"而不是"缓存关着"，A/B 失去分母。
- 逐事件身份（`8b7a7dc`）：`conv tier: state cache hit chain=<12> key=<12>` /
  `state read ok|MISMATCH chain=… key=… in N ms`，debug 级，只打 hash 前缀、不打模型文本。
  没有它，日志里只有 `hydrated blocks=1 tokens=64`——同一个 `tokens=` 值下是**不同链**，
  重复率根本无法从日志审计。

**分支事实（别再重复我本轮的错误）**：C1 只在 `locked-4c-ctfix` 线上。
`/data/work/legion-src-bump` 实际 checkout 的是 **`bump280m`**（v0.1.45.8 时代那条 bump，
是 `locked-4c-ctfix` 的**祖先**），它的 `conv_tier.rs` 里 `state_cache` 出现 0 次，
也**没有** `Foreign`（当年把"128 GiB 上限跑到 264 GiB"治掉的那套随形记账）。
⇒ 任何"把 C1/⑥ 迁到 bump 线"的动作都必须带上整个 `Foreign` + stranded 家族，
不是加一个旗标。生产件 `bin-join`（head `9be9978`）**也不含 C1**，采纳即换二进制。

**夹具的一个反向发现（决定验收形状）**：dev 车道 2 卡、tier 目录全新，同一条 8240-token 会话连问四轮
（`bin-c1` + `--conv-state-cache-mib 0`，boot `legion-2-20261202-014*`）：

| 轮 | 客户端墙钟 | `prompt_tokens` | `cached_tokens` |
|---|---|---|---|
| 冷算 | **10.20 s** | 8240 | — |
| 追问 1 | 0.974 s | 8248 | 8192 |
| 追问 2 | 1.352 s | 8256 | 8192 |
| 追问 3 | 1.480 s | 8264 | 8192 |

三轮追问都从 **RAM 环**（`--prefix-cache-states 24`）拿回 8192 锚点，**一次盘上 sidecar 都没读**
（该 boot `state_cache_miss = 0`、`states_ok = 10`、`tokens_hydrated = 640` ⇒ 全部是 64-token 锚点）。
⇒ **C1 打的不是深会话**（那是环的地盘），而是 §1 表里那批 `tokens=64` 的小锚点复活：
一次 turn 结束、序列被挤出环、盘上那份 113 MiB 还在——**每次这样的复活付 0.85 s，与它复活多少
token 无关**。深会话要吃到 C1，得是"环被挤空之后"的复活（生产 24 槽被 N 条并发长会话挤爆时才会发生）。

**验收协议**（`eval/c1-ladder.py`，两臂同 lane、同 tier 目录、只差一个旗标）：

1. 每臂**先清空 tier 目录**再 boot：让"冷算 → 落盘 → 复活"的顺序在两臂里逐字一致。
2. 主判据：det 段（6 链×3 遍）第 2/3 遍的 `queue_ms`——`eval/revive-queue.py` 的 tax band
   OFF 复现 0.85-1.0 s 带、ON 第 3 遍落到 <150 ms；`state_cache_hit` 只在 ON 臂非零。
3. 位一致门：同一夹具在 OFF/ON 两臂各跑 det×3，**18 个 sha 逐字相等**才算过（C1 是"应当逐字相同"，
   不同即 bug）。夹具必须哈希 `reasoning_content` 兜底后的文本——直接取 `content` 会把
   `sha256("")` 当答案，门就是假的（`0bdff62` 修的就是这个）。
4. 生产采纳前必须量**真实命中率**：灰度开 `--conv-state-cache-mib 2048`，读一天 `/health` 的
   hit/(hit+miss)。若 <10%，C1 只是"正确但无用"，收益记 0，预算交还给 §455 的环（24→更多槽
   或 F2 免校验）——**别用一个不命中的缓存替深窗并发背书**。

## 8. 判决（dev 卡 2/5，`bin-c1` head `9259b45`，2026-12-02 02:09–02:15 CST）

两臂同 lane、同夹具、各自空 tier 目录起 boot，唯一变量 `--conv-state-cache-mib 0 | 2048`：
`legion-2-20261202-020920.log`（OFF）/ `legion-2-20261202-021221.log`（ON）。

**主判据 = `revive-queue.py` 的 hydrate 组 `queue_ms`（n=12/臂）**

| 臂 | p10 | **p50** | p90 | max |
|---|---|---|---|---|
| OFF | 58.3 | **566.6** | 576.7 | 577.2 |
| ON | 6.4 | **34.5** | 583.0 | 587.6 |

**p50 −94%**，且 §5 定的门槛是"<150 ms"。ON 的 p90 仍是 583 ms：**每一次 (chain,key) 的首验
照付**——完整性门一分没让，这正是 C1 与 F2 的分界。

**位一致门（C1 宣称 bitwise，不同即 bug）**：两臂 det 3 遍 × 6 题 = **36 个 sha 逐字相同**
`0d286ceb 41f0c881 aaecbc88 9e0c3214 b2a17476 e072e723`（后两枚与在案锚点 `…b2a17476 / e072e723`
同值；前两枚与 4 卡生产锚不同是 **2 卡流水线形状**所致，与 C1 无关，比较只在同车道内做）。

**逐题墙钟（第 3 遍 = 命中发生的那一遍）**

| 题 | OFF | ON | Δ |
|---|---|---|---|
| 1 | 1.994 | 1.456 | −0.538 |
| 2 | 2.075 | 1.532 | −0.543 |
| 3 | 2.203 | 1.659 | −0.544 |
| 4 | 1.840 | 1.302 | −0.538 |
| 5 | 1.967 | 1.438 | −0.529 |
| 6 | 1.570 | 1.573 | +0.003 |

五题各省 **0.53-0.54 s**（= 一次读盘 + 校验的全额），第 6 题（"Reply with exactly: LOCUS-9"）
它的锚点一直在环里、无盘读 ⇒ 不动。**第 2 遍两臂几乎逐题相等**（2.008 vs 1.988 等）⇒ 首验没被省掉。

**计数器**：OFF `hit=0 miss=10`，ON `hit=5 miss=5`，`states_ok=10` 两臂相同 ⇒
10 次 sidecar 读里 5 次是**同链重读**，C1 精确吃掉这 5 次。分母来自 `08d0aba` 那条改动。

**深会话仍归环（非回归，只是不归它管）**：8240-token 会话四轮两臂逐字相同
（10.2 / 1.02 / 1.66 / 0.74 s），`cached_tokens=8192→8256` 全程走 RAM 环，盘读 0 次。
C1 在深会话上的红利要等"环被 N 条并发挤空之后"才出现——**这条不能算进采纳收益**。

**结论**：C1 通过全部判据，`--conv-state-cache-mib 2048` 可上生产（18 个 resume point ≈ 2 GiB，
本机 `free` 报的 309 GiB available 含 HMM 映射、不可当 DDR 用，按 256 GiB 实配核账）。
代价 = 一次换二进制重启（`bin-join` → `bin-c1`），收益 = 短锚点复活的**每轮 −0.54 s**。
生产真实命中率仍按 §8 的灰度读 `/health` 复核，不以本夹具外推。

## 9. 生产采纳（4 卡 0/1/3/4，boot `legion-4-20261202-022819`，2026-12-02 02:28–02:33 CST）

采纳件 **`bin-c1`**：head `63103a9`、sha256 `64bd265e…`（与 `/proc/<pid>/exe` 的 sha 逐字相等，
不是"路径指向"）。它 = `bin-join`（head `9be9978`）所在的 `locked-4c-ctfix` 线 + C1 + 遥测。

| 门 | 结果 |
|---|---|
| det×3（`tools/ac922/det3.py`，同源锚点夹具） | **18 枚 sha 与在案锚点逐字相同** `e523274d cd6edae3 b8127a16 c69f819b d788cf68 e072e723` |
| `qualLegion det` | `det_same=true`、`acc 6/6` |
| `qualLegion needle`（123K） | `needle_ok=true`，span 41.8 s |
| 启动自述 | tier `171385 blocks / 1344 states / 364.8 GiB`，**0 missing / 0 foreign / 0 stranded**；WARN+ERROR **0** |
| 并发面 | `since boot: revive=35 retry=0 refused=0 http400=0 mism=0` |
| C1 命中率 | **hit=26 / miss=9 = 74.3%**，`held=1013.1 MiB`（预算 2048 的 49%） |

`lane.sh 4 status` 现在直接读这几枚数（`c1: hit=… miss=… reuse=…% held=… MiB`），
命中率归零会在例行 status 里露出来，而不是等人想起去查 `/health`。

**两条记账上的诚实**：

1. 74.3% 是**质量夹具**（同链重复三轮）打出来的，是命中率的上界形状，不是流量形状。
   真实 agent 流量的账要按 §8 的灰度继续读；**深会话的红利不在这里**（那是 §455 的 RAM 环，
   本文 §7 的夹具已证明深窗四轮零盘读）。
2. `--version` 的 banner 仍写 `f63f3aa`：`build.rs` 只在自身重跑时刷新 git 戳。身份一律以
   `bin-c1.head` / `bin-c1.stamp`（由构建脚本按源码提交写、不按树当前 HEAD 写）为准。

**回滚**：恢复最新的 `lane.env.bak-*` 并 `legion-lane.sh 4 restart` 即回到 `bin-join` 的 0 预算形状
（C1 默认 0 = 逐字现网，所以只换 env 不换件也能关）。

## 10. C1 的孪生：blob mirror（`--conv-blob-mirror-mib`，2026-12-04 落地，默认 0）

§7 的夹具判决把 C1 的地盘钉在**短锚点复活**（sidecar 税），同时留下另一半账：
**块 blob 在每次深窗 hydrate 里都被重读并重哈希**。一条 262K 会话的 window 是
~200 MiB 的 block blob，N 次复活付 N 次读+哈希——而 blob 和 sidecar 一样是内容寻址的，
`(chain, key)` 一旦在本 boot 校验通过，字节就不可能再变。同一论证、同一个池
（复用 `StateCache` 的 LRU + drop_chain），这次花在 blob 上。

**改动面**（全部在生产血统 `bump-20261202d`，不碰 PR 线）：

- `ConvDiskCfg::blob_mirror_mib` + `--conv-blob-mirror-mib`（默认 **0**）。
- hydrate 的 `'windows` 循环：先查镜像，只把 miss 交给 `read_verified_window`，成功回填。
  0 预算时 `want` 恒等于整个 window、判定顺序与字节完全不变 ⇒ **off 臂逐字现网**。
- 记账三件套 `blob_cache_hit/miss/bytes` 进 `ConvStats`→`/health`（serde 自动带出）；
  miss 在 0 预算下也计数，off 臂保持自己的分母。
- 一致性钉死两处：`repair_block`（门拒了字节 ⇒ 镜像同链作废）与 trim 驱逐
  （索引点不到的链不许继续占预算）。
- `lane.sh status` 新增 `cm:` 行，尾部带 `mirror+c1=` 的**合计 held**——两个池吃的是同一份
  host RAM，内存计划要看的是和，不是单项。

**暂不做**：in-flight 合并（同 `(chain,key)` 并发重读去重）。触发条件：日志出现重叠 hydrate
重读同一 key——先让 `cm:` 的 miss 曲线说话，再决定要不要给池加锁表。

**验收**照 §8 协议换夹具：同 lane、同 tier 目录、唯一变量 `--conv-blob-mirror-mib 0 | 8192`，
det×3 两臂 sha 逐字相等（镜像是"应当相同"，不同即 bug）；主读数为深窗复活的 hydrate 墙钟
与 `cm` 命中率；两池合计 held 进 `lane.sh status` 观察一天再定生产预算。
