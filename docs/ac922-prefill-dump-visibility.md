# AC922：层 3 能否真删总时间（⑥ 的定量边界，2026-12-01）

> 白盒定位件。问题很窄：层 3 三张票（⑥同刻去重 / SpecPrefill / tier-TQ）里，谁能删掉**总墙钟**，谁只是在搬运上省钱。证据取一整个生产 boot：`legion-4-20261201-151812.log`，4 卡、真实 agent 流量、258 条 `request done`、`sum prefill_seconds = 4591.1 s`。姊妹件：`ac922-decode-window-anatomy.md`（窗解剖）、`ac922-revive-queue-1s.md`（复活税）。

## 1. 流量形状是量出来的，不是假设的

本轮每一条深上下文都是**轮询型**：同一个 200K 上下文的再访比首访晚 5-14 分钟，不是同刻爆发。到达时刻由 `done − seconds` 反推（`queue_ms` 另计），所以下面的重叠是算术结果而非印象：

| 组 | prompt_tokens | 到达时刻 | prefill s | cached |
| --- | --- | --- | --- | --- |
| A | 227579 | 07:23:01 / 07:28:09 / 07:33:09 | 491.0 / 564.8 / 26.0 | 0 / 0 / 227520 |
| A′ | 227226 | 07:21:40 | 203.5 | 0 |
| C | 232603 | 07:41:11 / 07:47:06 / 07:51:52 | 4.0 / 458.8 / 281.3 | 232039 / 4096 / 155648 |
| D | 209694 | 07:58:51 / 08:04:03 / 08:08:59 | 410.5 / 491.6 / 20.7 | 0 / 0 / 209664 |
| E | 208813 | 09:48:54 / 10:02:47 | 284.9 / 0.5 | 0 / 208768 |

**顺序重复本来就在生效**：E 组隔 14 分钟仍 resume 了 208768 token、prefill 只花 0.5 s。漏的是**一条 prompt 还在算的那段时间**：A 组第二次到达时，第一次已经跑到 62%，`cached` 仍是 0，于是 227K 又冷算了一遍（564.8 s）。D 组是同一件事换了个班次。

## 2. 要让这件事发生，得三个条件同时缺位

每一条都钉到了代码行，而且三者的代价币种完全不同。

1. **在飞序列的块对 radix 树不可见。** `radix.insert` 全树只有两个调用点（`src/engine/lm.rs:8535`、`src/engine/lm.rs:9792`），都在**收尾路径**上——`:9792` 就压在 `if seq.n_past < seq.prompt.len() { continue; }` 之后。一条 227K 的 prompt 花 8 分钟把块攥在自己的 table 里，这 8 分钟里第二条同样内容的 prompt 一个块都匹配不到。
2. **真正的约束是 recurrent state 槽，不是 KV 块。** 混合模型只能在"存过状态的那个前缀点"续跑（`src/engine/saved_states.rs` 头部原文："a prompt can only resume after a cached prefix if the state at exactly that prefix was saved"），而 prefill 期的 spaced 点**上限是槽数的一半**（`src/engine/saved_states.rs:170`）。生产是 `--prefix-cache-states 4` ⇒ 一台插着 533 GiB RAM 的机器上，**最多只有 2 个在飞锚点**活着。C 组 `07:47` 那条就是指纹：内容 07:41 已经算完、序列还在 decode、块还热，却只 resume 了 4096。
3. **prompt 未完时磁盘链走不动。** `chain_run`（`src/engine/lm/conv_tier.rs:1417`）以 `KV_BLOCK`=64 token 为粒度、遇到 tier 缺的第一块就停；而 tier 对 spaced 状态按 `state_stride`=8 薄化（每 65536 token 才留一点），完整链只在收尾的 `conv_dump_blocks` 落盘。本 boot 的 26 条 `conv tier: hydrated` **全是 `blocks=1 tokens=64`**——深窗 hydrate 从没越过第一块，与这条推断完全吻合。

顺带更正一处旧假设：**准入路径本来就会查磁盘 tier**（`Worker::place` 在 `src/engine/lm.rs:7902` 调 `HydrateTask::plan`），所以"waiting 行不对 tier 重跑 chain_run"不成立，病根不在读侧。`serve.rs:512` 那条"按最少在飞/前缀持有路由"属于 `--tp-replicas`，我们单副本，**没有**现成的半价版可捡。

## 3. 可删量：三档口径（分母一律 4591.1 s）

- **只修条件 1**（把在飞 prompt 已持有的块登记进树）：351.9 + 335.8 = **687.7 s = 15.0%**。纯 ⑥，不碰磁盘，不额外占内存。
- **+ 条件 2**（多给 spaced 槽，让分支点的状态活到再访）：补上 C 组 `07:47` 的 455 s → **1142.7 s = 24.9%**。
- **+ 部分续跑那档**（C 组 `07:51` 缺的 77K）：再补 93.2 s → **1235.9 s = 26.9%**。

换成真正在意的量：本 boot prefill 吃掉 1407 s / 引擎墙钟约 1500 s，而且近乎串行（同刻平均只有 1.56 条流在解码）。所以**只修条件 1 就能砍掉风暴窗墙钟的一半左右**，修全基本抹平。诚实边界两条：① 它删不掉**第一次**计算——227579 该付的 491 s 还要付一次；② 若流量是 4 篇互不相同的文档各来一次，期望收益**为零**。本轮是轮询形状，而多智能体正是这个形状。

全部是"已经算出来的字节与状态"的精确复用，不动数值路径 ⇒ **质量中性**；但它改变 batch 形状 ⇒ 不做 bitwise 宣称，照旧走三门禁。

## 4. 层 3 另外两张票

- **SpecPrefill 删的是真计算，但判出局。** 用草稿打分挑哪些 span 值得 prefill，本质是对注意力的近似，目标分布会变——这撞的是本项目"质量换速度"的红线。它是唯一对**全新内容**有效的路，所以留档不排队：要它，得先换一个约束集。
- **tier-TQ 不缩短总时间。** 它省的是搬运字节（V-only 约 −24%），换来深窗 tg +2~4%、复活 wall −25%；上面这笔 prefill 账它一分不动。按原样留在"带宽余量票"的位置。

## 5. 本轮改动

`src/engine/lm.rs`：prefill 的 chunk 循环里，在每个状态保存点把该序列的整块登记进 radix 树——此前树要等 prompt 跑完才知道这些块存在。安全性由 `RadixCache::insert` 自身保证（`src/kv/radix.rs:102`：只取满块、已存在即早退、自己 incref），所以取消/抢占不会留悬空项，代价是每 `--prefix-cache-interval` 一次哈希走树。

有意**没动**的两处：磁盘链仍按 `state_stride` 薄化（条件 3 只在重启后 hydrate 时起作用，那时 prompt 必然已结束）；`--prefix-cache-states` 暂留 4，等多一个 state 的实际字节（模块自述 "tens of MB"，24 槽约 1.3 GiB）从本机 `conv_state_size` 量出来再上生产旗标。

## 6. 判负条件（怎么推翻本篇）

同一风暴夹具、三情景（冷 C4 / 暖 C4 / 混合），只读日志三个数：cold-prefill 占比、按 `others` 分带的 tg、`queue_ms` 分布。通过判据 = 一条 prompt 仍在 prefill 时到达的再访，`cached_tokens` 应贴近首条的进度而非 0，且重复组的 `sum prefill_seconds` 下降约 15%。若 `cached` 仍为 0，说明**条件 2 才是绑定约束**，下一枪是 state 槽容量而不是块登记。
