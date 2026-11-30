# AC922 decode 窗解剖：并发为什么不是白给的

> 白盒定位件（Wave18 收官产出）。对象：4×V100 SXM2、layer-split、NVFP4 线同款 pack 的
> Qwen3.8-Flash-Next 部署。目的：把「开并发聚合不涨、深窗单流互踩」从行为观察钉到代码行，
> 给二开留地图。数字口径见 `ac922-perf-seconddev.md` §11-§12。

## 1. 窗的一生（代码地图）

每轮 tick 走 `Worker::step_piped`（src/engine/lm/pipe.rs:139）：

```
can = prefilling.is_empty() && !self.lent && self.exec.can_pipe()   // pipe.rs:145
```

- `can` 为真且解码序列够分 ≥2 组 → `Pipe::form`（pipe.rs:79）把 slot `0..` 的解码序列切成
  `groups_of`（pipe.rs:112）个连续组，之后每轮 `pipe_round` 轮转推进一组：采样、提交、起草都在
  组步的出口做（pipe.rs:175）。
- `can` 转假（有 prompt 要读 / 缓存在 lend / 组数退化）→ `pipe_drain`（pipe.rs:249）：等在飞
  的组步收尾，序列交回整步（whole step），slot 重排 `0..`。
- 组形状要求「均衡」（pipe.rs:70 `balanced`）：组数 = `groups_of` 且大小差 ≤1，否则同样排空。

`--pipeline-min-group` 默认 2（src/engine/lm/pipe.rs:107）：一组一序列的轮转，每轮为一个 token
付整轮固定成本，双 V100 实测 2 组各 1 反而慢于整步（70 vs 75 tok/s）。四 V100（#752）：C=4 开
4 组各 1，有 MTP 时 110（与 2×2 持平）、无 MTP 94 < 整步 101。**S7 定档 `--pipeline-groups 4
--pipeline-min-group 1` 是有意的：C=4 深窗下买轮转的公平性，不吃亏；带 MTP 时更优。**

executor 侧另有一道独立否决：`can_pipe()`（src/model/core/exec/pipe.rs:165）要求
`!experts().is_lent()`（exec/pipe.rs:169）——**expert 缓存被借出时，轮转态在 model 层也起不来**。

## 2. lend：深窗风暴的真正开关

`Worker::lend_cache`（src/engine/lm.rs:7899）在**长 prompt 进入**时把 expert 缓存的 VRAM 借给
KV/暂存：`self.lent = true`（lm.rs:7903），同时 `set_pipeline_micro` 切到长 prompt 流水。
触发判据在 `plan_step`：prefilling 里有序列 `left >= long.min_tokens` 即 `long` 借（lm.rs:8285）；
`short_min_tokens` 走「只借暂存不借步形」的轻借（输出保持与未借一致）。长 prompt 结束
`restore_cache`（lm.rs:7984）收回 VRAM，槽位在后台回填——**回填完成前，decode 的专家全走 host 读**。

lend 步内的 decode 走 rider 通道（src/engine/lm.rs:8429-8447）：首个 prompt 领跑、其余序列作为
一个 micro-chunk「搭车」，`ride = micro − decoding.len()×n_tok`。**每步只给每条在编序列一次采样**
⇒ lend 期间 decode tg ≈ 1/步时。深窗步时以十秒计，这就是同刻 4 条长会话里「一条快道 ~30、
其余 0.6-2」的机制：快道是最后一个 prefill 完、赶在下次 lend 前排进轮转组的流；其余在被借空的
缓存上按 rider 速率爬。

配套教训（Wave18b W1，判死）：`--long-batch-tokens 512 --long-pipeline-micro 512` 把 ride
频率提上去了，但 lend 步的语义是「每步把所有路由专家 stage 一遍」（lm.rs:8467 注释），chunk 缩小
= 每 token 摊到的专家读暴涨 ⇒ 62K 档 pp 崩 3.4×（墙钟 221→474s）。**配置层没有既不缩步又提
ride 的形态；W2（`--spec mtp --spec-k 4`）能抬乘子（62K −39%）但 verify 行在 123K 深窗有 +26%
pp 代价。**

## 3. 实测签名 ↔ 机制对照

| 签名 | 观察 | 钉到的机制 |
|---|---|---|
| 冷 storm 无批窗 | 异源 4×62K/123K 冷入，tg 谱均匀 [1.2×4]/[0.7×4]，墙钟 pp-bound | `prefilling.is_empty()` 恒假（pipe.rs:145）+ lend（lm.rs:8285） |
| 同刻长会话阶梯 | 123K C4：一条 ~30-35，其余 0.6-2 | rider 每步一采样 + restore 后缓存回填窗（lm.rs:8429, 7984） |
| 8K C8 同步收尾 | 8 流 tg 12.1→30.1 阶梯、全部同一秒完成 | 准入排队（queue_ms 5.6→35.8s）→ 末个 prefill 后组形成 → 轮转均分 |
| reburst 快线 | C1 priming 后 C4 agg 113（123K） | 命中缓存 → 无 lend → 组轮转满速 |
| SLO 与轮转互斥 | `--itl-target` 在 groups>1 时报错拒启 | slo.rs:54-82：组步时延不代表 ITL，故意禁 |

## 4. 刀口（二开候选，性价比序）

1. **slo.rs 解禁**（src/engine/lm/slo.rs:72）：groups>1 时把 ITL 语义改成「组内 token 间隔」，
   让 SLO 预算与轮转共存。改动小，先决条件是步时模型对组步重标定。
2. **lend 态 chunk 自适应**（src/engine/lm.rs:8437 `micro_for`）：decode 在飞时
   `min(long_batch, rate×itl_budget)`，让 rider 采样率有下界而不崩 pp。需要步时模型在线回归。
3. **riders device-round**（src/engine/lm.rs:8429）：采样下推到 device rounds，每 micro-chunk
   都推进在编序列——重，改 executor 图形状缓存（exec/pipe.rs:177 起的 graphs per shape）。
4. **restore 回填加速**：`restore_cache` 的后台回填完成前全走 host 读；回填带宽/顺序可测
   （expert cache hit_rate 日志 1s 粒度可直接量化回填窗长）。

## 5. 复现

- 形状：`scripts/legion-lane.sh 4 restart`（S7 定档；6 卡同理 `6`）。
- 快线：`eval/reburst.py 122880 1 salt` 后 `eval/reburst.py 122880 4 salt`（**必须 C=1 先 priming**）。
- 满窗：`eval/fullwindow.py run --n 4 --gen 256 --total 262144 --warm 1`（判据 held_edge）。
- 毒入：`eval/mixedpoison55.py base|poison`（8×8K 稳态 + t+55s 一条 262K 冷入，同 boot 对比）。
- 观测：引擎日志 `request done` 行（queue_ms/prefill_seconds/decode_tok_s/*_roofline_pct）+
  `expert cache ... hit_rate=` 行；全程只打印数字与 hash。

## 6. 形状 x 容量：2026-11-30 实测补账（4xV100，byte-exact 夹具）

![decode shape x resident capacity](ac922-shape-capacity-2026-11-30.png)


第 2 节把深窗风暴归因到 `lend`，但没给**时长**。现在有了（`eval/backfill.py`，按日志时间戳配对
`expert cache lent` -> `restored, refilling`；注意行内 `ms=` 只是同步调用耗时 4.5 ms，不是状态时长）：
一条 262K 冷 prompt 让缓存**借出 77-213 s**，连续灌 4 条 ⇒ **93% 墙钟处于借出态**，
`can` 恒假、轮转窗起不来。所以"没批"不是修辞。

形状与容量是两个独立的轴，四档实测（`eval/aggarm.py` / `eval/fullwindow.py` / `eval/fwanalyze.py`）：

| 配置 | 60K C4 | 123K C4 | 满窗 n=2 墙钟 | 满窗 n=4 墙钟 | 满窗 n=4 四路同刻 |
|---|---|---|---|---|---|
| `b524288 min2`（生产） | 107.8 | 96.7 | 24.0 | 21.6 | **never** |
| `b1048576 min2` | 107.8 | 83.7 | 24.6 | **27.6** | 8.2 s |
| `b1048576 min1` | 118.1 | **99.5** | **29.9** | 25.7 | 0.4 s |
| `b1310720 min2` | 107.8 | 82.6 | — | 24.4 | 3.1 s |
| `b1310720 min1` | 118.1 | **101.2** | — | **29.9** | 4 s |

- **浅窗是纯形状问题**：60K C4 只随 `min-group` 变，与预算无关。且赢家**不省流量**
  （6.23 GB/token = 单流行价）却把 device 投送从 237 拉到 624 GB/s ⇒ 这台机器在浅窗
  **不是带宽受限，是窗口成形受限**；共享最狠的 `groups 0`（3.02 GB/token）反而最慢（91.6）。
- **深窗两者都要**：预算决定"能不能四路同刻"，形状决定"同刻时跑多快"。
- **`#752` 的"无 MTP 时 4 组各 1 更差"在 123K 档不成立**（min1 两次配对都赢 19-23%），
  只在 262K x 4 这一尾档成立。本机 `--spec-depth-stop 65536` 意味着 ≥64K 全部无 MTP，
  所以这是对那条结论适用范围的直接证伪。
- 由此产生一条明确的二开需求：**pipeline 形状按窗深切换**（现在是 boot 级常量），
  否则浅窗与深窗的最优形状互相不可同时取得。

## 7. 量尺纪律（本轮踩过的坑，写进复现步骤）

- `sum_tg`（每流速率求和）**只在流真同刻时才是聚合**。生产预算下满窗 n=4 求和得 87.2，
  实际四路从未同时解码（TTFT 8.9-38.3 s 分两波）——真实墙吞吐只有 21.6。
  `eval/fwanalyze.py` 把三件事分开报：同刻重叠秒数、`n*gen/span`、瞬时和（无重叠时直接标注 FAKE）。
- 123K-C4 的 boot 间摆幅实测 ±13%：小于它的单 boot 差异不足以判负或判采。
- 夹具的 HTTP 错误必须显形：两次"看起来成功、其实空跑"分别来自 400（prompt 超窗）
  与 200-空补全。`eval/qualLegion.py` 曾硬编码模型 id，服务改名后 det 在比较两个空串 SHA，
  **门恒过**；现改为向 `/v1/models` 解析、空补全直接 FAIL。
- 冷灌 prefill 自身随池内驻留量掉速：123K 档 warm 四条 1674 → 1096 tok/s（-34%）。
  PP 与并发满窗之间的真实耦合成本在这里，不在 tg。

## 8. 命中态并发的"专家并集税"（第二病灶，与 lend 正交）

`lend`→rider（§1-§2）只解释**冷入并发**（满窗 4 条同时冷算时 tg 0.82，roofline 22.6%）。
另有一条独立病灶：**命中态并发**（追问轮，9/10 行 `prefill_seconds<1.5`）里每行每 token 读的模型字节
随并发上升——n=5 → 9.6 GB、n=7 → 11.6 GB、n=8 → 15.2 GB（`decode_model_gb / completion_tokens`，60 s 聚簇近似）。
同时 `decode_mem_roofline_pct` 只有 **32%**，即**不是带宽不够，是没把带宽用满**。

两件事合起来的含义：

- 聚合 tg 的税是"**同窗各行的路由专家集互不相干，且互相把对方的槽位挤出去**"，
  所以加行不摊薄读量，反而抬高每行读量。
- 单流深窗 30 tok/s 时 roofline 只有 7.6% ⇒ 单窗时间大部分花在**串行开销**（跨 stage 的图 launch、
  专家 staging、host 等待），不是算/读不动。

对应的二开方向（与 `docs/ac922-rider-lane-plan.md` 并列，不是替代）：

1. **窗口专家亲和调度**：把"路由集重叠度高"的序列排进同一个窗，让并集变小。
   只改准入/组窗，不改路由与权重 ⇒ 数值路径不变，但同窗行集合变了，仍需过 `det×3 + acc + divprobe`。
2. **per-sequence 缓存分区 / heat 加权**：让每层的槽位按序列亲和度保留，减少互相驱逐（`bytes/row-token` 持平即算赢）。
3. **热专家 NUMA 冗余**（空间换时间）：两个 NUMA 岛各留一份热专家，砍掉跨岛 host 读；
   与 1/2 正交，先做 1/2 的记账，再决定要不要花这份 RAM。

**验收指标（三条共用，也是 §6 那把尺的延伸）**：`bytes/row-token` 随并发**持平或下降** + `roofline_pct` 上升 + 满窗冷算墙钟不劣化 >3%。
只看 tg 单指标会重蹈 Wave18b W1 的覆辙。

## 9. 窗口字节分账（`/metrics` 直读）：驻留内容不是矛盾，开窗次数才是

§8 用 `decode_model_gb / completion_tokens` 证明"并发时每行读得更多"。本节把同一件事读到
**字节由什么构成**，用的是引擎自己的 per-kind 计数，所以不需要外部工具、也不需要信姊妹机的账。

仪表（只读，任意时刻可抓）：

```bash
python3 eval/mread.py 60 --key "$LEGION_API_KEY"     # 两次 /metrics 采样求增量，按 phase 拆
```

读的指标：`legion_engine_model_kind_bytes{phase,kind}`（kind = dense / experts_device /
experts_host / staged / kv / kv_host）、`legion_engine_model_seconds{phase}`、
`legion_engine_stage_busy_seconds` / `legion_engine_stage_model_kind_bytes`、
`legion_engine_roofline_memory_gb_per_second`（本机每卡 894 GB/s）。

2026-12-01 实测（4 卡定档形状，peer-fetch on，groups 4/min-group 1）：

| 相 | 工况 | dense | 专家(VRAM) | 专家(host) | staged | KV(VRAM) | KV(host) | 链路 GB/s | 每卡设备读 GB/s |
|---|---|---|---|---|---|---|---|---|---|
| decode | 深窗 C4（4×158K 同窗） | **73.9%** | 20.1% | 3.6% | 0 | 2.0% | **0.4%** | 23.2 | 76–99 |
| decode | 短窗（gate 夹具，MTP 活跃） | 57.6% | 37.8% | 4.6% | 0 | 0.1% | **0** | 13.5 | 259–352 |
| draft | 短窗 | 93.4% | 5.5% | 1.1% | 0 | 0 | 0 | 5.3 | — |
| prefill | 冷风暴 | 3.1% | 55.0% | 0.4% | **40.2%** | 0.1% | 1.1% | 69.0 | — |

**读法与结论（按可直接执行的顺序）**

1. **不要按"KV > 专家"重切 VRAM**。深窗 decode 的 host 侧字节只有 4.0%（其中 KV 0.4%），链路
   占用 23/274 GB/s（8%），每卡设备读只有 HBM 屋顶的 9–11%。把专家槽换成 device KV，能省的是
   0.4% 窗时，代价是把 20.1% 的专家命中从 VRAM 挤到 host ⇒ **净负**。`--kv-cache-tokens` 不作为
   tg 票再提（runbook §437）。
2. **为什么 KV 驻留不值钱**：QSA 每窗只 gather 被选中的块，所以"上下文落在 VRAM 还是 host tier"
   几乎不改变每窗字节数。对照：池 22360 块、深窗 C4 用掉 19804 块（host tier 确实在承载），
   但 `kv_host` 仍只有 0.4%。
3. **每窗固定成本是主项**：dense 权重按窗重复读（深窗 73.9%）。4 条流各开各的窗 ⇒ 同一份 dense
   读 4 次；`--spec-depth-stop 65536` 又让深窗不草稿，所以深窗 tg ≈ 开窗次数 × 固定成本。
   ⇒ 二开靶子仍是 §2 的 `lend`→rider 与 §8 的并集税，**把手是"合窗/少开窗"，不是"换驻留内容"**。
4. **prefill 才是搬运相**（`staged` 40.2%、链路 69 GB/s），但链路仍只用掉屋顶的 25%，
   所以"再加一条链路"（`--prefill-peer-stage`）不赚钱——见 §436.11 撤旗的配对数据。
5. **MTP 头不是驻留短板**：短窗 draft 相专家 host 读只占 1.1%。挂账的 boost-profile 作为**速度票**
   降级（它对 tg 的天花板本来就低）。

**与理念的一致性**：C2C 免置换这条已经落在实现里并已对齐（每卡专家 arena 落自己节点
`residency/experts.rs:5371`；KV tier `nodes=[0,0,8,8]`；`--expert-peer-fetch` 用上两条同节点
NVLink 对；进程私有内存 node0 66.3 GB / node8 60.8 GB 对半）。剩下真正没做的是**减少开窗**，
而不是继续调整谁住在 HBM 里。

## 10. 组形状不产生合窗：`--pipeline-groups 2 --pipeline-min-group 2` 判负（2026-12-01）

§9 把深窗矛盾定在"每窗固定成本"（dense 73.9%，按窗重复读），于是先试最便宜的把手：现成旗标
`--pipeline-groups 2 --pipeline-min-group 2`（4 条深流两两同窗）。定档是 4/1（每条自成一组）。

配对（同序、同语料、同一画像种子、每臂空 conv 层；对照 boot 052946，本臂 boot 060103）：

| 指标 | 定档 4/1 | 本臂 2/2 |
|---|---|---|
| 单条冷灌 158K wall / tg | 93.1 s / 35.22 | 93.1 s / 35.25 |
| 冷风暴 C4 wall / agg | 481.9 s / 2.1 | 484.2 s / 2.1 |
| 冷风暴每流 tg | [0.69, 1.02, 2.06, 25.6] | [0.69, 1.01, 2.02, **20.25**] |
| 暖 C4 wall / agg | 43.7 s / 23.4 | 103.7 s / 9.9 |
| `cold_roofline_med` | 47.7% | **22.9%** |

**判负，定档保持 4/1。** 关键读法不是 wall（慢），而是第三行：**三条饿死流的 tg 与组形状逐个同值**。
若 2/2 真把行合进同一个窗，占窗时 73.9% 的 dense 权重就是共享部分，饿死流的每窗成本必然被摊薄；
纹丝不动 ⇒ **它们从未同窗**。结论是机制级的：`--pipeline-groups` 只决定"几组在飞行"，
不决定"一个窗里有几行"；后者由 §2 的 `lend`→rider 与准入路径钉死（`src/engine/lm.rs:8592` 的
`!short(self)` 早退、`:8629` 的 `can_lend` 门）。

⇒ **合窗是代码票，不是配置票。** 二开形状见 `docs/ac922-rider-lane-plan.md`；验收用 §9 的仪表：
`bytes/row-token` 随并发持平或降 + decode 相 dense 占比下降 + `roofline_pct` 上升 + 满窗冷灌墙钟劣化 ≤3%。

另一个常被误当把手的旗标也一并钉住：`--expert-peer-ctas`（peer 每次代取的槽数）在 4 与默认之间
无可测差异（风暴 481.9 vs 482.3 s，单流 93.1 vs 93.1 s，runbook §437），不调。

## 11. host 侧供给不是本病灶的把手（结案）

深窗 C4 的 host→GPU 读只吃掉链路屋顶的 8%（23.2 GB/s / 4×68.5），所以"内存通道没铺满""换个 NUMA
放 arena""每 node 冗余一份热专家"这三类猜想全部出局：POWER9 的固件交织已经把任一请求者的读铺到本
node 的全部在役通道上，软件只能选 node 不能选通道，跨 node 换并行度实测净亏（−35~−51%/卡）。
计数口径、DMA 形状与硬件侧唯一动作见 [ac922-memory-channels.md](ac922-memory-channels.md)。
剩下的矛盾仍然在窗内：`lend`→rider（§2）与专家乘积本身。
