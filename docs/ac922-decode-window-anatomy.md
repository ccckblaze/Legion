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

## 12. 借空缓存这个前提是错的：lend 期间每卡留着 4.1-5.9 GiB 最热专家（2026-12-01）

§2 与 `docs/ac922-rider-lane-plan.md` §4 都按"lend 把专家缓存借走 ⇒ decode 的专家全走 host 读"来算账。
代码层核对下来，这个前提在**我们的多 stage 形状上不成立**：

- 开机自述（boot `legion-4-20261201-103529`，行 28-31）：
  `expert cache: long prompts keep the hottest cached experts device=0 kept_mib=4232 need_mib=0`
  / `device=1 kept_mib=5920 need_mib=660` / `device=2 5836/660` / `device=3 4112/660`。
  即每卡在 lend 期间**保留 4.1-5.9 GiB 的热专家槽位**，只把"长 prompt 一步需要的量"（`need_mib=660`）让出去。
- 保留量是加载期实测的（`--prefill-keep-cache` 未设 ⇒ 走"measured at load"的默认，`src/cli/serve.rs:447-461`）。
- 更关键：spread 布局（每层各留一份，而不是整层整层地留）在多 stage 下**恒开**。
  `src/residency/experts.rs:4037` 的判据是 `spread = keeps && tokens <= lend_spread_upto`，
  而 `lend_spread_upto` 只在单 GPU 的 host-tier 路径里被收窄（`src/engine/lm.rs:5774-5790` 的
  `whole = tier_whole && layout.stages.len() == 1`），我们 `stages=4` ⇒ 它保持默认 `usize::MAX`
  ⇒ 无论一次借多少 token 都走 spread。布局侧同样自动（`experts.rs:1947-1948` 的 `auto`）。
- 顺带钉住两个"看起来是把手"的旗标的真实默认：`--prefill-keep-repack` 默认 **40960**（≥40960 token 的
  prompt 会把保留槽重排成连续专家窗口，自述"The same outputs"，代价是下一次 chat decode 慢约 0.5%）⇒
  我们的深窗风暴本来就在吃它；`--prefill-learn`（默认开，长 prompt 的路由计入 heat/profile）也是。

**对二开的直接含义**：rider lane 的收益分子不是"省掉 host 读"，而是"每步一次采样"这个调度事实。
所以 §4 的刀口 4（restore 回填加速）与"借空"叙事一起降级；真正的量尺应该是**风暴期的 inter-token
延迟**（引擎自带 `legion_inter_token_latency_seconds` 直方图，零代码），它直接给出 decode 行实际
每隔多久被采样一次。

## 13. 冷风暴的标签一直偏深 28%：真实系数 3.262 字符/token（2026-12-01）

`eval/coldstorm.py` 用 `win * 4.2` 个字符凑窗口。实测（同语料、引擎自报 `prompt_tokens`）：
4K→3.332、16K→3.309、158K→3.262 字符/token ⇒ 标称 122880 的一臂实际跑的是 **158,229** token
（`coldstorm-*.jsonl` 里 `ptok_all=[158229, 158261, 158290, 158203]` 与 `win=122880` 同框为证）。

- 修法：系数改 3.262，并把 `ptok_ratio`（实测/标称）与 `cpt` 一起写进每条记录；dev 冒烟
  `win=8192` 得 `ptok=8067`、`ptok_ratio=0.9847`。可用 `CS_CHARS_PER_TOKEN` 覆盖。
- **历史账的读法**：§9/§10 里所有"123K 冷风暴"的 wall/agg 都是 **158K** 的账（§9 表头写的
  "4×158K 同窗"是对的，§10 的 481.9 s 那一行也是）；与 `aggarm` 的真 123K 不可直接互比。
- 顺带把冷/暖分开记账（同一 `coldstorm.py`，`w` 后缀 = conv 层已 primed）：

| 臂 | wall | agg | 每流 tg | ratio |
|---|---|---|---|---|
| 冷 C4（`afetchc4`/`ac48c4`/`aasy2c4`，三臂同值） | 478.8-484.2 s | 2.1 | [0.69, 1.02, 2.06, 25.6] | 36.6 |
| 冷 C1（同语料单流） | 93.1-93.4 s | 2.7 | [35.4] | 1.0 |
| 暖 C4（`afetchc4w`/`aasy2c4w`/`ac48c4w`） | 43.4-150.9 s | 6.8-23.6 | 最好一臂 [9.33, 10.01, 11.28, 30.43] | 2.2-8.0 |

⇒ 阶梯是**冷入专属**现象（生产本 boot 的 27 条深窗请求全部 `cached=100%`，无一条命中它）；
且冷 C4 的 482 s 比串行 4×93 s = 372 s 还差 1.3× ⇒ 风暴期"加并发"在 PP 上也是净亏，
这一条与 §10 的"配置层压不平"合并成同一个结论：**要动的是窗的成形，不是窗的参数**。

## 14. 风暴期一步多长：直接量到 7 s（dev 2 卡，零代码，2026-12-01）

不用改码：引擎自带 `legion_inter_token_latency_seconds` 直方图，两次 `/metrics` 求增量就是
风暴期 decode 行的真实采样间隔。夹具 = 修好系数后的 `coldstorm.py 65536 2`（实测
`ptok_all=[65113, 65137]`、`ptok_ratio=0.9937`，标签终于等于真实深度），dev 车道 `:8097`。

| 读数 | 值 |
|---|---|
| wall / agg / 每流 tg / ratio | 152.9 s / 3.3 / [3.53, 26.22] / 7.43 |
| ITL 样本数 | 510（≈ 2×256，两流的解码 token 都在内） |
| ITL 分布 | 57.3% ≤64 ms、再 40.5% 落在 64-128 ms、**只有 11 个样本在 0.5 s 以上** |
| ITL 总和 | 82.3 s，其中 ~11 个长尾样本占掉 ~81 s ⇒ **单个 lend 步 ≈ 7 s** |
| stage busy 增量 | prefill stage0 125.7 s / stage1 111.5 s；decode 相 7.6 s / 7.0 s |

读法（这一条把 §2 的"每步只采样一次"从叙述变成量尺）：

- 一步 ≈ 8192 prompt token（lead 一个 micro + riders 一个 micro）÷ 1310 tok/s ≈ 6-7 s，
  与长尾样本同值 ⇒ **搭车行的 tg 天花板 = 1/步时 ≈ 0.15**，与实测饿死流吻合。
- 于是"把 riders 拆成独立 decode 步"这条路要付的是**步数**：decode-only 步约 40 ms，
  每 7 s 插一步只把搭车行抬到 ~0.14；要把 ITL 压到 150 ms，就得让 prefill 步本身缩到 150 ms
  （≈ 200 token/步），那正是 W1 用 `--long-pipeline-micro 512` 撞过的墙（pp 崩 3.4×）。
- **结论（改判）**：冷风暴期的 decode 饥饿是**结构性**的，不是调度偏置能修的；能修的是
  "别让 4 条深会话同时冷算"。生产证据支持这个改判：本 boot 27 条深窗请求**全部 `cached=100%`**
  （复活 prefill 只用 0.17-0.29 s），同语料暖风暴 wall 43-151 s、ratio 2.2-8.0。
  ⇒ 把手已经在家里（conv-tier 命中），冷风暴只在"全新语料 + 同时到场"这一格还疼，
  而那一格的聚合指标本身被 prefill 主导（1024 个 decode token / 482 s），不是 tg 的战场。
- 顺带否掉一个猜想：stage busy 125.7 vs 111.5 s 基本对等，**风暴期不是"一张卡在算其余围观"**。

复现：`bash eval/storm-itl.sh 2 65536 2 256 dev`（快照 `/metrics` → 跑风暴 → 差值分桶 + stage busy），
配套 `eval/coldstorm.py`（深度自证 `ptok_ratio`）、`eval/logband.py`（分带）、
`eval/deepprobe.py`（同窗流数与 tg 同框）。
原始记录 `/data/work/legion/logs/coldstorm-devstorm1.jsonl`。

## 15. 暖满窗的账要分成"窗"和"入场"两栏（2026-12-02，十臂重算）

本文此前用客户端 wall 算同窗度（`rows-in-window ≈ 1.86`），读出来像"四条流没进同一个窗"，于是 §2 的
`lend` 病灶被当成了暖档聚合的主因。**那个读法错了**：分母里装着 harness 构建 261K 语料与分词的秒数。
改用引擎自己的 `request done` 时间戳重建区间（`eval/overlap.py`，按解码时间轴上的空窗切风暴），暖满窗
四行风暴的真实形状是：

| 量 | 值 | 含义 |
| --- | --- | --- |
| `ov/n` | 0.86-0.89 | 同刻平均 3.5 行在窗内——**行是同窗的** |
| `win` | 74-76 tok/s | 窗内聚合；单流 35.4 ⇒ 4 行 **2.15×**，共享效率 53% |
| `entry` | 6.3-6.6 s | 每行首 token 前的引擎排队 |
| 每行生命周期 | 26.3 s | 13.6 解码 + 6.5 入场 + 6.2 夹具（仅本 harness） |

乘积自洽：`agg4 = win × 13.6/26.3 = 75.2 × 0.517 = 38.9`。于是有两件事被同时解释：

- **§54/层 0 那批形状票为什么全判平**：`agg4` 把窗与入场乘在一起，而这批票只动冷 prefill 到达；
  `win` 一列跨度只有 3%（复现噪音量级）。今后入场/复活类票读 `entry + upl_s`，窗形状类票读 `win`。
- **`lend` 的病灶范围被缩小**：暖档里窗是乘算的，塌陷发生在**冷风暴**（一步 6-7 s、rider 每步只采样
  一次，§14）。二者不是同一个病，二开的刀口也不该共用一把。

剩下两个把手的定价：入场 6.5 s = 每臂 67.8 GB 复活字节恒定跑在 **4.2 GB/s**（一个 POWER9 核 memcpy
256 MiB 的速率，C2C 每卡能力 68.5 GB/s 的 6.8%）；窗内 53% = 第 2/3/4 行各多付 ~4 ms/步的每行 attention
字节。

**第一把已经下刀，并被证伪为聚合把手**（`eval/fan-arms.sh`，三臂各一 boot，AC922 #459.22）：
`LEGION_CONV_HYDRATE_FAN=1` 给每 stage 一个 staging 线程（复用解码轮的 `stage_cpus` 绑核），每趟
256 MiB 从 62 ms 降到 26 ms（**4.13 → 9.85 GB/s**），整臂引擎线程拷贝 16.8 → 7.1 s（−58%）——核数假设
成立。但 `agg4` 只动 +0.9%、`entry` 5.92 → 6.05 不动。两条独立证据说明这 5.5 s 不在拷贝上：单次复活的
拷贝只占其跨度的 41%（分卡后 22%，余下是 ~110 ms/趟的固定间隔）；同风暴 4 行的 `hydrated` 完成戳落在
1-2 s 内（复活本来就并行），而 `queue_ms` p50 = 5.667 s、p10 = 0.626 s，`revive-queue.py` 的税带 0/20。
⇒ **暖档入场 = `--resident-window-budget` 的准入闸**，而这条闸正是"4 卡 = 4 路满窗同时活着"的定义。
所以暖档只剩一个把手：`win`（每行每步的 attention/专家字节），它需要 ③ 的步级计时自证才能定价。

## 16. 复活的墙钟是「趟数 × 步周期」：256 MB 是**每步定额**，不是池尺寸（2026-12-02，三臂日志重算）

§15 把 fan 之后剩下的那段说成"~110 ms/趟的固定间隔"。把三臂的 `conv tier: hydrate upload`
逐趟对齐时间戳后，这个间隔有了名字（`/tmp/rev.py` 的口径，AC922 #459.24）：

| 臂 | 趟数 | 每趟中位 | 拷贝合计 | 趟间隔中位 | 趟间隔 p90 |
| --- | --- | --- | --- | --- | --- |
| EA-serial | 275 | 256 MB | 16.83 s | 71 ms | 0.32 s |
| EB-fan | 275 | 256 MB | 7.08 s | 36 ms | 0.36 s |
| EC-fan1024 | 275 | 256 MB | 7.89 s | 36 ms | 0.38 s |

- 每趟恰好 256 MB，**三臂全同**：`LEGION_CONV_HYDRATE_PIN=1024`（钉住池 4×）不动趟大小
  ⇒ 256 MB 与池无关，它是**每步只走一趟**的定额；趟间隔中位就是该臂的引擎步周期（71 / 36 ms）。
- 所以 `复活墙钟 = 趟数 × 步周期`，与链路和拷贝速度无关。fan 把每趟拷贝 62 → 26 ms，只是把一趟从
  "填满一个步"变成"占半个步"，步数一没减少。这就是 §15 那句"拷贝砍 58%、`entry` 不动"的机制版本。
- 反过来也解释了最深那次复活为什么在 serial 与 fan 下都是 19-20 s 跨度：那段时间的步长由冷 prefill
  主导（秒级），56 趟就是 56 个秒级步。**复活恰好在引擎最忙、步最长的时候最慢。**
- 于是下一刀不该再砍字节，而该砍"每步一趟"：一步内**排空到时间预算**（drain-until-budget）而不是
  走一趟定额。预期最深复活 20 → 6-8 s，对暖档 `entry` 无效（那是准入预算），只在复活与冷 prefill
  交叠时兑现。字节内容不变、到达时机变、batch 形状随之变 ⇒ 走三门禁，dev 档先测。

## 17. 计票点只装在回退路径上：生产形状的并发从未被量过（2026-12-02，HF-deepgen 臂）

§16 结尾说暖档只剩 `win` 一个把手、需要 ③ 的步级计时自证。装上去跑了一臂，结果是**把手之前先
缺了尺**：`winstats.py` 在 4 行风暴里只拿到 `rows=1` 一个桶（750 条），rows=2/3/4 恒空。按时间戳
切段后原因很干脆——风暴的解码主段（27 s）**一条步计时都没有**。

引擎在 `lm.rs:7789` 分叉：

```
let stepped = if self.pipeline_groups > 1 { self.step_piped(...) } else { self.step(...) };
```

`decode step timing`（#452.8）与本轮之前的所有窗读数都挂在 `Worker::step` 里。生产自述
`groups=4/1`（`--pipeline-groups 4 --pipeline-min-group 1`）⇒ 每个解码步走 `pipe.rs:139
step_piped` → `pipe_round` → `exec.pipe_round_begin`，**永不经过 `Worker::step`**。回退只在
`can = prefilling.is_empty() && !self.lent && exec.can_pipe()` 为假时发生。

于是口径要改三条：

- §15/§16 里所有 `rows`、`win`、斜率，来源都是回退形状（单流，或 lend/冷 prefill 打散分组的时刻）；
  §15 那条 `step_ms(n) = 28.6 + (n−1) × 5.9` 是从逐流 `tg` 反推的两点式，**不是窗内实测**。
- "4 行纯解码窗从未发生"这个说法错了：它发生了，只是没有计票点。
- 风暴 27 s 只能从逐请求字段拼账（4 条均值 vs 单流）：

| 量 | 单流 | 4 行风暴 | 比 |
| --- | --- | --- | --- |
| 聚合 `decode_tok_s` | 34.86 | 22.86-24.35，**和 = 94.5** | 2.7× |
| `decode_model_gb` / token | 6.44 | 24.9 | **3.87×** |
| `decode_mem_roofline_pct` | 24.8 | **65.9-69.3** | 2.7× |
| `decode_link_gb_s` | 3.24 | 8.7-9.3 | 2.7× |

- **每 token 字节 3.87× ≈ 正好 4×**：`min-group=1` 时每组只有 1 序列，行与行各跑各的步，
  共享读（同一个步里多行只读一次稠密段）在这个形状下**根本不存在**。红利全部来自跨 stage 的
  流水重叠，不来自批处理。
- **每张卡已经跑到 HBM roofline 的 66-69%**。按单行采样给出的 190 GB/s 折算，纯带宽地板 ≈ 144
  tok/s，实测 94.5 ⇒ 余量 +52%，而且那余量是**流水气泡**（组数、平衡、drain/form 抖动、
  采样与提交的串行段），不是算力墙。这一条修正了"带宽远未顶满 ⇒ 大量空间可做时空转换"的前提：
  窗内确实有肉，但肉在气泡和每 token 字节两处，不在"把卡填满"。

**预测（三臂判生死）**：把 2 行放进同一个组，一个步里稠密段（约 39%）可只读一次 ⇒ 每 token 字节
5.3 → 4.27（−20%），代价是流水深度减半。

| 臂 | 形状 | 预期 |
| --- | --- | --- |
| RA-g41 | groups 4 / min-group 1（生产档） | 94.5 基准，每行各付 |
| RA-g22 | groups 2 / min-group 2 | 共享成立则 120-150 |
| RA-g1 | groups 1（整批回退） | 更差（≈50），但唯一能直接量窗内每行字节 |

判据：`GB/round(seqs=2) < 1.6 × GB/round(seqs=1)` ⇒ 稠密段共享成立；≈ 2.0× ⇒ 组内也不共享，
`min-group` 这条线结案，剩下的只有"减少每 token 字节"（驻留比例 / trim / 量化）。

**已落地**：`8e46c2` 在 `pipe_round` 挂同一 env 门、同字段名（另加 `seqs`/`rows`/`submit_ms`/
`round_ms`/`in_flight`/`batch`，采样 1/8、1/2、全）；`winstats.py` 增读 `piped round timing`；
`coldstorm.py` 增 `CS_IGNORE_EOS=1`（合成夹具 600-700 token 自停，`gen 2048` 实得 25 s 解码段；
只改停止规则，仅限速率臂）。全部 env 门控、默认关，生产 bitwise 不变。

## 18. 三臂定形：只有"每组一行"的流水在用带宽，多行形状都停在算力/延迟上（2026-12-02，轮次计票首批）

§17 补上轮次计票后，同一 boot 形状跑三臂（`eval/round-arms.sh`，AC922 #459.26）。除分组几何外全同
（`bin-pipet@81d1753`、`micro=1024`、`win=261000`、`seq='4 1'`）。

| 形状 | Σ tg | 轮周期 | round_ms | 占空 | GB/轮 | GB/token | roof% | in_flight |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 组×1 行（生产） | **94.5** | 10.39 | 10.34 | **94.1%** | 6.45 | 6.45 | **68.0** | 3.0/4 |
| 2 组×2 行 | 77.6 | 32.18 | 12.02 | 49.5% | 4.38 | **2.19** | 40.0 | 1.0/2 |
| 整批（groups=1） | 62.9 | — | — | — | — | — | — | — |

整批那一臂永不分组，于是旧的 `decode step timing` 第一次量到**真·多行窗**：

| rows | step_ms | agg | GB/step | GB/行 | roof% |
| --- | --- | --- | --- | --- | --- |
| 1 | 27.73 | 36.1 | 5.30 | 5.30 | 21.3 |
| 2 | 37.95 | 52.7 | 5.86 | 2.93 | 17.1 |
| 3 | 49.52 | 60.6 | 6.36 | 2.12 | 14.2 |
| 4 | 62.65 | 63.9 | 6.88 | 1.72 | 12.0 |

**判词**

- **斜率**：真实 `11.63 ms/行`（截距 15.4），§15 那条 `5.9 ms/行` 是两点外推，**偏低 2 倍，作废**。
- **共享在字节上是真的**（每行 5.30 → 1.72 GB，rows 1→4 总字节只 +30%），**在时间上是假的**
  （同区间 step_ms +126%）。多行的边际成本是 sm70 的按行重复计算（QSA 打分、DeltaNet、LM head），
  不是搬运：rows=4 时 roofline 反而掉到 **12%**。
- **`roof%` 与聚合同向**（68%→94.5、40%→62.2、12%→63.9）。也就是说：多行形状把 80-88% 的内存系统
  闲着、卡在算力和延迟上；只有"每组一行 + 跨 stage 重叠"这一种形状真的在吃带宽。
  ⇒ **"C2C 带宽充裕 ⇒ 可以做时空转换"这句话要加限定：充裕的是*链路*（link 12.4 GB/s / 68.5 上限），
  不充裕的是*每 token 字节*和*每行算力*。** 转换的前提是把同一个步里多行的算力代价砍下来，
  而那正是 §54（Volta 多行打分）与 QPN2（姊妹实测 0 到 −10%）已经各自撞过的墙。
- **2×2 的败因是流水深度不是字节**：`in_flight=1.0`、占空 49.5% —— 一半墙钟在轮外。省下的字节
  买不回空泡。**要同时拿到共享与满流水，需要 4 组×2 行 = 8 条序列**：261K×8 超预算（2.09M > 1.31M），
  但 131K×8（1.05M）装得下 ⇒ 这是"窗深 ↔ 并发 × 共享"的三方权衡，不是四卡能同时拿到的。

**下一张票因此换了名字**：不再是"把行塞进同一个窗"，而是

1. **把第 4 张卡塞进轮里**（`in_flight` 3.0/4、`round − submit = 2.34 ms` 的退出组 host 段）
   ⇒ 96.7 → ~129 tok/s（+33%），零字节改动、零数值路径改动。
2. **把每 token 的 6.45 GB 拆账**：同一个单序列步，整批记 5.30 GB、轮次记 6.45 GB（同 boot 可比）。
   两个计数器口径不同（轮次的增量里含同窗其他组的 stage 流量），所以先做**字节分解**再谈省钱——
   这一步不需要卡，只需要把分解挂到现有的 `model_bytes` 快照上。

**口径附注**：满窗请求的解码段天生 ~710 token（`prompt + completion = ctx + 1` 严格互补），
所以 `gen` 再大也是空转、`ignore_eos` 在满窗是 no-op；"窗越深聚合越低"里有一部分是**每请求可解码
token 数随窗深线性缩水**，不是引擎变慢。

## 19. 同一个 boot 里两种组形：`4组×2行` 拿到共享也拿到满流水（161 vs 115.8），而墙钟只兑现 34.3（2026-12-02，RC-c8）

§18 留下的问题是"要同时拿到共享与满流水，需要 4 组×2 行 = 8 条序列"。`RC-c8` 就是照这句话跑的：
`win=131000`、`seq='8 4'`、其余与 §18 三臂逐字相同（`bin-pipet@5271617`、`micro=1024`、`TIMING=3`），
于是**同一 boot 的日志里同时有 `seqs=1`（C=4 段）与 `seqs=2`（C=8 段）两个桶**。

| 组形 | 轮数 | period_ms | round_ms | submit | duty | **agg_round** | GB/token | roof% | in_flight |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 组×1 行 | 8252 | 8.67 | 8.64 | 7.38 | 89.3% | 115.8 | 6.35 | **81.4** | 3.0/4 |
| **4 组×2 行** | 8060 | 12.46 | 12.42 | 9.67 | **99.3%** | **161.0** | **3.93** | 68.9 | 3.0/4 |

- **每行的边际成本在流水里是 3.78 ms（+44%），换到 100% 的产出** ⇒ 窗内聚合 **+39%**。这与 §18 整批
  那组 `11.63 ms/行` 不矛盾：**整批窗的一行要重付一遍按行重复的算力（LM head、QSA、DeltaNet），
  流水窗的组只多付自己那半段的调度** —— 同一条"多行贵在哪"的规律，两个形状给出两个斜率。
- **`duty` 从 89.3% 到 99.3%**：2 行档把轮外的缝填平了（每轮 12.42 ms 里 submit 9.67 ms）。
- **`roof` 从 81.4% 掉到 68.9%，是余量不是退化**：每 token 字节少了 38%，同一带宽上限能推更多 token。
  也就是说 131K×8 这个点**还没顶到内存系统**，它顶到的是每轮 `submit` 里那段 host 串行。

**但墙钟不认这笔账**（同一 boot 的阶梯口径）：

| 段 | 墙钟 | agg | tg 分布 | 不均比 |
| --- | --- | --- | --- | --- |
| C=8 @131K | 478.1 s | **34.3** | 5.17 … 19.46 | **3.76×** |
| C=4 @131K | 80.4 s | **101.9** | 27.36 … 27.93 | 1.02× |

差额不在解码窗，在**入场**：`request done` 按类别拆，4 条全新冷流 `prefill_p50=270 s`，
8 条盘上水合流虽然 `tg_p50=27.3`（与窗内账一致），但 `queue_p50=116 s / p90=231 s` ——
预算闸把它们挡在门外，门内的冷流独吞引擎步。**"同刻真在解码的流数"= Σtg/单流 tg ≈ 3**，
而不是 8。所以 §18 那句话要补完：**4 组×2 行买的是窗内速率，窗内速率要变成聚合，得先把
准入与冷 prefill 的排队一起解决。**

**rider 病根改判（代码级）**：`src/engine/lm/pipe.rs:148`

```
let can = prefilling.is_empty() && !self.lent && self.exec.can_pipe();
```

**只要有任何 prompt 在读，分组就被排空**（模块注释同义：groups form only while nothing else
runs），退回 `Worker::step` 的整批步。本臂的混窗步 71 条：`step_ms` p50 **6404**、p90 6879，
每步带 `chunk_tokens=[8192]`（= `--max-batch-tokens`）；其中 `decode_rows ≥ 4` 的 24 条
p50 **6478 ms**，搭车流每步只出 1 token ⇒ **tg ≤ 0.15**。

⇒ §16/§17 归因给深窗 `lend`（专家 VRAM 借给 KV）的"一条快道、其余 0.6-2"，**主因是这个互斥**：
`lend` 是同一件事在专家侧的表现，不是原因。修的位置也不同——不是让 KV 别借，而是让
**prefill 不驱逐分组**（把 prompt 行进专用 slot），或退一步让**每步的 prefill 预算按在解码的
行数收缩**（`--max-batch-tokens` 分档）。前者动调度器（Rust，中-高），后者今天就能试（纯配置）。

**下一份账（本臂正在补）**：`steps=2` 到底是"目标步 + 草稿遍"还是"窗口串到邻组"。计票线已按
`dec_*`/`dft_*` 拆开（`55a10b7`），注意 `--spec-depth-stop 65536` 使深窗**没有草稿遍**，所以
若 `dft_steps=0` 而 `dec_steps=2`，答案就是后者：轮次的字节增量含同窗其他组的 stage 流量，
**6.45 GB 不是每 token 的实付，账要按 `steps` 归一化后再读**。

## 20. 拆开之后：`steps=2` 是"目标步+草稿遍"，但**字节仍按 stage-piece 记账**——6.45 GB 不是每 token 实付（2026-12-02，RE-c54）

把轮次行按步类拆开（`dec_*` 只含目标步）后，同一 boot 的满窗档给出这张判别表：

| `in_flight` | dec_steps | dense/token | exp_dev/token | kv/token |
| --- | --- | --- | --- | --- |
| 0 | 1.00 | 1.67 | 0.37 | 0.05 |
| 1 | 1.00 | 2.67 | 0.72 | 0.10 |
| 2 | 1.00 | 3.69 | 1.06 | 0.16 |
| **3** | 1.00 | **4.69** | **1.46** | 0.21 |
| 整批步（rows=1，同 boot） | 1.00 | **4.69** | **0.36** | 0.20 |

两件事同时成立：

1. **`dec_steps` 恒 1、`dft_steps` 恒 1**：合并的 `steps=2` 里那第二步是 MTP 草稿遍，
   而草稿遍只多记 `dense 0.02 + exp_dev 0.01` GB —— 深窗（`--spec-depth-stop 65536`）下它其实
   **不该出现**，出现说明计数窗口把上一轮的草稿也圈进来了；但它的量级太小，不影响下面的结论。
2. **轮次的字节随 `in_flight` 线性增长，整批步不随**：dense 1.67→4.69、exp_dev 0.37→1.46，
   KV 两边都是 ~0.2。机制在代码里对得上——`pipe_round_close` 只在一步**离开最后一个 stage** 时
   `steps += exited`（`exec/pipe.rs:663`），而 `credit_experts` 是把专家缓存自上次调用以来
   **所有 stage** 的流量一次记进同一条 `Decode`（`exec.rs:5104`）。一条线里两半的基准不同：
   **`dense` 摊在若干 stage-piece 上、`experts` 记的是整轮所有在飞步的**。

⇒ **轮次行不能按"每 token 实付"读**。每 token 的真值是整批那条 **5.30 GB**（4.69 稠密 + 0.36 专家
+ 0.20 KV），§18/§19 里 `GB/round=6.45`、`GB/tok=3.93` 都只能用作**同桶相对比较**。

**换算过来，本机其实很闲**：满窗 C=4（4 组×1 行，周期 11.31 ms、Σtg 89.7）按实付字节算是
每卡每轮搬 `5.30/4 ≈ 1.33 GB` ⇒ **118 GB/s**，而 `src/hw/roofline.rs` 在这台 AC922 上实测的
每卡读带宽是 **894 GB/s** ⇒ **13% 占用**。日志里那个 `decode_mem_roofline_pct=64%` 与字节同源，
同样虚高约 4-5×。

**所以 §18 那句"带宽充裕不成立"要改口**：充裕的是**内存系统**（13% 实占），不充裕的是
**整批窗里每行的重复算力**（rows 1→4 时 step_ms +126%）。§19 的 4 组×2 行用 **+44% 的轮时间
换 +100% 的产出**，正是"把充裕的带宽换成时间"的样子 ⇒ 下一步自然是真的去试 **4 组×3 行**
（C=10 在 131K 下预算正好 1.05M 装得下：`groups_of(10,4,1)=4`、`group_sizes=[3,3,2,2]`）。

**顺带一条与带宽无关的 tg 把手（⑮）**：`--paged-quant-decode` 在 sm_70 + q8_0 cache 上把解码的
KV 读改成**就地 paged**（省掉"每步按 resident 段 gather 到 F16 + 转置 V"）。同 boot off→on：
满窗单流 **32.88 → 34.81（+5.9%）**、C=4 Σtg 90.7 → 93.6。比上游文档的 8K 档（40.4→62.1）小一个
量级，原因就在这台机器的深窗 KV 大头走 **host tier 流式读**：省掉的是本地 gather，省不掉链路。
代价是**非 bitwise**（F32 点积 + online softmax 对 F16 matmul），要走三门禁。

## 21. 流水在风暴期"起不来"是三个否决项，而深窗的 MTP 草稿遍不是计数误差（2026-12-02，源码审计）

§19/§20 说"混窗步把就绪流压成 rider"。这一节把它钉到代码：**流水窗能不能开，由一个合取式决定**——

```rust
// src/engine/lm/pipe.rs:148
let can = prefilling.is_empty() && !self.lent && self.exec.can_pipe();
```

三个否决项各管一段事故，且**没有任何配置出口**：

| 否决项 | 何时为假 | 现场证据 |
| --- | --- | --- |
| `prefilling.is_empty()` | 只要有任何 prompt 在读 | 13:21 boot：`groups=1 chunk_tokens=[8192] decode_rows=8/9 step_ms≈6.4-7.0 s`，整 boot **60/60 带解码步都是混窗步**，`roofline 11.66%` |
| `!self.lent` | 深窗把专家 VRAM 借给 KV（§17 的 `lend`） | `expert cache lent device` 行 + `can` 恒假 |
| `exec.can_pipe()` | 执行器不支持在飞多步 | 本机为真 |

关键结构事实：**prompt 工作根本不进流水**。`pipe.form()` 只吃 `decoding`，prompt 只在整批路径
（`step(decoding, prefilling)`）里读；所以一旦有 prompt 要读，`step_piped` 必须 `pipe_drain`
把在飞步放干、把序列交还 `decoding`、重排状态槽（`pipe.rs:336-362` 的 `copy_states`），
再走整批步。**"批得慢"是错的描述，实况是"没批"**：N 条就绪流和 M 段 prompt 挤进同一个整批步，
每条就绪流**每步只采一次样** ⇒ tg = 1000/step_ms ≈ **0.14-0.16**。

### 由此得出两个修复形状（都不动 executor 的图形状缓存）

1. **轮间穿插纯提示步**（调度层，P2-A 的轻量版）：`pipe_drain` 之后不要立刻把序列留在整批路径，
   而是 `step(&mut Vec::new(), prefilling)` 只读一段 prompt（micro=1024 ⇒ ~2.1 s），
   随后再 `pipe.form` 跑 K 个纯解码轮（K×11.9 ms）。就绪流从"每 6.4 s 采一次"变成
   "每 2.1+K×0.012 s 采 K 次"。K=100 ⇒ 每流 ≈30 tok/s 而不是 0.15。代价：每周期一次 drain+re-form
   的槽位拷贝，以及 prompt 出结果更晚（PP 让路，符合既定原则）。
2. **`--max-batch-tokens` 降档**（纯配置，⑫b）：不改"每步采一次"这个事实，只把步长从 8192 缩到
   2048 ⇒ step_ms 6.4→~1.75 s ⇒ 搭车流 0.16→0.57。它是 1 的下界探针，不是终点。

### ⑰：深窗每轮那一次 MTP 头遍历是**真发生的**，不是统计窗口串了

§20 当时把 `dft_steps=1 / dft_dense≈0.024 GB` 记成"计数把上一轮草稿圈进来了"。审计后改判：

- `src/engine/lm.rs:10315` 深度门把该序列的 `max` 置 0（`src/spec/adaptive.rs:43`：
  `!fixed && depth_stop>0 && n_past>depth_stop`；n_past 单调 ⇒ 该序列此后**永不再产草案**）；
- 但 `src/engine/lm/spec.rs:571-597` 仍**为 order 里每个请求建一个 head group**，差别只在
  `logits: if r.max > 0 { Last } else { None }`——即 `max==0` 的序列照样把自己的行喂进 MTP 头（"吞入"）；
- `spec.rs:605` 的头遍历之后，`spec.rs:610-611` 还把该序列的 residual 写进 `pending`，留给一次不会到来的草稿。

n-gram 兜底有自己的同名门（`src/engine/lm/mtp_ngram.rs:47`），所以深窗下两路都无产物，
**吞入遍历的输出了无人使用**。可省的形式：`order` 过滤掉
`r.max == 0 && !depth_need_take_in`，其中安全性来自深度门的单向性（同配置下 n_past 不回退）。

它的**时间**代价必须实测：字节只有 0.024 GB/轮（约整轮 dense 的 0.5%），但整批/流水的
深窗轮是**延迟受限**而非带宽受限（§20 的 13% 实占），一次额外的头遍历可能是若干 ms 的串行段。
⇒ 判死/判活用一臂即可：同 boot、131K、C=4，`--spec mtp` vs `--spec none` 读 `round_ms`。
（深窗两臂都没有草案加速，差值即纯吞入成本；这与浅窗下 `--spec none` 一定变慢不冲突。）

## 22. 真实流量复核「⑱」：**复活不慢，慢的是准入节奏**——初稿把 upload 跨度误读成复活墙钟（2026-12-02，生产 boot 132123，含自我更正）

> **更正说明**：本节初稿（commit `02d9707`）用「首末 `conv tier: hydrate upload` 的跨度 1239 s ÷ 24,286 MiB
> = 19.6 MiB/s」论证"复活被每步 256 MB 定额卡住"，并把 ⑱ 判成"机会配额"。**该归因已被 `eval/hydratelog.py`
> 的 per-revival 分组否证**：19.6 MiB/s 是**事件时间跨度**，不是复活耗时。保留这段是为了记下口径陷阱——
> **任何"上传速率"都必须先按 revival 分组，再谈墙钟**。

**复活侧的真实账（同一 boot，98 趟 / 11 个 revival 组）**

| 量 | 初稿（误） | 分组后（正） |
| --- | --- | --- |
| 一次复活的墙钟 | "1239 s" | **1–47 s**（组跨度） |
| 引擎拷贝时间 | 隐含"占大头" | **合计 5.8 s**（0.24 ms/block） |
| producer 等待 `take_ms` | 未计 | **0.0 s**（读盘+校验完全不在关键路径） |
| 单趟内部速率 | 3.8 GB/s | 4.2 GB/s（`revivehit.py` 口径） |
| "平均 19.6 MiB/s" | 当作复活速率 | 只是 24 GiB 摊在 1239 s 的**事件密度** |

⇒ §16 的"复活墙钟 = 趟数 × 步周期"在 dev 短窗成立（步周期 36–71 ms，一趟一周期），但**在真实风暴里
趟数根本不是瓶颈**：一条 131K 的复活只用 1–47 s。**H1（`--conv-disk-hydrate-budget 0`）的预期收益因此大幅缩水**，
它至多把单条复活的 1–47 s 压到几秒，动不了这场的 830 s。

**真正的 100 s/条：准入节奏与 revival 组时刻一一对齐**

10 条请求在 t≈10 s 同刻到达（风暴），准入时刻与 revival 组起始**逐条对上**：

| revival 组起始 (s) | 0 | 106 | 206 | 310 | 414 | 465 | 610 | 839 | 942 | 994 | 1235 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 组内字节 (MiB) | 3335 | 1024 | 1024 | 253 | 252 | 1787 | 256 | 7420 | 252 | 506 | 8177 |
| 该时刻准入的深行 | 130838 | 130909 | 130925 | 130935 | 130839 | 130782 | 130865 | 第二轮 4 条 | 130838 | 130935/130925 | 第三轮 4 条 |

对应 `queue_ms` 呈**等差**：0 / 5 / 5 / 5 / 96 / 196 / 302 / 405 / 478 / **601**。
最后一条 601 s 正是 `--resident-window-starve` 的 600 s 守卫——**它不是"多等一会儿"，是等满守卫后越预算强入**，
这条结论保留（与初稿一致）。

**命中/未命中的真实来源（⑱ 结案）**

boot 自述 `conv tier: 28236 blocks 144 states 51.6 GiB on disk (0 missing)` ≈ 13 条 131K 会话的**历史存档**，
所以"命中"不等于"本场算过"：

- 第一轮 admit 10–206 的 6 条 `cached=0`：**tier 里本就没有这些会话** ⇒ 首次冷入，属正常，不是缺陷。
- 第一轮 admit 310–487 的 3 条命中（130935/130839/130782）：读的是**旧存档**。
- `130865` 第一轮 miss（冷算 219 s）→ 第二轮 **hit** ⇒ **冷算后的落盘是有效的**，复活链在真实流量下工作。
- `130782` 第一轮 hit → 第二轮 **miss** ⇒ 唯一真正需要解释的反例，指向**存档被驱逐/覆盖**
  （10 条 131K 同时在内存，CC 只有 `--conv-state-cache-mib 2048`），不是配额。

⇒ **⑱ 从"复活机会配额"改判为"存档可用性 + 驱逐"**，且优先级下降：这场 22 条深请求里只有 1 条
（130782 第二轮）属于"该命中而没命中"，其余 10 条 miss 全是首轮真冷入。

**这场真正的杀手仍是冷 prefill 独占（回到 ⑫/⑭）**

第一轮 10 条的 `done` 全落在 **826–831 s（同窗结束）**，但每条的 `seconds` 从 816 递减到 219，
于是**同一批流内 tg 相差 3.7 倍**：

| 会话 | admit (s) | seconds | tg = 2048/seconds |
| --- | --- | --- | --- |
| 130838 | 10 | 816 | **2.5** |
| 130873 | 15 | 812 | 2.5 |
| 130865 | 611 | 219 | **9.3** |

**越晚进入越快**：早进入的流陪跑了整段冷 prefill（每步只采样一次的 rider 形态），晚进入的赶上的是
已经清空的 prefill 带。聚合 = 10×2048 / 830 = **24.7 tok/s**，而第三轮 C=4 全命中是
4×2048 / 72 = **113.8 tok/s**（4.6×）。

差值全部来自 **prefill 是否占着引擎步**，与复活、与带宽、与 hydrate 定额都无关：
`prefill_seconds` 343–816 s 对 131K 冷入，`toks_per_s_over_span` 93.2。

**由此得到的排序修正**

1. **H1 降级**：`--conv-disk-hydrate-budget 0` 仍值得一臂（它能把单条复活的 1–47 s 压到秒级，
   对**浅存档、多轮追问**的 TTFT 有用），但**不再是"聚合的一半"**。判据也相应改为
   per-revival `span` 与 `queue` 等差是否消失，而不是那个 19.6 MiB/s。
2. **⑱ 结案**：真实流量下只有 1/22 条属"该命中未命中"，指向驱逐；
   可查的一票是 `--conv-state-cache-mib`（现 2048）在 10×131K 同窗下是否够。
3. **⑫/⑭ 升回第一**：冷 prefill 独占引擎步是唯一能同时解释 24.7 vs 113.8、tg 2.5 vs 9.3、
   以及 100 s/条准入节奏的机制。下一臂应当直接量它（`--prefill-slots`、`--admit-gather-ms`、
   `--long-dataflow-async` 三张层 0 票的形状），而不是再碰复活链。

**层 0 清单的两处源码改判（与初稿一致，保留）**

1. `--deterministic-gather-ms` **不是生产票**：clap 上 `requires = "deterministic"`（`serve.rs:1694`），而
   `--deterministic` 含"a request sent while others run waits for them to finish"（并发串行化）+ 重复前缀重读 +
   草稿不自适应 + 拒绝专家 matvec 原地模式 1/2 ⇒ 与多智能体场景正相反。真正的票是
   **`--admit-gather-ms`**（`serve.rs:1710`，默认 0，`conflicts_with = "deterministic"`），
   自述"Unlike --deterministic it **never holds** a request that arrives while others run"，
   自带定价（16 用户 231.5/234.0 → 233.0/236.7；4 用户 110.0/111.7 → 111.5/113.9）。
2. `--resident-window-starve` **不可收紧**：`serve.rs:681-683` 原文"a shorter guard is breached inside the
   wave and the budget stops meaning anything (measured)"，生产 600 s 即推荐值 ⇒ 上一版"收紧到 10–20 s"作废。
   本 boot 的 601 s 越预算行是**该守卫在起作用**，不是它失效。

工具：`eval/revivehit.py`（每臂一行 JSON：`cold_share` / `queue_hit_p50` vs `queue_cold_p50` /
`starve_breaches` / `gap_big_p90` / `toks_per_s_over_span`），`eval/hydrate-budget-arm.sh`（H1 三臂）。
口径提醒：`revivehit.py` 的 `mean_mib_s` 是**事件密度**，判断复活快慢必须用 `hydratelog.py` 的 per-revival `span`。

## 23. 混窗遮蔽的干净对照：同机同窗深，**聚合 5.8 对 75 tok/s**，唯一变量是"有没有冷 prefill 在跑"（2026-12-02，boot 130434 重算）

§22 说"越晚进入越快"，但**次序只是代理变量**。把每条请求的 decode 区间与"其它请求的冷 prefill 区间"
做重叠判定后，真正的自变量浮现出来（`tg` 对**遮蔽**回归，而不是对 admit 回归）。

`legion-4-20261202-130434.log` 恰好提供了教科书对照——**同一 boot、同样 261K 窗深、两轮**：

| 轮 | 进入时刻 (s) | 条数 | 其中冷 prefill 行 | 每条 tg | 聚合 |
| --- | --- | --- | --- | --- | --- |
| 第一轮 | 0 / 1.9 / 46 / 89 / 89 | 5 × 261K | **3 条**（pf 119 / 261 / **449** s） | **1.17 – 1.47** | 5×660 / 569 ≈ **5.8 tok/s** |
| 第二轮 | 581 – 591 | 4 × 261K | **0 条**（pf 全 0.6–0.8 s） | **20.3 – 22.8** | 4×660 / 35 ≈ **75 tok/s** |

**决定性的一行**：第一轮里 `admit 0 / pf_s 0.6 / cached 261440 全命中` 的那条——它自己**一点冷算都没有**，
tg 仍然只有 **1.17**。它不是被自己的 prefill 拖住，是**被同窗另外三条的冷 prefill 拖住**。

于是 ⑫「混窗让路」第一次有了干净的比值（`shade.py` 口径，冷 = `prefill_seconds ≥ 5`）：

| 指标 | 值 |
| --- | --- |
| `tg_warm_shaded_p50`（暖行且与冷算区间重叠） | **1.17** |
| `tg_warm_clean_p50`（暖行且无重叠） | **22.24** |
| **`shading_ratio`** | **19.01** |
| 聚合差（同机同窗深） | 5.8 → 75 tok/s = **13×** |

**这把 §22 的 tg_slope 解释清楚了**：第一轮 5 条几乎同刻进入（0-89 s）、又几乎同刻结束（569-574 s），
所以"tg 随 admit 递增"并不是引擎偏爱晚到的流，而是**早到的流与 pf=449 s 那条的重叠时长更长**。
`tg_slope` 与 `shading_ratio` 量的是同一件事，后者少一层混淆（它不需要 admit 次序，只需要区间重叠）。

**由此定出 ⑫ 的验收线（此前没有）**

> **`tg_warm_shaded_p50` 从 1.17 抬到 ≥ 10**（即 `shading_ratio` 从 19 降到 ≤ 2），
> 且第二轮那种 `tg_warm_clean ≈ 22` 不得被牺牲。

任何票——`--prefill-slots`、`--admit-gather-ms`、`--long-dataflow-async`、以及二开的 `lend`/`micro_for` 族——
只要读不出这个数，就**不算修好混窗**；反过来，聚合从 5.8 到 75 的空间是**现成的 13×**，
不需要砍任何字节。这也解释了为什么 §22 里 24.7 对 113.8 的差距"与带宽无关"。

**样本口径的诚实记账**

- `130434` 的 `warm_shaded_n` 只有 **1**（比值靠单条 + 第二轮 4 条干净对照撑起），方向极强但样本极小；
  其余历史 boot（`132123` / `124847` / `141058`）的 `warm_shaded_n = 0`——它们的暖行与冷行**区间不重叠**
  （冷行先跑完、暖行后到），所以读不出遮蔽。⇒ **遮蔽是"同刻混窗"才有的病**，
  夹具必须让暖行与冷行**同时在窗**，否则测到的是排队而不是遮蔽（正在跑的 `storm-shape-arm.sh` 就是这个夹具）。
- 因此 `shade.py` 要作为臂判据固化进 `revivehit.py`（批后提交），单靠 `tg_ratio` 会把"排队串行"误判成"混窗遮蔽"。

## 24. 风暴臂首批实测：**tg = 1000/轮时、PP = chunk × tg**——聚合与 prefill 是同一个 Dial 的两端（2026-12-02，`storm-shape-arm.sh` 8×131K 全冷）

夹具：`N=8`、`WIN=131000`、`GEN=2048`、每臂**全新空 conv-tier**（同种子 ⇒ 唯一变量是被测旗标）、`LD_TIMING=2`。
首批三臂（`legion-4-20261202-145145` / `-150652` / `-152357`）：

| 臂 | 增量 | `tg_min` | `tg_max` | `tg_ratio` | 聚合 tok/s | `wall_p50` | `starve` | 判 |
|---|---|--:|--:|--:|--:|--:|--:|---|
| SS-base | — | 2.40 | 3.98 | 1.66 | **19.1** | 850.1 | 0 | 基线 |
| SS-ps2 | `--prefill-slots 2` | 1.81 | 5.66 | 3.13 | **16.4** | 827.8 | 1 | **判负**（公平与聚合双输） |
| SS-gather | `--admit-gather-ms 5` | 2.24 | 3.59 | 1.60 | 待读 | 908.6 | 0 | 判负（wall +6.9%，公平无改善） |

**先修一个指标**。`toks_per_s_over_span` 用"各行**收尾**时刻的跨度"做分母，而风暴的签名恰恰是八行在
4.8 s 内同时收尾 ⇒ 它打印 3421 tok/s，量的是收尾次序而不是吞吐。`revivehit.py` 补两个真分母：
`agg_tok_s_life`（最早到达到最晚完成，把排队算在引擎账上）与 `agg_tok_s_decode`（首个 token 到最后完成）。
SS-base = 16384 tok / 854 s = **19.1 tok/s**，与 8×2.4 的自洽校核一致。

**聚合 19 对暖路 75-100 的差不是玄学，是一条等式**。同 boot 里三条独立读数互锁：

1. `step timing`：135 个带 prompt 的步，`step_ms` 中位 **6600**，`chunk_tokens` 中位 **9212** ⇒ prefill 有效速率 **1396 tok/s**；
2. 每行 `decode_tok_s` 与它的解码窗口相乘恰为 2047 ⇒ 行 1 = 2047/778.6 = **2.63 tok/s**；
3. 6600 ms / 2.63 步时比 = **每步 17 次推进**，而 9212/17 = **542 token ≈ `PREFILL_CHUNK = 512`**（`lm.rs:127`）。

⇒ **风暴期一条就绪流的推进粒度是"每个 micro-chunk 轮一次"，不是"每个引擎步一次"**（此处更正 §21 末尾
`tg = 1000/step_ms ≈ 0.15` 的口径——它把 17 倍的推进漏掉了；`logged_steps=40448` 对 135 个 prompt 步也印证了轮远多于步）。
于是两个量被同一根轴绑死：

```
round_ms  =  a + b · chunk          a ≈ 40 ms（一轮稠密权重 4.69 GB @ 135 GB/s 的地板）  b ≈ 0.567 ms/token
tg        =  1000 / round_ms
PP        =  chunk × tg
```

`b` 来自对 135 步的最小二乘（`step_ms = 1145 + 0.567·sumch`，残差中位 11%），`a` 来自暖路纯解码轮的实测
（`decode step timing` 在 boot 130434：`rows=1 step_ms=39.1/93.1`，`dense_gb=4.69`，`decode_model_gb_s≈135`）。
**这条律的可判定性极强**：`--prefill-chunk` 单变量扫描应当精确命中下表（chunk 512 = 现档）。

| chunk | 预测 `tg` | 预测 `PP` | 4 行聚合 |
|--:|--:|--:|--:|
| 512（现） | 3.0 | 1552 | 12 |
| 256 | 5.4 | 1384（−11%） | 22 |
| 128 | 8.9 | 1135（−27%） | 36 |
| 64 | 13.1 | 839（−46%） | 52 |
| 0（纯解码轮） | 25 | — | — |

**这按"decode 优先、PP 让路"的既定原则是可执行的**，且与 §21 的"轮间穿插纯解码轮"是同一件事的连续版本：
不需要新机制，需要的是**把 chunk 交给一个能读窗深与在流行数的控制器**，而不是钉在 512。

**但有一处必须先证伪**：`b` 也可能不是"每 token"而是"每轮"的伪斜率。若每轮的专家表读量已饱和
（512 token × top-k 8 在 256 专家/层上的覆盖 ≈ 99.99%），则 `round_ms ≈ 常数`，
上表全部作废，`--prefill-chunk` 只是把 PP 抬高而 `tg` 不动。**一臂即可判生死**：`--prefill-chunk 1024`。
轮时若几乎不变 ⇒ 饱和（红利在 PP，聚合无救，必须回到"减少每轮的专家字节"= 驻留率）；
轮时若翻倍 ⇒ `b` 为真，上表成立，chunk 就是那个 Dial。

**首次同框的两段定价**（同一 boot 的 `request done`）

| 段 | roofline | 设备侧 GB/s | link GB/s |
|---|--:|--:|--:|
| prefill | **11.1%** | 100 | 71 |
| decode | **63.6%** | 569 | 36 |

⇒ prefill 那半边**九成算力在围观**，只吃 100 GB/s；decode 这半边已贴到 roofline 的 64%。
所以"加卡/加算力"救不了风暴期，能救的只有 (i) 每轮的专家字节（驻留率、hit_rate 0.914 但 `swaps=111809`）
与 (ii) 轮的形状（chunk）。这与姊妹机"expert product 61%"是同一笔账的两个币种。

**风暴期流水路径整体缺席**（`can` 门的直接验证）：整 boot `piped round timing` **0 行**、
`decode step timing` **0 行**（后者因所有推进都发生在带 prompt 的步里，见上面的粒度推导）。
`pipe.rs:148` 的 `prefilling.is_empty()` 在风暴期恒假，与 §21 一致。

**下一步（臂序）**

1. `--prefill-chunk 1024` 单臂——判 `b` 是每 token 还是伪斜率（上面的生死判）。
2. 视 1 的结论扫 `256/128`，或转攻"每轮专家字节"（`--prefill-keep-cache` 提高 lend 期驻留）。
3. `--prompt-step-stats` 已固化进 `storm-shape-arm.sh` 的 `PROBE`（自述 no effect on what runs），
   用它把 `a ≈ 40 ms` 拆成 `prepare/inputs/launched/synced/output`——**这是树上从未跑过的读数**。

**与 §459.30 并读（同一个模型的两个币种，必须接上）**

§459.30 用 1497 条跨 boot 样本回归出 `R² ≤ 0.26`，并给出两条分岔：带 8192-chunk 的步搬 **744 GB @ 106 GB/s**
（字节受限），只有 1024-chunk 的步搬 **6.8 GB @ 3.1 GB/s**（等待受限）。本节的上界表只在**前一种币种**里成立，
所以要把两条轴分清楚：

- **恒等式**：`tg = 轮/秒 = PP_rate / P`（P = `--prefill-chunk`，每轮一个 prompt chunk）。
  SS-base 的读数自洽到第三位：`PP 1396 / P 542 = 2.57`，实测行 1 `decode_tok_s = 2.63`。
  旁证：`expert cache ... logged_steps=40448` 对 135 个带 prompt 的步，比值 300 = **每步 18 轮 × 4 stage**
  ⇒ 引擎确实在按 micro-chunk 轮推进解码，§21 的"每步一次"是错的。
- **于是 `P` 只在一个前提下是 tg 的 Dial**：一轮的代价必须是 `a_r + b_r·P` 且 `a_r`（轮内固定段，
  一轮稠密权重 4.69 GB @ 135 GB/s ≈ 35-40 ms）显著大于 `b_r·P` 的可摊薄部分。
  若一轮的专家读量已经饱和（512×top-k 8 = 4096 次抽取对 256 专家/层 ≈ 全覆盖），
  则 `round_ms` 与 `P` 无关 ⇒ **减小 P 只把 PP 打下来，tg 原地不动**，本节上表作废。
- **而 §459.30 的"小步 2.5-3.1 s 只搬 6.8 GB"是第三种东西**：那不是轮，是**步与步之间的等待**
  （`lend` 映射、`copy_states` 重排、宿主侧 spill——候选见 §459.30 末段）。它同时吃 tg 和 PP，
  且**任何 chunk/starve 形状票都碰不到它**。这才是"九个处方穷尽"的真正原因。

**因此臂序只有一条主线**：先把 `a`（每步固定段）拆成 `prepare/inputs/launched/synced/output` 五段并归名，
再谈形状。`--prompt-step-stats` 的文档口径正是为这一问写的
（"one chunk ~2.5-3 s slower than the others, whether its graph was built or kept"），
而它在树上从未跑过一次。`PROBE` 已固化进每个臂；`SS-chunk1024` 作为 `b_r`/`a_r` 的分岔判据并跑。

**为什么 §459.30 的 `rider tg = 0.15` 与本节的 `2.63` 差了 17 倍：引擎版本，不是工况**

`RUST_LOG=legion::engine::lm::host_time=debug` 在 11-27 的三个 boot 里跑过，拿来对表正好是一次干净的版本对照：

| boot | 引擎 | 深行 | 每步步长 | `tg p50` | 每步推进次数 = `tg × step_ms` |
|---|---|--:|--:|--:|--:|
| `legion-4-20261127-223942` | `92730e0` | 8 × 123K | 6.6 s（`exec_us` 5426） | **0.15** | **1.0** |
| `legion-4-20261202-145145`（SS-base） | `f63f3aa` | 8 × 131K | 6.6 s（`step_ms` 6600） | **2.63** | **~15-18** |

⇒ 老引擎确实"每个引擎步只推一次"，所以 §459.30 那张 `--max-batch-tokens` 换算表（rider 0.16→0.38）
在它自己的版本上是对的；**今天的树上 rider 已经跟着 micro-chunk 轮走**，`tg = PP_rate / PREFILL_CHUNK`
（1396/512 = 2.7）。所有按"每步一次"定价的旧账要乘回 15-18 倍再比。

顺带那三个 boot 的 host 相位给出一个至今没写进账的结论：

```
每步 host 相位合计 ≈ 15-26 ms，其中 exec = 3076-5426 ms ⇒ exec 占 99.5%
```

⇒ **步时里没有宿主调度**：`loop/plan/pack/sample/device/finish` 六段加起来不到 1%。
`a`（每步固定段）只能待在 `exec.step()` 内部——图启动、输入填充（H2D/专家 staging）、或设备等待。
这三段正是 `--prompt-step-stats` 的 `prepare / inputs / synced` 划分，也是本批要读的最后一段。

**上一条的归因还未结案，先把两个候选钉在这里**

`92730e0` 的 1 advance/步 与今天的 ~15 都满足 `tg = 轮/秒`，所以差别只在**一个步里有几轮**。
两边的 `step compute buffers tokens=512` 相同（图形状没变），因此差别在"步怎么切"：

- **候选一（形状）**：现网 argv 里有 `--long-dataflow --long-dataflow-peer`，而 `LongPrompts::dataflow`
  的注释写的是 "Run a step's micro-chunks **without rounds**"（`lm.rs:1584`）。若 dataflow 路径把轮
  合并掉，11-27 的 1/步 就是它的读数，今天的 15/步 说明它**没生效或被后续改动覆盖**。
- **候选二（版本）**：`92730e0 → f63f3aa` 之间 `set_pipeline_riders` 的调用条件变了
  （`riders = big && n_stages > 1 && kv_ring().is_none()`，`lm.rs:9721`）。名字自初始提交就在，
  但条件与 `big` 的定义都可能动过。

**判法（不用新臂）**：`git log -p` 比这两棵树里 `lm.rs:9700-9740` 与 `exec.rs::step` 的轮循环；
或在下一批里加一臂 `--long-dataflow` 的反面（`--long-dataflow false`，若旗标可关）。
**在此之前，任何引用 `tg = 1/step_ms` 或 `tg = PP/512` 的换算表都必须带版本号。**

## 25. 一个方程收编所有实测：**tg 上限 = 链路速率 ÷ 每 token 跨链字节**，其余都是它的两项系数（2026-12-02，§458.3 + 本批 + 暖路三处数据合读）

三处独立数据给出同一组常数（4 卡 0/1/3/4，`bin-hol`）：

| 量 | 符号 | 实测出处 | 值 |
|---|---|---|--:|
| 跨链有效速率 | `BW` | 混窗步 `model_gb_s` 100-109；暖路解码 135-152 | **≈ 103-141 GB/s** |
| 每 decode token 权重字节 | `D` | §458.3（392 专家 × ≈12 MiB）；本 boot `decode step timing` `dense 4.69 + exp 0.38 + kv 0.22` | **≈ 4.7 GB** |
| 专家 VRAM 命中 | `h` | §458.3 ≈ 43%；SS-base boot `hit_rate=0.914`（按步加权，含稠密） | **0.43（专家字节口径）** |
| 每 prompt token 权重字节 | `M` | §458.3 **74-78 MB**（一步 9216 tok = 681 GB ≈ 9 次全表遍历） | **≈ 76 MB** |

于是两条天花板是同一式子的两个代入：

```
tg_ceiling  = BW / ( D · (1 − h) )          解码：只有未命中的那部分要跨链
PP_ceiling  = BW / ( M · (1 − h_M) )        预填充：同理，但 h_M 是"每 chunk 覆盖整表"后的极低有效命中
```

代入：`103 / (4.7 × 0.57) = **38 tok/s**`——与 §458.3 独立给出的 38 完全一致；暖路实测 27.5 是它的 **72%**。
预填充侧：`103 / 0.076 = 1355 tok/s`，与本 boot 回归 `1/b = 1/0.567 ms = **1764**` 同量级
（差值即 `h_M` 与 KV 是否驻留：131K 行的 KV 全在 VRAM，262K 行要再搬 `kv_host`）。

**推论一：所有已实测的正收益都是同一个把手的别名**

| 票 | 名义作用 | 在本式里的真实作用 | 实测 |
|---|---|---|--:|
| `--trim-stage-weights` | 裁每 stage 权重集 | `D↓` ⇒ `tg_ceiling↑` | 131K **+14%** |
| expert-profile 自学件（已产出未上线） | 摆放更准 | `h↑`（同字节多命中） | 待配对 A/B |
| 换 NVFP4 pack | 专家字节 −12% | `D↓`、同预算 `h↑` +13% | 白赚，但需重跑精度链 |
| tier-TQ（V-only） | KV 冷层字节 −24% | `M`/`kv_host` 项 | 预算 deep tg **+2-4%** |

⇒ **"提高驻留/命中率"不是四件事，是一件事**。任何按"机制"分列的清单在报价时都要折回这两个字母。

**推论二：风暴期的 realized tg 远低于 ceiling，缺的是"推进次数/秒"而不是字节**

`tg = advances/s`，而 `advances/s = 轮/秒 = PP_rate / P`（`P` = 一个轮的 prompt token 数）。
本 boot `PP 1396 / tg 2.63` ⇒ `P ≈ 530`。§458.3 的同一形状在 262K 满窗下给 `tg 0.15-0.67`
⇒ `P ≈ 150-900`，方向一致：**窗越深、每轮越贵、推进越少**。
因此深窗并发的手术点只有一个名字：**在不增加字节的前提下增加推进次数/秒**——
也就是 §21 的"轮间穿插纯解码轮"（纯解码轮 ≈ 39-45 ms 且有 `decode step timing` 直接计价）。
`--long-pipeline-micro` 扫参之所以全判负（512 时 pp −3.4×、4096 触发满窗 500），
是因为它动的是 `P` 而不是"每轮是否要带 prompt"：**把 prompt 从解码轮里摘出去**才是那一维。

**推论三（测量纪律，必须先记账）**

- `LEGION_DEBUG_STEP_TIMING=2` 自身把 wall 抬高 **+74%**（§458.4：432.1 → 751.9 s）。
  风暴批四臂**全部**开 2 ⇒ 配对有效，但**绝对值不可与生产比**，也不得写进对外性能表。
  取组成用 2，取速度用 1，两臂同档——本仓库既有纪律，本批照旧。
- 风暴期 `decode-only 步 = 0`（§458.4 独立计数与本 boot 的 0 行 `decode step timing` 互证）。
- `pre` 段（prefill）跑在 **11% roofline / 100 GB/s**，`dec` 段跑在 **64% roofline**：
  半边是内存系统受限，半边已贴算力。所以"再加卡"对两边的边际都接近零。

## 26. 风暴四臂实测 + 轮经济学：**混窗轮的边际带宽成本≈0，所以 tg 钉在 `BW ÷ 每轮字节`，调度改不动它**（2026-12-02，`storm-shape-arm.sh` 8×131K 全冷，`bin-hol` @`f63f3aa`，`LD_TIMING=2`）

批 1（`/data/work/storm-shape-20261202-145135.log`）四臂，同 seed、同 conv-tier 隔离、同 boot 双臂节奏：

| 臂 | 增量 | tg_min / tg_max | ratio | 聚合 tok/s | wall_p50 | 判 |
|---|---|---|--:|--:|--:|---|
| `SS-base` | — | 2.40 / 3.98 | 1.66 | **19.1** | 850.1 | 基线 |
| `SS-ps2` | `--prefill-slots 2` | 1.81 / 5.66 | 3.13 | 16.4 | 827.8 | **判负**（公平性更差，聚合 −14%） |
| `SS-gather` | `--admit-gather-ms 5` | 2.24 / 3.59 | 1.60 | — | 908.6 | **判负**（wall +6.9%） |
| `SS-async` | `--long-dataflow-async` | 1.57 / 2.99 | 1.90 | — | 897.2 | **判负**（tg 地板 −35%，wall +5.5%；暖档"同值"不外推到冷档） |

层 0 的三张纯配置票**全部判负**。§「层 0 风暴整形」这条路线到此关闭，原因在下面这组数里。

### 26.1 一步 = `chunk / 512` 轮，每轮字节 ≈ 46 GB，且与 chunk 无关

`SS-base` 的 135 条 `step timing` 样本（`groups` 分布 2:107 / 1:23 / 3:5，`verify=false` 全样本）：

| chunk tokens | 样本 | step_ms 中位 | model_gb 中位 | 每轮字节 | 每轮耗时 |
|--:|--:|--:|--:|--:|--:|
| 512 | 2 | 1.42 s | 4.4 GB | 4.4 GB | 1.42 s |
| 1018-1024 | 9 | 1.96 s | 6.1 GB | ~3 GB | ~1 s |
| 2075 | 1 | 2.30 s | 187.6 GB | 47 GB | 0.46 s |
| 8192 | 15 | 6.60 s | 668 GB | 41.8 GB | 0.412 s |
| 8957-9216 | 88 | 7.05 s | 740 GB | 41-42 GB | 0.43 s |

`model_gb` 在 chunk≥8192 后**饱和于 736-745 GB**，而轮数与 chunk 成正比 ⇒ 每轮字节是常数（≈46 GB），每轮耗时 = `46 GB / 104 GB/s ≈ 0.44 s`，于是

```
tg = 轮/秒 = BW / 每轮字节 ≈ 103 / 44 ≈ 2.4        ← 与 SS-base tg_min 2.40 逐位对上
PP = chunk × tg                                      ← 9216 × 0.151 ≈ 1396 tok/s，与拟合斜率同量级
```

这解释了 §24 的恒等式为什么在所有臂上都成立：**tg 与 chunk、groups、slots、gather 全都无关**，只与"每轮跨链字节"和"跨链速率"有关。四个配置臂的 tg_min 全部落在 1.6-2.4，就是这个式子。

### 26.2 守恒：混窗轮里解码行的边际字节≈0 ⇒ 穿插纯解码轮在"缓存被借走"时不赚

两条独立实测：

- 单行纯解码步（boot 131906/131907，n=2302，`rows=1 verify=false`）：**28.1 ms、5.3 GB**，`decode_link_gb_s` 中位 1.1 GB/s ⇒ 专家绝大多数命中 VRAM，几乎不跨链。
- 风暴混窗轮：46 GB，其中 8 条深窗行按 8×5.3 = 42 GB 计价、512 个 prefill token 按 512×74 MB = 38 GB 计价，**相加 80 GB，实测只有 46 GB**。

⇒ 混窗轮的字节数 ≈ prefill 扫描集与各行专家集的**并集**而非和：prefill 的 512 token 已经把该层绝大多数专家拉过链，解码行 riding 在其中**边际成本接近零**。

由此对 `LEGION_DECODE_INTERLEAVE`（本仓 `117fbe8`，每步预填充后穿插 N 个纯解码步）给出**可证伪的两分支预测**：

| 前提 | 每轮字节 | 预期 |
|---|--:|---|
| 专家缓存**被借走**（`self.lent`，深窗风暴的实际态） | 纯解码轮 ≈ 42 GB ≈ 预填充轮 | tg **不变**（墙钟 +N×0.4 s，PP 等比掉） |
| 专家缓存**未借走**（VRAM 驻留命中） | 纯解码轮 ≈ 5 GB | tg **×(16+N)/16 近似乘算**，PP 仅让出穿插时间 |

两分支的区别只在**一个变量**上：`lend`。所以 §「层 2 rider 病根」的正确表述不是"轮不轮转"，而是：

> **深窗 tg 的乘算开关是"专家缓存是否被借给 KV"，不是调度器选窗偏置。**

`slo`/`can`/`micro_for` 都只是在借走之后被动退化；把 KV 的 VRAM 需求从"借专家缓存"改成"走 host tier 流式"，才让穿插票变成正资产。这同时给出了一个**必须先测的前置量**：不借专家缓存时，4×131K 的 KV 需要 4×5.2 = 21 GiB VRAM，而每卡只有 16 GB——所以"完全不借"在 4 卡满窗上不成立，可做的是**只借一半**（保留高频专家 + 借出剩余），或把借出量按 `--resident-window-budget` 显式配平。

### 26.3 新增量具：POWER9 NEST 计数器直接测跨链/DRAM 速率（`/data/work/bwprobe.c` + `perf stat -a -I 1000 -e nest_mba*_imc/PM_MBA*_READ_BYTES/`）

机器有全套 nest PMU：`nest_mba0-7_imc`（内存总线，读写字节）、`nest_mcs01/23_imc`（每通道 128B/64B 派发）、`nest_nvlink0-5_imc`（**每卡** NVLink/C2C，含 `PM_NTL0_TX_DATA_FLIT`）。风暴期 5 s 采样的原始读数（8 个 MBA 实例求和）：

```
418 419 173 307 420 420 306 172  (×10^6 units/s)  = 2.64e9 units/s，MBA 时钟 5.34 GHz
```

`units` 的标定未完成（128 B 口径给出 337 GB/s，超屋顶；字节口径给出 2.6 GB/s，明显偏低）。**在标定好之前，任何"我们离 DRAM 屋顶还有多远"的结论都不许写**。标定方法：`bwprobe`（已知 GB/s 的流式读）与计数器同框跑一次，同时按 `numactl --membind=0 / =8 / --interleave=0,8` 三档分辨每插槽屋顶与跨插槽代价。

### 26.4 悬着的只有一个问题：103 GB/s 是**屋顶**还是**投送速率**

同一批步样本里两个数不能同时是"字节总量"，必须先分清口径：

| 计数 | 中位 | 若按"全部读字节"解释 | 若按"跨链字节"解释 |
|---|--:|---|---|
| `model_gb_s` | 103-105 GB/s | 聚合带宽 = 4 卡 × 26 GB/s | — |
| `decode_link_gb_s` / 混窗 `link_gb_s` | 71-79 GB/s | — | 跨链带宽 = 4 卡 × 18 GB/s |

AC922 每卡 C2C 是 2 条 NVLink2 端口（`nvidia-smi nvlink -s`：6 端口 × 25 GB/s，其中 2 端口接处理器），单向名义 50 GB/s、实测可用通常 24-40 GB/s。于是两种解释分别给出利用率 **52%** 或 **75%**——**都还没到墙**，但差着 1.3-2×，这正是"还有没有空间"的全部答案所在。

判据不需要猜：`eval/nest-sample.sh` 用 `nest_mba*_imc/PM_MBA*_READ_BYTES/` 直接读处理器侧 DRAM 读字节，`nest_nvlink*_imc/PM_NTL{0..}_TX_DATA_FLIT/` 读**每卡**链路 flit；`/data/work/bwprobe` 在车道空档给出已知速率做单位标定（同时按 `--membind=0 / =8 / --interleave=0,8` 三档分开每插槽屋顶与跨插槽代价）。两种结局对应两套把手，不重叠：

- **计数器显示 ≥90% 屋顶** ⇒ 唯一把手是"每轮字节"，即驻留率族（`--prefill-keep-cache` 阶梯、未上线的 expert-profile、NVFP4 −12%、tier-TQ 的 V 侧），批3 的 `KC-*` 两臂就是它的斜率。
- **计数器显示 ≤70% 屋顶** ⇒ 是**投送并发**不足（GPU 在等数据而非在搬数据），把手换成预取深度/重叠族（姊妹线的 `STRATA_ADAPT_FETCH=2`、`EXCHANGE_ROTATE`、NUMA 落位），而 §25 的"字节除以带宽"只是它的上界而非工作点。

批3（`eval/storm-ilv-arm.sh`，7 臂 ≈ 110 分钟，`bin-ilv` = `117fbe8`）同时收这两组证据：每臂一份 `*.nest` 时间序列 + 每臂的 `decode step timing`（穿插出来的纯解码行会自动出现，直接给"便宜轮"标价）。

### 26.5 固定段结案：**host 侧不足 10 ms，99% 的步时是 `synced_ms`（等设备）**（2026-12-02，boot `155747` 的 48 条 `prompt step stats`）

批 1 的脚本副本早于 `PROBE` 注入，所以只有批 2 的臂带了 `--prompt-step-stats`。首个有数据的 boot（`SS-chunk256`，tokens 全部 = 1024）：

| 段 | 中位 | p90 | 说明 |
|---|--:|--:|---|
| `prepare_ms`（建图+plan） | 0.0 | 3.0 | 12/48 条 `built=true`，但建图不在此段计时 |
| `inputs_ms` | 1.3 | 2.8 | 输入填充 |
| `launched_ms` | 69.9 | 154.9 | 提交 |
| **`synced_ms`** | **500.5** | 571.8 | **等设备**（max 1347.4） |
| `output_ms` | 0.0 | 3.3 | 取回 |
| `total_ms` | 502.0 | 572.9 | ≈ `synced_ms` |
| `majflt` | 0（合计） | — | `minflt` 27098，无主错误 |

⇒ §24 拟合里那个 `a = 1145 ms` 的"固定段"**不在 host**：它要么已在 GPU 的等待里（`synced_ms`），要么根本是拟合外推的产物。**任何"减 launch/graph 开销"的票就此判死**，把手只剩两类：设备侧算得少（专家乘积本体）或搬得少（每轮字节/命中率）。
同时给出一个可用的换算：一条 1024 token 的孤立 prompt 步 = **502 ms → 2040 tok/s**，而风暴里每 token 实付 793 µs（6.5 s / 8192），差值 1.58× 就是 8 条深窗行同窗时抢走的带宽——与 §25 的方程同号。

### 26.6 更正 26.2：**轮时是"相加"而不是"取大"，而且多行罚是一个台阶、不是每行**（2026-12-02，540 条步样本 + 8.2 万条 `piped round timing`）

把四份日志的 540 条步按 `(轮数, 解码行数)` 分桶（`round = chunk/512`）：

| round | dr | n | step_ms 中位 | GB/轮 | **ms/轮** |
|--:|--:|--:|--:|--:|--:|
| 18 | 0 | 73 | 4598 | 40.9 | **255** |
| 18 | 1 | 67 | 4642 | 41.0 | 258 |
| 18 | 2 | 66 | 6688 | 41.0 | **372** |
| 18 | 3 | 65 | 6997 | 41.0 | 389 |
| 18 | 4 | 68 | 7113 | 41.0 | 395 |
| 18 | 5 | 68 | 7132 | 41.0 | 396 |
| 18 | 6 | 63 | 7116 | 41.1 | 395 |
| 16 | 7 | 69 | 6514 | 41.8 | 407 |

三条硬结论，全部与 26.2 的"并集所以免费"相反：

1. **字节不随行数变**（`GB/轮` 恒 41），但**时间随行数变** ⇒ 行与预填充**不重叠**：§26.2 只对了字节那一半。
2. **多行是一个台阶**：0→1 行只加 3 ms/轮，1→2 行加 **114 ms/轮**，2→6 行合计再加 23 ms/轮。所以"第 2 条并发"贵、第 3-7 条几乎免费 ⇒ 并发数本身不是矛盾，**那个台阶才是**。
3. 台阶的量级指向跨链而非算力：114 ms/轮 ÷ 41 GB/轮 的斜率给出 ~115 GB/s，与 `model_gb_s` 同值；即**第二行的专家读没有被第一行的扫描覆盖**（不同序列路由到不同专家），且没有与预填充的搬运重叠。

对照暖路的 `piped round timing`（同机、流水在跑、无预填充）：**rows=1 → 8.8 ms，rows=2 → 12.6 ms，rows=3 → 14.9 ms**（n=55806/21956/3916）。也就是说**同样的 2 行，流水轮只要 12.6 ms，混窗轮要 372 ms**——差 29×。这把"便宜轮"的价格钉死成一个可验证的量：批 3 的 `IL-*` 臂里穿插出来的每一步都会自带 `decode step timing`，它的 `step_ms` 就是答案；若落在 15-50 ms，穿插的边际收益是 tg ×≈(16+K)/16 而 PP 只让出穿插墙钟；若落在 250-400 ms，则台阶来自别处（行数或 lend 的设备侧串行），穿插票当场作废。

### 26.7 屋顶测出来了：**105 GB/s 是 node0 一个插槽的屋顶，不是机器的屋顶**（2026-12-02，`bwprobe` + `SS-base` 步样本）

先修量具：`bwprobe` 的 worker 循环把遍数写死成 4000，而打印用的是参数，所以第一版把速率**低报了 5 倍**（曾给出 36.6 GB/s）。现在遍数是第三个参数，同机实测：

| 摆放 | 线程 | 区域 | 实测读带宽 |
|---|--:|--:|--:|
| `--cpunodebind=0 --membind=0` | 64 | 8 GiB | **104.3 GB/s** |
| `--cpunodebind=8 --membind=8` | 64 | 8 GiB | **146.0 GB/s** |
| 不绑定 | 16 | 4 GiB | 103.2 GB/s |
| 不绑定 | 64 | 8 GiB | 143.6 GB/s |

两插槽带宽不对称（node0 104 / node8 146），与容量不对称同源（192 GiB 对 262 GiB，通道数不同）。

同批 `SS-base` 的 113 条 `chunk_tokens ≥ 8192` 步：

| 计数 | 中位 | p90 | max |
|---|--:|--:|--:|
| `mem_gb_s` | **105.0** | 163.0 | 164.8 |
| `link_gb_s` | 74.9 | 113.0 | 113.3 |
| `roofline_pct` | 11.7 | 18.2 | 18.4 |

于是 §26.4 的"屋顶 vs 投送"有了明确倾向：**中位 105 恰好等于 node0 的单插槽屋顶，而 p90 163 已经越过它**，`roofline_pct` 只有 12-18%（算力远未饱和）。也就是说机器能吃 ~250 GB/s（两插槽相加），我们大多数时间只用了一个插槽的通道——**这是投送问题，不是屋顶问题**，而它的把手是 NUMA 落位而非调度。

一个必须先排除的反面：加载器**已经**按节点绑线程（`load_io.rs:382` 对每个队列的线程 `bind_thread_memory(nodes)`，注释写明"只有默认策略的线程才绑，`--numa`/numactl 的外部绑定保留"），且 `--numa auto` 自述"每卡线程与锁页缓冲落在自己节点，其余 first-touch"。所以剩下的问题不是"有没有绑"，而是**热点专家页到底落在哪个节点**：若某个 stage 的常驻专家页大量落在另一插槽，它的每窗读就是跨插槽的，聚合被拖到一侧的通道上。判据用批 3 每臂自带的 `*.nest`（`nest_mba{0..7}` 按节点分列 + 上面两张标定表换算成字节），不需要新实验。

另外补一条与穿插臂直接相关的事实：`eval/cheap-rounds.py` 按行数分桶跑 `SS-base` 与 `SS-chunk1024`，**`n_dec` 恒等于 0**——风暴里从来没有出现过纯解码轮（每一步都携带 prompt 行）。这与 §23 的"快道一条 30、其余 0.6-2"是同一件事的两个测法：不是批得慢，是**根本没批**。批 3 的 `IL-k16` 是第一次真的造出这种轮，它的 `decode step timing` 就是那张价目表。

### 26.8 屋顶的权威口径来自仓库自己的实测表：**同插槽 68.5 GB/s/卡，跨插槽只有 46-56**（`src/hw/roofline.rs`，2026-10-19 `hostbw`）

§26.4 卡在"105 GB/s 到底是屋顶还是投送"，`src/hw/roofline.rs:33-46` 里有本机量过的数，不必再猜：

| 口径 | 数值 | 测量方式 |
|---|--:|---|
| 设备侧 HBM 读 | 894 GB/s/卡 | `hostbw` 4 GiB 只读循环，8-16 CTA/SM，best of 5 |
| **host→设备（页在该卡自己的 NUMA 节点）** | **68.5 GB/s/卡** | 锁页内存就地读，各 CTA/块大小同值 |
| **同插槽两卡并发** | **133-135 GB/s** | 即每插槽链路天花板 ~135，不是 2×68.5 |
| **另一插槽的内存** | **46-56 GB/s** | 跨插槽读付 ~0.4 折 |
| 本批 `bwprobe` CPU 侧 | node0 104.3 / node8 146.0 GB/s | 64 线程 8 GiB 流式读（§26.7） |

于是四个数能同时对上：

- 风暴聚合 `mem_gb_s` 中位 **105**，`link_gb_s` 中位 **75**（p90 113）。**每卡 105/4 ≈ 26 GB/s**，只有 own-node 天花板 68.5 的 **38%**，两插槽合计天花板 2×135 = 270 的 **39%**。
- 页缓存实测**两节点几乎均分**（node0 FilePages 130 GiB / node8 138.8 GiB，`Mapped` 各 61.2 GiB，风暴中取样），所以每个 stage 需要的专家页大约一半在另一插槽上，那部分只能跑 46-56 GB/s 档。
- `roofline_pct` 12-18%（对比 894 GB/s 的设备侧屋顶，`bench/bandwidth.rs:171`）⇒ **算力与 HBM 都没到墙**。

**判定：105 GB/s 不是屋顶，是投送**。而且投送不足有一个具体、可测的成因候选——**专家 host 页的 NUMA 归属与读它的卡不一致**：KV host tier 是按 stage 绑节点的（boot 自述 `nodes=[0, 0, 8, 8]`），而专家 host arena 是一整块 mmap，页落点由加载线程决定，运行时按 4 KB 粒度混杂本地/跨插槽。

**便宜的判别臂（批 4，纯旗标，不改码）**：同形状同夹具跑三档 `--numa`——`auto`（现网）、`8`（全部 host 内存压到宽插槽）、`0`（压到窄插槽）。若 tg 随插槽带宽单调（0 < auto < 8，比值应接近 104 : ~120 : 146），就证明工作点在链路/DRAM 投送上，把手是**落位**；若三档同值，才回到"每轮字节"那一族。注意 `--numa 8` 的容量风险：node8 262 GiB，需 \~165 GiB  host 锁页 + 页缓存，先看 boot 是否报 NUMA 分配失败。

**若坐实是落位，二开的形状就明确了**：把专家 host arena **按 stage 的层区间 mbind 到该 stage 的节点**（`src/hw/numa_bind.rs` 已有 `MPOL_BIND` 与 `bind_thread_memory`，缺的是对已有映射的 `mbind(addr,len,policy,nodes)` 与加载后 `move_pages` 的整理）。收益上限：跨插槽那部分从 46-56 抬到 68.5 GB/s，聚合天花板 105 → ~150-180，正打 §25 方程的分母。次选（空间换时间）：热专家在两个节点各留一份副本，但 node0 风暴期只剩 \~6 GiB 空闲，容量上比 mbind 脆弱得多。

### 26.9 口径先钉死：**`roofline_pct` 的分母是一张卡的屋顶，分子是四卡的聚合**（2026-12-02，读 `bench/bandwidth.rs` + `hw/roofline.rs` 定案）

行动路径提的"0.2 对平一笔矛盾的账"可以不做实验就结掉，代码已经给出全部换算：

| 字段 | 定义（源） | 我们的实测中位 |
|---|---|--:|
| `model_gb` / `model_gb_s` | `Phase::total() = device() + host()`（`ggml/model_bytes.rs:177`） | 180 GB/s |
| `mem_gb_s` | `device_gb_s()` = **设备侧读字节 ÷ 相墙钟**，跨全部 stage **聚合** | 105 GB/s |
| `link_gb_s` | `exp_host + kv_host + staged` ÷ 时间（`bench/bandwidth.rs:158`），同样是聚合 | 75 GB/s |
| `roofline_pct` | `device_gb_s / StageRoofline::memory_gb_s × 100`（`engine/lm/bandwidth.rs:34`） | 11.7% |

而 `StageRoofline::of(description, gpus)` 只在**张量并行**时按卡数放大分母（`hw/roofline.rs:64-68`），layer split 下每个 stage 传的是 `gpus = 1`。⇒ **`roofline_pct` 是"四卡聚合的设备侧读速率 ÷ 单卡 894 GB/s"**，不是利用率。换算成诚实口径：

- 聚合 HBM 屋顶 = 4 × 894 = **3576 GB/s**，我们 105 ⇒ **2.9%**；每卡自己那 894 里只用了 26 GB/s。
- 聚合链路屋顶（own-node）= 2 插槽 × 133-135 = **268 GB/s**，我们 link 75 ⇒ **28%**。
- 于是 §26.8 的结论更强也更保守：**两侧都远未到墙**，"每轮字节 × 带宽"只能给 tg 一个上界，不能解释工作点。剩下的未知量是 §25 恒等式里的**忙时占比 d**（GPU 到底有没有在搬），这必须硬件测，不能推。

那条"20.7 GB/token × tg 35.4 = 734 vs 报告 616-624"的矛盾同样自动消解：734 是 `gb`（含 host 字节），620 是 `device_gb`，差 16% 就是链路段，**两个数不同名，本来就不该相等**。纪律仍保留：任何按 69% / 61% 切的百分比在 d 没测出来之前不得写进结论。

配套的两条测量补进批 4：**`--hw-counters --hw-counters-interval-ms 200`**（`cli/serve.rs:1998-2012`，后台线程查 NVML 的 NVLink 字节、PCIe、memory/SM busy，自述不动 GPU）给 d 与 ρ；**`nest_nvlink0_imc` 的 `PM_ATS_TCE_MISS / PM_ATS_NO_TRANS_TCE / PM_ATS_CACHE_RERUN`** 给"72 GiB 专家 mmap 走 4 KB 页"的代价（本机 `THP=[madvise]`、`FileHugePages=0` ⇒ 文件映射确实没有大页）。注意只有 nvlink **实例 0** 在本内核暴露命名事件（`eval/nest-sample.sh` 已改为"sysfs 里有才采"，否则整条 `perf` 报错、样本全废——本轮踩过）。

### 26.10 两处结构性出局 + 一个必须修的实验自伤（2026-12-02 读代码定案）

- **`--glm-*` 全族在我们的几何上不可用**，不是"待重测"：`--glm-parallel-decode` 在载入时就要求"每个路由专家都在内存（无 SSD/host 层）"并拒绝任何 `--kv-host-tokens > 0`（`engine/lm.rs:4505-4515`），我们正是 76 GiB 专家 host 层 + 1.15 M host KV；且 `expert_mv_split` 的类型表是 Maya 的 IQ2_XXS/IQ2_S/IQ3_XXS 与 MTP 头的 Q2_K/Q3_K（`cuda/expert_mv/common.cuh:191`），我们的专家是 Q4_K。⇒ 路径里的 2.2（per-slot ready flag，解药挂在 #747 的 glm 预取上）与 3.3（`--glm-pair-split`）**一并撤下**；3.3 想要的"每 NUMA 各读一半"应由 §26.8 的 **arena 按 stage 层区间 mbind** 承担，那是我们自己的刀，不依赖 glm 路径。
- **`--prefix-cache-interval` 生产不是"未设"**：boot argv 是 `--prefix-cache-states 24 --prefix-cache-interval 8192`。所以这张票的形状变成"8192 → 4096 是否更省引擎步"，且"默认 8 是硬上限"的顾虑不成立（24 已在跑）。
- **专家画像不是"训好了没上线"**：生产 argv 指 `/data/work/expert-profile-legion.bin`，而 `--expert-profile` 的语义是"载入时取首填与各层规模，**运行时看到的路由在退出时写回该文件**"（`cli/serve.rs:315-318`），实测 mtime 随每次 boot 更新（今日 17:31）。真正的旋钮是 `--expert-profile-seed`（热启动热度，默认 16）与两个**placement-only、自述不改输出**的档：`--expert-profile-split-only`、`--expert-split-misses`（后者与 `--expert-profile` 互斥）。
- **由此暴露一个实验自伤**：所有臂共用同一个画像文件 ⇒ **每一臂退出都把它的学习结果传给下一臂的 boot**，臂与臂不独立。本轮的 `IL-base2`（末位对照）正好量这个漂移有多大；批 4 起改成每臂一份从固定种子复制的画像（`--expert-profile /data/work/legion/profile-$arm.bin`），否则任何"跨 boot 配对"都含一个未记账变量。

## 27. 批3 实测：**穿插纯解码轮判负**，价目表到手；nest 显示**两插槽流量完全对称**（2026-12-02，`bin-ilv` @`117fbe8`，`eval/storm-ilv-arm.sh`，8×131K 全冷，`LD_TIMING=2`）

三臂对照（同 boot 协议，每臂一个 boot）：

| 臂 | K | 聚合 decode | 聚合 life | tg min/max | wall p50 | 判 |
|---|--:|--:|--:|---|--:|---|
| `IL-base` | 0 | 20.9 | 19.0 | 2.39 / 3.99 | 853.0 | 基线 |
| `IL-baset0` | 0（插桩关） | 21.0 | 19.1 | 2.40 / 3.98 | — | 与基线同值 ⇒ `K=0` 是干净对照 |
| `IL-k16` | 16 | **16.9** | **15.6** | 1.87 / 3.26 | **942.3** | **判负** |

穿插确实执行了：`IL-k16` 的步行从 143 条涨到 **1167 条**（其中 1024 条是注入的 `decode step timing`）。分桶后是本轮最值钱的一张表（`eval/cheap-rounds.py` 修了一处口径：decode 行带 `step=` 字段，旧正则接不住，所以第一轮把注入步全丢了）：

| 注入轮的行数 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|--:|--:|--:|--:|--:|--:|--:|
| `step_ms` | 31.3 | 49.2 | 72.3 | 97.2 | 127.3 | 151.5 | 184.3 |
| `decode_model_gb` | 5.20 | 5.64 | 6.08 | 6.48 | 6.89 | 7.19 | 7.64 |
| 对照：混窗轮 `ms/轮` | 253 | 372 | 384 | 394 | 393 | 394 | 406 |

三条读法：

1. **注入轮比混窗轮便宜 5-8 倍**（5-7 GB 对 41 GB，31-184 ms 对 253-406 ms），§26 的"字节那一半"是对的；但它**每行加 ~25 ms、每行加 ~0.42 GB**，是随行数线性的，不是"几乎免费"。
2. 于是判负的算术很清楚：1024 个注入轮合计 ≈ **95 s**，与 wall 的涨幅 **+89 s** 同量级——**穿插把墙钟全花掉了，而行的推进没有增加**（输出 token 数由夹具钉死在 8×2048，decode 窗反而从 785 s 涨到 939 s）。机制侧与 §23/§3.1 吻合：`rider` 的语义是"每步只采样一次"，注入的第二个步对同一行不产生第二次推进，只重跑一遍前向。
3. 因此**穿插族（含 `IL-both`）就此关闭**：聚合乘算的唯一把手仍是让行在同一个窗里真被批起来（`lend`/`can`），不是在一个步后面多跑几步。同时给 §26.6 的台阶一个参照：纯解码行的边际是 25 ms/行，混窗轮的边际是 114 ms/行（第二行），**两者不是同一个成本**，说明混窗轮的台阶来自预填充与解码在同一个步里争用，而非解码行自身的字节。

### 27.1 nest 实测：**风暴期两插槽的 DRAM 读流量逐秒相等**（`IL-k16.nest`，n=1061）

`eval/nest-calib.py series` 按 MBA 0-3 / 4-7 分插槽求和（占比与标度无关，绝对值待标）：

```
t=  50s agg 248.8  s0 124.2  s8 124.6   per-mba [39, 39, 14, 30, 40, 39, 31, 13]
t=  60s agg 294.6  s0 147.1  s8 147.5   per-mba [45, 45, 19, 36, 46, 45, 36, 19]
t= 130s agg 284.5  s0 142.4  s8 142.1   per-mba [44, 44, 18, 35, 44, 44, 35, 18]
```

- **s0 与 s8 在每一个采样点都相等**（差 <1%）⇒ `--numa auto` 的落位是均衡的，"一个插槽干活另一个围观"在内存侧**不成立**（用户此前观察到的"GPU1 load 攀升"是计算侧，不是搬运侧）。
- 但两插槽的**屋顶不等**：`lshw` 数出 16 槽位里 **14 根 32 GiB DDM 在位、2 槽空**（`/0/2/2`、`/0/2/7`），node0 = 192 GiB = **6 根**、node8 = 262 GiB = **8 根**；CPU 侧标定 104.3 对 146.0 GB/s，比值 0.71 ≈ 6:8 的通道比。**流量对称 + 屋顶不对称 ⇒ node0 先饱和**，聚合被窄插槽钉住。
- **这是一张硬件票、不是软件票**：把 node8 的 2 根 DDM 换到 node0 的空槽（8+8 对称），DRAM 侧天花板从 104+146 抬到 2×146（+40% 的短板侧）。需要用户在停机窗口动手，软件侧无法绕过（`--numa off` 只能让 OS 乱摆，批4 有这一臂作对照）。
- MBA 的**标度仍未定**：按 128 B/单位，风暴峰值给出每插槽 147 GB/s，**超过 node0 CPU 侧量到的 104** ⇒ 要么标度小于 128 B，要么 MBA 还计了 GPU 经 C2C 的 host 读（后者正是要区分的"CPU 读 vs GPU DMA 读"）。批4 的 `calib4-*` 三档用修好的采样器重标，一次说清。

## 28. 上游 bump 清点（2026-12-02，`7e63d6f2..0d7ee416`，8 commits / 82 files / +3596 −481）

合并本身只有一处文本冲突（`src/engine/lm.rs` 双方在同一位置各加一块：我们的 conv-tier 启动块、上游的 prompt-grid fold 块），两块都保留；语法门（`rustfmt --edition 2024`）与"双方都改过的 9 个文件"的重复符号扫描都干净。合并提交 = `7c4ac00e`，服务器 ref = `decode-timing-dev4`（批4 正在用 `dev3`，不与之抢树）。

**先更正一条记账**：`40b77641`（lend 槽 VRAM 交还池）、`e3884b20`（`--prompt-step-grid`）、`b4d11afa`（`--paged-quant-decode`）、`2775d74a`（`--undeclared-tool-calls call`）**都已经是 `bin-hol @f63f3aa` 的祖先**——它们属于上一次同步，不是这次 bump 带来的。生产二进制 `serve --help` 里 `--prompt-step-grid` / `--paged-quant-decode` / `--legion-router` 三个都在。所以这几张票**不需要等新构建**，可以直接在现网形状上验。

**逐 commit 与本机的关系**

| commit | 内容 | 对本机 |
| --- | --- | --- |
| `d4785860` | 失败的 host/SSD 读**不再留下"命名了它并不持有的专家"的 RAM 槽**；reader 线程在 spawn 失败时回收；**host RAM 准入改为取 /proc/meminfo 与 cgroup 限额的较小者** | **要**。第一部分是 host-tier/lookup-table 的槽状态卫生，正是我们深窗命中率与"复活后 hit_rate 爬升"这段的可信度基础；cgroup 部分本机无效（`memory/memory.limit_in_bytes` = 9223372036854710272，cpuset 全开） |
| `b2a38284` | Web UI 保留被截断的回答并说明原因；流正常收尾 | **要**（前端票）：对应用户报的"token 截断"体验，我们已用 `--default-max-tokens 32768` 兜住服务端，这里补的是 UI 侧的可见性 |
| `a61826d9` | `--deterministic` 拒绝它无法复现的设置；wave tie 按整条请求排序 | **要**（门禁工具）：它把"同刻并发的行共享步、步形改变求和"这件事从隐含变成显式拒绝，正是我们三门禁需要的护栏 |
| `ca8499fe` | `--legion-router` 下把一个 prompt 超长的尾段并入前一个 grid 步 | 待验臂（批5） |
| `3f4b05a0` | Hopper 集群 top-k 守卫 | 不适用（sm_70） |
| `8516ebc3` / `0d7ee416` / `fcf9b86f` | Gemma 4 verify / GLM decode MoE / README | 不适用（非我们的模型） |

**`--paged-quant-decode` 判为对本机无效（两条独立理由，不必占臂）**

1. 它是 `Arch::paged_for` **默认实现**里的加项（`src/model/core/arch.rs:282`：`self.paged(m, kv) || m.paged_decode(kv, groups)`），而 qwen4 覆盖了这个钩子（`src/model/qwen4.rs:2726`），**整条重写里不看 `paged_decode`**。开关只被 `Model::paged_default`（`src/model/core.rs:2094`）那条 Auto 规则用到，QSA 模型不走它。
2. 我们的形状本来就在页式道上：`QsaParams::layer` 以 `ratios[il] > 0` 判稀疏（`src/model/qwen4.rs:254`），启动自述的比值分布是 `8:36 / 16:12`（48 层全覆盖、无 0 ⇒ 没有 dense 注意力层），于是 `paged_for` 的 `layers_ok` 对 q8_0 直接成立（`qsa_attn::reads_types` 在**所有** GPU 上接受 q8_0/q4_0，`src/model/qwen4/qsa_attn.rs:1040`）。上游那句"sm_70 上头一页 gather 整段上下文"讲的是**MTP 头的稠密注意力池**，而它已被 #263 处理成 F16 池走页式（`src/model/core/paged.rs:1828-1832`）。

⇒ 上游那张"8K 档 40.4 → 62.1"的价目表**不能搬给我们**：那台是 sm_75 的稠密注意力模型，每步真的在付"拷贝整段到 F16 + 转置 V"。我们的 QSA 层每步只读 top-k 池，深窗 tg 随上下文下降的主项在专家投送与链路，不在这条 gather 上。

## 29. 轮转窗的否决项只有一个真的在起作用；把注意力从"修 lend"移到"每步字节"（2026-12-02，源码审计 + 批3 一臂作废）

### 29.1 `can` 的三个否决项里，`lend` 被 `prefilling` 吞掉

`src/engine/lm/pipe.rs:148` 起：

```
let can = prefilling.is_empty() && !self.lent && self.exec.can_pipe();
```

而 `can_pipe()` 自己还有一条 `!experts.is_lent()`（`src/model/core/exec/pipe.rs:165-170`）。关键是生命周期：`self.lent` 只在 `lend_cache()`（`src/engine/lm.rs:9137`）置真，主循环顶部 `if self.lent && prefilling.is_empty() { self.restore_cache() }`（`src/engine/lm.rs:7457`）立刻在"没有 prompt 在读"的那一刻归还（`self.lent = false`，`:9230`）。⇒ **`self.lent == true` 蕴含 `prefilling` 非空**，第二条否决项在第一条面前没有独立作用。

所以"深窗把专家 VRAM 借给 KV ⇒ 轮转窗起不来 ⇒ 其余流降级 rider"这条归因链要改成：

- **真正的规则是设计本身**："groups 只在没有 prompt 在读时成形"（`src/engine/lm/pipe.rs` 模块文档；`src/engine/lm.rs:10760` 注释同样写明）。
- 于是风暴期聚合塌方**不是 lend 造成的**，是"只要有一条 prompt 在读，就没有轮转窗"；rider 是这个规则的后果，不是独立的病。
- 推论：**改 `lend` 不会解锁任何窗**；能解锁窗的是"让 prompt 在读的时间变短"，或"允许 prefill 与 groups 共存"（后者要动每组的图形状与每步专家税，正是 §26/§27 定价过的 41 GB 对 5-7 GB 之差）。

### 29.2 因此 tg 方程里唯一还没用力的旋钮是**每步字节**，而它等于 chunk 尺寸

字节方程（§25）说 `tg = BW ÷ 每 token 跨链字节`；§26 说混窗轮 ≈ 41 GB、纯解码轮 ≈ 5-7 GB（§27.1 表），差值就是一个 prompt chunk 把该步路由到的专家全集扫一遍。于是"每 131K 冷入需要多少步"直接决定风暴长度：

- 认证形状 `micro=1024`：实测 `long_mib=[510,527,527,527]`（步缓冲随 chunk 线性），`free_mib=[2014,1362,1359,1367]`。
- §4.53.6 已量过斜率：`1024 → 4096` 在 131K 上给深窗墙钟 −55%、深窗 tg **+69%**、`prefill_model_gb` ÷3.68、短请求 ttft −83.7%。
- 4096 在满窗死（UM 回退路径 + 500），3072 也炸；**2048 从未定价**，而算术说它装得下（≈1040 MiB ≤ 最紧卡 1359）。
- ⇒ 批5 就干这一件事：`B5-m1024 / B5-m2048 / B5-m2048nr / B5-bump`，形状 = 真·满窗 261,893 × 4，且每臂 boot 内加混流侵入探针（§459.38）。

### 29.3 `IL-k16t0` 作废 + 一条只在拆解路径上出现过的签名

`IL-k16t0`（K=16、`LD_TIMING=0`）的 `ladder.jsonl` 是 `wall 806.6 / agg 0.0 / tg_all [] / errs 8`：**8 条请求全错，不是"没测到深窗"**。日志里唯一一次硬错误在 `10:01:08.99Z`（=18:01:08 CST，客户端已在 18:00:29 离场）：

```
CUDA error: an illegal memory access was encountered
  current device: 3, in function ~ggml_backend_cuda_buffer_context at .../ggml-cuda.cu:776
  cudaFree(dev_ptr)
```

随后 2033 条 `conv tier: d2h error 700` 全是同一 sticky error 的下游。**范围核实**：`/data/work/legion/logs/legion-4-*.log` 与全部臂日志里，`illegal memory access` 只出现在这一个 boot（其余 = 0），而它正是带我们自研 `LEGION_DECODE_INTERLEAVE=16` 的那一臂。⇒ 记账为"穿插族自带、拆解期触发的一次非法释放"，随该族一起关闭；但它提示一条纪律：**带在飞 prompt 步时 `lane stop` 的拆解路径只被这一臂污染过**，生产反复重启至今无此签名，后续任何新臂若在 stop 时报 700，先怀疑臂自己的补丁而不是引擎。

### 29.4 自适应不是安全阀：`micro_for` 只看步形、不看 VRAM（这条堵死"恢复默认就能自动降块"的想法）

`src/engine/lm.rs:1716`：

```
pub fn micro_for(&self, tokens: usize, stages: usize) -> usize {
    if self.micro_per_stage <= 0.0 || stages < 2 { return self.micro; }
    let want = (tokens / (self.micro_per_stage * stages)).ceil();
    want.next_multiple_of(256).clamp(MIN_MICRO.min(self.micro), self.micro)
}
```

- 它是**步长的函数**，不含任何空闲 VRAM 项 ⇒ 恢复默认（`micro 4096 / per_stage 2.0 / MIN_MICRO 2048`）不会在满窗几何自动退回安全块；它只会把每步切成 `tokens/(2×4)`。要安全，只能显式给定值——**批5 用 `LD_MICRO` 显式定价 1024/2048 是对的**。
- 同一处文档给出上游自己的字节方程表述（`src/engine/lm.rs:1727-1730`）："a short last micro-chunk still stages about every routed expert of its layers（123K over 2 GPUs: 30×4096 tokens, then 312 tokens for ~0.6 s；equal ones read the same prompt in 31 rounds of ~4000）"。**每步的专家搬运有一个与 token 数无关的大常数项**，这正是 §26"混窗轮 41 GB 恒定"的上游版本，也说明 `--long-micro-even` 这类"抹平最后一步"的票在我们这个块/长比（1024 对 261,893 ≈ 1/256）下收益不足 1%，不排臂。

## 30. "单 stage 限定"一族：两台机器之间的红利，被一行 `stages == 1` 挡在我们门外（2026-12-02，源码审计 + 已落默认关的探针补丁）

上游 #37/#1183 的一族机制都写着 `layout.stages.len() == 1`。它们不是"多卡不行"的物理结论，而是**定价机器的形状**（DGX Spark / GB10 = 单卡共享内存）。逐条对本院 4-stage layer split：

| 位置 | 机制 | 单 stage 限定对我们意味着 | 是否输出无关 |
| --- | --- | --- | --- |
| `src/engine/lm.rs:4460/4465` | **`route_gate`**：prompt 步只拷本步 token 路由到的专家，而不是该层每个未缓存专家 | 我们每步都在拷全集 ⇒ §26 的**混窗轮 41 GB** 的直接来源。模块文档给了比例：Qwen3.8-Flash-Next 在 2K token 的一步里约 **42%** 的专家没被任何 token 选中、8K 约 **29%**（`src/residency/route_gate.rs:1-10`） | **是**（原文："the output does not change"） |
| `src/engine/lm.rs:1695` | 短 prompt 的 keeping lend 依赖 route-gated 步 | 同上，一并解锁 | 是 |
| `src/engine/lm.rs:5821/5828-5830` | `lend_need` / `lend_spread_upto`（**保留一部分 VRAM 槽**、只借下得动的部分；`LEGION_DEBUG_WHOLE_KEEP` 是它的 A/B 开关） | 我们借道时**整层全借** ⇒ 深窗风暴期专家池被清空，复活后 `hit_rate` 要爬 15-20 s 的那段就是它 | 是（`WHOLE_KEEP=0` 自述"output is the same either way"） |
| `src/engine/lm.rs:1054-1056` | `lean_steps`（步形大时少留 prompt 图） | **不适用**：它还要 `shared`（与主机共享内存的集成 GPU），V100 是离散卡；两个条件都不满足，不是单纯放宽 `stages` 能得到 | — |
| `src/engine/lm.rs:4485` | 单 stage 才加的 embedding reserve | 我们本来就该没有，无损失 | — |

**已落地（默认关，逐字节不变）**：`LEGION_DEBUG_GATE_STAGES=1` 解除前两行的 `stages == 1`（`src/residency/route_gate.rs` 新增 `multi_stage()`；`lm.rs` 两处条件 + `short_gate_steps` 增加 `multi` 形参并补了单测）。批5 的 `B5-gate` 臂就是它的第一次实机判别：**若崩/若无变化，说明每 stage 的 gate 行没接通**——那本身就是答案（这条限定的真因是"gated 层要等自己的 router 落地才排拷贝，而流水把 stage 串起来了"，不是字节路径不通）。

### 30.1 另一笔可交易的账：**每卡空闲 VRAM ↔ 少留的 prompt 图 ↔ 更大的 chunk**

现网认证形状的内存账（`*.bootfacts`）：`long_mib=[510,527,527,527]`、`free_mib=[2014,1362,1359,1367]`、`compute_mib=772`、`kv_vram_tokens=251392`。

- 每 stage 默认留 **3 张 prompt 图**（`MIXED_KEPT=3`，`src/model/core/exec.rs:485-489`），每张按 `long_mib` 计 ≈ **1.5 GiB/卡**被步缓冲占住；
- 于是 `micro=4096`（≈2040 MiB/卡）在满窗装不下（§4.53.6 的红利就在这档），`micro=2048`（≈1040）刚好贴边；
- 若允许"只留 1 张 prompt 图"，回收约 **1.0-1.05 GiB/卡** ⇒ **4096 档在满窗变得可评估**，而这正是唯一能大幅砍每步专家字节的旋钮；
- 代价是形状变化时要重建图：实测 `built=true` 的步 `launched_ms 120` 对 `70`（≈ +50 ms/步），而 chunk 变大使**步数减少 4×**，净期望为正。
- 且**输出无关**：引擎自述"a graph not kept is built again, same output"（`src/engine/lm.rs:5168-5173` 的启动自述）。

⇒ 下一刀的正确形状不是"再扫一个调度旗"，而是二开一个 **`--prompt-graphs N`（留图上限）**：它把"VRAM 稀缺"与"每步字节"这两笔账直接连起来；`lean_prompt_graphs` 已经有整段搜索逻辑（`src/engine/lm.rs:1041`），要改的只是让离散多 stage 也能显式设上限，而不是只在"装不下"时才被动收缩。批5 出数后按 `B5-m2048` 的贴边程度决定是否立项。

### 30.2 `--prompt-graphs` 已实现（默认 0 = 现网逐字节不变），批5 直接定价它

- 旗标：`src/cli/serve.rs:1391`（`EngineArgs`）→ `src/engine/lm.rs:1388`（`LmConfig::prompt_graphs`）→ `src/engine/lm.rs:5182` 处 `capped_graphs(cfg.prompt_graphs, 决定值)`（`src/engine/lm.rs:1057`，纯函数 + 单测 `asked_graphs_cap_the_kept_ones`）。
- 语义：**上限**，不是替换——只会在 `lean_prompt_graphs` 已经允许的 3 张往下收（`min(asked.max(1).min(PROMPT_GRAPHS))`），因此 `0` 与旧行为逐字节一致；启动自述新增一行区分原因（`--prompt-graphs` 主动收 vs KV 池装不下被动收）。
- 连带效果（诚实记账）：只留 1 张图会关掉 `prompt_ahead`（`src/model/core/exec/prompt_ahead.rs:54` 的 `keeps_two` 要求 ≥2），即"算着当前 chunk 时预先建下一步图"不再可用；换来的是每卡约 **1.0-1.05 GiB** 空闲，正好是 4096-token 步（≈2 GiB 缓冲）在满窗缺的那一口。
- 判据顺序：**先硬闸**（`spill / http500 / cuda error = 0`，`B5-pg1-4096` 若仍炸，说明绑定的不是留图数而是别的每卡项），再读 `prompt step stats` 的 `built=true` 占比（重建代价的直接计量）与 `long_mib`，最后才读墙钟与聚合。

## 31. 步预算的绑定项是存档间距，不是 batch 旗标；两个 MB 臂在出数前判为等效空转（2026-12-02，批3 健康臂日志 + 源码链 + 一臂作废的复盘）

### 31.1 被污染的那一臂：`--prefill-keep-cache` 的预算必须落在每卡空闲之内

- boot `180111` 的自述：`could not lend the expert cache; long prompts run without staging
  error=... cuMemCreate(staging): out of memory`，随后 **184 次 `cudaMalloc failed`**；
  同形状对照（`IL-base`，boot `165859`）这些签名 **全为 0**。
- 代价实测：30 min 完成 3 条请求，对照 15 min 完成 11 条 ⇒ **约 1/7 的有效吞吐**，
  且 `step_ms` 分布变成 p10=4968 / p50=5787（对照 p10=1265）——它量的是**分配重试回退路径**，不是旗标。
- 结论入两条纪律：① `--prefill-keep-cache` 的任何取值先与 `free_mib` 对齐
  （本形状 boot 后为 `[2013,1362,1359,1367]`，输出头所在 stage 的 `stage_mib` 已到 2077）；
  ② harness 加了可行性硬闸（`/data/work/fw-ladder-gate.sh`：boot 后 20 s 内命中
  `cudaMalloc failed|could not lend|cuMemCreate.*out of memory|error 700` 即放卡退出），
  每臂结束后再计数一次并打印 `VRAMHITS`，使被污染的数不可能被当作结果读。

### 31.2 健康 boot 的 prompt 步是**设备受限**，"发射受限"只属于回退路径

`prompt step stats` 三臂中位（`IL-base` / `IL-k16` / `IL-baset0`，tokens≈1024）：

| 段 | `prepare` | `inputs` | `launched` | `synced` | 步总 | `cpu_ms`（全线程） |
| --- | --- | --- | --- | --- | --- | --- |
| ms | 0.0 | 1.4-1.5 | **62.6-69.8** | **492.8-497.7** | ≈500 | 574-630 |

- `synced − launched ≈ 428-434 ms` ⇒ 步时的 **86% 在等 device**，发射只占 ~70 ms。
- 因此 §26.5 的"99% 的步时是 `synced_ms`"在带 prompt 的步上成立；而我在污染臂上看到的
  `launched_ms≈1600 / cpu_ms≈total_ms`（roofline 0.09%）**不是**健康的"单核发射受限"，
  它是分配失败后的重试形态。**"prefill 受 host 发射限制"这一假设作废**（若它成立，
  `--long-dataflow-async` 应当是主杠杆；现在它只是一张待验的次要票）。

### 31.3 每步 token 数由**存档间距**封顶：`big`/`riders` 由日志反证，`budget` 未绑

健康臂的步形分布（`IL-base`，`step timing` 行的 `chunk_tokens`）：

- 主导形状 `[rider≈1020-1024, lead=8192]` 共 107 条（`groups=2`），另有 14 条 `[8192]`；
  满窗带（131K×8）**不是** 4 行同窗，而是**一读一骑**。
- `rider = 1024 − 4`：`ride = micro − decoding·n_tok`（`src/engine/lm.rs:9830`）反证
  `micro=1024` 生效 ⇒ `riders = big && n_stages>1 && kv_ring().is_none()` 为真 ⇒ **`big = true`**
  （`src/engine/lm.rs:9814`）。
- 于是预算 `budget = long_batch_tokens.max(max_batch_tokens) = max(16384, 8192) = 16384`
  （`src/engine/lm.rs:9805`），且 paged 路径把 `chunk` 置为 `usize::MAX`（`src/engine/lm.rs:9857`）——
  **两个 batch 旗标都不绑**。lead 却停在 8192：唯一的解释是
  `save_cut → chunk_end(seq.saves, n_past, end, ...)`（`src/engine/lm.rs:9915` →
  `src/engine/lm/captures.rs:34`）把 chunk 切到**下一个状态存档点**，而
  `--prefix-cache-interval 8192` 使这些点每 8192 token 一个。
- 推论（本轮对"每步字节"方程的位置修正）：**每步能带多少 prompt token = 存档间距；
  每步要扫多少专家 = micro 尺寸**。所以砍字节的旋钮只有 `--long-pipeline-micro`（批5 的
  `B5-m2048` / `B5-m2048nr`），而改步长的旋钮是 `--prefix-cache-interval`；
  `--max-batch-tokens` / `--long-batch-tokens` 在本形状下**都不是绑定项**。
- 因此原批3 队列里的 `MB-mbt16k` / `MB-lbt32k` 在出数前判为**预期空转**，改跑
  `PI-16k`（`--prefix-cache-interval 16384`，把 lead 放到预算允许的 16384）——
  它同时是唯一会改变 `seq.saves` 间距的速度票，代价是前缀复用粒度变粗（非 bitwise，走三门禁）。
- 注意 `--prefix-cache-states 24` × 8192 = **196K**：在 262144 的认证满窗上，
  存档点本身就到不了尾部；`24 × 16384 = 393K` 才覆盖整窗。这是"间距加倍"在深窗档的**反向红利**，
  也是 `PI-16k` 不该被简单判负的原因。

### 31.4 仪表价格澄清：`LEGION_DEBUG_STEP_TIMING=2` 在本形状上免费

- `IL-base`（timing=2）agg **19.0** / wall 853.0，`IL-baset0`（timing=0）agg **19.1** / wall 848.8
  ⇒ 差 **0.5%**，小于 §459.31 记录的 1.2% boot 间漂移。
- 因此"每步计时 +74%"的旧账不适用于本形状，带仪表的臂可与不带仪表的对照直接比；
  `IL-k16t0` 作废不再构成判读障碍（`IL-k16` 15.6 对 19.0 已经是判负）。

### 31.5 本轮链路与已排定的判据

- 链：批4（硬件计数器定 `d`：步时里设备占多少）→ 批5（`micro` 1024/2048 + bump + `route_gate`
  多 stage + `--prompt-graphs 1`）→ 批7（`KC-0` / `KC-MIX` / `MX-2048` / `LA-async` / `GS` / `PI-16k`）→ 交还生产。
- 每臂读数顺序固定：`VRAMHITS` → `CHUNKS`（步形是否真的变了）→ `GBSTEP`（每步字节）→ `SHAPE`
  （墙钟/聚合）。**若 `CHUNKS` 未变，则该臂的空转由日志自证**，不必再用聚合数字反推。

### 31.6 每步字节的方程（`IL-base` 135 条 `step timing` 的桶式回归 + 装载几何独立验证）

按"该步带的 prompt token 数"分桶（同一 boot，`groups` 为日志值，`model_gb` 为该步的设备读量）：

| tokens/step | n | `step_ms` 中位 | `model_gb` 中位 | **GB / 1k token** | decode 行 |
| --- | --- | --- | --- | --- | --- |
| ≈1019（`[1019]`） | 20 | 1834 | 6.17 | **6.1** | 3 |
| ≈2083 | 1 | 2310 | 190.3 | 91.4 | 2 |
| ≈8000 | 1 | 6455 | 674.7 | 84.3 | 7 |
| **≈9212（`[1020, 8192]`）** | **113** | 6841 | **737.5** | **80.1** | 3 |

三个独立事实把它们钉死：

1. **装载几何**：`expert_host_mib=76000`（74.2 GiB 专家全集，49 层，每卡 cache 7.29-8.93 GiB / 11005 slots），
   `top_k=20` 是采样参数、路由每 token 取 8 个专家；于是 1024-token 的 micro-chunk 每层有
   8192 次采样落在 128 个专家上 ⇒ **并集≈全集**，一次 micro-chunk 的扫量 ≈ 74 GB。
   日志的 8 个 micro-chunk（lead 8192）× 74 GB = 592 GB，加上 rider 与 decode 行的 misses，
   与实测 **737 GB** 同量级（差 8-20% 属并集重叠与去重）。
2. **§4.53.6 的旧账被同一方程预测**：`micro 1024→4096` 时并集仍≈全集，但每扫覆盖 4× token
   ⇒ 每 token 字节 ÷4；当年实测 `model_gb ÷3.68`（差值是 4096 档并集开始不满）。
3. **双峰而非线性**：同为"带 prompt 的步"，`[1019]` 只走 6.1 GB/1k，`[1020,8192]` 走 80 GB/1k
   ⇒ 比值 13× 就是**驻留命中率**的直接计量（32 GiB 常驻 / 74 GiB 全集）。
   所以"步形"不产生红利，**驻留**与 **micro** 才产生红利。

方程（本轮采纳的工作式）：

```
bytes_per_prompt_token  ≈  expert_set_bytes / micro  ×  (1 − resident_fraction)
```

推论（直接改写队列）：

- **加大 `chunk`（=改 `--prefix-cache-interval`）不省字节**：它按同一斜率增加每步字节，
  却把 decode 行的"每步一采样"节拍拖慢 ⇒ `PI-16k` 在出数前判负并从队列删除
  （仍留一手：它对深窗存档覆盖的 `24 × 8192 = 196K < 262K` 缺口有独立价值，
  而存档态是 gated DeltaNet 的**常大小** recurrent state（`src/model/core.rs:321`），
  加大间距不增 VRAM 成本 ⇒ 若日后要为复用率而非速度立项，它的价格是干净的）。
- **省字节只有两条路**：① 增大 `micro`（唯一直接除数）；② 提高 `resident_fraction`
  （keep-cache / 画像 / trim）。二者正交，且 ① 的代价是每卡 compute 缓冲。
- ① 的预算：`long_mib` 在 `tokens=512` 时为 `[510,527,527,527]` ⇒ **≈1020 MiB / 1k token**；
  boot 后 `free_mib=[2012,1365,1365,1363]`、`compute_mib=[772,123,123,123]`
  （因 `expert cache takes the prompt steps' compute room`）。
  ⇒ `micro 2048` 需 ≈2040 MiB/卡：**必须**先回收房间，两个回收位各是一臂
  （`--no-expert-cache-fill-prompt-room` 把房间留给 compute；`--prompt-graphs 1` 收回 3 张留图
  ≈1.0-1.05 GiB/卡，见 §30.2）；`micro 4096` 需 ≈4080 MiB/卡，在 4×16 GB 上是**算术出局**，
  这解释了 4.53.6 的 +69% tg 为何从未进生产。
- 队列（批7）：`MX2048` / `MX2048nr` / `MX2048pg`（三种房间来源）× `KC-keep0` / `KC-mix`
  （驻留的有无与分布）× `LA-async`（bit 中性）× `GS-stats`（只读计数），
  每臂先读 `VRAMHITS`（闸门）与 `MICROCFG`（`long_mib` 是否真的按 micro 变大）再读 `SHAPE`。

## 32. 二开设计（未实施）：**装载期自适应 `micro`** —— 把"每 token 字节"从常量变成"房间的多函数"（2026-12-02）

**为什么放在装载期**：`micro` 的代价不是在步里长出来的，而是在 boot 就被定死并实测的：
`src/engine/lm.rs:5859-5874` 用 `tokens = cfg.long_prompts.micro` 调
`exec.measure_prompt_step(tokens, ...)`，得到每卡的 `long_mib`，再作为
`compute[i] = 2*prompt[i] + verify[i] + decode[i]` 的一部分进入内存计划。
⇒ 运行期改 `micro`（§29.4 的 `micro_for` 已证它只看步形、不看空闲）不会自动带来房间；
真正能做的是**在装载时把房间用完**，即"取满足 `free_mib` 的最大 2 的幂"。

**当前定价（同一 boot 的实测常数）**

| 量 | 值 | 出处 |
| --- | --- | --- |
| 每 1k token 的 prompt 步缓冲 | **≈1020 MiB/卡**（`long_mib=[510,527,527,527]` @ tokens=512） | `IL-base.bootfacts` |
| boot 后每卡空闲 | `[2012,1365,1365,1363]` MiB | `VRAM after load` |
| 每卡专家缓存 | `[7287,8932,8923,7633]` MiB（共 32.01 GiB / 49 层 / 11005 slots） | `expert cache layers=` |
| 每卡 compute 预算 | `[772,123,123,123]` MiB | `memory plan part=CUDA*` |
| 每 token 专家字节 | **≈80 GB/1k**（`micro=1024`，风暴命中率） | §31.6 |

⇒ `micro=2048` 需要 ≈2040 MiB/卡（超出 3 张卡空闲 675 MiB）；`micro=4096` 需 ≈4080（差 ≈2.7 GiB/卡）。
可用的房间来源只有三处，且都**不动精度**：

1. **留图上限**：`compute` 里 prompt 计 2 张，`--prompt-graphs 1`（§30.2 已实现）收回 ≈`prompt[i]` ≈ **510 MiB/卡**；
   （修正 §30.1 的口径：可回收量是 `2→1` 张之差 ≈0.5 GiB/卡，不是 3→1 的 1.0-1.05 GiB。）
2. **`--no-expert-cache-fill-prompt-room`**：让专家缓存不去吃 prompt 步的房间（boot 自述
   `expert cache takes the prompt steps' compute room`）；代价是每卡常驻槽位减少 ⇒ 命中率下降，
   与 §31.6 方程的 `(1 − resident_fraction)` 项**反向**，所以它必须和 `micro` 成对定价，不能单独采纳。
3. **缩 `--expert-cache-gib`**：每减 1 GiB/卡 = 房间 +1024 MiB/卡，同样花命中率。

**方程给出的甜点位**：`bytes/token ∝ (1 − resident)/micro`。房间总量 `R` MiB/卡满足
`micro ≈ R/1020`（k-token 取整），而 `resident` 随缓存缩小而下降；
对 `resident = r0 − k/micro` 的线性近似，`bytes/token` 关于 `micro` 是**下凸**的 ⇒
存在有限最优 `micro*`，而不是"越大越好"。这正是 `MX2048 / MX2048nr / MX2048pg`
三臂要量出的那两个系数（房间的边际命中率损失 `k`，与 `micro` 的字节斜率）。

**采纳形状（三臂出数后再写码）**

- `serve` 侧新增 `--long-pipeline-micro auto`（默认仍为现值，**逐字节不变**）：
  装载时对 `micro ∈ {1024, 2048, 4096}` 依次 `measure_prompt_step` 试测，
  取"缓冲 ≤ 计划留下的房间"的最大档，并打印 `micro=<值> room=<MiB/卡> kept=<slots>`；
  房间不足时退回 1024 并说明原因（不是静默）。
- 与 `--prefill-keep-cache` 的关系要写清：keep 是在**同一次 lend 之后**留下的缓存，
  与 `micro` 的房间竞争同一口 VRAM ⇒ `auto` 的搜索必须把 keep 的取值计入房间等式
  （`ResidencyConfig::lend_need` / `lend_spread_upto` 已是现成的挂钩）。
- 质量：改 `micro` 改的是每扫覆盖的 token 数与 cut 位置 ⇒ **非 bitwise**，走三门禁
  （`quant_quality` + `divprobe` + NIAH），且满窗/131K 两档分别过门。
- 验证序（4 卡，批7 之后）：先用 `MX2048*` 的实测字节斜率拟合 `k`，再决定 `auto` 是否值得；
  若 `k` 大到"加 micro 省的字节 < 掉驻留多的字节"，则这张票**判负关闭**，
  方向改为"每卡房间固定、把 `micro` 用在 prefill 独占段"（与 decode 节拍分离）。

**明确不做**：运行期按步动态改 `micro`（会撞 executor 的图形状缓存，与 §5 的
`riders device-round` 同族，成本一个数量级更高）；以及为 `micro` 牺牲窗口长度（用户红线：满窗优先）。

### 31.7 §31.3 的补证：第三种预算来源（host 专家 tier 的 pass 计划）在 4 stage 下不存在

`max_batch` 还有第二个分支（`src/engine/lm.rs:9770-9810`）：`tier_pass = big && self.tier_cap.planned > 0`
时预算取 `ssd_tier::TierPasses` 的 `take`/`planned`（按被借出的 VRAM 定 pass 尺寸）。
若它生效，"lead=8192"就可能是 pass 计划而非存档间距，`--prefix-cache-interval` 也就不是绑定项。
两条独立证据排除它：

- `tier_cap` 只由 `size_tier_pass` 写（`src/engine/lm.rs:9199-9216`），而它开头
  `let Some(step) = self.tier_step else { return }`；`tier_step` 的来源要求
  `exec.model().host_tier().is_some() && layout.stages.len() == 1`（`src/engine/lm.rs:5850`）
  ——**只在单 stage**（一块卡吃全部层的有界 host tier，即 #37 那条路）。我们 4 stage ⇒ `tier_cap` 恒为
  `Default` ⇒ `planned = 0` ⇒ `tier_pass = false`。
- 该路径有自述行 `host expert tier: staged passes sized to the lent VRAM`；
  健康臂 `IL-base.log` 里 **0 条**（同 boot 只有 KV 侧的 `KV cache: a host tier past the device blocks`，
  那是 KV 分层，不是专家 tier 的 pass 计划）。

于是本形状的预算唯一来源是 `long_batch.max(max_batch_tokens) = 16384`，
且 **反证仍成立**：一步里同时有 lead 8192 与 rider 1020（合计 9212 > 8192），
说明预算不是 8192；lead 停在 8192 只能来自 `save_cut` 的存档点。
`--long-batch-tokens 32768` 会把预算抬到 32768，但 lead 仍被 8192 截 ⇒ **两臂等效空转**（与 §31.3 同判）。

## 33. 硬件计数器第一次落到我们机器上：`d ≈ 0.66`，链路 97 GB/s（屋顶 122-144）——两个天花板都没顶住（2026-12-02 18:52-19:07，臂 `B4-ctr`，V100 无 GPM 下唯一硬件视图）

**为什么这一组数必须拿**：`tg = 行数 × BW / 每轮字节` 里 `BW` 一直是借来的（姊妹机 61% 专家乘积、
28% reach-wait 都是别人的分解）。`--hw-counters` 把 NVML 的利用率积分与 NVLink 字节导出到 `/metrics`
（`src/hw/counters.rs`，"nothing runs on the GPUs"），于是 `d`（设备忙占比）第一次是**本机实测**。

**取数方式**：计数器是**从 boot 起累加**的，所以速率必须差分两个样本。
`eval/b4-read.py` 读 `/data/work/legion/metrics-sidecar.prom`（旁路采样器，2 s 一次；
`/metrics` 在 401 之后必须带 bearer，见 runbook §459.39），窗口取该臂的风暴区间
`18:52:01 → 19:06:49`（354 个差分对，`sampled=100%` ⇒ NVML 全程在答）。

| GPU | **SM busy** | NVML mem busy | **NVLink 入向 GB/s** | NVLink 出向 | PCIe |
| --- | --- | --- | --- | --- | --- |
| 0 | **75%** | 16% | 26.1 | 0.16 | **不答复（0）** |
| 1 | 68% | 15% | 22.8 | 0.16 | 0 |
| 3 | **56%** | 15% | 22.5 | 0.16 | 0 |
| 4 | 66% | 17% | 25.5 | 0.16 | 0 |

- **`d ≈ 0.56-0.75`（均值 ≈0.66）**：既不是"≈100% 已在屋顶、只剩减字节"，也不是"≈30% 在等、
  重叠是主药"。⇒ 重叠/调度类票（async、交错、窗间轮转）的**理论上界是 1/0.66 ≈ 1.5×**，
  现实收益按依赖停顿的结构大概是 +20-30%，不是数量级。
- **聚合投送 ≈97 GB/s**，而本机已实现的屋顶是 122（`--interleave=0,8`、176 线程、8 GiB，批3 的
  线程扫描）到 144 GB/s（同扫描的 64 线程单节点峰值 108.8 与姊妹口径 144 之间）
  ⇒ **只剩 +26~48%**。也就是说"把读者并行度/落位做到完美"最多再给 1.3×。
- **PCIe 计数器在 V100 上全 0**（`pcie_available()` 的自检路径成立）：这**不是**没有 host→device 流量，
  而是 AC922 的专家投送**走 NVLink2（C2C）而非 PCIe** ——`nvlink_rx` 就是那条账。
  这条以后写自动化判据时不能去看 PCIe（会误判成"没有搬运"）。
- **与解析账对齐**：同 boot 的 `step timing` 自报 `link_gb_s ≈ 74-108`（全引擎聚合），
  与硬件测得 97 GB/s 同量级 ⇒ 我们的字节计量没有系统性偏差，可以拿它做方程的系数。
- **仪表自身的代价**：`agg 18.6`（对照 `IL-base` 19.0）、`wall 871.5`（对 853.0）⇒ **≈+2% 墙钟**；
  因此 `--hw-counters` 只做诊断臂，不进生产档。

**这一节把优先级钉死**：

1. 每 token 字节仍是**唯一乘算项**（`≈ 全集/micro × (1 − 驻留)`，§31.6）——
   `micro` 与 `keep-cache/画像/trim` 两类票排在最前（批5 的 `B5-m2048*`、批7 的 `MX2048*`/`KC-*`）。
2. 重叠类票（`LA-async`、窗间轮转）按 `d = 0.66` 定价为 **+20-30% 上限**，
   在 1 之后做，且必须在同一轮里用 `sm%` 复核它是否真把 `d` 推向 1。
3. "投送并行度/落位"作为第三条**独立**票：目标把 97 → 130 GB/s（+34%），
   抓手是读者线程数与跨节点分布（批3 的线程扫描已给出曲线：16/32/64 线程 ≈82，176 线程 122）。

## 34 · 批4 收官：gdn 内核、`--numa off`、仪表代价——三票在冷风暴下全部不动指针

夹具：8×131 K 全冷风暴（`cold_share=1.0`），同一棵树（bin-ilv2 `b5117b6`），每臂新训画像
（`profile-4{ctr,gdn,numaoff,base}.bin`），同 boot 单轮。数字取自 relay 的 `SHAPE` 行。

| 臂 | 把手 | agg_decode | agg_life | wall_p50 | tg_ratio | queue_cold_p50 |
| --- | --- | --- | --- | --- | --- | --- |
| `B4-base` | （对照） | 20.0 | 18.3 | 886.6 | 1.64 | 76.4 |
| `B4-ctr` | `--hw-counters`@200 ms | 20.4 | 18.6 | 871.5 | 1.66 | 75.9 |
| `B4-gdn` | `LEGION_GDN_DECODE_GPU=1` | 19.6 | 17.8 | 856.1 | 1.54 | 77.1 |
| `B4-numaoff` | `--numa off` | 19.9 | 18.2 | 874.4 | 1.78 | 76.2 |

- **四臂互相都在 ±4% 之内**，而本机（姊妹同款口径）的 boot 漂移本来就是 5-10%
  ⇒ 判读只能是"**都不动指针**"：GDN 解码内核强开、NUMA 落位关闭、仪表开销，在冷风暴这个量尺上全部不可分辨。
- **这本身是结论**：冷风暴墙钟 ≈93% 是 prefill 字节（§31.6 的每步专家集方程），
  两个作用在 decode 微步 / 内存落位上的把手碰不到主导项。它们若还有肉，只可能出现在
  decode 主导的量尺（暖窗、tg-by-others）上，而不是这个夹具里；批4 不为其追加预算。
- `B4-ctr` 相对 `B4-base` 是 −1.7% 墙钟而非 +2%（批3 对照测的是 `IL-base` 853.0）：
  仪表代价落在噪声带内，维持"**只诊断不进生产**"的裁定不变。
- **作废一个字段**：`toks_per_s_over_span` 随 `row_span_s`（准入铺开宽度）剧烈摆动
  （3313 / 785 / 1454 / 3225 对应 row_span 4.9 / 19.8 / 11.1 / 5.1）——它是准入时序的伪影，
  不是速度信号；后续判据表不再引用它。
- `queue_cold_p50` 四臂钉在 75.9-77.1 s：准入排队由预算闸决定，与这三个把手无关（一致性佐证）。

## 35 · 批7（风暴整形八臂，8×131 K 全冷，micro 2048 首次过满带）：字节方程兑现 +21%，其余票全部按账落地

夹具：`storm-b6-arm.sh`（门禁版 fw-ladder-gate，cudaMalloc/lend/700 出现即放卡重开），`WIN=131000`、`N=8`、
`GEN=2048`，`bin-ilv`（`117fbe80`；与 `B4-base` 的 `bin-ilv2` 仅差 gdn 旗与 +1 行，代码等价），`--prompt-step-stats` 常带。
八臂 `VRAMHITS` 全 0（无一污染）。对照带（micro 1024）：`IL-base` 19.0/853.0、`B4-base` 20.0/886.6、
`LA-async` 20.1/884.0、`CS-auto` 20.6/859.5 ⇒ 带心 ≈ **20.0 聚合 / 871 墙钟**。

| 臂 | 把手 | agg_decode | wall_p50 | dec_window | queue_cold_p50 | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| `MX2048` | micro 1024→2048 | **24.2** | **725.2** | 677.8 | 52.9 | **+21% / −17%，采纳候选（待 262 K 档 + 三门禁）** |
| `MX2048nr` | + `--no-expert-cache-fill-prompt-room` | 23.4 | 722.4 | 674.8 | 52.4 | 无增量：2048 在 131 K 不需要回收（free 只剩 1357-2010 也装得下） |
| `MX2048pg` | + `--prompt-graphs 1`（bin-bump） | 24.3 | 720.3 | 673.1 | 54.3 | 同上无增量；pg 的货币要到 4096 才兑付（b5b 的 `B5-pg1-4096` 是唯一残值） |
| `KC-keep0` | `--prefill-keep-cache 0` | 16.9 | 1028.4 | 937.5 | 100.0 | 判负：keep 是驻留的另一半，砍掉 = 聚合 −15% |
| `KC-mix` | keep `1024,512,512,256` | 17.5 | 1023.2 | 933.9 | 98.5 | 判负：低梯同样伤，现档 keep 是对的 |
| `LA-async` | `--long-dataflow-async` | 20.1 | 884.0 | 814.8 | 77.3 | 平带：bit 中性亦速度中性（风暴本就满四卡，没有"只一张卡在算"的形状）；保留为选配，不进定档 |
| `CS-auto` | `--cpu-expert-share auto` | 20.6 | 859.5 | 791.1 | 76.7 | = 对照（auto 在 split 下恒 0，`cpu_share.rs:284` 的自检成立）|
| `CS-25` | `--cpu-expert-share 0.25` | 19.1 | 926.5 | 858.5 | 76.8 | **判负**：CPU 96.8% 空闲 ≠ 借来有用——POWER9 跑 25% 专家步比 NVLink2 流读更慢（墙钟 +6%）。configmap 的一级票就此结账 |

- **`MICROCFG` 一行修正了房间算术**：`MX2048` 的 `long_mib=[1005,1041,1041,1041]` 说明 2048 步实际只吃掉
  ~1.0 GiB/卡（不是 §30.1 按 510/512-token 外推的 2.0 GiB）——prompt 图的 KV 增量走 paged 路径，
  步缓冲不随 micro 线性翻倍。`free_mib=[2010,1365,1365,1371]` 与 `MX2048nr` 的 `[2541,1912,1903,1909]`
  给出 nr 的真实回收 ≈ **+530 MiB/卡**，但 2048 用不上它。
- **`CHUNKS` 三方一致**：2048 臂健康步形状 `[2048, 8192]`（rider 微步 2047-2048、lead 停在 8192 的 save 间距），
  1024 臂 `[1024, 8192]`——§31 的结论（lead 由 `save_cut` 封顶、每步字节 ∝ tokens×expert_set/micro）
  在臂间直接可见：micro 翻倍，rider 步字节减半，聚合 +21%。
- **采纳路径**：`--long-pipeline-micro 2048` 改 batch 形状（非 bitwise）⇒ 三门禁 + 同 boot 配对；
  且必须先过 b5b 的 262 K 档（满窗认证带 spill 与否未测）与混流 ttft（LD_MIX=1 在 b5b 每 boot 内自带）。
- `CS-25` 的判负把"风暴 CPU 空闲 ⇒ 借核有肉"这条推演关闭：**投送税是带宽-算力错配，不是核数不足**。

### 35.1 · 批5 首轮的两颗雷（都记档，避免第三次踩）

- `storm-b5-arm.sh:53` 在 `set -u` 下裸用 `$5`：六个臂五个只传四参 ⇒ 全部秒死（19:54 首轮空转 21 秒）。
  修复 `${5:-}`（`38d8b63` 前一笔）。教训：**中继脚本必须先干跑一遍 `SI_ONLY=nothing`**，
  让所有 `run()` 的默认参数路径至少过一次。
- `WIN=261893 + GEN=2048 = 263941 > ctx 262144`：认证满窗的正确拼法是 **prompt 260096 + gen 2048 = 恰好 262144**。
  首轮（修完 `$5` 后的 22:16 重跑）4 条深行全被 400 拒绝（`errs=4`，7.7 s），混流探针反而跑全（8 行/78 s/agg 104.5）。
  b5b 已用 `WIN=260096` 重挂（`/data/work/run-b5b.sh:47`）。

## 36 · 批5b（满窗带六臂，`WIN=260096 + GEN=2048 = 恰 262144`）：2048 在两个带宽都赢，spill 病根是 per-stage carve；4096+pg1 判死；bump 回归门通过

同一 b5b 中继（pid 228739，22:25 起），每臂 boot 内自带 8 行混流探针（`LD_MIX=1`）。
`GATEV` 的 `spill=3` 是每臂恒有的三条启动自述行（含 "may spill" 字样），**真 spill = 超出 3 的部分**。

| 臂 | 变量 | agg_decode | wall_p50 | dec_window | 真spill | 混流 base/poison |
| --- | --- | --- | --- | --- | --- | --- |
| `B5-m1024` | 认证档对照 | 6.1 | 817.7 | 1054.7 | 0 | 79.6 / 25.6 |
| `B5-m2048` | micro 2048 | **6.7** | **680.0** | 948.9 | **4**（stage=3, need 1748-1780 > carve ≈1236，全部在风暴尾部） | 未读 |
| `B5-m2048nr` | + `--no-expert-cache-fill-prompt-room` | 6.7 | ≈同 | 952.9 | **5**（同样打穿：`nr` 抬的是全局 free `[2535,1908,1913,1901]`，**不是 stage 池**） | — |
| `B5-bump` | bin-bump@1024（回归门） | 6.1 | — | 1057.2 | 0 | — |
| `B5-gate` | bump + `LEGION_DEBUG_GATE_STAGES=1` | 6.1 | — | 1057.1 | 0 | — |
| `B5-pg1-4096` | bump + micro 4096 + `--prompt-graphs 1` | **判死**：spill=13、http500=13、fatal=2、deep_rows=0 | | | | |

- **micro 2048 的判决在两个带都成立**：131 K×8 聚合 +21%（§35）、262 K×4 聚合 +10% / 墙钟 −17%（本表）。
  262 K 档付 4-5 次 UM spill——都发生在 stage 3、`tokens=2048 need_mib≈1750`，是**该 stage 的
  compute carve 不够**（§33 房间算术的 `compute_mib=[772,123,123,123]`：nr 抬 free 无效证明了这一点）。
  引擎存活、零 500、深行全部跑完，墙钟仍然净赢 ⇒ **spill 是尾部 WARN，不是形状否决**。
  真正的修复在 §32 的装载期自适应（按 stage carve 反推 micro），已挂账。
- `nr` 三度判死（131 K 无增量、262 K 治不了 spill）——**从一切候选清单删除**。
- **bump 回归门通过**：`B5-bump` 与 `B5-m1024` 逐项相等（6.1/1057/tg 1.97-1.98），
  八提交 bump（含 d4785860 slot hygiene）对我们路径零退化；`bin-bump` 可作为下一次定档编译基。
- `gate` 臂与 bump 全等（6.1/1057.1）⇒ 单 stage scoping 补丁在**这个量尺上不显现**——
  它的红利在 prompt 步字节（cheap-rounds 的 mixed-round 账），要挪到 131 K 带 + 字节表再判，本轮不采纳不判死。
- `pg1-4096` 的 500×13 + error 700 是 4096 在满窗的既定算术（§35.1），pg1 回收的 0.5 GiB/卡不够它活。
- **采纳动作**（已写入 runbook §459.42 程序）：lane.env `--long-pipeline-micro 1024→2048`，单变量，三门禁 + boot-archive。

## 37 · route_gate 在 POWER9 上根本不可达（可达性缺陷，已修）；门确实工作、省 1.44 TiB 拷贝，但墙钟 +5.8% ⇒ 判负（2026-12-03，dev 2 卡 `bin-gate`）

### 37.1 §36 那句"gate 臂与 bump 全等"的根因：不是不显现，是**门被上层挡住**

`src/engine/lm/ssd_tier.rs:132` 的机器判定是

```
cpu == "x86_64" && mode == Cache && arch == "qwen4exp" && stages == 1 && tp <= 1
    && device == Gpu && arena
```

我们是 **ppc64le** 且 2/4 stage ⇒ `host_tier_applies` 恒假 ⇒ `tier_whole` 恒假；而 route_gate 的两个
写入口（`src/engine/lm.rs:4483/4488`）分别以 `tier_whole` 和 `host_tier.is_some()` 为前提。
⇒ **`LEGION_DEBUG_GATE_STAGES=1` 在这台机器上是空旗**：它解除的是 `stages == 1`，解除不了上面那条 `cpu`。

实测坐实（同一 88,805-token 冷 prompt，`--long-pipeline-micro 2048`，逐位相同）：

| 臂 | 门 | `prefill_model_gb` | `prefill_seconds` |
|---|---|---|---|
| `G0` | 无 | 3621.607065376 | 52.15 |
| `G1` | `GATE_STAGES=1` | **3621.607065376** | 52.20 |
| `G2b` | `GATE_SPLIT=1` + `ROUTE_GATE=0` | 3621.607065376 | 52.20 |
| `G2` | `GATE_SPLIT=1` + `ROUTE_GATE=8704` | 3621.614233376 | **55.19** |

三个"应当无变化"的臂来自**三次独立 boot**，散布 0.05 s；门臂差 3.0 s = 散布的 60 倍。

### 37.2 补丁：给 split 一扇自己的门（`LEGION_DEBUG_GATE_SPLIT=1`，默认关、逐字节不变）

机制上它不需要 tier：`src/model/core.rs:5544/5571` 已经把每层自己的 `selected` 传进
`ExpertResidency::staged_routed`，gate 只改"这一步拷哪些未缓存专家"，不改任何拷贝内容。
入口 + 单测见 `src/residency/route_gate.rs`（`split_gate`，附"两个门都必须默认关 + 尺寸要够到
认证 lead chunk"的断言）与 `src/engine/lm.rs:4480-4500`。

门通了，且**省得下来**（`routing-gated staging` 自述行，三态计数：无门 0 条、`ROUTE_GATE=0` 0 条、开门 8 条）：

| 设备 | 实拷 | 全集 | 省下 |
|---|---|---|---|
| CUDA0 | 835.5 GiB | 1743.0 GiB | **52.1%** |
| CUDA1 | 1194.2 GiB | 1757.7 GiB | **32.1%** |

合计约 **1.44 TiB** 的 staging 拷贝没发生。

### 37.3 判决与它的意义：**每步字节在这台机器上不是搬运账**

同一条请求 `prefill_link_gb_s = 0.404`。0.4 GB/s × 55 s ≈ **22 GB**——与省下的 1.44 TiB 差两个数量级
⇒ 那批拷贝**从来不在关键路径上**；开门多付的 3.0 s 正是作者在这段代码里点名要本院定价的风险：
"gated 层要等自己的 router 落地才排拷贝，而流水把 stage 串起来了，等待再也藏不住"（`route_gate.rs:308-315`）。

- **route_gate 族（含 `GATE_STAGES`/`GATE_SPLIT`）在 POWER9 layer split 下判负**，从一切候选清单删除。
- 更一般的一条修正：§26 那个"混窗轮 41 GB"在 DGX/单卡上是搬运账，在我们的 C2C 上**是计算账**——
  同一请求 `prefill_mem_roofline_pct=7.3`、`link 0.4 GB/s`，即 GPU 既没打满内存 roof 也没打满链路。
  于是"砍每步字节"这一族（chunk 尺寸、gate、staging 复用）在这里的天花板都很低；
  §35/§36 里 `micro 2048` 的 +10~21% 更可能来自**步数减少**（每步固定开销被摊薄），不是字节变少。
- 补丁保留（默认关，生产逐字节不变）：它把一条"未测"的票变成"已判死"，并让后续任何 gate 变体可测。

## 38 · 深窗并发的真曲线：**没有形态崩塌，只有混窗遮蔽**；两个屋顶都没顶住（HBM 30%、链路 32%）（2026-12-03 01:39-02:20，dev 2 卡 `bin-ff`，同一 88,831-token 会话、每流 512 token、`temperature=0`）

### 38.1 先记下一次错判，因为它差点变成"结论"

第一组 C3/C4 出来是"一条 20.3、两条 5.7/10.0"，聚合 15.3，而 3×88,831 恰好越过本车道的
KV 设备池（`device_tokens=260224`）6,269 个 token。据此写下"边界 = 池 ÷ 窗长，越界即 `lend`
→ `can` 假 → rider"一节并提交。**配对复测把它推翻了**：同一并发、同一窗长，只把请求换成
全 warm（`cached_tokens=88,768`，无冷 prefill 在场）重跑，三条立刻变成 19.84 / 21.21 / 21.20，
聚合 57.7。

回看原始行，第一次的 C3/C4 里各有**一条 `cached_tokens=0`**（`seconds=100.6 / 115.8`，整条在做
冷 prefill）。⇒ 那个"20.3 对 5.7/10.0"的分布不是池越界的形态切换，就是 §23/§26 量过一次的
**混窗遮蔽**：一条流在扫 prefill，其余流每步只能搭一次车。

**纪律条目**：并发曲线的分组字段必须有 `cached_tokens`。只报 `prompt_tokens` 相同就把两轮当同一
工况，会让一次 prefill 混进 decode 窗并伪装成"调度崩塌"。本节按此重取。

### 38.2 全 warm 的并发曲线（唯一变量是并发数）

聚合 = Σ`completion_tokens` ÷ 末条 `seconds`；单流锚点同车道同会话。

| 并发 | 每流 `decode_tok_s` | 散布 | 聚合 | 相对单流 | `decode_link_gb_s` | `decode_mem_roofline_pct` |
|---|---|---|---|---|---|---|
| C1 | 32.03 | — | 32.0 | 1.00× | 17.9 | 21.0 |
| C2 | 27.24 / 29.40 | 7% | 52.2 | 1.63× | 未取 | 未取 |
| C3 | 19.84 / 21.21 / 21.20 | 6% | **57.7** | 1.80× | 32.2 | 30.1 |
| C4 | 17.66 / 18.85 / 18.82 / 19.72 | 11% | **68.7** | **2.15×** | 39.2 | 30.0 |

三点都成立：

- **各流均等**（散布 ≤11%），不是"一条快道 + 几条 rider"。§29.1 那条"越界即降级"在纯 decode 工况下**不发生**——
  `can = prefilling.is_empty() && !self.lent && can_pipe()` 里的 `prefilling` 在全 warm 时本就为空，
  窗是成形的。
- **次线性但仍在涨**：1.63 → 1.80 → 2.15。C3→C4 每加一条流净赚约 +11 tok/s，没有饱和平台。
- **池越界的代价只有 12%**（C3@84K 池内 63.1 对比 C3@88.8K 越界 57.7），不是数量级。
  此前记进本节的"边界公式"作废：**满窗并发不掉速的原因是窗容量，这个说法不成立**。

### 38.3 那次线性花在哪：两个屋顶都没顶住

C3 一条流的完整账（`decode_model_gb=7136.88`、512 token）：

| 量 | 值 | 读法 |
|---|---|---|
| 每 token 内存需求 | 7136.88 ÷ 512 = **13.94 GB/token** | 88.8K 深窗 + 每步扫过的未驻留专家，两者之和 |
| `decode_mem_gb_s` | 269 GB/s | 对 V100 HBM2 ~900 GB/s 即 **roofline 30%**，与自述 30.1 一致 |
| `decode_link_gb_s` | 32 → 39 GB/s（C3→C4） | C2C 屋顶 122-144 GB/s，用 **27-32%** |
| 并发涨、link 线性涨、roof 不动 | 每流约 +8 GB/s 链路 | 链路不是绑定项，至少到 C4 不是 |

⇒ 这台机器在 88.8K 深窗、C1-C4 的整段区间里**既没打满 HBM、也没打满 C2C**。次线性因此不是
"带宽被并发吃掉"，而是**每步的串行成分**：一条流的步要等它自己那批专家/KV 落地才往下走，
并发只是把这些等待排在一起，没有把它们叠掉。这与 §37 给 route_gate 的定价是同一件事的两面——
在那里，多流串起来的是 stage 的等待；在这里，是没被重叠掉的单流等待。

**下一刀的判据因此换成一条可测的式子**：并发下 `step_ms` 应该 ≈ 单流 `step_ms`（共享同一批
拷贝与 kernel 发射）才算叠掉了等待；实测每流 tg 从 32.03 掉到 19.7，等价于 `step_ms` 涨到
**1.6 倍**——差的那 0.6 倍就是"没有被并发消掉的串行项"，而不是任何带宽账。
后续任何票（含 `--long-dataflow-async`、rider/轮转族、tier-TQ）在 2 卡深窗 C4 上必须把这个 1.6×
压到 <1.15×，才谈得上"聚合乘算"；只报墙钟的票不再采纳。

## 39 · 阶段 0.2 结案：带宽账对平了，但"roofline 31%"不是单卡利用率——它是串行等效聚合（2026-12-03，纯日志+代码，零车道）

行动路径把"对平 69%/61% 的分子"列为结论纪律的前置。这一节把它做完，结论是**账本身是干净的，
错的是我们对一个字段名的读法**。

### 39.1 闭合恒等式：`model_gb_s = device_gb_s + link_gb_s`，191 条请求零违例

`src/ggml/model_bytes.rs:162-176` 定义 `device() = dense + experts_upper + experts_device + kv`、
`host() = experts_host + kv_host`、`link() = host() + staged`，而 `total() = device() + host()`;
`staged` 只进 link。于是 `device + link = total` 是恒等的，落到日志即

```
decode_model_gb_s = decode_mem_gb_s + decode_link_gb_s
```

跨最近 6 个 4 卡 boot 的 191 条 `request done` 逐条核（`/data/work/tabby.py`），**违例 0 条**，
小数点后 6 位全等。样例：`277.814058133556 + 18.451347133802457 = 296.26540526735846`。

⇒ `mem` 这个词在这里的含义是**设备内存（device-only）**，链路字节完全不在其内。

### 39.2 分档：31% 属于短窗低并发，不是深窗，也不是"整体"

| 窗口档 | n | ctx p50 | tg 中位 | GB/token | model GB/s | device GB/s | link GB/s | `roofline_pct` |
|---|---|---|---|---|---|---|---|---|
| 0-4 K | 141 | 79 | 79.98 | 3.83 | 298.3 | **284.3** | 15.8 | **31.8 %** |
| 4-32 K | 40 | 8 022 | 11.94 | 30.17 | 807.1 | **767.5** | 38.9 | **85.9 %** |
| 180 K+ | 10 | 260 575 | 6.20 | 26.35 | 570.2 | **513.6** | 52.3 | **57.5 %** |

分母是本机实测屋顶，不是抄规格：`legion_engine_roofline_memory_gb_per_second{stage="0|1|2"} = 894.0`，
`src/hw/roofline.rs:27-30` 自述 "over 4 GiB of device memory, best of 5 at 8-16 CTAs per SM (893-894 GB/s)"。

### 39.3 但分子是**全 stage 求和**、分母是**一个 stage 的屋顶**

`src/engine/mod.rs:344-348`：

> The roofline a whole step's bandwidth compares against: **the first stage's** (the stages of a
> step run one after another; a pipelined prompt's run at once and can pass it).

而 `Totals.decode`（`PhaseFigures::of_request` 用的那个）是**所有 stage 相加**的量
（每 stage 的份额另存在 `Totals.stages`，`src/ggml/model_bytes.rs:237-268`）。于是

- **成立条件**：一步之内只有一个 stage 在读设备内存 ⇒ 比值 = 那张卡的真实占用。
- **不成立条件**：`--pipeline-groups > 1` 时多个组跨 stage 同时在算，多张卡并行读。生产是
  `--pipeline-groups 4` ⇒ 每卡占用 ≈ `roofline_pct / 并发在读卡数`，**全重叠时 4 卡各约 1/4**。

⇒ **本节直接修订 §38.3 的"HBM 30%"**：那是 2 卡 `groups=2` 下的串行等效值，若两组真并行，
每卡实际只有 **~15%**。方向不变、结论更强：深窗并发区间的 HBM **远比我们以为的空**。
39.2 表里 4-32 K 档的 85.9% 同样**不能**读成"接近饱和"——它正是多组重叠把求和分子抬上去的那一档。

### 39.4 量尺本来就有，且不需要 `--hw-counters`

`src/server/stats.rs:334-347` 在 `n_stages > 1` 时导出**真·每 stage** 的
`device` 字节与该 stage 的 busy 秒（`memory.legion_bytes` / `memory.legion_seconds`；注释在
`model_bytes.rs:237` "whose `seconds` are the stage's [busy] time"、`:240` "(synchronized, per round)"）。
叠加 `stats.rs:430-433` 的 NVML `sm_busy_pct` / `mem_busy_pct`，一次差分同时给出

```
d_i   = Δstage_seconds / Δwall          (每卡忙时占比)
rate_i = Δstage_device_bytes / Δstage_seconds   (忙时效率×读放大 = η·ρ·peak)
```

即恒等式 `roofline = η·ρ·d` 的**两个未知数分开可测**，且采样器随负载自起自停
（空闲时字段为 `null`，`routes/stats.rs` 自述 "stops a minute after the last one"）。
工具：`/data/work/hwprobe.py <url> <key> <wall_s> <peak>`、`/data/work/sampler.py`（1 s 粒度 CSV）。

批4 只测了 `--hw-counters` 的**速度代价**（−1.7% 墙钟，噪声内）而从未读它的**输出**——
阶段 0.1 的岔路因此仍然未判，本节把它变成"不用换 binary、不用重启"的一次采样。

### 39.5 第一窗（prefill 主导，G4b 冷灌期，30 s）

| 卡 | d (busy/墙钟) | device GB/s | link GB/s | NVML mem busy | NVML sm busy |
|---|---|---|---|---|---|
| GPU2 | 0.773 | 43.9 | 31.4 | **33 %** | **100 %** |
| GPU5 | 0.754 | 45.2 | 32.1 | **37 %** | **100 %** |

`running=4 prefilling=3 decoding=1`。**SM 100%、DRAM 接口 33-37%**——冷 prefill 抢的是**算力**
而不是字节，这给"墙钟 93% 在 prefill"补上了机制：它是 Volta 上 QSA/稠密矩阵的计算受限，
所以任何只加带宽、只挪驻留的票都不会缩短 prefill，而任何让 prefill 少占步的调度票
（`--prefill-slots` 族已判负、错峰/整形）才碰得到它。

注意 NVML 的 `memory` 是"采样窗内有过访存"的粗分数，且 `stats.rs:431-433` 自述在 GB10 这类
unified 件上整带宽 decode 仍读 0：**低值可判"真闲"，高值不可判"真饱和"**。本轮 33-37% 属前者，方向可信。

### 39.6 纪律条目（新增）

1. `decode_mem_roofline_pct` 一律表述为**串行等效聚合**，不得写作"某卡 HBM 利用率";
   需要每卡数字时用 §39.4 的差分，并同时给 `d_i` 与 `rate_i`。
2. 并发曲线的分组字段除 `cached_tokens`（§38）外，再加 **`prefilling`/`decoding`**：
   prefill 主导窗与 decode 主导窗的带宽账不可混池——本节的 33% vs 深窗档的 57% 是**两种绑定项**。
3. 阶段 0.1 的岔路判据改为：**取 decode 主导窗的 `d_i`**；`d ≲ 0.5` ⇒ 把手在重叠/调度（阶段 2、3.1 成立），
   `d ≈ 1` 且 `rate_i ≈ peak` ⇒ 把手在字节形态（pack 布局、`--glm-pair-split` 族）。

## 40 · 阶段 0.1 判完（是"等待"，且比预想更狠）；G4 两臂：`groups=1` 判负 −31%，聚合式子里 `groups` 不出现（2026-12-03 01:55-02:35，dev 2 卡 `bin-ff`，同一 4 条 88,831-token 会话、每流 512 token、`temperature=0`）

### 40.1 岔路闸不用换 binary：每卡 busy 秒 × NVML 双源互证

§39.4 的差分探针在 G4b 暖态 4 行窗（`prefilling=0, decoding>=3`，n=162 个 1 s 样本）直接给出：

| 卡 | `d` = busy/墙钟 | 忙时achieved | 墙钟achieved | link | NVML mem busy | NVML sm busy |
|---|---|---|---|---|---|---|
| GPU2 | **0.494** | 96.8 GB/s (10.8% roof) | 46.6 GB/s | 13.3 GB/s | **12.0 %** | **50.0 %** |
| GPU5 | **0.483** | 115.5 GB/s (12.9% roof) | 55.1 GB/s | 12.6 GB/s | **13.0 %** | **51.0 %** |

两套独立来源对上了：Legion 解析字节算出的每卡墙钟带宽 46.6/55.1 GB/s = roof 的 5-6%，NVML 硬件
忙时 12-13%（差的那部分是解析口径**故意排除**的 KV 写与激活）。**读放大 ρ ≈ 1**：我们数的字节就是硬件搬的字节。

⇒ **阶段 0.1 的岔路判给"等待"侧**，且不是边缘情形：

- `d ≈ 0.49`：**一半墙钟 stage 根本不在忙**。
- 忙时也只到 roof 的 11-13%，SM 只 50%。**既不是 HBM-bound，也不是 SM-bound，是停顿受限**。
- 2 卡时 `d ≈ 0.5` 且 `round_ms ≈ busy_0 + busy_1`（G4a：25.4 ms vs 0.49×25.4×2 = 24.9 ms）
  ⇒ **stage 之间没有重叠**，一个 round 就是两级串起来。

按 §39.6 判据（`d ≲ 0.5` ⇒ 把手在重叠/调度）：**阶段 2（GDN、per-slot ready flag）与阶段 3.1（轮转窗）成立；
动字节形态的那一族（pack 布局、QPN2、`--glm-pair-split`）不是本轮把手**——这与 QPN2 已被姊妹实测
判负、route_gate 已判负是同一件事的三面。

### 40.2 G4：唯一变量是 `--pipeline-groups`

| 臂 | 形状 | 每流 tg | 聚合 | 判定 |
|---|---|---|---|---|
| **G4a** | `groups 2`（2 组 × 2 行） | 18.22 / 18.22 / 18.16 / 19.08 | **73.7** | 现状侧 |
| **G4b** | `groups 1`（1 组 × 4 行） | 12.48 / 12.47 / 13.05 / 13.05 | **51.0** | **判负 −31%** |

两臂的 `rows` 成本表（各自同 boot，`piped/decode step timing` 按 rows 分桶）：

| rows | G4a `round_ms` p50 | G4a GB/step | G4b `round_ms` p50 | G4b GB/step | G4b GB/行 |
|---|---|---|---|---|---|
| 1 | 20.5 (n=32) | 6.32 | 33.9 (n=10) | 5.54 | 5.54 |
| 2 | **25.4 (n=1991)** | 7.74 | 48.2 (n=11) | 6.37 | 3.18 |
| 3 | — | — | 64.1 (n=10) | 7.10 | 2.37 |
| 4 | — | — | **76.4 (n=991)** | 7.57 | **1.89** |

**共享是真的**：4 行同窗把每行字节从 5.54 压到 1.89 GB/token（**−66%**）。
**但共享换不来时间**：`round_ms` 33.9 → 76.4 只买到 4 行（2.25× 时间对 4× 输出）。
机制即 40.1——机器不在字节屋顶上，省下的字节落在本来就不忙的 DRAM 上，不折算成墙钟。

### 40.3 由此得到的聚合式子（本轮最重要的一条）

同一 boot 内，稳态聚合 = **`R / T(R)`**，其中 `R` = 每组行数、`T(R)` = 该形状的 round 时间；
**`groups` 本身不进式子**。核对：G4a `2/25.4 ms = 78.7`（实测 73.7）、G4b `4/76.4 ms = 52.4`（实测 51.0）。

但 `T(R)` 强烈依赖 `groups ≥ 2`：G4b 里 2 行的 round 是 48.2 ms，G4a 里同样是 25.4 ms（**1.9×**）。
⇒ 第二组的作用不是"多一份并行"，而是**把另一级的空档填掉**（40.1 的 `d≈0.5` 就是没填掉的证据）。
两件事合起来给出本轮的靶子：

- **`R=1` 是最差的窗形**（无共享，`1/20.5 ms = 48.8`）；
- **`G=1` 是最差的分组**（气泡无人填，`T` 翻倍）；
- 甜点位是 **`R=2` 且 `G ≥ 2`**。

**直接的生产含义**：`legion-lane.sh:219` 把 `--pipeline-groups` 硬编成卡数，于是
4 卡 × `C=4` ⇒ `R = C/G = 1`，**恰好落在 40.3 的最差窗形上，且这是结构性的**——满窗时
`C` 受 `--resident-window-budget` 封顶在 5，`R` 抬不起来。§38 的 C1-C4 曲线、以及"4→6 卡
聚合几乎不涨"这两件悬案，在 40.3 的式子里是同一句话：**加的卡都加在 `T(R)` 的 stage 项上，
没有加在 `R` 上**。

验证正在跑（`/data/work/p4ladder.sh`）：4 卡、真满窗 `260096+2048 = 262144`、`C=4`，
`groups 2` vs `groups 4` 两臂同协议（冷灌 1 遍 + 暖态 3 遍），判据为聚合与同 boot 的 `R/T(R)`。

### 40.4 阶段 1 两票当场结案

- **大页核查 → 不适用，结案**。`getconf PAGE_SIZE = 65536`：这台 POWER9 跑的是 **64 KiB 基页**，
  不存在 4 KiB 页的 TLB 问题；`FilePmdMapped=0` 是该内核本就不支持 file-backed THP，不是漏配。
  代码侧 `src/residency/cuda/bench_host.rs:60,100` 已经对自有 host arena 打过 `MADV_HUGEPAGE`。
  ⇒ 这张票省下的是"以为有肉"的一轮预算。
- **NUMA 落位审计 → 亲和已知、失衡存在、但驱逐假说被自己的数据否掉**。
  PHB 域 `00000004` = GPU 0/1/2 = **node 0**；`00000035` = GPU 3/4/5 = **node 8**
  （生产 `0,1,3,4` = 每岛 2 卡，是刻意的跨岛形状）。
  `numastat -p` 给出引擎 Private **64,267 MB / 63,805 MB**——两岛对半，落位本身正确。
  压力在别处：**node 0 仅剩 3.8 GB 空闲**（页缓存 90.8 GB）而 node 8 有 76.7 GB 空闲，
  `/proc/vmstat` 记有 `pgsteal_direct = 690,362`、`allocstall_movable = 34,188`。
  **但** `pgmajfault = 94,961 × 64 KiB ≈ 5.8 GB`，即"pack 被驱逐后重读"**量级不足以构成机制**；
  NVMe 累计 8.1 TiB 读主要由每次 boot 重读 74 GiB pack 的历史和构成。
  ⇒ 挂观察项（node0 空闲 3.8 GB 是运维红线，不是本轮性能把手），**不立案**。

### 40.5 纪律条目（新增）

4. **报聚合必须同时给 `R`（每组行数）与 `T(R)`**，并声明 `groups`：只报"并发数 N 与聚合"的两组数
   无法判优劣，因为 `G=1` 与 `G=2` 下同一个 `R` 的 `T` 差 1.9×。
5. **不得再用"省字节"论证"省时间"**，除非同窗给出 `d` 与忙时achieved（§39.6 第 1 条同源）。
   本轮 `d≈0.49` 与忙时 11-13% 直接切断了这条推理链。

## 41 · 生产形状上的绑定项：每卡只有 37% 的墙钟在跑，聚合差的那 1.9× 全是气泡（2026-12-03 02:15-02:26，4 卡 `bin-ff`，`--pipeline-groups 2`，4 条独立 176,128-token 会话、每流 2048 token、`temperature=0`）

### 41.1 暖态曲线（`cached_tokens=176128` 全程一致，按 §38 纪律只有这一档算数）

| 遍 | 每流 tg | 聚合 | 散布 |
|---|---|---|---|
| m1 | 22.29 / 22.37 / 22.64 / 24.10 | **91.4** | 8 % |
| m2 | 20.65 / 20.78 / 25.05 / 28.77 | **95.2** | 39 % |

`fill` 遍四条全是 `cached_tokens=0`（异源冷入），**已按 §38 遮蔽**——它给的是冷 prefill 速率
（1.04M token / 7 min ≈ 2.5K tok/s），不是 decode 账。

顺带修正夹具口径：`deepdec.py` 按 3.262 字符/token 造长度，而这段重复文本实测 **4.818 字符/token**
（两点标定 `chars = -443.24 + 4.81783·tokens`，两探针 4.800 / 4.796）。
所以 `DEEP_WIN=260096` 只喂出 176,183 token，**不是满窗**。已改用 `DEEP_WIN=384014 → 260,096 token`。

### 41.2 rows 成本（同 boot，`piped round timing`）

| rows | n | `round_ms` p50 | GB/step | GB/行 | `R/T(R)` |
|---|---|---|---|---|---|
| 1 | 739 | **9.0** | 3.57 | 3.57 | 111 tok/s |
| 2 | 797 | **11.2** | 4.30 | 2.15 | 179 tok/s |

第 2 行只加 **2.2 ms（+24%）**、每行字节 **−40%**——共享与 §40 完全同形。
`rows` 全程不超过 2，说明 `groups=2 / C=4` 确实稳定跑在 2 行窗。

### 41.3 但实测聚合只有模型的 52%：差的是气泡，不是字节

11.2 ms 的 2 行窗若首尾无缝，聚合应为 179；实测 93 ⇒ **约一半的 round 之间有空档**。
每卡差分（`dread.py`，796 个自洽样本：`prefilling=0, decoding≥2, dbusy≤wall`）直接给出空档大小：

| 卡 | `d` = busy/墙钟 | 忙时achieved | 墙钟achieved | link | NVML mem | NVML sm |
|---|---|---|---|---|---|---|
| GPU0 | 0.413 | 192.7 GB/s | 79.9 | 4.0 GB/s | 16 % | 43 % |
| GPU1 | 0.358 | 221.5 | 79.3 | 1.4 | 16 % | 36 % |
| GPU3 | 0.342 | 234.1 | 79.8 | 1.3 | 16 % | 35 % |
| GPU4 | 0.388 | 287.9 | 111.4 | 1.8 | 21 % | 40 % |

- 4 stage 严格串行 ⇒ `d=0.25`；完美重叠 ⇒ `d=1.0`。**实测均值 0.370**：两组只部分叠上。
- 墙钟设备带宽合计 **350 GB/s = 4 卡屋顶（3576）的 9.8%**；忙时achieved 228 GB/s = 单卡屋顶的 25.5%。
- 链路每卡 1.3-4.0 GB/s 对 50 GB/s 屋顶 ⇒ **C2C 几乎没用**。
- NVML 与解析字节同量级（16-21% vs 9.8% 全窗均值 + KV 写/激活）⇒ §40 的 **ρ≈1** 在生产形状上复现。

⇒ **本轮的量级结论**：`d` 从 0.370 推到 1.0 的**理论上限是 2.7×** 聚合，而生产实测聚合 93。
这比任何字节票（tier-TQ 的 +2-4%、trim 的 +14%、pair-split 的 +4%）大一个数量级。
**"高并发聚合上不去"不是带宽问题、不是卡数问题、不是窗形问题（窗形只给 24%/行），是重叠问题。**

### 41.4 与 §40 的 2 卡数据对齐后，问题的形状第一次清楚

| | 2 卡 `G=1,R=4` | 2 卡 `G=2,R=2` | 4 卡 `G=2,R=2` |
|---|---|---|---|
| `round_ms`(R=2) | 48.2 | 25.4 | **11.2** |
| `d` | 0.487 | 未测（采样器未覆盖） | **0.370** |
| 聚合 | 51.0 | 73.7 | 91-95 |

加卡把 `T(R)` 砍下来了（25.4 → 11.2 ms，因为每 stage 层数从 24 降到 12），**但 `d` 也同时往下走**
（0.487 → 0.370）：stage 越多，一个 round 要凑齐的排队者越多，气泡越难填。
这正是"4→6 卡聚合几乎不涨"的算术解释——**加卡收益（T↓）与加卡代价（d↓）近似对消**。
⇒ 二开的正确目标不是"更多行/更多卡"，而是**把 `d` 抬上去**：`others` 行在不同 stage 上真正同时在算。

### 41.5 待判（正在跑）

真满窗 `260,096+2,048 = 262,144` 的 `groups 2 vs groups 4` 两臂（`/data/work/p4full.sh`），
每臂同协议（冷灌 + 暖态三遍 + 每卡 `d`）。
判据：(a) 聚合谁高；(b) 若 `groups=4` 赢，则满窗下 `R=1` 是被结构逼出来的（`C` 封顶 5、深度需 `G=4`），
多行共享只能靠 **replicas**；若 `groups=2` 赢，`legion-lane.sh:219` 的 `groups=卡数` 是错的默认。

⇒ **已结案，见 §42**：`groups=4` 赢 +12%，`groups=卡数` 保留；"多行共享只能靠 replicas"这条推论作废。

## 42 · 真满窗两臂裁决：`groups=卡数` 是对的；聚合的地板是每轮的提交段，不是带宽（2026-12-03 02:27-02:43，4 卡 `bin-ff`，4 条独立 260,076-token 会话（= 真满窗，260,076+2,048 ≤ 262,144），每流 2048 token，`temperature=0`，`/data/work/p4full.sh`）

### 42.1 两臂（单变量 `--pipeline-groups`，同脚本同夹具同协议）

| 形状 | 三遍聚合 | **均值** | 每流散布 | round p50 | 占空 `d` | 引擎 DRAM | NVML mem / sm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `G=2`（2 组 × 2 行） | 87.9 / 85.1 / 80.8 | **84.6** | 18.2-26.1（43%） | 11.11 ms | 0.357 | 320 GB/s = 屋顶 8.9% | 15-20% / 33-40% |
| `G=4`（4 组 × 1 行） | 92.9 / 97.2 / 94.3 | **94.8** | 22.6-25.8（14%） | 10.24 ms | **0.585** | **582 GB/s = 屋顶 16.3%** | 23-33% / **57-67%** |

- **`G=4` 胜 +12.1%**，且每流散布从 43% 收到 14% —— 多智能体要的公平性一并买到。
- 两臂的 `d` 与 NVML `sm` 相互独立却同向（0.357↔33-40%、0.585↔57-67%）：账是干净的。
- F4g4 的 `fill` 遍就已经是暖态（`cached_tokens=260032`，26-59 s）—— **跨 boot 的 conv-tier 承接生效**，
  这条不再是待验证项。

### 42.2 §41.5 结案：定律成立，但预言失败的那半同样重要

`agg = C/(n_stages × round_ms)` 在两臂都拟合：`G=2` 给 90.0（实测 84.6，94%）、`G=4` 给 97.7（实测 94.8，97%）。
但 **`G=4` 的 round 没降到 `G=2` 里 `rows=1` 那 452 拍的 8.4 ms，而是 10.2 ms** ⇒
`round_ms` 不是"每组行数"的线性函数，它有一个与 `R` 无关的**提交地板**。
于是 §41.5 的两条分支都收敛到同一个结论：满窗下 `R=1` 不是被结构逼出来的退化，**它就是当下的最优点**；
`legion-lane.sh:219` 的 `groups=卡数` 保留，"要多行共享只能靠 replicas"作废。

### 42.3 读数修正：`in_flight` 的稳态值是 `G−1`，不是"在飞组数"

F4g4 的直方图 `in_flight = {3: 1722, 2: 184, 1: 290, 0: 2}`，与 `batch = {4: 1722, 3: 186, 2: 289, 1: 1}`
逐项同频；F4g2 的是 `{1: 1277}`。原因在 `src/engine/lm/pipe.rs:258-320`：`piped round timing`
**只在某组退出那一拍打印**，而 `in_flight = exec.pipe_in_flight()` 在 `pipe_round_end()` 之后读
（`exec/pipe.rs:265-272` "Nothing runs on the stages when it returns"）——
退出组已被取走、新进组刚坐进 stage 0，残差恒等于 `G−1`。

⇒ 两条更正：
1. **"组成了形但从没叠进同一段时间"作废**。`G=2` 时管里确有 2 件，`G=4` 时确有 4 件（4 张卡全进了轮）。
2. §41.3 的"in_flight=1.0 ⇒ 一半墙钟在轮外"**结论仍对，理由要换**：判管是否填满要看 `d` 与 `batch`，
   `d` 的上界是 `min(G, n_stages)/n_stages`（`G=2`→0.5、实测 0.357；`G=4`→1.0、实测 0.585）。
   （纪律 6：`in_flight` 只可按 `G−1` 解读为"管已满"，不得当作在飞组数。）

### 42.4 round 的内部：8.16 ms 提交 + 2.10 ms 收尾，且提交段与并行度解耦

F4g4：`submit_ms p50=8.16`（= `pipe_round_begin`：各 piece 的 `build_piped`/`fill_piped`/launch + 退出组的取回），
`round_ms − submit = 2.10 ms`（= `pipe_round_end` 等其余 stage + `finish_step` 的 sample/commit/draft）。
**四档在飞（0/1/2/3）的 `submit` 全是 8.16 ms**，而 `wait` 从 0.18→0.59→1.15→2.26 ms 线性上抬
（`GB/round` 同频 2.13→6.45）——串行段与并行度解耦，这是本轮最干净的一条曲线。

地板对照：同 boot `decode step timing rows=1 = 29.5 ms` 是整步顺序过 4 stage ⇒ 每 stage 份额 ≈ **7.4 ms**，
理想流水 `agg = 1/7.4 ms = 135`。实测 94.8 = 理想值的 **70%**；`d = 0.585` 对 `G=4` 应有的 0.72（= 7.4/10.24）
是 **81%**——两个缺口都落在同一处：**提交段里 GPU 在等引擎线程 fill/launch**。

⇒ 二开靶点从 §41.4 的"把第 4 张卡塞进轮里"（已由 `G=4` 完成）**改叙为压 `submit_ms`**。

### 42.5 政策含义：满窗并发按卡数定档是对的，`C > n_stages` 买不到聚合

管饱和在 `n_stages` 件、每轮至多一组退出。取 `G = n_stages` 时 `R = 1`，于是 `agg ≈ 1/round_ms`。
第 5 条流不会改变这条上界，只会把某个组撑到 2 行；按 F4g2 的行边际（`rows 1→2 = 8.4→11.3 ms`，
即**每多一行 +2.9 ms/轮**）估 `C=5`：每轮 1.25 token / ≈13.1 ms ⇒ **agg ≈ 96**，与 `C=4` 的 94.8 持平，
每流 tg 从 23.7 掉到 19.0。

- ⇒ 上一版"用 `--resident-window-budget 1310720` 放开 `C=5` 换 +25%"这条**判负**（那条定律拟合漏了 `R` 与 `G` 的耦合）。
- ⇒ 与用户"按卡数支持满上下文并发数"的定档一致：`C = 卡数` 就是聚合饱和点，超过它只牺牲每流速率与公平性。
- 待测（一次配对即可结案，预言 `agg ≈ 95-100`、每流 ≈19）：`C=5, G=4` 满窗。

### 42.6 新量尺（免费，已在 `/v1/stats`，无需 `--hw-counters`）

`engine.stages[]` 在 `stages>1` 时逐 stage 给 `device/link/experts_streamed/kv_host/seconds/steps`
（`src/server/stats.rs:334-347`）。decode 期采样即得**每 stage 份额**（= round 地板）与**切分不均衡度**，
不动代码。下一步挂进 `sampler.py`，把 42.4 的 7.4 ms 从"整步/4"的推算换成直读。

### 42.7 挂账（本轮不动）

- **压 `submit_ms`**：`--pipeline-mtp-split`（`exec/pipe.rs:655` 的每 stage busy 计时）能拆这 8.16 ms，
  但它会**按测量重切 layer split**（`cli/serve/pipe_split.rs:150` "loading again with the split"）
  ⇒ 属几何变更，须单独一趟配对，不能当只读探针。
- **stage 再均衡**（T5 旧票按 42.6 的新尺重测）：7.4 ms 是均值，若最重 stage 明显超均值，`round` 被它钉住。
- **`can_pipe()` 的 `!experts().is_lent()`**（`exec/pipe.rs:165-170`）：`lend` 仍是 pipelining 的一票否决——
  深窗把专家 VRAM 借给 KV，整批退回整步（29.5 ms/流，聚合腰斩）。这是 §34 深窗塌方的机制本尊，
  **优先级高于 tier-TQ**（后者省的是 DRAM，而 DRAM 此刻只忙 16% 屋顶）。
- F2 拍板、monitoring 6 项、conv-tier 记账补丁（`scan()` 漏计 states）、NVFP4 旧账（冷 prefill 719s vs 106s 未裁）：不变。

## 43 · 混窗带的真实账单：−84% 不是流水闸的开销，是供给量算术；冷预填充受算力而非带宽（2026-12-03 03:24-04:02，4 卡 `bin-ff`，4×131,072 深流常驻 + 冷 8,192-token 到站，`eval/agentmix.py` + `eval/ambill.py`）

### 43.1 夹具的三件生死事（都错过一次，记档免得重犯）

1. **带必须还活着。** 第一版报 `arrivals=0 tok/s`，查引擎自述发现四条深流在测量窗前 12 秒就 EOS 了
   （completion 505/577/881/1697）。⇒ 现夹具要求无限枚举式输出 + 大 `max_output_tokens` + 监督线程
   重启已结束的流，并且**每窗报告带存活覆盖**（`alive_min/alive_mean`），覆盖率不足直接标 `valid=false`。
2. **到站必须真冷。** 用同一段散文重复填充时，radix 缓存把 8192-token 到站的 prefill 压到 0.236 s
   （端到端 2.3 s），闸几乎没被压到。⇒ 到站文本改成**每个 64-token 块都唯一**（`cold_filler()`），
   实测 prefill 7.6 s 量级。
3. **token 必须是 `reasoning_text.delta` + `output_text.delta`。** 该模型先思考后作答，预算能全部被思考吃掉
   （实测 4096 档：300/300 全是 reasoning，output=0）。引擎两种都解码，所以多智能体拿到的带是**两者之和**。
   `deepdec.py` 维持"只数答案"口径以与 F 系列基线可比，两把尺不可互推。

### 43.2 三相配对（同 boot、同缓存态、同几何；到站 = 8192-token 冷 prompt）

| 臂 | `--long-pipeline-micro` | 到站节奏 | quiet | arrivals | 恢复窗 | 带存活 | 到站墙钟中位 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B5 | 2048（定档） | 每 10 s | **113.2** | **18.0**（−84.1%） | 111.8（98.8%） | 4/4 全窗 | 11.39 s |
| B6 | 4096 | 每 10 s | 112.0 | 18.4（−83.6%） | 112.0 | 4/4 全窗 | 未计 |
| B7 | 4096 | 每 30 s | **112.5** | **83.8**（−25.5%） | 108.0 | 4/4 全窗 | 11.89 s |

每流都均匀受压（B7 arrivals：20.94/20.96/20.97/20.98），**没有出现 §34 那种"一条快道 + 其余 0.6-2"的
rider 偏置**——那个签名属于 `C > 容量` 的形状，不属于混窗。

### 43.3 逐相位账单（`/v1/stats` 的 `engine.decode` / `engine.prefill` 相位计数器，非采样行）

| 臂·相位 | 窗墙钟 | 解码墙钟 | 预填充墙钟 | prompt 步数 | 每步 token | 每步专家 GiB | 每解码步 ms | 每 prompt 步 ms | 带 tok/s（自算/实测） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B5 quiet | 90.2 | 87.71（97.2%） | 0 | 0 | — | — | 8.59 | — | 112.0 / 112.0 |
| B5 arrivals | 90.2 | 17.20 | **69.14（80.1%）** | 21 | 3616 | **116.2** | 10.93 | 3293 | 19.3 / 18.0 |
| B5 quiet′ | 89.2 | 86.74 | 0 | 0 | — | — | 8.69 | — | 111.8 / 111.8 |
| B6 arrivals | 90.2 | 15.94 | 68.23（81.1%） | 19 | 3857 | **68.8** | 9.80 | 3591 | 19.7 / 18.4 |
| B7 quiet | 120.3 | 116.84 | 0 | 0 | — | — | 8.63 | — | 112.5 / 112.5 |
| B7 arrivals | 120.3 | 85.32 | **30.92（26.6%）** | 9 | 3616 | 66.3 | 8.48 | 3436 | **83.7 / 83.8** |

### 43.4 两条恒等式（三点拟合，±3%）

- **预填充墙钟 = 冷 prompt token 数 ÷ ~1070 tok/s**。B5 预测 70.9 s 实测 69.14；B6 预测 68.5 实测 68.23；
  B7 预测 30.6 实测 30.92。⇒ 冷 prefill 的有效速率与 `--long-pipeline-micro` **无关**（1098 vs 1074 tok/s）。
- **带 token 数 = 解码墙钟 ÷ 该窗每解码步耗时**。B5：17.20/10.93 ms = 1573 → 17.4 tok/s（实测 18.0）；
  B7：85.32/8.48 ms = 10061 → 83.6（实测 83.8）。

于是"聚合掉了 84%"没有第三条原因：**90 秒里有 69 秒被预填充的算力占用，带只剩 17 秒可跑**。
`can = prefilling.is_empty()` 那道闸确实存在，但它不是税——它只是把工作排了个队；
即使让二者共存（`LEGION_DECODE_INTERLEAVE`），总墙钟守恒，带也只是从预填充嘴里抠时间。

### 43.5 三条判决

- **`--long-pipeline-micro 4096` 在混窗带无增益**（B5 vs B6：聚合 18.0/18.4，预填充墙钟 69.1/68.2 s）。
  机制修正：4096 确实把**专家字节**近乎砍半（2440 → 1307 GiB/窗），但墙钟不动
  ⇒ **冷 prefill 是算力受限（attention+dense），不是专家带宽受限**。这也解释 §36 为何"4096+pg1 判死"
  与"2048 在两个带都赢"能同时成立：2048 的红利来自 1024 的形状，4096 已经在平台段。
- **`LEGION_DECODE_INTERLEAVE` 的解析价：每给带 1 个 token，从预填充嘴里拿走约 2 个。**
  一个穿插轮 ≈ 8.6 ms、给 4 条流各 1 token（+4）；同样 8.6 ms 用于预填充 ≈ 9.2 token。
  所以它买的是**公平性/ITL**，不是吞吐 ⇒ 旧账"−19% 聚合"（§8 批4 `IL` 族）由解析补齐，**吞吐票关账**。
- **`lend` 不是本形状的矛盾**（修正 §42.7 的优先级判断）：4×131 K + 每 10 s 一条冷入时，
  带完全公平（每流散布 < 0.3%），塌方的量级由 `pf_s` 解释到 96%。`!experts().is_lent()` 仍是
  pipelining 的否决项，但在**暖路**上它不显形（B7 恢复窗 8.72 ms/步 = 满速）。

### 43.6 生产含义（把"按卡数定并发档"翻译成容量式）

- 4 卡现形状的两个常数：**冷 prefill ≈ 1070 tok/s**；**深窗带 ≈ 112 tok/s @ 4×131 K**（§42：≈95 @ 真满窗 4×260 K）。
- 带保留率 = `1 − (冷到站 token/秒) / 1070`（略高估，实测再乘 0.85-0.9 的混窗干扰因子）：
  - 每 10 s 一条 8192 冷入（819 tok/s）→ 带 **16-25%**；
  - 每 30 s 一条（273 tok/s）→ 带 **70-75%**（实测 83.8/112.5 = 74.5%）；
  - 每 38 s 一条 → 约 **90%**，这是"带几乎不受影响"的上限。
- **真正的把手是把到站变"暖"**：暖到站的 prefill 只要 0.236 s/8192 token（**≈35 tok/s 的账变成 ≈34700 tok/s**），
  即同一份带保留率能容忍 **约 50× 的到站率**。⇒ 优先级排序：
  ① `pin=N`/系统前缀常驻 + ⑥同刻去重（把公共前缀从冷算里摘出去）→ ② SpecPrefill（把 1070 tok/s 本身抬上去）
  → ③ 加卡买 prefill 并行度（这才是卡数在混窗带里的真实货币，而非 §41 的解码气泡）→ ④ 穿插族仅当公平性票。
- 观测缺口结案：`/v1/stats` 的 `engine.{decode,prefill}.{seconds,steps}` 与 `engine.stages[]` 是**免仪表、
  免采样**的账（`src/server/stats.rs:322-347`），已进 `sampler.py`；四卡逐 stage 时间份额
  26.6/24.1/23.0/26.3% ⇒ **切分均衡，T5 再均衡票在混窗带上不显现**。

### 43.7 反向验证：同一条定律打得开历史 boot 的账（只读日志）

`prefill_wall ≈ cold_tokens / rate(micro)`，其中 `rate` 只随 `--long-pipeline-micro` 变（本节实测两点 + 历史两点）：

| 历史 boot | 请求 | prompt 总量 | 冷 token | `sum(prefill_seconds)` | 定律预测 | 推定 micro |
| --- | --- | --- | --- | --- | --- | --- |
| `legion-4-20261201-151812` | 372（239 条 >100 K） | 48.10 M | **2.32 M（4.8%）** | **5055 s** | 2.32 M / 460 = 5043 s | 1024 |
| `legion-4-20261201-122539` | 206（140 条 >100 K） | 25.86 M | 2.53 M（9.8%） | 2585 s | 2.53 M / 460 = 5500 s（部分窗并发未满，取上限） | 1024 |
| 43.2 的 B5/B6/B7 | — | — | 每窗 33-76 K | 30.9-69.1 s | 69.1 / 68.2 / 30.6 s | 2048 / 4096 / 4096 |

- **1024 档的 rate ≈ 460 tok/s**（151812 那一行误差 0.2%），**2048 起饱和在 ~1070 tok/s**（B5 1098、B6 1074、
  B7 1059、历史外推 1070）⇒ `lane.env:98` 的 2048 定档**已在平台段**，且这一次改值的实际红利就是
  **深窗 bench 冷算墙钟 −57%**（460→1070）。§35 的"每步字节 ∝ expert_set/micro"方程至此四处独立对上。
- 饱和的解释：4096-token 的 chunk 已经激活了几乎整个 expert 集，再大不省扫描，只省 launch；
  而 1024 时每个 chunk 都要重扫全集 ⇒ 步数翻倍 ⇒ 墙钟翻倍。**这把 §36 的"4096 无增益但也不崩"
  与"4096+pg1 判死"同时讲通**：pg1 的死因是 step buffer 房间，不是 chunk 形状。

### 43.8 顺道的生产日志体检（切回生产必做，本轮 2026-12-03 04:03 boot）

- `conv tier: live 49864 blocks / 220 states / 87.3 GiB (0 missing, 0 stranded)`、`WARN/ERROR = 0`、
  `stages=[0..12,12..24,24..36,36..48]`、KV host tier `nodes=[0,0,8,8]`（stage0/1→node0=GPU 0/1，
  stage2/3→node8=GPU 3/4，**NUMA 落位正确**）；8080 前门 `active`。
- **更正一条被引用过的诊断口径**：昨天那份"93% 墙钟是冷 prefill、n=34 真实 agent 流量"的账，
  其日志对象（`legion-4-20261203-024250`）实际是**我们自己的夹具**（1843 K prompt / 719 K 冷，含 4×131 K 深流与冷到站臂），
  不是用户流量。真实用户长上下文样本目前**只有 12-01 的两个 bench boot 可比**，
  其中冷 token 只占 4.8-9.8%（命中率很高）⇒ **"生产慢"的锅不能记在 prefill 闸上**，
  下一次归因必须留一段**纯用户流量**的 boot（且 bench 期间断 8080，本轮已按纪律执行）。

### 43.9 B8 收尾：纯净性、到站 token 的真实刻度、`--long-micro-even` 三重关账

**B8 纯净性（上一轮挂的第一笔债，已核）**：`legion-4-20261203-040357.log` 在 04:06-04:13 之间只有
夹具自己的 8 条冷到站（`prompt_tokens=12204 cached_tokens=0`）与 1 条深流完成（`131179/131136`）；
boot 期三条 `p=1024/256/128, o=1` 是引擎自检。⇒ 尽管 8080 在 04:03 就已 start，**这段没有外来用户流量**，
B8 可用，已归档 `boot-archive/AM-20261203/`（24 MB：out/log/meta/samples/stages/引擎日志）。
纪律照记：这次是流量恰好为零，不是流程正确——性能臂仍必须先断 8080。

**到站 token 的真实刻度（一处系统性偏差，影响所有 F/AM 臂的"供给"叙述）**：`agentmix` 的
`AM_ARR_WIN` 用 4.818 字符/token 折算，而那是**重复 prose** 的压字率；到站文本为了躲 radix 缓存
被刻意做成"每块唯一"，实测 **3.63 字符/token** ⇒ 标称 8192 的到站实际是 **10,847 token**（1.324×），
B8 的 9216 实际是 **12,204**。定律里的 `rate` 取自引擎相位计数器（本来就是真 token），不受影响；
受影响的是供给率，按真 token 重画：

| 臂 | 标称到站 | 真实到站 | 供给 tok/s | ρ = 供给 ÷ 1075 | 带保留率 |
| --- | --- | --- | --- | --- | --- |
| B5 | 8192 / 10 s | 10,847 / 10 s | 1,085 | 1.01 | 15.9% |
| B6 | 8192 / 10 s | 10,847 / 10 s | 1,085 | 1.01 | 16.4% |
| B7 | 8192 / 30 s | 10,847 / 30 s | 362 | 0.34 | 74.5% |
| B8 | 9216 / 9 s | 12,204 / 9 s | 1,356 | 1.26 | 14.8% |

- 修正 §43.6 的手柄数值：**保住带 75% 要求冷到站供给 ≤ ~360 真实 tok/s**（先前按标称写的 216-273 偏低）。
- ρ→1 时保留率不是趋零而是有 **~15% 的平台**（B5/B6/B8 三点 14.8-16.4%）：那是 decode 行骑在 prompt 步
  里白拿的部分（43.4 的"每解码步 ms"从 8.6 涨到 10.9 已经把它计进去了），不是排队漏出来的。

**`--long-micro-even` 判负关账（三条互不依赖的证据）**

1. **阶梯实测**（`eval/prefillsteps.py`，2 卡 dev、空载、每级只发一次）：
   `t = −0.045 s + 1.0933 ms/token × N`，N = 8,173 / 16,407 / 32,892 / 65,916 四点，残差 RMS 0.50 s；
   叠加 `+ F × ceil(N/2048)` 后**最佳 F = 0.00 s 且残差一模一样** ⇒ 跨 2048 边界没有台阶，尾块不付整块的钱。
   （方法论债：第一版在这里做了"发→核对 token→重发"的校准循环，而**重发就是暖算**——同一文本的第二次
   只要 0.46 s / 16,384 token。现在改成时间派生种子 + 每级单次发送，任何一次运行都不会复用自己的文本。）
2. **B5 vs B6**（micro 2048 vs 4096，同一 10,847-token 请求）：per-request `prefill_seconds`
   10.09 vs 10.62 s ⇒ 轮数减半不省墙钟 ⇒ 每轮那个"staging 几乎全集"的固定成本在本机 ≈ 0。
3. **源码自陈**：`even_micro`（`src/engine/lm.rs:1758`）给的口径是默认切法"30 × 4096 然后 312 token ≈ 0.6 s"，
   等分切法"31 轮 ~4000"——**轮数相同**，只是把尾轮摊平；在 F ≈ 0 的机器上等于没有红利，
   而它改浮点求和顺序（`src/cli/serve.rs:1490-1496` 明示 greedy 可变），要付三门禁。⇒ 从队列删除。

顺带更正一处口径：生产带 `--long-micro-per-stage 0`（自适应关，`micro_for` 直接返回 `micro`），dev 未设=2.0；
这不影响上面任何一条（F=0 与 per-stage 无关），但两车道在这一项不同形，记档。

## 44 · 冷 prefill 是一根全局管子
**图**：`docs/ac922-mixedband-2026-12-03.png`（`eval/plot-mixedband.py` 生成）——三张面板依次是带保留率对真实冷供给的直线（ρ≥1 见底 ~15%）、窗墙钟的去向、以及三个并行维度的容量对照。
：卡数、在飞请求数、chunk 大小三个并行维度全部已耗尽（2026-12-03 04:18-04:38，dev 2 卡 `bin-ff` 空载 + 4 卡生产日志）

**为什么要单列一节**：§43 把混窗带的 −84% 归给"供给 ÷ 速率"，于是所有后续希望都挂在"速率"这个常数上。
本轮把这个常数拆开量了一遍，三个并行维度一个都不剩。

| 测法 | 条件 | 结果 |
| --- | --- | --- |
| 阶梯（串行单请求） | 2 卡 dev 空载，N=8-66 K | **915 tok/s**，严格线性，RMS 0.50 s |
| 并发判别 `eval/prefillconc.py` | 2 卡，2 条冷 prompt 同时在飞 | 聚合 **902** vs 串行 945（**−4.6%**） |
| 生产 per-request | 4 卡混窗带，10,847/12,204-token 到站 | **1,021-1,173 tok/s**（10.09-10.62 s / 10,847） |
| 真实流量日志 `eval/pfrate.py` | 4 卡三个 12-01 boot 的冷 prompt（cached≈0） | **586 / 1,127 / 1,382 tok/s**（深档 ≥100 K 的中位 511 / 1,197 / 1,254） |

- **卡数**：2 卡 915 → 4 卡 ~1075-1160，**翻倍只买到 +18%**；若 prefill 随 stage 数并行，4 卡应是 ~1,830。
- **在飞请求数**：CONC=2 与 CONC=1 同吞吐（还略降）⇒ **引擎的 prefill 是单根管子的吞吐，不是每请求一份**。
  任何"错峰/整形"只能改**谁先被吃**，不能改**一共能吃多少**。这条把 §43.6 里"把到站变暖"之外的整形类希望降级。
- **chunk 大小**：micro 2048 vs 4096 等效（43.9）。
- - 三个 12-01 boot 的离散（586 对 1,382）与 §43.7 的 micro 分档一致（1024 档 ~460，≥2048 档 ~1,070-1,400），
  但**这些 boot 的逐 boot 旗标没有一一核实**，只当作"4 卡无人干扰时能到 ~1,250-1,380"的上界用；
  混窗带里的实测常数仍是 §43 的 1,075（B5/B8 per-request 10.09-10.62 s / 10,847-12,204 token）。
- 于是 2 卡 915 → 4 卡 1,250-1,380 的缩放是 **+37% 到 +50%（翻倍卡数）**，比 §42 的 tg 缩放还弱。
  6 卡那一点仍未取；若它继续这条趋势（+15% 量级），那"加卡买 prefill"在混窗带里也只是零头。
**不在带宽上**：per-token 模型字节 44.5 MB（542.65 GB/12,204 与 593.84 GB/13,250 两口径一致），
  折成需求 51.6 GB/s（4 卡）/ 40.7 GB/s（2 卡），而 `prefill_mem_roofline_pct` 只有 **3.5-5.8%** ⇒
  离屋顶很远；§31.2 又已证步时 86% 花在等 device。⇒ **~1.05 ms/token 是每 token 的串行管线成本**，
  不是算力、不是带宽、不是并行度不足。

**于是把手只剩两类，且优先级明确**

1. **`--long-dataflow-async`**（`src/cli/serve.rs:1516-1522`）：作者原文"**use it for long prompts over
   3-4 GPUs**"、"**Same kernels and bytes, same outputs**"——把 stage 间 hand-off 的 host 等待换成
   event + copy stream，并在上一张 graph 还跑着时就发射下一个 micro-chunk。我们 4 卡已开
   `--long-dataflow --long-dataflow-peer`，**独独没开 async**。这是当前唯一"逐 bit 中性 + 直打那一根
   串行管子 + 生产形状正落在作者推荐区间"的票。它也是 §31.2 那句"若 prefill 受 host 发射限制，
   async 应当是主杠杆"的正面判决机会。
2. **把到站变暖**（命中率、⑥同刻去重、`pin=N`）：既然管子容量不能靠并行度扩大，唯一的减负载办法
   就是让同一份供给里少一部分需要真算的 token。

明确**不再排队**的：尾块/等分（43.9 判负）、tier-TQ V-only（省的是字节，而字节不绑）、
按在飞请求数整形（44 判负）。

## 45 · 冷 prefill 的真实定价：成本在"每 chunk 一遍全专家扫描"上；一进混窗，扫描速率自己掉一半（2026-12-03 04:50-06:30，4 卡 `bin-ff` 静默 + 同形状 dev 2 卡，`eval/prefillsteps.py` 每级单次发送、逐条核实 `cached_tokens=0`）

**为什么要推翻 §44**：§44 的 2 卡 915 tok/s 是在**旧 dev 实例**上取的，那个 boot 当时正被 88 条杂散请求同时打着
（`legion-2-20261203-020109.log` 在 04:20-04:35 的 15 分钟里有 88 条 `request done`）。
静默复测同形状 = **1693 tok/s**，旧数字作废。连带 §44 的三句结论要改：卡数缩放、micro 等效、async 是唯一把手。

**干净空载阶梯（每级一条从未发过的 prompt，WARN/ERROR=0）**

| 形状（4 卡除注明外） | tok/s | ms/token | 每 chunk 字节 | 读速率 | roofline |
| --- | --- | --- | --- | --- | --- |
| micro 2048（现生产档） | **1,384** | 0.722 | 83 GB | 53-55 GB/s | 5.9% |
| **micro 4096** | **3,140** | 0.318 | 83 GB | 65-66 GB/s | 7.2% |
| micro 8192 | 2,290 | 0.437 | — | — | — |
| micro 8192 + long-batch 32768 | 2,260 | 0.443 | — | — | — |
| 2 卡 micro 2048 | 1,693 | 0.591 | — | 69 GB/s | 7.7% |

- **每 chunk 的模型字节 ≈ 83 GB，与 chunk 大小无关**（两臂独立核对：2638 GB / 32 chunk @2048，2664 GB / 32 chunk @4096）
  ⇒ 一个 chunk 近似扫过**整张专家表**。于是 `速率 ≈ chunk / t_chunk`，`t_chunk = 83 GB / 读速率`。
  chunk 翻倍就省一半"每 token 摊到的扫描"，这就是 2048→4096 的 2.3×。
- **但 chunk 不是越大越好**：8192 档 `t_chunk` 涨到 3.6 s（4096 档 1.31 s），且**没有触发** `long_micro_cap`
  （`am-*.log` 里 "micro-chunks capped" 计数 = 0）⇒ 大 chunk 的成本另有超线性项。4 卡甜点 = **4096**，
  恰是上游 `LongPrompts::default().micro`（`src/engine/lm.rs:1624`）；生产把它压到 2048 是净亏。
- **离两个屋顶都很远**：65 GB/s 对 roofline 895 GB/s（7.2%），链路 50 GB/s。**"prefill 受算力"（§43）与"受带宽"都不是主因**，
  主因是每 chunk 一次的固定扫描被 chunk 大小除。
- **卡数在冷 prefill 上是负的**：同形状静默 2 卡 1693 > 4 卡 1384。§44 的"翻倍卡数 +18%"是干扰样本的产物。
- **`--long-dataflow` / `--long-dataflow-peer` / `--long-dataflow-async` / `--pipeline-groups 2` 在 2 卡空载上互无差别**
  （1,719 / 1,644 / 1,633 / 1,693，全部落在漂移内）⇒ §44 把 async 列为"唯一把手"降级为"待 4 卡判决的次要票"。

**混窗才是塌方处，而且塌在扫描速率自己上**

同一条 10,847-token 冷 prompt 打进 4×131,072 深流常驻的窗口：

| 臂 | quiet agg | arrivals agg | 保留率 | 到站 prefill | MB/token | 读速率 |
| --- | --- | --- | --- | --- | --- | --- |
| micro 2048（生产） | 112.8 | 18.2 | 16.1% | 10.0-10.6 s = **1,030-1,090** | 50.8 | 53-55 GB/s |
| micro 4096 | 113.2 | 17.7 | 15.6% | 10.5-11.0 s = **980-1,030** | 27.0 | **27-28 GB/s** |
| micro 4096 + long-batch 65536 | 114.2 | 18.3 | 16.0% | ≈1,030 | — | — |
| micro 4096 + long-batch 32768 | 110.7 | **2.1** | 1.9% | — | — | — |
| 浅带对照：4×32,768 常驻 | 98.5 | **29.0** | 29.4% | 1,010-1,900 | 28-30 | 57 |
| groups 1（micro 4096） | 74.0 | 17.2 | 23.2% | — | — | — |
| groups 1 + `--itl-target 150` | 73.3 | **3.1** | 4.2% | — | — | — |

- **绝对数纹丝不动在 17-18**：micro 2048/4096/8192、long-batch 16 K/32 K/64 K 全打不动它。
  机制在 micro 4096 那一行写得最清楚——**每 token 字节减半（50.8→27.0 MB），但读速率同步减半（55→28 GB/s）**，
  商（速率）不变。即混窗里绑定项不是"每 chunk 扫描的摊薄"，而是**扫描本身被拖慢**。
- 于是深窗的账是：`prefill 用掉 ~85% 墙钟 @1,030 tok/s` ⇒ 解码带只剩 15% ⇒ 聚合 18。
  若混窗能保住空载的 3,140 tok/s，同样的供给只占 31 s ⇒ 带保留率应为 ~65%。**这就是那 4× 缺口的全部来源。**
- `can = prefilling.is_empty() && !self.lent && self.exec.can_pipe()`（`src/engine/lm/pipe.rs:148`）
  把"有 prompt 在预填充"变成**整批退出流水轮次**；`--itl-target` 又被 `--pipeline-groups > 1` 拒（`src/engine/lm/slo.rs:72`）。
- **`--itl-target 150` 判负且方向正确**：它把每步的 prompt 预算压成小块，小块乘"每 chunk 固定扫描"就是灾难
  （arrivals 17.2→3.1）。这条给"chunk 是成本单位"提供了独立的反向证据。
- **浅带（4×32 K）保留率 29.4%**，深带 16% ⇒ 混窗代价随解码行的上下文长度增长，
  形状正对 `slo::Shape{rows, rows_ctx, prefill, prefill_ctx}`（`src/engine/lm/slo.rs:95`）。

**由此改判的把手**

1. 生产把 `--long-pipeline-micro` 从 2048 回落到默认 **4096**：空载 prefill **1,384→3,140（+127%）**，
   quiet 带不变（113→113），post-quiet 略好（113→120）。**但混窗无效**，且 chunk 边界变 ⇒ 非 bitwise ⇒ 三门禁。
2. 真正的 4× 在"**让 prompt 与 decode 行不必同窗**"：要么调度层交错（prompt-only step 与 decode-only round 交替），
   要么查清"扫描速率在混窗里自己掉一半"的原因。ST2 臂（`LEGION_DEBUG_STEP_TIMING=2` = 每个带 prompt 的步都留痕）
   就是为这一问取的。
3. `--itl-target` 族**先按判负挂账**（在 groups=1 上也只有 3.1），除非第 2 条把小块的成本问题解决。

### 45.1 甜点 4096 有解析解释：每 chunk 有一个 ~83 GB 的字节地板

把三档 chunk 的 `prefill_model_gb` 除以 chunk 数（`eval/prefillsteps.py` + 引擎计数器）：

| chunk | 每 chunk 模型字节 | 折成 MB/token | 每 chunk 墙钟 | 等效读速率 |
| --- | --- | --- | --- | --- |
| 2,048 | 82.4 GB | 40.2 | 1.48 s | 56 GB/s |
| 4,096 | 83.3 GB | 20.3 | 1.31 s | 64 GB/s |
| 8,192（混窗步实测） | 172.9 GB | 21.1 | 3.6 s | 46 GB/s |

- 形状是 `bytes/chunk = max(83 GB, 20.4 MB/token × chunk)`：**地板 83 GB（约等于把专家表整个扫一遍），地板之上才按 token 线性**。
  于是最优 chunk = 83 GB ÷ 20.4 MB ≈ **4,070 token**，与实测甜点 4,096 和上游默认 `micro: 4096`（`src/engine/lm.rs:1624`）三者同一。
- 4096→8192 之所以掉头，不是字节（8192 档字节只按 token 线性涨），是**读速率自己从 64 掉到 46 GB/s**
  （大 chunk 的激活挤掉可重叠的空间；`long_micro_cap` 未触发，所以不是 VRAM 保护线在起作用）。

### 45.2 混窗的一步循环被拆开：主块慢 2.3×，尾块几乎全在等

`LEGION_DEBUG_STEP_TIMING=2`（每个带 prompt 的步都留痕，`src/engine/lm.rs:10782`）在 4 卡 micro 4096 的 B5 形状上，
一条 10,847-token 到站固定拆成三步，且九次到站完全同形：

| 步 | chunk_tokens | step_ms | model_gb | 读速率 |
| --- | --- | --- | --- | --- |
| 73 | [8192] | 5,923 | 172.9 | 29.2 GB/s |
| 74 | [2624] | 3,565 | **5.4** | **1.5 GB/s** |
| 75 | [31] | 742 | 24.8 | 33.4 GB/s |
| 合计 | 10,847 | **10,230** | 203 GB | 19.8 GB/s ⇒ **0.94 ms/token** |

- 空载同尺寸是 0.32 ms/token ⇒ **同窗有 4 条解码行时，主块自己慢 2.3×**（0.72 vs 0.32 ms/token）。
- **尾两步 4.3 s 只搬了 30 GB**：这不是扫描成本，是等待。九次到站的 5923/3565/742 一模一样 ⇒ 不是 graph 冷启动，是结构性开销。
- 到站每 10 s 一条、每条吃 10.2 s ⇒ 引擎 **100% 占用在 prefill**，带只剩 18/113 = 16%。

### 45.3 在飞冷 prompt 数才是风暴的刹车（配置级，今天新立）

同一条 16,384-token 冷 prompt，串行 vs 并发（`eval/prefillconc.py`，4 卡 `bin-ff`）：

| 形状 | 串行 | CONC=2 | CONC=4 |
| --- | --- | --- | --- |
| `--prefill-slots 4`（默认，现生产） | 2,957 | 3,162 | **1,415** |
| `--prefill-slots 2` | 2,991 | — | **3,058** |

- 默认 4 槽时，**4 条冷 prompt 同窗把聚合砍掉 52%**（2,957→1,415）；把槽收到 2 就恢复到串行水平（3,058）。
  这正是那次"4×227K 冷风暴吃掉 93% 墙钟"的形状。
- 与 §44 的"在飞请求数无用"并不矛盾：无用是指**买不到额外容量**；这里是**买得到塌陷**。收槽是止损，不是增益。
- 代价：4 条冷 prompt 的排队更串行，单条 TTFT 变长——风暴里用聚合换尾延迟，与"decode 优先"同向。

## 46 · 混窗步的归属缺口：尾块步有 ~64 GB 走 C2C，却不在 prefill 账上（2026-12-03 06:50-07:20，回读 `legion-4-20261203-063050.log`）

- 重读 §45.2 同一条到站的原始行：`[2624]` 步 `step_ms=3556`、`model_gb=5.4`（prefill 侧）、`link_gb_s=17.95`。
  link 速率是全步口径 ⇒ 该步实际搬了 **~64 GB 主机链路字节**，而 prefill 账只有 5.4 GB；`[31]` 步 `link_gb_s=0.26`
  说明解码行的稳态步不吃链路。**这 64 GB 属于混步里 decode/draft 侧的 host 读，现有 `step timing` 行不打印 decode 侧账，
  所以 §45.2 只能说"是等待"，说不出在等谁。**
- 二开第一块砖（telemetry，bit 中性）：`66c6295` 给 prompt 步补 `dec_model_gb / dec_gb_s / dec_device_gb_s /
  dec_link_gb_s / dec_exp_host_gb / dec_kv_host_gb / pre_exp_host_gb / pre_kv_host_gb` 八字段，
  与 `decode step timing` 行同口径，可同 boot 对照。构建为 `bin-st46`（sha `8c5d24ea…`，`build-st46.sh`）。
- 首次 2 卡复现**判废**（`agentmix-2c-m8192.json`，06:51 boot）：当时服务器仓还在 `decode-timing-dev5`，
  旧版 agentmix 无 respawns，两条深流 ~06:56 EOS 后未重开，arrivals 窗聚合=0 是夹具死亡不是引擎；
  且第 2 条起到站 `cached_tokens=10880`（旧夹具唯一性缺陷），只有首条是真冷（prefill 7.8 s）。
  记档防止后续误读这份 JSON。

### 46.1 2 卡有效复现（`bin-st46`，07:25 boot，agentmix 2 条深流 + 每 10 s 一条 14,367-token 冷到站）

- 带保留率：quiet **48.4** → arrivals **7.0**（14.5%）→ quiet 43.6，`alive=2.0` 全程成立。
  **混窗塌方在 2 卡即可廉价复现**，保留率与 4 卡的 16-18% 同量级 ⇒ 后续机制实验不必都占 4 卡。
- 尾步是纯等待：`[31]` 步 `step_ms=918`，`dec_*≈0.05 GB`（两条解码行几乎不贡献字节），
  prefill 只有 5.1 GB 的固定地板——与 4 卡 `[2624]` 步的 5.4 GB 一致 ⇒ **小块步存在 ~5.1 GB/步的字节地板，
  与 chunk 大小无关**；`link_gb_s=0.2`、`expert cache restored ms=4.06`。这 ~0.9 s/条 的到站固定税不在任何字节账上，
  嫌疑只剩固定开销本身（跨 stage 的 gather 缓冲成形、采样收尾）。
- 主块扫描在窗内变慢：同形状 `[8192]` 步从 5.76 s（43.6 GB/s）劣化到 9.03 s（27.6 GB/s），
  同期 `hit_rate=0.71-0.76`、`swaps +8000/10 s`。4 卡 `[2624]` 步那 64 GB C2C 的归属只能等 4 卡深窗形状
  （2 卡行太浅，`dec_*`≈0）——**这是下个 4 卡窗口的第一测量项**。
- 到站节拍会自堵：一条到站三步合计 ~16.8 s > `ARR_EVERY=10 s`，窗内 9 条只有 6 条完成——风暴形状与 §45.3 同源。

### 46.2 4 卡归属翻案：64 GB 之谜是 B5 臂的记账假象，认证形状的混窗扫描只慢 ~7%（`bin-st46`，08:02 boot，认证形状 micro 2048）

- 带账：quiet **96.7** → arrivals **13.3**（保留 13.7%）→ quiet 103.1，4 流全程 alive。
- 一条 14,367-token 到站的三步：`[8192]` 5.49 s（model_gb **335 GB**、60.6 GB/s）、`[6144]` 4.82 s（254 GB、52.7）、
  `[31]` 0.68 s（5.7 GB）⇒ **0.77 ms/token**；对照静默冷阶梯 micro 2048 的 0.72 ms/token，
  **认证形状里混窗只让扫描慢 ~7%**。
- `dec_*` 字段实测 ≈0.05 GB：4 条 227K 深行在 prompt 步里几乎不贡献字节（KV 全在 VRAM，`dec_kv_host_gb=0`）
  ⇒ **早上 B5 的 `[2624]` 步 64 GB C2C 不是解码侧搬运**。
- 翻案结论：那 64 GB 是 **`--prompt-graphs 1` + expert-profile 的记账去重**——后续 chunk 的扫描字节被记成
  `reused`（model_gb 只剩 5.4），墙钟却照付（link 18 GB/s × 3.56 s）。**"尾块 4.3 s 等待"是 B5 臂假象，认证形状里尾步只有 0.68 s。**
  §45 标题的"混窗让扫描速率自己掉一半"同样只在 B5 臂成立，认证形状不成立；§45 的机制账仍对（每 chunk 一遍扫描），
  但混窗系数要按本节改。
- 带保留 13.7% 的真实机制是**占空比饱和**：到站每 10 s 吃 11 s prefill ⇒ 引擎 100% 在 prefill，带只捡缝隙。
  ⇒ 把手在**到站整形**（`--prefill-slots`、starve、合批），不在扫描速率——这与臂 B 的方向一致。
- 附 crash 证据（attr boot #1：micro 8192 + prompt-graphs + profile）：groups=2 步 stage-3 计算缓冲
  `need_mib=2971-3109` vs 空闲 1365 ⇒ UM 回退 ⇒ `cudaMemcpy: invalid argument` ⇒ `batch step failed` ×3 ⇒ 引擎 07:53 死亡。
  **候选 1（多行 gather/compute 缓冲 VRAM 预算）成立但受 chunk 形状门控**，与深行无关；UM 回退路径本身是坏的，值得单独立案。

### 46.3 纯 micro 4096 混窗对照：静默大赚、混窗小亏——臂 A 判负（08:18 boot，其余同认证形状）

| 口径 | micro 2048（现生产） | micro 4096 |
| --- | --- | --- |
| 静默冷阶梯（131K 单条） | 1,384 tok/s（0.72 ms/tok） | **3,140**（0.32） |
| 混窗到站墙钟（14,367 tok 三步） | **11.0 s**（0.77 ms/tok） | 12.3 s（0.86） |
| 混窗扫描速率 | 60 GB/s（静默 57，**不掉速**） | 29 GB/s（静默 66，**腰斩**） |
| 带保留 | 13.3% | 13.0% |
| 每到站扫描字节 | 595 GB（4 遍/chunk 地板 ×83.6） | 351 GB（2 遍） |

- 扫描地板按 **micro-chunk** 计费：micro 越小字节越多但速率越高；micro 2048 的 60 GB/s 在混窗里不减配，
  micro 4096 的 66 GB/s 一进混窗就掉到 29——**§45 的"混窗腰斩"其实是 micro≥4096 专属现象**，机制嫌疑是
  4096 的 gather 缓冲与带内行的专家驻留互相挤兑（与 §46.2 crash 候选同源）。
- **臂 A 判负**：+127% 只属于纯冷 prefill 场景；生产的常态是混窗，到站墙钟反而 +12%。**定档维持 micro 2048。**
- **臂 B（`--prefill-slots 2`）改判适用面**：今晨 4×227K 同刻冷入在现生产并未塌陷（TTFT 84-270 s 阶梯=准入天然串行，
  resident-window-budget 已把深流挡在门外）；§45.3 的塌陷发生在 ≤32K 的多条同刻冷入——正是 agent 短轮次风暴的形状。
  保留为待门禁票，不否决。

## 47 · 臂 B 门禁与定档：`--prefill-slots 2` 进生产（2026-12-03 08:29-08:52，4 卡 `bin-ff` `cd8706fffcfc`）

**门禁（臂 boot，`logs/legion-4-20261203-082958.log`，`eval/gate.sh 4 armB`）**

| 项 | 结果 |
| --- | --- |
| 窗口纯度 | 18/18 请求独享（净窗，无外来流量） |
| det ×3 | 六个夹具 sha 与锁定锚点**逐字节相同** |
| acc | 17/18，与锚点同行同值 |
| needle ×3 | `needle_ok: true`，units 5001，span 48.4 / 28.7 / 27.5 s |
| 冷层 | live 102,136 blocks / 577 states / 192.8 GiB，missing 0、foreign 0；ct-sweep stranded=0 |
| 启动 | model loaded 28.2 s，WARN/ERROR 0 |

**满窗复验（同臂，`eval/fullwindow.py run --n 4 --gen 512`，`AB_SALT=armB1`）**

- 4 条独立会话，`prompt_tokens=261,639` 全部一致（标定比目标多 7 token，由 gen 吸收，窗口不变式仍成立）。
- **3/4 打到 `edge_position=262,144`**（`finish=length`）；第 4 条 `finish=stop`（432 token 处自然收笔，属内容行为，非容量失败）。
- 同窗 `errors=null`，四流 tg 16.34 / 16.26 / 15.15 / 15.17，`sum_tg=62.9`，span 35.9 s，TTFT 5.38 / 4.68 / 0.85 / 0.14 s。
- ⇒ **臂 B 不牺牲满窗并发**，这是它进生产的硬前提。

**收益锚（§45.3 的形状）**

- ≤32K 多条同刻冷入（agent 短轮次风暴）：配对同序两 boot，聚合 **1,415 → 3,058 tok/s**。
- 机制：冷行不再四路同抢 micro-chunk 把引擎步拖到 ~7 s；串行化到 2 槽后每行更早出 prefill，decode 带更早回到快节拍。

**代价与纪律**

- 改 batch 形状 ⇒ 多流 greedy 可变，故走三门禁而非 bitwise 宣称；单行输出与锚点一致。
- 生产已 `lane.env` 追加 `--prefill-slots 2`（`lane.env.bak-*` 留回滚位），boot 归档 `20261203T005219-4c-legionboot20261203T085051`，8080 前门已复（`192.168.168.171:8080 → 127.0.0.1:8090`）。

**尚未结案的（不在本票内）**

- 复活 1.01 s 定时器补丁的 dev ladder 复跑（上轮被车道泄漏打断）。
- 层 2 rider 病根（`lend` / `micro_for`）：聚合乘算的唯一把手，仍待开工。
- UM 回退坏路径立案（§46.2 crash）：`cudaMemcpy: invalid argument` 不该是计算缓冲不足的下场。

## 48 · UM 回退坏路径裁决：坏的不是映射，是长度（2026-12-03 08:55-，卡 2/5 空闲态白盒探针）

**结论先行**

- §46.2 那次崩溃的机制**不是**"计算缓冲一部分落在 host 内存所以拷贝不合法"。六个轴的探针全部绿灯，
  包括按崩溃原样拼出来的形状（要 2,460 MiB、VRAM 只给 2,326 MiB、尾段 134 MiB 在 node 8 的钉死页上）。
- 能**逐字复现** `cudaMemcpy: invalid argument` 的只有一件事：**拷贝长度越过映射区间的末尾**。
  地址完全落在任何区间之外时，进程直接 SIGSEGV(status 139)——这正是 2026-11-30 21:44 那两次
  "CUDA error: invalid argument … signal 11" 死法的另一半。
- ⇒ 立案从"溢出路坏了"改判为"**溢出的步缓冲与按 `dst.nbytes()` 发拷贝的交接路之间有一处尺寸记账不一致**"。

**探针矩阵（`tools/ac922/spillcopy{,2,3,4,5,6}.cu`，nvcc 12.4 + `-arch=compute_70`）**

| 轴 | 形状 | 结果 |
| --- | --- | --- |
| 跨界源 / 跨界目的 | 本卡 ctx，`cudaMemcpyDefault` | ok |
| 全宿主角（vram 段=0） | 本卡 ctx | ok（且 `55cb4e4` 的拒绝只是策略，不是崩溃源） |
| 内核读 host 段 | ATS 路径 | ok |
| 异设备 ctx 发起 | 卡2(node0) 的区间由卡5(node8) 拷贝，跨岛 SYS | ok |
| 专用非阻塞流 async | `cudaMemcpyAsync` default / 显式 H2D | ok |
| graph 捕获→实例化→回放 | `--prompt-graphs` 的同款形状 | ok |
| 类型化拷贝 | `cuMemcpyAsync` DtoD / `cuMemcpyDtoDAsync` / `cuMemcpy3DAsync(src_type=DEVICE)` / `cudaMemcpyPeerAsync` | ok |
| **长度越过区间末尾** | 源在区间内、`len` 超出末梢 8 MiB | **`invalid argument`** |
| **地址不在任何区间** | `va + 2,460 MiB` 之外 1 MiB | **SIGSEGV 139** |
| 图缓存 + 区间已 unmap/release/free | 回放陈旧图 | `unspecified launch failure`（**排除**"纯陈旧指针"这一支） |

**顺带钉死的两条 NUMA 规则**

- `cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA)` **只接受设备自己的 host node**：卡2(attr134=0) 请求
  node 8、卡5(=8) 请求 node 0，都在 create 就 `invalid argument`。引擎走的正是 attr 134
  （`src/residency/cuda.rs:578`），崩溃日志里 `device=3 node=8` 与之吻合 ⇒ 落位没错。
- index→node 实测：0/1/2=`0004:04,05,06`→node 0；3/4/5=`0035:03,04,05`→node 8。

**日志相关性（`legion-4-20261203-074520.log`）**

- 3 次 `WARN out of VRAM for a step's compute buffer` ⇒ 3 次 `ERROR batch step failed error=external op
  failed: cudaMemcpy: invalid argument`，**无一例外**；全是 `stage=3 tokens=4096`，
  `need_mib=2971/2971/3109`，映射成 `vram_mib=2326 host_mib=134`。
- 标签定位：全仓只有 `src/residency/cuda.rs`（`copy_now`）和 `src/vision/gpu.rs` 两处会打印
  `cudaMemcpy:`。vision 塔在那次 boot 是开着的，但它的拷贝发生在**步外**（请求侧编码），而报错来自
  `batch step failed` 这条**步内**路径 ⇒ 失败的是 dataflow 的残差交接
  （`src/model/core/exec/dataflow.rs:304`、`:917`，长度取 `dst.nbytes()`）。

**已落地（本 commit）**

- `copy_now` 失败时把两端区间的 base/size/类型与越界量一并写进错误串——取证零热路径成本。
- `LEGION_COPY_RANGE_AUDIT=1`（见 `docs/debug-env.md`）：发拷贝前先比对区间，越界就**拒绝并报警**，
  把一个必然 `invalid argument`/SIGSEGV 的步变成一条可读错误（默认关，代价是每次两回驱动查询）。

**仍待结案（下一步，dev 2 卡）**

- 越界发生在 `dst`（stage 的图输入）还是 `src`（上一 stage 的 mailbox），以及差多少——只有带
  `LEGION_COPY_RANGE_AUDIT=1` 的实机一行能定。复现配方：`--long-pipeline-micro 8192` +
  `--prompt-graphs 1` + expert-profile，用深窗把每卡 VRAM 挤到 spill 线以下。
- 定论之后才有资格谈修法是"按边界拆成两次拷贝"还是"修正 mailbox/计算缓冲的 `nbytes` 记账"；
  在此之前 §46.2 里"候选 1（多行 gather/compute 缓冲 VRAM 预算）"只算**半个**原因：预算紧确实招来
  spill，但致死的是 spill 之后的那次长度。

### 48.1 相关性重测：spill 与崩溃不相关，共同项是 `lend`（705 个 boot 的交叉表 + 2 卡 dev 复现）

**交叉表推翻了"spill ⇒ 崩"**

- 崩溃 boot 里**多数根本没 spill**：`legion-2-20261128-095155/151230/205346/210636`、
  `legion-4-20261128-094928/095303`、`legion-4-20261129-081251/082458` 全部 `spills=0` 却报
  `cudaMemcpy: invalid argument`。
- 反例同样硬：2026-12-03 的 2 卡 dev boot（`legion-2-20261203-093412.log`）在**生产同款旗标**
  （`--prompt-graphs 1`、`--long-pipeline-micro 8192`、expert-profile、审计开）下 **12 次 spill + 4 次
  `expert cache lent to a long prompt`，零错误、审计零报警**，两条 200K 请求正常收笔。
- ⇒ §46.2 的"3 次 spill 后必崩"是那一个 boot 的巧合。**spill 既非必要也非充分**，"UM 回退路径坏了"这个
  立案口径作废。

**真共同项**

- 无 spill 的那批崩溃现场一致：`expert cache lent to a long prompt` 之后 **~1.1 s** 报
  `batch step failed error=external op failed: cudaMemcpy: invalid argument`，随后
  `POST /v1/chat/completions 500`、`expert cache restored, refilling`
  （`legion-4-20261128-094928.log` 逐字）。lend 才是把 KV 挤进专家 VRAM 的那个动作。
- 代码上唯一没设防的越界面正是它牵出的那条拷贝：**接收侧**
  `copy_now(to, mail.entry(s, m), dst.nbytes())`（`src/model/core/exec/dataflow.rs:917`）。
  发送侧早就有守卫（`:666` 的 `a residual of N bytes over its mailbox's M`），
  但 box 的尺寸是 `shape 0 的每 token 字节 × max_tokens`（`:788`）——奇数 chunk 的 padding 让二者
  不等时，接收侧就把长度读出去。已补同款校验（本线 commit）。

**三种签名对照（决定"看到哪行日志该往哪查"）**

| 现场 | CUDA 的答复 | 历史对应 |
| --- | --- | --- |
| 拷贝长度越过映射区间末尾 | `cudaMemcpy: invalid argument` | 本票全部崩溃 boot |
| 地址不在任何区间（借池回收后） | 进程 SIGSEGV，status 139 | 2026-11-30 21:44 的 signal 11 |
| 捕获图回放时源区间已 unmap | `unspecified launch failure` | 未见，可排除"纯陈旧指针"一支 |

**顺手了结的一笔账**

- `asked_mib = need_mib − 512 MiB` 只出现在"`bytes` 已经把 `LENT_SCRATCH`(`src/model/core/exec.rs:496`
  = 512 MiB) 算进去"的那些步；映射的区间始终覆盖 asked。所以"少 512"是**口径**，不是漏映射——
  这正是 §46.2 里让人怀疑计算缓冲没分够的那半行日志。
- 复现配方留档：`/data/work/legion/lane-dev48.env`（换 `LEGION_BIN`/独立 conv-disk/端口 8096）+
  `LEGION_ARM="--long-pipeline-micro 8192 --prompt-graphs 1"` + `LEGION_COPY_RANGE_AUDIT=1`，
  夹具 `eval/spill-repro.py`（自带 55.4 tok/行 的冷内容校准；重复 filler 会被块链去重，量出来是
  14K tok/s 的"假冷"，别再拿它当冷 prefill 用）。

## 49 · 生产 boot 的窗口账单：聚合塌方不是引擎缺陷，是"同窗流数=1"；字节账推翻借来的 61% 口径（2026-12-03 08:50-10:20，4 卡 `bin-ff` :8090 真实 agent 流量，`tools/ac922/prodbill.py`）

留档纪律的落地件：`tools/ac922/prodbill.py <boot.log>` 读一个 boot 的日志，回答"每个窗口里站着几条流"，
再把 prefill/decode 的瞬时并发从 `request done` 的区间重建出来。三处日志各自会骗人，必须合读：
`piped round timing` 的有无（流水线是否跑过）、两站点的 `seqs`/`rows`（同窗流数 / MTP 验证行数）、
`request done` 的 `seconds - prefill_seconds`（把区间切成两段）。

### 49.1 生产事实（`logs/legion-4-20261203-085051.log`，82 分钟）

| 量 | 实测 |
|---|---|
| 墙钟 / 请求数 | 4945 s / 50 条（`POST /v1/chat/completions`） |
| 流水线轮 | **0 条**（整路径从未启用） |
| 窗口构成 | 3104 个采样窗口，**`seqs=1 rows=1` 占 100.0%** |
| 窗口时长 | `step_ms` p50 27.53 / p90 31.05 ⇒ 单流 **36.3 tok/s** |
| 深窗 tg | 64K-128K **35.7**，128K+ **36.1**，32K-64K 39.7 |
| 深窗 pp | 13 条 ≥100K 的请求，冷 prefill 232 s ⇒ pp 1664-1857 tok/s |
| 占空 | 解码 1417 s（28.7%）+ 预填充 414 s（8.4%）；余为无流量 |
| 瞬时并发 | **prefill 带 1x=100%，decode 带 1x=100%**（同刻从无第二条流） |

⇒ **聚合 = 单流 = 36**，因为生产流量本身就是串行的（0.6 请求/分钟，且区间不重叠）。
这不是引擎缺陷：`groups_of(1, G, min_group) = 0`（`src/engine/lm/pipe.rs:112`）在 1 条流时**必然**退回整步，
而上游对 `G=4` 的定价（§42）只在流同窗时才兑现。**聚合的天花板由同窗流数决定，不由引擎决定。**

### 49.2 字节账：专家只占 8%，"专家乘积 61%" 在这条线作废

每个采样窗口的字节（4 stage 求和，生产口径）：

```
dense 4.687 GB (89.6%) | exp_dev 0.342 (6.5%) | exp_host 0.079 (1.5%) | kv 0.103 (2.0%) | kv_host 0.017 (0.3%)
```

- **稠密权重吃掉 89.6%**，专家（设备+宿主）合计 8.0%，KV 2.3%。姊妹机的"expert product = 61% of window"
  是它那台 2×V100/不同调用形状的账，**本机不可移植，后续一律禁止引用**。
- `decode_mem_roofline_pct` p50 **20.8%**、`decode_link_gb_s` p50 3.3 GB/s ⇒ C=1 窗口**离带宽屋顶还差 4.8×**：
  每卡每 stage 读 1.17 GB / 6.9 ms = 170 GB/s = 单卡屋顶（894）的 19%。
  ⇒ **深窗单流是固定成本 / 访存延迟受限（GEMV 占用率不足），不是带宽受限**。
  这条直接解释了 §42 的行边际为什么只有 +2.9 ms：多一行的权重读早已被屋顶余量吸收。
- 反过来说：谁再提"堆带宽/换格式能抬 tg 天花板"，先解释这 80% 的空屋顶。

### 49.3 `--spec-depth-stop 65536` 的真实价格：tg 只值 ~10%，但它是流水线的成窗闸门

`src/cli/serve/adaptive_settings.rs:60-66` 自述定价来自 **2 卡 layer split** 的 "+5-7% @1-8K / −2-3% @32-131K"。
本机按深度分桶实测（同一 boot 内 32K-64K 允许草稿、64K+ 关闭）：**39.7 → 35.7（−10%）**，
即深窗留草稿大约值 10% tg，代价是每 verify 行对全上下文付注意力。真正的后果是间接的：

- 深窗里 `rows` 恒为 1 ⇒ 单流窗口**既没有 MTP 行、也没有第 2 条流**可以切进 ≥2 组；
- 于是 `groups_of` 退 0、`can_pipe` 无从谈起（`--pipeline-*` 一族的红利在深窗 C=1 上**结构性拿不到**）。

⇒ 裁决：闸门在"深窗 + 串行流量"这个组合上是双重损失（−10% tg + 断掉流水线成窗的唯一料源）。
但**不能简单关掉闸门**：上游同机型实测 `--pipeline-mtp-split` 之外还给了 C=1 −3%、32K prompt −33%，
说明深窗多行的 PP 侧代价真实存在。要翻案必须按 49.5 的成对臂量。

### 49.4 上一 boot 的对照（`logs/legion-4-20261203-082958.log`，20 分钟，混合负载）

| 窗口分桶 | n | window_ms p50 | 每流 tok/s | 乘算后 |
|---|---|---|---|---|
| `whole seqs=1 rows=1` | 208 | 25.03 | 40.0 | 40.0 |
| `piped seqs=1 rows=1` | 148 | **11.76** | 85.0 | 85.0 |
| `piped seqs=1 rows=2` | 5 | 14.13 | 70.8 | 70.8 |
| `piped seqs=1 rows=3` | 40 | 16.20 | 61.7 | 61.7 |
| `piped seqs=2 rows=2` | 113 | 13.03 | 76.8 | **153.5** |

- `seqs` 是**组内**流数、`rows` 是该组序列的 MTP 验证行数（`rows ≥ seqs`），**单看 `rows` 会把"验证行"误读成"并发流"**；
  本节的结论全部改用 `seqs` 计数，`prodbill.py` 按 (路径, seqs, rows) 三维分桶。
- 同一条轮线上还有 `verify=`（本轮是否为目标验证步）与 `in_flight=`（同时在飞的组数）：
  `verify=false` 的轮不提交 token，所以**任何"1000/round_ms"都只是上界**，不能当 tok/s 引用（§49.7 已据此收回一处归因）。
- 注意"每流 tok/s"是 `1000/window_ms` 的下界：MTP 每轮可提交 >1 token，真值见 `request done` 的 `decode_tok_s`。
- 该 boot 的短窗（0-8K，n=61）实测 tg p50 **76.1**，深窗（64K+）只有 16-20：与 49.1 的深窗 36 一起说明
  **深度税 ~2×** 与 **是否进流水线** 强相关，两者在日志里目前不可分离，需要 49.5 的臂去分。

### 49.5 待测（全部需要 4 卡净窗：先断 8080 前门，bench 前报备）

| 臂 | 内容 | 判据 | 质量账 |
|---|---|---|---|
| P1 | 短窗 C=4（4×8K×1024 tok，`--pipeline-groups 4 --pipeline-min-group 1`） | 与上游同机型的 **C=4 129 / C=8 171**（`src/cli/serve.rs:700-715`）对表：≥120 ⇒ 引擎与上游同档，94.8 的缺口纯属深度 | 中性（同配置） |
| P2 | P1 + `--pipeline-mtp-split` | 上游给 129→137 / 171→188，但 C=1 −3%、32K pp −33%；本机须同时读满窗 spill 是否上升（末段只剩 6 层） | 换层切分 = 非 bitwise，三门禁 |
| P3 | `LEGION_DEBUG_SWAP_OVERLAP=0/1/2` 配对 | 该族 bit 中性（`src/residency/experts/tests.rs:507`），2 档已是生产默认；判据 §42.6 新尺的每 stage busy | 免三门禁 |
| P4 | `C=5, G=4` 真满窗 | §42.5 预言 agg≈95-100、每流≈19 | 中性 |
| P5 | 深窗 `--spec-depth-stop 0`（翻闸门） | 49.3 的两笔账：tg 是否 +10% 以上、pp 是否塌到不可接受 | 闸门翻转改步序 = 非 bitwise，三门禁 |

### 49.6 结论与排序

1. **生产聚合的第一矛盾在负载形状**（同刻 1 条流），不在引擎：先把"让流同窗"的手段（客户端并发 / replicas / 尺寸感知准入）摆到台面上，
   再谈引擎侧的 +12%。
2. 引擎侧仍未摘的最大单票是 **`can_pipe()` 的 lend 否决**（`src/model/core/exec/pipe.rs:169` + `src/engine/lm.rs:9186`）：
   冷长 prompt 期间整批退回整步（49.4 的 25.03 vs 11.76 ms ⇒ 上限 **2.13×**）。82 分钟里命中 8 次 lend、8 次 restore，
   每次回填 `hit_rate` 从 0.61 爬到 0.94 要 15-20 s，这段正是深窗塌方带。
3. **借来的口径全部作废**：61% 专家乘积、以及任何由它推出的"堆带宽/换格式抬天花板"，都要按 49.2 的 89.6% dense / 20.8% 屋顶重述。

### 49.7 同一 boot 满负载后的总账（10:20-10:52，外部 agent 流量在场，`bootlog/legion-4-20261203-085051-PROD4.*`）

同一把尺在负载起来后重跑（142 条请求、9658 个采样窗口），前两节的结论被**加强**并新增两条：

| 窗口分桶 | n | window_ms p50 | 聚合口径 `seqs/window_ms` |
|---|---|---|---|
| **`whole seqs=1 rows=1`** | 3876 | **27.64** | 36.2 |
| `piped seqs=1 rows=1` | 1930 | **10.02** | 99.8 |
| `piped seqs=1 rows=2` | 1759 | 15.69 | 63.7 |
| `piped seqs=1 rows=3` | 522 | 18.90 | 52.9 |
| `piped seqs=2 rows=2` | 1354 | 12.01 | **166.6** |
| `piped seqs=2 rows=4` | 72 | 28.42 | 70.4 |
| `piped seqs=3 rows=3` | 136 | 13.26 | **226.3** |

1. **倍率不能直接用 round_ms 相除（本节初稿在此过度归因，已收回）**：`piped` 轮里混着
   `verify=false` 的草稿轮（0 token 提交）与 `rows=1/2/3` 的不同提交量，`round_ms` 是"一轮墙钟"
   而非"一个 token 的墙钟"。安全的读法只有两条：
   ① **端到端**：管成形时（`seqs≥2` 或 MTP 行在飞）本 boot 的短窗真实 tg p50 **76.1**、
   管从未成形的深窗整步 **36.2**；② **窗口结构**：整步桶 27.64 ms、`piped` 桶 10-19 ms，
   比值只说明"轮更短"，不说明"每 token 更快"。
   ⇒ 结论仍成立但强度降一档：**本 boot 83.7% 的窗口 `seqs=1`、流水线从未成形，聚合就等于单流**；
   而成形后的倍率必须由 §49.5 的 P1 臂在净窗上直读 `decode_tok_s` 之和，不能用这张表冒充。
2. **`rows` 不是免费午餐**：同一 `seqs=1` 里 rows 1→2→3 把轮从 10.0 拖到 15.7/18.9 ms（每 verify 行 ≈ +4.4/+3.2 ms），
   这是 49.3 深窗闸门"每行对全上下文付注意力"的本机直读值；但它同时把 `d` 抬上去（草稿步填满气泡），
   净效应必须按臂量，不能只看这一列。
3. **复活税带已消失**（`eval/revive-queue.py` 本 boot）：`tax band 0.9-1.1 s: 0 of 5`，hydrate 组
   queue p50 **623.9 ms**（定档前是 1013.8）⇒ F1+F3 已在生产件里生效，**本票可结案**；
   剩余 ~0.5 s 只能由 F2（同 boot 自有写免哈希）继续压，而那弱化完整性门，**等用户拍板**。
4. **新的头号延迟矛盾：冷入准入排队，不是引擎慢。** 按深度分桶的 `queue_ms`：

   | 深度带 | n | p50 | p90 | max | 中位 cached% |
   |---|---|---|---|---|---|
   | 0K-8K | 20 | 18 ms | 579 ms | 623 ms | 0 |
   | **8K-32K** | 54 | **5.57 s** | **53.9 s** | **64.7 s** | 0 |
   | 32K-96K | 25 | 5 ms | 16 ms | 686 ms | 99 |
   | 96K-160K | 41 | 7 ms | 29 ms | 7.6 s | 99 |
   | 160K+ | 4 | 6 ms | 6 ms | 6 ms | 99 |

   等待最长的 6 条全是 `prompt≈8535 cached=0 prefill≈16-21 s`（冷入新会话），
   而 99% 缓存命中的深会话 `queue_ms` p50 只有 5-7 ms。`/v1/stats` 抓到 `running=1 waiting=0`
   的瞬间里 **`kv_blocks_used=18049 / 22360 = 80.7%`**（block=64 token，总 1,431,040 = VRAM 251,392 + host 1,179,648）
   ⇒ **池子被"已停放的深会话 KV"占住**，新冷入只能等驱逐/回收，与算力无关。
5. **并且这两件事被代码锁成互斥**：`src/engine/lm/preempt.rs:52-76`——`--kv-admission on-demand`
   （按步增长 + 抢占最廉价受害者）**在 `--pipeline-groups > 1` 时被拒绝并回落 `reserve`**，
   理由是"a group's sequences cannot leave between its stages"。
   ⇒ **本道的 2.2-2.8× 流水线红利与"抢占式准入"在现设计里不可兼得**：买了流水线，准入就只能是整段预留。
   这正是用户提的"尺寸感知请求池 / 小请求多调度 / 大请求少驱逐"要落的刀口：
   **让抢占发生在组边界（而非组内）**，两者才同时成立。这条应从"挂账"升为二开首票候选，
   与 §42.7 的 `can_pipe()` lend 否决并列。

### 49.8 现网真实聚合（同一 boot 到 10:57，`tools/ac922/prodbill.py` 的 token-over-interval 口径）

前面所有"聚合"都是配对夹具里的稳态值。现网的真实值必须按**产出 token 除以它们占用的时间**来算，
不看单流均值：

| 口径 | 实测 |
|---|---|
| 完成 token 总量 | 180,365（152 条请求，7514 s 墙钟） |
| **聚合（除墙钟）** | **24.0 tok/s** |
| **聚合（除解码带 3827 s）** | **47.1 tok/s** |
| 同刻平均解码流数（时间加权） | **2.23** |
| 解码带并发构成 | 1x 60%、2x 16%、5x 10%、9x 4%、其余 <5% |
| 分深度真实 tg | 0-8K 43.3 · 8-32K **17.8** · 32-64K 39.7 · 64-128K 35.6 · 128K+ 24.5 |

三条读法：

1. **现网跑在自身稳态能力的 1/4 到 1/2**：§42 在同一 4 卡形状上量到的满窗暖态是 94.8，
   而现网解码带只有 47.1。差距不是算力，是**窗口结构**（60% 的时间只有一条流在解码）。
2. **受害者是短轮次，不是深窗**：8K-32K 带（agent 的常规追问）真实 tg 只有 **17.8**，
   而 64K-128K 深窗是 35.6。这与"深窗被饿"的直觉相反——**深会话把引擎带占了，短轮次在缝里跑**。
   这条是 `--itl-target`/公平性（`src/engine/slo.rs:72` 的 groups>1 互斥）第一次拿到本机反向证据。
3. **空闲占掉 49% 的墙钟**（7514 s 墙钟里解码带只有 3827 s），所以"聚合 24"里有一半是
   **没有负载**，不是引擎慢。对外报数必须同时给这两个口径，否则会把自己的稳态能力误报成 4× 缺口。

### 49.9 真实流量回答"引擎会不会乘算"（`tools/ac922/tgcores.py`，085051 boot 全程，只读日志）

配对夹具只能问"C=n 的净窗聚合是多少"。日志里已经有现网那份答案：对每条请求，把它的解码区间
与其它请求的解码区间求交集，得到**时间加权的同刻流数 C**，再按 C 分桶看 tg 与该桶跨度上的聚合。
样本 196 条请求 / 200,188 token / 4443 s 跨度，聚合 **45.1 tok/s**。

| 同刻流数带 | n | tg p50 | C 均值 | 理想线性 (tg×C) | 实测聚合 | 每流占 solo | 朴素 1/C |
|---|---|---|---|---|---|---|---|
| 0.0-0.5x | 85 | 34.0 | 0.01 | 0.3 | 34.0 | 100% | — |
| 0.5-1.5x | 36 | 36.3 | 0.92 | 33.3 | 46.3 | 107% | — |
| 1.5-2.5x | 8 | 15.2 | 2.05 | 31.2 | 18.2 | 45% | 50% |
| 2.5-4.0x | 37 | 21.2 | 3.51 | **74.4** | **64.4** | **62%** | 31% |
| 4.0-9.0x | 30 | 11.5 | 6.82 | 78.4 | 54.5 | 34% | 15% |

按请求自身深度再切一刀（谁在受害）：

| 深度带 | n | tg p50 | solo n / p50 | ≥1.5x n / p50 | prefill 重叠 |
|---|---|---|---|---|---|
| <32K | 89 | 22.4 | **0** | 64 / 15.6 | **0.32** |
| 32K-128K | 46 | 35.6 | 45 / 35.6 | **0** | 0.01 |
| 128K+ | 61 | 32.4 | 40 / 33.0 | 11 / 14.6 | 0.10 |

四条读法：

1. **批处理本身没问题**：C≈3.5 带实测聚合 64.4 = 理想线性的 **87%**，C≈6.8 带 **70%**。每流 tg
   在 2.5-4.0x 带保住 solo 的 **62%**，而"每窗只提交一行"的朴素轮转只有 31% ⇒ 引擎在同一窗里
   确实多行提交，pipelined 的形状红利在本机是真的（§49.7 的 2.2-2.8× 倍率与此一致）。
2. **缺口在同刻与排队，不在乘算**：`<32K` 带 89 条里 **solo n=0**——短轮次永远和深流共享同一段
   时间，且 prefill 重叠 0.32（三条里有一条正在补 prefill）。`32K-128K` 带 45/46 条是 solo。
   所以 §49.8 那个"8-32K tg 只有 17.8"不是引擎惩罚短行，是**短行和深行抢同一个准入闸**：
   queue_ms p50 5.6 s / p90 53.9 s（49.7）才是它慢的直接原因。
3. **排序修订**：二开首票仍是 `can_pipe()` 的 lend 否决（`src/model/core/exec/pipe.rs:169` +
   `src/engine/lm.rs:9186`，它决定同窗能不能有第二行），但**验收口径换成聚合**：目标从"others≥2 档
   tg ≥15"抬到"2.5-4x 带每流 tg 从 21.2 → ≥25，聚合 64.4 → ≥85"。同时把 49.7 的**准入锁**
   （`src/engine/lm/preempt.rs:52-76`：`--pipeline-groups>1` 时 on-demand KV 准入被拒、回落 reserve）
   提到并列优先级——它决定短轮次能否插队，而插队是现网 <32K 带唯一缺的东西。
4. **口径警告**：这里的 C 是时间加权，同桶内请求深度不同（深窗 solo 33.0、短窗 solo 43 附近），
   所以"每流占 solo"只在**同桶内**可比，不能跨桶读成"深窗比短窗慢"。样本含 7 条非夹具请求
   （prompt 13345），它们是真实流量，不必剔除。

## 50 净窗阶梯：上游对平、深度曲线、以及 39→91 那一段

夹具 `tools/ac922/aggbench.py`（89bdee31 起 prompt 在主线程串行构建、prose 表加锁；此前满窗臂
在四个线程里同时建表，`requests_ok: 0` 直接出局），读数用 `tools/ac922/ladder-audit.py` 按臂时间窗
直读日志复核（`aggbench` 的自计数对"提前停笔"的流会漏计）。

**净窗三条件本轮才凑齐**（见行动路径 0.1）：生产进程 `legion-lane.sh 4 stop`、lane 用非生产端口、
且 `LEGION_HOST_BIND=127.0.0.1`（1c562db6 加）。上一个"独占端口"的 boot 仍收到 4 条非夹具请求
（prompt 13345、completion 2048，11:34-11:36 每分钟一条），所以本表只取 `foreign=0` 的臂。
boot=`legion-4-20261203-113021.log`，件 `bin-ff`(06e06f4)，`--pipeline-groups 4 --pipeline-min-group 1`
`--prefill-slots 2` `--spec mtp --spec-depth-stop 65536`，四卡 0,1,3,4。

| 臂 | C | 窗口 | cold | **聚合 tok/s** | 每流 p50 | 每流/solo | 窗口形状 p50 |
|---|---|---|---|---|---|---|---|
| s8c1 | 1 | 8K | 0 | 75.4 · 76.7 | 75.4 | 100% | `whole/1/1` 24.3-25.0 ms |
| s8c4 | 4 | 8K | 1 | **187.1 · 197.7** | 47.0 · 50.3 | 62% · 66% | `piped/1/2` 11.9 · `1/3` 12.4 |
| s8c8 | 8 | 8K | 0-2 | **180.6 · 213.5** | 23.0 · 26.8 | 31% · 35% | `piped/2/2` 8.8-9.0 (n≈305) |
| d32c4 | 4 | 32K | 0 | **123.8 · 93.6** | 31.3 · 23.7 | 41% · 31% | `piped/1/2` 13.7-16.7 |
| d96c4 | 4 | 96K | 0-1 | **92.4 · 91.5** | 22.9 | 30% | `piped/1/1 rows=1` 8.4 (n≈1010) |
| fullc4 | 4 | 260K | 3→0 | **39.0（冷） · 90.7（暖）** | 6.3 · 23.5 | 8% · 31% | `piped/1/1 rows=1` 10.0 |

五条结论：

1. **P1 成立：引擎侧不落后上游，短窗并发反而更高**。上游同机型（4×V100、UD-Q4_K_XL、`--det`、
   `min-group 1`）给的是 C=4 **129** / C=8 **171**（`docs/serving.md:51`）；本机净窗 **187-198** /
   **181-214**，即 **+45~53%** / **+6~25%**。所以现网那 24-47 的聚合不是引擎档次的缺口，
   是负载形状（§49.6/§49.9）与冷入风暴（下面第 4 条）。
2. **并发效率两条独立测量对上**：净窗 C=4 每流 62-66% of solo，C=8 31-35%；真实流量 §49.9 在
   C≈3.5 带给出 **62%**。同一个数从两条完全不同的路量出来 ⇒ 可信。读法：C=4 时引擎买到了
   2.6×solo 的聚合（`groups` 重叠 + MTP 的 rows=2/3），C=8 时只买到 2.8×（每窗 seqs 涨到 2 但
   rows 掉回 2，接近 1/C 轮转）。**8 路不是甜点位，4 路是**。
3. **深度曲线在 32K 处断崖、之后平**：C=4 固定，聚合 190（8K）→ 124/94（32K）→ 92（96K）→ 91（260K）。
   96K 起窗口形状变成 `piped/1/1 rows=1 verify=false`——那是 `--spec-depth-stop 65536` 的闸门在生效
   （`src/spec/adaptive.rs:43`），上游自测同机型深窗 MTP 是 **−2~3%**（`src/cli/serve/adaptive_settings.rs:59-66`），
   所以闸门留着是对的；断崖本身是**每行对全上下文付注意力 + KV 走 host tier**，与卡数无关。
   **满窗暖态 90.7 与 §42 的 94.8 同档**（−4%，落在 §42 记的 boot 内摆幅里），满窗能力没有被后续改动倒退。
4. **39 与 91 是同一个臂的两遍**：k1 三条冷入（1.02M token 的 prefill/hydrate，wall 868 s ⇒ 有效
   1171 tok/s）期间，四条流的 decode 只能捡窗缝，每流 3.6-6.3。这正是现网日志里 **93% 墙钟在
   prefill** 的那一幕，也第一次给"请求池 / 尺寸感知准入"这张票定了价：**它买的就是 39 → 91 这一段**，
   不是稳态 tg。判据应当是"冷入风暴内暖流 tg 的谷值"与"第 4 条开解码的 wall"，不是聚合末位。
5. **PP 侧仍有一笔未追平的账**（本表顺带量到，另立案）：本机单流冷 prefill **1330-1816 tok/s**
   （8K-98K，`prompt/cached==0` 的 `prefill_seconds` 直读，n=14），上游同机型文档给 32K prefill
   **5239-5802 tok/s**（`docs/serving.md:51-52`）。差 3-4×。形状嫌疑按便宜到贵：`--max-batch-tokens 8192`
   / `--long-batch-tokens 16384` 的块太小（prefill 步 10240 token 要读 406 GB 权重、`link_gb_s≈45`
   即 74% 来自 host 的专家流读，块越大摊得越薄）、`--expert-heat-pass-cap 1`、q8 KV 与 `--qsa-scores-tc`
   的组合。这条与"每步读遍全部路由专家"（`docs/serving.md:57` 原文）是同一个矛盾，**但它不在本轮净窗
   阶梯的验收范围里**，先记账：动它要先解决每卡只剩 1.3-1.4 GiB 空闲的 compute buffer 预算。

## 51 上游 `836-share-bufs` 分支评估：与我们的四条重叠、试合并只有 1 行真冲突（2026-12-03 12:40-12:55，Mac worktree 静态审计，未上机）

**分支是什么**（`upstream/836-share-bufs`，7 commits，12 文件 +602/−52，叠加在我们已含的 main `e3884b20` 之上）：
单 stage + `IntegratedGpu`（GB10/Spark）+ `--deterministic`（全部图 fresh plan）三条件齐时，3 个保留 prompt graph
共享 load 期预留的 **2** 块 compute buffer，KV fit 按 2 块计费（`prompt_buffers`/`kept_as_reserved`）；生长 OOM 则整
lane 退回私有 buffer、kept graphs 砍回 fit 计费数（`leave_lanes`/`keep_as_charged`）。4K 步多释放 ~2.7 GiB、kept 2→3。
**三重 gate 决定它对我们是静态死路径**：`wanted()` 要求 `DeviceKind::IntegratedGpu`（我们 V100 是离散卡），
`sharing()` 要求单 stage（我们 `--pipeline-groups 4`）。直接红利吃不到，价值在机制印证与二开参照。

**四条重叠（按我们已有发现对号）**

1. **候选①被上游实证**（§46/满窗 500 事故的机制同族）：per-graph compute buffer 是并发/kept 图的硬税——
   文档行给了同款数学（8192 步每图 ~4.4 GiB、12288 ~6.7 GiB，装不下就 `prompt steps keep fewer graphs`）。
   其共享方案（两块轮转、"绝不 plan/grow 运行中图占用的那块"、fresh-plan 前提）就是我们二层候选
   **"gather 缓冲多行共享"的现成设计参照**；若要吃到，二开点是放开 `DeviceKind` 门——V100 16 GiB 上这笔
   账比 Spark 更疼，收益方向成立，数值未证。
2. **记账 bug 同类**（对表 conv-tier `scan()` 漏计 states 案）：`d9fd16eb` 修"共享 buffer 的
   `allocator_size()` 按图重复计费"，口径改成"计丢弃图实际释放的字节、共享块只计一次"。我们的 conv-tier
   记账补丁 apply 前应把两处账本对齐成同一风格（`kept_bytes`/`lanes_used_bytes` 的算法是模板）。
3. **质量纪律再收紧一档**（最重要）：他们证实**非 fresh plan 时 allocator 复用继承 donor 的 plan，改变
   ggml-cuda 融合 ⇒ 不动 batch 形状也能动输出 bits**。我们旧口径"改形状⇒三门禁"要升级为
   "**内存布局/复用拓扑本身是质量变量**"。后续 lend/micro_for 二开必碰此区。
4. **lend 耦合同源**（§49 的 rider 病根 `lm.rs:7903` lend⇒`can` 恒假）：分支显式处理 `lend_experts` 与
   kept graphs 的交互（lend 时不 reserve；restore 后 `keep_as_charged` 回到 fit 计费）。上游正在动我们二开
   的同一子系统——**我们的抢占/lend 补丁必须基于含这 7 commits 的树写**，否则 `exec.rs`/`ready_buffers.rs`
   hot zone 冲突；且"restore 回填提速"票在合并后要重锚。

**试合并实测**（`git merge-tree --write-tree HEAD upstream/836-share-bufs`，tree `dab56c7a`）：

- 冲突只有 2 文件：**代码侧仅 `src/engine/lm.rs` 1 处 3 行**（`:5232`）——我们包 `capped_graphs(cfg.prompt_graphs, …)`、
  他们包 `charged(…)`（=`prompt_buffers(kept, buffers_shared)`，对我们 gate 下是恒等）。裁决 = 先 cap 再 charge
  复合（`fit_with(ring, true, charged(capped_graphs(…)))`），一行，语义无歧义。
- 另一处 `docs/run/spark/qwen38-flash-next-nvfp4-1x.md:86` 是文档行双改，保两家注记即可。
- `exec.rs`/`ready_buffers.rs`/`budget.rs` 全部自动合并干净。**合并成本 ≈ 0.5 小时**，不构成 bump 阻塞。

**12-06 13:4x 复核**（分支已含 `3ea971ff` = merge main；对当前 `HEAD 23b741a1` 重跑
`git merge-tree --write-tree`）：**代码冲突仍只有 `src/engine/lm.rs` 一处**，裁决不变
（先 `capped_graphs` 再 `charged`）。另核对其 gate 明文
（`mode != ExpertMode::Cache && cfg.tp <= 1 && 单 stage`）：我们生产正是 `--experts cache` + 4 stage，
**三重 gate 全不满足 ⇒ 该分支对我们仍是静态死路径**，只作 `exec.rs`/`ready_buffers.rs` 的冲突源记账，
不构成待办。

**未验证清单**（诚实记账）：文档数字全部是 Spark 自测（+2.7 GiB、kept 2→3、大步 prefill +4.7~9%、
`--prompt-step-grid 4096` 与 4K 步 fixed-prompt hash 全匹配）——本机零复现；"放开 DeviceKind 门移植"的收益
是推演。**其中 grid 那条直接服务 §50.5 挂账 #1（冷 prefill 3-4× 缺口）**：bit 保持的大块档，若上机验证成立，
绕开了"质量换速度"红线；前置仍是每卡 1.3 GiB 空闲，与本节的 buffer 共享互为解锁条件。

**行动挂钩**：① 下次 bump 把这 7 commits（或 #836 合入 main 后）一并跟进，冲突裁决按上文一行处理；
② ~~conv-tier 记账补丁待 apply~~ **结案**：`ba740998` 已在树且已在生产件 `06e06f4` 内（本轮核实），其“计实际持有字节、sidecar 计进墙”与 #836 的 `kept_bytes` 口径同族，无需再对齐；③ 二层 `can_lend`/`micro_for` 二开改在含 #836 的树起分支；
④ 挂账 #1 复测臂加 `--max-batch-tokens 8192|12288 + --prompt-step-grid 4096`（需安静窗口 + det 门对照）。


## 52 NVFP4 冷 prefill 裁决：7.6× 是权重路径，不是形状（2026-12-03 14:12-15:10，卡 2/5，`bin-ff`，`/data/work/nv4ruling/run.sh`，A/B 两臂完成、C 在跑）

**为什么立案**：`ac922-aggregate-tg-configmap.md:15` 记过同 harness 冷 prefill NVFP4 719 s vs UD 106 s（6.8×），
疑因"那辆道 `--max-batch-tokens` 被截到 4096（形状税非权重税）"，从未裁决。NVFP4 要铺生产，这一票是门。

**三臂同形对**（卡 2/5、同一 `bin-ff`、同一形状，只换 pack 和块；`eval/prefillsteps.py` 32K/65K/98K，
每级 2 reps、`PS_SEED` 每次现生文本防缓存命中）：

| 臂 | pack | 块 | 32K tok/s | 65K tok/s | 32K `prefill_model_gb` | 每 token 读 |
|---|---|---|---|---|---|---|
| A | UD Q4_K | 8192 | **1626** | **1400** | **650 GB** | 20 MB |
| B | NVFP4+pool | 8192 | **184** | **179** | **4652 GB** | **143 MB** |
| C | NVFP4+pool | 4096 | 在跑 | 在跑 | — | — |

**判词**：
1. **形状税假说死了**：B 用 8192 大块跑，还是 179-184 tok/s——719 s 旧案的"4096 截断"解释不成立；
   B 的速率与 11-26 验证记录（65K pp=203 s、4 卡）同量级，说明**这笔税从换型那天就在**。
2. **机制=读放大，不是带宽墙**：同为 32K prompt，NVFP4 比 UD 多读 **7.2×** 字节（143 vs 20 MB/token，
   而 NVFP4 权重字节只有 UD 的 ~一半 ⇒ 对权重本体的放大 ≈14×）；链路才 21 GB/s、`mem_roofline_pct 0.6`——
   不是路窄，是货多了 7 倍。
3. **热专家驻留不是原因**：两臂 boot 行相同（`long prompts keep the hottest cached experts kept_mib=0`），
   差别从 boot 起就只在权重路径。
4. **根因对上设计原文**（`docs/ac922-nvfp4-residency.md` §Implementation notes）：
   "**Staging is off for a scaled cache**（`ExpertResidency::scaled` gates `stages_entry`）: prompt steps
   read the tiered tensors **in place** … which is **the PP-can-yield trade**"——scaled cache 关掉了
   UD 赖以跑 1400 的 prefill-staging 环，prompt 的 grouped GEMM 直接从 C2C 对面读 tiered 张量，
   K-tile 逐 token-tile 重复读 ⇒ 放大。原文自己把这条叫"PP 可以让路"的代价，本轮只是给代价定了价：**7.2×**。

**对"NVFP4 铺开"的判定**：
- decode 侧成立且兑现（pool 短窗 32.1 ≈ UD 31.2，§1 位级对齐）；
- prefill 侧在 sm70 不可接受：冷入风暴的墙钟会乘 7.6（§49 的 93% prefill 占比再乘系数），多智能体场景直接不可用。
- **落地前置 = 让 scaled cache 重新吃 staging**（residency 原文的 "phase 2 may revisit"）：按字节原样把 NVFP4
  块+scales 拷进 staging 环、kernel 从 VRAM 原地反量化——放大从链路挪进 HBM（900 GB/s 吃得下），
  且不动字节不变量（不是当年被否的标量折叠）。刀口在 `ExpertResidency::scaled` 的 `stages_entry` 门 +
  staged-id scale view（phase 2 预留位）。
- 在这之前，**生产保持 UD**；NVFP4 车道保留为 dev 线（`bin-nvscale`/lane-nvfp4-4 的历史数据继续有效）。

**C 臂补记（15:55 跑完，双臂证据闭环）**：C @ 4096 = **183 / 172**（32K/65K），B @ 8192 = **184 / 179**——
两臂差 ≤6%，块形状对 NVFP4 prefill 无杠杆；A（UD @ 8192）= **1626 / 1400 / 1391**，限速 ~1298。
719 s 旧案的"4096 截断"解释正式作废。原始件归档 `/data/work/nv4ruling/{A,B,C}.{out,log,flags}`。

## 53. can() 归因账单落地：否决项直读 + "时空转换"的量化边界（2026-12-03，卡 2/5）

**件**：`bin-bill`（git `44abe4ee`，sha256 `0edc54da…`）。编译卡点的真因不是工具链：
`--features cuda` 漏了——feature 变了 build unit 哈希就变，新单元按 `GGML_CUDA=OFF` 重跑 cmake、
link 阶段自然找不到 `libggml.a`。教训：**dev 编译一律照抄 `build-audit48c.sh` 的六件套**
（toolset-12 + cuda-12.4 路径 + `CMAKE_CUDA_ARCHITECTURES=70` + `legion-tier-target` + `--features cuda`）。
账单本身：`FormationBill` 每秒一行 `decode window formation`，五个否决项与 `formed/starved`；
`LEGION_DEBUG_STEP_TIMING` 不设时计数器不占路（bit 中性）。det3 三跑一致；前 4 个 sha 命中
11 月锚，后 2 个（tool-call/长夹具）是 `--default-max-tokens 32768`/`--undeclared-tool-calls call`
配置演进的结果——**锚表需要按现配置重新登记一次**，dev 2 卡 boot 六值：
`e523274d cd6edae3 b8127a16 c69f819b d788cf68 e072e723`。

**冒烟（98K 深 + 2 短）**：42 行账，全部 `veto_lend=0 veto_cache=0 veto_geometry=0`。
深冷 prefill 期每行 `veto_prefilling=1`（引擎步被 chunk 占据、~5.6 s/步），短流墙钟 59 s 里
只有 ~9 s 在真解码——**风暴期短流的时间花在"等引擎步"，不是"窗里排不下"**。

**arm2（229K 满窗深 + 2 短在 prefill 尾）**：满窗地板复现（solo tg **23.1**，`exp_host_gb≈0.25-0.3 GB/步`）。
全程 **lend=0、cache=0、geometry=0**——`lm.rs:7903` 的 lend 在 2 卡形状从未触发：
`--resident-window-budget 1310720` 下 KV 走 host-tier 流式，专家缓存根本不被出借。
短流 tg 15.5 的真相：**每步 `decode_rows≤1` 的搭车采样**（`lm.rs:9525`：`decode_rows=decoding.len()×n_tok`），
一个 2-13 s 的 prefill 大步里，同批 decode 行每步只前进 1 个 token——rider 是**步粒度问题**，不是窗排不下。

**结论修正（覆盖 §50 的 lend 主嫌说）**：深窗聚合塌方的直接机制是
"**prefill 大步独占引擎步 + decode 行搭车采样率=1 tok/步**"；lend→can 恒假链路在本拓扑不存在。
由此，"时空转换"的账要这么算——把 prefill 切成 δ 时间片、decode 每片采样一次，
聚合收益 ≈ 步间隔从 2-13 s 降到百 ms 量级；代价由 §53 判别臂实测（chunk 变小 ⇒ 每步路由专家全量读税，
62K 崩 3.4× 的前科在案）。**先量 `chunk_tokens` 的"有效计算密度=产物字节/字节搬运"，再决定切多细**。

## 53 原始件补记：arm3 三臂（6×32K 并发形状；`/data/work/nv4ruling/bill{,2,3,3b,3c}.{log,out}`）

| 臂 | 负载 | 关键读数 | 判语 |
|---|---|---|---|
| arm3 | 6×28K 冷入、18 s 错峰、1024 tok | tg 5.4-8.5；混步 `chunk=[4072,15] decode_rows=9/12`；`step timing` 大步 3.5-16 s；**`decode step timing`=0** | 错峰<预填充时长 ⇒ 预填充长队不断，六流全程只在混步里每步 1-2 tok ⇒ **聚合塌方=步粒度，不是窗排不下** |
| arm3b | 先 6×28K 以 `max_tokens=1` 全部冷预填充，再同前缀+两 token 同时续发（cached 28480/28500） | 六流 span 34.5 s、聚合 **62 tok/s**（各流 11-16）；formation 出现 `formed=1`+`starved=6` | **纯 decode 多行窗能成形、能乘算（≈2.1× solo）**；单行轮转假说在暖路证伪 |
| arm3c | = arm3b，`max_tokens=3072` | 聚合 **65 tok/s**、span 38.7 s；账本同形 | 复测一致；流在 280-623 tok 自然 EOS，重叠窗口 ≥27 s |

三臂合计（全程 lend=0、cache=0、geometry=0 无一例外）⇒ **§26.2 两分支预测在 2 卡几何下落到
"未借走"分支并兑现乘算**；此前 4 卡深风暴 `-19%` 的穿插账属"借走"分支。rider 病根表述由此定稿：

> **深窗聚合 = min(暖路 ~2× solo 上限, 冷风暴期的 1 tok/混步)**。聚合塌方的开关是
> **"引擎步里还有没有冷 chunk"**（混步 2-16 s/步），不是 `can()` 的窗否决——`can` 在暖路一直为真。

**杠杆重排（覆盖 §层0-层2 的排序）**：
1. **混步步时本身**（深 chunk 的 2-16 s 里 QSA 扫描占大头）：这是风暴聚合的分母，也是 ⑥同刻去重/
   SpecPrefill 两票的新定价依据——省的是每混步的字节，不是轮次。
2. **冷深行进队数整形**（`--prefill-slots 1` 配对 A/B 已在队列）：错峰<预填充时长时把串行链缩短。
3. `LEGION_DECODE_INTERLEAVE` 只作为"未借走"带的钩子保留（4 卡浅中窗暖并发可用，深风暴仍 -19% 旧账在案，
   且 `d2h 700` 纪律注记继续适用）。
4. lend/组边界抢占二开降档：本拓扑 `can` 从不被 lend 否决，先不做；若 4 卡生产账（bin-bill 上线后）
   出现 `veto_lend>0` 再恢复该票。

## 54. 生产 4 卡 bin-bill 验证窗：三臂生产账 + 一次深冷风暴崩溃（2026-12-03 19:25-20:30 CST）

**门**：bin-bill 上生产（pid 174489）det3 三跑一致，六 sha 与 dev 2 卡 boot **完全相同**
（`e523274d cd6edae3 b8127a16 c69f819b d788cf68 e072e723`）——跨几何一致 ⇒ **新锚表锁死这六值**；
账单件位级中性得证。原始件 `/data/work/nv4ruling/{pb-cs131k,p2-131k,p3-262k,p3c}.out`，
boot 日志（含崩溃现场）归档 `bootlog/legion-4-20261203-192510-PROD4-BILL-crash.log.gz`。

**P1 · 冷风暴 4×131K（新种子，生产形状）**：墙钟 272.5 s、**聚合 3.8**、四流 tg
1.18/1.50/3.01/26.3——按准入级联排布（queue 0.95/3.5/53/100 s）。账本：混步
`chunk=[2047,8192]` 3.1-4.8 s/步、`decode_rows=1-2`、每步等待流只前进 1 tok；
`veto_prefilling` 全程主导，lend/cache/geometry **=0**。§53 结论在生产形状复现：塌方=冷 chunk 大步独占。

**P2 · 暖深窗 4×131K（A 相 max_tokens=1 → 同刻续发）**：**聚合 93.3**、四流 tg 23.3-23.5、
cached 99.97%、queue 5-1977 ms。机制定样：`groups_of(4,4,1)=4` ⇒ **四条单流行沿 4 stage 流水重叠**
（`rows=1 verify=true step_ms=21-27`），不是"多行同窗"而是"行随 stage 并行"——
这就是 131K 档聚合的健康态（≈3× solo）。

**P3C · 暖满窗 4×261K**：聚合 **10.5**（tg 2.86-2.88）——但窗被污染：D3 `cached=49152`
（24 slots × 8192 = 196K < 261K，**state ring 盖不住满窗行的追问链**），其 212K 重预填充以
6.0 s/步拖死整窗（其余三流全程 `veto_prefilling=1 starved=3`）。**满窗暖档的真实上限未测到**，
待 P5 式预热重试（每流行单独先暖一遍再同窗）。

**P5 · 崩溃（本窗最重要发现）**：同 boot 第二次 4×261K 冷风暴（P3C 之后 ~7 min，host KV tier
23904 MiB ≈ 4.5 条满窗行的容量被 8 条累计冷入压穿）：
1. A3 报 500：`cudaMemcpy: invalid argument: dst 0x83a0000000 in 0x83a0000000+1366 MiB device,
   src ...+160 MiB host`——目标区是 **lend 出去的分段**（lane.env 在案的 #248 bypass 区，
   作者 issue eelgaev/Legion#284 未落地）；
2. `expert cache restored, refilling` 之后 `GET_ROWS: invalid argument (device 0)` ⇒ **进程 abort**
   （不是 OOM：无 dmesg 记录、拷贝是"参数非法"而非"分配失败"）；
3. guard 判定 gone 后自拉的那次也没起成（无监听），lane.env 已回滚 **bin-ff** 重启，
   det3 三跑 = 锁锚六值、health 干净、VRAM 无残留。

**判语与后续**：
- 崩溃与账单件**无因果证据**（同件同形状一小时前 P3C 无恙；增量压力=同 boot 双 4×261K 冷入超 tier 容量），
  但"500 之后不降级反而 abort"是引擎真缺陷——**dev 卡 2/5 立项复现**：连打两轮 2×261K 冷风暴
  （2 卡装不了 4 条，用 2×2 复现 lend 归还路径）；若 bin-ff 同样死，按上游 issue 报（附 bootlog 归档）。
- state ring 容量票升一级：`24×8192 < 满窗行追问链` 会让**一条 miss 拖死全窗**（P3C 实测 -89% 聚合），
  候选=加 slots / 缩短 interval / 给"在飞重预填充行"设混步配额（不饿死同窗他行）。
- 生产定档不变：**UD、bin-ff、4 卡 0/1/3/4、8090+8080 前门、conv-tier 512G、TTL 0**。
  满窗暖档上限待 P5 式流程在干净 boot 复测。

**补记（20:30-20:35 的意外 bin-bill boot 也是数据）**：lane.env 回滚行插在了 PRODUCTION BILL 的
export 之前、后覆盖前，20:30 那次其实还是 bin-bill 起的——它跑了 det3 三跑 = 锁锚六值（**bit 中性
在第三个 boot、跨两代进程再证一次**），且无 P5 级负载时全程无恙。已把 `bin-ff` 追加为文件末行、
重启核验 `/proc/PID/exe=bin-ff`、git 06e06f4、det3 再合锚。前门 8080（proxy 2773496）在位。

## §55 · E1 state-ring 判别臂（dev 卡2/5，2026-12-03 20:44-21:00）+ 20:35 生产 boot 对照

**夹具**：bin-ff、port 8096、`CUDA_VISIBLE_DEVICES=2,5`、`--prefix-cache-states 24
--prefix-cache-interval 8192 --kv-host-tokens 786432`、新 conv-tier
`/data/cache/conv-tier-dev-e1`（128G/TTL 0）。协议：2×200K 冷（max_tokens=1）→ +90 s
D 追问 256 tok → +5 min E 追问。**判别目标**：P3C 的 `cached=49152` 类部分命中，是
async conv-tier 刷盘滞后（D 残 E 全）还是驱逐/环缺口（D &E 残）。

**结果：两波都满血复活，两案均不复现**：

| 波 | wall | ptok | cached | 复用率 |
|---|---|---|---|---|
| A 冷入 | 247 s / 467 s | 199775/199803 | 0 | 0（冷，预期） |
| D +90 s | 13.3 s | 199778/199807 | **199744** | 99.98% |
| E +5 min | 11.6 s | 199778/199807 | **199744** | 99.98% |

- `199744 = 24×8192 + 3136`：ring 覆盖末态之后 chain_run 把尾段也接上，缺口只有 block
  对齐级（34 token），**不是机制缺口**。
- dev 冷档数值仅供参考：2 卡形状下 step compute buffer 溢出走 UM（`spills into host
  memory` 仅 7 行，稳态未再刷），tg ~19-22 属预期内降级形状。

**对 P3C 的改判**：`cached=49152`（= 6×8192）**不能再用"ring 盖不住 261K"解释**——ring 容量
账（24×8192=196608）本来就不该给出 49152 这个数，它是**hydrate 半程**：4×261K 同窗风暴下
conv-tier 读回与 host-tier 驱逐竞争，恢复只完成 6 个 checkpoint 就被准入放行。E1 在静默 2 流
下无法复现该竞争，**判别臂必须回到 4 卡风暴形状**——与 C1（连打冷风暴超 tier 容量）合并成
同一个 prod-window 实验，等用户放行生产窗口一次做完。

**20:35 生产 boot（bin-ff，至 20:46 快照）**：26 请求 = 23 暖 3 冷。暖档 tg 中位 **79.7**
（浅窗 38.9-94.5）；~110K 深窗暖档 tg **40.6-41.4**、queue ~5 ms、cached ≈ ptok−60（99.95%）。
本 boot 无冷风暴 ⇒ 聚合 8.3 tok/s 只是 agent 突发间的空隙，**暖路健康态与 §54 一致**，
15:18 boot 的塌方只属于冷风暴窗。归档：`bootlog/legion-4-20261203-203441-PROD4-FF-SNAP.log.gz`
+ `.lane.env` + `.argv`（boot 留档纪律自本 boot 起执行）。

**C1 崩溃复现（在测，同 boot 续用）**：E1 的 400K 冷之上再打 2×196K（≈800K > 786432 tier），
随后三轮 revive（P/Q/R）逼 refill→GET_ROWS 路径；判据 = bin-ff 是否复现 P5 的 abort。
脚本 `/data/work/nv4ruling/c1b.py`，结果 `c1b.out`。

## §56 · C1 崩溃复现 = 无罪；Q0 抓到 P3C 型部分命中的活体（dev 卡2/5，21:07-21:32）

**C1b 协议**：同 boot 续用 E1 引擎，冷入再加 2×196K（累计 ≈1.18M token = host-tier
786K 的 1.5×、满窗行数的 4.5×），三轮 revive（P/Q/R）逼 refill→GET_ROWS 路径。

**判语一（安全）**：**bin-ff 全程无恙**——`invalid argument`/`GET_ROWS` 0 命中，P/Q/R 三波
全部返回。P5 的 abort 未能在 2 卡几何复现，与该形状下 lend 从不触发一致 ⇒ **P5 是
lend-buffer 区（4 卡）专属缺陷**，作者侧 #284 未落地，dev 侧复现无路，判死要等 4 卡窗口。

**判语二（机制，本窗真收获）**：Q0 `cached=188416 = 2944×64`——链在 2944 块断，缺 7366
token 重算（prefill 27.7 s、tg 表观掉到 6.2）；**同一行 11 分钟后重试 = 满血
（cached=195712，wall 3.9 s）**。引擎日志钉死读侧证据：
`conv tier: hydrated blocks=2944 tokens=188416`（Q0）vs `blocks=3060 tokens=195840`（Q1，满）。
⇒ 部分命中是**瞬态**，P3C 的 `cached=49152` = 同一机制在更重 backlog 下的放大。

**断链机制链（源码坐实）**：
1. 块只在 **prompt 完成或驱逐时**入写队（conv_tier.rs:798 注释）；盘速 ~71 MiB/s ⇒
   风暴期数 GiB 积压要数分钟才落盘；
2. `pending_gib` 默认 64 GiB（serve.rs:1609），本臂远未触顶 ⇒ **不是背压 step-aside**；
3. hydrate 生产者"只取已链接（linked）的 blob，链序，永不阻塞"（conv_tier.rs:1985）——
   尾部还在 `pending/` 里没 link 时，walk 就在断点收链、`done=true` 静默交卷；
4. 引擎拿断链直接 place，缺口走 re-prefill——**没有任何一行日志说"链是被截断的"**。
   Q0 自己的 re-prefill 完成后重新入队 dump，13:41 重试自然满血。

**修复票（两层，都不动数值路径）**：
- **诊断件（先落，bit-safe）**：hydrate 收链时若 `resumed < prompt_len − 2×KV_BLOCK`，
  WARN 一行带 `have / p_end / pending_bytes / plan_mib`——把 P3C 型事件从"事后考古"
  变成当场可数。生产可直接带。
- **守门件**：断点 blob 在 `pending/` 有登记（在途）时，生产者有限等待（复用
  `prefix_wait` 的 park 语义，按 pass 不按钟），而不是静默截链。在途 ⟹ 数据必达，
  等待成本 ≤ 数秒；真缺失 ⟹ 照旧截链重算。风险=revive 排队时长上升，需 4 卡风暴
  窗口做配对（判据：Q0 型 gap 次数 → 0，且 P3C 型窗不再被单行饿死）。

**4 卡窗口待办（合并成一个 prod-window 实验）**：① 诊断件上生产 boot 跑风暴复现 P3C
形状；② 守门件配对 A/B；③ P5 lend 复现观察（带 lane.env #248 bypass 的现行形态）。

## §57 · hydrate gate 实装与 dev 判定（bin-hgate，2026-12-03 21:47-22:16）

**补丁**（branch bump-20261202d，dfc1ddb6+73d17d2d）：
- `HydratePlan::gate`（conv_tier.rs）：链在 cap 前截断，且断点 blob `have && !block`
  （writer 已入队未 link）⟹ 标记为在途截断；
- `place()` gate 分支（lm.rs）：在途截断不把断链交卷——`Placement::Wait` 带
  `job.hydrate_gate` 截止（`--conv-disk-hydrate-gate-ms`，默认 5000，0=旧行为），
  到期才放断链并 WARN；preempt 的 resume 同带（`Seq.hydrate_gate`）；
- admit 循环把 gate 等待算作 hydration 等待（#459.13 纪律：别的行照常进窗）；
- 旗标链 serve.rs→LmConfig→Worker，`hydrate_gate: Duration`。

**G1 判定（dev 卡2/5，同 c1b 协议回放，同形状对照）**：

| 臂 | Q0 cached | Q0 wall/tg | expired WARN |
|---|---|---|---|
| bin-ff（§56 c1b，无 gate） | 188416（2944 块断链） | 41.4 s / 6.19 | n/a |
| bin-hgate（g1，gate 5000） | **195968（ptok−11 满链）** | **13.5 s / 18.91** | **0** |

Q1/R 两波两臂都满（差异只在被 backlog 赶上的那次）；引擎全程 alive，日志无
GET_ROWS/invalid argument/abort。**风暴饿窗模式（P3C 型的 212K re-prefill 独走）在
源头被拆掉**：在途尾块等 ≤5 s 即满链，不再烧整窗。

**质量门**：det3 三跑 = 锁锚六值原样（gate 对普通请求零触达，bit 同旧件）；
acc/NIAH 的严格裁决放在 4 卡生产窗（同 boot 升级 + 风暴形状复验）。

**上线条件已齐**：`bin-hgate`（sha 7e3867a8 前缀，head 73d17d2d）等待 4 卡窗口——
lane.env 切 BIN → `lane.sh 4 restart` → GEOMETRY-PASS → det 重锚 → 观察窗。
改进候补（随下次动码）：gate 触发时补一条 INFO（本次只有沉默自愈，无触发计数）。

**§57 补 · 生产升级（2026-12-03 22:19 boot，4 卡）**：lane.env 末行 BIN → `bin-hgate`、
LEGION_EXTRA 追加 `--conv-disk-hydrate-gate-ms 5000`（本次 boot 走 clap 默认，下次 boot 起
argv 可见）。核验：exe=bin-hgate、conv-tier restore 501.2 GiB/1801 states **0 missing**、
resident window 1310720/starve 600、listening 8090、前门 8080=200、guard 810831、
**det3 四跑 = 锁锚六值原样**。真实流量已在跑（短窗 tg 80-90）。档案：
`bootlog/legion-4-20261203-222131-PROD4-HGATE.{lane.env,argv,bootfacts}`。
挂账不变：P5（lend 区 memcpy，4 卡形状）等作者侧 #284；gate 触发计数 INFO 随下次动码补。

## §58 · F1/F3 生产复测：1.01 s 复活税在真实流量下消失（bin-hgate boot 22:19）

`revive-queue.py` 同尺（12-01 立案时的 boot `legion-4-20261201-122539` 组间对照）：

| boot | 件 | hydrate 组 n | p10 | **p50** | p90 | max | 税带 0.9-1.1 s |
|---|---|---|---|---|---|---|---|
| 2026-12-01 12:25 | 旧件 | 57 | 1,009.0 | **1,017.2** | 1,055.8 | 1,119.1 | 56/57 |
| 2026-12-03 22:19 | bin-hgate（含 F1+F3） | 57 | 0.6 | **31.8** | 581.2 | 635.1 | **0/57** |

- 中位复活税 **1,017 ms → 32 ms（−97%）**；样本口径同为"hydrate 事件落在准入±2 s"，
  中位 prompt 70 token（与立案时同一形状）。
- p90 581 ms 的残尾是跨 boot 状态件的旁路哈希（F3 只重叠不消除），非 1.01 常数；
  **F2（同 boot 免哈希）的必要性因此降档**——现网 TTFT 已被 F1+F3 压到带内噪声，
  F2 继续挂账等用户拍板即可。
- 观察窗未完：本 boot 已接真实流量，明日晨间用同尺复算 n>200 的分布再定稿。

## §59 · POWER9 codegen 判定：bit 中性、速度噪声内（dev 卡 2/5，bin-p9 boot 23:09 CST 2026-12-03）

**编译事实**：rustc/LLVM 不认 `-C target-cpu=power9`（静默忽略无报错），正确写法 **`-C target-cpu=pwr9`**；C/C++ 侧仍 `-mcpu=power9 -mtune=power9 -mvsx`。构建脚本 `/data/work/build-p9.sh`，产物 `/data/work/legion/bin-p9`（sha256 前缀 `3176c70d`）。

**首轮污染（教训保留）**：22:48 首轮出现 65 次 compute-buffer spill + det3 rep2 卡死 11 分钟。根因 = pid 915054（`c1bp9.py`，ppid=1，孤儿）在同一引擎灌冷风暴。处置：杀驱动+旧引擎、还原基线 out、清 conv-tier-dev-g1p9、23:09 干净重启。**结论：spill 计数本身不可做污染判据，det3 时序带与 phase wall 才是。**

**质量门**：det3 ×3 共 9/9 全部命中锁锚六值（`e523274d…`/`cd6edae3…`/`b8127a16…`/`c69f819b…`/`d788cf68…`/`e072e723…`），pwr9 codegen **bit 中性**确认。

**速度对照（同 dev 卡 2/5、同形夹具；基线 = 20261203-ring-gate/g1.out）**

| phase | 基线 (s / tg) | bin-p9 (s / tg) | Δ |
|---|---|---|---|
| X01 (cold pf→256tok) | 234.2 | 252.5 | +7.8% |
| X00 (cold pf→256tok) | 390.4 | 420.9 | +7.8% |
| P (rider 1) | 11.6 / tg≈22 | 12.8 / tg≈20 | +9.6% / −9.9% tg |
| P (rider 0) | 11.7 / tg≈22 | 12.8 / tg≈20 | +9.4% / −9.9% tg |
| X10 | 451.7 | 437.6 | −3.1% |
| X11 | 682.4 | 661.4 | −3.1% |
| Q (gate armed) | 13.5 / tg≈18.9-19.0 | 13.7 / tg≈18.6-18.7 | +1.5% |
| R0 (post-restore) | 15.0 / tg≈17.1 | 11.6 / tg≈22.0 | −22.9% / tg +28.7% |
| R1 (post-restore) | 14.8 / tg≈17.3 | 11.7 / tg≈21.9 | −21.0% / tg +26.6% |

**判读（含效度警告）**：X0 段 pwr9 慢 +7.8%，P 段慢 +9.6%，R 段却快 −21\~-23%（tg 17→22）。**但这张表不是受控比较**：基线 g1 与 E1/C1 两族臂共用同一 boot（`dev-25-e1c1g1`，含 164 次 VRAM WARN 的脏历史），而 g1p9 是干净 boot 顺序执行；且基线的 P 值 (11.6/11.7, tg≈22) 与 pwr9 的 R 值几乎相同——相位对位存疑，R 的 "+27%" 更可能是 boot 历史伪影而非 codegen 收益。

**对照臂裁决（23:41-00:00 boot，同脚本同形夹具、清 conv-tier、generic `bin-hgate`）**：

| phase | 对照 (bin-hgate, 净 boot) | bin-p9 (净 boot) | Δ |
|---|---|---|---|
| X0 (fast/slow s) | 249.2 / 420.3 | 252.5 / 420.9 | +1.3% / +0.1% |
| P (s / tg) | 12.4,12.4 / 20.69,20.63 | 12.8,12.8 / 20.08,20.01 | +3.2% / −2.9% |
| X1 (fast/slow s) | 437.5 / 661.8 | 437.6 / 661.4 | ±0.1% |
| Q (s / tg) | 14.0,14.1 / 18.29,18.17 | 13.7,13.7 / 18.67,18.62 | −2.5% / +2.6% |
| R (s / tg) | 11.2,11.3 / 22.80,22.73 | 11.6,11.7 / 22.00,21.93 | +3.6% / −3.5% |
| det3 锁锚 | 9/9 | 9/9 | 一致 |
| out-of-VRAM WARN | 71 | 71 | 一致 |
| hydrate gate expired | 0 | 0 | 一致 |

**净判定（受控成立）**：
- ✅ **质量门通过**（bit 中性，9/9 锁锚，两臂一致）。
- ✅ **速度中性**：同形净 boot 对照下全相位差 ≤3.6%，方向不一（P 慢 3%、Q 快 2.5%），完全落在 boot 噪声带。上一张表相对脏 boot 的 "+7.8%/R −21%" 确认为 **boot 历史伪影**——对照臂复现了同样的 X0 变慢（249 vs 234）与 R 变快（11.2 vs 14.8），与 codegen 无关。
- 行动：**生产维持 `bin-hgate`，不换 pwr9 件**（无利可图）；pwr9 编译路径保留（`-C target-cpu=pwr9` 教训入册），纳入 bump 后的自动检测；spill WARN 计数（71 vs 71）与 gate expired=0 进一步佐证两臂形状等同。

证据归档：`evidence/20261203-pwr9/`（g1p9.out / g1ctrl.out / 两份 boot 日志 gzip / 驱动脚本）。dev 卡 2/5 已交还（compute apps 仅剩 808178）。

## §60 · 配置漂移审计与 calib4 计划（2026-12-03 23:30 CST）

**背景**：生产 123K C4 聚合 从 129.4（§11/S7，11-25 实测）滑到 <150 的近期观察，怀疑是 boot 配置漂移而非引擎退化。

**已确认漂移（定档文档 → 现网）**

| 参数 | 定档值（S7） | 当前生产 | 变更来源 | 是否做过 4 卡配对 |
|---|---|---|---|---|
| `--long-pipeline-micro` | 1024 | **2048** | #459.40-42 实测 +21%/131K band | 否（只验了 6 卡/2 卡） |
| `--prefill-slots` | 默认 4（未设） | **2** | 本会话层 0 风暴整形新加 | 否 |
| `--conv-disk-gib` | 746 | 512 | 用户要求缩容 | N/A（不影响速度） |
| `--conv-disk-ttl-min` | 1440 | 0 | 用户要求永久保留 | N/A |

**calib4 计划（`scripts/ac922-calib4.sh`，已推送）**

| 臂 | delta | 目的 |
|---|---|---|
| A0 | 无（现网 argv 原样） | 对照基线 |
| A1 | `--long-pipeline-micro 1024` | 测漂移 #459 是否在 4 卡仍赚 |
| A2 | `--prefill-slots 4` | 测风暴整形 vs 原始 4 槽 |
| A3 | A1+A2 组合 | 如果两者独立正向 |

每臂独立 boot → 跑 fullwindow(4×262K×512gen) + aggarm(123K×256gen)，归档 boot log + ledger。预计总耗时 ~40 分钟（4 boot × ~10 分/boot，含 3 min 加载）。

**静默守卫**：脚本启动前自证最后 /v1 行距当前 >300 s 才放行（今日生产 22:21 后完全空闲 ✓）。

## §61 · calib4 四臂裁决：配置没有倒退；满窗档 micro 回滚 1024（2026-12-04 00:05-00:56）

`scripts/ac922-calib4.sh` 按预设计划跑完 A0-A3（每臂独立 boot、两把尺：fullwindow 4×262144×512 + aggarm 123K×256；档案 `/data/work/legion/calib/20261204-000541-*`，含 boot 日志 gzip + ledger）。

| 臂 | long-micro | prefill-slots | 123K C1/C2/C4 | 满窗 sum_tg | C4 TTFT | step_ms p50 |
|---|---|---|---|---|---|---|
| A0（当时现产） | 2048 | 2 | 33.7 / 63.3 / **113.7** | 91.1 | 0.24-0.73 s | 28.3 |
| A1 | **1024** | 2 | 31.6 / 62.4 / 111.9 | **97.8** | 0.23-0.75 s | 31.4 |
| A2 | 2048 | 4 | 32.3 / 60.9 / 112.3 | 95.5 | 1.31-1.34 s | — |
| A3 | 1024 | 4 | 31.6 / 61.9 / 110.3 | 95.8 | ↑ | — |

- **123K 带四臂全平**（110.3-113.7，±3% = boot 噪声带内）：`--long-pipeline-micro` 2048 与 `--prefill-slots` 2→4 都不改这个带。
- **满窗带 micro 1024 反超 +7.4%**（97.8 vs 91.1）：#459.40-42 的"2048 认证"是 6 卡/131K 口径，**4 卡满窗不成立**——漂移审计里的最强嫌疑被证实为"档位错卡数"。
- **slots 4 无聚合增益、TTFT 变差**（warm C4 首包 0.3-0.7 → 1.3-1.5 s）：层 0 风暴整形假设"收槽让 decode 早回节拍"在净 bench 下同样不可分辨，判负回 2。
- **回答"agg 220→<150"**：净 bench 里满窗 ~96-98、123K ~112-114——**没有引擎级倒退**；220 是 6 卡短窗带的跨带读数，<150 是真实流量里冷 prefill 风暴窗的聚合。两者不是同一条曲线。
- **form bill 四臂一致**：`formed 3-4 / veto_shape 258-312`，rows hist 全 1——**健康聚合吃的是轮转单行窗**，多行窗从未成形（层 2 病根与本裁决无关，它限制了上限而不是造成倒退）。
- S7 129.4 vs A0 113.7 的差在口径（reburst 同 blob vs calib 形状）与 boot 抖动带内，不改定档历史。

**采纳（用户原则"满窗是前提，PP 可让路"）**：lane.env `LEGION_LONG_MICRO=2048 → 1024`（附裁决注释），`--prefill-slots 2` 维持。生产 boot 2026-12-04 00:57 argv 复核 `--long-pipeline-micro 1024` ✓。质量：臂变只动步形状旗标，UD 数值路径同件同 pack——上表全部来自同尺，无 bitwise 主张需要额外门（定档切换走 GEOMETRY-PASS + det 重锚下轮晨检）。

## §62 · 生产 decode 窗的字节分账：25 ms 的窗里搬运只占 ~1.3 ms（2026-12-04，生产 boot 16:08，零干预）

数据全部来自现网日志，未占卡、未打负载：`legion-4-20261204-160816.log`（bin-hgate，4 卡 0/1/3/4，
UD-Q4_K_XL，`LEGION_DEBUG_STEP_TIMING` 常开）。样本 151 条 `decode step timing`；带 `rows` 的 1404 条
**全是 rows=1**。boot 自述给出权重落位：`weights per stage layers=[0..12, 12..24, 24..36, 36..48]
weights_gib=[0.96, 0.92, 0.92, 1.65]`。

| 分桶（每步字节） | ALL (n=151) | verify=true (25) | verify=false (126) |
|---|---|---|---|
| dense（常驻权重） | 4.682 GB / **88.2%** | 4.655 / 84.3% | 4.687 / 89.0% |
| exp_dev | 0.434 / 8.2% | 0.763 / 13.8% | 0.369 / 7.0% |
| exp_host | 0.069 / 1.3% | 0.102 / 1.8% | 0.062 / 1.2% |
| kv + kv_host | 0.122 / 2.3% | 0.001 / 0.0% | 0.145 / 2.8% |
| **step_ms** | **25.43** | **24.90** | 25.54 |

按深度四分位（每步 KV 读作深度代理 p10=0.0016 / p50=0.129 / p90=0.180 GB）：step_ms 从 24.62 走到
26.58（+8%），dense 恒定 4.66-4.69 GB，专家字节不随深度变化。**深窗的边际是 KV，不是专家。**

**三条读得出来的结论**

1. **dense 桶就是四张卡的常驻权重本体，每 token 读一遍，且是同窗共享的一次读。**
   4×(0.96+0.92+0.92+1.65)/4 ⇒ 合计 4.45 GiB ≈ 日志 dense 4.66 GB（口径一致）。这条是"多行是否便宜"的分母。
2. **这个窗不是带宽窗。** 4.45 GiB ÷ (4×888 GB/s) ≈ **1.3 ms**，而实测步长 25.4 ms ⇒ 设备带宽占用 ~5%。
   日志的 `decode_mem_roofline_pct=23%` 是"整机字节 ÷ 单卡 roofline"的口径，读时要再除以卡数。
   host 侧 0.072 GB/步 @ 2.8 GB/s 同样远未打满（C2C 单链路 25 GB/s）。**25 ms 是延迟/串行窗。**
3. **MTP 的行在这笔账里几乎是白送的**：verify=true 的步 24.90 ms，比 verify=false 的 25.54 ms 还快，
   而专家字节翻倍（0.763 vs 0.369 GB）。⇒ 生产 `--spec-depth-stop 65536` 在深窗关掉草稿，
   在实机字节账上找不到依据（多一行的代价上限 = 该行自己的 KV 重读 ~0.17 GB，占 5.5 GB 窗的 3%）。
   **这是推论不是裁决**：浅窗已量到"免费"，深窗带必须实测（见下"下一臂"）。

**姊妹账在这里对不上号**：借来的"专家乘积 61% 窗时"在自机形状下分子只有 9.5%（0.5 GB / 5.2 GB 字节，
且其中 87% 来自设备侧）。姊妹引擎每窗从 host 流专家，我们驻留 + 命中 0.897。
⇒ 任何"专家 kernel 提速"票在自机的分子都比想象中低一个量级；本轮 QPN2/rp 的判负另见
`ac922_v100_opt/qpn2-rp-phase0-2026-12-04.md`（路由算术：top-10/512、窗 8 行 ⇒ P(r≥6)=1.8e-8）。

**对聚合的含义**：rows 全 1 + `veto_shape` 独占（1852/1868）在 §19 已判读为"健康聚合吃的是轮转单行窗"，
本轮把它变成机器可读：**这个 boot 的解码并发从未 >1**。既然窗是延迟窗、dense 是共享读，
多行的边际成本 ≈ 每行自己的专家 + KV（4 行约 +30% 字节换 4× token），
聚合上限远高于现值；卡住它的是"同时只有一条序列在解码"，不是引擎的搬运能力。

**新增计数器**（commit `7b663f7b`，二进制 `bin-shapestat`，计数器 only、无行为变化）：
`single_seq_steps`（等待仅 1 条序列）、`subgroup_steps`（≥2 条但 `groups_of` 仍拒绝 = 配置问题）、
`max_decoding`（本 boot 见过的最大解码并发）。目的：下一轮生产日志自己就能把"聚合上不去"分成
"没有并发可批（负载形状）"与"有并发批不起来（引擎）"两栏，不再靠人肉数 rows hist。

**下一臂（要窗口，暂挂账）**
- 深窗带 `--spec-depth-stop 0` vs `65536` 配对：判据 = 123K/满窗 tg 与 pp 同时读，接受率入表；若 tg +且 pp 不劣，撤掉深窗门。
- 并发存在时的合窗判定：`max_decoding ≥ 2` 之后才谈 §18/§19 的多行形状收益，本轮数据说明在此之前那些臂都测不到东西。

**冒烟验证（dev 卡 2/5，`bin-shapestat` boot 19:11，端口 8097，已收）**
先按生产形状起 2 卡（脚本自动把 `kv_host` 从 1179648 降到 786432），再打两种负载：

| 负载 | 计数 |
|---|---|
| 1 条请求 | `veto_shape=17 formed=0 single_seq_steps=17 subgroup_steps=0 max_decoding=1` |
| 2 条并发 | `veto_shape=1 formed=1 single_seq_steps=1 subgroup_steps=0 max_decoding=2` |

两条流同时在场时**多行窗立刻成形**（`formed=1`，`rows` 直方图里出现 rows=3 的步），
`subgroup_steps` 恒 0 说明 `groups 4 / min-group 1` 没有"有并发却拒绝合窗"的配置问题。
⇒ §62 的判读坐实：现网 `rows` 全 1 是**没有并发可批**，不是批不起来。多行形状的收益要在
`max_decoding ≥ 2` 的负载上才量得到（§18/§19 的臂若在此条件下重跑，结论可能要改写）。
## §63 · 2 卡集中验证：深窗 MTP 门翻案，并发饿死定量到步（dev 卡 2/5，2026-12-04 20:02–21:04 CST）

车道：卡 2/5，`bin-shapestat`，端口 8097，独立 conv-tier（`/data/cache/conv-tier-dev`，每臂清空）。
生产 4 卡在 8090 全程未动（`--conv-disk /data/cache/conv-tier-prod`，lane.sh 的 tier 互斥保护生效）。
新增夹具：`/data/work/legion/{d2tg.py,d2step.py,d2round.sh,d2di.sh}`。

### 63.1 深窗 MTP 门：在当前形状下翻案

配对方法：同一个 `lane.env.dev2` 派生两臂，唯一变量是 `--spec-depth-stop`（65536 与 0），
其余 argv 逐字相同；两臂同一语料切片、同一 `completion_tokens=256`（引擎自报全部触顶）。

| prompt_tokens | 深度门 65536（A2，深窗关草稿） | 无门 0（B，深窗开草稿） | Δ |
|---|---|---|---|
| 21274 | 30.404 | 29.680 | −2.4%（浅窗两臂同为开，给出噪声底） |
| 67921 | 27.054 | 28.554 | **+5.5%** |
| 78623 | 26.118 | 27.853 | **+6.6%** |

`prefill_seconds` 两臂逐条相差 <1.5%（76.26/77.28、86.30/87.51），排除了"某一整个 boot 偏快"
的混淆；A 轮（第一版夹具，语料索引不同）的 `decode_tok_s` 26.50/26.05 与 A2 同向，重复性成立。

- `--spec-depth-stop` 的关门依据写在 flag 自述里（`src/cli/serve/adaptive_settings.rs:54-63`）：
  "On AC922 V100s with the streaming expert cache, MTP measured about +5-7% at 1-8K and about
  −2-3% at 32-131K decode on a 2-GPU layer split"。该 commit 是 `9d9ec7a`（2026-11-28，ccckblaze），
  即**我们自己的旧裁决**，不是上游独立证据；§62 说"实机账上缺依据"指的是它没进文档。
- 机理自洽：生产 `/metrics` 累计 `acceptance_rate=0.8478`（draft 11762 / accepted 9972 /
  verify_steps 10045），一个 verify 步平均产出 1.85 token；A 轮按 verify 分桶的步成本
  56.26 ms 对 35.47 ms（+59%），净期望 +19%，实测 +5.5% 的差额由深窗的 host 专家读吃掉。
- 本节先只读出一个方向：**门在 65536 处关错了方向**（68K/79K 档本该开草稿）。门该撤还是该上移，
  由 §63.7 的深度曲线定。

### 63.2 并发窗：不是"批得慢"，是"没批"——骑在 prefill 步上，每步一个 token

`bin-shapestat` 的新计数器第一次在真实并发下跑出来（`d2step.py` 汇总整 boot）：

| 量 | A 轮 | A2 轮 | B 轮 |
|---|---|---|---|
| `decode step timing` 步数 | 966 | — | 828 |
| 其中 `rows=1` | 966（100%） | — | 828（100%） |
| `max_decoding` | 4 | 4 | 4 |
| `formed` | 2 | 2 | 2 |
| `single_seq_steps` | 968 | — | 837 |
| `subgroup_steps` | 0 | 0 | 0 |
| `veto_lend` / `veto_cache` / `veto_geometry` | 0 | 0 | 0 |

四条流同时在场（`max_decoding=4`）却**没有一个 decode-only 窗带过第二行**。并发只出现在
prompt-bearing 步的 `decode_rows=3/6/9` 上（3 = 一条流 × 3 行草稿），也就是"骑在别人的 prefill
步上，每步推进一个 token"。这些步的时长就是饿死的全部解释：

| prompt 步的 `decode_rows` | n | `step_ms` 中位 | rider 速率 |
|---|---|---|---|
| 0（纯 prefill） | 65 | 1960 | — |
| 3（1 条 rider） | 16 | **11545** | 0.087 tok/s |
| 6（2 条） | 2 | 11105 | 0.090 |
| 9（3 条） | 8 | 12589 | 0.079 |

加第一条 rider 让 prefill 步从 1.96 s 涨到 11.5 s（×5.9）：源码自述一个 prompt-bearing 步
"为它的 chunk 扫一遍专家语料"，而 rider 带的是自己那 6-7 万 token 的 host-tier KV 与另一套专家路由集，
两者不相交，于是每步读两份。**rider 每步一个 token ÷ 每步 11-12 s = 0.08 tok/s**，与探针读到的
1-3 tok/s 同源（差值来自 rider 偶尔轮到自己的 decode-only 窗）。

### 63.3 `LEGION_DECODE_INTERLEAVE`：探针判负

源码把 interleave 描述成这个症状的解药（`src/engine/lm.rs` `decode_interleave()`，"N 个 decode-only
步把 decode 速率乘 N+1，并瓜分 prefill 的空闲时间"）。实跑 `=4`：

| 臂（同一 dev2 形状，depth-stop 0） | 单流 68K | 单流 79K | C2 聚合 | C4 聚合 | C4 墙钟 |
|---|---|---|---|---|---|
| B（interleave 关） | 28.67 | 27.96 | 5.82 | 4.07 | 251.5 s |
| Di4（=4） | 28.03 | 27.75 | 6.03 | 4.11 | 249.3 s |

聚合与墙钟都在噪声内，rider 步时长也没降（rows=3：11767 ms）。**这个开关不是把手**，
它增发的 decode-only 步仍然只服务已经在快道上的那一个序列。

### 63.4 聚合口径的诚实记账

2 卡冷风暴口径下（每臂清空 tier、四条互异 ~66-71K 深窗同刻冷入）：单流 28.6，C2 聚合 5.8-6.0，
C4 聚合 4.1-5.1，即 **4 路并发只买到单流的 15-18%**。这组数**不能**与生产的暖路聚合并列：
生产 4 卡带 `--prefill-slots 2`、conv-tier 命中、4 stage，§58 的暖路 5 流聚合是 75-100。
本轮证明的是**机制**（rider 每步一个 token、prefill 步被 rider 拖到 11-12 s、decode-only 窗不共享），
不是生产的聚合水位。绝对值也因 dev2 的专家驻留远低于生产而偏悲观：dev2 每卡 expert cache
3899/4122 MiB，深窗快道步 `exp_host=0.435 GB`，是生产 boot（0.0499 GB）的 8.7 倍。

### 63.5 两个夹具缺陷（记在这里，避免下次重犯）

1. **语料索引变了就不能跨轮配对**：`d2tg.py` 第一版用 `stream_index = 1000 + enumerate下标`，
   第二版改成 `1000 + ktok`，于是 A 轮与 B 轮打的是不同文本（`prompt_tokens` 69304 对 67921）。
   发现后补跑 A2 与 B 严格配对。判据固定为"两臂 `prompt_tokens` 逐条相等"。
2. **`SB_CPT=3.262` 对 `corpus_h.txt` 低估**：实测这批切片的 chars/token = 5.4–5.6，
   所以"标称 110K/131K"实为 67921/78623。本轮深度仍 >65536（关门条件成立），结论不受影响，
   但要打真 110K/131K/227K 必须把 `SB_CPT` 提到 5.5 再跑。

### 63.6 下一步（按性价比）

1. 生产 4 卡复测 `--spec-depth-stop` 65536 → 98304（§63.7 的门位），判据 65-96K 档
   `decode_tok_s` +3% 以上、>96K 档不劣化，过三门禁后改生产。这是本轮唯一直接改生产的候选。
2. 真正的并发把手要动 executor：让 decode-only 窗带上第二行（`formed` 在并发下应 >0），
   或让 rider 与 prompt 步共享同一次专家语料扫读。§62 的 dense 共享读（同窗一次读 4.45 GiB）
   说明"多行共享"在硬件上是划算的，缺的是窗成形路径。
3. 冷风暴整形（`--prefill-slots`、`--deterministic-gather-ms`）在 dev2 上被本轮的 tier/驻留
   差异污染，挪到 4 卡测。

### 63.7 深度曲线与门位选择（A3/B3/G96，同 dev2 形状，`SB_CPT=5.5` 的真实档位）

§63.1 的两档只比门槛深 2-20%，不足以决定门是撤还是移。把 `SB_CPT` 修成实测值后重跑配对
（A3=门 65536，B3=门 0，逐条 `prompt_tokens` 相同）：

| `prompt_tokens` | 门 65536（A3/A2） | 门 0（B3/B） | Δ（开草稿 − 关草稿） |
|---|---|---|---|
| 21274 | 30.404 | 29.680 | −2.4%（两臂同为开，是噪声底） |
| 67921 | 27.054 | 28.554 | **+5.5%** |
| 78623 | 26.118 | 27.853 | **+6.6%** |
| 101331 | 26.593 | 26.839 | +0.9% |
| 177614 | 24.911 | 23.205 | **−6.8%** |

**净收益随深度单调衰减，过零点在 90-95K。** 所以 11-28 那个裁决不是"错"，是**门位错**：
深于 120K 关草稿是对的（−6.8% 是关掉省下的），但它顺手把 65-96K 这段生产 agent 流量的主力档
一起关了，白丢 5-6%。

门位确认（G96，`--spec-depth-stop 98304`，同一 boot 内读两侧，无跨 boot 变量）：

| `prompt_tokens` | 相对门 | `decode_tok_s` | 读出的行为 |
|---|---|---|---|
| 82427 | 门下（应开） | 27.389 | 落在开侧（B 27.85 / A2 26.12）✔ |
| 179112 | 门上（应关） | 24.665 | 落在关侧（A3 24.91 / B3 23.21）✔ |

同 boot `/metrics`：`draft_tokens=198 accepted=152 verify_steps=102`，`acceptance_rate=0.768`，
低于生产累计的 0.848——深窗草稿的接受率确实更差，这与曲线衰减同源。

**裁决：`--spec-depth-stop` 65536 → 98304。** 收益是 65-96K 档 +5~6.6%，守住的代价是 >96K 维持
关闭。两条限制随批：① 2 stage 形状所得，改生产前先 4 卡复测；② 门翻转的那一步草稿开关变化会
移动 greedy 的分叉点，**非 bitwise**，三门禁（det×3 / IMG / acc-drift）必走。

## §64 · 深窗的 micro-chunk **完全没有显存反馈**：#1216 的阀门被模型门控挡住了（源码审计 + 崩溃 boot 实证，2026-12-05 01:1x CST，零 GPU）

§4 层 2 把 "B `micro_for` 自适应" 列为 rider 病根的候选刀口。读完代码要更正两件事：
这条自适应在我们的车道上**是关着的**，而唯一还活着的阀门**对我们的模型根本不存在**。

**① `micro_for()` 不参与任何测量。** `src/engine/lm.rs:1747` 首行：

```rust
if self.micro_per_stage <= 0.0 || stages < 2 { return self.micro; }
```

`lane.env:49` 正是 `--long-micro-per-stage 0`（SS453 的既定理由：否则 `MIN_MICRO = 2048`
（`lm.rs:1642`）会把 1024 夹回去）。所以 `micro_for()` 恒返回 `--long-pipeline-micro`。
历史文档里"按窗深切换 pipeline 形状"的需求（§6）因此不是"调一个已有自适应"，而是
"当前没有按长度的自适应"。

**② 唯一剩下的显存感知是 #1216 的 `long_micro_cap()`**（`lm.rs:9363`，由 `lend_cache()` 在
`:9245` 调用，经 `capped()`（`:9399`）传给 `set_pipeline_micro`）。逐 stage 线性外推：

```
fits = (free_vram − LENT_SCRATCH − LENT_MICRO_MARGIN) × micro / step_bytes(end)
cap  = min over stages, 向下取整到 KV_BLOCK(=64, src/model/core/state.rs:27)
```

`LENT_SCRATCH = 512 MiB`（`src/model/core/exec.rs:498`）、`LENT_MICRO_MARGIN = 64 MiB`。

**③ 但它对我们这台机器是死代码。** 它的输入 `long_step` 在装载处被模型判据挡住
（`lm.rs:6474`）：

```rust
let long_step = if crate::model::glm5next::params(exec.hp()).is_some()
    && exec.model().glm_par.is_none()
    && measured_long.len() == layout.stages.len()
    && long_micro > 0
```

Qwen3.8-Flash-Next 不匹配 `glm5next::params` ⇒ `long_step = Vec::new()` ⇒
`for s in &self.long_step` 循环体一次都不执行 ⇒ `cap` 保持初值 `micro` ⇒
`cap >= micro` 立即 `return (0, 0)`。**结论：深窗 micro 上没有闭环，唯一保护是那个常数。**

**④ 崩溃 boot 实证（`bootlog/legion-4-20261203-192510-PROD4-BILL-crash.log`，SS54 那次）**：

| 计数 | 值 |
|---|---|
| `expert cache lent to a long prompt` | 7 |
| `micro-chunks capped ...` | **0** |
| `step compute buffer spills into host memory` | 3 |
| `ERROR batch step failed` | 2 |

7 次借出、0 次夹紧、3 次 spill、2 次硬失败。spill 行的自述是
`device=3 vram_mib=1354 host_mib=12 asked_mib=1364 keep_mib=512 free_mib=1867`——
即 1364 MiB 的步缓冲只装下 1354、溢出 12 MiB 到 host。**这正是 #1216 想防的事故，
而它一次都没出手。** 反过来看，这次溢出的量级只有 0.9%，一个真正生效的 cap 本来只需把
micro 从 1024 降到 960（`1291×1024/1364` 取 64 的整数倍）就够了——代价极小。

**⑤ 次级问题：即便阀门生效，它的退出是悬崖不是下限。**

```rust
if cap >= micro || cap < MIN_LENT_MICRO { return (0, 0); }   // lm.rs:9376
```

`(0,0)` = 不夹 = 全量 micro。作者把这个设计写得很明白（`lm.rs:9357-9358`）：
"or not even MIN_LENT_MICRO fits (**the step then spills as before**)"，理由在
`:9360-9362`——小 micro 每块都要重新 staging 全部专家，而 host 内存里的步缓冲实测让
prompt 慢约 10×。**这是有意取舍，不是缺陷**；但它使"越缺显存 ⇒ 实际块越大"成为可能。
对我们它暂时是纯理论问题，因为 ③ 让函数永远走不到这一支。

**⑥ 可观测性缺口。** 三条路径（无压力 / 没测到 / 放弃）都返回 `(0,0)`，而日志只在**夹紧成功**
时打印。r6 两臂 boot、01:01 生产 boot、以及上面那次崩溃 boot 里 `micro-chunks capped`
**命中全为 0**。所以现网无法区分"宽松"与"根本没在看"。

**⑦ 已落地的二开（分支 `micro-floor`，两个 env 默认关 ⇒ 生产 bitwise 不变）**：

- `LEGION_LONG_MICRO_MEASURE=1`（`lm.rs:6482`）：撤掉 ③ 的模型门控，让 Qwen 也在装载期测
  `measure_prompt_step(long_micro, 0)`。测量本身与模型无关——`measure_prompt_step` 就是
  `measure_step(1, ..)`，且 QSA 的步缓冲同样随 past 增长（打分是 `n_kv × chunk × n_head`），
  `LongStep::at()` 的线性插值因此合法。测量失败时 `match` 落回 `Vec::new()`，退化为今天的行为。
- `LEGION_MICRO_FLOOR=1`（`lm.rs:9388` 支）：把 ⑤ 的放开改成落到 512 下限，并在日志里带上
  `asked_micro / fits / free_mib / floor`，把 ⑥ 的缺口关掉。

顺序是硬的：只有 MEASURE 生效，FLOOR 才有意义（③ 会让它成为空操作）。

**⑧ 验收**：改 micro 就是改 batch 形状 ⇒ **非 bitwise**，三门禁（det×3 / IMG / acc-drift）必走。
判据三条：① dev 冒烟日志出现 `micro-chunks capped` 且 `fits` 合理；② 4×262144 冷风暴内
`spills into host memory` 与 `batch step failed` 归零；③ 冷 prefill tok/s 不塌——作者警告的
10× 是"步缓冲落到 host"，不是"512-token 块"，两者不同码，必须由实测裁决。

**⑨ 与 r7 的关系（以及为什么 r7 仍然成立）。** r7 扫 `--long-pipeline-micro ∈ {1024,2048,3072,4096}`
的前提由本节省成立：既然阀门是死的，四个臂测的就是配置值本身，没有被二次夹紧的风险。
预测（可证伪）：若 ③④ 的诊断正确，M2048/M3072/M4096 应在 4×262144 冷风暴臂出现
`spill`/`500`，越大的臂越早；若四臂都干净且 prefill 单调上升，说明 262K 时的空余比 SS458.1
以为的宽，⑦ 的价值降为纯保险，micro 可以往上取。

## §65 · "没批"的确切位置：一个布尔合取式（源码审计 + 现成量尺，2026-12-05 01:3x CST，零 GPU）

§63.2 把深窗并发的症状写成"不是批得慢，是没批"。这节把它钉到一行代码，并指出**引擎自带的账本**
足以把这句话变成可数的东西——不需要新工具。

**① 门。** `src/engine/lm/pipe.rs:251`：

```rust
let can = prefilling.is_empty() && !self.lent && self.exec.can_pipe();
```

`can` 为假时 `step_piped` 直接退回 `self.step(decoding, prefilling)`（`pipe.rs:277-284`）——
也就是非流水的普通步。而 `can_pipe()`（`src/model/core/exec/pipe.rs:178`）里还有第四个条件：

```rust
&& !self.model.experts().is_some_and(|r| r.is_lent())
```

所以**只要有任何一条 prompt 正在读、或者专家缓存被借出给 KV，轮转窗就不可能存在**。
`PipeVeto::CacheLent` 的注释给了理由："a group's step would swap inside the round"——
一组的步会在轮次中途换进换出专家，而轮的图形状容不下这件事。

**② 为什么这正好产出实测的形状。** 生产形状是 `--pipeline-groups 4 --pipeline-min-group 1`，
`groups_of(n, 4, 1) = min(4, n)`（`pipe.rs:190`）需 ≥2 ⇒ 两条以上解码流就**够成形**，
几何从来不是障碍。障碍是深窗风暴期间 `prefilling` 连续几分钟非空：
每条还没读完的 prompt 都在把自己的 chunk 塞进步里，`can` 因此恒假，其余流只能作为
**rider 骑在 prefill 步上**（`lm.rs:9909-9924`：`riders = big && n_stages>1 && kv_ring().is_none()`，
`ride = micro − decoding.len() × n_tok`），**每步只前进一个窗口**。
步时由 micro-chunk 决定，于是 tg ≈ 1/步时 ⇒ 正是 §63.2 量到的 0.3-4.1；
而"快道 30-34"是 prefill 刚结束、`prefilling` 短暂清空时抓到的成窗步。
换句话说：**聚合不是被打折，是被这条合取式清零。**

**③ 结构性张力（为什么不是删掉条件就行）。** 深 prompt 的读取**需要**借出（`lm.rs:9754`：
`let long = self.can_lend && prefilling.iter().any(...)`——不借出就不走 long 路径），
而轮转窗**要求**没借出。两者对同一块 VRAM 的诉求相反。所以修复的形态只能是三选一：
让 `pipe_round` 也带 prompt chunk（重，动 executor 的图形状缓存，§63.6 已列为最后手段）；
或**在步之间交替**——读完一个 micro-chunk 就撤借出、跑 K 轮成窗解码、再借回来
（`restore_experts_leaving` 有现成路径，但每次撤/借要重排专家，代价必须先量）；
或压低同时在读的深 prompt 数，让 `prefilling` 尽快清空（`--prefill-slots`，纯配置，
只缩风暴长度、不消除清零）。

**④ 量尺已经在树里，别再造。** `formation_note()`（`pipe.rs:192`）把每个**没成形**的步按
否决项分类记账，字段是 `veto_prefilling / veto_lend / veto_cache / veto_geometry / veto_shape /
formed / starved_seq_steps / single_seq_steps`，每秒一行，`LEGION_DEBUG_STEP_TIMING>=1` 即开
（生产已开）。这是 bin-bill（SS53）当初就为这件事装的。**注意两个使用条件**：
`waiting < 2` 只进 `single_seq_steps` 且**不触发打印**（设计上不给 n=1 刷日志），
所以只有当同刻确实有 ≥2 条解码流时才有线；以及 r7 的 `arms.txt` 把它截到 150 列，
关键字段在后面——`eval/r7-report.py` 改从归档的 `boot.log` 读整行。

**⑤ 判据（比"tg 随 others 变负"强得多）。** 把 `formed` 与 `veto_prefilling` 直接比：
冷风暴内若 `veto_prefilling ≫ formed`，②③ 成立，聚合乘算的上界就是
`formed/(formed+veto_*)`；若 `veto_prefilling` 很小而 `formed` 也不高，则是 `subgroup`/
`geometry` 的账，方向改去看 `--pipeline-min-group`。**这条读数不需要任何代码改动，
r7 四臂已经带着它。**

**⑥ 与 §64 的分工。** §64 讲的是"micro 上没有显存闭环"（为什么大 micro 会 spill）；
本节讲的是"prefill 与轮转窗互斥"（为什么并发不乘算）。两者独立：
前者伤 PP 的安全边界，后者伤聚合的乘算性。r7 同时读得到它们的表观。

### 65.1 补正：冷风暴里慢的流多半不在 `decoding`，因此聚合上界是 PP，不是窗形

②③ 只解释了"**已经在解码的流**为什么不乘算"。把 §63.3 那次判负放进同一个模型才对得上：
`decode_interleave=4` 增发的步走 `self.step(&mut decoding, &mut Vec::new())`，
受益者只有 `decoding` 里的行；而实测 `=4` 对 C2/C4 聚合毫无影响（4.07 → 4.11）、
rider 步时长不降（rows=3 仍 11767 ms）——**说明慢的那些流不在 `decoding` 集合里**。
它们在 `prefilling`（自己的 prompt 还没读完，`--prefill-slots 2` 下一次只读两条）
或在 `waiting`（被 `--resident-window-budget` 挡在门外）。

于是冷风暴档的因果链换成：

```
聚合 ≤ 同时被准入的流数 × 单流满速，而"从 waiting 走到 decoding"的速率 = 冷 prefill 吞吐
```

即**冷风暴的聚合上界由 PP 决定**，`can` 那条合取式只在"多条流都进了解码"之后才起作用。
这正好把两节接上：

- **r7 扫 `--long-pipeline-micro` 是冷风暴档的正确实验**：它动的是 PP 那侧
  （每次借出要 staging 全部专家，块越大摊销越好），而 §64 说明它同时是 spill 风险的唯一变量。
- **`can` 的合取式是暖路档的议题**：§58 暖路 5 流聚合 75-100 证明那时窗确实成立；
  暖路要继续抬，才轮到 ③ 的三种形态（prompt 进 `pipe_round` / 撤-窗-再借 的交替 / 减少同读条数）。
- **③ 的交替形态要先量回填税**：`restore_cache` 日志自述"slots refill in the background while
  steps run on"，本机实测撤出 `ms=4.5`、借回 `ms=36`（`expert cache restored/lent` 行）——
  这 40 ms 可以忽略；但 §62 记的复活后 `hit_rate` 0.611→0.942 爬升用了 **15-20 s**，
  若每个 prefill 步都撤/借一次，等于让专家缓存永远处在冷的那头。
  **交替的正确单位是"每条 prompt 完成"，不是"每个步"**，否则它只是把 rider 病换成缓存冷病。

**可判定的下一步（不改码）**：`--long-prompt-tokens 0`（`serve.rs:1462`，令
`can_lend = min_tokens > 0` 为假，`lm.rs:6707`）是一枚干净的判别箭——如果它在冷风暴 C4
上**并不**提升聚合（预期如此，因为 `prefilling.is_empty()` 单独就足以否决成窗），
就同时证明了两件事：慢流卡在准入/PP，以及 `!self.lent` 那一项不是冷风暴档的瓶颈。
若它反而大幅恶化，则说明不借出时 in-place 的专家读比 rider 更贵，PP 侧的账要重开。

### 65.2 r7 M1024 实测推翻 ②③ 的因果：否决项一个都没开，账目落在 `shape`

首臂（micro 1024，boot 01:11，`out/r7/M1024/`）带着成窗账本跑完，读数与 65/65.1 的假设相反：

**① 三个否决项全零。** 该 boot 全部 31 条 `decode window formation` 行里
`veto_prefilling=0 veto_lend=0 veto_cache=0 veto_geometry=0`。也就是说
`pipe.rs:251` 那条合取式**从未因 prompt 在读或缓存被借出而否决成窗**。
§65 把它当成冷风暴档的主因，这条实测把它降级为"在其它形状上可能成立，在本 lane 不成立"。

**② 账全在 `shape`，且 `starved_seq_steps == veto_shape` 逐行相等。** 按
`formation_note` 的写法，未成形的每步把 `waiting` 累进 `starved`；两者相等 ⇒ **每一步只有 1 条解码流**。
作者本人给这种情况落了名字（`7b663f7b` 的注释原文）：
"AC922's 2026-12-04 ship boot read `veto_shape=1852 / formed=6`, which looks like a scheduler
failure and is the first story: with `--pipeline-groups 4 --pipeline-min-group 1`, `groups_of`
needs two sequences, so a lone decoding sequence is a shape step." ——
**shape 在单流时段是工作负载的形状，不是调度器失能**。我 ②③ 的推断错在把"未成窗"直接当成"被否决"。

**③ 关键后果：决定聚合口径的那个字段我们还没有。** `7b663f7b` 正是为区分这两件事新增了
`single_seq_steps / subgroup_steps / max_decoding`，其中 **`max_decoding` 是"聚合吞吐断言的根据"**
（作者语）。它在我的分支里（HEAD 之后 40 个提交内），但**生产二进制 `bin-hgate` 的树是
`73d17d2d`，早于它**——所以 M1024 的日志到 `starved_seq_steps` 就断了。
判"4 条并发究竟有没有同刻在解码"只需**用 HEAD 重编一个二进制**，不需要新工具。

**④ 一个必须承认的夹具缺陷：r7 的"冷风暴"臂不是冷的。** `--warm 0` 那一臂报
`run_reuse=[0.9998 ×4]`——因为校准阶段已经把这 4 条 261,888-token prompt 原样灌过一遍，
prefix cache 已热。故 r7 表里"冷 C4"与"全暖 C4"实为同一热态的两次测量
（77.7 / 81.5，差在噪声内），**只有全暖那列可与 calib4 A1 的 97.8 对照**。
r8 若要真冷，须在测量前清 prefix（或给校准用与测量不同的 salt 段）。

**⑤ 本轮真正的正收益在 PP，且很大。** 同为 4 卡同形状：
冷 prefill 32K **1799 → 2618 tok/s（+46%）**、122K **1899 → 2839 tok/s（+49%）**（M1024 → M2048），
而 M2048 的 `spill=0 / batch step failed=0`。§64 的 spill 风险在 2048 这一档没有兑现，
说明 262K 深窗的空余比 SS458.1 以为的宽——**micro 应该往上取**，M3072/M4096 是它的续。

**⑥ 顺带结案一件事：满窗口径已不需要让步。** M1024 两臂均
`all_prompt_exact=true`、`ptok=[261888 ×4]`、`prompt_plus_gen=[262144 ×4]`、
`edge_exact=true`、`held_edge=4`、`window_fully_consumed=4`、`errors=null`——
**不差一字节的真满窗，四条同窗，det×3 三跑同一组 digest**。r6 那轮 `ptok=261883 (gap 5)`
的瑕疵由 gen 256 取代 261 解决。

### 65.3 r7 的对照口径：四臂内部成对，与历史数字之间隔着一枚画像

`r7.sh` 给每一臂 `cp /data/work/profiles/r5pair.bin → r7.bin` 并固定传入
`--expert-profile /data/work/profiles/r7.bin`。这么做的目的只有一个：让
`--long-pipeline-micro` 成为四臂之间唯一的变量。代价必须写在同一处：

- **r7 内部可比**（同画像、同 payload 缓存、同 salt、同 tier 隔离、同 boot 顺序）。
- **r7 与 calib4 A1 / r6 不可直接并列**：那两轮用的是在网画像
  `expert-profile-legion.bin`，而画像决定专家驻留的内容（非 bitwise 的放置种子，
  `lane.env:23` 自述"self-learns back to the file on exit"）。
  首个可见后果：M1024 的 8K 单流 tg **48.65**，r6 同形状同二进制是 **59.35**（-18%），
  而 65K 档 33.13 vs 33.09 **持平**——短窗掉、深窗不掉的形状，与驻留内容差异一致，
  与 micro 无关（M1024 的 micro 就是现网的 1024）。
- 判读规则：**r7 只用于选 micro，不用于定基线**。基线仍须用生产画像重取（r8 或采纳后复测）。
  若 M2048 的 8K 回到 ~59，则 48.65 是该 boot 的单点噪声；若四臂都在 ~48，
  则是画像差，且说明短窗 tg 对驻留内容敏感——那本身就是一条值得记的结论。

### 65.4 更正 65.2/65.3：求和口径下的三处改判，以及 `lend` 在这两臂里根本没出现

本节替代 §65.2 里"①/③"两段的读数方式。**原因是我自己的读数错误**：§65.2 按日志行的首尾
样本报数，而 `tracing` 的字段串在终端里被截断；改为对 `out/r7/<arm>/boot.log` 全量正则求和后，
三条结论变了。工具：`r7-report.py` 同一段逻辑（`grep` + `awk` 会把 158 字符行切断，必须用脚本）。

| 臂 | 样本行 | prefilling | lend | cache | geometry | shape | formed | starved |
|---|---|---|---|---|---|---|---|---|
| M1024 | 31 | **0** | **0** | 0 | 0 | 631 | **6** | 631 |
| M2048 | 111 | **82** | **0** | 0 | 0 | 650 | **3** | 815 |

**改判一：`veto_prefilling` 在真冷臂非零（82），§65.1 的"冷风暴里 prefill 不参与否决"作废。**
M2048 是唯一真冷的臂（§65.2 ④ 之后由 r7c 补 M1024 的冷臂），它那 82 次正是 4 条 261,888-token
prompt 依次进 `prefilling` 的窗口。M1024 报 0，不是机制差异，而是它的"冷臂"其实是热臂（复用 0.9998
⇒ 无冷 prefill 可做）。**这一票恢复了 PP 作为冷风暴聚合上界的地位**，与 §65.1 之前的判断一致。

**改判二：`veto_lend = 0`——两臂的轮转窗都不是被 `lend` 关掉的。** §65 把 `pipe.rs:251` 的合取式
当作单流独占的嫌疑，其中 `!self.lent` 一项在这两臂**从未否决过**：`can` 的失败来自
`prefilling` 非空（82 次）与 shape 判据（631/650 次）。这与 §38 早已推翻的"lend ⇒ 恒 rider"
互相印证，并且给出更强的约束：**深窗 `lend` 不是本轮聚合塌方的因**，二开枪若打在
`lend`/`micro_for` 上，打的是不存在的那一项。

**改判三：旧二进制的 `veto_shape` 是两种原因的叠加，不能读成"形状规则拒绝了本可成的窗"。**
`73d17d2d` 的计费是
`shapeless = can && groups_of(waiting, groups, min_group) == 0`，且 `veto == None` 的未成窗步
也记进同一格（`src/engine/lm/pipe.rs`，§65.2 ③ 之后核过 diff）。所以 631/650 里混着
"只有一行在解码"和"有多行但 `groups_of` 给 0"。区分它们恰好是 `7b663f7b` 新增
`single_seq_steps / subgroup_steps / max_decoding` 的目的。**⇒ 定论仍欠一次 HEAD 重编 + 一次真冷 C4。**

**顺带落定的两件事（不受改判影响）**

- **micro 往上取是对的，且红利在 PP 与浅窗 tg 两侧**：冷 prefill 32K/122K =
  1799/1899（1024）→ **2618/2839**（2048，+46%/+49%）→ **2915/3100**（3072，+62%/+63%）；
  单流 tg 8/32/65K = 48.65/43.94/33.13（1024）→ **62.95/55.25/36.26**（2048）。
  两臂 `spill=0 / batch step failed=0`，§64 的溢出风险在 ≤3072 不兑现。
- **满窗口径无需让步**（§65.2 ⑥ 维持）：`all_prompt_exact` / `edge_exact` /
  `prompt_plus_gen=[262144×4]` / `held_edge=4` / `errors=null`，det×3 两臂同一组 digest。

### 65.5 micro 阶梯的完整账，以及它附带撞上的两条上限

r7 四臂同画像、同 payload 缓存、同 tier 隔离，`--long-pipeline-micro` 是唯一变量
（`--long-micro-per-stage 0` 保持，故 `micro_for()` 不参与，见 §64）。几何自述四臂一致：
`prefix=24/8192`、`groups=4/1`、`kv=262144+1179648`、`saved prefix-cache states ... states=24 gib=2.658`。

| micro | 冷 prefill 32K / 122K (lone) | 真冷 C4 span / sum_tg | 暖 C4 reuse / sum_tg | 单流 tg 8 / 32 / 65K | 真 spill / stepfail |
|---|---|---|---|---|---|
| 1024（现网） | 1799 / 1899 | **不可用**（§65.2 ④：该臂内校准，复用 0.9998） | 0.9998 / **81.5** | 48.65 / 43.94 / 33.13 | 0 / 0 |
| 2048 | **2618 / 2839**（+46% / +49%） | 693.0 s / **25.6** | 0.9697 / 61.7 | **62.95 / 55.25 / 36.26** | 0 / 0 |
| 3072 | 2915 / 3100（+62% / +63%） | 745.4 s / **24.9** | 0.9697 / 57.9 | 60.01 / 57.67 / 36.27 | **5** / 0 |

**上限一（安全）：2048 是 262K 满窗下最大的不 spill 档。** `grep -c "spills into host memory device="`
在 M1024/M2048 = 0，M3072 = 5（device 2/3，`vram_mib=1858/2036`），且 `batch step failed=0 / status 500=0`
⇒ 3072 会溢出但还能自愈，4096 是 §64 判过的位置。**采纳档只能是 2048**，除非同时给出空余。

**上限二（性能）：micro ≥2048 把暖态复用从"末端锚点"打到"最后一个 8192 间隔点"。**
两臂暖态 `cached_tokens=253952 = 31 × 8192`（`--prefix-cache-interval 8192`），而 M1024 与现网生产日志
都是 64 对齐的末端：`ptok=253881→cached=253824`、`253920→253888`、`254001→253952`（gap ≤64，
`bootlog/legion-4-20261203-113021-BENCH8123.log`）。`save_points`（`src/engine/saved_states.rs:191-217`）
恒把 `end = prompt_len / block * block` 作为 **Anchor** 加入，且 `SavedStates::store`
（`:158-176`）只对 **Spaced** 设"至多半表"上限、Anchor 不受约 ⇒ **末端锚点丢失不是间隔造成的，
只有两种可能**：(a) 24 槽表在 4 条并发深 prompt 下被挤占（`spaced >= slots/2 = 12` 时驱逐 LRU spaced，
Anchor 抢占仍可能因 `dropped` 的 tail 块回收而失败）；(b) 该点在 micro ≥2048 的分块推进中从未与
`seq.n_past` 相等，故 `lm.rs:10230` 的 `at == seq.n_past` 判据不触发、保存被跳过。
代价可量化：每轮追问多算 7,936 token ≈ 2.6 s（按 3072 档 3.1K tok/s），对 256 token 的解码窗
（≈11 s）是 **~23% 的固定税**——它足以解释暖 C4 从 81.5 掉到 57.9-61.7 的主要部分。

**推论：r7 的暖列不能作为 micro 的判负证据，但复用税是真的。** 判 (a)/(b) 的臂已排入 r8：
`P32 = micro 2048 + --prefix-cache-states 24→48`。若复用回到 0.9998 ⇒ 是表容量（配置可修，
每槽 113 MiB，48 槽 5.3 GiB host，可负担）；若仍是 253952 ⇒ 是分块与保存点不相交（要动码，
且现网 1024 的暖态优势因此是**结构性**的，不能靠加卡或加槽绕过）。

**冷风暴一侧的账（真冷两臂）**：4 × 261,888 = 1.047M token 的 prefill 需求在 M2048/M3072 分别用
693 / 745 s 完成 ⇒ 有效聚合计 **1,511 / 1,405 tok/s**，只有 lone 速率（2839 / 3100）的 **53% / 45%**。
同窗内每流 tg = [22.88, 0.50, 0.73, 1.52] / [0.69, 0.48, 1.49, 22.27]——**恒是"最后完成 prefill 的那条满速"**，
与 §65.4 的 `veto_prefilling=82`（M2048）一致：其余三条在别人的 prefill 期里只能捡到零星窗。
⇒ micro 抬 lone PP，但**不改变冷风暴的聚合**（25.6 → 24.9 在噪声内），因为风暴的上界是
"prefill 与 decode 对引擎步的争夺"，不是单步效率。这条是 §65.1 的续，也是 r8 `S4`（`--prefill-slots 2→4`）
要验的那一侧。

## 66 冷风暴的真实机制：解码行**在**窗里，但每步只推进一次，而该步的成本是一整块 prompt

r8 的 T2048 臂在冷风暴进行到 step 101 时留下决定性的一行（`LEGION_DEBUG_STEP_TIMING=1`，
`logs/legion-4-20261205-022934.log`）：

```
step timing step=101 groups=2 chunk_tokens=[8, 8192] decode_rows=2 verify=false step_ms=5899.96 model_gb=347.05
```

**读法**：这一步同时带着 2 条解码行（8 token = 2 行 × 4 的草稿深度）与一条 8,192 token 的
prompt 块（= `--long-pipeline-micro 2048` × 4 stage 的一轮），墙钟 **5.9 s**。解码行每步采样一次
⇒ 它们的 tg 上界是 `1 / step_ms` ≈ **0.17 tok/s**，与实测 rider 0.48-1.52 同量级（风暴里步长不一，
小 chunk 的步把均值抬到 ~1）。

于是 §65 的问题被换掉了：**不是"深窗没批"，而是"批在同一步里、但那条步是 prompt 的步"。**
三处代码把这件事写成设计，不是缺陷：

- `src/engine/lm.rs:9905-9909`（注释原文）："the first prompt leads, as many tokens as it would take
  alone, run as micro-chunks; **the decoding sequences and the other prompts ride ahead of it as one
  micro-chunk of at most the micro-chunk's tokens**"——rider 与 prompt 共用一步是 `set_pipeline_riders`
  的定义，`ride = micro - decoding.len() * n_tok`（`:9924`）是它的预算。
- `src/engine/lm/pipe.rs:14-19`（模块文档）："**Groups form only while nothing else runs: no prompt being
  read**, the expert cache not lent … A prompt to read … drain them … whole steps run until the groups
  form again."——有 prompt 在读时，能把各组分开推进的轮转窗**按定义不存在**。这与 §65.4 的
  `veto_prefilling=82` / `veto_lend=0` 完全一致：否决来自 `prefilling`，不来自 `lend`。
- 单步 token 上限由 `micro_for()` 给（`src/engine/lm.rs:9917-9921`），而本 lane 有
  `--long-micro-per-stage 0` ⇒ `micro_for()` 直接返回常量（`:1747-1749`，见 §64）——
  **步长与"此刻有几条行在等解码"毫无关系**。

**由此得到一个双向的、必须用自适应才能同时拿住的账**：

| 目标 | 想要的 micro | 证据 |
|---|---|---|
| lone 冷 prefill（PP） | **大** | 1024→1899 / 2048→2839 / 3072→3100 / 4096→3154 tok/s（122K，r7 同画像四臂） |
| 风暴内解码速率 | **小**（步长短 ⇒ 每步一次采样更值钱） | rider tg ≈ 1/(micro×stages 的步耗时)，2048 档实测 5.9 s/步 |
| 上限 | 2048 | 3072 起 stage=3 的 compute buffer 进 UM 回退（`out of VRAM for a step` ×3、spill ×5）；4096 档回退本身失败：`cudaMemcpy: invalid argument: dst … in …+2460 MiB device` ⇒ 4 条请求全 500（r7 M4096，与 §64 的"别用 HMM 超配救 OOM"同一件事） |

**便宜的代理实验已经在跑**（r8 的 `T1024` 臂，真冷夹具）：若 1024 的真冷 C4 聚合显著高于 2048 的
25.6，则"小 micro 换聚合"由纯配置成立，补丁只是把它变成**行感知**以同时保住 PP；若反而更低，
说明风暴聚合由 PP 总量封顶（§65.1），此时任何步形调整都只是重新分配同一段时间。

**补丁形状（待 T1024 判后动手，`src/engine/lm.rs:9917` 一处）**

```
micro = self.capped(self.long.micro_for(left.min(max_batch), stages));
if rows_aware && decoding.len() >= 1 {          // LEGION_MICRO_ROWS=1
    micro = micro.min((base_micro / decoding.len()).max(MIN_RIDER_MICRO));
}
```

默认关 ⇒ 现网 bitwise 不变。开 ⇒ 改 chunk 形状 ⇒ 非 bitwise，三门禁。验收用同一风暴夹具的三个数：
`span`、`sum_tg`、`tg_min`（rider 的下界才是"多智能体是否真的并行活着"）。

## 67 r8 判决：配置层对现网形状已不敏感；暖态复用税随夹具而非 micro；冷风暴由 PP 总量封顶

四臂同二进制（`bin-hgate`）、同 payload 缓存（r7 salt，冷臂零校准）、每臂拷贝现网画像起步、
独立 conv-tier。全部几何断言 PASS、`errors=null`、`window_fully_consumed=4`、det×3 四臂同一组
digest（改 micro/states/slots 都不动 1K 段）。

| 臂（micro/slots/states） | 冷PP 32K/122K | 真冷C4 span/sum_tg/tg_min | 暖C4 reuse/sum_tg | 123K C1/C2/C4 | tg 8/65K | spill/fail |
|---|---|---|---|---|---|---|
| **T2048**（2048/2/24） | 2559/2822 | 693/25.6/0.50 | 0.9697/60.8 | 37.7/64.0/**111.7** | 52.2/33.1 | 0/0 |
| P32（2048/2/**48**） | 2620/2872 | 694/25.6/0.50 | 0.9697/58.1 | 36.2/64.8/111.2 | 51.7/33.3 | 0/0 |
| S4（2048/**4**/24） | 2585/2849 | 689/25.6/0.51 | 0.9697/58.5 | 36.7/63.7/112.7 | 50.7/33.1 | 0/0 |
| T1024（**1024**/2/24） | 1772/1916 | **889**/24.9/0.38 | 0.9697/60.3 | 35.6/62.7/112.3 | 50.3/33.2 | 0/0 |

**判决一：小 micro 换风暴聚合——判负。** T1024 真冷 C4 的 sum_tg=24.9 与 T2048 的 25.6 同值，
span 反而 +28%（889 vs 693）。§66 预留的那支箭落地：风暴的聚合由 prefill 总量封顶（1.047M token ÷
有效 PP 速率），步形只重新分配同一段时间。rider 采样率随步长变，但风暴更长，两者精确相消
（1024 档步 ~3.5 s、rider ~0.29/s；2048 档步 ~5.9 s、rider ~0.17/s；每流的样本总数由窗几何定）。

**判决二：暖态复用税不是表容量，也不是 micro——是夹具态的函数。** P32（states 24→48）与 T2048
逐项持平，四臂 warm reuse 全部钉死在 0.9697 = 253952 = 31×8192。r7 的 T1024 臂读到 0.9998/81.5，
是"臂内校准首贴长 prompt"留下的态；r8 用干净的先冷后暖序列重测，T1024 也只剩 60.3。⇒
**§65.5 的"8192 末端税"在微形式上归因于 chunk 网格与 n_past 的交点对齐**（`saved_states.rs:200` 的
end Anchor 在 1024/2048 两档都没进可复用集），与槽表容量、micro 大小无关。修法只能是引擎侧
（让 end Anchor 在任何 chunk 网格下都可 resume），已挪给 dev 线挂账，生产侧接受现值。

**判决三：`--prefill-slots` 2→4 无收益。** S4 全列与 T2048 同值——风暴里 4 条冷行并不会并行推进
（`prefilling` 的 lead 定义使其余行仍是 ride），slots 只在 >4 条同刻冷入时改变准入顺序。定档维持 2。

**净结论**：配置层（micro/states/slots）在现网形状上已经没有可摘的聚合果子；剩下的聚合把手只有
**rows-aware round**（§66 的补丁形状，r9 验证）与**冷入错峰**（调度层，挂账）。
采纳侧唯一的确定红利是 micro 2048 的 **PP +48% / 风暴 span −22%**（r9 的 R0 臂即以此为新基线）。

## 68 r9 判决：rows-aware round 判负——轮次没有除以行数，付了 staging 税没买到采样率

两臂同 `bin-rows`（`331c8c1`），R0 rows 关、R1 rows 开，micro 都钉 2048。R0 先自证可信：
真冷 C4 **693.94 s / 25.4 / tg_min 0.51** 对上 r8 T2048 的 693.19 / 25.6 / 0.50（0.1%），
暖 58.0（同带）、123K 未测（R0/R1 只测风暴三数）。

**R1（`LEGION_MICRO_ROWS=1`）三项全负**：

| 数 | R0 | R1 | 判 |
|---|---|---|---|
| 真冷 C4 span | 693.9 s | **833.6 s（+20%）** | PP 付出 fill/drain 税 |
| sum_tg | 25.4 | 24.6 | 聚合没换到 |
| tg_min | 0.51 | 0.40 | rider 没有更快 |

机制读法（R1 boot `logs/legion-4-20261205-045923.log` 的 step timing）：
`chunk_tokens=[16, 8192]`、`[1022, 7936]`——**lead 的 8192 轮没有缩**，缩的是 ride 预算
（`ride = micro - decoding×n_tok`，`lm.rs:9946`）。`set_pipeline_micro(micro)` 给 lead 的轮是
`micro × stages`，而补丁除的是每-stage 的 `micro`——div_ceil 只作用在 ride 分配与专家 staging 的
每-chunk 固定成本上：**每 micro-chunk 全路由专家的账（§54 教训）原样付了两遍，步长反而拉到
7-8 s、model_gb 347→700-995 GB/步**。rider 每步采样一次的几何没有任何一步因此变短。

**结论（§66 的账这样平）**：`tg = 1/step` 成立，但 `LEGION_MICRO_ROWS` 缩的不是 `step`。
真正的"短轮"要么动 lead chunk（`micro × stages` 这一侧，需要配套解决 3072+ 的 compute-buffer
上限，即 §65.5 的 UM 回退线），要么动调度让深窗行**轮换坐快道**（§66 P2-A 的窗间轮转，Rust
side、不动步形）。两者都比这个 env 重。补丁保留在 `micro-rows` 分支（默认关、现网 bitwise
不受影响），按本判决**不采纳、不再回炉**，除非先解决 lead-chunk 侧。

## 69 r8b 判决：冷 PP 的 2-3 倍落差是一枚旗——`--prefix-cache-states 24`；机制组的账是零

作者档（`docs/run/ac922/qwen38-flash-next-ud-q4-k-xl-4x.md`）4 卡 lone cold prefill
32K/123K = **6316/8050**；我们现网 = **1784/1920**（A6 = 生产 argv 原样复测，与 r8 T1024 的
1772/1916 复现）。r8b 把生产 argv 削到记录形状（A0：micro 3072、states 0、全部冷层/准入机制剥离），
再一组一组加回来，同 boot 夹具只测 lone PP 与短窗 tg 梯：

| 臂 | 相对 A0 只加 | 32K | 122K | tg 8/32/65K |
|---|---|--:|--:|---|
| A0 | —（记录形状） | 4597 | 6175 | 41/50/40 |
| A1 | +mmproj | 4782 | 6024 | 39/48/40 |
| A2 | +conv-tier 全套 | 4526 | 6161 | 40/49/40 |
| A3 | +max-batch-tokens 8192 | 4573 | 6199 | 41/49/41 |
| A4 | +resident-window-budget/admit-wait | 4547 | 6190 | 41/47/41 |
| A5 | +expert 四件（profile/heat-cap/peer-fetch/per-stage 0） | 5018 | 6424 | 53/53/44 |
| A7 | +shaping（slots 2 + depth-stop + peer + states 24） | 2746 | 3149 | 43/51/35 |
| A8 | +**只加 states 24** | 2687 | 3056 | 43/51/40 |
| A6 | 生产 argv 原样（states 24 + micro 1024） | 1784 | 1920 | 51/56/36 |

**判决一：我们为保障并发/复活加的全部机制，冷 PP 代价 ≈ 0。** A1-A5 逐组回归 A0（±3%，mmproj/experts
甚至更好），A5 还带来短窗 tg +25%——**"为多智能体加的东西没偷走单流速度"，这条现在有数了。**

**判决二：落差的主体是一枚旗。** A8（只把 states 0→24 加回，别的都不动）= 2687/3056，
**单旗 −42%/−50%**；A7（shaping 全组）≈ A8，说明 shaping 里其余三件也是零成本。
剩余落差是 micro：A8 在 micro 3072 读 3056，A6 同 states 在 micro 1024 读 1920（−37%）
——这与 r7/r8 的 micro 梯一致。**冷 PP 落差 = states 税 × micro 选择，没有第三项。**

机制归因（代码向，留给二开）：states 24 意味着 prompt 每过一个 `prefix-cache-interval`（8192）
就注册一次可续跑快照；快照注册发生在 prefill 的关键路径上，122880-token 的 prompt 要过 15 个点。
`--prefix-cache-interval 32768` 把关键路径上的注册砍到 4 次——这是 r10（臂 I32，生产形状 +
拷贝的生产 conv-tier + 完整 r8 夹具）直接判的数：若 I32 把 lone PP 从 1784/1920 抬向 ~2700/3100
一侧，且 123K 带与满窗暖态回归，states 税就能收走大半而不动任何语义。

**判决三：短窗 tg 与记录形状无关，与 expert 四件有关**（A0 41 vs A5/A6 51-53）。
**A0 的 tg 不是"记录的红利"，我们的生产档在短窗 decode 上本来就站在 A5 那一侧。**

## 70 r10 判决：`--prefix-cache-interval 32768` 只收回 states 税的约三分之一，未到采纳线——税的主体在单次注册成本，不在注册点数

臂 I32 = 生产 argv 原样 + interval 8192→32768 + **生产 conv-tier 的拷贝**（513 GiB，含此前
gate 落在现网盘上的 R7A 会话件）+ 完整 r8 夹具。启动自述 `prefix=24/32768`，argv 断言
（interval / tier 拷贝 / 画像拷贝）全过。

| 指标 | A6（interval 8192） | I32（32768） | 读法 |
|---|---|---|---|
| lone PP 32K/122K | 1784/1920 | **2130/2232** | +19%/+16%；A8 参照 2687/3056，只走约 1/3 路程，**未过 ~2500 采纳线** |
| 暖 C4（8 轮夹具） | 58-61 | 56.5 | boot 漂移带下沿，视作持平 |
| 暖 reuse | 0.9697（夹具封顶） | 0.9697 | cached=253952 同为 8192 格点——此旗未伤暖复用封顶 |
| 123K C1/C2/C4 | 32.4/62.6/~112 | 32.42/62.63/112.49 | 持平 |
| tg 8/32/65K | 51/56/36 | 65/60/45 | 方向利好但短窗 tg 跨 boot 摆幅大，不作采纳依据 |
| 满窗 4×262144 | PASS 4/4 | **PASS 4/4**（edge-exact） | 不变 |
| det×3 | 同组 | 六 digest 三跑同组，与 r7/r8 同组 | 数值中性 |
| spill/um/stepfail/panic | 0 | 0 | 干净 |

附带实测（盘暖形状首次单列）：conv-tier 带 R7A 会话集时，"冷 C4 风暴" span **43.0 s**、
sum_tg **58.9**——CC 冷但盘上有件的复活形状几乎全程是复活+decode；r8 的 889-959 s / 24-25
是**盘也冷**的再预填充形状。两形在生产并存（新会话=全冷，追问=盘暖），读数时别互相冒充。

**判决：不采纳。** interval ×4 把关键路径上的注册点从 15 个砍到 4 个，lone PP 只抬 16-19%——
states 税的主体是**单次注册自身的成本**（快照拷贝字节、槽表动作、pinning 行为），不是注册点
数量。根治仍按 §69 归给引擎侧：把快照注册移出 prefill 关键路径（异步登记/后台接管）。
粗 interval 的替代对真实会话有尾部代价：快照格点从 ≤8192 放宽到 ≤32768，落在两格点之间的
追问要多补最多 ~24K token 的再预填充（本夹具的 253952 封顶看不出它，因为封顶在 8192 格点）。
收益不足、尾部风险常驻，性价比不成立。

生产维持 `prefix=24/8192`，lane.env 未动；r10 归档在 `out/r10/I32/`
（arms/notes/start/boot.log，boot 日志 `legion-4-20261205-063057.log`），判决落定后删
`/data/cache/conv-tier-r10` 回收 513 GiB。

## §66 · 一个完整生产 boot 的并发账：请求从不重叠、6-8 s 排队地板、成窗 2 / 397,887（2026-12-05，零干预）

数据源只有 `logs/legion-4-20261205-064720.log`（06:47 CST 起，观测到 12:35，5.8 h，424 条请求，
全部深窗），加 `tools/ac922/prodbill.py` 全量跑与两次独立复核（请求区间扫描、`queue_ms` 分层）。
引擎未受任何打扰，也没有打负载。

**① 并发不是"偏低"，是零。**

- 采样 25,345 个 decode 窗：`seqs=1` 占 **100.0%**（`rows=1` 同样 100%）；`piped round timing`
  整 boot 只有 327 行。
- 时间加权"同刻解码流数" = **1.00**；把 424 条请求按 `[end-seconds, end]` 还原成区间，
  **重叠秒数 = 0 / 86,400**。
- 成窗账本（§65.2 同口径，逐秒计数的求和）：`formed=2`、`veto_shape=397,887`、
  `veto_prefilling=4`、`veto_lend=0`、`veto_cache=0`、`veto_geometry=0`。
  ⇒ `can` 的那条合取式（§65）与 `can_pipe()` 的 lend 否决（§42.7）**在这个 boot 里一次都没否决过**；
  形状否决全部来自"同刻只有一条解码流"，与 §65.2 的判读一致，只是这次是全量而非 31 行样本。

**② 每条请求都在排队，而机器是空的。**

- `queue_ms` p50 **7.2 s**、p90 9.3 s、max 936 s；431 条里**没有一条 < 0.1 s**。
- 单看一条 183K 暖请求：`queue_ms=6.28`、`seconds=7.93` ⇒ **墙钟的 79% 花在排队**。
- `queue_ms` 随 prompt 规模上升（65-100K 档 p50 5.73 s → 200-300K 档 7.92 s），
  但存在一段**与规模无关的 ≈5 s 地板**。
- 冷档（`cached_tokens < 90%`，n=12）p50 **590 s**：那是冷 prefill 本身，另一件事。

**③ 在这份日志里被排除的解释。**

- **不是带宽**：roofline p50 20.6%、p90 23.4%；每窗 `decode_model_gb=5.16` ÷ 22 ms ≈ 235 GB/s，
  摊到 4 卡 ≈ 59 GB/s/卡 = HBM2 屋顶的 6.5% ⇒ 步是等待/占用受限。
- **不是专家流读**：每窗字节分账 dense **89.7%** / exp_dev 6.7% / exp_host 0.8% / kv 2.5%
  （`hit_rate=0.834`）。"专家乘积占 61%" 是姊妹机器口径，本机不成立。
- **不是 ⑥ 的前缀让窗**：`admission: yielding the window to a sibling's prefix` 全 boot **0 条**。
- **不是磁盘复活搬运**：`conv tier:` 事件整 boot 仅 28 条，远少于 419 条暖请求 ⇒ 暖请求基本走内存态前缀。

**④ 于是聚合的账变成这样。** `聚合 = 同刻解码流数 × 单流满速`。同刻流数被卡在 1：一条请求在队列里
等到前一条解码结束才进窗（queue 6-8 s 与一条深请求的解码时长同量级——这条是**推断**，不是实测），
于是 `formed` 恒 0、流水线（整步 27.64 ms vs 轮转 10.02 ms = 2.2-2.8×）从不启用，
聚合恒等于单流。**深窗聚合的天花板既不是窗形也不是字节，是准入把并发抹平了。**

**⑤ 但"谁扣住了这 6 秒"日志答不出来 —— 本次补第一块砖。** `place()` 的四个 `Wait` 出口
（gate ×2、KV blocks ×2）和 pop 侧的四类跳过（park / hydration wave / window budget / batch room）
全无计数，§57 也早记过"gate 触发无计数"。本提交加：`Placement::Wait(WaitWhy{HydrateGate,Blocks})`
与 `Job{fit_at, place_ms, place_why}`，在放行的那一刻打一条
`admission waited queue_ms=… pop_ms=… place_ms=… first_pop_ms=… last_wait=… hydrated=… prompt=…`。
判读三选一：`place_ms` 大 ⇒ 池子容量或写者竞赛（容量票 / gate 票）；`pop_ms` 大且 `first_pop_ms`
也大 ⇒ 队列侧（预算、批内房间、wave）；`hydrated=true` 且 `pop_ms` 大 ⇒ 冷层复活。纯记录，
不动任何数值路径（`queue_ms >= 1 s` 才打，生产量级约 400 行/boot）。

**⑥ 下一枚箭（要 4 卡窗口，不占卡定不了）。** 现形状 `--pipeline-groups 4 --pipeline-min-group 1`
下 `on-demand` 准入被 `preempt.rs::resolve` 拒绝 ⇒ 每条请求预留 `prompt + max_tokens` 的整段 KV，
这与 §49.7 的"停放会话占住 80.7% KV 块"同族。三臂：**A** 现档；**B** `--pipeline-groups 1
--kv-admission on-demand`（整段预留换按需增长 + 抢占，代价是 §40.2 的 −31% 流水线红利，
但在同刻流数=1 的现状下那红利本来就一笔都没收到）；**C** 只把 `--conv-disk-hydrate-gate-ms` 置 0。
判据：`queue_ms` p50、"同刻 ≥2 条解码流"的秒数、`formed` 与 `veto_shape` 之比。**只要 B 把同刻流数
推到 2，其余档位（micro / groups / resident 预算）都得在真并发下重定档。**

### 66.1 补 · 地板有了名字：KV 块在空闲时就用掉了 97.7%，准入还要整窗预留（同日 13:13-13:15，只读）

`/metrics` 的仪表把 ② 的"谁扣住这 6 秒"往答案推了一大步（采样 14 次 × 8 s，未打负载）：

```
13:13:41 running=0 waiting=0 kv=21845/22360      # 空闲：块池只剩 515 块
13:14:21 running=1 waiting=0 kv=21831/22360      # 一条深请求在解码
13:14:53 running=0 waiting=0 kv=21844/22360      # 结束，回到 97.7%
```

- **空闲态 `kv_blocks_used/total = 21845/22360 = 97.7%**，剩下 **515 块 ≈ 33K token**。停放会话的
  前缀状态把池子占满，是 §49.7"停放占住 80.7%"在更晚时点的进一步收紧。
- 准入是 `Reserve`（`preempt.rs::resolve`：`--pipeline-groups 4` 拒绝 `on-demand`）⇒ 每条请求要预留
  `prompt + max_tokens` 整段。一条 `cached=182,808/183,311` 的暖请求，真正的新增是 503 token 的 prompt
  **加上 `--default-max-tokens 32768` 的 512 块生成余量** ≈ 515 块 —— **正好卡在空闲余量的边界上**。
  一次成功的准入必然要先回收（dirty 块还要走 conv-tier 写盘），这就要秒；
  等它进来，上一条已经解完了 ⇒ 同刻流数恒 1、`formed` 恒 0。
- 同一 boot 的 TTFT 直方图与此相容：490 条 **p50 ≈ 3.4 s**、均值 4.89 s、约 40 条 > 8 s。

**于是修复有两面，且都是已立案的票**：
① **准入侧留边距**（新票）：像 `--resident-window-budget` 管窗口那样管块——后台回收把空闲块维持在
一个下界（例如池的 6-10%），使准入不为回收付秒。它不是纯位中性改动（改的是命中率，而 cached 与冷算
在 Volta 上不保证逐位相同），要走三门禁。
② **允许在组边界抢占 / 放开 `on-demand`**（§49.7 已升二开首票候选）：整段预留才是"必须一次凑齐
515 块"的原因，按需增长 + 抢占把它变成"先进来，不够再挤"。
两面的判据同一个：**"同刻 ≥2 条解码流"的秒数**（现 0）、`queue_ms` p50（现 7.2 s）、TTFT p50（现 3.4 s）。
在此之前，任何窗形/字节的票都碰不到聚合，因为 `聚合 = 同刻流数 × 单流`，而同刻流数被准入钉在 1。

## §66.2 池余量解释被推翻了：停放 99.7% 的池，准入仍只要 1-10 ms（dev 2 卡，2026-12-05）

§66.1 把"准入必须一次凑齐 515 块、而空闲只剩 515 块"当作 7.2 s 地板的机制。本轮在 dev 车道
（卡 2/5，`bin-admitbill`，其余 argv 整份继承 lane.env）把那个前提做到了它声称的形状上：**先把池
用互异的深会话停放到 99.7%**，再放回合进去。

夹具：`eval/r5t.sh` 的 `t_prod` 臂 = 占池（`eval/parkdeep.py`，9 条互异 133,387 token 会话）+
`eval/turnqueue.py` 回合回放（T1 冷深 → T2 紧接的追问 → T3 停 30 s 再追问 → T4 再追问），两 pass。

| 量 | pass1 | pass2 |
| --- | --- | --- |
| 池占用（回放前） | 16256/16300 = **99.7 %** | 16267/16300 = 99.8 % |
| T1 冷（133,390 tok，需 ~2100 新块）`queue_ms` | **1** | **1** |
| T2 追问（cached 133,376/133,976）`queue_ms` | 9 | 10 |
| T3 停 30 s 后 `queue_ms` | 6 | 6 |
| T4 `queue_ms` | 5 | 6 |
| T2/T3/T4 墙钟 | 6.75 / 2.96 / 2.54 s | 7.40 / 3.11 / 2.79 s |
| 引擎 `admission waited` 行数 | **0** | （同一 boot） |

**1. §66.1 的余量算式在数值上成立、在因果上不成立。** 回放时池里真的只剩 44 块空闲，而 T1 要 2100
块新块、T2 要约 520 块（602 新 token + `--default-max-tokens 32768` 的 512 块生成额度），两者都在
**1 ms / 9 ms** 内准入。原因看 `place`：`available = free − reserved` 不足时它就地回收
（`radix.evict` + `evict_warm` 的 LRU 循环，`lm.rs:8331-8351`），停放前缀的释放在这里近乎免费。
⇒ **"停放 KV 把池占满"不是地板，为回收留边距那张票（§66.1 ①）的前提不成立，撤下。**

**2. 占池曲线：如实记，但拒绝按它下因果结论。** 单条 133K 冷 prefill 墙钟随池推进是
144.7 / 147.2 / 200.3 / 195.0 / 193.1 / 193.2 / 193.0 / 178.9 / **142.9** s：中途比头两条慢 33%，
但最后两条在 99.7% 时又快回原点。若是池占用在压 prefill，曲线应单调。它不是。所以这段慢是别的
东西（conv-tier 写盘起步、专家缓存回填收敛都在候选里），本轮没有为它立账，也不据它改结论。

**3. 于是 7.2 s 的地板只剩"并发形状"这一类解释，本轮零结果恰好把它收窄到四个具体候选**：

- **(i) 步边界粒度**：准入在步与步之间决定（`waiting.pop_fit` 在调度轮内，`lm.rs:7754`），冷深
  prefill 的一步就是几秒；一条追问撞进别人那一步，就等那一步。这条与"生产 p50 7.2 s ≈ 130K 冷
  prefill 一步"的量级巧合，是它现在最贵权重。**在测：`u_storm`**（两个冷深 prompt 同窗 + 追问）。
- **(ii) `--resident-window-budget` 的窗账**：`resident + (prompt+max_tokens) <= budget` 不满足就
  `Fit::Blocked`，饿到 `--resident-window-starve`（默认 90 s）才走 `Fit::Starved`（`lm.rs:7735-7751`）。
  停放不记账（会话已结束、窗已释放），所以本夹具不可能触发；生产是"多条深窗**同时在编**"。
  **在测：`u_wave`**（三条 4096-token 长答的深窗在编 + 追问 + 一条 2K 短请求对照）。
- **(iii) ⑥ 同刻去重的让路持留**：生产带 `--admit-prefix-wait-ms 60000`，同前缀的兄弟在 prefill 时
  这条被反复回 park。它也是 pop 侧，且 `first_pop_ms` 小、`last_wait=pop`。
- **(iv) 磁盘复活门**：本夹具从未让它触发（会话没被挤到盘外，`admission waited` 0 行），因此
  `t_gate0` 臂只能证明"没有复活时 gate 无关"，不能证明别的。

**4. 夹具本身修掉两个坑**（都会让"零结果"看起来像成功）：`RT_TURNS` 文档说字符、实现按
`PLEN/10` 份 64 字符行，实际是字符的 6.4 倍——第一次尝试据此发出 1.18 M token 的 prompt，被引擎打回
HTTP 400 而 traceback 里看不到原因（现在打印响应体）；以及占池这一步：不占池时车道 99% 空闲，
任何"回收不足"的地板都无从出现，r5t 的第一次尝试正是这样"什么都没测到"。

**5. 判据不变**：`同刻 ≥2 条解码流的秒数`（生产现 0）、`queue_ms` p50（现 7.2 s）、TTFT p50（现
3.4 s）。但修复的排序改了：**先确定是 (i) 还是 (ii)/(iii)**，因为它们分别指向"把准入挪进步内/缩短
步"与"改窗账/去 hold"，而 §66.1 的①已经出局。

## §66.3 地板有名字了：**一条 prefill 步**（现网日志直读，2026-12-05）

§66.2 排掉了池容量之后，用**同一个生产 boot 的日志**（`legion-4-20261205-064720.log`，
`LEGION_DEBUG_STEP_TIMING=1`，642 条 `request done`）就能把剩下的候选分开关掉，不需要新窗口。

**1. `queue_ms` 的形状是"地板"，不是"尾巴"。**

| 组 | n | p50 | p90 | max | 分布 |
| --- | --- | --- | --- | --- | --- |
| warm（cached ≥ 90%） | 628 | **7.29 s** | 9.12 s | 59.5 s | <3 s **0.0 %**；3-6 s 13.9 %；**6-10 s 81.1 %**；>10 s 5.1 % |
| warm 深窗（≥150K） | 346 | 7.74 s | 9.54 s | — | 同上 |
| cold（cached < 90%） | 14 | 555.7 s | 621.2 s | 936.3 s | 多步 + 排队，另一回事 |

一条 warm 追问**从来没有低于 3 s**。容量的匮乏给出的是长尾（有人早早进来、有人等到天荒地老），
而这里是一条下界 + 集中在 6-10 s 的峰：这是"必须等某件定长的事做完"的签名。

**2. 那件定长的事量出来就是它。** `step timing` 行（本 boot 采样 27 条 prefill 步）：

| 该步 prompt token | n | `step_ms` p50 | p90 | max |
| --- | --- | --- | --- | --- |
| 1-1024 | 21 | 1502 | 2994 | 3116 |
| 1024-4096 | 2 | 3149 | 3988 | 3988 |
| **8192-12288** | 4 | **6773** | 6867 | 6867 |
| decode 步（对照，n=33695） | — | **28.2 ms** | 31.1 ms | 121.5 ms |

⇒ **冷 prefill 一步 ≈ 6.8 s，decode 一步 ≈ 28 ms，而准入只在步与步之间决定**
（`waiting.pop_fit` 在调度轮内，`lm.rs:7754`）。warm `queue_ms` 的 6-10 s 峰 = 撞进一条正在跑的
prefill 步；3-6 s 那 13.9% = 撞进短一点的步。**7.29 s 的 p50 就是 6.77 s 的步长加一点排队。**
这也解释 §66.2 的零结果：那条 dev 车道回放时没有并发的冷 prefill，脚下只有 28 ms 的 decode 步，
所以地板根本不存在。

**3. 与 §31.3 拼上：步长由 `--prefix-cache-interval` 决定，两个 batch 旗标不绑。**
§31.3 已经从日志反证过：paged 路径把 `chunk` 置 `usize::MAX`、预算
`max(long_batch_tokens, max_batch_tokens) = 16384`，lead 停在 8192 的唯一解释是
`save_cut → chunk_end(...)` 把步切到下一个状态存档点，而生产带 `--prefix-cache-interval 8192`。
本轮的 6.77 s / 8192 token 与此独立吻合（有效 1.2-1.8K tok/s，和 cold 请求的 pp 速率同阶）。
Wave18b 也已判死另一侧：`--long-batch-tokens 512 --long-pipeline-micro 512` 缩步会让"每个 lend 步
把所有路由专家 stage 一遍"摊到更少 token 上，62K 档 pp 崩 3.4×。

**4. 于是修复面重写（§66.1 的两面都不对了）**：

- ①（留块边距）——**撤**（§66.2）。
- ②（放开 `on-demand` / 组边界抢占）——**降级**：它买的是"同刻更多行"，与"追问等一步"无关；
  仍是 §49.7 的票，但不是这条地板的解。
- 新 **③ 有人等就缩短这一步**（本轮首推）：等待队列非空时给该步的 prompt token 一个上界，队列空时
  保持大步不吃 prefill。引擎里这件事的原型就是 SLO 整形（`--itl-target`），而它与 `groups>1` 互斥
  （`src/engine/slo.rs:72`，账上早已记为"改动小的解禁票"）。**判据现成**：warm `queue_ms` 的
  `<3 s 占比`（现 0.0 %）与 p50（现 7.29 s），prefill 侧盯 62K/123K 档 pp 不回退。
- 新 **④ 配置级形状对照**：`--prefix-cache-interval 4096` 把步长对半砍，若地板随步长线性下来，
  就证明 ③ 的形状对（代价：`--prefix-cache-states 24 × 4096 = 98K` 覆盖不到 262K 窗尾，
  深窗复用会掉，需同框读 `cached/prompt`）。
- 步长与 `--prefix-cache-interval` 挂钩还留一个副作用要记：**它决定前缀复用的粒度**，
  所以 ③/④ 都不是 bitwise 票，走三门禁。

**5. 这条结论的可迁移部分**：任何"准入 p50 恰好等于某个已知步长"的场景，先查准入决定的**位置**
（在步内还是步间），再谈容量与字节。本例里 `聚合 = 同刻流数 × 单流` 仍然成立，但把同刻流数钉在 1
的，不是显存、不是带宽、不是专家，而是**调度轮之间那 6.8 秒**。

## §66.4 缩短这一步的旋钮早就找到了，但它是个**带依赖**旋钮：micro（2026-12-05）

§66.3 说"地板 = 一条 prefill 步"。顺着步时往下追，账本里其实已经有这个旋钮，而且已经和满窗标定
撞过一次——把两段账放在一起，才看得见修复该长什么样。

**1. 每步字节的记账单位是 micro-pass，不是 prompt 组。** `prefill-shaping` §8.1：
`experts.rs:940` 的 `read_at_most(pairs, staged)` 让每层 device 读量 =
`min(pass 的 (token,expert) 对数, 本层专家数) × 单专家字节`，而激活 8 专家 ⇒ `pairs ≥ n_expert` 恒成立，
于是 **bytes/token ≈（本层全部专家字节 × 层数）÷ micro**，与步里有几组无关。
本轮从现网日志独立复核到同一量级：8192-token 步 `model_gb=656.9` ⇒ **80 MB/token**，
`stage_mib=[159524,153635,155635,157635]`（每卡每步 stage ~156 GiB），`step_ms=6866`。

**2. 但 micro 在 4 卡上被两次实测钉回 1024**（都在 `lane.env` 的行内注释里，不在正文，故此前没和
§66.3 接上）：

| 档 | 结果 | 出处 |
| --- | --- | --- |
| micro 4096 | 冷 prefill −61.9% / 请求墙钟 −56.1%（**2 卡**，tg +3.8% 未受损） | prefill-shaping §8.3 |
| micro 4096（4 卡） | **死在 unified-memory spill**：261,893 冷 prompt 返回 500；加 `--no-expert-cache-fill-prompt-room` 还spill 10 次 | lane.env（§458.1），action-path 判负清单 |
| micro 2048（4 卡） | 满窗 `sum_tg` **91.1 vs 1024 的 97.8（−7.4%）**；123K 带打平（111.9/113.7） | lane.env `calib4 A1 2026-12-04` |

⇒ 现生产 1024 不是疏忽，是满窗档量出来的选择；`--long-pipeline-micro` 的正确说法是
**"每 prompt token 的字节 ÷ micro"与"每 decode token 的专家 VRAM 命中"在抢同一块 VRAM**
（micro 变大 ⇒ 步缓冲变大 ⇒ `kept_mib` 掉 ⇒ 专家又得从 host 补读）。

**3. 最不舒服的一条推论：1024 是为一个"地板使它到不了的形状"选的。**
`calib4 A1` 的判据是 **4×261K 同窗** `sum_tg`；而 §66 统计的 5.8 h 生产 boot 里
**同刻解码流数 = 1.00、同刻重叠 0 s**。也就是说：买并发的旋钮（缩步）恰好是满窗 tg 上亏 7.4% 的
旋钮，而满窗 tg 的标定形状在生产里从未真正出现过。两个测量不矛盾，它们是**同一个旋钮在并发轴两侧
的定价**——所以定档必须带上并发条件，不能只比 tg。

**4. 因此修复形态不是"把 micro 调到 X"，而是让 micro 跟着状态走（新二开候选，暂名 ③′）。**
需要的判据都在同一个决策点可达：`LongPrompts::micro_for(tokens, stages)`（`lm.rs:1747`，
`micro_per_stage<=0` 时直接返回常量——生产就是这条），以及 lend 期的 `long_micro_cap`（#1216）。
规则形状：**冷深 prompt 在读、而解码行少/浅 ⇒ 用大 micro（省字节、缩步、放行排队者）；
深解码行在世 ⇒ 用认证过的 1024（保命中、保 tg）**。它改 chunk 尺寸 ⇒ 非 bitwise ⇒ 三门禁。

**5. 判据（与 §66.3 同一条尺）**：混窗带 warm `queue_ms` 的 `<3 s 占比`（现 0.0 %）与 p50（现 7.29 s）；
同 boot 必须同时守住满窗 `sum_tg` 97.8 锚点与 spill/fatal 0。**任何一侧单独变好都不算过。**

**6. 在测**（dev 2 卡，链条 `tools/ac922/chain-shape.sh`）：`u_storm` vs `u_storm_m2048`
——同一条追问分别撞在 1024 与 2048 的冷风暴步上，读 `queue_ms` 是否随 bytes/token 线性下降；
`u_wave` vs `u_wave_m2048` ——三条长答深窗在编时，地板与 tg 各自怎么走。

### 66.5 · fixture 缺陷：追问重复了深文，warm 样本其实没进过队列（同日 15:24，F4 首轮暴露）

F4 第一轮两条臂都在 ~7 分钟跑完、账单上 `warm queue_ms: n=0`。原因在夹具，不在引擎：

```python
conv = [{"role": "user", "content": deep}]          # A 相已经把深文放进会话
follow = deep + " And in one line: ..."             # 追问又整份重复了一次
ask(conv + [note, noted, follow])                   # B 相 prompt = 2 × 深文
```

服务端在校验阶段就拒了：`HTTP 400 prompt is 266761 tokens, the context is 262144`。也就是说
**B/C/D 三相从未发生**，脚本读到的 1-9 ms 全是 A 相冷轮的 `queue_ms`。已修
（`eval/stormturn.py:65`、`eval/waveturn.py:102`）：follow-up 只带新问题——这才是生产暖轮的形状
（前缀整段命中、新增几十 token）。`eval/turnqueue.py` 无此问题（它按会话增长构造）。

**对既有结论的影响，如实记账**：

- **§66.2「池子余量」的判负证据降级**。该节说"park 到 99.7 % 后 queue_ms = 1 / 9-10 / 6 / 5-6 ms、
  `admission waited` 0 行"，其中那几个 ms 级读数来自 A 相冷轮：冷轮到达时车道本就空，
  它们不能证明"深暖轮的整窗预留不需要余量"。故 §66.1 的预留票**不是被证伪，而是从未被正确重测**。
  重测要做在修好的夹具上（带 park 的臂），排在 F4 之后按需决定。
- **§66.3 不受影响**：那里的 6-10 s 地板取自生产真实 boot 的 `request done`（n=642），不经过这些夹具。
- 一个正面副产品：400 发生在准入之前，说明**服务端校验先于排队**——所以 `queue_ms` 不可能被
  "被拒请求"污染，§66.3 的分布是干净的。

### 66.6 · micro 的算术：每微块搬一遍全集专家，步是 C2C 绑定而不是 HBM 绑定

把 §66.3 的读数拆到能算的量，机制就自己出来了：

- 一个 8192-token 的步读 `model_gb=656.9`。生产 micro=1024 ⇒ **8 个微块** ⇒ **82 GB/微块**，
  而本机专家全集 `expert_host≈74.2 GiB` ⇒ 每个微块搬的正是**一遍全集**。
- 这不是浪费，是路由的必然：top-k≈8、128 专家、1024 token 的微块，期望覆盖
  `128 × (1 − (1 − 8/128)^1024) ≈ 128`（几乎全部）。⇒ **bytes/token = 专家全集 ÷ micro**，
  与 §8.1 的 `bytes/token ≈ (all-expert bytes × layers) ÷ micro` 同式，也解释了为什么
  `long_micro_cap` 的注释说"更小的微块把每个专家搬得更频繁"。
- 656.9 GB ÷ 6.82 s = **96 GB/s**——但这是**四张卡的合计**，摊到每卡 ~24 GB/s，而本机每卡链路
  roof ≈ 50 GB/s（由 `decode_link_gb_s` 14-17 GB/s 对应 roof 20-33 % 反推）。⇒ **大步只吃掉约一半
  链路，另一半是 sm70 的专家乘积计算**（`roofline_pct≈11 %` 那个读数是拿 HBM 峰值 ~884 GB/s 算的，
  对 host-tier 步没有判断力，别用它当"还有富余"的证据，也别用它当"已经打满"的证据）。
- 因此 micro 翻倍**不会**把步长砍一半：它砍的是链路那一半（Amdahl），估计 −25 % ~ −45 %。
  旁证来自 §8.3：2 卡 micro 1024→4096（流量 ÷4）冷 prefill 只 −61.9 %，不是 −75 %。
- 推论（待 F4 检验）：micro 1024→2048 ⇒ 微块数减半 ⇒ **同一个 8192-token 步 6.82 s→~3.4 s**，
  地板同比例下降。这是 §66.4 预测 0.5× 的机制依据。

**仲裁器是单向的**（新事实，影响补丁形态）：`long_micro_cap()`（`lm.rs:9429`）算的是"lend 剩下的
VRAM 装得下多大的 step buffer"，`cap >= micro` 时**返回 (0,0)＝不封顶**，否则把 micro **调小**
（下限 `MIN_LENT_MICRO=512`，`lm.rs:1644`）。即上游的状态跟随只会**往下**修；我们钉的 1024 是硬
天花板（且低于自适应下限 `MIN_MICRO=2048`，`lm.rs:1641`），生产还额外用 `--long-micro-per-stage 0`
关掉了按 prompt 尺寸的自适应（`micro_for` 直接返回常量）。⇒ **地板是我们自己选出来的，不是机器给的。**

**补丁落点比 §66.4 设想的更小**：`micro` 的唯一取值点在 `lm.rs:9984-9987`，而 `decoding.len()`
在同一作用域里已经在用（`ride = micro.saturating_sub(decoding.len() * n_tok)`，`:9990`）：

```
天花板 = 深解码行在世 ? 1024(认证值) : 2048(省链路)
```

四行、单点、env 可回滚。代价账已经付过一半：−7.4 % 的满窗 `sum_tg` 只在"深解码行在世"时才是代价，
而那一档在生产 5.8 h 里同刻并发 = 1.00（§66.4）。非 bitwise（改 chunk 尺寸）⇒ 三门禁。

### 66.7 · F4 实测（4 卡，生产二进制 bin-hgate，卡 0,1,3,4，端口 8097，生产停进程而非防火墙）

夹具 `eval/stormturn.py`（修好 S66.5 的重复深文之后），深度取生产暖轮那一档：
`RT_TURNS=800000` 字符 ≈ **177,837 token**，`RT_STORM=3`。argv 从 `/proc` 核实：
`--gpus 4 --long-pipeline-micro 1024 --max-batch-tokens 8192 --prefill-slots 2`。
boot `legion-4-20261205-152528.log`，15:26:03 起 pass1，15:36:52 完。

**f1024 pass1（对照臂 = 生产原样）**

| 相位 | queue_ms | wall | prompt | 该相吞吐 |
|---|---|---|---|---|
| A 冷深 prompt | 0.86 ms | 95.89 s | 177,837 | **1854 tok/s** |
| B 暖追问（车道静默） | **8.7 ms** | 2.19 s | 177,876（cached 177,792） | 40 tok @ 18 tg |
| C 暖追问（3 条冷入风暴中） | **273 803 ms** | 548.68 s | 177,876 | 40 tok @ **0.145 tg** |
| 风暴排空（3 条冷入） | — | 549.2 s | 533,511 | 聚合 **971 tok/s** |
| D 暖追问（风暴后） | 7.9 ms | 2.20 s | 177,877 | 40 tok @ 18 tg |

**四条判读**

1. **§66.3 的 7.3 s 不是常数地板，而是"当时那一步的长度"**。静默车道上暖轮的地板是 **8 ms**
   （B、D 两次都是）。地板 = 步长，不是准入算法，也不是池子余量。
2. **暖轮在风暴里的两段损失同源**。C 的 548.68 s = 排队 273.8 s + 干活 274.9 s。干活那 40 个 token
   花 274.9 s ≈ **40 × 6.9 s**，与日志里 `chunk_tokens=[1023, 8192] decode_rows=1 step_ms=7132`
   完全同量级：解码行被并进了 prefill 大步，每 token 一步。排队那 273.8 s 则是
   `--prefill-slots 2` 被 3 条 178K 冷入占住的头阻塞（273.8 ≈ 两条冷 prompt 的 95+165 s）。
   **⇒ 缩步同时治这两段**；调 slots 只治前一段。
3. **冷 prefill 并发是净负**。A 单独跑 1854 tok/s（一条流已把 C2C 打到 ~148 GB/s）；同窗 4 条
   （3 冷 + C）合计 711,387 token / 549 s = **1296 tok/s**，比单流低 30 %。
   多流不带来 prefill 增益，只拉长"每个暖轮被迫等待的那扇窗"。这条直接给
   `--prefill-slots 1` 定价（待 S66.8 验证）。
4. **算式在机子上自证**：9215 token 的步搬 743-746 GB = **9 个 1024-micro-chunk × ~82 GB**，
   而本机专家全集 74.2 GiB ⇒ 每微块搬一遍全集；`model_gb_s` 稳定在 103-104 GB/s（S66.6 的算术）。
   但这 104 GB/s 是四卡合计（每卡 ~26 GB/s，约每卡链路 roof 的一半）⇒ 大步是**链路+计算混合绑定**，
   所以 f2048 的预期不是"步长减半"，而是 S66.6 修正后的 **−25 % ~ −45 %**。

**pass 序不可互换（测量纪律，新）**：同 boot 的 pass2 里，A 相冷 prefill 从 95.89 s 涨到
**164.84 s**（1.72×），B 相仍 7.93 ms。也就是说车道被用过之后冷 prefill 明显变慢——
跨臂配对只能比**各自 boot 的 pass1**。（pass2 的 C/D 当时尚未产出，不作数。）

### 66.8 · micro 2048 的配对结果：地板只降 17 %，且大步被证明是 41 % 链路 / 59 % 计算

臂与来源（都是各自 boot 的 **pass1**，`bin-hgate`、生产 argv、卡 0,1,3,4、端口 8097、生产停进程）：

| 配对量 | f1024 (`f4/f1024.p1`, boot 152528) | f2048 (`f4/f2048.p1`, boot 154918) | Δ |
|---|---|---|---|
| A 冷 178K prefill | 95.89 s（1854 tok/s） | 65.45 s（2717 tok/s） | **−31.7 %** |
| B 暖轮（静默道） | 8.74 ms | 7.81 ms | 噪声（都 ~8 ms） |
| **C 暖轮（3 条 178K 冷入风暴中）** | **273 803 ms** | **227 627 ms** | **−16.9 %** |
| 风暴排空（3 × 177.8K） | 549.2 s | 457.2 s | −16.8 % |
| C 墙钟（排队+干活） | 548.68 s | 456.65 s | −16.8 % |
| 大步（step_ms > 3000）均值 | 7281 ms（n=106） | 5799 ms（n=54） | −20.4 % |
| `micro-chunks capped` 触发 | 0 行 | **0 行** | f2048 真跑在 2048，没被 VRAM 封顶回去 |

**1. 大步不是链路绑定的——第一次拿到可复算的分段。** 设 `step = L + C`，L ∝ 1/micro：

```
7281 = L + C
5799 = L/2 + C      (micro 1024 -> 2048，每 token 权重字节减半)
=> L = 2964 ms (40.7 %)   C = 4317 ms (59.3 %)
```

⇒ **micro 的理论上限是 −41 %**（micro→∞ 时仍剩 ~4.3 s 的计算段，即 sm70 的专家乘积/反量化）。
旁证同向：§8.3 里 2 卡 micro 1024→4096（流量 ÷4）冷 prefill 只 −61.9 %，不是 −75 %。
这也修正了 §66.6 初稿把 104 GB/s 读成"C2C 打满"的过度归因：那是**四卡合计**，每卡 ~26 GB/s，
对每卡链路 roof（~50 GB/s）约一半。

**2. micro 2048 作为全局常量：判负。** 收益端 C 相地板 −16.9 %；代价端已有实测在案——
calib4 A1 的满窗 `sum_tg` 97.8 → 91.1（−7.4 %），且 step-buffer 翻倍会把
`long_micro_cap` 的余量吃掉（本臂 `capped=0` 只说明**在 178K 这一档没触顶**，
不等于 261K 满窗 + 并发深行时也不触顶；4 卡 micro 4096 就是死在 UM 溢出上的）。
收益小、代价实、还动精度链 ⇒ 不做全局换档。

**3. 真正的把手因此变成 chunk，不是 micro。** 分段等式里 C（59 %）与 L（41 %）**都与步内
token 数成正比**，只有它们随 chunk 线性缩小；micro 只动 L 的系数。所以
`--max-batch-tokens 8192 -> 4096` 应当一次砍掉**两段各一半**（地板预期 −40 % 上下），
且 bytes/token 不变（不付带宽）、step-buffer 不变（不付 VRAM）——代价只剩每步固定开销
（流水填充/排空、launch、路由）。在测：`eval/shape.sh`（s_prod / s_c4096 / s_c2048 / s_ps1，
16:01:13 起，各自 boot 的 pass1 互配）。

**4. 顺带钉死一条测量纪律**：pass 序不可互换。同 boot 的 f1024 pass2（`f4/f1024.p2`）里
A 相冷 prefill 从 95.89 s 涨到 **164.84 s**（1.72×），而 B/D 地板仍是 7.9/4.7 ms。
⇒ 跨臂只能比 pass1↔pass1，且每臂一个新 boot（`eval/shape.sh` 就是这么写的）。

### 66.9 · 请求级解剖：风暴里暖轮的两种坍塌是**不同机制**，且 S66.7/S66.8 的一处归因需更正

从三份 boot 的 `request done` 原文（字段：`prompt_tokens / cached_tokens / queue_ms / prefill_seconds / seconds`）：

| boot | 请求 | cached | queue | prefill | 总计 | 判读 |
|---|---|---|---|---|---|---|
| f1024 (152528) | A 冷 | 0 | 0.86 ms | 94.41 s | 95.83 s | 1884 tok/s |
| | B 暖 | **177 792** | 8.74 ms | 0.98 s | 2.13 s | 40 tok @ 35 tg |
| | 风暴 1/2/3 | 0 | 0.69 ms / 4.42 s / **135.1 s** | 135.1 / 269.8 / 281.8 s | — | 1316 / 659 / 631 tok/s |
| | **C 暖（pass1）** | **0** | **273.80 s** | **273.04 s** | 274.83 s | **前缀被逐出→冷重算** |
| | D 暖 | 177 792 | 7.91 ms | 0.99 s | 2.13 s | 风暴后又能命中 |
| | **C 暖（pass2）** | **177 792** | **359.00 s** | **11.73 s** | 150.35 s | 命中了，但 **40 tok 花 138.6 s = 0.29 tg → rider 饥饿** |
| s_prod (160133) | A 冷 | 0 | 0.92 ms | 94.31 s | 95.73 s | 1886 tok/s |
| | B / D 暖 | 177 792 | 7.68 / 5.54 ms | 0.98 / 1.01 s | 2.14 / 2.15 s | 34.5 tg |
| | **C 暖** | **0** | 273.41 s | 309.57 s | 311.32 s | 又是逐出→重算 |

**更正 S66.7 第 2 条**：那里写"C 的 548.68 s = 排队 273.8 + 干活 274.9，而 274.9 ≈ 40 × 6.9 s
⇒ 解码行被并进 prefill 大步"。原文显示 `prefill_seconds=273.04`——那 274.9 s 几乎全是
**冷 prefill**，解码只占 1.8 s。**rider 饥饿不是 pass1-C 的成因**。

**但 rider 饥饿本身成立**，证据在 pass2 的同一行：那次前缀**保住了**（cached 177 792，
prefill 仅 11.73 s），于是 40 个 token 的净解码时间 138.6 s 暴露出来 = **0.29 tok/s**，
而同 boot 静默时段的解码是 34.5 tg（118×）。这与日志里 `chunk_tokens=[1023, 8192]
decode_rows=1 step_ms=7132` 的合并大步自洽：暖行每 ~3.5 s 才轮到一步（大步之间夹着轻步）。

**于是风暴期暖轮的代价分解成三项，各自独立可调**：

1. **排队** `queue_ms` 135-359 s —— 准入只在步边界决策 ⇒ 随步长线性（f2048 实测 −16.9 %）。
2. **前缀逐出** `cached_tokens 177 792 → 0` —— 一条本该 1 s 的暖轮变成 273-310 s 的冷算。
   **三次 boot 里两次发生**（f1024 pass1、s_prod），一次躲过（f1024 pass2）。
   这是**替换/驻留**问题，不是调度问题：KV 的 VRAM 段只装得下 ~1.4 条 178K 会话
   （`kv_pool_tokens=1 431 040`，其中 host tier 1 179 648），三条冷深入进来必然洗掉别人的前缀。
3. **rider 饥饿** 34.5 tg → 0.29 tg —— 暖行与 prefill 大步同窗，每步只推进一次采样。

**并发对第 2 项是乘算的**：单条冷入 1886 tok/s；四条同窗时 1316 / 659 / 631 tok/s
（聚合 971），也就是说并发不仅更慢、还把逐出窗口的**持续时间**拉长，两者互相放大。
⇒ 优先级重排（覆盖 S66.8 的排序）：**`--prefill-slots 1` 与深前缀驻留保护**排在
"缩步长"之前；缩步长仍是必要的第二层，但它治的是第 1、3 项，治不了第 2 项。

**待测（`eval/shape.sh` 在跑）**：`s_c4096` / `s_c2048`（chunk↓ ⇒ 第 1、3 项，不付 VRAM）、
`s_ps1`（`--prefill-slots 1` ⇒ 第 2 项的持续时间 + 聚合 prefill 速率）。
判据除 `queue_ms` 外，新增一条**硬判据：C 相的 `cached_tokens` 是否仍是 177 792**——
逐出被挡住，才算真的赢。

### 66.10 · 两条死臂证明 `--max-batch-tokens` 管不到深步；深步预算是 `--long-batch-tokens`

形状扫描（`eval/shape.sh`，各自 boot 的 pass1，`shape/s_*.p1`）：

| 臂 | argv 核实 | A 冷 178K | B 暖(静默) | C 暖(风暴) | 风暴排空 | 大步均值 |
|---|---|---|---|---|---|---|
| s_prod | 生产原样 | 95.78 s | 7.68 ms | queue **273.41 s** | 585.3 s | 6799 ms (8193-12288, n=20) |
| s_c4096 | `--max-batch-tokens 4096` | **95.90 s** | 7.88 ms | queue **283.70 s** | 501.0 s | 6812 ms (n=20) |
| s_c2048 | `--max-batch-tokens 2048` | **96.00 s** | 7.38 ms | （臂被终止，见下） | — | 6677 ms (n=21) |

三条几乎完全相同 ⇒ **`--max-batch-tokens` 对深 prompt 的步毫无作用**（连 `chunk_tokens` 列表都仍是
`[1024, 8192]`）。原因在代码里，是硬事实：

```rust
// src/engine/lm.rs:9964-9965
} else if big {
    long_batch.max(self.max_batch_tokens)      // 深 prompt 的步预算取 long_batch
} else {
    self.max_batch_tokens
}
```

生产 `--long-batch-tokens 16384`，于是每步取到 8192（被 checkpoint 网格 `save_cut` / `even_take`
对齐），`--max-batch-tokens` 只在短 prompt 分支生效。**我之前把 `--max-batch-tokens` 当成深步的
chunk 把手，是错的**；c4096/c2048 两臂因此作废（这也是我终止扫描的原因，继续跑 ps1 已无意义——
不，ps1 测的是并发维度，与 chunk 无关，所以它作为独立变量保留在 F5 里）。

**用两臂数据重算每微块的链路代价**（`f4/f1024.p1` 与 `f4/f2048.p1` 的 8193-12288 档 p50）：

```
8 微块 × c_l + 9215 × c_c = 7089.5      (micro 1024)
4 微块 × c_l + 9215 × c_c = 6184.4      (micro 2048)
⇒ c_l = 226.3 ms/微块（链路项合计 1810 ms，26 %）
⇒ c_c = 0.5728 ms/token（计算项合计 5279 ms，74 %）
```

⇒ **深步是 74 % 算力绑定**（sm70 专家乘积 + 随 past 增长的注意力），micro 的全部理论空间只有
−26 %（实测 −12.8 %，f2048 已取走一半）。要动地板只能动**步内 token 数**，而那个旋钮是
`--long-batch-tokens`：

| 预测（`--long-batch-tokens`） | 步内 token | 微块 | 预期 step_ms | 预期 Δ |
|---|---|---|---|---|
| 16384（现值，实际取 8192） | 9215 | 8 | 7089 | — |
| **4096** | ≈5119 | 4 | ≈3837 | **−46 %** |
| **2048** | ≈3071 | 2 | ≈2214 | **−69 %** |

在测：`eval/f5.sh`（g4096 → g2048 → ps1，16:33:51 起，每臂新 boot 只取 pass1）。
判据三件：C.queue_ms 对 273.4 s、风暴排空对 585.3 s、以及**冷 prefill 吞吐不能被吃掉**
（A 相对 95.9 s；若 A 明显变慢，说明每步固定开销或专家反复 stage 的代价压过了收益）。

### 66.11 · F5 更正 66.10 的旋钮模型：深步预算跟着 **lend 与 decode 行**走，缩步只买地板、不买排队

**代码事实（`src/engine/lm.rs`，bin-hgate 同源树）**——66.10 把 `big` 读成"深 prompt"，读窄了：

```rust
// 9917: big = lend 步（借了专家 VRAM），且不是短借
let big = self.lent && !self.lent_short;
// 9924-9928: 纯 prefill 步（无 decode 行）用 --long-alone-tokens；带 decode 行的步用 --long-batch-tokens
let long_batch = if decoding.is_empty() {
    self.long.alone_tokens.max(self.long.batch_tokens)
} else {
    self.long.batch_tokens
};
// 10005-10012: 每行块上限 chunk = big ? long_batch : prefill_chunk
```

`--long-alone-tokens` 缺省 262144，被 8192 网格（prefix-cache-interval）对齐 ⇒ 纯 prefill 步一直是
`[1024, 8192]`。所以 **g4096 不是死臂，而是半活**：

| 量（run1 `f5/g4096.*` vs `shape/s_prod.*`，各自 boot pass1） | s_prod | g4096 | Δ |
|---|---|---|---|
| 风暴混合步 | `[1023, 8192]` **6807 ms** (n=20) | `[1023, 4096]` **4573 ms** (n=64) | **−33 %** ✓ 生效 |
| 早期纯 prefill 步 | `[1024, 8192]` 4611 ms | `[1024, 8192]` 4621 ms | 不动（alone 未设） |
| A 冷 178K | 95.78 s | 95.87 s | 0 |
| 混合段 prefill 吞吐 | 1355 tok/s | 1138 tok/s | **−16 %** |
| C.queue_ms（风暴内暖回合） | 273.4 s | **325.5 s** | **+19 %** |
| 风暴排空 | 585.3 s | 637.3 s | +8.9 % |
| 排队>30 s 且前缀被逐 | 1/7 | **2/7** | 恶化 |
| C 的 `cached_tokens` | 0（已被逐） | 0（已被逐） | 判据全臂未过 |

**机制结论（这一条推翻"缩步长能救等待回合"的假设）**：等待回合的 queue_ms 是**积压受限**
（预算闸在冷行退场前不放行），不是**地板受限**（一步多长）。把身后那一步从 6.8 s 缩到 4.6 s，
等待者并没有更早被准入——反而因为每步的 lead 从 8192 掉到 4096（rider 的 1023 不变，
staged-expert 一遍摊到更少 token），整个风暴多跑 52 s，排队跟着变长。
**步长刀口对 rider 采样率有效**（0.14→0.22 tg，S66.9 的 (c) 项），**对等待准入无效**（(a) 项）。

run2 的教训（`f5/summary-run2.txt`，中止）：默认 `F5_ARMS` 忘带 ⇒ 重跑 g4096 死臂一次；
ps1 臂 boot 后夹具被误杀，ghost prefill 行留在 boot 里 ⇒ 该 boot 作废、按"每臂新 boot"纪律重来。
run3（17:00:33 起）：`ps1 → m4096 → m2048`，m 臂 = `--long-batch-tokens 4096|2048` + `--max-batch-tokens`
同值（把短行步也压小，验证预算-骑手耦合）。判据不变：C.queue 对 273.4、排空对 585.3、
**C 的 cached_tokens 存活**为硬判据。

**ps1 判负（run3 pass1，`f5/ps1.p1` + `f5/ps1.log`）**：

| 量 | s_prod | ps1 | Δ |
|---|---|---|---|
| A 冷 178K | 95.78 s | 95.60 s | 0 |
| C.queue_ms | 273.4 s | **436.9 s** | **+60 %** |
| 风暴排空 | 585.3 s | 609.3 s | +4 % |
| 排队>30 s 且前缀被逐 | 1/7 | **3/7** | 恶化 |
| 冷行 rider tg | 0.2-0.3 | 0.1-0.2 | 恶化 |

机制：单槽把 3 条冷行串行化，每条冷行变成 solo `[8192]` 步（6499 ms，1262 tok/s，比共享步的
1354 tok/s 还慢 7 %），而**等待中的暖回合必须排在全部冷行之后**——S66.9 猜的
"槽数 ↓ ⇒ 驱逐窗 ↓ ⇒ C 得救"方向反了：准入闸等的不是驱逐窗，是槽。前缀被逐反而更多（3/7），
因为 C 在门外等的 437 s 里，冷行的 lend 一直在挤 VRAM。

⇒ **层 0 风暴整形三票（步长 g 系 / 槽数 ps1）在冷风暴负载下全部判负**。生产现形状
（slots 2 + 8192 网格）就是这族旋钮的局部最优；C 的病根确认只能在层 2（lend→轮转窗）找。

**run3 全表（`f5/summary.txt`，每臂新 boot pass1）**：

| 臂 | A 冷 | C.queue_ms | 排空 | 8193-12288 步 | C 前缀 | 判定 |
|---|---|---|---|---|---|---|
| s_prod | 95.78 s | **273.4 s** | 585.3 s | 6799 ms | 0 %（逐出） | 锚点 |
| g4096 | 95.87 s | 325.5 s | 637.3 s | 6807 ms | 0 % | 判负 |
| ps1 | 95.60 s | **436.9 s** | 609.3 s | —（混合步全 <3 s） | 0 % | **判负最狠** |
| m4096（long+max=4096） | 95.73 s | 308.5 s | 639.0 s | **6908 ms** | 0 % | 判负 |
| m2048（long+max=2048） | 95.97 s | 316.4 s | 666.6 s | **7083 ms (n=40)** | 0 % | 判负 |

**第三次更正，这次是被数据更正**：m2048 把 `--long-batch-tokens` 和 `--max-batch-tokens` 同时压到
2048，深步仍是 `[1024, 8192]` p50 7083 ms (n=40, decode_rows=0)——但这些步**根本不是 lend 混合步**，
是纯 prefill 步：`lm.rs:9924` 的 `long_batch = if decoding.is_empty() { alone_tokens.max(batch) }
else { batch }` 把无 decode 行的步交给 **`--long-alone-tokens`（缺省 262144，生产从未设）**，
再被 checkpoint 网格（`--prefix-cache-interval 8192`）对齐成 8192。g/m 两族臂全部只动了
`batch` 半边——混合步确实应声缩了（g4096 的 `[1023, 4096]` n=64、m2048 的 `[2047]`/`[1019, 4]`），
而风暴的**主体（冷行独占期）一步没缩**。于是"判负"要拆开读：

- 混合步缩 33 % ⇒ 对 C.queue **无益反而有害**（g4096 +19 %、m2048 +16 %）：等待窗本来就在门外，
  缩混合步只是让门内的冷行多付 per-pass 固定价（1355→1138 tok/s）。**地板≠积压，再证。**
- 纯 prefill 步（A 相、风暴 90 % 墙钟）的把手 = `--long-alone-tokens`，**从未被测**。

⇒ 追加 run4（arm `a4096 = --long-alone-tokens 4096`、`am4096 = alone+batch+max 4096`）：
a4096 直接砍风暴主体；am4096 看两半同缩是否恢复共享红利。判据不变（C.queue 273.4 / 排空
585.3 / **C 前缀存活**硬判据 / A 冷吞吐 1855 tok/s 为代价上限）。

⇒ 轮转窗成形的唯一入口仍是层 2，而它的否决分布
（`forming_note` 的 prefilling/lend/cache/geometry/shape 五类）在 bin-hgate 的 bill 里缺
`single_seq_steps`/`subgroup_steps` 两个关键字段——`7b663f7` 才有。**下一步＝bin-instr.new
（tier HEAD 99b000f9，含 7b663f7+49fb6c0）在生产形状跑同一夹具读完整 bill**：
`veto_shape≈30/s + formed=0 + max_decoding=1` 的形态若是 single_seq_steps 主导，说明轮转窗从未
有机会成形（窗里只有一条流，病在准入不是规则）；若是 subgroup_steps 主导，才是配置/规则可修。

## §66.12 · run4/run5：三个 max 的闭合 + 完整 formation bill——轮转规则从未拒绝，是窗里没有第二行

**run4（a4096，17:48-18:00）**：`--long-alone-tokens 4096` 单独降——C.queue **273.35 s**，与
s_prod 273.41 差 **0.02 %**，A 95.91 s：纯 prefill 预算是 `max(alone, batch, max_batch)` 三参数
的 max（`9924` 先 `alone.max(batch)`，`9965` 再 `.max(max_batch_tokens)`），a4096 被 batch=16384
顶回、m2048 被 alone=262144 顶回。**F5 六臂每一臂都只压住了三分之一**——这是本族旋钮的闭合证明，
顺带得到第三个 replay 锚（a4096≈plain≈s_prod，C.queue ±0.02 %，boot 间墙钟漂移 ±6 %，与姊妹
"box drifts 5-10 %"口径吻合）。补测 arm `t4096/t2048`（三旗同降，`eval/f6.sh`，18:21 起）见下。

**run5（plain on bin-instr，18:04-18:18）**——行为与 bin-hgate 生产形状 replay 级等价
（A 95.79 / C.queue 273.32 / 排空 586.0 vs 锚点 ±0.1 %），W1-lite 仪表二进制对数值路径无扰动。
完整 formation bill（整个 boot）：

```
formed_steps=1   single_seq_steps=163   subgroup_steps=0   max_decoding_seen=2
风暴段样例：veto_prefilling=1/秒（冷行在读）  ·  风暴尾段：veto_shape=21-35/秒, 全部 single,
           subgroup=0, formed=0
```

⇒ **轮转规则一次都没有拒绝过组窗**——它拒绝的 163 秒里，窗里**永远只有一条** decode 行
（`max_decoding=1`）。" lend 使 `can` 恒假 ⇒ 轮转起不来" 的旧叙事在 bill 里对应的是
`veto_lend=0`——**从未发生**。真实链条是：

1. 冷行以 8192-token 大步占住 `prefilling`（`can` 要求 `prefilling.is_empty()`）；
2. 其余深行 prefill 完后**不进 decoding 集合**，而是以 ride 微块搭车（日志里
   `[982, 42]` / `[1019, 4]` 这类步：lead 大步 + 若干行 × ~11 tok 的采样搭子）；
3. rider 每步（6.8 s）恰好采样一次 ⇒ **0.147 tok/s**——与 S66.9 观测的 0.1-0.3 tg 精确一致。
   "没批"的数学就是这个：**不是窗慢，是行不在窗里**。

**准入 bill（49fb6c0 新账本）**：C 的 273.3 s 全部是 `last_wait="pop", place_ms=0,
hydrated=false`——等待发生在 **pop 之前的准入闸**（预算/槽位），既不是 HydrateGate、也不是
place-后再排队。1.01 s 复活定时器是 hydrate 路径的问题，与冷风暴排队**无关**（两条票解绑）。

⇒ **层 2 的形态由"解禁 lend 门"改写为"深行毕业机制"**：补丁要让 prefill 完的深行离开 ride 通道、
进 `decoding` 并在冷行仍在读时也能组窗（轮转窗与 prefill 步交错，例如奇偶步交替：读块步 /
纯 decode 组步）。理论上限：rider 0.147 → 交错后 ≥1/2 快节拍 ≈ 15 tg，聚合乘算恢复。
验收判据沿用 deepprobe 分带：**`others≥2` 档 tg 中位 ≥15**。

**run6（t4096，三旗同降 4096，18:21-18:36）＝本族盖棺**：步首次真缩（`chunk_tokens` 最大 4096，
8193-12288 档清零）——

| 量 | s_prod | t4096 | Δ |
|---|---|---|---|
| A 冷 178K | 95.78 s | **116.58 s** | **−17.7 % 吞吐**（per-pass 专家 stage 反复付费，§66.10 分解的 c_l 项 ×步数） |
| C.queue_ms | 273.4 s | **350.0 s** | **+28 %** |
| 排空 | 585.3 s | **705.5 s** | +20 % |
| rider tg | 0.147 | 0.3-0.4 | +105 %（**唯一收益**：窗缩了采样就快） |
| C 前缀 | 0 %（逐出） | 0 %（逐出） | 硬判据照旧全灭 |

**判决逻辑（Amdahl 视角）**：缩步把 rider 的等待时间换成 prefill 的总功——rider tg ×2.2 但要多等
28 % 才开始、风暴多跑 20 %，40-token 回合的净 wall 全面变差。**rider 病不能用步长治**：它的分母
是步（6.8 s→3.3 s），分子永远是 1 个 token/步；步长能买的速度线性输给步数要付的 stage 税。
**t2048（18:36-18:56）＝斜率确认，曲线超线性**：

| 量 | s_prod | t4096 | t2048 |
|---|---|---|---|
| A 冷 178K | 95.78 s | 116.58 s | **162.98 s（−41 % 吞吐）** |
| C.queue_ms | 273.4 s | 350.0 s | **463.4 s（+70 %）** |
| 排空 | 585.3 s | 705.5 s | **947.8 s（+62 %）** |
| rider tg | 0.147 | 0.3-0.4 | 0.4-0.5 |
| 步 >4096 tok | 有 | 清零 | 清零 |

步每减半，rider tg 只拿到线性的一份（1/step），风暴总墙钟付超线性的一份（每 token 的 stage 税
×步数，且 deep-attention 项不随 chunk 缩）——**rider 的病根不在步长，在"不在窗里"**。
两臂 formation bill 同为 `subgroup=0 / max_decoding=1`：缩步没有改变"窗里只有一条流"这件事本身。

**§66 系列的配置层结论（终态）**：冷风暴形状 = `bin-hgate 生产 argv 原样`——
`--prefill-slots 2 --long-batch-tokens 16384 --max-batch-tokens 8192`（alone 缺省）+ 
`--long-pipeline-micro 2048` 是唯一在案正收益票（−12.8 % 混合步、C 排队 −17 %，S66.8），
其余 g/m/a/t/ps 五族 9 臂全部判负或死臂。后续聚合提升只剩两条路：**层 2 深行毕业**（代码），
与 **⑥同刻去重/SpecPrefill**（砍冷算总量本身）。

### 66.13 · 步长的账本被拆成"固定项 + 斜率"：固定项不属于 prefill 本体，且整族 prefill 只吃到 11-12% 带宽屋顶

f5/f6 九臂日志里共 345 条带 `chunk_tokens` 的 prompt 步（`INFO step timing`，
`LEGION_DEBUG_STEP_TIMING`，读计数器不改判据）。按每步 token 总数分桶取中位：

| 每步 tokens | n | step_ms | 有效 tok/s | model GB/步 | link GB/s | roofline % |
|---|---|---|---|---|---|---|
| ~1023 | 116 | 2101 | 487 | 5.1 | 27.0 | 0.3 |
| ~2688 | 19 | 3134 | 858 | 248 | 55.8 | 8.9 |
| ~4178 | 4 | 4134 | 1011 | 360 | 63.7 | 10.0 |
| ~6784 | 15 | 5818 | 1166 | 582 | 70.3 | 10.9 |
| ~9216 | 191 | 7041 | 1309 | 741 | 73.6 | 11.6 |

最小二乘：**`step_ms = 1480 + 0.5666 × tokens`**，即边际速率 **1765 tok/s**。A 臂单流冷
prefill = 177835 tok / 95.78 s = **1856 tok/s**，与边际项在 5% 内重合。
⇒ **斜率才是 prefill 本体，1.48 s 固定项来自"同一步还带了别的东西"的步**（solo 路径几乎看不见它）。
这条直接改写了 §66.12 的收尾判据：t 家族之所以超线性变差，不是因为"步缩了每 token 要付 stage 税"，
而是因为**它把固定项从每 7 s 一次改成每 2-3 s 一次**，而 rider 的分子永远是 1 token/步。

带宽侧同期核实：每步字节 ∝ tokens（80-92 MB/token），`link_gb_s` 60-74，`roofline_pct` 8.9-11.6
⇒ 深窗 prefill 远在屋顶之下（约 1/8）。**任何"少搬字节"的票（tier-TQ、EXCHANGE_ROTATE、
ADAPT_FETCH 族）对 PP 都不成立**，它们的战场只在 decode 窗（§66.5 的 26% host-wait 那侧）。

stage busy 直测（g1 臂风暴中 75 s 窗，`legion_engine_stage_busy_seconds` 差分）：

```
phase="prefill",stage="0"  58.91 s (78.5% wall)
phase="prefill",stage="1"  50.97 s (67.9% wall)
phase="prefill",stage="2"  45.24 s (60.3% wall)
phase="prefill",stage="3"  48.70 s (64.9% wall)
busy 合计 203.8 s / 75.0 s wall ⇒ 平均并发忙碌 stage = 2.72 / 4
```

同一窗内 `phase="decode"` 的增量 = 0 ⇒ 风暴期解码行**没有属于自己的窗**，与 formation bill 的
`subgroup_steps=0 / max_decoding=1` 互证（两条独立量尺）。步日志里也看见形状本身：风暴里典型
步是 `chunk_tokens=[1024, 8192]`——`big` 行走 `--long-batch-tokens 16384` 受 `--max-batch-tokens 8192`
截顶，另一行按 `--long-pipeline-micro 1024` 走，两行共享同一次 7 s 的步。

于是"聚合为什么上不去"被拆成三个可乘的损失，且互相独立：

1. **32% 的 stage 空泡**（2.72/4）——`--long-dataflow-async` 正是这一票（tail6 A/B 已排队）。
2. **88% 的带宽屋顶闲置**——sm70 算力/反量化税，层 3（fragment-order 重排 + fp16-MMA tile kernel）才有肉。
3. **rider 无窗**——层 2，本节的 itl 探针（§67）与 `--verify-kept-graphs`（§68）都在打这条。

配置含义（待 §67/§68 证实）：既然固定项在混合步，**加大 chunk 摊薄固定项**是 f5/f6 从未试过的方向
（`--max-batch-tokens 16384`：9216 tok/步 1309 tok/s → 预计 ~1516 tok/s，+16%）；而 `--itl-target`
是它的对偶——只在"带解码行"的步上收预算，solo 冷 prefill 一步不动。两者的差别恰好是 t 家族与
本族的差别。


## §67 · 固定项换主人：它属于每一个带 prompt 的步，与骑乘行无关；f7 两臂（groups=1、itl）判负（2026-12-05 20:0x CST，4 卡）

**样本放大到 496 条**（f5/f6/f7 全部日志里带 `chunk_tokens` 的 `INFO step timing`；§66.13 用的
345 条是它的子集），并把"这一步有没有带解码行"当成对照变量：

| 每步 tokens | n | step_ms 中位 | model GB/步 | GB/s | link GB/s | 带解码行的占比 |
|---|---|---|---|---|---|---|
| 1-600 | 27 | 1253 | 5 | 4 | 0 | 0.52 |
| 601-1400 | 103 | 2103 | 5 | 2 | 27 | 0.79 |
| 1401-3200 | 24 | 2870 | 187 | 65 | 53 | 0.50 |
| 3201-5200 | 8 | 3977 | 337 | 85 | 60 | 0.38 |
| 5201-7200 | 22 | 5813 | 582 | 100 | 70 | 0.41 |
| 7201-8700 | 16 | 6615 | 679 | 103 | 71 | 0.81 |
| 8701-9600 | 296 | 7054 | 741 | 105 | 73 | 0.32 |

**同尺寸对照（这是本节的全部论点）**：9216 tok/步，纯 prompt 步 n=200 → 7002 ms；带解码行
n=96 → 7136 ms ⇒ **骑乘的加价是 134 ms，不是 1.4 s**。分总体回归也一致：
`rows==0: 2177 + 0.340×tok`、`rows>0: 1427 + 0.593×tok`；把两者混在一起回归得到
`1109 + 0.577×tok + 527×rows`，而这个 rows 项按行数分层以后就散了
（1/2/3/4/5/6/7/8 行的截距 = 1303/1109/784/3071/1878/1530/1387/1547，无单调）——
它是 tok 的共线影子，不是因果。

⇒ **§66.13 的"固定项属于带解码行的步，solo 路径几乎看不见它"作废。** 地板是每个 prompt 步都付的
墙钟常数；当时看错，是因为纯步样本几乎全落在"尾块"那一类（token 少，但 deep-attention 项不随
chunk 缩），于是把地板错记给了 rows。这条更正不改 §66 系列的配置结论（t 家族仍然判负），
但把修复的靶子从"别让解码行骑进来"挪回"让每个 prompt 步更值"。

字节侧顺带钉死：**bytes/token 恒定 77-91 MB**（唯一例外是 [980, 44] 这类尾块），变的只有速率
（2→157 GB/s）⇒ **地板不是搬字节的钱**，§66.13 关于"少搬字节的票对 PP 无效"的那半仍然成立。

**f7 两臂判决（bin-instr.new 99b000f9，同 boot 的 stormturn + aggarm）**

| 臂 | A 冷 178K | C.queue | 排空 | 暖 C1 / C2 / C4 |
|---|---|---|---|---|
| 生产 replay ×3 | 95.78 | 273.3-273.4 | 549-586 | 33.7 / 62 / 110-114 |
| g1（groups=1） | 96.02 | 273.44 | 549.1 | 33.35 / **61.35 / 77.94（−30%）** |
| g1i300（+itl 300） | 95.23 | **307.2** | **651.1** | 33.65 / **35.24** / **69.60** |
| g1i100（+itl 100） | 95.34 | **308.1** | **652.0** | 33.66 / **60.48** / **77.79** |

- **g1**：A 与 C.queue 一动不动（地板与 groups 无关），只把暖聚合砍掉 30% ⇒ `groups>1` 就是暖档
  乘算的来源，单独判负。
- **g1i300**：引擎自己的 `step budget` 自述把机制写在脸上——`steps_with_prompts=30
  over_itl_target=30 mean_prompt_tokens=66`：**只要步里有一条解码行，itl 就把这一步的 prompt
  预算压到一个 KV block（64-66 tok）**。后果实测：C2 的一条流 0.82 tok/s、C4 的 ttft 64-66 s、
  74K prompt 要 30 步。A 臂不动（它没有解码行同窗），风暴反而 +12% 排队、+11% 排空。
  ⇒ **itl 在地板还在的时候是纯自伤：它买"每步更快"，而我们缺"每步更值"。**
- 由此 `itl-piped` 补丁（分支已写好：让 itl 与 `--pipeline-groups>1` 共存、轮不进拟合）
  **在地板被消掉之前没有价值**，记账不并入生产。

- **g1i100**（同 itl 族再收一档）：A 95.34 与暖 C1 33.66 都不动，C.queue 308.1 / 排空 652.0 与 300 档
  完全同值（斜率确认：itl 的代价与它把 prompt 预算压到多低**无关**，只要压了就要付），暖 C2 60.48 /
  C4 77.79 比 300 档少亏一半，但仍低于生产 62 / 110-114。⇒ `itl-piped` 分支（让 itl 不与 pipelined
  轮互斥）**不并入**：它修的是一个在地板上不存在收益的旋钮。
**g1 唯一的正资产——层 2 的靶子被量化了**：g1 的 bill 里 `decode steps rows{1:28 2:20 4:18}`、
`streams decoding at once mean=2.12`（生产 1.00）、deep turns 出现 tg 0.9（生产 0.147，×6）。
即 groups=1 确实让解码行在风暴里进得了窗（`can = prefilling.is_empty() && !lent` 的形状后果），
但暖档要为此付 30%。层 2 要的是**两者都要**：groups=4 的暖乘算 + 深窗风暴内也能成窗，不是二选一。

**下一步的量尺（零代码，已进 f8 的 `hostprof` 臂）**：生产形状 + `--stage-graph-stats` +
`RUST_LOG=info,legion::engine::lm::host_time=debug,legion::model::core::exec::step_front=debug`。
引擎自带三张账单，能把地板落到名字上（读尺 `tools/ac922/stepphase.py`）：

- `host time per step`（5 s 窗，µs/步）：Loop / Plan / Pack / **Exec** / Sample / **Device** / Finish；
- `step front us`（每步）：held / before_verify / deferred / shapes / prepare / fill / begin_pass / ahead / launch；
- `stage graphs`（10 s 窗）：runs、captures、capture_ms、build_ms、build_ahead_ms、kept_graphs_built、captures_lost。

判据：**地板 ≈ `build_ms + capture_ms`** ⇒ 是图 churn，`nostage` / `vk16` / `grid16k` 三臂各对应
一条消法；**地板落在 `Exec` 且 laps 全空** ⇒ 在设备侧（launch 序列或 kernel），属层 3；
**地板落在 `Device`/`Finish`** ⇒ 是步后的专家缓存收尾（`after_pass`/swap planning）没与 GPU 重叠。

## §68 · 否决项普查：`lend` 在生产形状里没有事件可解释；墙钟才是饼，而墙钟的旋钮早就在树里（源码+日志审计，2026-12-05 20:3x CST，零 GPU）

**先更正 §67 留下的归因。** 上一轮把 rider 的成因写成"`lend` 把 `can` 钉死"。读尺本身
（`engine/lm/pipe.rs` `formation_note`）把计数分得很清：

```
if !formed {                       // formed == `can`
    if !no_prompt      -> b.prefilling        // 有 prompt 在读
    else if !no_lend   -> b.worker_lent       // Worker::lent
    else match veto { Some(CacheLent) -> cache, Some(_) -> geometry, None -> shape }
} else if !groupable -> b.shape               // can 为真，但行凑不出 >=2 组
```

`can = prefilling.is_empty() && !self.lent && exec.can_pipe()`（`engine/lm/pipe.rs:251`），
`can_pipe` 的第四项才是 `!experts().is_lent()`（`model/core/exec/pipe.rs:178`，`PipeVeto::CacheLent`
计数进 `veto_cache`）。于是生产 boot（`legion-4-20261205-151723`，真实 agent 流量，n=34）那三条账单
读出来的不是"借走"，而是别的东西：

```
veto_prefilling=0 veto_lend=0 veto_cache=0 veto_geometry=0 veto_shape=29 formed=0 starved=29
veto_prefilling=0 veto_lend=0 veto_cache=0 veto_geometry=0 veto_shape=11 formed=0 starved=11
veto_prefilling=0 veto_lend=0 veto_cache=0 veto_geometry=0 veto_shape=29 formed=0 starved=29
```

**`can` 在这三个窗里是真的**（没有 prompt、没有 lend），不成的原因是 `veto_shape`：同刻只有一条序列
在解码，`groups_of(1, 4, 1) < 2`。跨臂普查（`f5/a4096.log`、`m2048.log`、`t4096.log`、`g1i100.log`
的 formation 行按字段求和）里 `veto_lend` 与 `veto_cache` **处处为 0**，非零的只有 `veto_prefilling`
（风暴相）与 `veto_shape`（暖相）。⇒ **`--prefill-staging false` 这一臂开的是从来没有关上的那扇门**：
它在风暴里不改 `prefilling`，在暖档不改 `shape`。它剩下的价值只有两个：读"借出时骑乘轮的字节"
（§26.2 的 42 GB 对 5 GB 是否真发生在我们的形状上），和读 lend 期的图 churn
（`LENT_MIXED_KEPT=1`，`model/core/exec.rs:491`）。所以它从首臂降到末臂，作探针，不作希望。

**成窗条件是设计而不是缺陷**，模块自述写得很直白（`engine/lm/pipe.rs:13-15`）：

> Groups form only while nothing else runs: no prompt being read, the expert cache not lent …
> A prompt to read, or fewer or unequal groups as sequences finish, drain them.

**于是聚合的自变量只剩墙钟。** 两份口径互补：

- 生产 boot：`gradbill.py` 读 `engine wall used 149 s prefill + 3 s decode = 151 s against 149 s
  elapsed`（比值 ~1.0 ⇒ 几乎没有重叠），两条 133K 冷入各 70.6/73.1 s ⇒ 冷 PP ≈ **1.83-1.89K tok/s**，
  `decode share 1.8 %`。
- 风暴臂（`g1`/`g1i100`）：`1314 s prefill + 771 s decode = 2084 s against 943 s`（比值 2.2 ⇒ 混步双计），
  这正是 §63.2 的形状——骑乘行与 prompt 同进一个步，每步只采样一次，rider 的 tg = 1000/step_ms。

**墙钟的旋钮早就在树里**：`LEGION_DECODE_INTERLEAVE`（AC922 #459.35，`engine/lm.rs:7951-7959`）在每一个
带 prompt 的步之后追加 `extra` 个纯解码步，调用是 `self.step(&mut decoding, &mut Vec::new())`——
参数是**整个 `decoding` 集合**，不是快道那一条：

```rust
let extra = decode_interleave();
if extra > 0 && !prefilling.is_empty() && !decoding.is_empty() {
    for _ in 0..extra { self.step(&mut decoding, &mut Vec::new())?; }
}
```

解析账（本轮实测的两个常数：纯解码窗 rows=1 = 28.8 ms、rows=4 = 48.5 ms ⇒ 单/双行轮 r ≈ 30 ms；
风暴内 prompt 步 S ≈ 7.0 s）：骑乘行的 tg = `(1+IL)/(S+IL*r)`，即

| IL | rider tg | 对现值（0.14） | PP 墙钟代价 |
|---|---|---|---|
| 0（现产） | 0.14 | 1× | — |
| 16 | 2.27 | ×16 | +6.9 % |
| 48 | 5.00 | ×35 | +20.6 % |
| ∞ | 33（纯解码地板） | ×233 | 全部 |

这与 §43.5 的兑换率自洽：那条账说的是"暖路上每个穿插轮 8.6 ms 给 4 行各 1 token、同时间预填充能出
9.2 token"，**买的是公平性不是吞吐**；但 §63.3 的判负夹具是 dev 2 卡、`depth-stop 0`，四条 66-71K
深窗同刻冷入 ⇒ 风暴的绝大部分时间里 `decoding` 是空的（全都还在读 prompt），旋钮**根本没触发**
（它的条件要求 prefilling 与 decoding 同时非空）。也就是说：那格 C2/C4 数字没动是"旋钮不点火"的
证据，不是"点火无效"的证据。

**边界（诚实记账）**：

1. IL 只乘**已经进窗**的行。到站的冷深窗仍要排完自己的 prompt 才有行可乘 ⇒ 它是"已入会话的速率/公平"
   票，不是"毕业"票。毕业要 (a) 冷 PP 速率（`big16k` 那一臂，预测 1309→1522 tok/s）与 (b) 准入整形
   （`--prefill-slots`、`--resident-window-starve`）两条一起动。
2. **非 bitwise**（源码自己写明：`Non-bitwise: the rows share fewer step sums per round … greedy output
   can differ at near-ties`，同 §"改 --prefill-chunk" 一类）⇒ 任何赢家先过三门禁（det3 + quant_quality +
   divprobe + NIAH + acc-drift），1K-token 段不背书。
3. PP 的代价按本轮 doctrine 是可付的（"高并发满窗 TG 优先，PP 可适当让路"），但代价必须与收益同框读：
   f8 的 `il*` 臂同时输出 `stormturn` 的 A/C.queue/排空（PP 侧）与 `deepprobe` 的 tg-by-others（TG 侧）。

**已落地的改动**：`eval/f8.sh` 首臂改为 `il0`（同夹具的对照，IL 不设即生产代码路径），随后
`il16 il48`，再 `big16k nostage`；每臂新增 `deepprobe.py` 读数（判据：`others>0` 那几行的 tg 从
0.1-1.1 抬到 IL 解析表预测的量级）。`f5` 的 `revive-queue.py`/`c1-ladder.py`/`revive-arm.sh`/
`fw-ladder.sh` 也补进运行目录——顺带结案一条旧账：**复活税已经收掉了**，生产 boot 用同一把尺
（`hydrate n=3 p50 621.1 ms`、`tax band 0.9-1.1 s: 0 of 3`）证明 F1 的哈希提速在 `bin-hgate` 里生效，
§430 里"每轮追问多付 1 s"不再是待办；剩下的 ~0.5 s 只有 F2（同 boot 自写件免校验）能砍，
而 F2 弱化的是完整性门，待用户拍板。

## §69 · 4 卡真满窗的第一手数（f9，字节精确 prompt+gen=262144，`bin-hgate` 生产 argv，单 boot，2026-12-05 20:1x-21:0x CST）

夹具换成 `eval/fullwindow.py`：它按引擎自己的 `usage` 反解 filler，把 `prompt_tokens` 校到目标，
断言不变量 **`prompt_tokens + max_tokens == 262144`**（不是 98.7%，不是"接近满窗"）。
本轮标定收敛在 `ptok=261636 / gen=508`（`err=-4` 由 gen 吸收，和恰好等于 262144）。

**2 路真满窗（同 boot，暖路）**

| 量 | 值 |
|---|---|
| 每流 tg | **26.75 / 27.14** |
| 聚合 | **53.9 tok/s** |
| 4 路…（见下） | — |
| TTFT（暖） | 0.21 / 0.09 s |
| 解码跨度 | 18.94 s |
| 边沿保持 | 2 条里 1 条跑到 `finish=length`；另一条 454 token 处自然 `stop` |

⇒ **"FULLWINDOW-FAIL"是夹具的措辞，不是失败**：`held_edge 1/2` 的成因是 `0: finish=stop not length`
——那条流自己结束了（模型输出 EOS），窗仍然开到 262144 并被另一条占满。判"满窗可用性"要读
`edge_position=262144` 与 `ttft`，不是读 `finish`。

**同 boot 内冷 PP 的衰减序列（这是本轮最没被记账的东西）**

| 事件 | prompt | tok/s |
|---|---|---|
| fw2 calib0 冷入 | 201300 | **1888.0** |
| fw2 calib1 冷入 | 201300 | 1234.2 |
| fw4 calib0 冷入 | 201300 | 1101.9 |
| fw4 calib1-2 冷入 | 201300 | 1109.5 |
| fw4 calib3 冷入 | 201300 | 1284.5 |
| fw4 calib 冷入（末） | 201300 | 1011.0 |

第一条比后面快 **1.5-1.9×**，且差别只在"这台机器上已经压了几条满窗"。机制侧的旁证在同 boot 的
`request done` 里：`fullwindow` 的 warm 阶段本应是命中重放，但第 4 路的 warm0 记的是
`prompt_tokens=261636 cached_tokens=0`（**187.5 s 全冷**）——标定阶段写下的四条满窗链，
在轮到重放时已经被 CC 挤掉了。也就是说 **4 卡形状下"满窗"与"前缀复用"不能同时全额成立**：
`--conversation-cache-mib` 那 48 GiB 与 KV host tier 的 23.9 GiB 之和，装不下 4×262144 条链的
state 与块。这正是 §66.2"池余量解释被推翻"的另一面：池不是不够，是**同时**要驻留的窗口数超过了预算。

**这条记账直接决定 f11 的形状**：`--resident-window-budget 1310720` 是"五张满窗"，比 doctrine
（每卡一张 = 1048576）多一张。第 5 张进来时前 4 张的 tg 要付多少，是 f11 的 `b5/b4/b3` 三臂要读的数；
而 CC 挤掉旧链带来的"warm 变 cold"，说明**并发档与复用档要一起定**，不能只按卡数拍。

### §69.1 4 路真满窗的第一手数：**不乘算**（同 boot，21:05 CST）

```
n=4  ptok=[261636 x4]  ctok=[508, 508, 508, 499]  edge=262144
     tg   = [23.53, 2.03, 1.04, 1.03]      聚合 27.6 tok/s
     ttft = [467.83, 238.49, 0.29, 0.26]   span 489.61 s
```

对照同 boot 的 2 路：**53.9（26.75/27.14）** ⇒ 从 2 路到 4 路，聚合**减半**，不是翻倍。
引擎自己的账单把这一步的形状写全了：

- `decode steps n=6 rows{1:6} per-row tg med=34.5`、`streams decoding at once: mean=1.00`
  ⇒ **满窗下纯解码窗从头到尾只有 1 行**（§67 在 65K 档量到的 `rows{4:18}` 在这里不复现）；
- `deep turns` 里两条 `cached 100 %` 的流 `decode 486.6/487.0 s (1.0 tg)`，
  另两条冷入 `prefill 238.2/467.5 s` ⇒ 那 1.0 tg 的两条是**骑乘行**（别人在读 prompt 时它们每步只进一个 token）；
- `prefill step_ms: 8193-12288 n=4 p50=6473 ms` ⇒ 风暴里的步仍是 ~6.5 s 量级，
  rider 的 tg = 1000/6500 × (每步采样次数)。

于是"4 卡 4 路满窗"这句话现在有了确切含义：**能开（4 条都到 262144 边沿、无 400/无 OOM），
但速率不乘算**，聚合 27.6 全花在"三条流等 prefill + 骑乘"上。可交付的口径应当是
**"4 卡支持 4 路真满窗并存；2 路满窗同刻解码 53.9 tok/s；4 路同刻冷入时聚合 27.6"**，
而把 4 路提升到乘算，靠的正是本轮 f8/f10 的两个旋钮：

1. **墙钟份额**（`LEGION_DECODE_INTERLEAVE` / 新 `LEGION_DECODE_WALL_SHARE`）：骑乘行每步一次采样
   是数学上的地板，穿插轮把它改成 `1+rounds`；
2. **准入预算**（f11 的 `b5/b4`）：`--resident-window-budget 1310720` 是五张满窗，
   第 5 张进来时前 4 张付多少，以及把预算收到"每卡一张"是否反而抬聚合。

**顺带结案一条**：f9 的两档分带（65K/131K）**没跑成**——`f9.sh` 只导出了 `LB_URL/AB_URL`，
而 `aggarm.py` 读的是 `AGG_URL`，两条都在 1 s 内 `Connection refused` 死在 8090 上（`rc=1`）。
分带改在 f11 每臂里补，脚本已修（同一个补丁把 f11 收到 `b5/b4` 两臂）。

## §69.2 · "暖变冷"不是引擎退化，是一枚容量旗：host tier 被显式旗标压在 4.5 张满窗，而引擎自报还有 316 GiB

对照的是**同一台机器、同一 4 卡形状（0,1,3,4）、同一 `--long-pipeline-micro 1024`、同一夹具**（`eval/fullwindow.py`，`ptok=261636 / gen=508`，边沿 262144）：

| boot | 在场满窗链 | warm 重放 | warm ttft | 每流 tg | 聚合 |
|---|---|---|---|---|---|
| Dec-4 A1 标定 `/data/work/legion/calib/20261204-000541-A1/` | fresh boot，只有 `n=4`（1.05M token） | **命中** | **3.56 / 3.59 / 3.62 / 3.71 s** | 25.19 / 23.83 / 24.72 / 24.03 | **sum_tg 97.8** |
| Dec-4 A1 `aggarm` @123000（同 boot） | — | 命中 | 0.23-0.75 s | 27.47 / 28.02 / 27.97 / 28.48 | **C4 111.94** |
| 今天 f9（21:0x） | fw2 的 2 条已在场，fw4 再进 4 条 = **6 条 ≈ 1.57M** | **全冷** `cached_tokens=0` | **187.5-196 s** | 23.53 / 2.03 / 1.04 / 1.03 | **27.6** |

⇒ **满窗 4 路乘算（97.8）与 123K 档乘算（111.94）都已经在案**，且 A1 的 `aggarm` 账单显示乘算发生在设备侧：C1→C4 的 `dev` 带宽 206.5→745.7 GB/s（**3.6×**）。§69.1 读到的"不乘算"，其主因不是行预算、不是 `lend`、不是调度偏置，而是**那四条链在轮到重放时已经不在 host tier 里了**——它们被换出去，于是每条追问都退化成一次 190 s 的冷 prefill，风暴本身再把别人的窗吃掉。

**tier 的尺寸从哪来（同一次 boot 的三行启动自述）**

```
--numa auto: GPUs on NUMA nodes 0,8: each GPU's threads and pinned host buffers on its own node, the rest first-touch
KV cache: a host tier past the device blocks device_tokens=251392 host_tokens=1179648 stage_tokens=16384 host_gib=23.34375 nodes=[0, 0, 8, 8]
memory plan part="host" ... expert_host_mib=76000 host_weights_mib=644 ngram_table_mib=27465 compute_spill_max_mib=2150 host_available_mib=323447
```

1. **tier 按卡本地落位**（`nodes=[0, 0, 8, 8]`：GPU0/1→node0，GPU3/4→node8）⇒ 它的余量是**每个 CPU node 各自的**，不是两 node 相加。
2. **每 token 的 host KV = 23.34375 GiB ÷ 1179648 = 20.8 KiB** ⇒ **一张满窗 5.33 GiB**，1179648 token = **4.5 张**。"4 卡满窗并发 ≤ 4 且暖重放不住"这条经验，物理来源就是这个数，而不是并发调度。
3. **引擎自报 `host_available_mib=323447`（316 GiB）**，tier 只吃了 23.9 GiB。也就是说 23.34 **不是算出来的上限，是 `lane.env` 里按 256 GiB 内存时代写死的显式旗**（`LEGION_KV_HOST=1179648`）。机器现在 `free -g`：total **533** / available **311**，无 swap。

**但把手不是直接乘四——node0 是短板，而短板一半是自己造成的**

| | node0（GPU0/1） | node8（GPU3/4） |
|---|---|---|
| MemTotal | **192 GiB** | **261 GiB**（DIMM 不对称：node0 少一组通道） |
| MemFree（本 boot） | **16.5 GiB** | **42.3 GiB** |
| 进程 Private（`numastat -p`） | **74.54 GiB** | **53.77 GiB** |

进程在 node0 多压了 **20.8 GiB**。tier 本身是对称的（每 node 11.7 GiB），偏斜来自 `--numa auto` 明文交给 **first-touch** 的那部分（expert arena / saved_states / compute_spill）——哪个线程先碰页就落在哪个 node，与卡的归属无关。

tier 目标 N 张 ⇒ node0 需承担 N × 2.66 GiB：

| 目标 | `--kv-host-tokens` | GiB | node0 需 | 判定（现 free 16.5） |
|---|---|---|---|---|
| 4.5 张（现产） | 1179648 | 23.3 | 11.7 | 现状 |
| 5 张 | 1310720 | 26.0 | 13.0 | 可行，留 3.5 GiB |
| **6 张** | 1572864 | 31.2 | 15.6 | **贴线**（node0 free 见底） |
| 8 张 | 2097152 | 41.7 | 20.9 | **超 node0 free**，须先修偏斜或让 page cache 承接 |

⇒ 两个便宜动作，顺序有意义：

- **先收 first-touch 偏斜**（唯一的零质量风险票）：把 arena 按两 node 的 `MemTotal` 比例分（node0 42% / node8 58%）而不是均分，node0 立即可让出 ~10 GiB，把 tier 上限从 5 张推到 7-8 张。落位改动**不动数值路径 ⇒ bitwise**，验收只需读 `numastat -p` 与 tg。
- **再扩 tier**：f11 已排 `h2`（2097152 = 8 张）与 `h2cc`（再叠 `--conversation-cache-mib 65536`）。判据除 tg/ttft 外必须读启动自述那行 `host_gib=`（clap 重复旗标静默取末值，已在 `f11.sh` 里加自检打印），以及驱逐计数——**若 tier 扩了而 warm 仍 `cached_tokens=0`，说明短板在 CC 与 tier 抢同一份内存，不在 tier 本身**。

**必须诚实记的一笔风险**：那 `ngram_table_mib=27465`（26.8 GiB）是 **file-backed page cache**，不是 pinned——`/proc/<pid>/maps` 里 `-of-00004.gguf` 映射 53.64 GiB VA / 26.8 GiB RSS，权限 `r--s`。机器无 swap，所以内核在内存压力下回收它即**丢页**，下一次 n-gram 草稿查表要过 NVMe（~2-3 GB/s，比 C2C 慢 20-30×）。**扩 pinned tier 时若把这 26.8 GiB 挤掉，草稿路径会静默退化**——表现为 tg 掉而 tier 数字好看。所以每一档必须同时读 `Unevictable`/`Mlocked`、ngram 命中与 tg，不能只看 tg。

**交付口径随之改写**：§69.1 的"4 卡 4 路真满窗并存但聚合 27.6"应当补一句限定——**那是"4 条同时冷入"的最差形状**；同夹具在链能留住时实测 **97.8 tok/s（每流 23.8-25.2）**。要交付的是后者，代价是把 host tier 从 4.5 张推到 ≥5 张并修掉落位偏斜，**这两步都不需要动一行内核**。


## §69.3 · hostprof 把地板钉在设备步内：不在 host（1.2 ms）、不在 capture（13.2 s / 整 boot）、不在字节（链路只用 26-37%）

同一 boot（`f5/hostprof.log`，生产 argv + `--stage-graph-stats` + `RUST_LOG=host_time,step_front=debug`），
读三张账单。工具 `tools/ac922/stepphase.py`（含 `--front`）。

**① 每步的 host 侧只有 1.2 ms（463 步中位数，微秒）**

| 相位 | med | p90 |
|---|---|---|
| held / before_verify / ahead | 0 | 0 |
| deferred | 0 | 1 |
| prepare / begin_pass | 1 | 1 |
| shapes | 2 | 4 |
| fill | 189 | 430 |
| launch | **1007** | 1109 |

⇒ 从进入 `step()` 到第一张 stage graph 提交出去，host 只付 **1.21 ms**。
`host time per step` 的 5 s 窗也对得上：风暴里那 5 个 `steps=1` 的窗，host **1.6-4.5 ms** 而
`sum = 6.5-17.4 s`——**墙钟 99.97% 在 exec（设备步）里**。

**② graph capture/build 不是地板**（整 boot 97 个统计窗）

```
runs 16613  captures 19110 (1.15/run)  capture_ms total 9687  -> 583 us/run
build_ms 3463 (208 us/run)  kept built 1309  lost 0  changed 0  reused 111
```

capture + build 合计 **13.2 s**，摊在约 1500 s 的 boot 墙钟上是 **0.9%**。§68 里"lent 时 stage 只保留
一张 mixed graph、形状一变就重建"这条怀疑**在数量级上不成立**；`lost=0 changed=0` 同时说明没有反复丢图。

**③ 风暴步连链路都没吃满——所以它是算力/串行深度，不是搬运**

`--long-pipeline-micro 1024` 下风暴步带 8208-9216 token（`step timing` 表），按 §67 的扁平字节
77-91 MB/token 取 84 MB ⇒ 每步 **690-775 GB**，除以 6.67-7.13 s ⇒ **聚合 103-109 GB/s，每卡 26-27 GB/s**。
对照 C2C 单卡约 70 GB/s 与 `decode_link_gb_s` 实测 14-17：**只用了 26-37%**。

⇒ 三条候选解释（host 提交、图 capture、链路带宽）**全部排除**。剩下的是**每步的算力与串行深度**：
49 层 × 4 stage 的依赖链，加上 sm_70 上 NVFP4/W4A16 的反量化税。这正是 §68 排的"层3"
（Volta 原生 fp16-MMA tile + fragment-order 重排 pack）唯一能动的东西。
**顺带把 A1 那条红利读对了**：C1→C4 的 `dev` 206.5→745.7 GB/s（3.6×）是**同一步里多行共享权重读**，
不是把链路推得更满——链路本来就没满。

### §69.3.1 于是墙钟兑换率变成一个线性式（预测先写下，再用 f8 的 il 臂与 f10 的 ws 臂判生死）

`step timing` 表给出纯解码步 **28 ms**（`tokens=0 riders=no n=28 ms/step=28`）、风暴步 **6.67 s**，
带 rider 的步比不带贵 **+460 ms**（9216 no=6671 对 9214 yes=7131；§67 的 +134 ms 在这一档更大）。
补丁的预算式是 `budget = step_ms × share/(100-share)` ⇒

| 臂 | share | budget | rounds | 预测 rider tg | PP 墙钟代价 |
|---|---|---|---|---|---|
| ws0 | 0 | 0 | 0 | **0.15**（= §69.1 实测"每步一次采样"） | 0 |
| ws5 | 5% | 0.34 s | ~11 | **~1.7** | +5% |
| ws20 | 20% | 1.63 s | ~54 | **~6.8** | +25% |
| ws45 | 45% | 5.32 s | ~135 | **~17** | +82% |
| IL=16 | — | 0.45 s | 16 | **~2.4** | +6.9% |
| IL=48 | — | 1.34 s | 48 | **~6.3** | +21% |

（rider tg = (1+rounds)/(6.5+budget)，round 取 30 ms。**判据线 others≥2 中位 ≥ 15 落在 share≈45**，
不是原来排的 20/40——`eval/f10.sh` 的档位已按此重排为 `ws0 ws5 ws20 ws45`，并在 `ws20` 臂开
`RUST_LOG=legion::engine::lm=debug` 直接读补丁自己报的 `budget_ms/rounds/rows`，不再从 tg 反推。）

**这张表有三个可证伪点**，任何一条不成立就说明机制理解错了：

1. rounds 与 share 成正比。若 rounds 远小于预测，说明轮间 `decoding` 是空的，
   门 `prefilling.is_empty() || decoding.is_empty()` 把预算退了回去。
2. rider tg 随 (1+rounds)/(6.5+budget) 走，**不是**随 share 线性（分母也在长）。
3. 快道不受影响（它本来就在解码步里），**所以聚合增量应≈ rows × Δrider，可以乘算**。

### §69.3.2 三张票的分工因此变清楚（且正交，可叠加）

- **f11（容量）**：**取消风暴本身**。暖重放命中就不存在 6.5 s 的 prompt 步，地板问题不出现——
  Dec-4 A1 在同旗标下已给出 sum_tg 97.8 / C4 111.94 的证据。bitwise，零质量风险，第一优先。
- **f8 il / f10 ws（墙钟份额）**：**给无法取消的风暴定公平性**。线性兑换，PP 按上表付账。
  非 bitwise，走三门禁。
- **层3（Volta tile + fragment-order）**：**砍每步的字节与算力**，是 tg 的天花板。周级，
  改变权重字节布局，须过 bit-parity/divprobe/NIAH 全链。

§69.1 的"准入预算与墙钟份额是两个把手"至此有了价格表；§69.2 补的第三条（容量）是其中最便宜的一条。


## §69.4 · 落位审计的口径更正：钉住的 arena 不在 `numa_maps` 里，而 ngram 表是 mlock、不可回收

为了回答"h15/h2 会不会挤掉别的东西"，在本 boot 的引擎进程上做了逐映射审计，结果推翻了 §69.2 记的两笔风险中的第二笔。

**① `/proc/<pid>/numa_maps` 不能用来审计 tier 落位**

```
VmRSS                125.59 GiB
numastat -p          node0 74.65 / node8 53.90 GiB  (Private)
numa_maps            1918 行，N0 合计 4.56 GiB、N8 合计 3.29 GiB，单条最大 1.68 GiB
smaps                无 "N0:" 行（此内核未开 per-VMA NUMA 统计）
```

⇒ 进程 121 GiB 的主体（cuMemCreate 出来的 host-numa arena）**在 `numa_maps` 里根本不成条目**：
它是设备属主的 PFN 映射，没有走普通页表计数。所以"用 `numastat -p` 看总量、用
`/sys/devices/system/node/nodeN/meminfo` 看余量"才是这台机器上唯一可信的口径；
任何想从 `numa_maps` 反推 arena 分片的尝试都会得出"进程只用了 7.85 GiB"的错误结论。

**② ngram 表不是可回收 page cache，是 mlock（这条推翻 §69.2 的风险段）**

```
/proc/meminfo:  Unevictable: 28125184 kB   Mlocked: 28125184 kB   (26.83 GiB)
memory plan:    ngram_table_mib=27465
```

两者数值相等（26.83 GiB），且机器无 swap ⇒ **它就是 `--ngram` 草稿表，且不可驱逐**。
§69.2 说它是 `r--s` file-backed 可挤占——错了。真实约束因此更强也更简单：

- node0 能给 tier 的**只有 MemFree 那 16.4 GiB**（本 boot 实测；node8 是 41.4 GiB）。
  想靠"回收 page cache"腾出 node0 空间是不成立的，因为 mlock 的部分动不了。
- 会被挤的是**别的**文件页：node0 `FilePages=118.6 GiB / Mapped=70.6 GiB`（gguf 权重与各向 mmap）。
  这些被驱逐只影响加载与 warm-up（重读 NVMe），**不影响稳态 decode**——decode 的专家来自 arena。
- 于是并发档的算术变成硬门：tier 目标 N 张满窗 ⇒ node0 需 `ceil(N/2) × 5.33 GiB`。
  **N=6 ⇒ 16.0 GiB ≈ 现 free 16.4 GiB（贴线，h15 正好压边）**；N=8 ⇒ 21.3 GiB（**超 node0 free**，
  要么 `cuMemCreate` 直接失败，要么静默落到别的 node 并丢掉本地性）。
  node0 的 `MemTotal` 比 node8 少 70 GiB 是 DIMM 不对称，不是软件问题。

**对 f11 的直接含义**：`h15` 是**当前内存形状下 tier 的实际上限**，`h2` 大概率不是"更慢"而是"起不来或错位"。
所以 `memsample`（每臂 boot 后与压测后各一次，打印 Unevictable + 每 node 的 MemFree/Mapped/FilePages）
被写进 f11 的每一臂——它读的是 `n0.MemFree` 是否被吃穿、以及 `Mapped` 是否掉（掉=权重页被挤，
下一臂 boot 变慢但不是 tg 问题）。h2/h2cc 因此退为"探边界"臂，默认序列是 `h15 b5 b4`。


## §69.5 · il0 对照把两件事同时钉住：暖路满窗**是**乘算的（111.95），而乘算不是来自共享读（GB/token 不变）

`f8 il0` = 生产 argv + `--stage-graph-stats`，无 IL，无补丁（`f5/il0.log`，boot 21:26:25）。

**暖路分带（`aggarm` 65536 窗，同 boot）**

| 并发 | 聚合 tok/s | 每流 | `dev` GB/s | **GB/token** | ttft |
|---|---|---|---|---|---|
| C1 | 26.47 | 26.47 | 170.2 | **6.23** (dense 75%) | 1.73 s |
| C2 | 66.15 | 33.10 / 33.05 | 421.5 | **6.25** | 1.41 / 1.42 s |
| C4 | **111.95** | 29.63 / 26.34 / 26.31 / 29.67 | 768.4 | **6.24** | 2.78 / 1.39 / 1.40 / 2.77 s |

三条独立结论：

1. **乘算在暖路一直是成立的**：C1→C4 = **4.23×**，每流只从 26.5 掉到 26.3-29.7。
   与 Dec-4 A1 的 123000 窗 `C4 111.94` **数值相同**（111.95 vs 111.94），
   也与 §69.2 的满窗 sum_tg 97.8 一致（更深一档、每流 23.8-25.2）。
   ⇒ 65K/123K/262K 三个窗深**都**乘算，只要链还在 tier 里。§69.1 的 27.6 是冷风暴值，不是并发值。
2. **乘算的来源不是"多行共享权重读"**。引擎自己报的 `GB/token` 从 C1 到 C4 **一动不动**
   （6.23 → 6.25 → 6.24），`dev` 却按 206→421→768 GB/s 线性上去 —— 也就是**每行带来自己那 6.24 GB**，
   聚合的增益全部来自"设备本来在空着"，不是来自"读一次给四行用"。
   （§69.2 里我把 A1 的 `dev` 3.6× 读成共享红利，这一条更正：**它是占用率的上升，不是复用**。）
3. **天花板因此是算力，不是带宽**：C4 时 `dev` 768 GB/s ÷ 4 卡 = 192 GB/s/卡，
   对 V100 HBM2e ~900 GB/s 是 **21%**；host 侧 `decode_link_gb_s` 14-17 对 C2C ~70 是 **~25%**。
   两头都没满。这与 §69.3 的"风暴步只用了链路 26-37%"是同一件事的两个投影 ⇒
   **tg 的墙在 sm_70 的 fp16-MMA/反量化算力上**（层3），不在搬运、不在提交、不在窗形。

**同 boot 的冷风暴账单（这才是要修的东西）**

```
C storm queue_ms 273117 wall 598.6 s   storm drained in 599.1 s (3 cold prompts)
prefill step_ms: 8193-12288 n=20 p50=6738 ms   p90=7071
tg by others-in-window:  others=0 -> 26.5/32.4/33.8   others=1 -> 0.1/14.8   others=2 -> 0.1/0.2
decode window formation: veto_shape=37 formed=0 max_decoding=1 -> later formed=1 max_decoding=4
```

`others=0` 的三条就是 C1/C2/C4 的暖路满速；`others>=1` 塌到 0.1-0.2 的，全部发生在
`pf_s 134-323 s` 的冷入上——**它们不是"解码慢"，是在读 prompt**。于是"并发不乘算"这句
在这台机器上的准确说法是：**暖路乘算完好，冷路不共享时间**。

**这直接定了两张票的价值排序**

- **容量（f11）**让"冷"变成"暖"：链留在 tier 里就没有 599 s 的风暴。收益上界是已实测的
  **27.6 → 97.8**（3.5×），代价是 0 行内核改动、bitwise。
- **公平性（f8 il / f10 ws）**只处理"真·新内容"的那一段：按 §69.3.1 的线性式给被饿着的行买轮次，
  PP 按比例付账。两者正交、可叠加。


## §69.6 · IL 阶梯的第一手结论：rider 带 0.1→3.2（20×），但 `decode_interleave()` 被编译期夹在 16 —— il48 是 il16 的复本

`f8` 的三臂（同 boot 形状、`bin-instr.new` sha `99b000f9`、`RT_TURNS=800000 RT_STORM=3`）：

| 臂 | C storm queue | 风暴排空 | 暖路 C1 / C2 / C4 | `others=0` 深转 tg | 结论 |
|---|---|---|---|---|---|
| il0 | 273 117 ms | 599.1 s | 26.47 / 66.15 / **111.95** | 26.5 / 32.4 / 33.8 与 **0.1 / 0.1 / 0.2** | 对照 |
| il16 | 293 112 ms (+7.3%) | 607.3 s (+1.4%) | 33.31 / 66.52 / 109.47 | 25.4 / 27.4 / 33.6 / 34.2 与 **3.0 / 3.2 / 3.6** | 地板抬 20× |
| il48 | 293 582 ms (+7.5%) | 609.3 s (+1.7%) | 33.52 / 66.27 / **113.69** | 25.4 / 27.3 / 33.7 / 34.0 与 **3.0 / 3.2 / 3.4** | **与 il16 逐位同分布** |

**先记好消息**：穿插轮确实把"骑乘行"从 0.1-0.2 tg 抬到 **3.0-3.6**（约 20×），代价是冷队列 **+7.3%、
风暴墙钟 +1.4%**，而暖路 C1/C2/C4 **一动不动**（109.5-113.7 对 111.95，在 boot 噪声内）。
所以 §69.5 那句"暖路乘算完好"得到了反向确认：这个旋钮不碰乘算，只抬地板。

**再记坏消息，而且它是结构性的**：`src/engine/lm.rs`

```rust
fn decode_interleave() -> usize {
    ...std::env::var("LEGION_DECODE_INTERLEAVE")...unwrap_or(0).min(16)
}
```

⇒ **IL 在编译期被夹到 16**，`il48` 跑的就是 `il16`。三臂的分布逐位一致（3.0/3.2/3.4 vs 3.0/3.2/3.6）
不是巧合，是同一枚旗标。按 §69.3.1 的线性式，验收线（`others>=2` 中位 ≥ 15）需要 **IL≈68**，
而计数型旋钮**在构造上到不了**。
这条同时是本机第二次栽在"静默夹取"上（第一次是 `--batch-groups auto` 把 6 卡退化成 4×1）：
**任何以数值为轴的扫描，动手前必须先读代码里有没有 clamp**。

**因此 f8 的 il 阶梯到此为止**（已把 `eval/f-night.sh` 里排队好的 `il72` 单臂撤掉——那是第三份 il16），
计数型家族只剩一条路：把 `.min(16)` 改大（一行、可编译、非 bitwise 但零数值路径改动）。
**预算型（`LEGION_DECODE_WALL_SHARE`）没有这个问题**：`wall_rounds` 的上界是 `DECODE_WALL_ROUNDS=2048`，
`share` 夹到 90，且它按 `budget = step_ms × share/(100-share)` 计价，与步长成比例，
所以 f10 的 `ws0 ws5 ws20 ws45` 是这个家族里唯一还能碰到验收线的臂序。

**顺带一条对 f10 的预测修正**（读代码得出，不必等实测）：il16 的成本是 +7.3% 冷队列，
而按 r=30 ms、16 轮 = 0.48 s / 6.67 s 步应得 +7.2% —— **两者吻合**，说明轮次单价 r≈30 ms 是对的。
那么 ws 的 `budget = share/(100-share) × step` 在 share=45 时应给 135 轮、rider tg≈17、
冷队列 +82%。**如果 f10 读出来远低于此，先怀疑同一个门**
（`prefilling.is_empty() || decoding.is_empty() -> return`）在形状里很少成立，而不是怀疑补丁没生效。

## §69.7 · formation 账单把两件事同时改掉：min-group 无罪，而墙轮次是**自限制**旋钮（源码+四 boot 日志，2026-12-05 22:3x CST，零 GPU）

`src/engine/lm/pipe.rs` 的 `FORMATION` 计数器（只在 `LEGION_DEBUG_STEP_TIMING>0` 时计费，纯观测）把
"每窗放哪些行"的否决原因拆成五项。f8 四臂的整 boot 合计：

| 臂 | prefilling | **lend** | **cache** | geometry | shape | formed | single | **subgroup** | max_decoding |
|---|---|---|---|---|---|---|---|---|---|
| il0 (=生产形状) | **65** | 0 | 0 | 0 | 437 | 3 | 465 | **0** | 4 |
| il16 | 8 | 0 | 0 | 0 | 455 | 1 | 462 | 0 | 3 |
| il48 | 7 | 0 | 0 | 0 | 455 | 2 | 461 | 0 | 4 |
| big16k (截面前) | 0 | 0 | 0 | 0 | 78 | 0 | 78 | 0 | 3 |

三条结论，前两条是纠偏。

**一、`--pipeline-min-group` 在这个夹具上没有可动的手。** `subgroup_steps` 在四个 boot 里恒为 0。
按 `formation_note` 的定义，它专门统计"有 ≥2 条序列在等、但 `groups_of` 仍拒绝成组"——也就是
**唯一一种配置改得动的 shape 情形**。它一次都没发生：所有 `veto_shape` 步都是 `single_seq_steps`
（等待数 <2，无组可成）。所以 §层2 里"调度器主动减行/形状规则把窗掐死"这个候选**排除**，
`--pipeline-groups 4 --pipeline-min-group 1` 不需要为此重测。
（这也解释了为什么 `veto_lend`/`veto_cache` 恒 0：§68 已经点过 lend 无事件，现在连"形状门"一起清了。）

**二、il0 与 Dec-5 的 f9 boot 逐位复现（65/437/3，max_decoding 4=4）。** 不同 boot、同一旗标形状，
账单差 <3%。这意味着这组计数器可以当**配对量尺**用，不必再依赖 tg 的 boot 内摆幅——以后判"是劣化还是
环境"，先读这一行。

**补一条来自同一列的硬事实（量纲搞对以后才有）**：`max_decoding` 是**每个 1 s 计费窗内的最大值**，
整 boot 的真实上界要取 max，不是求和。四臂取完是 **4 / 3 / 4**（f9 boot 也是 4），也就是说
**整个风暴里同一时刻从来没有超过 4 条序列在解码**，而 `formed`（真正成组的轮转窗）整 boot 只有 1-3 次。
所以"深窗并发塌成 0.1-0.2 tg"不是因为窗口拥塞、也不是窗口被拒：**窗口里根本只有一条行**，
其余三条还在 prefill。这把 §层2 的"没批"从"批不动"精确成"**没有可批的对象**"——可批的对象被
prefill 的墙钟卡在门外，正是 §69.3 的 93% 占比。

**三、墙轮次的触发集就是 `veto_prefilling`，而它是自限制的。** 看 `src/engine/lm.rs` 的门：

```rust
if prefilling.is_empty() || decoding.is_empty() { return Ok(()); }   // wall rounds
```

即轮次只在"**有 prompt 在跑 且 有行在等解码**"的步上买。il0 里这样的步 = 65；一旦把 IL 打开让
rider 变快（il16/il48），同一批 rider 更早跑完、后续 prompt 步的 `decoding` 就空了，触发集掉到 7-8。
**买轮次这件事会把买轮次的机会本身消耗掉**：`tg(rider) ≈ (1+rounds)/step_ms`，而 rounds 只在
rider 还活着的那些步上发放。所以 §69.6 那条线性式（`tg ≈ 0.22 × IL`）只在"rider 生命周期 ≫ 风暴
剩余时长"时成立；deepprobe 的 40-token 夹具刚好落在饱和侧附近。

⇒ **f10 的读法要改**：不能只看 tg。每臂必须同时读 `decode wall rounds` 的 debug 行（含 `budget_ms`
与 `rounds`）与 boot 合计的 `veto_prefilling`，把"单价 r 错"和"触发集塌了"分开。若 ws45 远低于预测，
**第一嫌疑是触发集塌缩，不是补丁没生效**——这一条把 §69.6 结尾的怀疑顺序反过来。

顺带一条与 §69.3 不冲突的观察：big16k 的前 78 步里 `max_decoding=3` 而 `formed=0`，说明大步长并没有把
更多行带进同一步——它是把**每步的 prompt 变长**，而 §69.3 已经证明地板在设备步内。等它的完整数字出来
（本轮截面值不足以定档）。

## §69.8 · big16k 用一手数把"步长族"第三次判负：冷风暴 +24%，且窗口更没有第二行（2026-12-05 22:35-22:42 CST，4 卡）

同一 boot、同一夹具（`stormturn` RT_STORM=3）、同一 bin，只动步长：

| 臂 | C storm queue | 排空 | 暖 C1/C2/C4 | others>0 的 rider 带 | 备注 |
|---|---|---|---|---|---|
| il0（生产形状） | 273.1 s | **599.1 s** | 26.5/66.2/112.0 | 0.1/0.1/0.2 | 对照 |
| il16 | 293.1 (+7.3%) | 607.3 (+1.4%) | 33.3/66.5/109.5 | 3.0/3.2/3.6 | 地板抬、冷价小 |
| il48 | 293.6 | 609.3 (+1.7%) | 33.5/66.3/113.7 | 3.0/3.2/3.4 | = il16（`.min(16)`） |
| **big16k** | **347.6 (+27.3%)** | **742.5 (+23.9%)** | 未出（本节截面） | — | `--max-batch-tokens 16384 --long-pipeline-micro 8192` |

机制与 §69.3/§69.7 一致，因此**不意外**：更大的 prompt 步并不减少总计算，只是把每次 `step()` 变长；
而 rider 的 tg = 1 次推进 / 步长，所以步长翻倍把地板**再砍一半**。`decode window formation` 在
big16k 的前 78 步里 `max_decoding=3`、`formed=0`——大步不但没把第二行带进窗口，连窗口本身都没成过。

**这是步长族第三次在同一台机器上判负**（前两次：§层0 的 `--long-pipeline-micro` 单变量、f4 的
8192/12288 大步配对）。**结案：Volta 上 prefill 步长不是可交易轴**，此后不再为它花 boot。
真正能改 rider tg 的只有"在一个 prompt 步之后多买几次解码推进"，即 f10 的 `LEGION_DECODE_WALL_SHARE`。

（本臂的 aggarm/暖路数字在它自己的 deepprobe 之后由 f8 收尾时读取；截面值已足以判负，故按 S68 的
"nostage 同类低价值臂"处理：出数即接管，不追完整 boot——nostage 已判负，让位给容量票。）

## §69.9 · 容量前提被它自己的臂证伪：`--kv-host-tokens` 不是暖复活的闸门（2026-12-05 22:52-23:23 CST，4 卡）

h15 臂把 host tier 抬到 `--kv-host-tokens 1572864`，boot 自述 `kv_pool_tokens=1824256`（≈ **7.0 张满窗**）、
`host_gib=31`、`saved_states_mib=2721`。同一 boot 内 4 条满窗链各 prefill 过一次，**暖回放仍是
`cached_tokens=0`、236–253 s**，也就是一整次冷 prefill；旧的 1179648 同象。⇒ **容量旗不是把手**。

同一个 boot 的标定序列里却看得到命中是活的：

```
ptok=201300 cached_tokens=0        <- 链第一次冷算
ptok=261636 cached_tokens=201280   <- 同一链延长到满窗：99.5 % 命中
ptok=261636 cached_tokens=0        <- 整链第二次重放：全冷
```

坏掉的只有"整链重放"这一种。机制在源码里是明确的：**混合模型只能在一个存在 state sidecar 的深度复活前缀**
（`lm.rs:6677` 的 `end_saves = saved_slots>0 && ring.is_none() && slot_blocks==0 && hp.has_slot_state()`；
state 入队 `lm.rs:10888`，blocks 入队 `lm.rs:10407/8989`）。磁盘普查证实：h15 整个 boot 期间
`/data/cache/conv-tier-prod/states/` **新增 0 个条目**（最新的是 22:41，属于上一波 `bin-instr.new` 的 big16k
boot），而 `blocks/` 在 23:24 仍然写了 37 个文件。⇒ 不是"盘写不出去"，是**这一版 argv 在这个形状下没有产出
state**，于是没有合法续点，只能整窗重算——`cached_tokens=0` 正是它的读数。

**结案**：`--kv-host-tokens` 容量票关闭为非因，f11 剩下的 hauto/b5/b4 三臂取消（它们只会重测一个非因）。
顺带修正夹具口径：`fullwindow.py` 的 4 条链**确实互异**（第 2 条的 201300 冷算 167.9 s，没有命中第 1 条的
201300），block 链是按父链散列的，marker 一不同整链就不同——所以"4×满窗"这个判据本身是成立的。

## §69.10 · 第二个嫌疑：tier 正压在 513.5/512 GiB 的 cap 上，而 f12 的三条臂都读同一个满盘

boot 自述把状态说完了：

```
conv tier: live 1204 blocks 4628 states 513.5 GiB (0 missing, 29 foreign entries 3.2 GiB held to the cap, 0 stranded)
```

`du -shL` 同口径：states 513 G + blocks 2.3 G，而 `--conv-disk-gib 512`。**state 停写因此有两种可能，
而 f12 原本分不开它们**，因为三条臂都读这个满盘：

1. cap 已满 → `trim()`（`conv_tier.rs:1418`，blocks 先、states 后）追不上写入，新 state 被 held 丢弃；
2. 二进制的 save 谓词在本 argv 下为假（§69.9 的 `end_saves` 四个合取项之一不成立）。

于是 `eval/f12b.sh` 把两轴一次分开：

| 臂 | 二进制 | tier | 回答 |
| --- | --- | --- | --- |
| a | `bin-hgate` | 满的 prod tier | 复现现网（预期全冷） |
| b | `bin-hgate` | **空 tier** | 只动 cap：b 中 a 不中 ⇒ **容量是把手** |
| c | `bin-ws.new` | 空 tier | 只动二进制：b 不中 c 中 ⇒ **生产在跑一个存不下 state 的构建** |

三臂皆不中 ⇒ 谓词本身是代码问题（`end_saves` 的合取项），进二开而不是配置。`--conv-disk` 不需要
`LEGION_STRIP`：lane 的 argv 去重是 last-wins（`legion-lane.sh:240-259`），臂上的同名旗标直接取代基线值。

### 队列纪律（两条一手事故，都写进脚本）

- **两个 4 卡 engine 同卡并存约 90 s**：night2 的 EXIT trap 在 f11 还在起下一臂时就把生产 restore 回来，
  h15 的 `n=4` 并发段因此以 `URLError` 作废（它的 calib 段仍然有效，已用它回填 `f5/fw-calib.json`，
  后续臂免标定）。接管型脚本必须**先证明卡空了**再进下一臂。
- **`REFUSED, cards busy` 不会自己解释原因**：night3 首版把 lane 写成 `eval/legion-lane.sh`（真实位置在仓库根
  `./legion-lane.sh`），`stop` 静默失败，每个 boot 只留下一个 rc。现在 night3 的 `stoplane()` 轮询
  `nvidia-smi --query-compute-apps` 到归零才放行，否则 FATAL 退出。
- **`pkill -f` 的自杀**：匹配串出现在同一条 `bash -c` 里会杀掉外层 shell（本轮又踩一次，命令以 255 返回）。
  规则：要么用精确 PID，要么把模式拼进变量，别让字面量出现在自己的命令行上。

## §69.11 · 暖复活的真闸门被钉到源码行：spaced 槽配额 + 落盘 stride，两者都是配置（2026-12-06 00:0x CST，4 卡，一手日志 + 只读源码）

f13 的 **ud 臂**顺手做掉了 f12b 想做的二分。它的 tier 是**空目录**（`/data/cache/conv-tier-f13`，boot 自述
`0 blocks 0 states 0.0 GiB`），二进制是 `bin-ws.new`，夹具是生产的满窗形状：

```
calib 0..3 CACHED ptok=261636        <- 免标定缓存生效
warm 0 ok=True ptok=261636 ttft=249.06
warm 1 ok=True ptok=261636 ttft=254.25
warm 2 ok=True ptok=261636 ttft=289.46
warm 3 ok=True ptok=261636 ttft=290.6
conv tier: hydrate                   <- 0 次
```

同 boot 盘上落下 **26611 个 blocks / 43 GiB**，却只有 **84 个 states**，而复活路径**一次都没有发起**。
⇒ **512 GiB 的 cap 不是把手，二进制也不是**：f12 原设计要分的两轴同时被这一臂证伪，f12b 作废（脚本改为
wrapper → `eval/f14.sh`）。

### 真正的两个闸门（都在源码里点名）

1. **spaced 槽配额是槽池的一半。** `src/engine/saved_states.rs:157` 的 `store()` 只有在**抢到槽**时才返回
   `Some`，而 `:170` 规定 spaced 保存最多占 `slots.len()/2`：

   ```rust
   None if kind == Kind::Spaced && spaced >= (self.slots.len() / 2).max(1) => lru(true).unwrap()
   ```

   生产 `--prefix-cache-states 24` ⇒ **只有 12 个 spaced 槽**。而 4 条并发满窗链每链想留 10 个 checkpoint，
   共 40 个需求挤 12 槽 ⇒ 深端 state 在写盘之前就被同池 LRU 换掉。写盘的入口只挂在成功的那次 store 上
   （`lm.rs:10361` → `:10381` push `conv_saves` → `:10888` `queue_state`），**被挤掉的永远不落盘**——
   `states=84` 正是这个配额的上界形状。
2. **落盘 stride 默认 8，把每链 32 个 state 削成 10 个。** `src/cli/serve.rs:1593` 的 help 自己写着
   "32 states per full-window conversation become 10; a revive walks back to the deepest kept boundary"。
   于是幸存者本身就浅。

复活判据在 `conv_tier.rs:1900`：`HydrateTask::plan` 在 `(start, m]` 区间里找**字节数正好等于
`exec.conv_state_size()`** 的 state；找不到就 `j = start` → 返回 `None` → 这一行从零重算。
`cached_tokens=0 / 249-291 s` 就是这条 `None` 的外部读数。

### 一处需要更正的措辞（§69.9）

`end_saves`（`lm.rs:6677`，要求 `slot_blocks == 0`）在**我们的 paged 形状下恒假**（`slot_blocks =
exec.kv_slot_blocks()`，262144-token 的 slot 当然是分块的），所以"链尾保存"这条路从来就不通——
**能通的只有 prompt 的 spaced save 这一条**，也就是上面两个闸门管的那条。§69.9 说"这一版 argv 没有产出
state"是对的，但原因不是 argv 缺能力，而是**槽配额与 stride 把它关在门外**。

### 由此 f14 的三臂（每臂独立空 tier，否则后一臂会读到前一臂的 state 而假命中）

| 臂 | `--prefix-cache-states` | `--conv-disk-state-stride` | `--conv-state-cache-mib` | 需求 vs 配额 | pinned RAM |
| --- | --- | --- | --- | --- | --- |
| a | 24（现产值） | 8（默认） | 2048 | 40 需求 / 12 槽 ⇒ 必失配 | 2.7 GiB |
| b | 256 | 0（每点都留） | 16384 | 4×32=128 / 128 槽 ⇒ 刚好 | ~28.3 GiB |
| c | 128 | 4 | 4096 | 4×8=32 / 64 槽 ⇒ 有余 | ~14.5 GiB |

判据顺序：`hydrate_lines`（plan 是否开火，第一个事实）→ 暖 `ttft`（3-7 s = state 复活，230+ s = 整窗冷算）→
`RESULT cold=k/4` 与它的 tg 列（**pinned 池变大不许伤解码**）→ `states_new/blocks_new/du`。
b 中 a 不中 ⇒ 满窗暖复活是一票配置；b 也不中 ⇒ 闸门在"字节数匹配 `conv_state_size`"之前，是代码问题。

## §69.12 · f13 把 NVFP4 的 4 卡账算平：prefill 全胜、decode 全负，而负因是驻留命中率而非反量化算力（2026-12-06 23:30–00:40 CST，4 卡，两臂各一 boot × 两 pass）

配对条件严格：同 `bin-ws.new`（sha `a31f20ec`）、同 argv（含 staging 三件套 + `--prefill-chunk 4096`）、
同 pinned profile（`/data/work/profiles/r5pair.bin`）、**各自空 tier**、每臂一个 boot、每 boot 两 pass 取中位。
两臂 `err=0`、`xid` 13→13（无新内核错误）。

### 单行窗带（`r5ktg.py cross`）

| 窗带 | pp tok/s ud→nvf | 差 | tg tok/s ud→nvf | 差 |
| --- | --- | --- | --- | --- |
| 2.9K | 725 → 780 | **+7.6 %** | 49.0 → 39.6 | −19.2 % |
| 11.5K | 1193 → 1202 | +0.8 % | 50.5 → 43.9 | −13.1 % |
| 28K | 1338 → 1466 | **+9.6 %** | 47.2 → 38.0 | −19.5 % |
| 46K | 1350 → 1527 | **+13.1 %** | 43.7 → 35.0 | −20.0 % |
| 90K | 1262 → 1380 | **+9.4 %** | 30.7 → 25.8 | −16.0 % |

- **prefill 红利在 4 卡存活**（5/5 胜，深窗带全部 ≥ +9 %）⇒ 再次坐实"NVFP4 的 prefill 劣势是接线问题
  （scaled 栈被挡在 fused expert op 之外），不是 sm_70 缺 FP4 MMA"。
- **解码税在 4 卡变重，且不再随深度收敛**：2 卡是"浅窗 −10~−15 %、90K 只 −3.5 %"，4 卡是
  "浅窗 −13 %、46K −20 %、90K −16 %"。**2 卡那条"深窗就追平"的外推在 4 卡不成立，不能拿它给生产背书。**

### 日常档的并发聚合（`aggarm`，4×131072 冷入 + C1/C2/C4）

| 并发 | ud agg | nvf agg | 差 | ud 每流 | nvf 每流 |
| --- | --- | --- | --- | --- | --- |
| C1 | 36.49 | 29.24 | −19.9 % | 36.49 | 29.24 |
| C2 | 67.53 | 55.88 | −17.2 % | 34.19 / 33.34 | 27.96 / 27.92 |
| C4 | **110.62** | **93.27** | **−15.7 %** | 27.24–28.09 | 22.86–23.71 |

- **两臂的并发扩展都是真乘算**：ud C4/C1 = **3.03×**、nvf = **3.19×**，且 C4 内四条流几乎完全均匀
  （ud 27.24–28.09，nvf 22.86–23.71）。⇒ 早前"123K C4 聚合 3.7 vs 15.3"那种一条快道吃尽其它饿死的形状，
  在这个 argv 下**已经不存在**；剩下的差距是绝对速率，不是调度公平性。
- 冷入 prefill 也是 nvf 快：4 条 warm 阶段 ud 103.3/110.4/164.9/165.3 s，nvf 93.9/101.3/156.6/157.1 s（**+5~+10 %**）。
- 满窗交付：nvf `FULLWINDOW-PASS 4/4`（prompt+gen 边到 262144，边对齐），ud 那臂 `held_edge 3/4`
  （一条 `finish=stop`）⇒ **4 路满窗这一档 NVFP4 不比 UD 差**。

### 差距的根源：驻留命中率，不是算力（这是"能不能优化"的答案）

同机同 argv，两个 boot 的显存/命中账：

| | UD boot | NVFP4 boot |
| --- | --- | --- |
| `expert cache layers=49 slots=` | 11130 | **12320（+10.7 %）** |
| `expert cache gib` | 32.28 | 31.75 |
| `hit_rate` 观测区间 | **0.936–0.949** | **0.463–0.581** |
| `GB/token`（C4） | 6.29（dense 74 %） | **6.70（dense 78 %）** |
| `dev GB/s`（C4） | 732.9 | 696.0 |

**格式该给的容量红利给了**（更少 GiB 买到多 10.7 % 的槽），但多出来的槽没换成命中，反而掉一半，
同时每 token 多搬 6.5 % 字节、设备带宽利用率还更低。三条一起看就把"sm_70 反量化算力天花板"排除了——
**算力天花板只会让时间变长，不会让字节数变多、命中率变低**。这是路径/策略问题：

- `hit_rate` 是单一计数点的 `hits/(hits+misses)`（`src/residency/policy.rs:314/336`），两臂同口径，不是统计错觉；
- 画像文件只有 `STRP` v1 + 专家数校验（`src/residency/experts.rs:1869` 仅在专家数不符时拒绝加载），
  **没有格式域**，所以同一份画像同时喂了两臂——它是在 UD 布局上学的；
- `GB/token` 上升 + dense 份额从 74 % 到 78 %，指向 MoE 段的取数形态变了（fused 整专家取 / staging 往返），
  而不是每 token 计算量变了。

⇒ **能优化，靶子明确**：`eval/f15.sh` 用三个单变量 boot 分离 fused op、staging、画像各自对驻留的影响
（判据：哪个撤掉后 `hit_rate` 回到 0.85 以上，且 tg 随之回升）。在这一点定死之前，**NVFP4 不进生产**。

### 顺带结掉的一条

暖复活在**两臂上都失败**（ud 249–291 s、nvf 232–276 s，`conv tier: hydrate` 均 0 次），而 f13 的 tier 是空的
⇒ §69.11 的两个闸门（spaced 槽配额、`--conv-disk-state-stride`）与量化格式无关，f14 是纯配置实验。

## §69.13 · f14 的基线臂把归因翻回来：生产 argv 下 hydrate **是**工作的，慢在读回；f13 的 hydrate=0 是自己的试验旗标（2026-12-06 00:39–00:55 CST，4 卡，臂 a）

臂 a 用的就是生产 argv（`--prefix-cache-states 24`、stride 默认 8、`--conv-state-cache-mib 2048`），空 tier，
同一个免标定夹具，跑出来的东西和 f13 完全两样：

```
fullwindow rc=0
   warm 0 ok=True ptok=261636 ttft=139.12
   warm 1 ok=True ptok=261636 ttft=214.56
   warm 2 ok=True ptok=261636 ttft=251.88
   warm 3 ok=True ptok=261636 ttft=252.48
hydrate_lines=34  gate_expired=0  hydrated=2
states_new=37 blocks_new=15479 du=24G
ptok=261636 cached=261632     <- 四条全是这个数：99.998 % 命中
```

`cached_tokens=261632`（差 4 个 token，正是 gen 吸收的那 4 个）和 `hydrate_lines=34` 一起说明：**复活路径
开着，state 也回来了**。所以 §69.9/§69.11 里"整窗重算"那件事**不是生产的病**，而是 f13/f10 那条 lane 带的
试验旗标造成的：f13 两臂都带 `--prefill-keep-cache 0`，而它其实是 `lend_keep`
（`src/cli/serve.rs:1180` `lend_keep: prefill_keep_cache.iter().map(|m| m << 20)`，即"prompt 步允许把多少
专家显存借给 KV"）——**设 0 = 把专家缓存整个借出去**，§69.11 需要 `slot_blocks`/形状稳定才成立的 hydrate
plan 自然开不了火。两臂同样受伤，所以它不影响 f13 的 ud/nvf 配对（§69.12 的结论仍然成立），但它必须记在案：
**带 staging 试验旗标的臂，不能拿来读暖复活。**

### 于是真正的把手换了一根：读回带宽，不是槽位配额

命中之后的墙钟仍是 139–252 s，而一次整窗冷算是 249–291 s ⇒ **现在的红利只有 ~35–50 %，且四条链排队时越排越慢**
（139 → 215 → 252 → 252）。机制在两个默认值上：

- `--conv-disk-hydrate-budget`（`src/cli/serve.rs:1598`，默认 **256**）：每次 placement 最多上传 256 个 block，
  一条满窗链是 4088 个 block ⇒ 至少 ~16 次尝试才搬完，而"其余的在后续步里流式上传、与解码窗并行"
  （D1 的设计初衷就是不阻塞引擎步）——**代价就是把复活摊到了十几个窗里**。
- `--conv-disk-verify-threads`（默认 **8**）：4 条链同时复活时抢同一批校验线程。

盘上量也对得上：臂 a 的 tier 是 24 GiB（37 states + 15479 blocks），按此前实测的 conv-tier 刷盘 ~71 MiB/s，
读回一窗就是分钟级——**这就是 warm ttft 的地板**。

所以顺序变成：**先扩读回（budget / verify 线程），再谈槽位与 stride**（槽位只决定"能复活的深度有多好"，
读回速度决定"复活到底值不值"）。f14 的 b（256 槽/stride 0/16 GiB cache）与 c（128/4/4 GiB）两臂照跑，
用来读"更多更深的 state 会不会把 ttft 的地板再压低"；新增 **f16** 扫 `--conv-disk-hydrate-budget`
（1024 / 0=一次性传完）与 `--conv-disk-verify-threads`，它才是直接把手。

### 纪律补充

**任何"暖复活"结论只能在纯生产 argv 上取**。带 `--prefill-keep-cache` / `--prefill-staging-reuse` /
`--prefill-chunk` 的臂只能用来读 prefill 速率与格式对比（f13 的用途），不能用来读 hydrate 与 cached_tokens。

## §69.14 · 更正 §69.13：夹具的 `warm` 行是"预热投放"，真正的并发复活只要 0.05–4.9 s（时间轴对齐，2026-12-06 00:39–01:11 CST）

§69.13 把 `warm 0..3 ttft=139/215/252/252 s` 读成了"复活墙钟"。**读错了。** `eval/fullwindow.py` 有
两个阶段（`:338/:377` 的 warm 循环与 `:403` 的并发 fire 线程组）：`warm i` 是**每条链在本 boot 的第一次
投放**（串行、必然是冷算），随后才是同刻并发的 C4。把日志时间轴对齐就清楚了（臂 a）：

```
16:42:58 cached=0      queue=0.87ms   pf=139.12s  s=139.17   <- warm-up 链0（冷算）
16:46:33 cached=0      queue=0.69ms   pf=214.56s  s=214.61   <- warm-up 链1
16:50:45 cached=0      queue=0.68ms   pf=251.88s  s=251.92   <- warm-up 链2
16:54:58 cached=0      queue=0.67ms   pf=252.48s  s=252.53   <- warm-up 链3
16:55:02 conv tier: hydrated blocks=4088 tokens=261632        <- 两条链从盘复活完成
16:55:03 conv tier: hydrated blocks=4088 tokens=261632
16:55:20 cached=261632 queue=4919ms   pf=0.208s  s=17.16 tg=23.53   <- C4 fire 链0
16:55:22 cached=261632 queue=54ms     pf=0.219s  s=24.63 tg=20.77
16:55:23 cached=261632 queue=279ms    pf=0.187s  s=24.51 tg=20.84
16:55:24 cached=261632 queue=4074ms   pf=0.195s  s=21.73 tg=23.54
```

**四条满窗在同刻一起复活，`prefill_seconds≈0.2 s`，排队 0.05–4.9 s，整条请求（含 508 token 解码）17–25 s，
并发解码 20.8–23.5 tok/s/流（聚合 ≈ 86–92）**。所以 §69.13 的推论作废：**读回不是墙**——
盘→显存的实测速率是 256 MB / 60–67 ms ≈ **3.9–4.2 GB/s**（`hydrate upload` 行），一窗 4088 block / 2 GiB
在 3–4 s 内传完，`--conv-disk-hydrate-budget 256` 的 16 次尝试只花掉这几秒。f16 原设计（扫 budget 与
verify 线程）因此取消。

臂 b（`--prefix-cache-states 256 --conv-disk-state-stride 0 --conv-state-cache-mib 16384`）的对照同样干净：

```
17:11:27..28  cached=261632  queue=6.9/200/203/436ms  pf≈0.20s  s≈22.0s  tg=23.2-23.4   hydrated n=0
```

`hydrated n=0` ⇒ 四条链**全部从 RAM 的 256 槽直接续上**，一个字节都没读盘；排队 0.007–0.44 s，比臂 a 的
0.05–4.9 s 好一个量级。这就是**槽位与 stride 票的真实定价**：买的是"复活的排队尾"（4.9 s → 0.44 s）和
`FULLWINDOW-PASS 4/4` 的边对齐（臂 a 是 `held_edge 3/4`），**不是** tg（20.8–23.5 vs 23.2–23.4，同噪声带）。
RAM 代价 28.35 GiB pinned（`saved prefix-cache states ... states=256 gib=28.35`），
`memfree` 从 309 GiB 掉到 284.7 GiB 一档，安全。**结论：槽位票按"稳定 4/4 边 + 去掉 4 s 排队尾"采纳，
按 128 槽（臂 c，14.18 GiB pinned）取性价比点，256 是上限而非目标。**

### 还剩一格真正裁决生产的空白

已知：h15（`bin-hgate` + 满的 prod tier + 生产 argv）的 **fire 行 cached=0**（复活失败）；
f14-a/b（`bin-ws.new` + **空** tier + 生产 argv）的 fire 行 cached=261632（复活成功）。
**两个变量同时变了**，所以"生产二进制不能复活"和"满盘/trim 才是原因"都还没被分开。f12b 原本要做的二分
被我在 §69.11 之后误当作已解决——现在把它捡回来，只跑那一格：

- **f16 = `bin-hgate` + 空 tier + 生产 argv**（其余与 f14-a 逐字相同）。
  - 复活成功 ⇒ 二进制无罪，**满盘/trim 才是生产的病灶**：修法是把 tier 卫生（cap、foreign、trim 顺序）
    或"预热即落盘"补上，不必换生产二进制。
  - 复活失败 ⇒ **现网 `bin-hgate` 在本形状下存不出可复活的 state**，而 `bin-ws.new` 可以 ⇒ 生产必须换
    二进制，这是一票必须走三门禁的重大变更。

判据同 f14：fire 行的 `cached_tokens`/`prefill_seconds`/`queue_ms` 三列 + `hydrated` 次数 + `RESULT` 边对齐。

## §69.15 · f16 裁决：`bin-hgate` 在空 tier 上一样能复活——生产病灶是满盘/卫生，不是二进制（2026-12-06 01:30–01:45 CST，4 卡，单 boot）

f16 = `bin-hgate`(cef791e0) + 空 tier(`/data/cache/conv-tier-f16h`) + 生产 argv 逐字，控制组 f14-a(`bin-ws.new` 同形状)。

```
01:30:35  conv tier: live 0 blocks 0 states 0.0 GiB (0 missing, 0 foreign ..., 0 stranded), restore on
01:44:34  hydrate upload blocks=256 upload_ms=56 ×32 ... blocks=248 upload_ms=48 pending=false
01:44:38  conv tier: hydrated blocks=4088 tokens=261632          <- 4/4 链全部从盘复活
          REWRITE x4  cached=261632  queue=46/52/4804/5280 ms  pf≈0.17-0.30 s  tg=20.4-23.5
          FULLWINDOW-FAIL held_edge 3/4 edge=262144 - 1: finish=stop not length
```

**三个结论**

1. **二进制无罪**。同一空 tier、同一夹具、同一 argv：`bin-hgate` 的 fire 行 `cached=261632`，与 f14-a 的 `bin-ws.new` 同型（排队尾同为 4.8–5.3 s 一档）。生产必须复活 ⇒ **不需要换二进制**，也就不必为复活这一票走三门禁。
2. **生产病灶定位到 tier 侧**。h15（`bin-hgate` + 满的 prod tier）boot 自述：`37 blocks 4628 states 512.0 GiB ... 29 foreign entries 3.2 GiB held to the cap`——**states 单项就压满 512 GiB 名义上限**，其中 3.2 GiB 是外来条目被 held。盘无空位时新链 state 的落盘/裁剪路径与"held to the cap"的交互，是 fire 行 `cached=0` 的唯一残留候选（f14-a 空盘 ⇒ 成功、f16 空盘 ⇒ 成功、h15 满盘 ⇒ 失败，binary 已被 f16 排除）。修法方向：cap 记账（foreign 是否占额度）、state 与 block 的 trim 顺序、"预热即落盘"。**下一格实验 = `bin-hgate` + 生产 tier 副本（预置满盘）单臂**，把"满盘"从"格式/权重"里剥出来。
3. **`finish=stop not length` 在两个二进制上各出现一次**（f14-a 与 f16 同型），而 f14-b（256 槽/stride 0，hydrated n=0，纯 RAM 读回）两臂 `PASS 4/4`。⇒ 该异常与二进制无关，**与"是否走盘读回"相关**：盘复活链里有 1/4 条流提前吐 stop。它是数值边（tie-break）还是 state 保真度问题未裁决——挂在"盘复活保真度"票下，二开前先做一次 bitwise 对照（同 prompt、空盘、同 boot 逐字重放）。

**顺带**：hydrate 读回带宽复现 §69.14 的账——32 次 upload×256 block ≈ 4088 block，`upload_ms` 中位 55–56 ms ⇒ ~4.1 GB/s，一链 3–4 s，与排队尾 4.8–5.3 s 同量级，自洽。

**对生产配置的直接含义**：`--conv-disk-gib 512` 下 states 已吃满名义额度；要么扩额度（盘 6.4 T，有余地），要么加"state 优先于 block 的 LRU/trim"纪律，要么把 foreign entries 从额度记账里摘出去。三选一前先用满盘副本臂把机制钉死。

## §69.16 · f15 钉死 NVFP4 驻留把手：`nvfp4_stage` 的"借槽+staging"交互（2026-12-06 01:45–02:01 CST，4 卡，三 boot 阶梯）

三臂 = f13-nvf 逐字减一个变量（`bin-ws.new`，`slots≈12.1-12.3k / 31.75 GiB` 三臂相同）：

| 臂 | 改动 | hit_rate ×2 | tg c20k/c33k/c64k | pp c20k |
|---|---|---|---|---|
| f13-nvf | 默认全开 | **0.463–0.581** | 38.0 / — / 25.8 | ~660 |
| **nf** | `FUSED=0` | **0.851 / 0.875** | **50.2 / 43.1 / 31.9** | 658.3 |
| **ns** | `STAGE=0`（FUSED=1） | **0.871 / 0.874** | 43.7 / 43.3 / 31.1 | 660.0 |
| np | 剥 profile | 0.468 / 0.505 | 37.4 / 36.2 / 27.1 | **1464**（冷 prefill 2.2×） |

**机制**：`nvfp4_stage()`（`experts.rs:65`，默认=1）允许 scaled cache"把自己的槽借给长 prompt"（`:54`）并参与 staging（`:1090/:2038/:3969`：`!scaled || nvfp4_stage()`）。`nvfp4_fused()`（`:74`）只在 `FUSED=1` 时点亮 scale 池。nf 让 `scaled && fused` 短路失效，ns 直接把 stage 关掉——**两臂殊途同归地关掉了同一个交互：NVFP4 的 staging/借槽路径**。默认组合（fused+stage+profile 全开）才是病灶；np 证明 profile 不背 hit_rate 的锅（仍 0.47），只背冷 pp 的锅（剥掉 pp ×2.2）。

**结论**
1. §69.12 的"pool 更大、命中率腰斩"裁决为**策略 bug**：`LEGION_NVFP4_STAGE=0`（或 `FUSED=0`）单 env 即可把命中率带回 0.85+。
2. tg 回到 ud 的 ~92–106%（单 pass 噪声带内；ns c20k 43.7 vs ud 47.2 差 −7%，nf c20k 50.2 ≥ ud）。**NVFP4 不再是"只有容量红利"**。
3. 代价核查：`FUSED=0` 回退 `mul_mat_id` 反量化路，pp 持平（658）——fused 的算力红利本来就没兑现，关掉无损。`STAGE=0` 关掉"长 prompt 借专家槽"，深窗 KV 从哪来需在 fullwindow 形状复测（f15 只跑阶梯）。
4. 下一票：nvf + `STAGE=0` vs ud 的 4 卡配对（5 带 ×2 pass ×2 boot）+ 三门禁（env 改数值路径，非 bitwise 宣称）。若过门，生产 NVFP4 = `LEGION_NVFP4_CACHE=1 + LEGION_NVFP4_STAGE=0`（比 `FUSED=0` 更贴"最小改动"，与 fused 内核保留与否正交）。

## §69.17 · f10-ws0 把"窗不成形"钉到 veto 计数：风暴期 80 % 的步在 veto_prefilling，形状再 veto 掉其余（2026-12-06 02:02–02:22 CST，4 卡）

ws0 = `bin-ws.new` 纯生产形状 + `--stage-graph-stats`（两个 share env 都不设），boot 95 s 采样：

```
formation BOOT  n=95s  prefilling=76  lend=0  cache=0  geom=0  shape=446  formed=3  single=484  maxdec=4
decode steps n=29  rows{1:29}  per-row tg med=36.4   streams at once mean=1.00
engine wall = 1532 s prefill + 891 s decode-attn against 1138 s elapsed
```

**三条硬事实**

1. **`lend=0`**——在纯生产 argv 的 4 卡形状下，§69.16 那个"借槽"交互**根本不出现在窗形成的否决里**。rider 病根不是 lend（至少在风暴臂里不是）。
2. 否决的主导项是 **`veto_prefilling`（76/95 s，逐秒计数）**，其次是 **`veto_shape`（446 步）**；`formed` 只有 3、`single_seq_steps` 484。⇒ 风暴期窗起不来的机制是"**有行在 prefill 就不成窗** + 单行步"，与 S66 的"快道独占"同型；`rows{1:29}` 与 `streams=1.00` 完全对上。
3. **墙钟透支**：prefill+decode 的服务时间合计 2423 s > 墙钟 1138 s，说明两类工作在时间片上互斥推进（不是并行损耗），压 prefill 并发/时长会直接买回 decode 带——这是"冷风暴整形"票的第一手定量依据。

**推论（决定二开刀口的形状）**：修法不在 `can_lend`，而在**成窗谓词**——(a) `veto_prefilling` 在"prompt 行已有可用 micro-chunk 间隙"时放行多行窗；(b) `veto_shape` 的 446 步是什么形状不合（graph 缓存 key 还是 subgroup 几何）需要一次带 `--stage-graph-stats` 明细的 boot 定位。ws45（每步用 45 % 墙钟买 rider rounds）是对 (a) 的旁路近似：若它能把 others-tg 抬起来而聚合净赚，说明轮转的价值大于成窗本身。

## §69.18 · `--moe-kernel fused` 判负：UD decode 不走融合算子是设计（作者 #798 已定价），不是漏掉的免费速度（2026-12-06 15:30–15:36 CST，dev 卡 2/5，四 boot A/B/A/B）

**动机**：生产 boot（12-06 14:18，4 卡）的 470 条 `decode step timing` **全部 rows=1**（437 条 verify=true），即每步 1-3 token；而 `fused_moe()`（`src/model/core.rs:2090-2096`）在 `Auto` 下只有 `n >= MOE_FFN_MIN_TOKENS = 64`（`:482`）才点亮融合专家算子。形状与 R5n 那次"静默路径排除"一模一样，所以值得一次纯 config 判别臂：强制它（`LEGION_MOE_KERNEL=fused`）到底赚不赚。

**认证先于结论**（臂必须真的不同路）：新日志点 `SMALL_SEEN`（`core.rs:5589-5602`，仅 `on && n < 64` 时每进程打一行）——

```
A / A2 (auto)  -> 只有 "weight pairs read as one matrix: 1 by small steps, 0 by prompt steps"（与臂无关的 dense joined 计数，四 boot 同串）
B / B2 (fused) -> "expert fused: a small step on the fused expert op (auto would take ggml's path) layer=0 tokens=2 scaled=false min=64"
```

两臂 decode 步全部 rows=1（A 9、A2 9、B 12、B2 5 条采样，无一行多行），所以"融合算子在小步上跑没跑"与"窗里有几行"这两个变量在本臂里被分离干净。

**四臂数据**（`/data/work/logs/moekern/`，夹具 `eval/moekern-lane.sh`：ctx 32768、KV_VRAM 32768、KV_HOST 262144、独立 conv-tier、port 8096、loopback）

| 臂 | 单流 2.2K tg | 4×12.8K 聚合 tg（第 1/2 轮） | pp（单流 2.2K） | decode 步 step_ms 中位 | `decode_model_gb` | `decode_model_gb_s` | roofline % |
|---|---|---|---|---|---|---|---|
| A  auto  | **32.02** | 24.12 / **60.84** | **433.2** | **51.2 / 44.7** | 6.33 / 6.02 | **129.7 / 122.6** | **12.2 / 12.3** |
| B  fused | **11.71** | 22.91 / 22.17 | **190.4** | **156.4 / 143.1** | 5.53 / 5.53 | **35.0 / 35.6** | **3.7 / 3.7** |

（step_ms 中位取各 boot 全部 rows=1 的 decode 步；tg/pp 为夹具直读。）

**结论：判负，且负得干净。** tg 单流 −62 %（32.0/36.2 → 11.7/12.5，两 boot 一致）、4 路并发 −72 %（第二轮 60.8/52.9 → 22.2/25.2）、pp ×0.43。fused 臂两个 boot 高度一致（11.71/12.54、22.91/22.17），而 auto 臂第一轮 c11k_x4 的 24.12 受 host 侧干扰（与 A2 的 60.84/52.93 差 2.3×），但**方向判定不受这个干扰影响**：fused 从未在任何一格里接近 auto 的下界。

**机制归因（源码，不是猜测）**

1. `MoeKernel::Fused` 的语义是 "wherever it supports the weights, **read in place if not staged**"（`core.rs:478`），落到代码是 `place_ok = fused == Some(Fused) || !refs.up.is_host()`（`:5815`）与强制的 in-place 分支（`:5634`）——即**主动放弃专家 staging，让内核顺着链路就地读 host 专家**。
2. 字节账印证：fused 臂被记账的 host 字节反而**变少**（`dec_exp_host_gb` 0.90/0.35 → 0.30/0.26），因为就地读绕开了 staging memcpy 的计数器。所以 fused 臂的 `decode_link_gb_s`（2.0/1.6 vs 16.9/12.2）**不是链路带宽测量**，只是"被记账字节 ÷ 步时"，别引用成带宽证据；能用的是 step_ms 与 `decode_model_gb_s`。
3. 真正的判负证据是**每步 3.2× 的步时放大**（51.2/44.7 → 156.4/143.1 ms）而 `roofline` 从 12 % 掉到 3.7 %：不是把带宽用满了变慢，是把一个 1-2 token 的小批次交给为大批次设计的融合内核，暴露的访存延迟没法被 ILP 掩盖。作者在 `:5818-5820` 的原文就把这件事定过价——"the fused op is **slower for 1-3 tokens** (#798)"——`MOE_FFN_MIN_TOKENS = 64` 正是这条定价的守卫，不是遗漏。
4. pp 同时减半说明 prompt 侧也没赚到：融合内核在 sm_70 只有 Volta `m8n8k4`，就地 host 读比 `mul_mat_id` 的 MMVQ 更不值。

**顺带否掉一条我自己的推测**：曾怀疑"64 门在 4 卡/多行窗下亏钱"。作者侧的反证是 `--spec-k 2` 把 C=1 从 58 抬到 61 tok/s（多行 verify 本身并不切换到融合算子），本臂的直接证据是**即使强制切换也只有净亏**。⇒ "加行=加算力"这条路在 UD 上不会因为换专家内核而成立，它仍然归 §15.2 / §69.17 的成窗谓词。

**队列影响**

- 关闭挂账项"`--moe-kernel` 判别臂"。生产保持默认 `Auto`，**不加任何旗标**；`bin-moe.log.new` 与 `lane.env.moekern` 可留作该内核路径的自证工具，但不再排产。
- 保留成果：`core.rs` 的 `SMALL_SEEN` 自证日志行（后续任何"小步是否走到某内核"的臂都要靠它，否则两臂在计时列里长得一模一样）。
- 夹具纪律追加一条：手写 boot 必须 `env CUDA_VISIBLE_DEVICES=…`（lane 脚本第 296 行已有），否则 `--gpus 2` 会抢生产的 0/1，且一个"回 /health 但没有 model loaded"的空 boot 会跑出 tg 150 tok/0.9 s 这种 2× 假胜利——`moekern-lane.sh` 现在对这种 boot 直接拒绝。

## §69.19 · 生产 14:18 boot 的"聚合低"定案为**流量串行**：`veto_shape` 用加法恒等式闭合（不需要新 boot），而 `rows` 在不同日志线里不是同一个意思（2026-12-06 15:0x–15:5x CST，只读日志+源码 + dev 探针一臂）

**一手账本**（`tools/ac922/prodbill.py logs/legion-4-20261206-141859.log`，4 卡 0/1/3/4，boot 至取数时 5862 s）

| 项 | 值 | 读法 |
|---|---|---|
| 请求 / 墙钟 | 69 / 5862 s | 真实 agent 流量 |
| 采样窗 | 4145（**4142 whole-step + 3 piped**） | 生产几乎不走 pipelined 路径 |
| `seqs` 直方图 | **seqs=1: 4145（100.0 %）** | 同刻只有一条流在解码 |
| `decode step timing` rows | 4142 条全部 **rows=1** | 见下方语义修正：这一行的 rows **就是序列数** |
| 忙时聚合 / 全墙聚合 | **78.9** / 28.6 tok/s | 28.6 = 78.9 × 36 % 占空比（decode band 2128 s / wall 5862 s） |
| 时间加权并发流 | **1.00** | 与 seqs=1 100 % 自洽 |
| 0-8K 档 | n=65，**tg 79.8 / pp 177 / drafting** | 官方 4 卡锚点 79-101 的下沿 |
| bytes / 窗 | dense 4.676 GB（**92.6 %**）、exp_dev 5.3 %、exp_host 1.3 %、kv 0.9 % | 短窗是 dense 地板，专家几乎全驻 |
| roofline / link | p50 **20.0 %** / 1.7 GB/s | 连带宽都没用满 ⇒ 短窗瓶颈是每步固定开销与算力，不是搬运 |
| 准入 | queue_ms p50 **0.9 ms**、p90 4.7 ms | 从没排过队 |
| 请求区间自算 | in-flight ≥ 2 累计 **1.3 s / 5018 s**（0.03 %） | 流量本质是串行的 |

**formation 求和**（该 boot 2123 个采样窗，`grep -a "decode window formation" | 求和`）

```
veto_prefilling=2  veto_lend=0  veto_cache=0  veto_geometry=0  veto_shape=66235
formed=2  starved_seq_steps=66237
```

**§69.17 推论 (b) 结案**（源码 + 上面那行算术，**不需要**再开一次带 `--stage-graph-stats` 明细的 boot）

1. `groups_of(n, G, m) = min(G, n / max(m,1))`，**m=1 时即 `min(G, n)`**（`src/engine/lm/pipe.rs:112-116`）⇒ 生产 `min-group 1` 下任何 `n>=2` 都 groupable，`subgroup_steps` 恒为 0。
2. `formation_note` 只有两条路能加 `shape`（`:192-218`）：(i) `!formed && no_prompt && no_lend && veto==None`（`:212`）；(ii) `formed && !groupable`（`:216-217`）。路 (i) **不可达**——`can = prefilling.is_empty() && !self.lent && exec.can_pipe()`（`:251`），在 no_prompt ∧ no_lend 成立时 `can` 为假只能是 `can_pipe()` 为假，而 `can_pipe` 为假必留下 `pipe_veto()` 的 `Some(_)`（`src/model/core/exec/pipe.rs:178` / `:188`，四项一一对应）⇒ 记到 `geometry`（`:211`），不记 `shape`。
3. ∴ 生产的 66235 全部来自路 (ii)，语义是"**窗本可以起，但等待集合只有一条序列**"。它与 `starved = shape + prefilling = 66235 + 2 = 66237` 精确吻合（每个 shape 步计 `waiting=1`）。⇒ 这是**负载事实**，不是调度缺陷，也不是 lend/rider。
4. 口径注意：生产件 `bin-hgate`（git 66c6295）比当前树旧，**没有** `single_seq_steps` / `subgroup_steps` / `max_decoding` 三列（#51 follow-up 2 才加：字段 `pipe.rs:164/167/169`，日志位 `:232-234`），所以旧 boot 的闭合只能靠 starved 的加法恒等式，不能靠 `max_decoding`。新件（`bin-moe.log.new` = 23b741a1 + SMALL_SEEN）三列齐全——探针里它给出的 `max_decoding=4`，就是 x4 臂真有四条流在解码的自证。

**方法论修正（写进纪律，否则下一个 boot 一定误读）**

| 字段 | `decode step timing`（`lm.rs:9757`） | `piped round timing`（`pipe.rs:409`） |
|---|---|---|
| `rows` | **`decoding.len()` = 序列数** | **`seqs * n_tok` = 序列数 ×（1+草稿行数）** |
| `seqs` | 无此字段（整步即全批，`rows` 已是序列数） | 该 round 所在组内的序列数 |
| `decode_rows`（第三条线 `step timing`，`lm.rs:9710`） | — | **又一个乘过草稿的形状**：`decoding.len() * plan.n_tok` |

- ⇒ "rows=1" 在两条线上含义不同；且 piped 线的 `rows=2/3` 可以完全是**单序列的草稿行**。判断"到底有没有批"必须三件一起读：prodbill 的 `seqs` 直方图 + piped 行数 + 请求区间重叠（`eval/overlap.py`）。只看 `rows` 会把 §69.19 的 dev 探针读成"批了 3 行"，而它其实是 1 条序列 + 1~2 行 MTP 草稿（`n_tok = rows/seqs`，本机取 2 或 3，随草稿长度变）。
- `step_piped` 只在**没有 prompt 在读时**成窗（`pipe.rs:251` 的 `prefilling.is_empty()`）⇒ "冷风暴期不成窗"是设计，不是 bug；要买并发就得压冷行的并发进入（层 0 风暴整形票的机制根据）。

**dev 探针：人造重叠下窗确实成形（15:48–15:50，卡 2/5，port 8097，`eval/tworow-probe.sh`，产物 `/data/work/logs/tworow/`）**

| 臂 | piped 采样 | `seqs>=2` 占比 | 形状 (seqs,rows) | 各流 tg | 该臂聚合 |
|---|---|---|---|---|---|
| 8K × 2（冷入） | 21 | **0 %** | (1,2)×20 (1,3)×1 | **37.5 / 39.0** | 76.5 |
| 8K × 4 | 21 | **100 %** | (2,4)×11 (2,6)×10 | 23.3 / 30.0 / 24.2 / 29.8 | **107.3** |
| 40K × 2 | 12 | **0 %** | (1,3)×12 | 31.7 / 16.1 | 47.8 |

- boot 级：57 采样窗（3 whole + **54 piped**）、`seqs=1` 36 / `seqs=2` 21、时间加权并发 **2.25** 流、decode band 聚合 **61.9 tok/s**（同 boot 单流 tg 30.0 ⇒ **2.06×**）、roofline p50 26 %、link p50 45.4 GB/s。
- 7 条 formation 采样里 `veto_lend=0 veto_cache=0 veto_geometry=0` **全零** ⇒ 在 8K/40K 的人造并发下，§69.16 的"借槽"和 executor 几何都不是否决来源。40K 臂的 `seqs=1` 另有原因：两条请求各自 prefill 14.1 / 9.4 s，真解码重叠只剩末尾约 4 s，样本不足以判深窗形状（§69.20 用长解码臂补）。

**真正的形状发现：4 卡生产在 n≤4 时"每轮一条序列"**

`legion-lane.sh:226` 把 `--pipeline-groups` 设成**卡数**，而两处 `lane.env:10` 都是 `PIPE_MIN_GROUP=1`。`group_sizes(n,k)` 均匀切（`pipe.rs:118-124`），于是生产的窗形状是：

| 在解码序列 n | `groups_of=min(4,n)` | 组大小 | 一个 round 内序列数 | dev(groups=2) 对照 |
|---|---|---|---|---|
| 2 | 2 | [1,1] | **1** | 1 |
| 3 | 3 | [1,1,1] | **1** | — |
| 4 | 4 | [1,1,1,1] | **1** | **2**（[2,2]） |
| 7 | 4 | [2,2,2,1] | 2 | — |
| 8 | 4 | [2,2,2,2] | 2 | 4 |

- ⇒ dev 探针 x4 臂出现 `seqs=2` 是**卡数造成的形状差异**（groups=2 → [2,2]），不是"引擎会合批而生产不会"。生产 4 卡要等到 n≥7 才第一次出现两序列同轮。
- 上游对这两种形状的定价就写在 `DEFAULT_MIN_GROUP`（`pipe.rs:107`）的注释里（`:99-106`）：**2 V100** 上"两条序列拆两组"70 tok/s 对"一条整步带两行"75（整步赢 +7 %，因为一组一序列要付整轮固定开销：输入、launch、采样、每 stage 的专家缓存工作）；**4 V100 #752** 在 C=4 时 4 组各1 与 2 组各2 打平（**带 MTP 都是 110**；无 MTP 时整步 101 > 94）；C=3 时 3 组优于整步（95 对 79）。
- ⇒ `--pipeline-min-group` 在 4 卡上是**与 n 相关的取舍**（n=2 该整步、n=3 该 3 组、n=4 打平），静态值拿不到两头。这既解释了为什么定档停在 `groups 4 / min-group 1`（当时的对照在 C=4 打的），也把它从"配置遗留"升格为**二开形状位**：`groups_of` 按 n 选形。§69.20 的 mg1/mg2 双臂先在本机量 n=2/n=4 × 浅/深四格的真实差值。

**净结论**

1. 生产聚合 28.6 tok/s 的成因**定案**：流量串行（4142/4142 步 rows=1、in-flight≥2 占 0.03 %、queue p50 0.9 ms），不是成窗缺陷、不是 lend、不是带宽（roofline 20 %、link 1.7 GB/s）。busy 78.9 tok/s 才是引擎在该形状下的真实速率。
2. 人造并发下引擎是乘算的：dev 单流 30 → 2.25 流聚合 61.9（**2.06×**），8K×4 各流和 107.3。⇒ §54 / §74.3 那批"并发增益≈1×"的旧账应当按正确形状重测，但重测必须在**与生产同卡数**的车道上做，否则测的是 `groups_of` 的另一个分支。
3. 队列变化：rider/lend 议程（层 2）降为"仅深窗人造并发夹具内有效"；新增第一优先 = `groups_of` 的 n 自适应（二开，`pipe.rs:113`）+ §69.20 的 min-group 双臂实测；层 0 的 `--prefill-slots` 已在生产（=2），`--deterministic-gather-ms` / `--resident-window-starve` 仍待验。

## §69.20 · 4 卡形状阶梯把"整步"判负：min-group 1 对 2 是 **+13~18 %**、对整步是 **+54~67 %**，且 `subgroup_steps` 逐臂对上源码预测（2026-12-06 16:11–16:21 CST，4 卡 0/1/3/4，三 boot × 四批，`bin-moe.log.new` sha 30f07690）

**为什么必须在 4 卡量**：§69.19 的形状表说生产（`groups=4 / min-group=1`）在 n≤4 时**每轮只装一条序列**，而把两条流并进一个整步需要 `min-group>=2`。dev 卡 2/5 的 `--pipeline-groups` = 卡数 = 2，于是 C=4 时 mg1 与 mg2 **退化成同一个形状**（都切 [2,2]），那两格只能当噪声尺（实测差 0.8~1.0 %）；C=2 时 dev 的 mg1 是 [1,1]、mg2 是整步，所以 dev 只给出一半答案。真正的形状裁决只能在生产几何（groups=4）上做。

**四格**（`/data/work/logs/mg4card/`；`Σtg` = 各流 `timings.predicted_per_second` 之和，**已排除 prefill**；`agg` = 完成 token ÷ 批墙钟，含 prefill；`ptok` 为引擎实测）

| 臂（groups=4） | 1685 tok × 2 | 1685 tok × 4 | 21132 tok × 2 | 21132 tok × 4 |
|---|---|---|---|---|
| **min-group 1（现档）** | **Σtg 144.9**（71.0/73.9）agg 93.1 | **Σtg 237.4**（57.5~60.6）agg 222.9 | **Σtg 111.3**（48.2/63.1）agg 64.5 | **Σtg 200.7**（47.5~52.6）agg 162.9 |
| min-group 2（C=4 切 [2,2]） | Σtg 124.8（62.1/62.8）agg 87.4 | Σtg 201.2（49.5~51.5）agg 192.5 | Σtg 98.8（44.2/54.7）agg 60.7 | Σtg 171.4（41.7~43.9）agg 141.7 |
| min-group 4（永远整步） | Σtg 123.9（61.6/62.3）agg 86.9 | Σtg 142.3（35.4~35.8）agg 140.1 | Σtg 94.6（42.8/51.8）agg 59.0 | Σtg 129.9（31.0~33.2）agg 115.7 |

差额（四格依次 1685x2、1685x4、21132x2、21132x4）：**mg2 −13.9 % / −15.2 % / −11.2 % / −14.6 %**；**mg4 −14.5 % / −40.1 % / −15.0 % / −35.3 %**。

**机制自证**（formation 计数逐臂对上 `groups_of`，`src/engine/lm/pipe.rs:112-124`）

| 臂 | `max_decoding` | `formed` | `subgroup_steps` | `veto_shape` | 源码解释 |
|---|---|---|---|---|---|
| mg1 | 4 | 4 | **0** | 174 | `groups_of(n,4,1)=min(4,n)` ⇒ n≥2 必 groupable ⇒ `subgroup` 恒 0 |
| mg2 | 4 | 2 | **971** | 1081 | n=2,3 时 `groups_of<2` 记 `subgroup`；n=4 时切 [2,2] 故 `formed>0` |
| mg4 | 4 | **0** | **2277** | 2309 | `groups_of(4,4,4)=1` ⇒ 任何 n≤4 都不 groupable ⇒ 全程整步，`formed` 必为 0 |

⇒ 三档确实是三种形状，不是三个噪声水平；`mg2` 与 `mg4` 在 C=2 上几乎同值（124.8 vs 123.9）也对上：两者在 n=2 处都落到整步。

**读法**

1. **每组一序列的轮转在本机就是最优形状**，浅窗深窗、C=2 C=4 四个格子里 mg1 全胜。上游 `DEFAULT_MIN_GROUP` 注释里"两条流并进一个整步 75 > 拆两组 70"（2 V100）在 **4 卡 AC922 上是反的**：n=2 整步比轮转慢 14 %，n=4 整步慢 40 %。原因和 §69.18 同源——Volta 的每步成本随行数上升（多行 QSA 打分 + 每行独立的 gather/专家工作），而 `groups=4` 的轮转已经让 4 张卡各占一段流水、不需要靠"多行"去填流水线。
2. 红利随深度**不缩水**（浅 C=4 +18.0 %、深 C=4 +17.1 %）⇒ 这不是"浅窗才划算"的小账。
3. spread 1.01~1.31：**没有出现 §69.17 那种"一条快道 30、其余 0.3-4"的饥饿**（21K 深、4 流、异源未测）。⇒ "rider 病根"在本机至少不在 21K 带上，它的成立区间比 §69.17 当时写的更窄。
4. 夹具注意（诚实记账）：四条流共用同一段填充语料（只差 `Item %d`），所以路由几乎完全重合、前缀命中率最大化——这是对"共享读"**最有利**的形状，真实异源流量的红利应更小；且 `ptok` 标签是 25000、引擎实测 21132。§69.21 用 `coldstorm.py` 的 seeded 互异语料补这一格。
5. 非 bitwise 声明：min-group 改的是 batch 形状 ⇒ greedy 输出可变。本臂**只作形状裁决**，不构成质量结论；现档本来就是 1，故无需过门、也无需改动。

**队列影响**

- `--pipeline-min-group` 一票**结案**：生产保持 `groups 4 / min-group 1`，不动。此前"我们站在吃亏那一侧约 −7 %"的判断在 4 卡上**方向是反的**。
- §69.19 提的"二开形状位（`groups_of` 按 n 选形）"**取消**：n≥8 才会出现每组 2 序列，而 n≤4 的最优恰恰是每组 1 序列——静态 `min-group=1` 已经是本机最优，没有可争的中间态。
- 剩下的形状问题只在**更深的带**（123K/200K，KV 落 host-tier、`veto_lend` 才开始出现），交给 §69.21 的深窗双臂。

## §69.21 · 冷 storm 的 rider 病根钉死为 `veto_prefilling` 单一否决；`LEGION_DECODE_WALL_SHARE=45` 把 rider tg 抬 5×、spread 11.25→2.58，代价是 storm 墙钟 +19.5 %（2026-12-06 16:24–16:5x CST，4 卡 0/1/3/4，`bin-moe.log.new`，同 seed 同互异语料）

**实验设计**：`eval/deep123.sh` mg1 臂 = 基线（生产形状 `groups 4 / min-group 1 / prefill-slots 2`，fresh conv-tier）；`eval/stormws.sh` 两臂各 fresh boot + fresh tier，`CS_SEED=20261206`、`CS_IGNORE_EOS=1`、4×122880 冷入、gen 700：

| 臂 | 变量 | wall s | agg tok/s | tg（4 流） | spread | Σtg | 流秒/墙秒 |
|---|---|---|---|---|---|---|---|
| 基线 mg1（16:24） | 现档 | 341.3 | 8.2 | 2.62 / 3.46 / 6.24 / 29.48 | 11.25 | 41.8 | 605/341 = 1.77 |
| **ws45**（16:33） | +`DECODE_WALL_SHARE=45` | 408.0 | 6.9 | 13.07 / 13.27 / 13.68 / 33.66 | **2.58** | **73.7** | 178/408 = 0.44 |
| ps1（16:40） | `--prefill-slots 1`，ws=0 | 358.8 | 7.8 | 2.40 / 3.11 / 5.36 / 23.65 | 9.85 | 34.5 | 672/359 = 1.87 |

**一手机制账（ws45 臂）**

- `decode window formation` 37 样本：`formed=0` 贯穿全程；`veto_prefilling` 在风暴中段占 16/37，尾段全部转 `veto_shape` 且 `single_seq_steps==veto_shape`（加法恒等式 §69.19 路 (ii) ⇒ 每样本只剩 1 条解码行，其余已收工或仍在 prefill）。`veto_lend=0 veto_cache=0 veto_geometry=0` **全零**。
- ⇒ §69.17 的"rider 病根"最终裁决：**不是 lend、不是 shape、不是 geometry，是 `prefilling.is_empty()` 这一条否决单独挡死 pipelined 窗**（`src/engine/lm/pipe.rs:251`）。风暴期窗永远不成形，ws45 的红利与窗无关：它是 `wall_rounds`（`src/engine/lm.rs:9516`）在每个 prompt 步之后给在编行补跑 decode-only 轮，budget = `step_ms×45/55`（`lm.rs:11060`），风暴步 ~4.6 s ⇒ 每步最多 ~100 轮。
- 旁证缺口（记录在案）：`decode wall rounds` 行是 `tracing::debug!`，而过滤器默认 `info`（`src/cli/logging.rs:23`），本轮 0 条是**尺子没接**，不是轮次没跑；下一轮若采纳需带 `RUST_LOG` 复跑一次以正账（tg 主账不受影响）。

**读法（对照用户原则"PP 可适当让路"）**

1. ws45 把"一条快道 + 三条饿死"改成"四条都活着"：rider 下限 2.62→13.07（**+400 %**），快道 29.48→33.66（+14 %），Σtg **41.8→73.7（+76 %）**。多智能体场景的"同时在进"从此成立。
2. 代价在 PP 侧：风暴墙钟 341.3→408.0（**+19.5 %**）、全墙口径聚合 8.2→6.9（−16 %）。原因是轮次吃的是 prompt 步自己的预算外时间，prefill 串行链被拉长——与 f10 旧定价（`docs/ac922-decode-window-anatomy.md` §69.3.1：ws45 ≈ rider tg ~17、PP 墙钟 +82 %）同号、幅度更温和（本轮 +19.5 %，rider 13 vs 预测 17）。
3. "流秒/墙秒"从 1.77 掉到 0.44 是**好不是坏**：基线那 1.77 里大半是 rider 被拖长的低效寿命（700 token 要熬 112-267 s），ws45 侧同样的活只用 51-54 s 干完。
4. **ps1 判负**：`--prefill-slots 1` 没有兑现"步短了 veto_prefilling 的窗更早关闭"的预期——rider 依旧 2.4-5.4，Σtg 反而 34.5（−17 % vs 基线），wall +5.1 %。机制：槽数只是把 4 条冷入排得更散，每条的 prefill 总功不变，而解码行在更长的"单槽串行带"里等得更久。**风暴整形的正确把手是买轮次（ws），不是收槽（ps）**；现档 `--prefill-slots 2` 维持。

**裁决与后续**

- ws45 = **adopt-candidate**：方向与用户原则一致（PP 让路、聚合与公平优先），但 `wall_rounds` 非 bitwise（每轮共享步求和更少，`docs/debug-env.md` 明写"goes through the quality gates before adoption"）⇒ 落地前必须三门禁（`det3r.py`×3 自洽 + acc 哨兵 + NIAH），且量级上值得再扫一档 **ws20**（f10 预测 +25 % 墙钟的中间态，本机外推 ≈ Σtg +35~50 %、墙钟 +8~10 %）找甜点位。
- 挂账修正：**层 1 的"复活 1.01 s 定时器"票结案**——根因从来不是 tick，是 sidecar 的标量 SHA-256（`docs/ac922-revive-queue-1s.md`）；F1+F3（`e97341a7`）已在生产件 `bin-hgate@66c62958` 内，今日 14:18 boot 用 `eval/revive-queue.py` 复测：**hydrate 组 p50 = 581.6 ms、税带 0/3**。剩余 ~0.5 s 只有 F2（同 boot 自有件免哈希）能压，属完整性门让步，待用户拍板。
- conv-tier 记账票同步结案：`ba740998` 已在树且已在生产件；本轮两臂 boot 自述行 `conv tier: live 0 blocks 0 states` 已带 states 列。
- 下一手（按序）：① dev 2/5 起一臂 `RUST_LOG=legion::engine::lm=debug` 的 ws45，补上 `decode wall rounds` 的机制正账（本轮 0 条是过滤器默认 `info`，`src/cli/logging.rs:23`）；② ws 阶梯 {20, 45} 在 dev 复跑同夹具定甜点位；③ 4 卡窗口过一次三门禁 + `--deterministic-gather-ms 5` 叠加臂，决定是否进生产 env。

**落地形态（2026-12-06 16:5x 定）**：wall-share（`17e8186e`，12-05）**不是** `bin-hgate@66c62958` 的祖先——生产件里根本没有这个把手，直接给现网 env 加 `LEGION_DECODE_WALL_SHARE` 是死旗。两条路：

| 路径 | 内容 | 代价 |
|---|---|---|
| **A · bin-wsprod（采纳）** | worktree `66c62958 + cherry-pick 17e8186e`，**零冲突**（`lm.rs`+`debug-env.md` auto-merge），只加把手不动其余数值路径 | 一次构建 + 三门禁（变更面=新增代码路径，默认 share=0 时与旧件同路） |
| B · bump 到 HEAD 线 | 66c62958..HEAD 共 194 commits（含 conv-tier 尾、tokenizer、mtp 族改动） | 版本升级本身要全链质量门，违背"先稳一个版本" |

⇒ 门禁对象 = `bin-wsprod.new`（`fc41c747` = 66c62958 + `17e8186e` + `dfc1ddb6` + `73d17d2` + 空转 break 一行；**两次依赖缺口**：`super::step_timing` 基座符号、`place()` 第五参的 preempt.rs 调用点）。门禁实跑（dev 2/5，`eval/wsgate.sh`，17:16–17:53）：**CLAIM-A PASS**（share 未开时与 `bin-hgate` 逐字节相同，6 问 ×3 遍全等）；**CLAIM-B PASS**（ws45 同 boot det3r ×3 全等）；**CLAIM-C 首跑 FAIL 系脚本 bug**（`&&` 后第二段没带 LB_API_KEY，401 打到 :8090 被认证挡下、未碰生产数据）——补跑全绿：`qualLegion` det_same=true、acc 6/6、needle ok（`span 132.8 s`，123K 深窗取回正确）。dev 机制臂 = `eval/stormws2.sh`（2 卡，`RUST_LOG=legion::engine::lm=debug` 已确认生效）。

**dev 机制臂一手账（`eval/stormws2.sh`，2 卡 2/5，`RUST_LOG=legion::engine::lm=debug`，16:49–16:5x）**

- wson 臂 `decode wall rounds` 7 条：`budget_ms` 逐条等于 `step_ms×45/55`（3651→1620、15747→7029、15554→6988）⇒ `wall_budget_ms`（`src/engine/lm.rs:11060`）实装与文档一致；风暴步 15.5-15.7 s 各买 137-140 轮，**51 ms/轮**（2 卡 1-row 节拍）。
- wson 结果（2×122880 C2）：wall 317.8 s、tg [8.85, 29.18]、ratio 3.3、errs 0。对照臂 wsoff 排队中。
- **二开小补丁候选（一行）**：`rounds=2048 rows=0` 样本坐实 `wall_rounds`（`src/engine/lm.rs:9516`）的 while 循环**不检查中途 emptied**——外层门（`lm.rs:7971` `decoding.is_empty()` return）只在入口判一次，行可以在轮次内完成（`rows = decoding.len()` 在 rounds 之后才求值）；此后空转到 `DECODE_WALL_ROUNDS=2048` 上限，每轮 `plan_step` 返回 None 即过，实测浪费数百 ms 墙钟。修法是循环内 `if decoding.is_empty() { break; }`。方向无损（真行在时行为不变），属采纳前的顺手加固。
- wsoff 对照（同 boot 形状、ws 未设）：wall 288.3 s、tg [4.97, 26.71]、ratio 5.37；`decode wall rounds` **0 条**（不是过滤器吞——同日志里 wson 臂 7 条在前一步已证明 debug 通路有效；`lm.rs:7974` `share>0` 分支不进，路径即 §69.19 的旧行为）。
- wson vs wsoff（2 卡 C2）：rider **4.97→8.85（+78 %）**、快道 26.71→29.18（+9 %）、Σtg 31.7→32.0（持平）、wall +10.2 %。与 4 卡 C4（Σtg +76 %、spread 11.25→2.58、wall +19.5 %）同向：**买轮次的红利随"同时在欠的流数"放大**，2 卡 C2 只有一个 rider，账自然薄。⇒ 生产（4 卡、常 2-4 路）在红利的正确一侧。

**bin-wsprod 三门禁（2026-12-06 17:24–17:3x CST，dev 2/5，`eval/wsgate.sh`，件 sha `aefc162e` = `66c62958` + `17e8186e` + `dfc1ddb6` + `73d17d2` + 空转 break，head `fc41c747`）**

- **CLAIM-A PASS（关键票）**：wsprod 件 share 未设时与现产 `bin-hgate` 的 det3r 摘要**逐字节相等**（16 位×6 prompt×3 run 全同 `373322b2…5815279e`）⇒ 门禁件 = 生产件 + 一个休眠把手，不动任何既有数值路径。
- **CLAIM-B PASS**：ws45 同 boot 三遍 det3r 自洽。
- **CLAIM-C PASS（补跑）**：`qualLegion.py` det_same=true、acc 6/6；`needle` 模式 `needle_ok=true`（units 5001、span 132.8 s）。首轮 FAIL 是 wsgate.sh 的 `&&` 链把 needle 段发去了 :8090 且无 key（401 被生产认证挡下，**未影响生产**），与引擎无关。
- 构建期的两处基座适配（记入 worktree `fc41c747`）：`super::step_timing`→同模块直调（66c6295 时 `step_timing` 仍在 `lm.rs` 本模块）；`73d17d2` 是 `dfc1ddb6` 的配套调用点（`preempt.rs` 第二 `place()` 站 + `Seq.hydrate_gate`），单 pick 前者编译不过——**hydrate-gate 票在生产件其实从未生效**（`--conv-disk-hydrate-gate-ms 5000` 在 lane.env 里，bin-hgate 无此旗标却被 clap 接受？不：bin-hgate strings 里有该旗标，说明 hgate 线早已 pick 到 `73d17d2`，本轮只是把 wsprod 线补齐到同状态）。
- 净结论：**wsprod 可安全替换现产**（share 未开 = 逐字节同），开不开 ws 变成纯运行时决策。甜点位看阶梯：ws45 = Σtg +76 % / 墙钟 +19.5 %；ws20 在跑（`eval/stormladder.sh`，同 seed 同夹具，17:4x 起）。

**ws 阶梯定案（`eval/stormwsprod.sh`，2026-12-06 17:35–17:57 CST，4 卡 0/1/3/4，`bin-wsprod.new`，同 seed 同互异语料，每臂 fresh boot + fresh tier）**

| 臂 | wall s | agg | tg（4 流） | spread | Σtg |
|---|---|---|---|---|---|
| w0（对照） | 344.3 | 8.1 | 2.60 / 3.43 / 6.19 / 28.68 | 11.03 | 40.9 |
| w20 | 400.8 | 7.0 | 5.25 / 5.62 / 6.10 / 32.73 | 6.23 | 49.7 |
| **w45（定案）** | 407.7 | 6.9 | 13.11 / 13.30 / 13.69 / 33.29 | **2.54** | **73.4** |

- w0 与旧件基线（deep123 mg1 341.3/41.8/11.25、stormws ws45 408.0/73.7/2.58）**逐数复现**（±1 %）⇒ 跨件配对成立，`bin-wsprod` 与 `bin-moe.log.new` 在 storm 形状上等价。
- **w20 被 w45 支配**：墙钟代价只差 6.9 s（400.8 vs 407.7），Σtg 却差 24 个单位（49.7 vs 73.4）。机制：rider 的红利要"每段连续轮数 ≥ 一次专家组驻留的摊销长度"才兑现，20 % 预算的轮段太碎，付了搬运没收到解码。**中间档位没有肉**——要么不开，要么开够。
- 定案：生产 = `bin-wsprod.new` + `LEGION_DECODE_WALL_SHARE=45`（17:57 上线，boot `legion-4-20261206-175759`，logsha12 `2fc7626d7c6d`，exe `aefc162e`）。回滚 = 删 lane.env 两行重启（`lane.env.bak-*` 在场）。
- **未测边界（诚实记账）**：阶梯全部是**纯冷 storm** 夹具；混合暖流量下 ws45 的 TTFT 代价（每 prompt 步后插入的轮会把下一个冷入的 admit 推后 ≤1×step_ms）未量——首次真实流量 boot 用 prodbill 的 queue_ms 分布 + 每流首 token 延迟复查；若 TTFT 痛感 > 收益，退路是 `LEGION_DECODE_WALL_SHARE=0` 一行回滚（无需换件，CLAIM-A 已证 share=0 时与旧件 bitwise 相同）。

**ws 阶梯定案（`eval/stormwsprod.sh`，2026-12-06 17:35–17:57 CST，4 卡 0/1/3/4，`bin-wsprod.new`，同 seed 同夹具，每臂 fresh boot + fresh tier）**

| 臂 | wall s | agg | tg（4 流） | spread | Σtg |
|---|---|---|---|---|---|
| w0（对照） | 344.3 | 8.1 | 2.60 / 3.43 / 6.19 / 28.68 | 11.03 | 40.9 |
| w20 | 400.8 | 7.0 | 5.25 / 5.62 / 6.10 / 32.73 | 6.23 | 49.7 |
| **w45（定案）** | 407.7 | 6.9 | 13.11 / 13.30 / 13.69 / 33.29 | **2.54** | **73.4** |

- w0 与旧件基线逐数复现（344.3 vs 341.3；tg 形状同）⇒ `bin-wsprod` 与 `bin-moe.log.new` 在 storm 形状等价，跨件配对成立。
- **w20 被 w45 支配**（墙钟只差 6.9 s、Σtg 差 24 单位）：红利有阈值——轮段太短时专家搬运摊不掉，20 % 付了搬运收不到解码。**档位逻辑是开关式的：不开，或开够。**
- 定案：生产 = `bin-wsprod.new` + `LEGION_DECODE_WALL_SHARE=45`（17:57 上线，boot `legion-4-20261206-175759`，logsha12 `2fc7626d7c6d`，exe `aefc162e`）。回滚 = 删 lane.env 两行（`lane.env.bak-*` 在场），或只删 share 行保新件（CLAIM-A 已证 share=0 时 bitwise 等旧件）。
- 未测边界（诚实记账）：阶梯全是**纯冷 storm**；混合暖流量下 ws45 的 TTFT 代价（冷入 admit 被轮段推后 ≤1×step_ms）未量——真实流量首个 boot 用 prodbill 的 queue_ms 分布 + 首包延迟复查，痛感大于收益则 share 退 0（一行）。

## §69.22 · C8 的形成账把 rider 病从"lend"改钉为"prefill 前置 + wall-share 按流稀释"（2026-12-09 16:03-16:51，4 卡，p4band2 mb4/mb8 臂，`bin-unstgfit` + ws45 在场）

**账本**（`f5/p4b2-mb4.mlog`，`decode window formation` 1 秒窗）：

- `veto_lend=0`、`veto_cache=0` 贯穿整个 C8；多流秒的主导否决是 **`veto_prefilling=1`**，
  `formed` 只在 prefill 掏空的间隙出现（观测到一次 `formed=1 max_decoding=3`）。
- `max_decoding` 分布 {1×43, 2×14, 3×15, 4×9}——**8 条流从未同刻进同一段形成账**；
  rider 的 3.5-9.4 tg 是真瞬时值（`aggarm2` 的 per-stream 只除首尾 token 之间的墙钟，不含 prefill）。
- 本臂 env 继承 lane.env:133 的 `LEGION_DECODE_WALL_SHARE=45` ⇒ ws45 **在场但被摊薄**：
  §69.21 的 4 流夹具里 rider=13.07-13.68，本轮 8 流 rider=3.5-9.4 —— gap 轮的墙钟预算
  是每步一次总池，流数 ×2 之后每流份额 ÷2（再叠 verify 行竞争）。

**改判**：§50.13 时代"深窗 rider = lend 把 can 打死"的叙事在 131K 形状上不成立（lend 计数为零）；
真正的地板是 `can = prefilling.is_empty() && ...`（`src/engine/lm/pipe.rs:259`）把轮转窗整体关在
冷 prefill 期，而 ws45 的 gap 轮是**总池预算**、不随流数扩容。二开枪由此从"can_lend 修复"
移向"**wall-share 的行标定**"（每流下界，或预算 = share×在场流数）。

**下一票（纯 env，本轮即跑）**：ws 阶梯 45/60/75 × bands {4,8}（131K）。依据 §69.21 已立的
"档位开关式"结论（w20 被 w45 支配），本票要回答的是**份额上界在哪**：ws45→ws60 若把 C8 rider
中位从 ~5 抬到 ~8+ 而 storm 墙钟代价 ≤ 30%，则 C8 聚合有肉；若 C4 反而回落（TTFT/墙钟失衡），
则维持 45 并把票转给"share 的 per-row 化"二开。

## §69.23 · ws 阶梯实测：C8 聚合 78 → 95 → **154**，`WALL_SHARE=75` 双臂复现（2026-12-09 18:33-19:46，4 卡 131K，bands=4,8×2 测，`bin-unstgfit`+mtpgate4 门，`eval/p4ws.sh`）

| 档 | C8 两测 | C8 中位 | C4 | rider 地板 | 风暴 ttft max |
|---|---|---|---|---|---|
| ws45（现产） | 76.23 / 80.12 | 78.2 | 86-88 | 3.5-4.5 | 445 s |
| ws60 | 88.91 / 101.00 | ~95 | 87-90 | 5.4 | 417 s |
| **ws75** | **154.53 / 153.26** | **153.9** | 88-90 | **8.9-12.8** | 505 s |

- **读数**：§69.21 的"档位开关式：不开，或开够"再次兑现——45 到 60 只 +22%，60 到 75 是 **+62%**；
  两臂差 0.8%（p1/p2），远小于本轮量尺地板 σ 8.6%，信号硬。per-stream 在 ws75 呈 [9-21]×7 + 快道
  35-38 的形状：**7 条流里有 4 条进到了 C4 单速档（~20-23）**，聚合第一次随流数近乘算。
- C4 带三档全部同水平（86-90），**ws 上调不伤浅并发**；代价只在冷风暴的 ttft 尾（+13%）。
- GB/token 4.04→3.93（dense 70→69%）：草案份额基本持平——红利不在字节侧，在每流采样次数侧
  （机制见下一段复核）。
**机制复核（已跑，`p4w-ws75.mlog`）**：formation 账 `formed=3 / veto_shape=427 / max_decoding≈1`
——本票的红利**不走轮转窗**。它走 `decode_wall_share` 自己的路：每个 prompt 步之后按墙钟比例
追加 decode-only 步（`self.step(&mut decoding, ...)` 吃整个 decoding 集合，风暴一端的步要 1.5-7 s，
75% 的份额就是每 prompt 步换 30-100 个 ~35 ms 的纯解码步）。rider 在 4 卡形状上本就坐在
decoding 集合里（§63.3 dev2 的"只服务快道"是 2 卡驻留形状的特例），于是每流采样次数从
1/步变成 ~N/步 —— 这才是 154 的构成。§69.22 的"per-row 化"二开枪可撤：env 已给到同一效果。
- 上限是 `decode_wall_share().min(90)`（`src/engine/lm.rs:11290`）。**85/90 两档待测**（req5m 让道后跑）。
- 若 85/90 继续涨，则本族的定档问题变成 §69.21 未测边界的正题：**share 越高对暖路 TTFT 的挤压**
  （每 prompt 步后的轮段把冷入 admit 推后 ≤1×step_ms）——真实流量 boot 用 prodbill 复查。

## §69.24 · ws 阶梯收官 85/90 与冷 PP 受挤裁决：定档 ws90，promote 过三门禁（2026-12-09 19:50-22:04，4 卡 131K，`bin-unstgfit`+mtpgate4，`eval/p4ws.sh` → `eval/promote.sh ws90prod`）

**阶梯补全**（同 §69.23 协议，bands=8×2 测；账本 `f5/p4w-ws85.mlog`/`f5/p4w-ws90.mlog`，SUM 尾部）：

| 档 | C8 两测 | C8 中位 | rider 地板 | 风暴 ttft max |
|---|---|---|---|---|
| ws85 | 153.98 / 160.44 | ~157 | 8.8-10.2 | 373 s |
| **ws90（=引擎上限）** | **179.14 / 182.85** | **~181** | **19.0-21.6 ×7** | 489 s |

- 全阶梯 45→90：**78 → 95 → 154 → 157 → 181**（+132% 对现产 45）。75→85 近平台（+2%，噪声内），
  85→90 再跳 **+15%** 且形状质变：ws90 p2 per-stream `[20.8, 20.2, 21.6, 39.3, 20.1, 19.4, 20.5, 21.1]`——
  **7 条流全部站上 C4 单速档（19-22），快道 39-40**，聚合第一次真正乘算。两测差 2.1%，信号稳。
- GB/token 4.05（dense 70%）、dev 96.6 GB/s：与 45/75 档持平——红利仍走 gap 轮采样次数（§69.23 机制），
  不走字节侧，也不走轮转窗形成账。

**冷 PP 受挤裁决（定档前置，§69.21 未测边界的正题）**：

- 原计划另起"单条全冷 ×3 测"夹具；实跑改为**从五档 mlog 直接提 `request done` 的冷 prefill 事件**
  （`cached_tokens=0 ∧ prompt_tokens>100000`）——每档 boot 基线 1 条（引擎空载）+ C8 扇出 5-7 条
  （**冷 prefill 与在编解码流同刻竞争**，比隔离单请求更贴生产 storm），样本天然配对。
- 读数（秒）：**无竞争基线五档全同**（97.8 / 97.8 / 98.2 / 97.9 / 98.1——gap 轮对纯 prefill 步是 no-op，
  与机制预期一致）；**受竞争冷行**：中位 230.0 / ~240 / 229.1 / 169.2 / **212.9**，max 303.6 / 313.7 /
  342.6 / 371.1 / **311.0**。
- 判据（预定规则）：ws90 ≤ ws45 ×2 ⇒ 上 90。实测 ws90/ws45 = 中位 **0.93×**、max **1.02×**，
  且 worst-on-worst（ws85 的 371.1 对 ws45 的 303.6）也只有 **1.22×**——**通过，定档 90（引擎封顶值）**。
- 诚实边界：扇出冷行的条数与到达次序各档略有漂移（夹具调度噪声），但所有受竞争样本的档间比都 <1.25×，
  远离 2× 判负线；ttft 尾部（489 s vs 445 s）主体是**准入排队**（`resident-window-budget` 预算），
  不是 prefill 受挤——jsonl 里两条 revive 流 ttft 仍是 2 s 量级可为证。

**promote（22:01-22:04）**：`PROMOTE_ENV="export LEGION_DECODE_WALL_SHARE=90;" eval/promote.sh ws90prod`。
备份 `lane.env.bak-ws90prod-1796824887`（回滚=删末段 PROMOTED 行或整件还原）；boot
`legion-4-20261209-220127`（pid 3906183，exe `15c1dd469caf`，logsha12 `b6846369c8cb`），进程 environ
确认 ws=90 落位、STAGE/FUSED/CACHE=1 接线自洽；三门禁：DET×3 `det_same=true` 6/6、IMG 3/3（1 digest）、
undecl 探针 NODRIFT。**注意**：wall_share 非 bitwise（verify 批形随调度变），跨 boot 文本对比失效，
det 判定只在同 boot 内成立——本次定档的等价证据是形状账与聚合账，不是旧文本。

- **undecl 探针的 `drifted.no_leak FAIL` 判为夹具自伤，非引擎回归**：目标名 `lookup` 是声明名
  `weather_lookup` 的词干，temp=0 下模型三次全走纯文本回答，并在更正说明里**内联引用了示例模板**——
  标记子串扫描把"引用"数成了泄漏。12-07（gate-stage0）与 12-09 本 boot 两次复现同一 clen=579、
  同一 span、`finish=stop`、`tool_calls=0`，与 ws 档无关。修：探针的 DRIFTS 跳过与声明名同词干的
  目标（`eval/undecl_probe.py`，本次入库）。
- **挂账**：① prodbill 混合暖流量 TTFT 复查（§69.21 遗留的正题，本票只裁决了 prefill 侧）；
  ② 262K C8 超驻留预算未测；③ bump-20261209 待用户批准；④ tier-TQ V-only、loop 容量税维持挂账。

## §69.25 · 生产 6 卡暖稳态的轮转窗实测：`veto_lend=0` 全程成立、窗在成形、round 22 ms——层 2 的病根账要改记到行数与 prefill 否决（2026-12-19 10:5x CST，只读日志）

**窗口**：boot `legion-6-20261218-231540.log`（12-18 23:15 起，bin-lcslru @4f38f06，6 卡 :8090），
观察至 12-19 10:55，含夜间暖流量与本日早峰。

**一手数**（本 boot 全量重算，非抽样）：

- `decode window formation` 2312 条：`formed=1120`（48.4 %），否决构成
  `veto_prefilling=1971 / veto_shape=6082 / veto_lend=0 / veto_cache=0`（否决项非互斥计数）。
- `piped round timing` 76035 条：round_ms **中位 21.9 / p90 25.9**；group 序号分布
  {0:24848, 1:22853, 2:17760, 3:6246, 4:3622, 5:706}，**每 group 恒 seqs=1**（max_decoding≤4，
  暖流量并行行数低）；`decode_mem_roofline_pct` 中位 28.1。
- 请求级 decode 速率（completion≥32 tok，扣 prefill）n=1389：p25 **11.8** / med **16.0** /
  p90 **23.4** / max 73.3 tok/s。

**改记（重要）**：

1. "深窗 `lend` ⇒ `can` 恒假 ⇒ 轮转窗起不来"在**生产暖稳态不成立**：本 boot `veto_lend` 全零、
   窗在成（48.4 % 样本），round 节拍 22 ms 与 §69.20/23 的定档形状一致。与 §66 改判二
   （`veto_lend=0`，两臂都不是被 lend 关掉的）再次互相印证。
2. 聚合不乘算的实测形状是**行数不足**：每 group 恒 1 条序列、group 数随在解码行漂移
   （0..5），即轮转窗在"单行小组"上跑——它救的是"有 ≥2 行可分组"的场景，而暖期并行解码行
   p50≈1-2 条（§69.19 的 1.71 rows 同口径）。这不是调度否决，是流量形状。
3. lend 的真实代价位置在 `restore_cache` 之后的**回填窗**（rider 高发期，hit_rate 0.611→0.942
   爬 15-20 s），与 §60.24 form A（`LEGION_PIPE_ALLOW_LEND`，非 bitwise、有现成挂钩）互补：
   回填期允许成窗正是 form A 的目标场景，dev 侧配对仍未做。
4. 冷风暴臂（tqpair GPU3）与生产暖账分开读：风暴期形成失败主体仍是 `veto_prefilling`。

**结论**：层 2 的"乘算修复"预算应转向 (a) 回填窗允许成窗的 form A 验证（挂钩现成、判据现成：
others≥2 档 tg 中位 ≥15），(b) 冷风暴错峰（prefilling 否决的时长压缩），而不是 lend 本身。
