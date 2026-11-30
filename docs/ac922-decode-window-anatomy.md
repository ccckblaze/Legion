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
