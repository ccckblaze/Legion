# AC922 深窗 rider 交错：把"每步一采样"改成"每微块一采样"的设计件

状态：**判负挂账，未编码**（2026-12-01 改判，理由见 §0）。
配套：`docs/ac922-decode-window-anatomy.md`（机制）、`docs/ac922-aggregate-tg-configmap.md`（配置层）。

**行锚（`locked-4c` @ `1a620fa` 重校，上一版 `71f6022`，漂 +3 行）**

| 锚 | 位置 | 是什么 |
|---|---|---|
| `can` 门 | `src/engine/lm/pipe.rs:145` | `prefilling.is_empty() && !self.lent && exec.can_pipe()`：深窗风暴期恒假 |
| `!short` 早退 | `src/engine/lm.rs:8591`（另见 `:8618`） | 长 prompt 在场时不给你短窗形状 |
| `can_lend` 门 | `src/engine/lm.rs:8629` | `if !self.lent && self.can_lend` ⇒ `lend_cache`（`:8871`），失败处 `:8886/:8889/:8966` 把 `can_lend` 关掉 |
| `riders` | `src/engine/lm.rs:9426` | `big && n_stages() > 1 && kv_ring().is_none()` |
| `ride` 预算 | `src/engine/lm.rs:9441` | `micro.saturating_sub(decoding.len() * n_tok)`：decode 行只搭第一个 micro-chunk |
| 取小 | `src/engine/lm.rs:9479` | `chunk.min(budget).min(ride)` |
| lead 置后 | `src/engine/lm.rs:9525-9527` | `if riders && chunks.len() > 1 { chunks.rotate_left(1); }` |
| lend 期保留量 | `src/engine/lm.rs:5774-5790` | 只有 `whole`/`tier`（单 GPU）才收窄 `lend_spread_upto`；多 stage 恒 spread |
| 保留槽判据 | `src/residency/experts.rs:4037` | `spread = keeps && tokens <= lend_spread_upto` |
| `micro_for` | `src/engine/lm.rs:1700` | 被 `MIN_MICRO = 2048`（`:1598`）从下面掐死 |
| 每块必读全部路由专家 | `src/model/core/exec.rs:3043` | "缩 chunk" 判死的自述 |

## 0. 改判：这份设计的前提被量掉了（2026-12-01）

两条各自独立的证据，把"每步一采样 → 每微块一采样"的收益分子削平了：

1. **"lend 把专家缓存借空"不成立。** 生产开机自述 `long prompts keep the hottest cached experts`
   `kept_mib=4232/5920/5836/4112`（`need_mib=0/660/660/660`）；多 stage 下 spread 恒开
   （`lend_spread_upto` 只在单 GPU host-tier 路径收窄，`src/engine/lm.rs:5774-5790`）。
   ⇒ §4 的"回填前 decode 全走 host 读"与"借空"叙事一起作废，rider lane 买不到"省 host 读"。
2. **步时量到了 7 s，算术把天花板焊死。** dev 2 卡 `coldstorm 65536 2` 的 ITL 增量：510 个样本里
   只有 11 个长尾、合计约 81 s ⇒ 单个 lend 步 ≈ 7 s（≈ 8192 token ÷ 1310 tok/s）。
   搭车行的 tg 上限 = 1/步时 ≈ 0.15。把 riders 拆成独立 decode 步（约 40 ms）每 7 s 插一步，
   仍然只有 ~0.14；要把 ITL 压到 150 ms，必须让 **prefill 步本身**缩到 150 ms（约 200 token/步），
   而那正是 W1 用 `--long-pipeline-micro 512` 撞过的墙（62K pp 崩 3.4×，`exec.rs:3043` 自述
   "每块必读全部路由专家"）。

**而且冷风暴不是生产的形状**：本 boot 27 条深窗请求全部 `cached=100%`（复活 prefill 0.17-0.29 s），
同语料暖风暴 wall 43-151 s、ratio 2.2-8.0。还疼的只有"全新深会话同时到场"这一格，
而那一格的聚合数字由 prefill 主导（1024 个 decode token ÷ 482 s），本来就不是 tg 的战场。

⇒ 本文件降级为**机制地图**（§1 的三行代码仍然准确），不再是工单。若日后重启，先决条件写死在这里：
必须先有一个让 prefill 步跑到 150 ms 量级、却不重复 stage 全部专家的形态
（例如 decode 与 prefill 走并发 CUDA stream / 独立 SM 配额），否则本票必负。

## 1. 病灶的精确形状（三行代码）

```
src/engine/lm.rs:9423   let riders = big && self.exec.n_stages() > 1 && self.exec.kv_ring().is_none();
src/engine/lm.rs:9438   let mut ride = micro.saturating_sub(decoding.len() * n_tok);
src/engine/lm.rs:9476   chunk.min(budget).min(ride)
```

一条长 prompt 进入 ⇒ `big` ⇒ 在编的 decode 行被塞进**第一个 micro-chunk 的图里**"搭车"，
其余 micro-chunk 只有 lead 在跑。于是：

- **decode 行每步只采样一次**，而步时 ≈ lead 的整个 prompt chunk 时间；
- 满窗冷入时步时以十秒计 ⇒ 同刻 4 条会话里"一条快道 ~30、其余 0.6-2"的阶梯（§386 实测 max/min ≈ 4.0）；
- 这不是"批了但批得慢"，是**decode 根本没跟着窗走**。

**适用边界（先钉死，否则验收臂会选错形状）**：4× 阶梯只在 **多条满窗同时冷入**（`eval/run-fw.py`/exactfw）
时出现；命中态并发（`eval/reburst.py` 的 C4 轮，10 行里 9 行 `prefill_seconds<1.5`）的 tg 散布只有 1.2-1.8×。
⇒ rider lane 买的是"多用户同时开新长会话"的冷 storm，不是稳态追问；验收必须用冷入形状。

## 2. 为什么"缩 chunk"不是解药（已判死的反例）

`src/model/core/exec.rs:3043` 的自述就是刹车：

> Every micro-chunk reads all the experts it routes to, so this should be what one step would take without stages.

Wave18b W1 实测：`--long-batch-tokens 512 --long-pipeline-micro 512` 把 ride 频率提上去了，
但 62K 档 pp 崩 **3.4×**（墙钟 221→474 s）。M2/M4/EV 三臂只是在探这条曲线的**上侧**
（`micro_for` 被 `MIN_MICRO=2048` 掐死，见 configmap §1），不是另一条路。

⇒ 任何"让 decode 更常采样"的方案，只要代价是**每 token 摊到的专家 stage 变多**，就自动输在 PP 上。

## 3. 推荐形态：micro-chunk 之间插一次 decode-only 轮（"rider lane"）

不改 chunk 尺寸、不改专家读次数、不动 lead 的行序——只在 lead 的两个 micro-chunk 之间，
给在编 decode 行跑一次 **decode-only 图**（每行 1 token，或带 MTP 时 1+N token）。

- **插入点**：`src/engine/lm.rs` 的 micro-chunk 序列生成处（`chunks` 向量在 9476-9520 成形，
  随后交给 `Executor::step`；`riders && chunks.len() > 1` 的 `rotate_left(1)`（`:9523`）说明 lead 已被放在最后）。
  最小实现 = 在 `for chunk in chunks` 的驱动处，每当 `decoding` 非空且本 chunk 不含 decode 行时，
  先插一次 `step(decode_only_rows)`。
- **收益上界**：decode 行采样次数从 1/步 → k/步（k = micro-chunk 数）。深窗 tg 的天花板是
  decode-only 步时（本机实测地板 ~17-18 ms/窗 ⇒ 单流深窗可到 35 以上），
  所以 4× 阶梯的收敛空间就是 §386 算的 **~2.7× 聚合 decode**。
- **代价**：每次插入多一个图 launch（decode-only 形状在正常 decode 里已存在，图缓存应能复用；
  若 `Executor` 的图按"行×chunk"形状分键，需要确认 decode-only 轮不会新造形状 ⇒ 这是编码前要在
  `src/model/core/exec.rs` 里核对的第一件事）。lead 的墙钟只多这几次 launch 的时间（预计 <3%）。
- **数值口径（诚实记账）**：decode 行从"与 lead 同图"变成"独立图"，**每行的数学不变但归约的分块
  可能不同** ⇒ 不能宣称 bitwise。按既有纪律走三件套：`det×3` 一致 + acc 漂移哨兵 + 分歧二分探针。
  若探针显示分歧只出现在 tie-break 位置，则与 `--split-last-extra` 同档（可采纳，需注明）。

## 4. 编码前必须先量的一件事（零代码，dev 2 卡即可）

`restore_cache` 的后台回填窗：lend 结束后专家槽位仍在回填，**回填完成前 decode 的专家全走 host 读**。
这条已有 1 s 粒度日志（`expert cache ... hit_rate=`）可直接量化：
复活后 hit_rate 从 0.61 爬到 0.93 用时多久 = 深窗复活后前 N 秒的 tg 为什么低。
若回填窗 ≥ 复活后 decode 时长的 30%，那"rider lane"的收益会被 host 读吃掉一半——
先测再写，避免把二开花在错误的瓶颈上。

**已答（零 GPU，取 11-26 的 4 卡日志归档 `legion-4-2026112{0,1}*.log`）**：hit_rate 的下降事件
之后回到 ≥0.90 只需 **1-7 秒**（`+179s 0.440 → +180s 0.902`；`+29s 0.386 → +30s 0.889`；
最差一例 `+0s 0.734 → +7s 0.937`）。而深窗冷算一步是 100-700 秒量级 ⇒ **回填窗不是阶梯的主因**，
`restore` 回填加速从刀口序里降级（保留为"复活后前几秒的 tg 为什么低"的解释，不解释整段阶梯）。
取证件：`/tmp/ramp1.sh`（只打印秒偏移与 0-1 的比率，不触碰任何模型文本）。

## 5. 判别臂（dev 2 卡 / 或链后 4 卡空档，各 ~25 分钟）

| 臂 | 内容 | 判据 |
|---|---|---|
| R0 | 4×123K 异源并发 + t+55 s 一条 262K 冷入（`eval/mixedpoison55.py base\|poison`） | 每流 `tg_min/tg_max` 与 `agg`；冷入前后 tg 谷值与恢复时间 |
| R1 | 同 R0，`--long-pipeline-micro 4096`（M4 若赢） | 证明"配置层已把阶梯压平"⇒ rider lane 不必编码 |
| R2 | 同 R0，`--spec mtp --spec-k 2` | MTP 把 ride 乘子抬高，看是否掩盖病灶 |
| R3 | 补丁臂（rider lane，env 默认关） | tg_max/tg_min 收敛到 ≤2.0 且 `agg` ≥ R0 且 262K 冷算墙钟不劣化 >3% |

**采纳线**：R3 必须同时满足"深窗阶梯收敛"与"PP 墙钟不劣化"，否则判负——
单看 tg 会重蹈 W1 的覆辙（tg 好看、墙钟翻倍）。

## 6. 与 17 臂结果的耦合关系

- 若 **S8/S8K2** 赢：末级负载不均是主要矛盾 ⇒ 先采纳切分，再重跑 R0 决定 rider lane 是否还有肉。
- 若 **NV1/NV3** 把 262K C1 冷算从 719 s 打回 ~150 s：说明深窗阶梯的一半来自"冷算段太长"，
  rider lane 的收益分子随之缩小，优先级下调。
- 若 **G2/K2G2** 赢（min-group 2 的形状红利）：组轮转已经给 decode 行更多窗，rider lane 可能冗余。
- 三条都不赢而阶梯仍在 4×：**rider lane 是唯一的把手**，按 §3 开工。

## §6 层2 再判读（2026-12-21，bump-1221 树，锚点重校）

锚点已随合并漂移：riders `src/engine/lm.rs:13053`、ride 预算 `:13068`、rotate `:13255`、
lend_cache 调用 `:12903`、`can` 门 `src/engine/lm/pipe.rs:263`、`MIN_MICRO=2048` `:2283`。

生产 boot F（bin-1220，6 卡，--expert-peer-fetch 在 argv）的 formation 行显示
`veto_prefilling=1 veto_lend=0 veto_shape=0`：当前形态下否决 decode 窗的主项是
`prefilling.is_empty()`（准入道常年在读冷 prompt），不是 lend。§0 的"lent 恒真"叙事
在 6 卡生产已过时——`!self.lent` 项被 `LEGION_PIPE_ALLOW_LEND`（lm.rs:14598，
#60.24 形 A，运行时可经 LEGION_PIPE_ALLOW_LEND_FILE 翻转）覆盖后已不构成否决。

结论修正：层2 的把手从"消 lend 语义"改为"prefilling 期给 decode 行让窗"，
即 §3 rider lane（micro-chunk 间插 decode-only 轮）仍是唯一形态；但其成立前提
（§0 判负的 7 s 步时）需用 boot F 实测重价：6 卡 + micro 1024 下 lend 步时与
2 卡 dev 的 7 s 不同量级，须先在生产日志/风暴夹具量出 prefill 步的 ITL 分布再定。
挂账：待 bump-1221 上线后，用 LEGION_PIPE_ALLOW_LEND_FILE=1 做一次免重编 A/B
（formed 计数 + 聚合 tg），作为层2 的裁决价目表。

## 结案（2026-12-21 22:1x CST）：ALLOW_LEND 生产 A/B 撤销——前提被现网账本证伪

挂账原文（§文末修正）要求"bump-1221 上线后用 LEGION_PIPE_ALLOW_LEND_FILE=1 做免重编 A/B"。
生产 bin-1221d boot（legion-6-20261221-203313，6 卡内岛，LEGION_DEBUG_STEP_TIMING=1 在场）
全 boot formation 账本直接裁掉了这个 A/B 的必要条件：

- 合计：formed=119，starved_seq_steps=25226，veto_prefilling=243，**veto_lend=0**，
  veto_cache=0，veto_geometry=0，veto_shape=24940。
- max_decoding 分布：1165 个采样中 1165 次=1、103 次=2、其余 ≥4 仅 9 次——
  轮转窗起不来的实际主项是 **veto_shape**（同时在解码的行只有 1 条，groups_of 凑不出 ≥2 组），
  不是 lend，也不是 prefilling（后者的 243 次是冷风暴期的短暂态）。
- lend 语义已在现网被三件既有机制消化：`--long-lend-max-s 600`（lend 时长上限）、
  `--long-lend-cool-s 120`（冷却）、`LEGION_DECODE_WALL_SHARE=90`（进程 environ 确认落位，
  §69.21 定档值）——后者正是本文件 §3 rider lane 的"墙钟份额"正确形态，且已带 ws90 冷 storm
  配对定档证据（受竞争冷行中位 212.9s vs ws45 229.1s，0.93×）。

裁定：**LEGION_PIPE_ALLOW_LEND 的 A/B 不再排队**。旗标与 LEGION_PIPE_ALLOW_LEND_FILE 保留为
钩子（同 DECODE_INTERLEAVE 的处理），若未来出现"满窗 lend 常驻且 max_decoding≥2 但 formed=0"
的流量形态再启用；判据即本节的三个数。层 2 的乘算修复主线自此改挂：
①veto_shape 属并发度不足（准入侧，resident-window-starve 300s 已收紧），非调度器缺陷；
②prefilling 窗内的 rider 采样已由 WALL_SHARE=90 承担。
