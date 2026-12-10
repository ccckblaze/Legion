# 上游 loop 性能机制三条（`aiordanescu/Strata@qwen4-titus-loop`）逐条核实（2026-12-10 22:5x CST）

**起因**：一份外部整理提出"Legion 的 loop 税（qfn t2 tg ×0.529 / q4 t3 ×0.407）不是没有把手，
把手集中在这个 Strata 分支的三条机制里"。本文只做一件事：**对着该分支的 commit 与本仓的实测账
逐条核实**，给出可移植性与价格，避免按别人的硬件尺下注。

## 0. 来源核实（全部为真，锚点在 GitHub）

| 条目 | commit | 日期 | 改动面 |
|---|---|---|---|
| loop 下跑 MTP 草稿（host verify cycle） | `d7d4c4730` | 12-05 | `q4_mtp.cu +90/-2`、`q4_main.cpp +57/-25`、`q4_engine.hpp/+mixers_fn.cu/+serve.hpp` 小改 |
| 循环核专家驻留加权 `--loop-expert-weight F` | `e122817f16` | 12-05 | 随适配器一起进；`STRATA_Q4_LOOP_EXPERT_WEIGHT` 登记在 `e90a18fb1` |
| 专家驱逐按 slab 读记账 + 混合估值 | `31094bc4c` | 12-09 | `q4_elastic.cu +106/-32`（`USAGE_BLEND` 语义 = `kBlendTokens = 128`） |

分支基线：Niko1221/Strata `main@3c18849d1`（v0.2.29 + Control 0.1.78），12-08 rebase；
文档 `docs/QWEN4_TITUS_LOOP.md`（472 行，含 12/12、8/8 无损门与逐平台表）。

**注意硬件口径**：全部速度数取自 **RX 6900 XT（gfx1030，16 GB，全部专家在卡、256 token 短生成）**
加一张 RTX 5080 的第三方复测；工况 = 无 host-tier 流式专家、无深窗满窗并发、无 PP。
与本机的"4/6 卡 PP + NVFP4 反量化税 + 262K 深窗"不是同一道题。

## 1. loop × MTP：机制为真，价格在本机是 +6%，不是 +24~36%

**它的实现形状**（`d7d4c4730` 的 commit message 自述 + diff）：

- 入口 `SpecDecoder::decode_host`：草稿步走 `Q4Mtp::step`，**一个** verify 窗走
  `Q4Engine::forward_spec`（T 个 core pass 全在 verify 模式下、mixer 用已有的逐 pass verify 缓冲），
  **接受判定在主机做**（贪心 = 逐行 argmax；采样/惩罚 = 无损规则），随后 `spec_commit` 把
  **每个 pass 的 GDN 状态槽 + KV 行**回滚到保留前缀、PLE 历史重放。
- **不用 CUDA graph** ⇒ 绕开"loop 关 graph ⇒ graph-based verify 窗不可用"这条限制；CUDA/HIP 同一条路。
- 开关 `--loop-mtp on|off`（默认 on）、`STRATA_Q4_LOOP_MTP=0` 回旧行为，
  `STRATA_Q4_LOOP_MTP_FILE` 给过滤旗标的 server 兜底。
- 草稿件的 VRAM 在**专家取卡之前**分配 ⇒ 不吃 `--vram-reserve-mib` 那份预留，草稿地板也不适用。
- 无损性有账：贪心输出与"无草稿的 loop 路径"**逐字节相同**，12/12 + 8/8 + `--spec-host` 6/6 全过
  （`docs/QWEN4_TITUS_LOOP.md:308-313`）；5080 复测同样 exact。

**对本机的定价（用我们自己的尺）**：§42 已在 262K 深窗满窗形状量过 MTP 的真实增益——
qfn NVFP4 tg **29.90 → 31.73（+6.1%）**。故 loop 臂拿到同样乘子时：
qfn t2 16.09 → ≈17.0、q4 t3 17.93 → ≈19.0，即 **loop 税比 0.529 → ≈0.56、0.407 → ≈0.43**。
别处的 +24~36% 属于"短窗 + 全驻专家"的接受率红利（草稿接受 87-90%）；我们的深窗里
verify 行 ×(k+1) 要付 QSA 多行打分的边际成本（§54 的 Volta 教训），拿不到那个数。

**二开对应物**：`src/engine/lm.rs:4565` 现硬拒 `--loop` + `--spec mtp`，理由与上游旧规则同源
（MTP 头编号在 backbone 之上、loop 的 extra slots 移动层区间）。要拆的是三件事：
槽号重映射（`Q4Loop::slot/head` 与 draft 头编号）、非 graph 的 verify cycle、
**逐 pass 的 undo record**（GDN 状态槽 + KV 行 + PLE 历史都要能回滚）。
q4 侧还额外卡在 §43 的引擎级 MTP 头缺陷上。**结论：周级、须过无损门、只在 loop 真要进生产时做。**

## 2. `--loop-expert-weight`：对我们**无效**，两个理由各自独立

登记原文：核心层（12..27）的 STRP 打分乘 F 再放置，默认 = T，`1` 保留文件序；
关键一句：**"It orders the first start only: once a run has saved its usage profile the next start
places by that"**（F=1 与 F=T 的第二次启动放置相同）。

- 我们的生产与全部极限臂**恒挂 `--expert-profile`**（§44：qfn loop PP +12.8%、q4 loop +0.2%，
  两臂都已在画像下测量）⇒ 这条先验在我们的形状里轮不到发言。
- 更要紧的是：本仓已把这件事做得更彻底——`--loop-share-weights` 让**别名槽根本不自成一个缓存项**：
  `ResidencyConfig::slot_owner`（`src/residency/mod.rs:419-425`）+ `ExpertCache::slot_owner(il)`
  （`src/residency/experts.rs:3009`）把槽号归一到 owner 槽，热记账走同一条
  （`:3962` 的 `lay_mut(.., slot_owner, s.layer)`），放置侧 `loop_split`
  （`src/engine/lm/layout.rs:159+`）再把 pass 的槽钉在 owner 那张卡上。
  ⇒ "核心专家每 token 被读 T 次"直接体现在同一份 heat 与同一份驻留上，
  **严格强于**一个只在首启动发言的 ×T 先验。

## 3. slab 读记账与混合估值：概念我们**已有等价物**，可搬的只剩一条遥测

`31094bc4c` 实际做的事（读 diff）：

- 批量调用（prompt chunk）每次 pick 计权 `w = n_exp / n_pairs`；少行调用（decode 步 / verify 窗）计 1。
  理由 = 分组核**按 group 读一次 slab**，不是每 pick 读一次（`STRATA_Q4_USAGE_READS=0` 退回旧口径）。
- **老化按读不按 token**：`age_pending += min(N, n_exp / top_k)`；混合视界 `kBlendTokens = 128`。
- 新增 **decode-only 台账**：`usage tracking, decode steps: N tokens, Y % of their routed experts
  were on the card, Z MiB of experts read from RAM per token`。

对照本仓：

- 突发通胀已由 `--expert-heat-pass-cap` 治住（`src/residency/policy.rs:328` `record_capped`：
  一个 pass 内同一专家最多 +cap，生产 `cap=1`；命中计数与 `record` 一致）。
  一条 8192 行的 prompt chunk 对每个命中专家同样只加 ~1。
- 老化口径的差异是**一个数量级的方向选择**（我们每登录 pass decay 一次，他们按读计数），
  不是 bug，也没有本机证据说它值 tg。
- **真正可搬的只剩那条 decode-only 的"字节"台账**。先纠正一处口径（本仓比提案者以为的更严）：
  `hit_rate` **已经是解码带**——命中/未命中只在 `n <= LOG_TOKENS`（=256，`experts.rs:37`）的登录步里
  累加（`src/residency/experts.rs:3731` 的 `record_capped` 所在分支），prompt chunk 走
  `read_at_most` 的另一条账，两者不同：`LOG_TOKENS` 以上的步根本不进 hits。
  所以现网那个 `hit_rate 0.897` 不是被 prompt 行摊薄的混合值。
  **混在一起的只有字节**：`ExpertTraffic`（`device/host/staged`）两条带共用一套计数器，
  于是"每 token 从 RAM 读了多少专家字节"这个数只能离线取
  （`tools/ac922/decodebytes.py`：loop 臂 boot `exp_host 0.07 GB/token = 解码窗字节的 0.9%`）。
  搬进引擎 = 在既有周期行上补解码带的 `MiB/ktok` 与 host 份额：**已实现**（见 §6）。

## 4. 对"剩余缺口 ≈ mixer 未融合 + 无 loop-aware 驻留 + 旧驱逐记账"的更正

该归因与本机实测**三处不合**：

1. mixer 已融合：生产 argv 含 `--hc-fuse`（`src/cli/serve/switches.rs:946`：把 per-unit 地址运算
   移出循环，自述 3-8%），且 §37 在 262K 满窗测得 `FUSED=1` 的 prefill 净效应 <0.1%。
2. 驻留不是 tg 把手：§14.2/§15 两次（2 卡与 4 卡）钉死"专家 host 读全免只换 +0.9~1.3% tg"，
   容量税解的是**并发上限**，不是单流速度。
3. 深窗带宽远未顶：聚合读速 ~267 GB/s 对 4×900 GB/s HBM ≈ 8% 利用率，`decode_link_gb_s` 3.4。

**本机的 loop 税分解（终版口径）**：层数算术 1.4×（qfn t2）/1.8×（q4 t3），实测 1.89×/2.46×，
**超出算术的 ~25% 是每槽串行固定成本**（独立 launch 序列 + 独立 KV 读写点 + 独立路由/heat 记账
+ mixer 的 4 个 cross-feed），成本单位是**窗**不是字节（§15.2）。于是把手仍是同一族：

- **多行解码窗（rider/lend 层 2 修复）**：循环栈上红利**更大**（每 token 固定成本更高 ⇒ 行共享窗更值钱）。
- **graph 键按 `phys(il)` 去重**：§15.3 曾把它列为"若引擎已按槽缓存则 0 改动"的确认项。
  本次核实：`src/model/core/capture.rs` 与 `src/model/core/exec/` 各文件**均不引用 `phys`/loop 映射**
  ⇒ graph 键仍是槽号，这条**不是确认项，是有活的候选**；但它在 stage graph 内部，
  收益上限 = 每窗主机侧 word-compare 与 capture 数，需先用 `--stage-graph-stats` 实测定价。

## 5. 判决与排期

| 条 | 判定 | 本机价格 | 排期 |
|---|---|---|---|
| 1 MTP-under-loop | 机制成立、二开对标清楚 | loop 臂 tg **+6%**（深窗尺） | 仅当 loop 进生产；周级 + 无损门 |
| 2 loop-aware 驻留加权 | **无效**（画像恒挂 + 槽别名已解） | 0 | 结案 |
| 3 slab 读记账 | 概念等价已有；**decode-only 遥测可搬** | tg 0，观测 +1 维 | 半天，位中性，并入下一件 |
| 4 循环税外部归因 | 不成立（见 §4） | — | 以 §15 的窗成本账为准 |
| 5 graph 键按 phys 去重 | 本仓**未做**，§15.3 的"0 改动"假设不成立 | 待测 | 1 天判价，dev 2 卡 |

## 6. 已落地：解码带的专家字节台账（2026-12-10 23:0x，本地 `cargo check` 过）

`src/residency/experts.rs`，纯观测、不动数值路径：

- `Layer::read` 现在返回该 pass 自己的 `(VRAM, host)` 字节（原来只累进混合计数器）。
- `ExpertResidency` 新增 `dec_tokens / dec_device / dec_host`：只在**登录步**（`n <= LOG_TOKENS`）
  且**非 warmup**（`!held`）时累加，与 `hit_rate` 同一条带、同一门槛。
- 既有的周期 INFO 行 `expert cache, last N logged steps` 补四个字段：
  `decode_tokens`、`decode_vram_mib_per_ktok`、`decode_host_mib_per_ktok`、`decode_host_share`，
  窗口快照存 `dec_reported`（与 `reported` 同法），所以每行只覆盖自己那段窗口。
- `ResidencyStats` 带出同三个计数，另有 `decode_served()`（解码带里 VRAM 服务的字节份额）。

**没做的部分（明确记账，别当成已接）**：这三项**未**接进 `dashboard/snapshot.rs` /
`server/metrics.rs` 的 gauge，也未进面板图——现阶段的用法是**读日志行**
（`grep "expert cache, last" | tail`）。接 gauge 需要动 4 个结构和它们的测试夹具，
本机在 macOS 上编不过（`nix`/`libc` 的 Linux-only API），留到有卡窗口再补。

判据（dev 2 卡，与 §14.2 的离线尺对表）：新行的 `decode_host_mib_per_ktok` ÷
`decode_vram_mib_per_ktok + decode_host_mib_per_ktok` 应与
`decodebytes.py` 在该 boot 上报的 host 份额一致（loop 臂曾为 0.9%）；不一致说明有一条带分错了。
