# AC922 tier-TQ（冷层 V 分量 tq4）验收（2026-12-10，dev 卡 2/5，bin-tqp2a）

**结论先行**：`--conv-disk-codec v-tq4` 在 64K 窗夹具上**贪心输出与 raw 完全同哈希**
（5/5 cell 长度、det×3、NIAH 3/3、跨 boot 复活），KV 块字节 **−15.3%**（严格 per-block 口径），
states 字节不变（符合设计：只压 V payload）。**低于 −24% 的方案预估**，
但质量代价为零观测，可以进入性能配对与生产灰度评估。

## 两臂设置（同 pack、同代引擎、只差 codec 一位）

| 臂 | 二进制 | codec | 端口 | tier 目录 |
| --- | --- | --- | --- | --- |
| R | bin-bump1210 同代 | `raw`（off） | 8097 | `/data/cache/conv-tier-tqg-R` |
| T | bin-tqp2a | `v-tq4` | 8097 | `/data/cache/conv-tier-tqg-T` |

夹具：`eval/tqgate.sh <label> <codec>`（det×3 → needledeep2 64K 三深度 → tqcell prime →
tqpark → tqcell live）+ `eval/tqxboot.sh <label> <codec>`（重启后同一 tier 目录再跑 ladder）。

## 质量门（实测）

- **det×3**：两臂各自三跑同 sha，且 **T 与 R 的 sha 相同**
  （`e523274d2fdbebd7, cd6edae3a498cda3, b8127a16c9589c53, c69f819b3c9c1feb, bdedced372b2d8b7, 5309bdcffe872d1e`）。
- **NIAH 多深度**（`needledeep2` 65536 窗，f=0.25/0.50/0.75）：T 臂 **3/3 ok**
  （wall 4.0/5.3/4.6 s，mean 15934/12065/13933 tok/s 的 prefill 侧读数）。
- **复活 cell 哈希**（`tqcell` 的 L=8/32/64/128/512 五档，贪心）：

  | L | R/prime | R/live | R/xboot | T/prime | T/xboot | 判定 |
  | --- | --- | --- | --- | --- | --- | --- |
  | 8 | 24daac676d89 | 同 | 同 | 同 | 同 | SAME |
  | 32 | 8e07901130a7 | 同 | 同 | 同 | 同 | SAME |
  | 64 | de4ce301bff4 | 同 | 同 | 同 | 同 | SAME |
  | 128 | 99543868eea1 | 同 | 同 | 同 | 同 | SAME |
  | 512 | 4d9f9904242c | 同 | 同 | 同 | 同 | SAME |

  T 臂的 `live` 阶段被运维打断（我在它跑完前起了 xboot，`legion-lane.sh 2 stop` 掐掉了那条请求，
  客户端看到 `RemoteDisconnected`；引擎侧是 `shutting down, 1 requests in flight` +
  `shutdown timeout`，**不是崩溃**）。已把 `eval/tqxboot.sh` 加上 `ROUND`/`REF`，
  用 `prime`（写入 boot）+ `xboot`（第二次 boot 从盘复活）两波做互校，上表即此口径。
- **复活确实走了 tq 路径**：T xboot 的 `/health` 读 `hydrated=448 blocks`、`states_ok=3`，
  日志有 `conv tier: hydrated blocks=3 tokens=192` 一类的按波读回行；启动自述 `codec v-tq4`。
- 单测门：`src/model/core/paged/tq/tests.rs` 的 `check()` 断言注意力输出对参考实现的
  `max |op − reference| < 2e-5`（`decode_matches_original_basis` / `prefill_window_and_ring` /
  `reads_and_codes`）。

**口径警告**：贪心同哈希 ≠ 数值无损。tq4 是有损码（4 bit + scale），V 值必然被改动；
这里证明的是"在 40-512 token 的贪心续写、64K 窗、top-k 选择不受影响"。
长回答、高温、以及依赖 V 值精度的检索题不在此证据范围内——采纳仍以本票列出的门为准。

## 字节账（严格 per-block，不用总量比）

| 目录 | blocks 文件数 | blocks MiB | MiB/block | states 文件数 | states MiB | MiB/state |
| --- | --- | --- | --- | --- | --- | --- |
| R（raw） | 6108 | 7923 | **1.297** | 62 | 6980 | 112.6 |
| T（v-tq4） | 4591 | 5041 | **1.098** | 25 | 2815 | 112.6 |

- **blocks −15.3%**（1.098 / 1.297）。方案预估 −24% 的来源是"V 占块内一半字节、
  V 由 1 B/值 → ~0.5 B/值"；实测差额指向 tq4 的 per-block scale/元数据开销与块内未压部分
  （K 侧 q8_0 原样、块头、链元信息），**采纳值以 −15% 记，不按 −24% 记账**。
- **states 每条目字节完全相同**（112.6 MiB），与"只压 V payload、不动 states"的设计一致。
- 两臂写入的会话集不同（不同时刻、不同条数），所以**只有 per-entry 口径可比**；
  目录总量 14908 vs 7860 MiB 的 −47% 是计数不等造成的假账，**不得引用**。

## 收益重估（把 −15% 代回原方案的四条）

| 原预期（−24% 账） | 按 −15% 修正 |
| --- | --- |
| 深窗 tg +2~4%（host-wait 里 KV 流读份额收缩） | **+1.3~2.5%** |
| 冷层刷盘流量 −24% → §430 量尺摆幅收窄 | −15%，方向仍成立（待配对复测） |
| 8×131K 驱逐-复活 wall −25% | **−15~18%** |
| parking 深度（满窗流 host 足迹 5.2→3.9 GiB） | 5.2→4.4 GiB，可多驻 ~17% 条长会话 |

## 仍未做的验收（本票未收官）

1. **性能配对**：2×满窗 C2，off vs v-tq4，同 boot ≥3 测丢首取中位 × 2 boot
   （判据 tg 中位 +1% 以上且摆幅不放大）——需 dev 卡窗。
2. **8×131K 驱逐-复活 harness**：wall 中位 ≤ 现状 ×0.85（按 −15% 重定档）。
3. **生产灰度**：仅加 `--conv-disk-codec v-tq4`，bootfacts 入 `lane.sh status`，
   30 min 日志留档对照。灰度前需用户点头的重启窗口。
4. 1K-token 段不得为本票背书（既有纪律）。

## 回滚

去 `--conv-disk-codec` 重启即回现网路径；tier 目录内旧 raw 文件保留（magic 升位，
新格式对旧引擎不可见，不删除、不改写既有 blob）。

## 生产树臂（bin-tqlt，2026-12-16 起）

前两轮双臂（12-10 coldtier 树、12-13 coinit 树 `f5/tqgatep/{poff,ptq}`）全绿：
det×3 同 sha、NIAH 双臂 3/3、live cells 四档同哈希、tier 15189→7382 MiB。
生产主力已换 light-admit 链，故在**生产源码树**上同构复核一次，避免"flag 在别的
树上验的"这层迁移风险。

- 移植：worktree `/data/work/legion-wt-lighttq`（branch light-tq @1b2c2fe）=
  cherry-pick coldtier 0cf6a8f..f3bd640（5 commits，1 处冲突已解，
  补 `conv_tier.rs:3052` 测试点 `v_tq4:false`/boot 第 10 参）。
- 二进制 `bin-tqlt` sha256 前缀 be5b601f4a4e；accepts `--conv-disk-codec`，
  全部 prod flags 干跑通过；tier-TQ lib 单测 10/10 绿（`eval/tqunit-lt.sh`，纯 CPU）。
- 夹具 `eval/tqgatel.sh <R|T> <off|v-tq4>`（lane 2 = 卡 2/5，port 8096，
  每臂独立 tier 目录 `conv-tier-tqlt-<label>`，env = `wb_tqlt.env` 叠
  `--conv-disk-codec <arm> --conv-disk <tier>`，后者按 clap 后现原则覆盖）。
- 编排 `eval/tqgate-run.sh`：前置查 :8090 近 5 min 无 request done（FORCE=1 跳过）
  → parchive 归档生产 boot → **杀进程断流**（测试不在 8090 起）→ 双臂顺序跑
  → 汇总 det/NIAH/live → 重启生产 + health。
- 哨兵 `eval/tqgate-watch.sh`：每 60 s 查空闲，命中即触发一次后退出；
  硬 deadline 11:00（过了绝不杀生产）。日志 `f5/tqgate-watch.log`。

硬判据（与前两轮一致）：T 与 R 的 det 三跑同 sha；NIAH 双臂 3/3；
tqcell live 四档（L=8/32/128/512）同哈希。性能配对（2×满窗 off vs v-tq4）
另行安排，不占本窗口。
