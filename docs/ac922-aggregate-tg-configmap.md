# AC922 聚合 tg 的 config 层地图：哪些旗标真的在动，哪些只是躺在命令行里

配套阅读：`docs/ac922-decode-window-anatomy.md`（代码层的窗成形与 `lend`→rider 病根）。
本文只谈**配置层**：深窗并发上不去，有相当一部分不是引擎不行，而是我们递给它参数的方式让关键路径根本没启用。
下面每条都带源码/帮助文本取证位置，均为 4×V100（`0,1,3,4`，跨 NUMA）实机复核。

## 1. 三条"数字写了但不生效"的截顶链

| 现象 | 代码事实 | 我们的踩法 | 判决件 |
|---|---|---|---|
| `--long-batch-tokens` 是死数字 | `take = min(long_batch, max_batch − 解码行)`（src/engine/lm.rs:9093-9104） | 车道钉 `16384`，而 `max-batch-tokens` UD=8192 / NVFP4=4096 ⇒ 恒被 `max_batch` 截顶 | NV0-NV3（`max_batch` 4096/8192 × `micro` 1024/2048/4096）、LB（`long-batch 65536` 配 `max_batch 8192` 仍无效，须同改） |
| `micro_for` 整条自适应被掐死 | `LongPrompts::default()` = `micro 4096 / micro_per_stage 2.0 / MIN_MICRO 2048`；`clamp(MIN_MICRO.min(micro), micro)` 在 `micro=1024` 下恒为 1024 | 两条车道都钉 `--long-pipeline-micro 1024` | M2（2048）/ M4（4096，复活自适应）/ EV（4096 + `--long-micro-even`） |
| `--pipeline-min-group` 被 launcher 改写 | 上游默认 **2**（src/engine/exec/pipe.rs:107），帮助自述 `1` 才换出"四组各一" | 车道显式钉 `1` | G2、K2G2 |

关键因果（2026-12-05 R5g 已裁决，见 docs/ac922-nvfp4-phase4.md 的 R5g 段）：
**6.8×（719.4 s 对 106.3 s）里约一半是步形状自伤**——`--prefill-chunk` 默认 512（非集成 GPU），
MoE 每步要读一遍全部被路由专家，32K prompt 在 512 下是 64 次扫描、4096 下是 8 次。
同 harness 同画像同 tier 的配对结果：NVFP4 512→202、2048→330、**4096→407 tok/s**；
UD@4096 = **1381 tok/s** ⇒ **同形状残余缺口 3.4×**，且 NVFP4 的 `link_gb_s = 0`（UD 为 21-35），
即 NVFP4 根本不靠主机链路搬运却仍慢 3.4×：瓶颈是 sm_70 缺 FP4/BF16 tensor core
（`can_use_q4` 需 Blackwell；FP4 在 Volta 落 dp4a 整型 tile），不是投送/带宽/NUMA。
`--prefill-chunk` 对两条线都是可摘的果子，但 >512 会改 greedy 输出，须过三门禁。

## 2. 前置条件矩阵（旗标 A 需要旗标 B 在场）

- `--long-dataflow-async`、`--long-dataflow-peer`、`--long-micro-even/taper/per-stage` ⇒ 需要 **`--long-dataflow`**。
  两条车道都带 `--long-dataflow --long-dataflow-peer`，所以 P4 的 async A/B 成立。
- `--pipeline-mtp-split` ⇒ 需要 `--pipeline-groups` **且** `--spec mtp` **且** 无 `--layer-split`。
  历史事故：`wave05 W1` 只挂了 `--pipeline-mtp-split`，那代 base 命令行里没有 `--pipeline-groups` ⇒ 空转一整轮。
- `--pipeline-min-group` ⇒ 需要 `--pipeline-groups`。
- `--split-last-extra <N>` ⇒ 需要多卡且无 `--layer-split`；与 MTP **解耦**（只是把自动切分从按字节换成按层计数：48 层四卡，`2`→13/12/12/11，`8`→14/14/14/6）。
  但上游给出的红利表（C=4 129→137、C=8 171→188）是**带 MTP** 测的，且它那句"会亏 1-3%"的前提是"without `--pipeline-groups`"——我们带 `groups 4`，前提不成立。
  ⇒ 同一票必须在 **无 MTP（S2/S4/S6/S8）** 与 **有 MTP（S8K2）** 两态各取一次，缺一半都会误判。
- `--spec-k` 与窗长强耦合：同 harness 实测 8K C4 **+21.5%**（89.5→108.7）、123K C4 **−19.3%**（113.1→91.3）、62K 冷算 wall **−39%**、123K 冷算 **+26%**。
  ⇒ 它不是"开/关"票，是**按窗带切值**的票；任何把 MTP 当全局开关的结论都是错的。

## 3. 先确认旗标打在哪块二进制上

`legion-lane.sh:14` 的默认 `BIN` **不是生产用件**：`lane.env` 把 UD 车道指到 `bin-L2`，`lane-nvfp4-4.env` 把 NVFP4 车道指到 `bin-nvscale`。
默认件里没有 `--conv-disk*`，照它下结论会误判"冷层二开不存在"。

| 件 | commit | 用途 | 本文相关旗标 |
|---|---|---|---|
| `/data/work/legion-src/target/release/legion` | `75029d3` | 默认（勿用于判定） | 无 `--conv-disk` |
| `/data/work/legion/bin-L2` | `6101045` | UD 生产/bench 车道 | 全部命中 |
| `/data/work/legion/bin-nvscale` | `2130b13` | NVFP4 车道 | 全部命中 |

纪律：**任何"这个开关不存在/不生效"的判断，`serve --help` 必须打在该车道的 `LEGION_BIN` 上，并把 `--version` 的 commit 记进臂档案。**

## 4. 冷层使墙钟口径统一（勿跨类互推）

冷层**跨 boot 复用是真的**：`--conv-disk-no-restore` 的存在（"index the cold tier at load but never hydrate，dump-only 供 A/B 二分"）与 `--conv-disk-state-stride`（默认 8：一份满窗会话 32 个 state 留 10，复活最多重 prefill 一个 stride）都说明 boot 即索引。
⇒ 同一 tier 目录上的多臂对比是**公平的**（每臂同等受益），但绝对墙钟是"暖冷层"口径，不能与"空层全新 boot"互相引用。
容量纪律另见 runbook §383：`trim()` 只计 blocks 漏计 states，名义 cap 与 `du` 实测差 1.7×，补丁验收件 = 同 boot 自述从 150.5 GiB 变 ≈269 GiB 且 `du` 收敛。

## 5. 裁决纪律（防"量尺不足判负"）

- 效应 **< 4 ms/窗** 的票禁止用跨 boot 对比判负；boot 间抖动 5-10%，只读差值不读末位。
- `quant_quality` 的 1,000-token 段不得为分块/流水类票背书"数值中性"。
- 非 bitwise 臂（`--split-last-extra` / `--long-micro-even` / 自学 profile）必过三件套：`det ×3` 一致 + acc 漂移哨兵 + 分歧二分探针。
- 聚合判据首选 **`tg_max/tg_min` 是否收敛**（解剖文档的 4× 阶梯），其次才是 `agg rows/s`；`rows/s` 含 prefill 段，与每流 tg 不可互推。

## 6. 2026-12-02 复核：一条**判错的前置**与一条**被误认为不可用的可用票**（源码逐行 + 硬件计数器）

| 条目 | 旧结论 | 复核后的事实 | 出处 | 判决 |
|---|---|---|---|---|
| `--max-batch-tokens` / `--long-batch-tokens` | §1 第一行写 `take = min(long_batch, max_batch − 解码行)`，因此 NVFP4 车道 `max_batch 4096` 把每步砍半、疑为 6.8× 冷 prefill 差距的原因 | 现树对 **big 步**是 `max_batch = long_batch_tokens.max(max_batch_tokens)`（**取大**，不是取小），且 paged 路径 `chunk = usize::MAX`；真正把 lead chunk 截到 8192 的是 `save_cut` 落在 `--prefix-cache-interval 8192` 的存档点上（rider 1020 = `micro 1024 − 4 解码行` 反证 `big=true`、预算 ≥ 9212） | `src/engine/lm.rs:9805` / `:9915` → `src/engine/lm/captures.rs:34`；第三种可能（host 专家 tier 的 pass 预算）在 4 stage 下不存在：`tier_step` 要求单 stage，且该 boot 的 `host expert tier: staged passes...` 自述为 0 条（`src/engine/lm.rs:5850`、`:9199`） | **§1 第一行作废**；NVFP4 的 6.8× **不能再用 max_batch 解释**，换模型前必须重做同形状 A/B（另立票） |
| `--cpu-expert-share`（`pcie_frac` 族） | "默认 `auto` 只在单卡 x86 ⇒ 多卡 POWER9 用不上" | **默认与可用性是两件事**：`share` 被强制归零只有两处，分别是 `--glm-*` 并行解码与 `--pair-tp`（`src/engine/lm.rs:3714`、`:3730`）；layer split **不在其中**。`default_auto = exact_host && cuda_gpus == 1`（`src/residency/cpu_share.rs:284`）只解释"不显式给就是 0"。作用面是 decode/verify 步（≤8 token），正是每轮 5-7 GB 那块 | 硬件侧配套证据：同一风暴里 `SM 0.56-0.75`、`NVLink 入向 97 GB/s`（本机实测屋顶 122）、而 `mpstat` 读到 **96.8% idle / load 2.98**（176 线程） | **升为一级配置票**：`auto` 与 `0.25` 两档（POWER9 改变求和次序 ⇒ 非 bitwise，三门禁）。注意 PCIe 计数器在 V100 上不答复，投送的账要看 `legion_gpu_nvlink_rx_bytes` |

## 7. 本文其余各节在 4 卡现形状下的复核状态

- §1 第二行（`micro_for` 被 `--long-pipeline-micro 1024` 掐死）**成立且更硬**：它不看空闲 VRAM，
  所以"把 micro 恢复默认就会自动变大"是错的（解剖文档 §29.4 / §32 的装载期自适应正是补这个洞）。
- §1 第三行（`--pipeline-min-group`）不变，但注意它只在**有 MTP** 时才不吃亏；现档 `--spec mtp` 在位。
- §5 的裁决纪律按批4 的实测补一条：**诊断臂（`--hw-counters`）自身 ≈+2% 墙钟**
  （`B4-ctr` agg 18.6 / wall 871.5 对 `IL-base` 19.0 / 853.0），
  因此**不要用带仪表的臂的绝对值做采纳判据**，只用它的比率与形状。

## 8. 2026-12-02 夜间两批（b7 八臂 / b5 重跑）对第一、二档票的裁决（b5 未完前为暂定）

- **`--long-pipeline-micro` 升为唯一定档候选**：131 K×8 冷风暴带心 20.0/871 → `MX2048` **24.2/725.2**
  （聚合 +21%、墙钟 −17%、queue p50 −31%）。机制即 §1/§31 的字节方程（每步字节 ∝ expert_set/micro）。
  注意批4 的 `MICROCFG` 修正：**2048 的步缓冲实测 ≈1.0 GiB/卡而非外推的 2.0**（paged KV 不随 micro 线性翻倍），
  所以 §5 的"房间不够"前提在 131 K 档不存在；262 K 满窗档由 b5b 的 `B5-m2048*` 裁决，未出数前不改 lane.env。
- **`--no-expert-cache-fill-prompt-room`（b7 `MX2048nr`）**：回收 +530 MiB/卡属实，但 2048/131K 用不上，
  聚合/墙钟与 `MX2048` 差在噪声内 ⇒ **不进定档**，只作为 4096 档的残值（若 `B5-pg1-4096` 判活则另议）。
- **`--prompt-graphs 1`（b7 `MX2048pg`）**：2048 下与不封顶持平 ⇒ 它的货币只在 4096 兑付，见 b5b。
- **`--prefill-keep-cache`（b7 `KC-keep0`/`KC-mix`）**：现档正确——0 与低梯都是聚合 −13~15%，判负关账。
- **`--long-dataflow-async`（b7）**：bit 中性 + 速度中性（20.1/884 vs 带心）——它自述的收益场景
  （"3-4 卡的长 prompt"）在满四卡风暴里没有对应形状。**选配保留，定档不写**。
- **`--cpu-expert-share` 族（b7 `CS-auto`/`CS-25`）**：§6 那张"默认归零只有两处"的修正成立（auto 在 split=0，
  `CS-auto` 即对照），但 **0.25 强开在风暴里 −4% 聚合 / +6% 墙钟，判负**：CPU 空闲 ≠ 有肉，
  POWER9 的专家步成本高于 NVLink2 流读。"一级配置票"降级为**关账**。
- **诊断纪律**（修正 §7 末行）：仪表代价按同 boot 对照是 −1.7%~+2% 区间，仍**只诊断不进生产**，
  绝对值判据一律用无仪表臂。

### 8.1 · 采纳回执（2026-12-03 00:19 boot，pid 653384，exe 30ff1e749830）

- `lane.env:98` **`LEGION_LONG_MICRO=2048`（已生效，生产在线）**。依据：anatomy §35（131 K×8：聚合 +21%、
  墙钟 −17%、queue −31%）+ §36（262 K×4：聚合 +10%、墙钟 −17%、尾部 stage-3 UM spill 4-5 次可容忍）。
- 门禁回执：`GATE-m2048.txt` rc=0——det×3 三轮全等 + `gate.sh` 六夹具 acc 6/6、IMG 3/3、
  conv-tier `stranded=0`、window-clean 18/18、boot 自动归档 `20261202T162458-4c-legionboot20261203T001851`；
  另一套 `tools/ac922/det3.py` 夹具组（anchor 基线）两 boot 逐字节同摘要。
  10 K 段夹具不跨 micro 边界，**满窗深行的 bitwise 不宣称**（与 §36 一致：形状票，非数值票）。
- 同 boot 观察：`long_mib=[1005,1041,1041,1041]`、`free_mib=[2007,...]`、日志 WARN/ERROR=0。
- `--no-expert-cache-fill-prompt-room` 第三次判死已从候选删除；`--prompt-graphs` 残值只在 4096，而 4096 判死 ⇒ **pg 族整体挂账**。
- 6 卡 lane 共用同一 `lane.env`，下次 `lane.sh 6` 自然继承 2048；6 卡带若启用需按其每卡 8 层的房间另测（不阻塞）。
