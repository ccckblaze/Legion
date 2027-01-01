# TG 上限的真实约束：步率而非带宽（2026-12-28 实测）

**口径**：生产 `bin-1227i`（6 卡 PP6，QFN NVFP4）的 `/v1/stats` 采样，窗口 58.1 s，稳态 2 条解码流
（两条都是 ~160 K 上下文的深窗 agent 请求），14/16 slot 空闲。采样器 `/tmp/prodbase.py`。

## 实测

| 量 | 值 | 读法 |
| --- | --- | --- |
| 聚合 tg | **56.60 tok/s** | 2 流并发，聚合只有单流满速（参考矩阵 60.57）的 0.93 倍 |
| decode steps | 3263 / 58.1 s = **56.3 步/s** | 每步 17.8 ms 墙钟（decode.seconds 口径 73.3 步/s、13.6 ms/步） |
| tokens/step | **1.007** | 每步只产出约 1 个 token，与并发流数无关 |
| 每流 tok_s | 8.99 / 21.19 | 同一引擎里两流差 2.4 倍：时隙轮转不均，非带宽差 |
| itl p50 / p95 | 43.1 / 60.9 ms | 单个 token 跨 3-4 步（步率 56/s）才被采样一次 |
| ttft p50 / p95 | 2755 / 15587 ms | 深窗排队代价，wall time 的主要受害者 |
| decode roofline | ~26%（历史同型 boot） | 带宽余量 70%+，不是搬运受限 |

**结论**：聚合 tg ≈ 步率 × 每步 token 数。当前每步 token 数钉在 1，所以并发只分摊步率、不产生乘算；
要提聚合只有两条路：**提高每步 token 数**（投机草稿、或多槽同步步）或**提高步率**（削每步固定开销）。

## 每步 token 数=1 的直接来源：草稿门被钉死

生产 argv 带 `--spec mtp --spec-k 2 --spec-max-batch 2`。`src/spec/adaptive.rs` 的门是
`batch >= cfg.max_batch` 时不再草稿，`--spec-gated-depth` 默认 0（门后完全不草稿）。于是
**2 条流同时解码 = MTP 全程关闭**，每步每流只有 1 个 token。

上游默认是 `8`，且 `docs/serving.md` 对 `--spec-max-batch` 的量化正是同一形态（GB10，
Qwen3.8-Flash-Next UD-Q4_K_XL + Q8_0 MTP 头）：

> `--spec-max-batch 64` gives 8 users 81.6 -> 100.1 tok/s and 16 users 107-109 -> 146-147
> (at 8 and more users the default drafts nothing), 1-4 users unchanged, prefill unchanged.
> It moves greedy text at 8+ users (#827).

GB10 上收益有限是因为那里算力受限；本机的约束是步率（roofline 26%），草稿把步率直接换成 token 率，
理论上限是 `k+1 = 3` 倍。代价：8 流以上 greedy 文本会变（上游口径，非质量下降）；V100 无 FP8
tensor core，宽验证步的实际成本必须实测，不能照抄 GB10 数字。

**待测（A/B）**：`--spec-max-batch` 2 → 8 → 64，同 argv 其余不动。判据：聚合 tg、每流 tok_s 分布、
itl p50/p95、ttft p95，以及 `draft.experts_streamed`/字节每 token 是否恶化。

## 排除项

- `--long-alone-tokens` 是 **prefill 侧**旗标（`LongPrompts::alone_tokens`：无解码流时每步读 prompt 的
  token 预算，`src/engine/lm.rs:2578`），与解码步的槽位数无关。"长窗独占解码步"这一假设不成立。
- 带宽、专家命中率（p50 0.988）、conv-tier 健康度、queue p50（22 ms）都不是当前约束（历史同型 boot 数据）。

## 同日主线变更

- 面板：合入 `origin/dash-ui-1225`（`5f6b60ba` 服务端 history ring、`c53984a5` 墙条拆
  queue/revive/prefill/decode/preempt）。冲突解决原则为保留双方能力：`ADMIN_PATHS` 同时含
  `/v1/stats/history` 与我方 `/v1/setup`、`/v1/control_vector`（5 处冲突，见 `35d10c3a`）。
- bump：合入 `eel/main` 至 `9f0e62be`（#1456 Flash-Next NVFP4 宽验证步：`--shexp-side-max` 9→32、
  `--hc-fp8-mma-max` →128、`--hc-bf16-steps`、DFlash 2 宿主走查并行化；另修 CUDA graph 启动失败时
  未 join side stream 即返回、显存可能被复用的缺陷——与本机的偶发崩溃相关）。spec 字段冲突为
  双方新增字段并存（我方 `depth_stop` / 上游 `fixed_from`）。双 NVLink 岛相关上游工作
  （#1438 `--tp 2 --gpus 4`、#1478 输出头分块、#722 步gather 按空余显存）此前已在树内。
- **回归拦截**：生产线独有的 `dd0eb96c`（request-done 行补发 `hydrate_ms`/`preempt_ms`）不在
  `dash-web-polish` 谱系内，直接切产会让墙条的 revive/preempt 两段再次恒空。已 cherry-pick 为
  `d2717860`。切产验收必须跑一条真实请求并 grep 日志行的这两个字段（1227 夜的教训）。

## A/B 实测闭环（同日受控注入，同机同用例）

注入器 `/tmp/gateab.py`：8 条设计文档 prompt、temperature=0、MT=400（短窗）/1500（深窗）、
并发 C=1/4/8；同 boot 先后采样，排除版本间噪声。两臂均为 `bin-1229c`（git d2717860），
仅 `--spec-max-batch` 不同。

| 臂 | C | 聚合 tok/s | 每流 tok/s | tokens/step | drafted | accept |
| --- | --- | --- | --- | --- | --- | --- |
| gate=2 | 1 | 63.8 | 63.8 | 2.01 | 285 | 0.698 |
| gate=2 | 4 | 155.8 | 38.4-39.4 | **1.003** | **0** | — |
| gate=64 | 1 | 65.7 | 65.7 | 2.03 | 265 | 0.758 |
| gate=64 | 4 | **181.7** | 45.5-50.2 | **1.865** | 882 | 0.836 |
| gate=64 | 8 | **257.4** | 32.2-40.1 | **2.463** | 1989 | 0.763 |

判读：

- **C=1 两臂无差**（63.8 vs 65.7）：`batch >= max_batch` 门在 1 流时不触发，gate=2 的单流本来就带草稿。
  这钉死了"单流性能不是 spec 门的问题域"——单流瓶颈是暖路固定税与每步开销（见另票）。
- **C≥2 是断点**：gate=2 臂 C=4 时 `drafted=0`、tokens/step 钉回 1.003——门按设计把草稿全关，
  聚合被步率×1 钉死（155.8 靠的是 6 卡步率红利，不再乘算）；gate=64 臂 C=4 聚合 181.7（+17%）、
  C=8 聚合 257.4，且 8 流时每流仍有 32-40 tok/s（旧生产口径 5 流就塌到 ~9.4）。
- **深窗早测（前 boot 短样本）**：gate2 与 gate64 的深窗注入差异同向（63 vs 35.5 系暖机混杂，
  以本表同 boot 对照为准）。
- **代价核查**：gate=64 臂 `request done` 行 `decode_model_gb` ≈12.2 GB/请求秒（无字节膨胀回归迹象，
  #592/#1456 宽步担忧未复现）；`hydrate_ms`/`preempt_ms` 字段正常发射（d2717860 验收通过）。

## 最终生产配置

`bin-1229c` + `argv-prod-1229d-gate64.nul`：与 1228 基线**唯一差异 = 第 87 位 `--spec-max-batch 2 → 64`**。
其余参数不动（含 `--default-max-tokens 32768`）。上游文档口径：1-4 用户不变、prefill 不变，
8 用户以上 greedy 文本可变（#827）；本机实测 4 流每流 45-50（优于 gate=2 的 39），未见质量开关外副作用。
生产 pid 203965 @ :8090，日志 `legion-6-20261228-174310-g64.log`。

## 遗留（本票之外）

- 单流 tg 上限（65）与暖路 3.5-4.2 s 固定税：revive 修复件（F1+F3 已备，F2 待拍板）+ 回填 per-step 预算 + #598 适配。
- 轮转窗（层 2）：spec 门解决"每步 token 数"，轮转窗解决"步率本身的多槽同步"；聚合 257@8 流后下一步把手。
- `--spec-max-batch 2` 来历待 `git log -S` 追认（是否 V100 时代实测所设）。

## 反转与更正（同日深窗夹具，勿再照搬上节浅窗结论）

上节 A/B 用的注入 prompt 仅 74-296 token（浅窗）。生产 91% 流量是 prompt≥100K 的深窗 agent 混流，
两者对 MTP 草稿的批步经济学相反。追加同夹具两轮（`/tmp/deepab2.py`：4 个 73.6K 窗先逐一暖透，
再按 C=1/2/3/4 并发各 128 token × 2 轮，temperature=0，同 `bin-1229c`）：

| C | gate=64 agg（boot 174310） | gate=2 agg（boot 180145） | 备注 |
| --- | --- | --- | --- |
| 1 | 18.8 / 18.3 | 4.6（冷尾，弃）/ 27.3 | gate2 r0 C=1 为切换后首请求 revive 税样本 |
| 2 | 35.0 / 39.5 | 43.1 / 47.9 | gate2 +22% |
| 3 | 50.4 / 53.2 | 58.9 / 65.2 | gate2 +18% |
| 4 | 58.6 / 60.7 | 70.0 / 76.6 | gate2 +19%；gate64 臂 dr=4（草稿偶发），gate2 臂全程 dr=0 |

两臂深窗 `tokens_per_step` 都钉在 ~1.01-1.03：深窗接受率低（`p_floor` 自适应把 k 压到 0-1），
drafted 本来就少——门的作用体现在**少数仍获准的草案**上：深窗里每条草案行要给全部历史 KV 做一遍
verify，C≥2 时步时间被撑大，正是 12-26 裁决票（`8965608c`，docs/ac922-prod-ab-1226.md 第六轮）
量化的"批内反噬"（110K 夹具：n=4 聚合 42.7→86.5 ×2.0）。

**判定（覆盖上节的推广冲动）**：

- `--spec-max-batch 64` 的收益只在 ≤300 token 的浅窗并发档（+17-33%）——本机该形态流量占比 <10%。
- 深窗生产形态下 gate=64 净亏 15-22%。12-26 的"生产取 `--spec-max-batch 2`"裁决在 bin-1229c 复验成立，**维持**。
- 浅窗对照揭示的另一事实仍有效：C≥2 深窗两臂都不草稿（dr=0）、聚合≈步率×1——**深窗聚合不乘算的根因不是门，
  是深窗接受率天然压零草稿 + 步率被 6 卡 PP 钉死**。乘算把手回到层 2 轮转窗（多槽同步步）与暖路每步固定开销。

**生产现状**：boot 18:01 = pid 209375 = `bin-1229c` + **gate=2**（与 1228 基线零差异），
即最终配置无需再切。`argv-prod-1229d-gate64.nul` 保留作浅窗实验臂，不入产。

## PP 与 TG 混合批次可行性（12-31 夜，代码走读）

问题：理论上 prefill 与 decode 能否在同一步混合执行？

- **机制层：能**。`step()` 先组 `decode_group`，再把每个 prefill chunk 各推为一个 Group
  （`src/engine/lm.rs` step 内 groups 构造），同步步是引擎常态；MTP 批闸的 `gate_batch`
  也计入 prefilling/waiting。浅窗并发实测（本票 gate=64 臂，8 流聚合 257.4）即混排形态。
- **约束一：共享步 chunk 上限**。`grid::shared_step_cap`（`src/engine/lm/grid.rs:94`）：与解码行
  或他 prompt 同步的步只取一个 grid cell（≈4096）；`lone`（无解码流+单 prompt）才允许大步。
  `--long-alone-tokens 32768` 使 ≥32K 深窗刻意独占步——时间线上呈"PP/TG 轮流"，是设计而非缺陷。
- **约束二：步时叠加非重叠**。混排步 time ≈ PP_chunk + TG_rows，同流 tok/s 被摊薄；V100 kernel
  队列串行，无步内流级并行。冷风暴实测（并行 PP 风暴 TG 1.3-4.5 vs 串行暖流 18+）证明深窗混排
  对 wall time 净负。
- **约束三：VRAM/ring 挤压**。深窗 PP 大步占 ring 槽，混排压缩可驻留 decode 数。
- **真收益需要**：decode 行插入 6 卡 PP 微批流水中段（步内计算/带宽重叠）。属上游结构性工作，
  暂不立项；`--long-pipeline-micro 3072` 已是该方向现有形态。

## MTP 头与主流水重叠的理论收益（12-31 夜，stats 预算法）

- 现状：头串行同步——`step()` 在 verify+sample 之后跑 `d.step_rows`（`src/engine/lm.rs:16057`），
  全计入墙钟。boot 18:01 累计：`exec` 56.9 ms/步、`device`（头 pass+take-in）9.6 ms/步 ≈ 14.5%。
- 收益上限 = device 占比：完全隐藏单流 TG +14%（65→~74 口径）；只与 host 侧阶段重叠 ≈ +1-2%（无意义）；
  大头要求与下一步早期层并流（草案 pass 移到下一 verify 图内，或用 `head_on_peer` 让 5 级流水与 owner 头错峰）。
- 障碍：第 N 步草案 → 第 N+1 步 verify 的链式数据依赖不可提前；错峰需 `hidden_dev` 行多驻留一拍
  （#1181/#1183 路径），ring3 VRAM 贴边。
- 深窗下 C≥2 时 dr=0，device 主要是 prefill take-in（已有 deferred 部分重叠）；收益集中在 C=1 暖流档。
- 排序：轮转窗（层 2）与 revive 税之后——层 2 提升步率后本项相对占比稀释。

## 2027-01-01T03:00Z — PP 瓶颈调研裁决 + 上游机制盘点（512 锁定 boot，pid 2463063）

### 03:00Z 快照（conv 512 档回退后 40min）
- held 510.5/512 GiB（贴顶）、chains 87,772、trim=13 次/40min、freeze=0、
  alloc_fails=upload_fails=revive_aborts=0、ram_avail 128 GiB、tier du 536G。
- 512 档夜间低流量下 trim 13 次属预期常态（cap 贴顶循环），无恶化信号；
  decode 聚合 51.9-58.2 tok/s（2 流）。

### PP 调研结论（复算 boot 累计计数器，25min 活跃 boot）
- prefill: link=21.45 TB、experts_streamed=21.16 TB（98.7%）、939 s / 139 steps
  → link 均值 22.8 GB/s/卡、~152 GB/step、~34 MB/prompt-token 专家流。
- 口径修正：`link` = host→GPU 主机链路字节（snapshot.rs legion_share），
  物理 = 每卡 2×NVLink2 C2C = 50 GB/s 满标；非岛间 GPU-GPU PCIe。
  22.8 GB/s 仅满标 46% —— 未饱和；SM 14-19%、device 读 28 GB/s
  → PP 慢是**串行等待**（stream 未 overlap compute + PP 逐级排队），非带宽墙。
- 跨岛影响在 host 专家页 NUMA 摆放：numa_maps 显示进程 host 池
  N0 80.5 GB / N8 49.5 GB（GPU0-2∈N0、GPU3-5∈N8，跨岛=SYS 经 socket）。
- 机制归属确认：decode hit_rate 0.988 vs prefill 每步整层换血；
  expert_cache_misses 431K → 431K×~38.4 MB ≈ 16.5 TB，**miss 数×专家字节 ≈ link 字节**
  —— 每次 miss 整专家搬运，无 overlap、无去重。属策略性搬运，非模型必需。

### 上游已存在、生产未启用的机制（bin-1231 serve --help 核实）
- **--prefill-staging**：prompt 独占 stage 时，同 NUMA 空闲 NVLink peer
  从 host 经自己链路帮拷每层专家（Maya 式）；AC922 实测单卡入口
  ~70→~135 GB/s。输出不变。生产 argv 未启用 —— 头号候选。
  约束：peer 必须同岛 NVLink 对；外置卡(32GB pair)禁跨岛 P2P 纪律仍适用。
- --expert-swaps-device：per-stage 换入预算（默认 24/pass），可对
  link 空闲多的 stage 单独加宽。
- --expert-fill-per-step（默认 8）：restore 回填分批/步。
- --expert-split-misses：按上轮 miss 量测重切每层 slot 数。
- --ssd-prefetch router 式预取：仅 GLM-5.3-Flash NVFP4 路径，本模型不适用。
- --cpu-expert-share：x86 AVX2 专属，POWER9 关闭（默认 0）。
- 已启用：--experts cache、--expert-heat-pass-cap 1、--expert-profile
  /data/work/expert-profile-legion.bin、--prefill-ring。
