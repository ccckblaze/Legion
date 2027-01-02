# AC922 参考实现研究：`lapilli-v100`（Basalt 0.11.0 的 V100 sm_70 移植）

**范围**：仅静态阅读其文档与源码，并把其文档给出的实测数字换算成可比口径；本轮**未做任何 dev / 生产实测**。
分析对象 `/Users/steven/Projects/LLM/refs/lapilli-v100` @ `de0874866`（v0.18 = Basalt 0.11.0 `14a54d72` 的移植分支）。
我方基线 `/Users/steven/Projects/LLM/legion-gh` @ `d4fee966`（分支 `fix-empty-text-part`）。
衔接文档：`/Users/steven/Projects/LLM/legion-gh/docs/ac922-pp-scheduling-static.md`（下称"静态分析"）、`/Users/steven/Projects/LLM/legion-gh/docs/ac922-lapilli-mechanisms.md`（power9 移植研究）、`/Users/steven/Projects/LLM/legion-gh/docs/ac922-tg-step-rate.md`、`/Users/steven/Projects/LLM/legion-gh/docs/ac922.md`。
引用形如 `docs/v100.md:358`，参考仓根 `/Users/steven/Projects/LLM/refs/lapilli-v100`，我方仓根 `/Users/steven/Projects/LLM/legion-gh`。

---

## 0. 结论先行

1. **此前未分析该仓**。历史研究只覆盖 `refs/lapilli-ppc64le-power9` 与 `refs/Strata`；本轮补做，结论如下。
2. **同一代 V100、同族模型，prefill 3,008 / 3,547 / 3,438 tokens/s（4K / 16K / 32K），单流 decode conv 110 / struct 205 / prose 103 tokens/s（2×V100）**，见 `/Users/steven/Projects/LLM/refs/lapilli-v100/docs/whats-new/v0.18.md:50` 与 `:27`（`basalt-bench -t conv,struct,prose -p 4096,16384,32768`，seed 7，warm 轮）。差距首要原因不是内核，而是**并行形态**：该仓对 Flash-Next 推荐 `gpu-mode peer`（主卡跑全部层，第二卡做专家与 prompt stage），不是层切分流水线并行，见 `docs/architecture/multi-gpu.md:20-22`、`docs/models/qwen38-flash-next.md:77`。
3. **它在文档里同口径承认了层切分的代价**：`docs/models/qwen38-flash-next.md:73-74` —— 专家从 RAM 流式载入、跑 `peer`、**或跑层切分时，每个 chunk 都要重新流式载入专家**。这直接加固静态分析 §1 的"每 token 28.4 MB、有效命中率≈0"模型：**它是绕开而非修好流水线并行**。
4. **跨卡聚合同样不乘算**：全专家驻留单卡时 2 / 3 / 4 / 8 路回答的聚合速率 357 / 434 / 486 / 586 tokens/s（8 路仅为 2 路的 1.64 倍），见 `docs/v100.md:195-199`；而 `k8v4` 与流式 `fp16` 的 KV 没有共享窗口注意力内核，其 slot 只能轮流使用单流窗口，"总量比单流还低约十分之一，不是多流的收益"，见 `docs/models/qwen38-flash-next.md:106-107`。**"聚合速率≈卡数线性倍数"这一预期，在同族最优实现里也不成立。**
5. **把手顺序需要调整**：静态分析 §9 排在首位的"放大 micro-chunk"应降级（原因见 §4 与 M5）；前置两项改为 **M1 prefill 不侵占 decode 的专家驻留** 与 **M2 以 decode 轮次为节拍、给 prefill 记 token 预算的交错执行**。

---

## 1. 可比性口径（先钉死尺子，再比数字）

| 维度 | `lapilli-v100` | 我方 AC922 生产 | 可比性 |
|---|---|---|---|
| GPU | 2×V100-SXM2-32GB（同桥，NVLink 互联） | 6×V100-32GB，3+3 两岛，岛内 NVLink、跨岛 PCIe | 不可直接换算跨卡字节与链路带宽 |
| 并行形态 | `gpu-mode peer`（主卡全层） | 流水线并行 6 stage（`--pipeline-groups 6`） | 形态差异是首要差异 |
| 模型 | Qwen3.8-Flash-Next（同族） | Qwen3.8-Flash-Next 同权重 | 可比 |
| KV 形态 | fp16 / int8 / k8v4 + elastic KV（`docs/models/qwen38-flash-next.md:52-65`） | `--kv-host-tokens` 主机分层 | 机制同类，参数不可照搬 |
| 内核 | sm_70 专用：FP16 tensor core + dp4a 位精确、L2 仅 6 MB（`docs/v100.md:30,81-84`） | 同为 V100 sm_70 | 内核结论可借鉴 |
| 负载 | 合成 prompt 4K / 16K / 32K | 本 boot 421 条中 385 条 prompt ≥ 100K 的深窗 agent 混流 | **绝对值不可互验** |

**与口径无关、可直接移植到我们的三条**：批次窗口行数上限（M9）、`DraftCost` 拟合式（M10）、prefill 不侵占 decode 专家缓存（M1）。
---

## 2. 逐机制清单（机制 / 其代码或文档位置 / 其文档实测 / 我方现状 / 判断）

### M1 prefill 不侵占 decode 的专家驻留（最值得先做）

- **机制**：prompt 读取的缓冲优先放在专家缓存**之外**；只有卡上没有富余空间时，才向专家缓存借**尾部**若干槽，并且每层保留"最近使用前缀"不被借走。
- **位置**：策略 `docs/running.md:129-133`（"卡上有空闲显存时，读取把缓冲放在专家缓存之外，解码 slot 的专家原地不动，因而不改变其回复"）；实现 `src/core/expert_tier_loan.cpp:33`（`ExpertTier::lend_block`）、`:23`（`kLoanStep = 2 MiB` 对齐）、`:44`（按 `arena - bytes` 算保留前缀）、`:66`（`keep_hottest`）、`:68`（`shrink`）、`:71`（`loan_owner_` 归还）。
- **其文档实测**：`docs/v100.md:366-371` —— 2,680 个缓存槽在 300 / 4,000 / 16,000 token 的 prompt 下分别保留 2,489 / 2,293 / 1,501；prefill 分别快 72% / 22% / 8% / 7%；**回复的前 64 token 快 54%**，因为它们的专家 97% 仍在卡上（此前是 72%）；质量门 KLD 0.8543 对 0.8541；借出需缓存旁有 1 GiB 空闲，不足则退回旧行为（`--exp ds_arena_loan=0`）。
- **我方现状**：`src/residency/experts.rs:574-587` 的 `stage_copies` 在每个 pass 把该 pass 全部未驻留专家（`table[e] >= n_slots`）纳入搬运集合；boot B 的专家回填 swap 率 0.94/步 对 对照组 0.33/步，同期深窗单流 17.2 → 9.4 tokens/s。
- **判断**：**最对症**。我方 decode 侧 `hit_rate` p50 0.988 说明驻留机制本身没问题，问题在 prefill 期间把驻留打穿。M1 可能同时是"暖路每轮 3.5-4.2 s 固定税"与"prefill 有效命中≈0"的共同上游。形态为代码票（需要在我方 staging 缓冲与专家 arena 之间引入"有富余则不借、必借则保留每层最热前缀"的策略），不依赖并行形态改造。

### M2 以 decode 轮次为节拍 + prefill token 预算（第三条路）

- **机制**：prefill 不整块独占引擎。每轮 `rows` 行的 decode 之后，chunk 允许读取 `model::step_tokens(rows) = 2048 - rows` 个 prompt token；chunk 拥有最高流优先级、windows 最低，并有 `beside_yield` 让短内核不必排在长内核之后。
- **位置**：`docs/architecture/continuous.md:174-177`；优先级与 skip-ahead `docs/architecture/continuous.md:74-84`（只在 chunk 边界让路；同优先级只让给长度≤一半的请求且最多两次；更高优先级不限次；**已有更高优先级在跑时 read 不启动**）；阈值 `docs/running.md:121-127`（Flash-Next 一次可背 16,384、更长在 8,192 的 chunk 之间让 slot 解码；**2×V100 `peer` 下这两个数字是 8,192 与 4,096**；`--peer-exclusive` 或 `--kv-resident` 且专家全在 RAM 时才让 slot 等整次读取）。
- **我方现状**：SLO 目标（`--itl-target` / `--ttft-target` / `--decode-floor`）与 `--pipeline-groups > 1` **互斥**，`src/engine/lm/slo.rs:56-85` 明确拒绝（理由：groups 在流水线各 stage 上一次跑一个 group 的一步，步时不度量任何单条流的 ITL）。生产带 `--pipeline-groups 6` ⇒ SLO 分支被拒。观感即"必须等所有 PP 结束，TG 才上来"。
- **判断**：M2 给出的是**第三条路**——不用打开被互斥禁用的 SLO 估计器，而是把"每轮 decode 之后允许喂多少 prompt token"做成引擎节拍的固定预算。这与"总体 wall time 最优 + 不让请求大面积超时"的目标同向。属于静态分析 §9 中"交错"路线的具体可实现形式。

### M3 跨卡回传加权和而不是 per-expert 行

- **机制**：第二卡读完 prompt 后，不再每 token 每个被选专家回传一行 FP32，而是**按 router 权重就地加权求和**，每 token 只回传一行 FP16。
- **位置**：`docs/v100.md:355-361` —— 7,700 token 时单层约 370 MB 降到约 63 MB，链路是 PCIe x4；相对同版本关闭该优化：1,024 token 快 7.9%、4,096 快 13.0%、8,192 快 20.5%、16,384 快 24.1%；质量门 KLD 0.8541 对 0.8550、首选项命中率 70.34% 对 70.36%；缓冲约 90 MiB；`--exp ds_peer_sums=0` 回退。通用形态 `src/models/qwen4exp/prefill/peer.cpp`（`sums16` / `sums10` / `acc_fused` / `pieces`），行字节 `n_embd * (sums16 ? 2 : 4)`，见 `src/prefill/peer_share_cuts.hpp:30-32`。
- **我方现状**：我方有 `--prefill-peer-stage`，但**回传形态未核对**（是 per-expert 行还是加权和）。
- **判断**：**先核对再谈收益**。若我方 peer stage 回传 per-expert 行，这一项是纯字节数削减，跨岛 PCIe 上收益方向明确；但数值口径会变（对方明说"回复的最后几位会变"），需要位一致性/质量门口径。**不宣称收益百分比**。

### M4 CPU 与链路按实测成本分摊 + 链路计量口径

- **机制**：启动时用约 20 ms 标定三件事——一个专家算 1 行与 `MAXT` 行各自的 CPU 耗时、该专家 blob 字节、以这种拷贝实测的链路 GB/s（跑两遍取最好）；随后 prefill 按"未驻留 ∧ 有 host 副本 ∧ 非 peer 独占"的集合，按行数升序，用 `cpu_takes(costs, rows, link_us, laned)` 决定哪些专家交给 CPU 算，双 lane 时只给行数较少的一侧。
- **位置**：标定 `src/models/qwen4exp/prefill/cpu_costs.cpp:41`（`measure_cpu_costs`）、`:53-56`、`:69`；决策 `src/models/qwen4exp/prefill/cpu_experts.cpp:140`（`costs.known() && !chunk.laned` 才放开 `INT32_MAX` 行）、`:142`（**用 `host_res` 的实际放置位置而不是缓存表**）、`:163`（`cpu_takes`）；入口 `--prefill-cpu-share`，见 `docs/models/qwen38-flash-next.md:75-76`（"RAM 里的专家，CPU 在链路搬运其余的同时尽量算，按本机成本；`--prefill-cpu-share` 可设固定份额"）。
- **关键工程细节**：`cpu_experts.cpp:140-145` 说明**按缓存表估算一层的工作量会高估 4-12 个专家的链路工作量**——必须用实际放置结果。
- **我方现状**：静态分析 §5 已把"跨岛链路 23.1 GB/s 已打满"纠正为 **C2C 68.5 GB/s 口径下的 33-43%**（`docs/ac922.md:19-25`、`src/server/stats.rs:709-720`）。我方 prefill 侧没有 host 计算臂。
- **判断**：**与参考实现冲突的一项**（见 §3）。对方在 V100 上把 host 计算作为默认路径，我方此前判负。若重做，必须补齐三件套：成本标定、pinned host 副本、按行数升序 + 双 lane 只给少者，并单列 CPU/GPU 舍入差异口径（`cpu_experts.cpp:131-133` 明示两者舍入不同）。缺任何一条的 A/B 都不足以判负。

### M5 两半相差一步的软件流水

- **机制**：超过 2,048 token 的 chunk 在层间作为两半前进，第二半落后一步；算一半时另一半的专家正在过链路，从而隐藏链路等待。
- **位置**：`docs/v100.md:149-152`（v0.14→v0.16 使 2×V100 Flash-Next prefill 快 2.0-2.3 倍）；`src/models/qwen4exp/prefill/layout.cpp:244`（`lanes_min()`）、`:252-253`（`lane_rows(T)` 只在 `mmq_plan().v70_all` 即每层专家都走 V100 内核时生效）、`:485-487`（`two_lanes()`）；`src/models/qwen4exp/prefill/common.hpp:123-125`（`kLanesMin = 2049`；注释说明低于此值两半的等待成本高于其隐藏收益：单 lane 在 2,050 以下快 3-8%，2,050-2,700 之间慢 1-5%）；判定点 `src/models/qwen4exp/load/prompt_split.cpp:36`、`src/models/qwen4exp/serve/prompt_split.cpp:33`；互斥 `run.hpp:165`（`stream_all = !laned && ...`）。
- **判断**：该机制**以"主卡拥有全部层"为前提**（`docs/architecture/multi-gpu.md:196-198`：V100 上不做 stage 切分，改为 `Prefill::two_lanes`）。只有在我方也转向 peer 形态时才成立；保留 6 stage 流水线时不可用。列为 P2。

### M6 判负的 overlap / 投机预取（纪律级结论）

- **机制与判负证据**：`src/models/qwen4exp/prefill/common.hpp:86`（`copy_ahead_on()` 对 `volta_primary()` 返回 false）、`:98`（`pinned_skip_on()` 在 Volta 关：16K 跳 1386/1389 对 不跳 1449/1449）、`:109`（`early_act_upmix_min()` V100 取 0）；机制本体 `src/models/qwen4exp/prefill/ahead.cpp`；`docs/v100.md:331-335`（Basalt 0.11 的 `ds_early_copies`：attention 2.39→2.97 s，4K −3.1%、8K −7.8%）；`docs/v100.md:388-418` 的 "Tried and left out" 表含"路由确定之前预拷专家平均 −1%"。
- **原因**：拷贝内核与 attention 内核争抢同一批 SM 与 L2（V100 仅 6 MB L2，`docs/v100.md:81-84`）。
- **判断**：**纪律级**。我方提出的"PP 阶段提前为 TG 筹备数据"方向本身不错，但**预取必须挂在路由结果已确定之后**；在路由确定之前做投机预取，在这台机器上两家实现都测出负收益。

### M7 跨卡容量分层（冷专家副本）

- **机制**：`peer` 形态下第二卡的剩余显存放主卡**最冷**专家的副本，主卡被 elastic KV 挤出专家时"该专家已在第二卡上"，不必回落到 pack 文件。见 `docs/models/qwen38-flash-next.md:44-48`。
- **判断**：对症我方两岛结构，但应走 **host-staged copies**（本岛 host NUMA 内存）而不是 P2P，与本仓 M12 的 P2P 结论一致。列为 P2。

### M8 在途专家不可被驱逐

- **机制**：换出轮次不得取走"往第二卡的拷贝尚未落地"的专家——否则该专家两边都占、RAM 副本让出，之后的 prompt 只能从 pack 文件重取（约 14 个）。修复后为 0，prefill 快 1.4%（±0.4，4,096 与 16,384 token），`--exp skip_incoming=0` 回退。见 `docs/v100.md:362-365`。
- **判断**：机制正确、代价小，值得登记核查我方是否存在同类竞态；但**量级（1.4%）不足以解释我方 0.94/步 的 swap 率**，不能当主因。

### M9 slot 预留数量与批次窗口宽度

- **机制**：窗口行数按 slot 数预留，预留多则缓冲占用多、留给专家缓存与 KV 的少；反过来窗口不得窄于 slot 所需行数，否则每轮拆成多个窗口更贵。见 `docs/architecture/batching.md:55`（`model::batch_window_rows(slots, window, cap)`）、`docs/models/qwen38-flash-next.md:100-102`（"批次窗口按 N 个 slot 定尺寸，更多 slot 留下更小的专家缓存"）。
- **硬上限**：V100 上 Flash-Next 每批次 slot 上限 16 行（单独占窗口 32 行），依据是设备规划器 256 条目 `kDmCap`、每 token 10 个专家 ⇒ 25 行，V100 取 16；宽于 16 会退回按行重读。见 `docs/architecture/continuous.md:142`、`docs/v100.md:189-190`。
- **判断**：直接回答"预留 16 slots 是否影响性能"——**会，但机制是缓冲挤占专家缓存与 KV，不是调度器空转**。我方公式已核对（2027-01-01，见 §5 P1-4 行与 §6a）：上游无 `batch_window_rows` 同形物，步形由 KV pool + `--max-batch-tokens 4096` + `--long-lent-step-cap 16384` 约束，slot 预留本身不额外按行挤占缓存。

### M10 `DraftCost` 拟合 `t(R) = a + b·R + c·U(R)`

- **机制**：从窗口实测时间拟合窗口时间关于行数 `R` 与 `R` 行**期望去重专家数** `U(R)` 的关系，加上 drafter 自身耗时，再按接受概率降序发放 draft，直到期望 tok/ms 不再上升。见 `docs/architecture/continuous.md:196-199`、`:220`；V100 上 Flash-Next 的多 slot 轮次走此路径，`BASALT_EXP_DRAFT_COST=0` 关闭，见 `docs/models/qwen38-flash-next.md:110-111`。
- **判断**：**这正是用户要的 PP / TG 复杂度换算骨架**：`a` 对应我方实测的暖路 3.5-4.2 s 每轮固定税，`c·U(R)` 的饱和项正是"聚合不乘算"的解析解释（行数增加带来的专家去重集合趋于覆盖全部专家，边际收益→0）。与上游 #592（DFlash 在 V100 上为每个宽度定价）的关系已裁决，见 §5 末尾：**MTP 形态不经过该路径，嫌疑解除**。

### M11 准入、抢占与会话亲和

- **准入**：整段 prompt + 首个窗口的显存能背下才准入（`admit_room`），否则排队 `BWAIT`。见 `docs/architecture/continuous.md:37-42`。
- **抢占**：池无法背下某运行 slot 的下一窗口时，抢占**最新** slot，cells 与 running state 换入 RAM，恢复时**最老优先**；文档明确"以换入换出代替 recompute，什么都不重读"。见 `docs/architecture/continuous.md:43-56,85`。
- **会话亲和**：请求带 session 头时优先派到已持有该会话 K/V 的 slot；无 session 时按最长共享前缀、再按 LRU。见 `docs/running.md:107-119`。
- **判断**：三条都与我方深窗 agent 负载直接相关。会话亲和在我方是纯调度层改动、风险低；抢占换入换出与我方已有的 conv-tier 机制同类，可作为"冷风暴整形"的机制化替代（优于让冷 prefill 硬抢）。列为 P3。

### M12 内核与拷贝队列（登记备查）

- **L2 只有 6 MB**：一个内核读的权重会把下一个内核需要的内容连同其代码一起挤出 L2；用 cache-streaming 提示 `ld.global.cs` 让权重行最先被淘汰。见 `docs/v100.md:30,81-84`。
- **拷贝队列**：一层专家一起发（每次 launch 至多 192 个，`docs/v100.md:148`）；**读 host-mapped 内存限 16 个 block**（更多 block 等待链路会填满所有请求都要经过的队列，`docs/v100.md:155-158`；2/4/6 block 实测慢 2-9%，`docs/v100.md:406`）；**小拷贝不得排在数百个专家拷贝之后**（`docs/v100.md:158`）；两条串联链路分 ≤8 段流水。
- **P2P**：`docs/v100.md:401` —— 两张 V100 的 direct copies "在测试机上返回错误数据：默认关闭"。
- **判断**：与我方"外置卡无 NVLink、调用 P2P 必崩"**同向的独立证据**（两家各自踩到）。拷贝队列优先级是可低成本登记核查项：我方 copy engine 队列是否被大专家拷贝独占。

---

## 3. 交叉校验：我方既有结论 vs 参考侧证据

| 我方结论 | 参考侧证据 | 判定 |
|---|---|---|
| micro-chunk 放大判负（`docs/ac922-pp-scheduling-static.md` §2、§9） | `docs/models/qwen38-flash-next.md:71-75`：全专家驻留单卡时 chunk 上限降到 16,384，"更长 chunk 的专家缓存借出，其 PCIe 回填成本高于节省"；`docs/v100.md:368` 也显示 16,000 token 时仅剩 1,501/2,680 槽 | **一致**（对方用 loan 机制缓解，而非放大 chunk） |
| `--long-dataflow-async` 判负（`/Users/steven/Projects/LLM/legion-gh/AC922-next-iterations.md:226`） | Volta 关 `copy_ahead_on` / `pinned_skip_on`；`ds_early_copies` 在 4K −3.1%、8K −7.8%（`docs/v100.md:331-335,416`） | **一致**：V100 上拷贝与计算争抢同一批 SM/L2，异步预取不划算 |
| host 计算专家判负 | 参考侧 `--prefill-cpu-share` 是 **V100 默认路径**（`docs/models/qwen38-flash-next.md:75-76`） | **冲突**：须按 M4 三件套（成本标定 / pinned host / 行数升序 + 双 lane 少者）重做，且单列 CPU-GPU 舍入差异口径，否则前判不成立 |
| 外置卡无 NVLink ⇒ P2P 必崩，禁入生产 | `docs/v100.md:401`：两张 V100 direct copies 返回错误数据，默认关闭 | **一致**（两家独立证据） |
| 路由门仅在 `stages == 1` 生效（`src/engine/lm.rs:6745-6747`、`:6750`） | `docs/architecture/multi-gpu.md:196-198`：stage 切分只在无 slot decode 时启用，**V100 上不使用 stage 切分** | **一致**：对方以"避开 stage"替代"在 stage 下修门" |
| SLRU 暂缓（另线程评估价值） | `src/core/expert_tier_loan.cpp:66` 的 `keep_hottest` 保留每层最热前缀；其 victim quota 类改动在 V100 上 −25.5%（`docs/v100.md:388-418`） | **部分支持**：热前缀保护值得做，全局配额化替换在 V100 上有反例 |
| looped 外挂判废 | 参考侧无对应机制 | **不冲突** |

---

## 4. 对既有静态分析的影响

- **加固**：§1（层切分每 chunk 重搬专家，被 `docs/models/qwen38-flash-next.md:73-74` 直接印证）、§5（聚合不乘算在同族最优实现里同样存在，`docs/models/qwen38-flash-next.md:106-107`、`docs/v100.md:195-199`）、§7（跨岛链路未打满，对方也没有把链路当第一瓶颈）。
- **修正把手排序**：§9 首位的"放大 micro-chunk"**降级**——对方在同一代硬件上用"不侵占驻留 + 交错预算"取得收益，且明确写了放大 chunk 的反向成本；改为 **M1 → M2** 前置。
- **未推翻任何硬结论**。本轮净新增事实是"我方 SLO 分支被 `--pipeline-groups > 1` 硬拒"（`src/engine/lm/slo.rs:56-85`）与"对方的交错机制不依赖 SLO 估计器"（M2）这一对组合：**交错不必等到解除互斥才能做**。

---

## 5. 把手优先级（本轮判定）

| 序号 | 把手 | 形态 | 依据 | 开工前必须核对 |
|---|---|---|---|---|
| P0-1 | prefill 与 decode 专家驻留解耦：有富余则缓冲不入 arena，必借则保留每层最热前缀 | ~~代码票~~ **已实现（M1 核实）**，转实效观测票 | M1 | 已核：生产默认自动 spread keep，boot 日志 kept_mib 4822-8092/卡 |
| P0-2 | decode 轮次为节拍 + prefill token 预算的交错执行 | 代码票 | M2 | 我方是否有可复用的 chunk 边界让路点；预算值（对方 2048 − rows，V100 阈值 8192 / 4096） |
| P1-1 | 跨卡回传改加权和 | **撤销（M3 核实：前提不成立）** | M3 | 我方 peer-stage 搬运权重非回传激活，无对应通路 |
| P1-2 | 在途专家不可驱逐 | **已实现（M8 核实）** | M8 | `src/residency/policy.rs:483` `Slot::Filling(_) => None` |
| P1-3 | prefill 的 host 计算成本臂 | 代码票 + 重测 | M4 | 成本标定入口、pinned host 副本、行数升序、双 lane 分配、舍入差异口径 |
| P2-1 | 跨岛容量分层（本岛 host 冷专家副本） | 代码票 | M7 | 走 host-staged copies，不用 P2P |
| P2-2 | stage 内两半相差一步流水 | 代码票（依赖形态） | M5 | 仅在保留 6 stage 时评估；peer 形态下不成立 |
| P1-4 | M9 批次窗口随 slot 数挤占缓存的公式核对 | 事实核查 → 已闭（见 §5） | M9 | 上游无 `batch_window_rows` 同形物；我方以 KV pool + `--max-batch-tokens 4096` + `--long-lent-step-cap 16384` 约束步形 |
| P3-1 | 拷贝队列分优先级 / host-mapped 读限流 | 核查后决定 | M12 | 我方 copy engine 队列是否被大专家拷贝独占 |
| P3-2 | 抢占换入换出 + 会话亲和 | 代码票（调度层） | M11 | 与 conv-tier 现有机制的边界；session 头集合 |

**明确不做**：路由结果确定之前的投机专家预取 / 提前量拷贝（M6，两家独立测出负收益）。

### P3-1 拷贝队列核查结论（2027-01-02，代码 = bump-0102 / b7012fec）

- **结论：我方 copy 通道已按用途分流，不存在"单一队列被大专家拷贝独占"的结构。**
- 每设备专家缓存持有一条专用非阻塞 stream（`src/residency/cuda.rs:2384-2439` `Copier`，DMA 引擎、不占 SM）；
  host-RAM 回填使用独立成对的 fill stream（`src/residency/experts.rs:6206-6213`），且每批至多
  `3 × RAM_FILL_BATCH = 48` 个专家入队、落地后再续（代码注释明示目的：整队入满会把引擎自身的 swap 拷贝拖到整个回填之后）；
  peer staging 各自持有一条 `Copier`（`src/residency/staging.rs:88,424`）。三条通道互不共享队列。
- swap 拷贝另有分节奏机制 `swap_pace`（`src/residency/cuda/swap_pace.rs`）：按层事件门控、摊到 32 个 share 层内落地，
  但**启用条件是 CPU expert share 且无界 host tier**（模块头注释），我方 `--experts cache + nvfp4-stage` 形态不落入该路径——
  我方 swap 直接排在缓存 copier stream 上。暖态 hit 98.8% 下 swap 量小，不构成独占；prefill 期字节大头在 staging/回填通道。
- 因此剩余的真实约束不是"软件队列优先级"，而是**单一 host→device PCIe 链路的带宽分配**：三条 stream 共用同一条物理链路，
  限流粒度已由批大小（48）与回填层数（fill16）表达。M12 的"分优先级"在我方的可实现形态=对 staging 通道的每步预算，
  该预算已存在（`LEGION_DEBUG_RAM_FILL_LAYERS`）；**无需新代码票，P3-1 关闭**。跨岛链路的削减归 P2-1（本岛 staging）与 P0-2（交错节拍）。

---

## 6a. 前置事实核查（2027-01-01 完成，代码 = bump-0101 / baf43928）

- **P0-1（M1）→ 判"已实现，核查失效"，改立观测票**。我方 `--prefill-keep-cache` 缺省即自动 spread keep：每层保留长 prompt 步骤留下的 VRAM 所容得下的最热缓存，staging 缓冲由借出槽的分配构成且只装未缓存专家（`src/cli/serve.rs:585-620`，`src/residency/mod.rs:368-394`）。生产 boot 2850069 日志证实生效：`long prompts keep less... kept_mib=8092/5273/4822`（六卡）+ `keep the hottest cached experts`。`--prefill-keep-repack` 默认 40960 亦在。因此"prefill 打穿透驻留"不是缺机制，而是 keep 量（每卡借出约 5-7 GiB/8 GiB）与 swap 回补率的权衡——上游 help 明示 keep≠0 时 greedy 输出会变，`public_command/options.rs:129` 的官方 4 卡矩阵显式 `prefill-keep-cache 0`（输出中立）。下一步是量生产 prefill 期间的驱逐 swap 率与 hit_rate，而不是写代码票。
- **P1-1（M3）→ 判"前提不成立"，撤销**。`--prefill-peer-stage` 回传的不是激活，而是**专家权重**：peer 内核从 host 读每层未缓存专家、经 NVLink 写入本卡 staging 缓冲（`src/residency/staging.rs:34-40`，`src/residency/cuda.rs:2506` `PeerPuller`），"same bytes in the same places"，全部计算在本卡、输出位一致。Lapilli M3 的场景（peer 计算专家后按 token 回传 per-expert FP32 行激活，改加权和 FP16）在我方代码中不存在对应通路；我方跨岛链路的字节大头是 prefill 权重流（boot 实测 16.4 TB 中 ~96%），M3 的削减口径不适用。若要引入"peer 参与计算"，那是 M4 族的 host/peer 计算分摊问题（P1-3），不是回传格式改造。
- **P1-2（M8）→ 判"已实现"**。victim 候选在 `src/residency/policy.rs:483` 显式 `Slot::Filling(_) => None`：拷贝未落地的槽永不被换出。与对方实测一致，量级 ≤1.4%，无遗留工作。
- **§6 未核对清单更新**：peer-stage 回传形态已核（见上，撤销）；在途专家驱逐已核（已实现）；#592 草稿宽度定价在 6 卡 PP 下的激活条件仍待 dev 复现裁决；批次窗口缓冲随 slot 数公式、copy engine 队列共用与否仍待核。
- **§6 未核对清单更新（2027-01-01 第二轮）**：peer-stage 回传形态已核（见上，撤销）；在途专家驱逐已核（已实现）；**#592 已核（见上，解除嫌疑）**；批次窗口缓冲随 slot 数公式、copy engine 队列共用与否仍待核。
- **#592 草稿宽度定价 → 判"不适用于我方生产形态"，嫌疑解除**。`DepthModel::block()` 分支仅在 `block_drafts().is_some()` 时进入（`src/engine/lm.rs:9781-9788`），而 `block_drafts` 唯一实现是 DFlash v2（`src/spec/dflash.rs:1962`，需 `cfg.v2.is_some()`）；MTP 头走 trait 默认 `None`（`src/spec/mod.rs:260-262`）。我方生产 `--spec mtp --spec-k 2 --spec-draft mtp-*.gguf` 不落入 BLOCK_FIRST/跨桶定价路径。当前 boot（2850069，运行 6h41m）累计口径复核：decode **4.04 GB/token**（3.482 PB / 858,509 tok）、prefill **1.40 MB/token**（255.8 TB / 187.8 M tok），无 boot B 报的 22.4 GB/tok 量级——boot B 字节膨胀归因于 #592 的假设作废；若该回归复现，需另立嫌疑（MTP 头配置 `mtp_mib` 53→76 的变更方向仍开放）。

## 6b. P0-2（M2）静态核查（2027-01-02 完成，代码 = bump-0101）

M2 的三要素在我方引擎里**全部存在同形机制**，但它们组合的通路被一个 gate 截断：

1. **chunk 边界让路点已存在**：`Executor::set_prompt_stop`（`src/model/core/exec.rs:4241`）可在
   micro-chunk 边界提前终止正在跑的 prompt step，由 `arrived.watch()` 在有新请求到达时触发
   （`src/engine/lm.rs:14957-14959`）；`prompt_steps_stop()`（`:4250`）在 dataflow step 内不可用
   （无轮次），其余流水线步可用。这正是对方"只在 chunk 边界让路"的对应物。
2. **prefill token 预算已存在**：步预算 `budget = max_batch − decoding.len()×n_tok`
   （`src/engine/lm.rs:15408`）与对方 `2048 − rows` 同构；riders 形态（#707，`:15385-15392`）让
   decode 行与其余 prompt 在 lead prompt 的 micro-chunk 之间同步步进。
3. **自适应 micro 尺寸已存在但是被 gate**：`--pipeline-auto`（#1467，`src/engine/lm/pipe_auto.rs`）
   就是"decode 轮次节拍 + prompt 按长度定预算的交错执行"的上游实现：`m = sqrt(n·(a/b)/(s−1))`、
   `STEP 32768 / STEP_WHOLE 16384`、请求到达在 micro 边界截步。**但 `resident` 判定要求
   `exec.model().experts().is_none()`（专家全驻留）且无 ring（`src/engine/lm.rs:9952-9957`），
   我方生产是 `--experts cache` 流式形态 ⇒ 直接判 off**（模块注释同样记载：cache 下大 micro
   曾对短 prompt 更慢，#1368）。
4. decode-floor 反向让路（`floor_owes`，`src/engine/lm/slo.rs:695`）确认是 SLO-only，
   与 SLO↔groups>1 互斥一致，不是一条独立通路。

**结论**：P0-2 不新建调度机制，改立为**适配票**——把 #1467 的 auto micro + chunk 边界截步
移植到 expert-cache 流水线形态：预算与截步点现成，缺的是 cache 形态下 micro 尺寸的成本模型
（对方 `a + b·m` 里 `a` 是权重读；cache 形态 `a` 还应含每 micro 的 miss 等待，最优 `m` 因此不同）
与 `--long-lent-step-cap 16384` 既有借出预算的合并口径。风险点：#1467 明说 cache 下大 micro
更慢的历史测量——适配票第一步应是在 dev 用 cache 形态复测 `micro ∈ {512, 1024, 2048, 3072}`
× prompt 长度网格，验证 `sqrt` 式在含 miss 等待后是否仍成立，再谈开生产开关。
- **P1-4（M9）批次窗口公式 → 判"无同形物，核查关闭"**。上游无 `model::batch_window_rows(slots, window, cap)` 等价函数：我方步形由 KV pool 分配 + `--max-batch-tokens 4096` + `--long-lent-step-cap 16384` 约束，批次宽度按当前步内已就绪行数聚合，不按 slot 预留数预分配行缓冲。因此"预留 16 slots ⇒ 16 行窗口挤占专家缓存"这条链不成立；slot 预留的实际代价只是 KV/会话槽位占用，与对方 `kDmCap=256 条目 / 每 token 10 专家 ⇒ 25 行` 的设备规划上限无对应物。对方 16 行硬上限的结论（宽于上限退回按行重读）仅作背景参考。

---

## 6. 未验证范围（本轮零实测）

- 拓扑不同：对方 2×V100-SXM2 同桥，我方 3+3 两岛且跨岛走 PCIe；**跨卡字节与链路带宽口径不可互相搬运**。
- 负载口径不同：对方是 `basalt-bench` 合成 prompt（4K / 16K / 32K），我方是深窗 agent 混流（385/421 条 prompt ≥ 100K）；**绝对速率不可互验**，只能比机制方向。
- 我方事实核对状态（2027-01-01 收口）：`--prefill-peer-stage` 回传形态已核（权重流，M3 撤销）；批次窗口公式已核（无 `batch_window_rows` 同形物，P1-4 闭）；在途专家驱逐已核（`Slot::Filling` 排除，P1-2 闭）；#592 激活条件已核（DFlash-only，嫌疑解除）。copy engine 队列独占问题已核（2027-01-02，P3-1 闭：三条专用 stream + 批间让路，见 §5 P3-1 结论）。**仍未核对**仅剩一项细节级：批次窗口行数上限与 `kDmCap` 类设备规划约束在我方内核里是否存在等价物（不阻塞 P0-2）。
- 本文不产生任何配置变更、编译产物或生产动作；所有收益百分比均引自对方文档在其硬件上的实测，**不构成对我方收益的预测**。

## 7. 与我方实测线（docs/ac922-tg-step-rate.md §11.14-16）的交叉校验（2027-01-02）

研究文档定稿时我方只有静态结论；§11 实测线收口后有四条互校，全部为**机制方向一致、参数不同**：

1. **聚合饱和形状双方独立实测一致**。参考侧 2/3/4/8 路 = 357/434/486/586（8 路 = 2 路 ×1.64，
   `docs/v100.md:195-199`）；我方 §11.14 四 boot 重放 conc=1→6 单流 40→13、聚合 40→79-100
   （conc≥3 后边际 ≤10 tok/s/流）。两条曲线同为饱和型且拐点都在 conc≈3-4
   ⇒ T-12.4 深度准入的 K 应取"边际聚合拐点"，而非卡数或 slot 预留数。
2. **M10 `t(R)=a+b·R+c·U(R)` 到我方口径的映射修正**：§11.15 暖针显示 33-token 尾仅付 0.2 s / 0 expert GB
   ⇒ 我方暖轮的常数项 `a`≈0，税几乎全在 `c·U(R)` 型项（每个溢出步再付一遍全域扫描）。
   tg-step-rate 文档旧表述"暖轮 3.5-4.2 s 固定税"应统一读作 **f(尾长溢出步数)**；
   P0-2 适配票的 `a + b·m` 成本模型在 cache 形态下 `a` 含 miss 等待、`b·m` 前还需加溢出项。
3. **冷风暴减速 = 参考侧 loan 机制防的那件事**。§11.14 冷 prefill 在场时暖流速率 -25~40%，
   即 prompt 缓冲把暖流在驻专家挤出后每步重流；P0-1（spread keep + fill16）已生效但
   §11.15 冷针 34.9 MB/tok 说明借出侧仍付全量。"实效观测票"待工作日早峰用同窗口径复核
   （冷 prefill 在场 vs 不在场两桶的暖流 decode p50）。
4. **§11.16 夜间 2.67 s / 39.3 tok/s 档 ≈ 参考侧形态的我方下界**：轻载夜间单流 39-40 tok/s
   与参考侧单流 conv 110 的差距来源与其文档自认一致——层切分每 chunk 重搬专家（其
   `docs/models/qwen38-flash-next.md:73-74`），我方 `--pipeline-groups 6` 保留该代价，peer 形态不在候选集
   （P2-2 同判断）。这是结构性代价，把手只能在字节与节拍（P0-2/P2-1）上找。

**仍未做**：P0-2 适配票第一步（dev cache 形态 `micro ∈ {512,1024,2048,3072}` × prompt 长度网格复测）
——dev 出借期，未占卡；工作日窗口恢复后执行。
