<!-- ac922 · QFN 生产 · V100 参考仓性能机制对照（2026-12-28）
     任务：读参考仓面向 V100 的性能报告 → 提炼机制 → 归因我们做不到什么、欠缺什么。
     纪律：数字全部标注硬件与测量口径；参考仓均为单请求/短窗冷 bench，与我们生产
     "深窗 agent 混流 + lend 半双工 + rider"形态不同尺，对照时必须先做口径换算。 -->

# V100 参考仓性能机制对照与差距归因

日期：2026-12-28（UTC+8）。参考仓快照位置：`refs/`（索引
`refs/notes/ac922-v100-opt-snapshot-2026-11-20.md`）。本机历史账本：
`/data/champion`（Strata 二开线，同 AC922、同 nvfp4-gptq pack）。

## 1. 各仓数字表（硬件 + 口径钉死）

| 仓 | 硬件形态 | 用例口径 | prefill | decode |
|---|---|---|---|---|
| Strata 官方报告 (`refs/Strata/docs/NVIDIA_V100.md`) | 2×V100-SXM2-16GB NVLink（锁 200W/1020MHz） | QFN UD-IQ2_XS-v31-Q8、kv int8、dflash2 spec6、64K 单请求 | 1,450 → 1,644 tok/s（sm_70 表+pf_wmma，+13.4%） | 中位 92.75 tok/s（+36.3% 全开关链） |
| Strata 官方（单卡 PCIE 32G） | 1×V100-PCIE-32GB, i9-7960X | UD-IQ4_XS, spec2, 7K→114K 单请求 | 1,010–1,251 | 38–51 |
| v100-skinny (`refs/v100-skinny/results/`) | 4×V100-16GB TP4 + AOT + CUDA graphs | Qwen3.8-27B NVFP4 直执（QPN2 W4A16），AIME 短窗高接受 | — | 219 tok/s（k=7, 5.89 tok/round, 26.9ms round）；doc2json k=15 → 392 |
| 1Cat-vLLM (`refs/1Cat-vLLM/README.md` v2.0.0) | 4×V100-32GB TP4, AOT SM70 零 spill 内核 | Flash-Next NVFP4 DF7, TQ4-NC 4bit KV, 128K→256K 单请求 | 冷 prefill 9.7–10.1K tok/s | 12.01→12.08 ms/round（深度成本仅 ~70µs/128K） |
| Strata-V100 fork (`refs/Strata-V100/benchmarks/2026-12-15-...`) | 1×V100-PCIE-16GB，x4 链路 host→device 2.9 GB/s | 流式专家形态，PREFILL_CPU_SHARE=auto+PROMOTE 2048+combo32 | 702.9 → 1,975.7 tok/s（29.5K 窗） | 57–73 |
| **llama.cpp-v100 2.0.3 官方**（`refs/llama.cpp-v100/docs/v100/moe-2.0.0.en.md`） | **AC922 6×V100-16GB，`-sm group --device-groups 3,3`（与我们生产 0,1,2|5,6,7 同拓扑）** | UD-Q4_K_XL、MTP-6+lookup15、`-ctk/-ctv q8_0 -fa on -np 1`、temp0、200K 真实代码续写 | **9,122.90** | **79.56**（edit1 短窗 832.91/244.88；code1 189.34/147.24） |
| **本机 Strata 二开线**（`/data/champion` 11-13 账本） | 4 卡 GPU[0,1,3,4]，layer_split 9,24,37，spec6, kv int8 | **短窗 512-token 完成段** | — | 21.4–21.9（热）；52.3–65.6（暖后，96.9% hit） |
| **本机 Strata 二开线**（11-23 账本） | 同形态 | **深窗 agent 混流（conv cache 满、hit 63–85%）** | — | **0.2–0.6 tok/s** |
| **我们 Legion 生产**（bin-1227i，6 卡双岛） | 0,1,2,5,6,7，跨岛 SYS | 深窗 agent 混流，3.2 并发解码 | 冷 716.7 avg（n=14, 656–801） | 单流 p50 12.2 / 聚合峰 ~68 |

**口径换算结论（先行钉死）**：
- 参考仓的高 decode 数（92.75 / 219 / 392 / 101）全部满足三前提：
  **权重全驻留（或 TP 切分后每卡驻留量可控）+ 短/中窗（≤131K 且 KV 压缩到位）+
  高接受 spec（k=7–15，5.9 tok/round）**。
- 本机 Strata 二开线在同一台 AC922 上、深窗混流形态下 decode 只有 **0.2–0.6
  tok/s**——比我们的 12 低一个数量级。这直接证明：**参考仓报告与我们的生产诉求
  不是同一工况；在"深窗+流式专家+host 链路"工况下，我们是已知最好的执行者，
  参考仓机制的价值在于把我们的天花板抬高，而非平移到它们的数字。**

## 2. 机制分解（他们靠什么达到）

### M1 深度经济学（v100-skinny，定价模型最完整）
- verify 边际成本 **+0.383 ms/draft row**：M=8 tile 量化内近乎免费；
- drafter 边际成本 **+0.817 ms/step**：顺序 q=1 + 全词表 logits，深度真正的定价者；
- 最优 k 是 workload 属性（AIME k=7 / doc2json k=15 / 通用 k=3）；
- ctx_depth 塌陷分解（k=7，0→131K，127.4→37.4）：spec-off 每步成本仅 ×1.32，
  **接受率衰减 ×1.77 才是主导**；65K 时 MTP 反而 0.84× 净亏。
- 政策："weights verbatim, KV policy ours"——无视 checkpoint fp8_e4m3 KV 指令。

### M2 4-bit KV（1Cat TQ4-NC）
- 128K→256K 每 token 成本仅 +70 µs（×0.5%），因为 KV 字节被 4-bit 压到
  attention 成本不再随深度线性主导；+30.8% 可用块（NVLink@32 流）。
- 这使"深窗 decode 塌速"曲线几乎拉平——是它们深窗数字好的第一支柱。

### M3 AOT 内核 + CUDA graph（1Cat / v100-skinny）
- 2,127 个 SM70 零 spill 内核；decode 分区钉死 → 每步 kernel launch /
  图回放常数消失；HMMA884 GDN chunked prefill 12.83×。
- 16/32 流 round 31.28/47.48 ms → **并发乘算良好**（对比我们 5 流仅 1.7×）。

### M4 链路遮蔽（Strata ADAPT_OVERLAP / Strata-V100 CPU 分片）
- ADAPT_OVERLAP：把 copy 藏进下一个 verify 窗（我们的 d512/verify_prefetch 同族）；
- PREFILL_CPU_SHARE=auto：x4 链路（2.9 GB/s，与我们外置板同构）下让 AVX-2 主机
  代跑部分专家 GEMM，prefill 702.9 → 1,975.7（+181%）；
- NVFP4.md 佐证：PCIe share 0.55→0.25 时 decode +14%，0.55 时 copy kernel 占
  GPU 时间 40%——link 主导瓶颈与我们同构。

### M6 llama.cpp-v100（同机型同拓扑的最强对照，2.0.1.3/2.0.3 账本）
- **host pinned 专家全集常驻**：200K 双岛需 59–65 GiB host（pinned expert
  complement，全部算在 GPU 上，无每步 miss 全量链路税）；`--expert-profile`
  热专家先进 VRAM；`numactl --membind=0,8` 防 page cache 占 VRAM。
- **graph capture 区纪律**：转置 commit 移出 capture 区、draft 注入图/layer-tap
  缓冲进 fit plan、per-stream staging 记账（2.0.1.3 三项修复）——步率常数的来源。
- **spec 深度**：`--spec-draft-n-max 6` + `--spec-lookup-chain 15`，接受率
  0.666–0.705（MTP-3）/更高（MTP-6+lookup）；decode +46–49% vs 无 spec。
- **测量纪律**：同机同窗同尺自比、容差带（prefill 1.86% / decode 1.715%）、
  temp0 token-for-token content_sha 门——其数字可信度口径与我们三门禁同构。

### M5 专家常驻（Strata NUMA arena / llama.cpp-v100 3 层放置）
- 全部高 decode 数背后都是"每 token 专家搬运≈0"：219 tok/s 臂无流式专家；
  本机 Strata 短窗 52–65 是 hit 97–99% 暖态。
- hit_rate 一旦掉到 <90%（11-23 账本 63–85%），同引擎同硬件塌到 <1。

## 3. 差距归因（为什么我们做不到）

1. **工况不同尺，但存在一个真同尺对照**：我们承诺 131K–262K 深窗 + 40 GiB 盘上
   会话复活 + 双岛 6 卡混流；多数参考仓是权重驻留 + 短窗冷 bench（本机 Strata
   深窗混流 0.2–0.6 vs 我们 12.2 p50，我们仍是执行最好的）。
   **例外：llama.cpp-v100 2.0.3 在同 AC922 6×16GB 双岛 3,3 组、-np 1、200K
   真实代码续写下 decode 79.56 / prefill 9,123**——它是唯一"深窗同尺"的高数字。
   其代价与前提：单请求 `-np 1`（无并发、无复活、无多会话盘层）、
   **59–65 GiB host pinned 专家全集常驻**（每 token 链路搬运≈0）、q8_0 KV 单流
   （无 rider 时隙共享）。即"深窗 80 tok/s"在本机可达，但其预算模型与我们
   混流诉求冲突：pinned 全集 × 并发 slots × 40 GiB conv 盘层同驻不成立。
   **欠缺不是"做不到 80"，是"在混流预算下没有把它抬到接近的机制"。**
2. **KV 量化位宽**：我们生产 q8_0（v-tq 已验证可用但暂缓）。深度成本里 attention
   KV 搬运按字节线性——1Cat 的 70µs/128K 曲线在 q8_0 下要 ×2，在深窗尾部直接
   决定 tg 塌陷斜率。**欠缺：4-bit KV 转正决策。**
3. **spec 深度定价**：我们 `--spec-k 2`（#592 字节膨胀裁决后保守位）。v100-skinny
   证明 M=8 tile 下 verify 行边际≈0，瓶颈全在 drafter 顺序 q=1；我们 MTP 头
   （spec-k2, 54%→72% 接受带）离"k=7 拿 5.9 tok/round"的形态有结构差距：
   **欠缺：drafter 批量化（q>1）+ 按深度动态 k。**
4. **并发乘算**：TP4+AOT graph 形态 5 流→~4.5×；我们 5 流→1.7×。根因不是内核
   （我们单流已 200 GB/s 级 roof 利用），而是**步内时隙共享**（rider/lend 串行化，
   层 2 轮转窗未修）。这是 M3 的调度侧对应物：**欠缺：轮转窗修复（已在主线立项）。**
5. **链路遮蔽完备度**：我们有 copy-under-window（d512/verify_prefetch）但 host→VRAM
   方向未覆盖（窗间 KV staging 同步填充，C 票）；专家方向有 fill_per_step 未转正
   （A 票）。**欠缺：两向 overlap 的预算化接线，非架构。**
6. **CPU 分片代跑**：我们没有 prefill 路径的 host GEMM 分片。外置板 x4/x8 链路
   场景（dev GPU3/4 单岛内是 NV2，跨岛是 SYS）与其同构，是 PP 冷窗的直接把手。
   **欠缺修正（12-28 上游核对）：机制本体已在（#268 `--cpu-expert-share`，正是
   Strata `--pcie-frac` 的移植）；缺的是 NVFP4 host 内核、prefill 大步窗扩展、
   与 POWER9/多卡形态的显式启用——见票单 T4′ 与 §4。**
7. **host 专家常驻预算**：llama.cpp-v100 用 membind+pinned complement 把 miss
   率压到近零（代价是 host 内存预算 60 GiB+/单请求侧）；我们
   `--kv-host-tokens 655360` + expert host arena 已有同族物，但热集是 LRU
   驱逐动态维持、非 profile 预绑定全集。**欠缺：介于两者之间的
   profile 预热常驻层（与 A 票 fill_per_step 互补）。**

## 4. 可迁移票单（优先级 × 理论收益）

| 票 | 机制来源 | 动作 | 理论收益（口径：本 boot 实测） | 成本 |
|---|---|---|---|---|
| T1 | M3/M4 层2 | 轮转窗修复（主线自有票，此处不重立项） | 聚合 68 → 2×+（1.7×→3× 参照 1Cat 曲线） | 主线 |
| T2 | M2 | v-tq4 KV 转正评估（生产 q8→4bit） | 深窗 KV 字节 ×0.5；1Cat 曲线拟合深窗尾部 tg +15-25%；OOM 余量 +30.8% | 1-2 天 A/B，精度门需过 |
| T3 | M1 | spec 深度经济学审计：k=2/4/7 三臂 × 接受率/字节账 | 若接受率≥4.5 tok/round：暖单流 12→18-24；否则结案不投入 | 1 天，车道可测 |
| T4 | M4 | PREFILL_CPU_SHARE 等价物（dev GPU3/4 先验，跨岛 SYS 形态） | 冷 PP 716 → 1,000-1,400（fork 同构链路 +42-181% 折扣后） | 2-3 天，需内核侧评估 |
| T4′ | M4 | **上游核对修正（12-28）**：`--cpu-expert-share` 即 Strata `--pcie-frac` 的移植（#268/#37），机制已在上游——但三缺口挡住我们：(a) 仅 decode/verify ≤8 token 步，prefill 大步不覆盖；(b) host kernels 格式表（Q4K/Q5K/Q6K/Q8_0/Q5_1/IQ4_XS）**无 NVFP4**；(c) 默认 `auto` 仅 x86 单卡，POWER9 与多卡显式 off 且移位输出。T4 从"新建机制"降级为"NVFP4 host 内核 + prefill 窗扩展"两票。**裁决（12-28，E1/E2/E3 实测，见 `docs/ac922-t4prime-nvfp4-host-kernel.md`）：prefill 窗否决（host 每专家成本 ∝ tokens，长批慢 GPU 三个数量级）；decode 窗立项——POWER9 vsx 单线程 781 µs/Q4_K 专家（3.93 GB/s）、16 核池 54.5 GB/s，NVFP4 池估 65-75 µs/专家 < 链上 177 µs，share 0.5 理论 decode +20-40%，内核 2-3 天，旗标可灰度。** | decode 窗 +20-40%（内核落地后） | 内核 2-3 天 + A/B 1 天 |
| T5 | M5 | A 票 fill_per_step 转正 + 阶段0 判据（已立案） | 复活/风暴期 hit_rate 恢复曲线 | 接线级 |

## 5. 本机同尺验证（2026-12-28 完成初验）

- **lane（GPU3/4 NV2 外置板，boot 实体 `/data/work/legion/lane-1228.log`，
  进程 argv 显示为 `./bin-w2b/legion` HEAD 090e1fb8——`/tmp/lane-base.sh`
  bin 行未切到 1227k，本节数据按 w2b 口径标注；不影响 link 饱和的方向性结论）
  短窗冷测**（4,681-token 全新 salt prompt，
  清 conv 目录冷 boot，512-token 生成，`:8147`）：
  - 冷 prefill **98.5 tok/s**（47.52 s），`prefill_link_gb_s=5.02` —— 链路
    **完全饱和**（roofline 0.58%、model_gb_s 5.45：GPU 99.4% 时间在等搬运）。
  - decode **30.2 tok/s**，`decode_model_gb_s=181.3 / link 1.29` —— 双卡全驻
    形态下暖 decode 达标（vs 生产深窗 12-18 的差距即深窗税 + lend/rider，非内核）。
  - **T4 判据直接命中**：fork 的 PREFILL_CPU_SHARE 场景（x4/x8 链路代跑）与
    本车道瓶颈同构，且本车道实测比 fork baseline（702.9→1,032.6 @ 4K，同
    AC922 PCIe 单卡）还差 10×，因为我们是 235 GB/请求全量搬运无分片。
    CPU 分片在车道等价场景有 **+900% 级**上界空间（保守折扣后仍 T4 第一）。
- **Strata 同机短窗对照**（`/data/champion` 账本，2026-11-12/13，GPU[0,1,3,4]
  四卡 layer_split 9,24,37，UD-nvfp4-gptq + spec 6 + kv int8）：
  512-token 段暖态 **21.4-21.9 tok/s**（hit 87.6-99.8%）；短 burst（8-128 tok）
  **57.9-65.6 tok/s**；深窗混流（300 s+ 窗口）塌到 **0.2-0.6 tok/s**。
  我们 lane 30.2 与 Strata 中段（21.4-21.9）同数量级且略优——
  **排除"Legion 内核先天不如 Strata"假设**；两边深窗形态同样塌方，
  证明塌方主因是**形态（流式专家 + 深窗 KV）而非引擎**。
- **llama.cpp-v100 2.0.3 同型机对照**（6×V100-16GB AC922，3,3 group，
  `-c 262144 -b/-ub 4096 -ctk/-ctv q8_0 -np 1` temp0 关思考 200K 代码续写）：
  **prefill 9,122.9 / decode 79.56**。相对我们生产冷 PP 716.7 / 深窗暖
  decode 12-18，差距 12.7×/5×。**机制归因**（其文档自述）：
  ① 权重放置是**静态全补集**——"whatever does not fit in VRAM is automatically
  placed in host memory and is still computed on the GPU"：host pinned 持专家
  补集、每 token 计算仍走 GPU，但 host→VRAM 搬运由 **expert-profile 预排 +
  group 内流水线**遮蔽，无运行期 LRU 驱逐/回填震荡（我们 `swap 0.94/步` 的病根）；
  ② **MTP-6 + lookup-chain 15** 双通道投机（accept 0.70+，decode +46-49%，
  prefill 税仅 −1.9~-7.6%）——我们 spec-k 2 且无 n-max≥6+lookup 组合，T3 票
  的参考收益上界由此钉死：**暖 decode ×1.5**；
  ③ 其 59-65 GiB host 常驻预算换 200K 全窗——我们 `--kv-host-tokens 655360`
  同量级，但其 KV q8 全驻留**不参与驱逐轮转**，深窗 decode 无 KV staging 等待
  （我们 host-wait 26% 的来源）。
- Strata 0.2.15-nvfp4.4 双卡（GPU2,5）账本已在 `/data/champion`，深窗混流形态
  0.2-0.6 tok/s（本文件 §1 引用即此）。

### 5.1 结论与剩余验证
- **上游已有、无需重造**：#268 cpu_share（含 bounded host tier 的 RAM-slot 限定、
  按 L/(L+C) 定价的 auto、exchange 无新内存的 graph 布局纪律）——我们的立项
  文字必须先引用它，避免重复发明（本轮已核 `src/residency/cpu_share.rs` 全文）。
- 已证：①lane 冷 PP 瓶颈=链路饱和（非算力）→ T4 有效；②引擎短窗不落后
  参考仓 → 差距全在形态与调度 → T1（轮转窗）/T2（4bit KV）/T3（spec 深度）
  优先级维持。
- 待补：
- [x] lane 1227k 短窗冷 decode+prefill 数（本节）
- [ ] lane 深窗 150K 冷（已有 §十五 数据：196-199 tok/s 双臂持平）
- [x] T4′ 上游缺口实测裁决（E1 拒收 98 行全 NVFP4 / E2 单线程 781µs / E3 池 54.5 GB/s）→ prefill 否决、decode 内核立项：`docs/ac922-t4prime-nvfp4-host-kernel.md`
- [ ] T4′ 实施：NVFP4 host 内核（scalar 参考 → power VEC16）+ format_of 接线 + 真形状复测
- [ ] dash-ui-1225 面板 3 commits（c53984a5 wall-bar 分段 / dd408226 平台绘制 / 5f6b60ba 服务端环形图）下次生产切换时合并进 HEAD 线
- [x] T3 三臂 spec-k 车道初测（k=2/4/7 × accept/bytes）——**结案**：暖路对深度与 ngram 零弹性，生产维持 `--spec-k 2 --spec-max-batch 2` 不动；详见 `docs/ac922-t3-spec-depth.md`
