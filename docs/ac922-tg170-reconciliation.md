# TG "170" 观察的对账与 PP/TG overlap 现状（2026-12-25 下午，生产 boot 2668915 = bin-bump-1225d）

## 1. "多流聚合可到 170"的口径

面板 `TG/s` KPI = `rate(generated_tokens delta)` 按 stats 轮询间隔折算
（legion-dash-wt web/js/dashdata.js:153，`dashboard.js:586` 显示近 10s 峰值）。
它是**瞬时差分**：浅窗请求带 MTP 突发（tok/step 2.07，verify 一步出 2 token）时
分子可跳 10-24 token 而分母只有几秒，读数可冲到 100+ 甚至 170。

用请求级日志归因（decode 区间摊分，`/tmp/aggmax.py`）复核同 boot：

- 12-25 boot 最大 10s 聚合 = **109.8**（conc=10，19:53Z，浅窗多流爆发段）；
- 12-24 boot 最大 = **70.0**；
- 深窗混流（生产常态，prompt>=100K 占 91%）聚合 p50 = **54.4**，稳定顶 **68-72**。

结论：**170 是差分窗口伪影 + 浅窗突发，不是深窗混流的可持续聚合**；
用户观察到的"聚合还说得过去"与测量一致（54-72 档），
"并发少时单流差"才是真问题，见 §2。

## 2. 低并发单流缺口的量化（跨 boot 对照）

`warm(<1K uncached)` 档按并发解码数分桶的单流 tg：

| conc | 12-24 boot p50 | 12-25 boot (1225d) p50 |
|---|---|---|
| 1 | 24.2 (max 68.4) | 未见 n>=3 样本（暖路最低 3-4 并发） |
| 3 | 14.4 | — |
| 4-5 | 10.0 | 9.5-10.6 |
| 6 | — | 10.1 |

- 12-24 曲线呈典型 **1/(1+0.55(n-1)) 时分复用税**：conc=1 时 24-38，conc>=4 塌到 9-14，
  聚合停在 ~70 —— 与 pipe.rs 轮内单组推进（`mean_k=1`）的 TDM 账吻合。
- **12-25 boot 的绝对水位比 12-24 低 ~2.4x**（同 conc=4-5：24→10 档），
  与晨间发现的每 token 流字节膨胀一致：本 boot `decode_model_gb/completion_tokens`
  中位 ~22-28 GB/tok（12-24 为 9.7），`decode_mem_roofline_pct` 仍只有 26-29% ——
  **不是带宽打满，是每 token 多付 2.4 倍搬运遍数**。
- 嫌疑仍是 merge 进来的 #592（DFlash draft 宽度定价）+ MTP 头 76MiB（vs 53）形态差异；
  dev 裁决臂（661cee42 vs 1225d 同夹具重放）是本 boot 第一优先票，
  生产 `--spec none` A/B 是第二票——**none 臂在 dev mix4 已证 -17%，但字节膨胀若在
  verify 遍数上，none 臂就是今天唯一能把单流拉回 20+ 的开关**。

## 3. "VRAM 调度耗时 overlap（PP 为 TG 备数据）"——上游现状核对

用户提的方向在上游已有三个对应机制，边界都已钉死：

1. **#253 `--expert-miss-overlap`**（overlap.rs）：decode 步内 miss 专家走 side stream 拷贝，
   与 cached 专家计算重叠。**V100 上实测 decode 无增益，默认 off**；
   原因写在模块头注释：V100 就地读 host 瓦片的 in-flight load 已经把 link 喂满，
   再拆双流反而互抢。
2. **#252 `--expert-peer-fetch`**（peer.rs）：层分片下空闲 NVLink 配对 GPU 代拷一半 miss 专家。
   自动条件 `nodes.len()==2 && pairs==[1,0]`（peer.rs auto()）——**6 卡 stages=6 不命中**；
   文档明载强开在 Qwen 4 卡实测无增益（GLM 才有效）。
3. **`prefetch_first`/`tp_prefetch_rows`**（first_rows.rs）：请求入队即预取首 token 专家，
   已是 PP 侧的"提前备数据"，但只覆盖 ngram/engram 专家，不覆盖窗间 KV。

即：**流级 overlap（side stream/peer）上游已试过并判平，不必重做**；
还活着的把手恰好是用户直觉的"数据面"而非"流面"：

- **PP→TG**：暖路 tail-prefill p50 3.19s（本 boot 实测）发生在 decode 开始前，
  与 R1 pre-warm refill 票（a1ec7abc）同源——revive 时把 tail 专家/状态上载与
  同批其它行的 decode 步重叠，每步预算制（`fill_per_step`，现仅 debug env 驱动）。
- **TG→PP**：窗间 KV staging 预取（C 票）——本窗 select 窗头定型后把下一窗缺失块
  提前搬进 staging ring，把深窗 host-wait 26% 藏进计算影子。
- 两者都不动数值路径（bit 中性），与层 2 轮转窗不冲突。

## 4. 行动序（更新）

1. dev 裁决字节膨胀：661cee42 vs 1225d 同夹具（GPU3/4 PP2 车道，chain6 重放），
   读数 `decode_model_gb/tok`、单流 tg p50、`mtp_mib`。
2. 生产 `--spec none` A/B（需授权窗口）：若字节账随 verify 遍数走，此项直接抬单流回 20 档。
3. R1 pre-warm（PP→TG 数据面 overlap）与 C 票（TG→TG 窗间预取）保持层 2 并行立项。

## A/B 裁决（2026-12-25 17:10，GPU3/4 车道，同夹具 replay）

夹具：75477-token 冷 prompt 一次 + 暖前缀单流 2 次 + 暖前缀双并发 2 次；臂1=bin-bump-1225b(c97f3f6e)，臂2=bin-bump-1225d(4bb622e8)。

| 口径 | 臂1 旧 | 臂2 新 | 判定 |
| --- | --- | --- | --- |
| 冷 prefill 墙钟 | 405.8 s | 334.8 s | 新版更快（−17.5%） |
| 暖深窗单流 GB/tok | 4.52 / 4.68 | 4.75 / 4.71 | 等价 |
| 暖深窗单流 tg | 46.2 / 50.0 | 48.0 / 50.2 | 等价 |
| 双并发每流 GB/tok | 9.41 / 9.47 | 9.11 / 9.22 | 等价 |
| 双并发每流 tg | 35.4 / 34.7 | 35.7 / 34.6 | 等价 |

**结论一：不存在 c97f3f6e→4bb622e8 的二进制回归。** 生产 22-28 GB/tok 不是版本引入的字节膨胀，#592 草稿宽度嫌疑排除（车道上同参数下两臂字节一致）。

**结论二：字节数随并发行数近似线性放大，是结构性质。** 单流 4.7 GB/tok → 双流 9.2 GB/tok（×1.96）→ 生产 deep p50 25.8 GB/tok ÷ 4.7 ≈ 5.5 行，与实测平均并发吻合。即每行独立支付近全额的每 token 流权重字节，批内不摊销；聚合速度 ≈ 恒定搬运率 ÷ 单行字节，加行只摊薄每流 tg，不抬总量。

**结论三：搬运率停在 210-220 GB/s = roofline 26%，是暴露等待而非带宽上限。** 若达到 roofline，单流 tg 理论 ≈ 45 × (1/0.26) 的受限比例即接近观测到的 170 突发值——170 不是伪影数量级错误，而是"完美重叠时"的可达速率，短窗差分把它显示成了常态。

**修正后的把手优先级**：① 每 token 流的层间重叠/预取（把 26% 往上抬，收益直接乘在单流与聚合上）；② 行批内共享字节（专家/共享权重多行合批读一次，消 ×N 放大）；③ 层 2 轮转窗（聚合乘算的调度侧条件）。冷 prefill 已在新版改善，无需单独动作。

## A/B 补充判读（同日）

- **搬运速率不变量**：车道单流 4.7 GB/tok × tg 46-50 ≈ 216 GB/s；生产暖流 25.8 GB/tok × tg ≈ 9.8-12 ≈ 210-220 GB/s。两形态都贴着同一个 ~215 GB/s 的实际上限跑（roofline 标称 26-29% 处未饱和，但两侧一致），**tg 差异全部来自每 token 字节数，而字节数 = 单行 4.7 × 并发行数（无跨行摊销）**。聚合 = 215 ÷ 4.7 ≈ 45.7 的上限解释为何聚合停在 54-64（浅窗行字节更低）。
- **暖路 4.2 s 税在车道上不存在**：车道 warm2/warm3（75456 cached、579-token 未命中尾）prefill_seconds=0.16-0.24、总墙钟 1.4-1.5 s。生产的 3.5-4.2 s 同口径差距说明它是**生产形态特有的状态管理开销**（多会话下 prefix state 驱逐→revive/restore 路径、conv-tier 盘态、或 lend 后回填），不是引擎每轮固有成本。下一步：拆生产日志中 cached≥95% 请求的 prefill_seconds 构成与相邻 expert-cache 行。
- 车道 PP2 双卡（GPU3/4 外置岛）warm 单流 tg 46-50 与既有"短窗 max 32.8"不冲突：车道 ctx 131K、prefix interval 8192、states 8，75K 窗完整驻留 VRAM+host；生产 262K 窗 + 16 states 在多会话下驻留不全是主要差异变量。

## F1/F3 现状核对 + 车道 warm-revive 实测（同日 17:4x）

- 生产 1225d 源码树**已含** F1（conv_tier.rs:2770 rolling-16-word schedule）与 `--conv-state-cache-mib` sidecar RAM 缓存、`LEGION_DEBUG_TAILS_AT_ADMIT` 默认开（experts.rs:2759）——旧"ctfix 未上生产"记录过时；bin-ctfix（12-01）无需再单独上。
- 车道 warm 请求（21 token 未命中尾）墙钟谱系：prefix-cache 命中路径 **0.16-0.24 s**；conv-tier 复活路径 **≈1.1 s**（1225b≈1184ms vs 1225d≈1096ms，F1 收益 −7.5%，量级与旧账 0.95→0.53 不符——车道尾短，哈希段占比小，属下界验证）。
- 生产 warm-deep（cached≥95%）prefill_seconds p50=3.66 / p90=12.95，与并发行数无关（conc=0 样本同价）→ 每请求状态管理成本：lend 滞留（restore 仅在 prefilling 空时触发，间隙 p50 16s / p90 132s）+ 复活 sidecar 校验 + 回填。与 diff-window 线程的 ⑤/层2 结论一致。
- 把手更新：R1 上游已有（tails_at_admit）；剩余动作收敛为 (a) restore-early（prefill 尾段归还专家，不待 prefilling 全空）；(b) C 票窗间 KV staging 预取；(c) 复活路径把 1.1s 哈希段再压（F2 同 boot 免哈希，待拍板）。车道第三臂用多会话 churn 夹具量化 (a) 的预算。

## 暖路固定税归因裁决（2026-12-25 晚，boot 090105，n=996 暖深窗）

三个先前假设**全部证伪**，判据如下（脚本 /tmp/ovl2.py, /tmp/ovl3.py, /tmp/gaptax.py）：

1. **lend→restore gap：不成立**。全 boot 仅 224 次 lend、restore 221 次，累计 LENT 时长占 boot 0.7%；335 条慢暖请求 prefill 起点处于 LENT 的比例 = 0%，窗口内 restore 事件 = 1 条。
2. **conv-tier hydrate 上传：不成立**。暖请求 prefill 窗口内含 hydrate-upload 行的仅 32/996；即便有，upload p50=135 ms/256 MB（1.7 GB/s），量级差 100×。
3. **闲置驱逐（LRU 逐出后回补）：不成立**。按"距上一请求结束的空闲间隔"分桶，fixed p50 在 <2s / 2-10s / 10-60s / 1-5min 四桶全平（3.41/3.36/3.38/3.30 s）——不是"离开久了被驱逐"，是**每轮都要付**。

**修正后的暖路定律**：pf_seconds ≈ 0.5 + tail×(2.2-5.9 ms/tok)。尾 ≤150 tok 的 260 条实测 pf p50=1.08 s；tail 300-3000 段拟合 438-462 tok/s；此前 OLS 的"4.2 s 截距"是斜率误设的伪影——真实结构是**暖尾 prefill 边际速率只有 ~440 tok/s 且 roofline 2.5-3.9%**（步率约束，非算力）。并发重叠再在其上放大：prefill 重叠 ≥2 时截距升至 11.5-16.4 s（风暴期串行化）。

**决定性分歧**：lane（同模型同权重，PP2 双卡，无 host-tier/v-tq4/16slots）暖重载仅 0.16-0.24 s 且冷 prefill 671-1751 档速率；prod 同构负载付 3.3 s 级固定段。差异必在**生产 argv 的某个机制**上——头号嫌疑：`--kv-host-tokens` host-tier（restore 仅在 prefilling.is_empty 时触发）与 pinned-host prefix states 的交点、次号 `--conv-disk-codec v-tq4`、`--prefix-cache-interval` 现值。

**下一步（lane 复现裁决）**：GPU3/4 车道按 prod argv 关键项逐项开光复刻（host tier → pinned states → codec），同 agent 回放测暖尾 pf 速率，二分定位 3.3s 的来源。定位前不动生产参数。

### 归因终局（同上 boot，追加三测）

4. **prefix-cache 驱逐：不相关**。146 次 `cached chats evicted` 与快/中/慢三档暖请求 prefill 起点前 12 s 窗口对齐，命中 0%。
5. **双峰分解**：暖路 pf 分布 fast(<1.5 s, n=217) / mid(1.5-6 s, n=414) / slow(≥6 s, n=352)。小尾(≤150)段 pf p50=1.08 s——固定段实为 ~1 s；mid/slow 由 tail 边际速率与重叠放大解释：`pf ≈ 1.0 + tail/450`，prefill 重叠 ≥2 档截距再 +8-13 s。
6. **暖比冷慢的悖论**：暖尾边际 438-462 tok/s < 冷 prefill 截距口径 671 tok/s。唯一自洽解释是 **PP 流水线里 prefill 与 decode 不重叠（无影子执行）**：暖请求恰在 decode 满载期入列，chunk 预算被逐轮 decode 挤占，每步只推进一小段——与用户观察"没有把 prefill 的数据移动到 decode 影子里"同构。roofline 2.5-3.9% 说明缺的是步间空隙，不是算力。

**行动改写**：原"restore-early"票作废（lend/restore 与慢暖无关）；暖路税的正解 = ① prefill↔decode 影子重叠（上游 `long-pipeline-micro`/`micro_for` 语义内的调度改法，先查上游 #598 resume-prefix 与 pipeline 排程是否已给出旋钮），② C 票窗间 KV staging 预取（治 decode 侧），③ 风暴期 prefill-slots 整形（把 ov>=2 的 +8-13 s 压掉，配置层 A/B 可做，不需改码）。lane 复刻实验降级为可选项——生产数据已能闭环归因。

## 风暴整形 A/B（lane GPU3/4 PP2, bin 1225e, 2026-12-25 晚）

同夹具（4×32K 冷突发 + 16K 暖重载探针，seed=11），两臂只差 `--prefill-slots`：

| 臂 | storm wall | 冷 wall ×4 | 冷 pf ×4 | 探针(风暴中) | 探针(风暴后) |
|---|---|---|---|---|---|
| slots=4（默认） | **742 s** | 727×4 | 155/326/331/553 | 712 s | 0.4 s |
| slots=1 | 940 s | 924×4 | 145/170/170/252 | 910 s | 0.3 s |

- **砍冷并行度被否定**：slots=1 总墙钟 +27%（冷串行化，queue 146/316/487 s 阶梯），且暖探针照样饿死（910 vs 712 s）——slot 数不是暖路保护器。
- **暖饿死是准入时序问题非容量问题**：风暴到达即满预算，两条腿（多/少 prefill slots）都让暖请求等 12-15 分钟。正解 = **到达错峰**（冷 wave-skipping admission，pr291 分支已有实现雏形），不是并行度闸门。
- 量级校准：本臂冷压 128K tokens 同瞬到达 >> 生产风暴（11/421、~40K 均摊）；生产对应读数是暖 tg −24%（14.2 vs 18.6）而非饿死，说明生产混合度下问题轻得多、把手同型。
- 配置结论：**生产保持默认 prefill-slots=4**，此项结案；错峰准入若立项，验收判据 = 本表"探针(风暴中)"列与生产暖 tg 谷值。

## bump-1225f 构建修复与车道冒烟（2026-12-25 晚）

**构建失败根因**：1225f 首次启动漏了 `source /opt/rh/gcc-toolset-12/enable`，ggml-cpu 落回系统 GCC 8.5 —— `quants.c` 的 `__builtin_vec_lxvl` 参数组合不支持 + `ops.cpp:574` GCC ICE（lra.c:998），cmake 段 fatal。日志比对证实 build-1225d.log 尾部的同样错误来自一次无 toolset 的孤儿运行；1225d/e 成功臂均走 gcc-toolset-12 + ccache shim。**修复 = 构建脚本纪律，非源码改动**（mainline 不打补丁）。gcc-toolset-12 重跑后 5m48s 构建通过，bin-bump-1225f 已发布（HEAD 89412a03，含 #683/#655/#688/#691/#692）。

**车道冒烟**（GPU3/4 PP2，port 8147，bin-1225f）：
- 起服/暖机 8 用户/staggered 暖机全过，零 panic / 零 CUDA error。
- 短请求 decode_tok_s ≈ 3.9-4.0（双卡冷态口径）。
- 60K 级冷 prefill：prompt_tokens=74786、cached=0、prefill 832.3 s（89.8 tok/s，roofline 1.44%）——双卡车道无 nvfp4-cache/nvfp4-stage、PP2 分组小，此值仅作**回归哨兵**用（非生产速率参照）；decode 恢复 54.5 tok/s 段（MTP 短窗）。
- conv-disk spill 路径（LEGION_DEBUG_SPILL_STEPS=0:256）无 revive_aborts/upload_fails。

**生产只读巡检**（boot 10.6h，bin-1225d 68b523ab，pid 2668915）：running=4 / prefilling=0 / waiting=0；itl p50=72.4 ms（≈13.8 tok/s/流）、ttft p50=13.1 s、p95=88.2 s；expert hit_rate=0.966（misses 26.7M/757M）；kv_blocks 20055/24290。GPU3/4 面板显示 idle、无 P2P 崩溃——`PANEL_NVML_SKIP_UUID` 修复后外置卡纳入采样不再拖垮面板。

**1225f 相关度判定**：#683/#655/#691 是 copy-engine 修复与 Muse Glimmer/dflash 专属项——对 QFN PP6+MTP 生产为低风险（#683 修失败复制的排序，属健壮性收益）；不改变"暖尾 450 tok/s 无影子重叠"定律。C 票（窗间 KV staging 预取）仍是 decode 侧第一把手，到达错峰仍是 PP 侧第一把手，1225f 不上生产（无 QFN 收益证据，收益预期落在 dev 指标而非生产墙钟）。

## C 票探查（窗间 KV staging 预取，2026-12-25 深夜，代码事实）

HEAD 89412a03（=1225f）通读结论，C 票的实施面比原设想窄且有明确挂点：

1. **prefill 侧已有 staging 环（#352）**：`src/model/core/paged.rs:405-412` 的 `Tier{k_stage,v_stage}`，launch 侧 :1722-1815 把 host 块按 `cap=stage_blocks` 分片，`legion_paged_attn_piece` 算分片表 → 同流拷贝 → 重launch，**同步、串行、同流**——拷贝不遮蔽在任何计算后面。`staged()`(:1826) 门 = prefill 且 >1 query tile。
2. **QSA decode 不走 staging**：`src/model/qwen4/qsa_attn.rs:2835` 的 `attn_params` 只按 `DECODE_TOKENS(64)` 分 decode/prefill 形状，k/v 直接给 kernel；host-tier 块由 kernel 经 C2C 原地读（`src/model/core/state.rs:176-179` 注释：link 68.5 GB/s 口径）。**decode 的 host-wait 在 kernel 内部，不在拷贝队列**——这修正了 C 票原设计（原设想"下一窗 host→staging 拷贝"其实对应的是 prefill piece 路径）。
3. **两个可选形态**（按改动量排序）：
   - **C1（prefill piece 双缓冲）**：把 :1808-1814 的 piece 循环改为 copy stream 预发 piece j+1、compute stream 跑 piece j。改动限于 paged.rs launch 侧 + Tier 增加双槽环（stage_blocks×2 VRAM）。bit 中性（拷贝目的地变、字节同）。收益对象 = 长 prompt 的 prefill_seconds（450-900 tok/s 边际率的带宽侧），即暖尾税①的拷贝分量。
   - **C2（decode 窗头预取）**：QSA `select` 窗头定型后，把下一窗将读的 host 块 gather 进 VRAM ring，decode kernel 改读 ring。需动 qsa_attn kernel 的块表间接层，周级；收益对象 = host-wait 26% 的 decode 分量。
4. **裁决依据（阶段 0 未竟项）**：深窗 host-wait 26% 中 KV staging 上载 vs 专家 host 读的拆分仍未实测。C1 可先行——它的收益判定就是 prefill_seconds 本身，不依赖该拆分。
5. **车道夹具**：GPU3/4 bin-1225f 起服脚本已固化（port 8147，`/data/work/legion/b1225f-smoke.sh`），74786-token 冷 prefill 回归哨兵 = 832 s / 89.8 tok/s（双卡无 nvfp4-cache 口径）。C1 改动后此值应降、且 decode_tok_s 不变（bit 性检查另走三门禁）。
