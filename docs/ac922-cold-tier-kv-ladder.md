# 冷层 KV 分层加速（cold-tier KV ladder）——立项评估与 P0 状态

日期：2026-12-09/10。依据：refs/MFlashKV 机制分析 + 本机符合性实测（只读探测）。
用户提交的立项方案原文经评审后按本节"修正"执行；P0 测量补丁在本分支 `qsareuse`。

## 1. 机制摘要（MFlashKV）

稀疏注意力模型的 KV 可下沉 SSD 层而保持解码吞吐，四个支撑组件：

1. 页对齐块表示（16 token = 1 个 4 KiB 页，无读放大）。
2. 选择时序前移：top-k 在消费前定型，选择与预取解耦。无训练的跨层预测漏选 12-50%，
   检索精度降 7-12 个百分点——"预测+纠错"两遍方案排除。
3. 精确 LRU 规划器：每 GPU 一个跨层、跨请求共享的工作集池，用 prefill 期选择结果预热。
4. 两阶段批量异步 I/O（submit/finish 分波）：16 次同步读 P50 802 µs vs 64 块单批
   137 µs（均摊 50.1→2.1 µs）。对照投机预取基线：吞吐 1.5-1.8×，每 token 延迟 −48-52%。

本质是容量-延迟交换：KV 腾出热层后容量约束解除，读延迟被计算窗口遮蔽。

## 2. 可移植性边界

GPU 直发 I/O 依赖 sm_90+ / DOCA GPUNetIO，V100（sm_70）不可移植。等价架构：

```
NVMe →(io_uring 后台线程池)→ DRAM 缓存池 →(C2C)→ VRAM staging → 稀疏注意力 gather
```

本机两点结构性优势：未命中回退是 host 内存 C2C 读（~25-40 µs/1.2 MB 块）而非跨网络
65.6 µs；块粒度 64 token ≈ 1.2 MiB 顺序读，无子页浪费。

## 3. 路径与效应量（评审修正后）

| 路径 | 机制 | 指标 | 预期 |
| --- | --- | --- | --- |
| A. gather 工作集上限化 | VRAM 只驻 LRU 工作集+staging，释放容量转专家缓存 | 深窗 tg | +2~8%（每 GiB/卡 ≈ 常驻槽 +13%） |
| B. lend 语义消解（降级为前置条件） | KV 分块流式出 VRAM，专家缓存不被借出 | 深窗并发聚合 | 原判 2-4× 撤回，见修正② |
| C. 多行批量异步预取 | 窗头定型、批量下发各行缺失块 | 并发行边际成本 | ~1.5× → ≈1×（§54 行边际对治） |
| D. 冷启动恢复（附带项） | 同机制副产品 | 复活 wall | 重定为"盘段 −40% + 页面缓存污染消除"，见修正③ |

冷 prefill 本身（262K 170-237 s、1M ≈1980 s）为计算受限段，本机制效应 ≈0，
归同刻去重/SpecPrefill。

## 4. 评审修正（2026-12-10 交付）

1. **修正①（前置条件已满足）**：conv-tier 容量记账 scan() 漏计 states 已在生产修复
   （e6bd1a71，bin-unstgfit；22:01 boot 实证 516.8→70.7 GiB 回收）。§5 前置不再挂账。
2. **修正②（B 的因果链不成立）**：lend 是把专家 VRAM 借给"staging 与大步 KV"
   （lm.rs:7903 族）；仅把 KV 流式搬出不会自动使 `can` 成立。B 必须与轮转窗调度修复
   （层 2 / rider 病根）配对，本票只提供预算条件，不是"主要收益源"。
3. **修正③（D 验收过高）**：现网 131K 复活 wall 已 1.155 s（t4 试验），大头在回填尾
   15-20 s。验收改为盘段 −40% 与页面缓存污染（刷盘 71 MiB/s 与解码争用）收敛。
4. **修正④（A 容量口径）**：实测 KV VRAM 占用 1744-2252 MiB/卡，可释放 ~1.0-1.5 GiB/卡，
   不是 2-3 GiB。
5. **修正⑤（P0 需要补丁）**：现有 `LEGION_DEBUG_QSA_SEL` 只 dump prompt 步的空间重叠，
   不覆盖相邻解码步时序重合率——即本票 go/no-go 量尺。补丁见下节。

## 5. P0：解码步选择重合率测量（go/no-go）

判据：qwen4exp QSA 相邻解码步同层 top-k 块集合重合率 ≥90-95% 才继续，否则结案。

补丁（分支 `qsareuse`，基于 loop-mtp）：

- `sel_dump.rs`：新增 `Config.decode`（关键词 `,decode`）与 `after_decode()`，
  解码形状（n_tok==1）下把每行 top-k 位置以记录 MAGIC 0x71736431 追加进
  `<prefix>-dec.bin`：`[MAGIC, call, n_tok, n_seqs, rows, row, rows×row 个 i32]`。
- `qsa_attn.rs`：`after_attn` 的 else 支在 `tokens<=DECODE_TOKENS && decode_enabled()`
  时调用；解码节点以 `sel` 为 src[4]；sel_dump 开启时 qsa_attn 已禁 graphing
  （stage_ops.rs capture_safe）。
- `tools/ac922/qsa_sel_reuse.py`：解析 dec.bin，自相关检测层周期，输出
  step-to-step retain/jaccard、LRU 池（`--pool`）miss 率。

夹具：dev 卡 2/5，单流 ~131K 深 prompt，解码数百 token，
`LEGION_DEBUG_QSA_SEL=/data/work/qsa-sel/qfn,decode`。

## 6. 硬件符合性（2026-12-09 实测）

| 项目 | 需求 | 实测 | 判定 |
| --- | --- | --- | --- |
| 盘随机读 1.2 MiB 块 | 持续 1-2 GB/s | 单流 2.8；6 并发 ≈5.5 GB/s（PM1725b，PCIe3 x8 近饱和） | 满足，余量 ~1× |
| DRAM | 池 10-50 GiB | 总 533 GiB，生产 available 322 GiB | 满足 |
| C2C | 回退增量 1-3 GB/s | decode 链路 14-17 GB/s，上限占用 20-33% | 满足 |
| NUMA | 池按节点分片 | 盘 node0；卡 0,1=node0 / 3,4=node1 | 复用既有落位补丁 |
| NVMe WRR (CAP.AMS) | D 路径优先级 | 未测 | 待补，不阻塞 |
| 写耐久 | 读为主 | 现有 flush 71 MiB/s | 非风险 |

## 7. 实施顺序

1. P0 重合率与选择时机测量（本档 §5）。→ 不达标结案。
2. io_uring + O_DIRECT hydrate 读路径（判据：盘段 −40%）。
3. prefill 选择结果驱动的预热排序（判据：hit_rate 恢复曲线 0.611→0.942 的
   曲线下面积减半）。
4. flush 与解码窗错峰（硬件 WRR 优先，否则应用层推迟）。
5. 缓存池本体（周级），试点取 1M 窗档（host 流式读 −23.1% tg 为直接靶点）。
   验收：同窗深 tg 收回该缺口 ≥50%，并发上限对照提升。
6. 与轮转窗修复票配对验收（修正②）。

## 8. 纪律

- 缓存池不改字节与数值路径（命中≡镜像），但驱逐时序变 → 不作 bitwise 声明，
  走 det/KL-PPL/NIAH/acc 漂移全链 + needledeep2 真满窗锚点（现行 3/3）。
- 与 tier-TQ（V-only，−24% 字节）独立维度、乘法叠加。
- 配对测量同 boot ≥3 丢首取中位；C4+ 方差 ~8-9%，禁单样本结论；
  短窗样本不背书长窗。

状态：P0 补丁已就绪（本分支），待 dev 夹具跑数；P2-P5 未启动。

## 9. v2 修订评审（2026-12-10 02:2x）

提案方交回 v2（含 P0.1-P0.3 实测）。评审结论：**采纳，三处口径修正**。

**与本文修正一致、予以确认的部分**

1. §3 路径 B 降级为前置条件：v2 给出机制细节——轮转窗要求
   "micro-chunk staging + 大步 KV + 专家预算 ≤ 窗内各行 VRAM 预算"
   （lm.rs 树内锚点：lend 即专家槽转 staging，lm.rs:1614；
   MIN_LENT_MICRO=512、LENT_MICRO_MARGIN=64 MiB，lm.rs:1682-1687；
   micro_for lm.rs:1811；long_micro_cap lm.rs:9771）。仅去 lend 无效，
  与修正②同向且更强。**注意**：v2 引用的行号（8853/8959/9012）与本树
  （loop-mtp + ce6574c）不符，32768/12288 两个常数按"未核实"处理，
  立项动手前在现树重读。
2. §4 路径 D 重定为回填时长：v2 实测 restore 回填 3.5 GB/s、131K 回填
   13-27 s、262K 25-60 s——与修正③同向，且给出量化。D 判据 =
   回填时长 −40% + hit_rate 曲线下面积减半。
3. §5.2 容量修正：v2 实测生产 VRAM 高水位 14.4/15.4 GiB（93.7%），
   A 的可释放空间来自 staging 上限与 expert 配比重排，不是 KV 表减半——
   比修正④更严格，采纳。

**需纠正的部分**

4. **前提 1（重合率）不是"已满足"**：现有 sel_dump 只覆盖 prompt 步空间
   重叠，解码步时序重合率从未测过。P0 测量补丁已写好并提交
  （分支 `qsareuse`，commit f6c06a01：`,decode` 模式 + `-dec.bin`
   + `tools/ac922/qsa_sel_reuse.py`），夹具 `eval/qsa-p0.sh`
   （单流 131K、spec 关闭、逐 token 记录）。判据未回之前，
   池设计的复用假设仍挂"待验"。
5. ④ io_uring + O_DIRECT patch = 本文 §7 步骤 2（状态：未开始，1-2 天），
   v2 标"已满足"不成立。
6. v2 新增 P1"restore 读序与首个解码步选择对齐"：合理，纳入 §7 步骤 3
   一并做（两者同为"预热排序"族）。

**实施顺序（v2 + 本评审合并）**

1. P0 重合率测量（qsareuse 构建中→夹具跑数）→ 判生判死。
2. io_uring hydrate + restore 读序对齐（D 的 -40% 挂这两件）。
3. staging 复用/压缩 + expert 配比重排（A 的容量前提，非 KV 减半）。
4. 缓存池本体；与轮转窗修复票配对验收（B 只作为预算条件）。

## 10. P0 结果与判据裁决（2026-12-10 02:4x，dev 卡 2/5，bin-qsareuse 22c65b1）

夹具：单流 58.5K 冷 prompt（dev ctx 65536 上限内），800 token 贪心解码，
`--spec none`，`LEGION_DEBUG_QSA_SEL=/data/work/qsa-sel/qfn,decode`；
tg 30.88，0 错误，9,588 条单 token 解码记录（层周期 12 = QSA 层数）。
原始数据：`/data/work/qsa-sel/60k-qsap0b-dec.bin`。

| block(tok) | retain 均值 | p10 | min | 每步块数 | pool256 miss | pool1024 miss |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 73.7% | 55.9% | 22.8% | 262.5 | 70.0% | 3.8% |
| 64 | 74.7% | 56.7% | 21.2% | 201.9 | 39.4% | 0.6% |
| 128 | 76.4% | 58.6% | 20.4% | 151.2 | 11.3% | 0.4% |
| 256 | 79.3% | 61.7% | 18.7% | 110.1 | 0.3% | 0.3% |

层间分布均匀（66-83%，block128），无单层伪影。

**裁决：按 §6 预注册判据（相邻解码步重合率 ≥90-95%），池式方案判负结案。**

1. 逐 token 步间 retain 在全部块粒度档均 74-79%，远低于门槛；粗块单调略升
   但代价是命中即搬运的粒度浪费（pool256@256 = 覆盖全上下文，无容量红利）。
2. 60K 是 dev 能测的最深档，属乐观上界：候选块随深度增多，131K/262K 的
   retain 只低不高——不为翻案补测深档。
3. 唯一尚可辩护的形态是"池式 + block128 + pool256"（miss 11.3%、池容量
   ≈上下文的 55%）：55% 容量换 88.7% 命中，省一半字节做不到，miss 尾
   （p10 retain 58.6%）还会在解码窗内造出新的 tg 谷。收益/风险比不成立。

**仍然存活的相邻票（与本判据无关，不受结案影响）**：
io_uring+O_DIRECT hydrate（带宽项）、restore 读序对齐首步选择（回填曲线项）、
staging 复用/expert 配比重排（A 的实际容量来源）、tier-TQ（字节压缩，独立维度）。

方法论注记：retain=|S_t∩S_{t-1}|/|S_t| 度量的是"用上一步选择预测当前步"；
MFlashKV 依赖的是"用 prefill 选择预热 + 精确 LRU 兜底"，其工作集稳定假设
在 qwen4exp 的解码时序上不成立（本表第一列即其充分条件检验）。

## 11. hydrate 读路径（原 P2"io_uring"票）——内核前提证伪与改道（2026-12-10）

原票设想 io_uring + O_DIRECT 批量深队列。实测本机内核
`4.18.0-553.184.1.el8_10.ppc64le`：`io_uring_setup(2)` 返回 **ENOSYS**
（RHEL8 从未回合该特性），io_uring 形态直接不可行。

同时核实现有读路径已非"串行 fs::read"：`produce()`（conv_tier.rs:2053）
块侧按 `VERIFY_WINDOW=512` 分窗、窗内 8 线程池并行读+哈希
（`read_verified_window`），状态 sidecar 已并行重叠（revive-1s 票 F3）。
盘侧此前已测：1.2 MiB 块随机读 2.8 GB/s（单流）、5.5 GB/s（6 并发），
非瓶颈；单流线程读+哈希下哈希（224 MB/s×8=1.8 GB/s）先于盘饱和。

结论：
1. "批量深队列提盘吞吐"预期不成立——**瓶颈在哈希并行度**，不在提交队列深度。
2. 仍值得做的缩水版：O_DIRECT（buffered→页缓存旁路）以消除刷盘与解码争用
   造成的测量方差（§430 量尺抖动源之一），4.18 内核支持，无新依赖；
   libaio 若上，也只能把 8 线程×1 的队列深度变 8×QD，哈希端不动则无感。
3. 哈希侧的便宜票：`--conv-disk-verify-threads` 8→16 配对实测（同夹具复活 wall），
   或 F2（同 boot 自有写免哈希）——后者待用户拍板（弱化完整性门）。
原票改判：结案为"io_uring 不可行 + 缩水为 O_DIRECT 方差票 + 哈希并行度票"。
