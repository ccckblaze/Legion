# C6 · 解码步选择时序复用率测量（#1176 temporal arm）

日期：2026-12-26。判据来源：冷层 KV 分层立项方案 §6.1（时序重合率 ≥90-95%）。

## 问题

C 票（窗间 KV staging 预取）的前提是相邻解码步的 QSA top-k 块集合高度重合。
未达标则预取没有可遮蔽的对象，C 票不成立并结案。本测量给出该判据的直接证据。

## 机制

`LEGION_DEBUG_QSA_SELDEC=<prefix>`（`src/model/qwen4/qsa_attn/sel_dump.rs`）：
每个解码/验证步（tokens ≤ `DECODE_TOKENS`=64）的 `qsa_attn` launch 后，把该层
的 selection rows 同步拷回，按记录追加到 `<prefix>-dec.bin`。记录头 5 个 I32：
`call, rows, row, n_tok, n_seqs`，其后 `rows × row` 的 I32 行（每行：计数，
升序位置）。开关置位时步图不捕获该 op（`src/model/core/stage_ops.rs`）；只读
dump，不改数值路径（每步一次 stream sync，仅供测量）。

分析：`scripts/qsa_seldec_reuse.py`。

- **N 口径**：位置键先 floor 到块（N ∈ {32,128,512}），相邻记录对求 Jaccard
  与 containment。块化为保守方向，N 档给出敏感性。
- **层分离**：记录流每步内按层轮转，层数 A 由重合-延迟曲线峰值估计；跨步
  比较只在同层记录间进行。
- **序列分离**：仅取 `n_seqs==1` 且 `rows==n_tok` 的记录（单流 decode/verify）。

## 臂设置

- 车道：GPU 3,4（外置扩展板），2 卡 PP，port 8147，argv 与生产形态一致
  （`/data/work/legion/seldec-run.sh`；conv-disk 独立目录 `convsmoke-seldec`）。
- 二进制：`bin-seldec`（a3b892b3 + SELDEC decode 接线；sha 见
  `/data/work/legion/bin-seldec/legion.sha`）。
- 流量：单流深窗 —— 100K 冷前缀 prefill 后 greedy 续写 ≥600 token，
  覆盖回填爬升期与暖态；`--spec-k 2`（verify 步 3 行）。

## 判据

| 指标 | go | no-go |
| --- | --- | --- |
| lag-1 块重合（N=128，暖态段）| ≥90% | <85% 结案；85-90% 需预取覆盖率仿真裁决 |

辅助输出（不设门槛，供 C 票设计）：lag-1..4 衰减、每步新增块数（预取字节账）、
回填期与暖态差、N 敏感性。

## 结果（2026-12-26 测量完成）

臂：单流 80 768-token 冷 prefill + greedy 101 token decode（`--spec-k 2`，verify 步 3 行）。
车道 GPU 3,4 外置板（PCIe-only，无 C2C）：prefill 1 364 s、decode 3.9 tok/s、
10.6 GB/token —— 该形态解码慢正说明其选择集巨大，与重合率结论一致。

dump 分两段：暖机/回填段（前 27 MiB，混合形状，多数桶 overlap ≥0.95，
含浅窗与 GDN 小池）；深窗段（其后，`(rows=2,row=2052,n_tok=2,n_seqs=1)` 564 记录，
top-k=2 048-2 050 位置 / 80 769，密度 2.5%）。深窗桶的自相关峰值在 lag=12
（=每步记录数，即同层相邻步），按该口径：

| 块 N | lag=12 步 Jaccard | lag=12 coverage(下一步已含) | lag=24 步 coverage |
| --- | --- | --- | --- |
| 32  | 0.457 | 0.618 | 0.582 |
| 64  | 0.492 | 0.654 | 0.622 |
| 128 | 0.547 | 0.705 | 0.681 |
| 256 | 0.629 | 0.772 | 0.756 |

下一步选择集的构成（blk=64，1 131 468 行采样）：sink 首块带 28.1% +
近期尾窗 10.5% 是静态可预测的；中段块里仅 30.7% 被同层上一步命中，30.6% 完全漏失。

**判读：判据未达标（N=128 暖态重合 0.55 < 0.85 结案线）。C 票（窗间 KV staging 预取）结案。**

含义：深窗 QSA 的 top-k 每步有 ~35% 的中段块是新面孔——"上一步选择集"作为预取
来源只能遮蔽 2/3 的下载，剩余仍是 host-wait 同步等待；而要把漏失也接住，工作集
须逼近全块表（~294 块/步@blk64 的并集随步数持续增长），与 A 票"工作集上限化"
的容量前提冲突。这与 SSD 线"跨层预测漏选 12-50%、预测+纠错被排除"的结论同构：
**本模型的时序预测（一步、同层）也不成立**。KV host-wait 69% 链路字节占比
（docs/ac922-decode-link-composition-1225.md）因此没有"预取遮蔽"解，只有
(a) 常驻预算化（工作集+LRU，容量换延迟）或 (b) 降字节（tier-TQ 类，已暂缓）。
层 2 轮转窗（并发乘算）与暖路 4.2 s 税（回填/复活）不受本结论影响。

遗留：深窗 decode 3.9 tok/s 的 PCIe 板形态只用于测量，不外推生产。

