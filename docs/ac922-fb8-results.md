 # fb8 电池结果：--prefix-cache-states 16 完全消解冷却崩塌（2026-12-24）

 ## 设计

 单臂 p16（--prefix-cache-states 16，其余同 fb6/fb7 base；bin-bump-1225b / c97f3f6e，
 外置板 GPU3,4，--gpus 2，conv-disk 全新目录）。对照=fb7 base7（states 8，同 bin 同协议，
 崩塌 wall 跨 boot 复现方差 <1.2%，直接引用）。协议：boot→500s→fill 26246×4→
 wave8 r1→cool300→r2→cool→r3。

 ## 数据

 | 臂 | R1 wall/agg | R2 wall/agg | R3 wall/agg |
 |----|----|----|----|
 | base7 (states 8) | 8.9/86.2 | 117.2/6.6 | 117.3/6.5 |
 | p16 (states 16)  | 9.0/85.4 | **8.6/89.2** | **8.3/92.3** |

 - p16 三波 cached 全行 7168（满命中），r2/r3 甚至略优于 r1——**驻留态不再被挤出**。
 - fb8 的 fill 与 wave 用同一套 tag（f8ff/f8w8r*），与 fb7 的跨 tag md5 差异不构成门失败；
   同 tag fill 行（088cf29801/3217942436）在 base7/scc 已跨臂对拍一致。

 ## 裁决（fb6→fb8 链条闭合）

 1. **根因 = saved-state 槽位压力**：states 8+2 槽 vs fill4+wave8=12 活跃链竞争；冷却期
    驱逐后再请求全走冷路（每行 2.1K token 尾 prefill + 串行护航 → 117 s）。
 2. **旗标级修复成立**：states 16 把冷复活波从 117 s 压回 8.6 s（**13.7×**），零代码、
    bit 中性（只改驻留容量）。哈希税（fb7 scc 判负）、批形（fb6 l32 判负）均非本画像主因。
 3. 成本：每 GPU ~8×55 MiB host pinned（默认 host 存态，非 VRAM），可忽略。

 ## 生产映射

 - 生产现值 `--prefix-cache-states 8`（本 boot argv 核实），`--max-seqs 16`。
 - 本 boot 深窗（≥50K）1720 条中 cached=0 仅 17 条、partial 29 条——**97.4% 满命中**，
   生产画像以暖路为主，槽压力风暴未见（与车道 12 链>8 槽的构造不同）。
 - 结论：生产 states 16 是低风险保险（覆盖并发突发下 16 链同时驻留），与 max-seqs 16 对齐；
   建议并入生产候选清单，与 b8192/l32 批形旗标一起在下次生产窗口做 A/B。

 ## 生产暖路每轮固定税（本 boot 实测，另案）

 cached=218880/219205（99.85%）的暖请求尾 prefill 仍要 2.0-5.6 s、每轮 ~65 GB 流读
 （prefill_mem_gb_s ≈ 200-230）——命中态存在但尾段计算+回填不可免。该税的把手在
 resume 路径与专家常驻预算，属层 2/回填预算票范围，非本电池。
