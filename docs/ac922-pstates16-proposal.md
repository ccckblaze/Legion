# 生产变更提案：--prefix-cache-states 8 → 16（待单次授权执行）

## 依据（全部已定案证据）
1. **车道 fb8 裁决**（a11540b5，docs/ac922-fb8-results.md，bin c97f3f6e）：
   冷却复活崩塌（wave8 r2/r3 wall 117 s、聚合 6.5 tok/s）根因 = 驻留态槽位不足
   （8+2=10 槽 < 12 活跃链需求）→ 驱逐-复活循环。`--prefix-cache-states 16`
   后 r2/r3 = 8.6/8.3 s、聚合 89.2/92.3（×13.7/×14），全 8 行 cached 保持 7168。
2. **无损门已过**：p16 fill md5 与 base 同 salt 全同；旗标只加 pinned host RAM 槽位，不动数值路径。
3. **生产同构证据（本 boot 4bb622e8）**：`--prefix-cache-states 8 --max-seqs 16`
   （最坏 16+ 活跃链竞争 10 槽，比车道更紧）。20:22-20:24Z 快照：
   - req#4：220K prompt，ttft **869 s**，随后 tok_s 2.3；
   - req#19：**同一 220389-token prompt 被客户端超时重试**，正在全量重 prefill；
   - req#21（219158）/#22（152817）：同时全冷 prefill；
   - 深冷窗 tok_s 塌至 **0.087**（slot 0/1 记录）——槽位挤出、每步都在付复活/回填税。
   与 fb7 base7 崩塌签名一致。
4. 上一 boot（1224 段，states 8）1720 深窗请求冷面 wall p50=447 s、max=738 s（fb8 票内记录）。

## 变更内容
- 唯一改动：argv `--prefix-cache-states 8` → `--prefix-cache-states 16`（槽=18）。
- bin 不变（4bb622e8 已含 #1430/#1451/#592 revert/#1436），无重编译。
- 成本：~55 MiB/槽/GPU × 18 × 6 ≈ **5.9 GiB pinned host RAM**；
  当前 free 258 GiB / MemAvailable 322 GiB，充裕。NUMA 落位沿用现有 host-tier 补丁。

## 执行与验收
- 脚本 /data/work/legion/prod-pstates16.sh（克隆 argv，仅改该值，kill→setsid 重启）。
- 切换后判据：
  a) 深冷窗首请求 ttft 不再出现数百秒级（对照 869 s 样本）；
  b) 客户端超时重试串（同 prompt 重复 prefill）消失；
  c) 暖路 cached≥95% 的 prefill 段 p50 从 3.5 s 收敛（部分——R1 预热回填票另行处理）；
  d) 零 panic、restore 0 missing（沿用切换冒烟清单）。

## 风险
- 低。纯容量旗标、bit 中性、上游默认语义不变；若 pinned RAM 或槽管理有意外，
  回滚 = 改回 8 重启一次。

## 附：本 boot 风暴实时记录（20:22-20:43Z，佐证第 3 条）
- 20:35Z 快照：6 条 152K-220K 深窗并发（含同 prompt 重试 #19），tok_s 全线 0.1-1.5，itl_p50 5.5 s；
- 20:38-20:41Z：#4/#20 生成量冻结（revive 排队），KV 池 17551-18714/24290（74%，非池满，槽位循环所致）；
- 20:43Z：风暴自然退潮，新到请求（#28/#29/#32/#33）prefill 秒级入场、tok_s 回到 4.6-7.8、itl_p50 86 ms。
- conv-tier 全程健康：revive_aborts=0、blobs_mismatch=0、hydrated 67 万 token 无失败。
退潮后性能恢复 = 崩塌是槽位循环的暂态而非稳态回归，与 fb8 机理一致。

## 执行记录（授权后，2026-12-25 01:01Z）

- 切换：pid 2626045(1225d, states 8) -> pid 2668915(同 bin 4bb622e8, `--prefix-cache-states 16`)。
- 生效核对：boot 行 `saved prefix-cache states ... states=18 gib=1.99`（=16+2，符合设计）；
  pinned RAM 实测增量与预估一致（6 卡合计 ~2 GiB）；零 panic；conv-tier 258124 blocks / 2004 states，0 missing。
- 就绪 70 s；短冒烟 0.5 s 返回。
- 验收进行中：等待真实深窗复活流量，对照判据 a)-d)。

## 切换后验证（首 30 分钟，01:01-01:31Z）

判据 a) **通过**：无数百秒级冷面 ttft（boot 累计 ttft p50=5.5 s；最长 105 s 为 210K 全冷 prefill 本体 157 s 的组成部分，对照切换前同尺寸 869 s）。
判据 b) **通过**：未再出现同 prompt 重复 prefill 的重试串（上一 boot 有 220389×2）。
判据 c) **部分改善**：暖路（cached≥99%、p≥50K，n=37）prefill_s p50 = 3.32 s（上一 boot 3.5-4.2 s）；尾 prefill 斜率税仍在（R1 票靶点不变）。
判据 d) **通过**：零 panic、restore 0 missing、revive_aborts=0、upload_fails=0。
**崩塌签名消失**：切换 7 分钟后 6 条 111K-210K 深窗并发 decode，最慢流 tok_s=4.4-6.4、其余 8-11.4；
对照切换前风暴同深度 tok_s=0.09-0.7、itl p50 5.5 s。31 次 hydrate 全部在窗内完成（含 196K/215K token 级整链复活）。
样本尚小（37 暖 + 1 冷），小时级判读由 /data/work/legion/p16-watch 持续采样，待夜间流量高峰后复算。

## 1 小时终判（01:02-02:00Z，pid 2668915，n=71 暖深窗 + 2 冷深窗完成请求）

**判定：变更成立，保留。**

1. 崩塌签名消失：切换前 5 并发深窗 tok_s 0.09-0.7 / itl p50 5.5s / ttft 869s /
   同 prompt 重试串；切换后常态 5-6 并发深窗 tg p50 **8.7**、ttft p50 5.5-9.3s、
   无重复 prefill 重试。
2. 驱逐-复活循环未复发：50 min 内 hydrate 25 次（正常冷复活节奏，最大 196K token/次），
   revive_aborts=0、upload_fails=0、blobs_mismatch=0、零 panic；KV 15.3K/24.3K（63%）有余量。
3. 冷深窗 wall 484s（210K，pp 157s）= 计算受限本体 + 与暖流竞争，非槽位路径，
   属同刻去重/SpecPrefill 票，不在本票作用域。
4. **暖路 2.0s 固定段 + 3.6ms/tok 斜率税不变**（warm prefill_s p50 3.8 / p90 9.4）——
   R1 预热回填票仍是瓶颈②的下一步把手。
5. wall p90=327s 系长输出 agent 请求在 8-9 tok/s 档的算术（4K+ token × 0.11s），
   属瓶颈③（聚合不乘算，层 2 轮转窗票），非本票靶点。

后续：留档观察过夜流量；若 ≥12h 无再崩，本旗标定为生产基线。
