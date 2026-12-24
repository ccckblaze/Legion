 # fb6 电池结果：冷却-复活崩塌画像与 SLO 旗标不相容性（2026-12-24）

 ## 设计

 外置板 GPU3,4 单车道（--gpus 2），bin-bump-1225b（c97f3f6e），argv=生产克隆缩比
 （pipeline-groups 2, prefix-cache-states 8, prefix-cache-interval 8192），每臂独立
 conv-disk（convsmoke-fb6-*）。协议改为**冷却协议**：boot→500s warmup→fill 26246×4→
 wave8 r1→cool 300s→wave8 r2→cool→wave8 r3。目的：复现生产"长空闲后再来一波深窗
 请求"的超时形态，检验 fb5 采纳候选批形旗标（l32）与调度 SLO 旗标对崩塌的影响。

 臂：base(16384/8181) / l32(long-batch 32768/8182) / slo(--itl-target 50 --ttft-target
 3000/8183)。

 ## 无损门

 fill 段 base 与 l32 共用同 salt（f6-1..3），completion md5 跨臂逐一相等
 （088cf29801 / 32e1fb7172 / 7768e24dfb / 95c14e389c 全同）。**PASS**。

 ## 冷却崩塌（本电池核心观察）

 | 臂 | R1 wall/agg | R2 wall/agg | R3 wall/agg |
 |----|----|----|----|
 | base | 8.8/86.9 | **118.5/6.5** | **117.7/6.5** |
 | l32 | 9.0/85.5 | **118.3/6.5** | **116.3/6.6** |

 - R1 全 8 行 cached=7168，wall 8.8-9.0 s；300 s 空闲后 R2/R3 cached 掉到 5120 为主，
   wall 116-118.5 s（×13.4），聚合 6.5-6.6 tok/s（约 13 倍塌缩），且 r2/r3 等量复现
   ——**崩塌是稳态而非一次性暂态**。
 - 阶梯证据（serve 日志）：尾 prefill 段按行序 16/16/24/24/39/46/74/86/98 s 递增，
   即 revive/hydrate 串行护航：每行先做状态复活+KV 回填+重验证，才轮到下一行进入，
   并非并行度不足。r2 时刻伴随 `expert cache lent to a long prompt ms=68`（revive
   触发 lend）。
 - 机制归因：`--prefix-cache-states 8` 的驻留态在 300 s 空闲后被过期/驱逐，冷态下
   每行需走完整 revive 路径（含 state sidecar 单线程 SHA-256 ~0.95 s/条，即已定案的
   复活 1.01 s 税；F1+F3 修复在工作树、未上道）。

 ## 旗标裁决

 1. **l32（--long-batch-tokens 32768）对崩塌无效**：R2/R3 与 base 同构（118.3/116.3 vs
    118.5/117.7，差 <2%）。fb5 的 c8 收益只在**暖 revive 波**（无冷却）成立，冷复活
    路径的瓶颈是护航串行而非批形。批形旗标定位回归"暖波聚合器"，不解决冷长窗超时。
 2. **slo 臂 BOOT-FAIL（上游硬约束）**：`--itl-target/--ttft-target need whole steps:
    decoding groups in flight over the pipeline stages (--pipeline-groups, two by
    default over two machines) are not supported; pass --pipeline-groups 1 or drop
    the targets`。即 SLO 调度旗标与我们的多卡 pipeline-groups≥2 形态**互斥**；要启用
    需单组全步进（牺牲流水并行），本车道形态下不可行。该约束本身记为上游事实。
 3. **deterministic 模式互斥项**复核：`--deterministic` 拒绝 `--itl-target/--ttft-target`，
    两族旗标不共存，立项时勿叠。

 ## 含义与后续把手

 - 生产冷长窗超时的直接根因在 **revive 护航串行 + 驻留态过期后的全量冷复活路径**，
   批形/调度旗标均不触及。可动把手按优先级：
   (a) 复活税修复件 F1+F3（已实施、逐位对拍通过）上道；F2（同 boot 自有写免哈希）待拍板。
   (b) `--conv-state-cache-mib`：把已验证的 state sidecar 留在 RAM（~113 MiB/条，
       2048 MiB ≈ 18 条），使同 boot 二次 revive 免盘读+免哈希——直接命中本崩塌画像，
       旗标现成、bit 中性（首验完整性门保留），列为 fb7 首选臂。
   (c) `--prefix-cache-states` 容量/TTL 语义：8 槽在 5 并发×深窗下的驱逐顺序，属层 2
       轮转窗票范围，本电池不再展开。
 - 与生产对照：本 boot 暖路 cached 99.9%、req 20-63 s 正常；崩塌仅在 >300 s 无请求的
   冷复活波出现，与"夜间低峰后首批请求超时"形态吻合。

 ## 附：本轮数据位置

 - 车道脚本 /data/work/legion/fb6-run.sh；日志 /data/work/legion/fb6.out；
   波次明细 /data/work/legion/warmwave-f6*.jsonl。
