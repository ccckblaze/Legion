# AC922 阶段 0 测量（2026-12-22，bump-1222 后、不占卡）

对象：生产 6 卡 boot（bin-1224d @ e6c95b31 线，legion-src 7bab9b38，
09:17 起，日志 legion-6-20261222-091748.log）。

## 1. 回填曲线 / A 票裁决：结案（上游已转正）

- 生产树 `src/residency/experts.rs:6399` 已有 `const RAM_FILL_LAYERS: usize = 8`，
  `fill_per_step` 默认 8（`LEGION_DEBUG_RAM_FILL_LAYERS` 仅覆写）。
  即"每步 N 层 RAM→VRAM 回填"自上游 #37/#137 起就是默认行为，
  执行路径建议文档中"默认 0=不限速"的记录有误（那是更早的树）。
- 生产稳态 `expert cache hit_rate=0.944 hits=1188548 misses=70942
  swaps=1385`，不在 0.611→0.942 爬坡段。
- **裁决：A 票（--expert-fill-per-step 转正）结案为 no-op**；若要调 8 这个数，
  走挂账的环境变量即可，不必立 CLI 旗标。

## 2. 深窗 host 流量构成 / C 票重塑

step timing 行全天聚合（4607 步，步时长合计 3055 s）：

| 分项 | 字节 | 占比 |
| --- | --- | --- |
| pre_kv_host（prefill KV host 读） | 2055.0 GB | prefill 侧 host 流量 83.7% |
| pre_exp_host（prefill 专家 host 读） | 399.5 GB | prefill 侧 16.3% |
| dec_exp_host（decode 专家 host 流） | 1234.0 GB | decode 侧 host 流量 89.3% |
| dec_kv_host（decode KV host 读） | 147.7 GB | decode 侧 10.7% |

link_gb_s（C2C）p50=25.9 / p90=58.4 / max=90.4 GB/s。

- 结论一：**decode 的 host 流量九成是专家流**，不是 KV staging。
  "窗间 KV staging 预取"（C 票原形）对 decode tg 的收益上限只有 KV 那 ~11% 份额，
  原"+5-10% tg"预期失去字节构成支撑。
- 结论二：KV host 读的大头在 **prefill 路径**（2 TB/日）。深 prompt prefill 慢的
  host 分量应以 KV 上载为主攻方向；对应改动形态 = prefill 期 KV host tier 读
  与计算的重叠（数据流已有 --long-dataflow 系旗标占位）。
- 结论三：decode 专家 host 流（1.2 TB/日）的病根仍是 lend/轮转窗（层 2 主线票），
  本测量不构成新把手，但给层 2 验收提供了基线构成。

**裁决：C 票降级重塑** —— 原判据（host-wait 26%→≤13%，decode tg +5-10%）改为
候选两案：(C1) prefill 侧 KV 上载流水重叠（收益挂 prefill 速度账）；
(C2) decode 窗内 staging 双缓冲吃那 10.7% 份额（收益 ≤1-2% tg，性价比低，暂缓）。
立项前先量化深窗步内 host-wait 的同步点位置（deepprobe 或 STRATA_DECODE_TIMING 等价窗）。

## 3. 风暴队列（当日实况）

- 全量 queue_ms：n=108，p50=16.3 s / p90=571.6 s / max=1858.9 s。
- prompt≥8K：n=71，p50=173.1 s / p90=713.0 s / max=1858.9 s
  —— 长上下文请求的超时风险由排队主导，非 prefill 单项。
- admission ledger 401 行：block_hydrate 合计 1927、stop_prefill_slots 328、
  park 39 —— 准入阻塞大头是 hydrate 等待与 prefill 槽位停发。
- 印证用户方向：保留并行 prefill + 冷错峰优于串行；下一票应量化
  `--resident-window-starve 300`（boot 自述 300 s）与 prefill-slots 形状在
  冷风暴夹具下的 queue p90 差异。

## 4. conv-tier 冒烟（同日报备，见 docs/ac922-bump-1222.md）

bin-1225 GPU3/4：重启 revive 命中 24/24 blobs、1536 tokens、18.4 s vs 冷 142.3 s；
0 mismatch / 0 abort。hydrate upload 速率 ~3 GB/s 与生产日志一致。
