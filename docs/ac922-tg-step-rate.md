
### 臂序定稿（04:20Z）：现役=no-peer 基线，peer 臂待切
- 复核：现役 argv `/tmp/argv-prod-1231b.nul`（89 项）**不含**
  `--prefill-peer-stage`（03:40Z 更正段把 90 项的 `argv-prod-peer.nul`
  误当成现役，作废）。boot 日志 grep peer=0 与之一致。
- 因此 03:34 的 26K 冷 prompt 基线 = **no-peer 臂**：
  wall=49.7 s、prefill 49.6 s / 5 steps、link 965.9 GB
  （37.3 MB/tok）、link 19.5 GB/s（单卡 C2C 50 GB/s 满标的 39%）。
- with-peer 臂 = `argv-prod-peer.nul` + `start-prod-peer.sh` 已备好；
  A/B 判据：同 26K 夹具 link GB/s 应从 19.5 → 接近双入口，
  wall 应显著下降；boot 日志应出现 `prefill peer staging`
  （lm.rs stage_peers，配对=同 NUMA 岛首对：0↔1、3↔4，GPU2/5 无配对仅 warn）。
- 已启用项不变：--experts cache、heat-pass-cap 1、expert-profile、
  prefill-ring 3、long-dataflow-peer（decode 侧，与 prefill staging 不同机制）。

### Peer 臂 A/B 裁决（04:55Z，boot 2542717，`--prefill-peer-stage`）
- 配对全部同岛：0↔1←2、3↔4←5（boot 日志 `prefill peer staging`，两轮重复打印为 warmup+serve）。
- 同 26K 冷夹具（prompt_tok=25922，max_tokens=8）：
  - no-peer 基线（03:34）：wall=49.7 s、link 965.9 GB=37.3 MB/tok、19.5 GB/s。
  - peer 探针#1：wall=36.4 s、link 1102.1 GB=42.5 MB/tok、25.6 GB/s（probe 窗内）。
  - peer 探针#2：wall=45.0 s、link 893.4 GB=34.5 MB/tok、20.8 GB/s。
  - 并发两发（24883/23845 tok）：wall 36.8/35.1 s、26.1/25.3 GB/s。
- 判读：每 token 专家字节量基本不变（34.5-42.5 vs 37.3 MB/tok）——peer staging 不减少搬运量，
  只是给同岛对增加第二入口、提高并行度；wall 收益 -9%~-27%，link 峰值 19.5→26.1 GB/s，
  仍仅为单卡 NVLink2(50 GB/s) 的 52%、对级双入口(100 GB/s) 的 26%。**等待串行化，非字节带宽饱和**。
- 结论：保留 peer 臂（正向且无副作用），但主杠杆仍是**降低每 token 字节量**
  （prefill 期热专家驻留/不逐换出），即把 decode 的 hit_rate≈0.988 量级推向 prefill。

### 对口径的更正（针对 27 日"链路打满"调研）
- `link` 计数器=**host→GPU 的 NVLink2 bridge（C2C）字节**，满标 50 GB/s/卡；
  不是两岛间 PCIe 4.0 x16（那是 GPU↔GPU SYS 路径，prefill 专家流不走它）。
- "23.1 GB/s ≈ PCIe 25 已打满"不成立：23-26 GB/s = 单卡 C2C 的 46-52%，
  SM 14-19% + 设备读 28 GB/s 同向证明是**喂料等待**而非管道饱和。
- 三点叠加定性修正为：**专家缓存换入换出 × PP 分阶段步数放大 × host 入口等待串行化**；
  "跨岛链路"应替换为"每卡 host 入口利用率低"。
- 重复搬运结论保留成立（prefill 37 MB/tok vs decode 近零流，命中率差 ~80×），
  这仍是机制问题而非硬件极限，与参考矩阵 ~2 万 t/s PP 的可达性一致。

### 下一臂（排队）
- 更正：`fill_per_step` 非 CLI 参数，是环境变量 `LEGION_DEBUG_RAM_FILL_LAYERS`
  （src/residency/experts.rs:2778，默认 RAM_FILL_LAYERS=8，src/residency/experts.rs:6687）：
  RAM 回填线程每步执行的计划层数。调大=每步搬运更激进、等待更少但可能挤占 decode；调小反之。
  这是"回填 per-step 预算"的第一单变量位：在 peer 臂上 A/B `LEGION_DEBUG_RAM_FILL_LAYERS=16`。
- `--expert-split-misses`（需要 miss 分布 JSON）、`--expert-swaps-device`：次优先，待 fill 位裁决后再评估。

### fill16 单变量 A/B（05:05Z，boot 2626472 = peer 臂 + `LEGION_DEBUG_RAM_FILL_LAYERS=16`）
- 单变量：仅 RAM 回填层数 8→16，argv 与 peer 臂一致（含 `--prefill-peer-stage`）。
- 同 26K 冷夹具（prompt_tok=25922，max_tokens=8）四针：
  - no-peer 基线：wall 49.7 s / 19.5 GB/s
  - peer：wall 36.4 / 45.0 s，probe-窗 25.6 / 20.8 GB/s
  - peer+fill16：wall **34.5 / 31.7 s**，probe-窗 30.4 / 10.8 GB/s
- 判读：两针 wall 均优于 peer 臂（-5%~-8% vs peer，-30%~-36% vs no-peer 基线）。
  第二针 link 10.8 GB/s 低是因为该探针 5 steps/71.8 GB/step——回填预算变大后
  更多专家在更早的 step 完成搬运，单步字节下降、探针窗内均值被摊薄；
  因此 wall 才是主判据，link GB/s 在 fill 变化时不可跨臂直接比。
- 待观察：fill16 是否在 decode 侧挤占（回填线程占用更多层→与 decode 争 host 入口）。
  判据 = decode_GBps（基线 1.19-1.25）与 agg（基线 31-59）。

### fill16 观察窗判定（05:35Z，boot 2626472，33 分钟）
- decode 未挤占：dec_GBps 1.43（no-peer 基线 1.19-1.25）；tok_s p50=36.9、agg 峰 71.6、freeze 2/62。
- 裁决：**fill16 保留**，进入下一单变量位 fill32（同夹具双针 + 挤占判据同前）。

### fill32 臂裁决（05:40Z，boot 2714883）
- 同夹具有效针 1 发：wall=34.2 s / 26.8 GB/s（另一针命中前缀缓存，prompt 未失效但 0 步，弃）。
- 对比 fill16 双针 34.5 / 31.7 s：**持平**，回填预算收益在 16 层饱和；32 层无额外收益且回填线程占用更高。
- 定型配置 = **peer + fill16**（`--prefill-peer-stage` + `LEGION_DEBUG_RAM_FILL_LAYERS=16`），
  现役 boot pid 2716553（05:39:29Z），argv=argv-prod-peer.nul，env=env-prod-fill16.nul。
- 累计收益（同 26K 冷夹具 wall）：no-peer/fill8 49.7 s → peer 36.4-45.0 s → peer+fill16 31.7-34.5 s，
  **-31%~-36%**；每 token 专家字节未变，机制=同岛第二入口 + 每步回填层数翻倍，缓解等待串行化。
