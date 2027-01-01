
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

### 深窗（100K）A/B：`--long-pipeline-micro 3072 → 4096` 判负（07:05Z）
- 夹具：`/tmp/probe-deep.py`，9670 词 ≈ 100K token，随机种子（全冷 prompt），单探针串行、针间 45 s。
- fill16 keeper（boot 2731987，m=3072）：首针 104.5 MB/tok（专家缓存冷启动税），稳态两针 **33.99 / 34.04 MB/tok**，wall 124.3 / 133.5 s。
- mic4096（boot 2748570，m=4096，其余同 keeper）：干净 4 针 **33.8 / 47.6 / 51.7 / 39.3 MB/tok**，wall 130.4 / 156.6 / 189.6 / 150.1 s。
- 判读：静态模型（`docs/ac922-pp-scheduling-static.md` §1/§2）预测 m 放大应使字节 ∝1/m（−25%）；
  实测最优针 33.8 ≈ 基线 34.0，**收益为零**。根因：专家缓存被借出时
  `Worker::long_micro_cap`（#1216，src/engine/lm.rs:14379）按借出后剩余 VRAM 重算 micro 上限，
  `--long-pipeline-micro` 只是**上限**而非实际值 ⇒ m=4096 被借出预算截回 3072 档。
  早高峰真实流量同时抬高后几针（回填带宽争用），使 mic4096 更无优势。
- 裁决：**keeper 维持 peer + fill16（m=3072）**。放大 micro 这条路需先解决借出预算截断，
  属于代码票而非配置票。

### 生产中断事件（07:08Z，非本轮配置所致）
- 07:07:55 切回 keeper 起新 boot：`ggml_cuda_init: failed to initialize CUDA: initialization error`，
  `6 GPUs asked for, 0 found`，进程退出；07:08:29 重试同错。两次 `nvidia-smi` 均正常枚举 8 卡、显存已清空（内置卡各 1 MiB）。
- 同机另有他线程进程持有 GPU fd：pid 543529（legion，占外置 GPU3/4 共 61 GB）、pid 1414359（python3.11）。
  本轮**未 kill 任何他人进程**（dev 车道与外置卡归其它线程）。
- 定性更正（07:12Z，已修复）：**不是硬件/驱动故障**。根因是 `/tmp/env-prod-fill16.nul`
  被一次对二进制 nul 文件误用文本 `grep -v` 写坏（内容只剩警告行 + FILL_LAYERS，
  丢失 `CUDA_VISIBLE_DEVICES` 与 API key）⇒ `env -i` 起进程 `cuInit` 返回 3
  （initialization error）。裸 env 与修复后的 env 对照实验证实：修复后 cuInit=0、6 卡可见，
  keeper 第三次拉起 HEALTH-OK（boot 2780996，07:11:51Z）。
- 教训：nul 分隔的 argv/env 文件一律用字节级工具（python/tr 输出侧重定向）编辑，禁止 grep 直改。

## 2027-01-01 evening bump-0101: upstream b64929de on prod (baf43928)

Bump line `bump-0101` (pushed to origin): keeper docs rebased onto upstream
`eel/main` @ `b64929de` (Decoding groups in flight by default on 4 V100s with
Flash-Next MTP) + the empty-text-part API fix + a merge fix.

Merge fix `baf43928` (paged): the dash-line commit `f6896709` renamed
`legion_paged_attn_piece` to the plural `..._pieces` (side-lane shadow),
while upstream's new `copy_host_blocks` (QSA host copy, #1529 lineage) calls
the singular build+copy entry with no attention launch. The merge left the
singular call dangling (E0425). Fix restores the singular entry in
dispatch.cu/common.cuh/paged.rs with the plural kernel's `slot_base` arg
pinned to 0, matching upstream's launch-free semantics exactly.

Keeper: same argv/env as before (`--pipeline-groups 6` explicit, so the new
upstream auto-default (4, and only for a flagless 4-stage boot) does not
apply; `--prefill-peer-stage` + `LEGION_DEBUG_RAM_FILL_LAYERS=16` kept).
Prod switched 17:31 local; health ok, git=baf43928, model load 34.5 s,
6 stages [0..8 .. 40..48]. Smoke: empty text parts accepted; a greedy 16-token
reply served in 1.4 s warm. First-probe 190 s walls were boot-cold prefix
cache plus live traffic, not a regression (repeats at 1.4-2.0 s).

Post-switch 180 s window (live traffic, 4 running / 6 in flight):
decode 410.3 GB/s busy-window device read (V100-peak, healthy);
prefill 29.2 GB/s; per-stage decode busy only 5.5-6.8 % of wall -
wait-bound decode confirmed unchanged (SLO trio still CLI-rejected at
pipeline-groups>1, so the keeper still has no floor guarantee).
Next: the P1 route-gate stages>1 ticket proceeds on this line.
