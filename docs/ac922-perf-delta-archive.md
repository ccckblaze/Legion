# AC922 二开性能改动留档（2026-12-22 归档，官方形态切换前）

按用户指令，生产参数回退到官方推荐系列（模型不变：QFN NVFP4 + MTP + mmproj）。
本文件记录我们侧（bump-1222 线，ours vs upstream main 68208563 = 111 files,
+10261/-2035）在性能层面做过、且官方形态下不再启用的全部改动，供后续用
pr-dash-panel 的 metrics 逐项重调时回溯依据。参数全量清点见
docs/ac922-prod-params-inventory.md（04f2a30a）。

## 1. 调度/准入类 CLI 旗标（官方树不存在，已从生产链移除）

- `--resident-window-starve <s>`（生产值 300）：老化插队旁路，防深窗饥饿。
  RCA: docs/ac922-queue-starve-rca-20261219.md。
- `--resident-window-budget <tokens>`（生产值 1581056）：常驻窗 token 预算定档。
- `--long-lend-max-s <s>` / `--long-lend-cool-s <s>`（600/120）：专家 VRAM 借出
  （lend）时长上限与冷却，防冷流风暴把缓存借空不还。RCA:
  docs/ac922-long-lend-starvation.md。
- `--prefill-light <tokens>`（4096）：小请求轻量 prefill 通道。
- `--admit-prefix-wait-ms <ms>`（60000）：带共享前缀请求的合并等待。
- `--conv-disk-hydrate-gate-ms <ms>`（5000）：盘层复活批量闸门。
- `--conv-disk-policy slru`：conv-tier 驱逐策略改 SLRU（保护区 50% 上限）。
  用户裁定暂缓评估，官方形态回 lru。
- `--spec-depth-stop 0`、`--spec-max-batch 16`：草案深度/批量闸门（官方
  --spec-max-batch 默认 8，此处曾按 6-card 实测放宽）。
- `--admit-gather-ms 5`：同刻冷入合并进步（官方有同名旗标；保留=官方默认 0 不启用）。
- `--prefill-slots 2`（官方默认 4）：风暴整形收槽。官方形态回默认。
- `--prefill-chunk 4096`、`--prefill-keep-cache 0`、`--prefill-staging-reuse true`：
  prefill 形状三件套（官方树无 keep-cache=0 的 spread 语义差异需复核）。
- `--expert-cache-reserve-mib 2048`（官方默认 1024）：缓存给 prompt 步留的余量。
- `--conv-state-cache-mib 2048`：会话 state 的 DRAM 缓存。
- `--mtp-window 32768`：MTP 头滑窗。官方默认 qwen4exp 独存 iGPU=32768、其余 0；
  生产 dGPU 曾手动 32768。官方形态回 0。
- `--long-micro-per-stage 0`：配合 micro=4096 绕 MIN_MICRO=2048 钳位
  （lm.rs:1598）。官方形态 micro 回 3072，无需该旗标。

## 2. 环境变量开关（官方树存在但语义/默认不同或我们强开）

- `LEGION_NVFP4_CACHE=1` `LEGION_NVFP4_STAGE=1`：NVFP4 scaled cache 进
  --experts cache + lend/stage。官方树已改 CLI 旗标（serve.rs:476/485 注释"替换该 env"，
  env 不再被读取；切换实测：仅 env 时 expert cache layers=1 slots=512，改 `--nvfp4-cache
  --nvfp4-stage` 后 layers=49 slots=23223 gib=60.5，与 bin-1226 形态 22888/59.7 一致）。
  生产 lane.env 现用旗标形态。
- `LEGION_DECODE_WALL_SHARE / _MIN_ROWS / _COLD_MIN_TOKENS / _CAP_MS / _PIPE[_FILE] /
  _SHARE_FILE`：解码墙钟让路调度（我们新增，官方树 grep=0）。生产值 share=0/90、
  cold_min_tokens=16384 等全部停用。
- `LEGION_HYDRATE_HOLD_MS=30000`：复活保持窗（新增）。停用。
- `LEGION_DEBUG_LEND_HANDOFF=0`：绕 #284 的映射步缓冲 bug（新增）。官方树含上游
  修复即不需要。
- `LEGION_KV_VRAM=294912`（6-card 实测上调，官方默认 262144）、`LEGION_KV_HOST=
  1310720`：回官方值 262144/1310720。

## 3. 代码层逻辑改动（不在旗标里，随二进制生效）

- 复活税修复 F1+F3（滚动哈希表 + sidecar scope-thread 重叠；0.953→0.529 s，
  逐位对拍通过）：docs/ac922-revive-queue-1s.md。已在 bump-1222 树，官方树无。
- `fill_per_step` 回填预算（仅 debug env 驱动，默认 0）：官方树同样未接 CLI。
- prefill_light / lend-starve / SLRU / decode-wall / resident-window 的引擎侧
  实现（src/engine/lm.rs, src/engine/queue.rs, src/residency/*）。
- 面板/遥测：queue 老化（waiting_oldest_ms，6eba98bc）、NUMA RAM、冷层盘命名、
  wall-time 堆叠条等（已在 pr-dash-panel 分支，其中 8d529773 的 replicas.rs 版
  引用缺字段，官方树由 3bdf65c3 补齐后可编译）。

## 4. 官方形态预期回归点

- 无 lend 上限：冷流长风暴期间专家缓存可能被借空（12-16 事故形态）。
- 无 starve 旁路：深窗饥饿可能复现（12-19 RCA 形态）。
- 无 SLRU：conv-tier 驱逐回到纯 LRU，风暴放大效应可能重现。
- 无 decode-wall：解码行与 prefill 抢步的让路保护消失。
- TTFT/wall 预期回到官方文档记录的量级（4x QFN UD 记录：C1 93.0 / C4 118.6 /
  C16 136.2 tok/s 级），用面板 metrics 逐项重新标定。

## 5. bin 谱系（近期）

bin-1220→1223→1224d（两次 gallocr 崩溃，缺 #1159）→1226（=生产现用，8084817f）
→bin-official（8d529773 + 3bdf65c3 修复，sha a13874bf，本档案的切换目标）。
