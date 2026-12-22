# AC922 生产 6 卡参数台账（bin-1226 boot 2026-12-22 14:44，534 可调项全量清点）

CLI 可调项共 534 个（`serve --help`，bin-1226 / 8084817f）。生产实际显式设置 68 旗标
+ 一组 env 注入。下表按域对照：**默认 → 生产值 → 偏离理由**。未列出的域按默认。

## 1. 并行/批形状（决定 wall time 结构）

| 旗标 | 默认 | 生产 | 说明 |
|---|---|---|---|
| `--gpus` | auto | 6（CVD=0,1,2,5,6,7） | 两 SXM 岛各 3 卡 |
| `--pipeline-groups` | 0 | 6 | 每卡一组，长 prompt 流水跨全卡 |
| `--pipeline-min-group` | 2 | 1 | 允许 1 卡成组（深窗借道） |
| `--long-batch-tokens` | 65536 | 16384 | 收窄长批防拖垮 decode 节拍 |
| `--long-pipeline-micro` | 4096 | 1024 | micro-chunk 1K（LEGION_LONG_MICRO 同值） |
| `--long-micro-per-stage` | 2 | 0 | 0=不限每 stage 微批数 |
| `--max-seqs` | 16 | 16 | |
| `--max-batch-tokens` | (auto) | 8192 | 全局步上限；层 2 教训：缩它会撞"每步全路由专家" |
| `--prefill-slots` | 4 | 2 | 风暴整形定案：4 冷窗并行抢 micro-chunk 拖塌 decode 带 |
| `--prefill-chunk` | (auto) | 4096 | |
| `--prefill-light` | 0 | 4096 | ≤4096 tok 走轻准入 |
| `--prefill-keep-cache` | (default) | 0 | 冷窗不占前缀缓存 |
| `--prefill-staging(-reuse)` | true | true/reuse | 深窗 KV 走 staging 环 |
| `--deterministic(-gather-ms)` | off/200 | **未开** | 生产未启确定性 |

## 2. KV / 驻留窗口（容量账）

| 旗标 | 默认 | 生产 | 说明 |
|---|---|---|---|
| `--ctx-size` | 4096 | 262144 | |
| `--kv-cache-tokens` | auto | 294912（LEGION_KV_VRAM 同值） | 每窗 VRAM KV |
| `--kv-host-tokens` | 0 | 1638400（LEGION_KV_HOST=1310720 为旧 env 名，argv 覆盖） | host 层 KV |
| `--cache-type-k/v` | f16 | q8_0/q8_0 | |
| `--resident-window-budget` | 0 | 1581056 tokens | 深窗总预算 |
| `--resident-window-starve` | 600 | 300 | 饿窗插队（starve1219 票） |
| `--long-lend-max-s` | 0 | 600 | lend 防饿死（12-16 事故票） |
| `--long-lend-cool-s` | 0 | 120 | 强制归还后 120s 冷却 |
| `--prefix-cache-states/interval` | 0 | 24 / 8192 | |
| `--admit-gather-ms` / `--admit-prefix-wait-ms` | 0 | 5 / 60000 | 同刻冷行同步起步 |

## 3. 专家缓存 / host tier（decode tg 主战场）

| 旗标 | 默认 | 生产 | 说明 |
|---|---|---|---|
| `--experts` | — | cache | host-tier 流式 |
| `--expert-cache-reserve-mib` | 1024 | 2048 | |
| `--expert-heat-pass-cap` | 0 | 1 | 热度学习 1 pass |
| `--expert-profile(-seed)` | — | expert-profile-legion.bin | 离线画像 |
| `--expert-peer-fetch` | off | on | 岛内 C2C 借读 |
| `--nvfp4-cache/fused/stage` | — | 1 / on / 1 | NVFP4 直载三件（LEGION_NVFP4_FUSED=0 是 panel 侧旧名，勿混淆） |

## 4. 投机解码（MTP）

| 旗标 | 默认 | 生产 | 说明 |
|---|---|---|---|
| `--spec` | off | mtp + shared-Q8_0 draft | |
| `--mtp-window` | auto | 32768 | 深窗仍开草案 |
| `--spec-max-batch/rows` | 0 | 16 / 63 | |
| `--spec-depth-stop` | 0 | 0（自适应深度） | |

## 5. 冷层 conv-tier（SSD）

| 旗标 | 默认 | 生产 | 说明 |
|---|---|---|---|
| `--conv-disk` | off | /data/cache/conv-tier-s88six | |
| `--conv-disk-gib/ttl-min` | 0 | 512 / 0（TTL 关） | 配额已顶格（用户令：不得自行扩容） |
| `--conv-disk-policy` | fifo | slru | 12-18 lcslru 票 |
| `--conv-disk-hydrate-gate-ms` | 5000 | 5000（同默认显式） | |
| `--conv-disk-hydrate-budget` | 256 | 256（未动） | 实测 256/1024 无差 |
| `--conv-state-cache-mib` | 0 | 2048 | |

## 6. 内核/数值路径（bit 性相关）

on：`--qsa-attn-chain --qsa-scores-tc --ple-ops --weights-fp16 load --weights-fp16-gates
--hc-fuse --long-dataflow --long-dataflow-peer --nvfp4-fused`
未开（候选）：`--long-dataflow-async`（自述 same bytes/outputs，tail6 A/B 挂账）、
`--decode-fuse`、`--fair-share`、`--itl-target/--ttft-target`、`--ssd-prefetch` 全族、
`--expert-ssd` 全族、`--keep-vram-free`、`--auto-recover-memory`。

## 7. env 注入（非 argv）

`LEGION_DECODE_WALL_SHARE=90`、`LEGION_DECODE_WALL_MIN_ROWS=1`、
`LEGION_DECODE_WALL_COLD_MIN_TOKENS=16384`、`LEGION_HYDRATE_HOLD_MS=30000`、
`LEGION_DEBUG_STEP_TIMING=1`、`LEGION_PANEL_PORT=8077`。

## 判读入口

- 每域默认与生产值的偏离均有事故/实测票支撑（docs/ac922-queue-starve-rca-20261219.md、
  ac922-long-lend-starvation.md 等）。
- 未开的候选杠杆按"墙钟贡献度"排序分析时，优先核对 §1 prefill 并行度与 §6 async 流水。
