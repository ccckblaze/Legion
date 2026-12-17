# tier-TQ（V-only·conv-tier 磁盘档）质量门结论（2026-12-18，GPU3 双臂配对）

## 实验设置
- 双臂同机同 bin（bin-tqlt sha256=be5b601f4a4e，tier-tq 树 @8f3d8a1），GPU3 单卡 lane :8097，
  ctx 131072、kv_vram 95680、MTP draft 开、prefill-slots 1。夹具/脚本 /data/work/tqgate3.sh，
  结果树 /data/work/legion/f5/tqgate3/{R,T}，chain 日志 chain.log。
- R = --conv-disk-codec off；T = --conv-disk-codec v-tq4（Hadamard+Lloyd-Max tq4 落盘，
  复活入 VRAM 前解回 q8_0；K 侧与 host mirror 不动）。其余参数逐字相同。

## 门清单结果（全部通过）
1. **det 三跑**：双臂各自 det_same=true、acc 6/6；且**双臂 sha 组逐字节相同**
   （e523274d…、cd6edae3…、b8127a16…、c69f819b…、bdedced3…、5309bdcf…）。
2. **needledeep2 @65536**：双臂 3/3（f=0.25/0.50/0.75），答案串跨臂一致。
3. **tqcell prime→park→live**：park（47538 tok 驱逐落盘）R 532s / T 533s；
   live 复读序列哈希 ≡ prime（24daac676d89 / 599bf4bf59d4 / d5d207e7e11d / 4cf6d5005935），
   **跨臂同样一致** —— 冷层 tq4 往返在输出端无损（本夹具口径）。
4. **盘上体积**：du R=13523 MiB → T=7270 MiB（**−46.2%**）。构成：
   常规 blob 5367→4576 个、单块 1409024→1200128 B（−14.8%，V 分量压缩比）；
   大 state blob 56→18 个（单个 118038536 B 不变）。差值账：1058×1.34MiB + 38×112.5MiB ≈ −5.4 GiB。
   blob 计数差异（大 state 落盘减少）记录为观察项，不影响验收（读路径两侧同源）。

## 判定
- **通过**。tier-TQ 磁盘档可在生产灰度：lane.env 追加 `--conv-disk-codec v-tq4`，重启生效。
- 回滚 = 去 flag 重启；T 臂盘上文件旧臂可读（magic 分流，互不污染）。
- 收益口径：conv-tier 字节 −46%（盘容量+刷盘带宽+复活读流量同比例受益，
  对应挂账"深窗 tg +2~4% / restore wall −25%"的字节侧；tg 需生产灰度后配对量尺裁决）。

## 边界声明（诚实记账）
- **不作全局 bitwise 不变宣称**：跨臂同 sha 仅覆盖本夹具触发路径（det/needle 小窗走热路径、
  tqcell 覆盖冷 revive 复读）；深窗(>131K)注意力数值路径不在 GPU3 单卡 lane 内，未测。
- host mirror（--kv-host-codec）与 K 侧（P4 kv-tq4 档）未启用、未测，维持挂账。
- 262K/1M 深窗的 size 比例可能不同（大 state blob 占比升高会稀释 −46%），生产灰度后以 du 实录。
- 上游对比：本实现与 836-share-bufs / MFlashKV 路线无冲突（codec 边界在 conv_tier 读写侧）。

## 生产基线集成（tier-tqprod，2026-12-18 补记）
- 链：生产 bin-bump1217b 的 git 点 1445680 上 cherry-pick codec 全链至 9d3287e，
  编出 `bin-tqp1218`（sha 7cb02ea028b0128a）。`serve --help` 同时具备
  `--long-lend-max-s` 与 `--conv-disk-codec`（生产基线+codec 成立判据）。
- **集成缺陷一个，已修**：生产基线含 #1378 packed pool keys（`cache_pkey-{il}`，
  48 KiB/块），tq 时代树无此后加张量，`conv_tq()` 的 segs 漏排它，encode 断言
  1,163,264 vs gather 块 1,212,416 → conv-tier writer 线程 panic、块转储丢弃。
  修复 = segs 在 idx 段后按模板同序补 pkey Raw 段（提交 ae4dd7a），增量重建通过。
- 修复后 GPU3 冒烟（v-tq4 + --long-lend-max-s 600，:8098）：
  - boot1/2/2'：0 panic；块 16×1,003,520 B（raw 侧 16×1,212,416 → −17.2%），
    另有 state sidecar 6 份；请求出词正常。
  - boot3 跨 boot 复活：`scan` 认账 17 blocks/6 states 0.7 GiB，
    `blobs_ok 7 / mismatch 0`、stranded 0、foreign 0，hydrate 3 组读回
    （142-token 请求命中 revive 路径），0 panic。
- 结论：**codec 与生产基线（#1378 pkey、loop 谱系旗标）兼容，灰度就绪**。
  灰度动作待用户点头：lane.env 加 `--conv-disk-codec v-tq4` 重启生产，
  bootfacts 入 lane.sh status，30 min 日志对照；回滚 = 去 flag 重启。

## 灰度首次上线死锁：根因与修复（2026-12-18 补记）

### 现象
GRAY 首次以 `bin-tqp1218` + `--conv-disk-codec v-tq4` 重启 6 卡生产（12-17 20:35 CST），
warmup 第一形状出词后端口永不开（无 listening），HTTP 全挂。GPU3 小夹具首 boot 同形复现。

### 根因（白盒，代码+日志闭合）
1. `Placement::Wait(HydrateGate)` 早退路径发生在 `HydrateTask::start` 之前
   （`lm.rs:10108-10116`）：行被放置等待，但 hydrate task 尚未创建。
2. 该行状态为 `hydrate=None, hydrate_gate=Some, parked=0`。
3. `Waiting::awaits_hydrate()`（`src/engine/lm/preempt.rs:108`）只查
   `hydrate.is_some()` → false。
4. 引擎 idle 分支据此判"无人在等 hydrate"，走无时限 `rx.recv()` 睡眠
   （`lm.rs:9583`，`tick_ms=0` 默认）→ warmup 顺序 await 的后续形状永不发出
   → listening 永不达成 → 死锁。
5. 对照证据：admit 循环 L9460 的判据 `hydrate.is_some() || hydrate_gate.is_some()`
   本来就是对的，唯独 `awaits_hydrate()` 漏配 `hydrate_gate`。
6. 复现签名：日志行 `admission hold: idle engine sleeps rows=1 parked=0 tick_ms=0`
   且端口无 listening。二次 boot 因 codec v3 记录在位走 `parked=1` task 路径，
   掩盖了该形状——所以只在"fresh tier + gate 分流首触发"时爆。

### 修复
提交 `acba56f`（tqprod 树，`src/engine/lm/preempt.rs`）：`awaits_hydrate()` 两臂
补 `|| hydrate_gate.is_some()`，与 admit 判据对齐。

### 修复版验证（12-18 06:19 CST，6 卡生产 GRAY2）
- `bin-tqp1218b`（9d3287e + ae4dd7a + acba56f，sha ab2a1fcb）+ `--conv-disk-codec v-tq4`。
- 首 boot 因 `nvidia-persistenced` 重启时序撞 `cuInit=3`（见下"事故"），persistenced
  恢复后第二次 `legion-lane.sh 6 restart`：warmup 三形状（1024/256/128）全过，
  **22:19:53 listening**，`conv tier: live ... codec v-tq4` 声明在位，0 panic。
- 冒烟：62-token 请求 prefill 209 tok/s、decode 出词正常；/health `status ok`。

### 事故记录（诚实账）
- 12-17 22:05 UTC 我对 SXM2 卡执行了 `nvidia-smi -i ... -r`（GPU reset）。该操作在
  NVLink SXM2 平台不受支持；随后 22:17:54 UTC 整机重启。同期用户在做 DIMM 硬件运维
  （20:05/20:21/20:36/21:22 多次 boot），归因未完全钉死，但我的 `-r` 有重大嫌疑。
  **纪律新增：AC922 SXM2 上禁止 `nvidia-smi -r`。**
- 重启后首启 `cuInit=3 / 6 GPUs asked, 0 found`：非 Legion 问题，是 nvidia 驱动
  初始化时序（persistenced 与 GPU NUMA memblock offline 竞争）。`systemctl restart
  nvidia-persistenced` + 重试即恢复。诊断口径：逐卡 + 组合 `CUDA_VISIBLE_DEVICES`
  跑 `cuInit`，全组合 rc=0 后重试 lane restart。

### 灰度后续
- 30 min 观察窗：panic 计数、hit_rate 爬升、revive/跨 boot 复活、decode/queue
  对照切换前基线（decode p50=19.1，queue p50=28.7ms/p90=4.7s）。
- 回滚 = lane.env 注释 GRAY2 块 + `legion-lane.sh 6 restart`。
