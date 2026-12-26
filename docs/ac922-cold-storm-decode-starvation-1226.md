# 冷风暴期 decode 饥饿取证与整形实验计划（boot 0de27572/dashui1225，2026-12-26）

## 现象（生产 12:10 切版后，13:01-13:03 CST 自注入冷风暴）

同一引擎下并发 4 条 40K 冷 prefill 时：

- 冷请求自身：`prefill_seconds` 41.1-51.9 s（40 823 tok，约 790-990 tok/s），
  而单条独占时（13:16 iso 复测）为 34.6 s（1 180 tok/s）→ **并行冷窗互相拖慢约 35%**。
- 风暴期间在解码的暖行：`decode_tok_s` 掉到 **0.57-1.2**（暖路稳态应为 20-31），
  `queue_ms` 出现 2 117-2 128 ms 排队；短 prompt（670 tok）冷跑 prefill 也要 12.8-14.9 s。
- 风暴结束 0.5 s 内全部恢复：同盐热路 wall 0.8-1.7 s、tg 31.2-64.6。

即：**冷 prefill 与 decode 行共享引擎步时，decode 推进频率被冷块挤占**，
这是此前"聚合 tg 不乘算"结论在 prefill 侧的对应物，也直接抬高纯 decode 请求的 wall time。

## 代码路径（合并 95a49039 后复核）

1. `plan_step`：lent 大步预算 `max_batch = long.lent_budget(long_batch.max(max_batch_tokens))`，
   本生产 `--long-batch-tokens 16384` → 与 decode 同步步的冷预算仍是万级 token/步；
   decode 行每步只推进一次，步长 = 冷块时长 ⇒ tg 上限 = 1/步长。
2. 上游 `--itl-target`/`--ttft-target`（#628，`src/engine/lm/slo.rs`）正是此问题的机制解：
   用在线步时模型把每步 prompt 预算压到步时目标内，"prompts at risk 优先"防 TTFT 超时。
   **但 `slo::check` 拒绝 `--pipeline-groups > 1`**（在飞组没有整步时延可测），
   本生产 argv 是 `--pipeline-groups 6` ⇒ 现在 SLO 目标根本无法开启。
3. `prompt_shared_cell`（共享步格帽）仅 integrated 单卡路径置值（lm.rs:5921），
   6 卡分层不命中；`lent_step_cap` 默认 `usize::MAX`（仅 tp-pair / gateless 收紧）。

## 整形实验（生产，当晚流量授权）

同一注入电池（4×40K 冷并发 + 每 10 s 暖探针 + 短冷探针）打三臂：

| 臂 | 配置 | 观察 |
| --- | --- | --- |
| E1 | 现参数（groups=6, batch=16384） | 基线：上文 13:01 数据即 E1 |
| E2 | bin-mrg1226 + `--pipeline-groups 1 --itl-target 2000 --ttft-target 120000` | 风暴中 tg、冷 wall、C=4 暖聚合 |
| E3 | bin-mrg1226 + groups=6 + `--long-batch-tokens 8192` | 保留轮转组，压冷步长 |

判据（不降输出质量前提下）：
- 风暴中暖探针 wall p50：E2/E3 目标 ≤3 s（E1 实测 54 s 级）；
- 单条冷 wall 不退化超过 +15%（E1 iso=36.2 s）；
- 无风暴时 C≥4 暖聚合 tg 不低于 E1 现值（约 42-47）。
胜出臂留在生产；若 E2 因 groups=1 伤及暖聚合，则以 E3 为准并把
"轮转窗 × SLO 目标兼容"作为上游候选票（slo::check 放宽需要整轮时长模型，属结构改动）。

## 附带结论

- `--long-alone-tokens 16384`（此前已切）只影响"无 decode 时"的冷大步，与本饥饿无关。
- 冷层复活路径（F1+F3）在新 boot 再确认：31 232 tok / 10.4 s，`revive_aborts=0`。

## slots A/B 实测（12-26 午后，bin-dashui1225，同电池 4×40K 冷 + 2 victims + 8 probes）

| 臂 | `--prefill-slots` | 单条冷 wall | 首条暖 probe | 电池冷完成时刻 | 聚合 pp+dg (tok/s) |
| --- | --- | --- | --- | --- | --- |
| E1 | 4（默认） | 219.7-220.5 s | 209.9 s | ~221 s | ~742 |
| E4 | 2 | 170.5-171.2 s | 153.9 s | ~171 s | ~956 |
| E5 | 1 | 170.6-171.4 s | 154.4 s | ~171 s | ~956 |

服务端逐条口径（`request done`）：
- E5（串行）：四条冷 queue_ms = 1 / 35.0 / 76.3 / 117.5 s，各自 prefill_seconds 34.9-41.2 s ⇒ 纯排队串行，总量 = 4×单条 pp。
- E4（双并行）：queue_ms = 1.1 / 1.3 / 36.2 / 79.9 s，prefill_seconds 35.9 / 79.8 / 87.6 / 82.2 s ⇒ 并行两路各降速约 2.1-2.4×，**总吞吐与串行相同**。

**判定**：
1. 冷 prefill 的聚合速率受内存/算力 roof 约束，**并行度不产生乘算收益**，只把同一份带宽切成 N 份并稀释 decode 步频。
2. E4 ≡ E5（wall、probe、victim 全列一致，方差 <1%）。取 **slots=2** 为生产档：保留双并行以吸收小请求（<8K）的尾延迟差异，且与 E5 无任何可测损失。
3. E1 默认 4 为最差档（冷 wall +29%，probe 首响 +36%）——本次风暴超时的直接放大器。生产 argv 已固化 `--prefill-slots 2`。

**遗留**：victim 在冷风暴中 queue 145-159 s 的问题（E4/E5 同现）不是 slots 档能解的——它是冷块挤占 decode 步时（本文档第 2 节机制），需 E2/E3（`--itl-target` SLO / `--long-batch-tokens 8192`）裁决，在流量授权窗口内执行。

## bin-mrg1226 构建与冒烟（12-26 14:21-14:36 CST）

- 上游合并树（8990ba1b）链接报 `ncclCommDestroy/ncclGetErrorString` undefined（ggml-cuda 新 NCCL 路径）；系统 `/lib64/libnccl.so.2.21.5` 存在，构建脚本加 `RUSTFLAGS="-C link-arg=-lnccl"` 后通过。产物 `bin-mrg1226/legion`（sha b62a6cdd…）。
- 旗标核实：`--itl-target`/`--ttft-target` 存在；帮助文本确认与 `--pipeline-groups > 1` 互斥、且与 `--deterministic` 互斥 ⇒ **E2 臂必须 groups=1**，E3 臂（groups=6 + `--long-batch-tokens 8192`）不需要 SLO 旗标、可在现生产形态直接做。
- dev 车道（GPU3+4，:8096，独立 tier `conv-tier-devmrg`）冒烟通过：boot/health/chat 200，车道已停。外置双卡 NVLink 互通，无 P2P 崩溃。
- 生产现态：`bin-dashui1225`（0de27572）+ `--prefill-slots 2`（14:28 CST 切回，HEALTH-OK，pid 3259124）。E4 复测轮（14:03-14:26 的 slots=2 boot）与首测一致：冷 wall 170.3-171.2 s、串行化完成形态同 E5、victim queue 118-157 s 仍在。

## E3 优先的执行序（更新）

1. **E3**（现生产 bin + `--long-batch-tokens 8192`，groups=6 不动）：风险最小、无需换二进制；判据 = victim queue p50 显著下降且冷 wall 退化 ≤15%。
2. **E2**（bin-mrg1226 + groups=1 + `--itl-target 2000 --ttft-target 120000`）：需换二进制并牺牲轮转组；仅在 E3 不足以压住 victim 饥饿时上。
3. 两臂电池 = 本目录 `storm-battery2.sh` 同注入；胜出臂留生产。

## E2/E3 终判与 15:16 退出取证（12-26 15:20-15:30 CST）

### E2（groups=1 + SLO 目标）— 判负

- 电池数据（`storm-E2.txt`）：victim queue 124-163 s，与 E4/E5（slots 档）同量级，SLO 目标（`--itl-target 2000 --ttft-target 120000`）未改变排队形态；冷 wall 相对 E4 +3.5%。
- 伴随故障：该臂运行期报 `ERROR stage graph: paged_attn: CUDA launch failed (2)` 后降级继续跑——groups=1 + bin-mrg1226 组合在 6 卡形态下稳定性不合格。
- **结论**：SLO 目标机制不解决受害者饥饿（饥饿发生在 admission/步时分配层，非目标数值层），groups=1 不上生产。

### E3（现生产 bin + `--long-batch-tokens 8192`，groups=6）— 未终判

- 15:14 CST 拉起（pid 3270823），随后进程收到终止请求（日志末行 `INFO shutting down, 2 requests in flight`），电池未跑完 ⇒ 无有效数据，**不判胜负**。
- 重跑前置：确认 `--long-batch-tokens 8192` 与 bin-dashui1225 组合稳定（该臂不需要换二进制，CUDA 失败与它无关）。

### E3 重跑终判（15:30-15:37 CST，bin-dashui1225，同电池 4×40K 冷 + 2 victims + 8 probes）— 判负

| 指标 | E4（16384 基准） | E3b（8192） | Δ |
| --- | --- | --- | --- |
| 单条冷 wall | 170.5-171.2 s | 199.8-200.8 s | **+17.5%** |
| victim wall | 166.9-167.1 s | 196.7-197.1 s | +18% |
| 首条 probe | 153.9 s | 183.6 s | +19% |
| 风暴后 probe（2-8） | — | 2.4-2.5 s | 快速恢复 |

- 判据核对：victim 饥饿无任何改善（+18% 恶化），冷 wall 退化超 15% 门槛 ⇒ **判负**，`--long-batch-tokens 16384` 维持生产现值，已于 15:38 回退（health 200、0 错误、冒烟 0.5 s）。
- 该 boot 复现 `paged_attn: CUDA launch failed (2)`（cudaErrorMemoryAllocation）×3，全部发生在 stage graph capture 期间，随后 `capture refused → runs without replay` 降级继续服务——即 8192 大步形态在 6 卡 16GB 上触发图捕获显存短缺、退化为无 replay 执行（这本身也是冷 wall +17.5% 的一部分成因）。E2（bin-mrg1226 groups=1）的同款报错按此重新归因：**非二进制不稳定，是该轮图捕获预算不足**；但 E2 的判负结论不变（victim queue 无改善 + groups=1 牺牲轮转组）。
- **冷风暴 A/B 总结案**：E1(slots4)/E2(SLO+groups1)/E3(long-batch 8192) 三臂全部判负；生产维持 bin-dashui1225 + `--prefill-slots 2` + `--long-batch-tokens 16384` + `--pipeline-groups 6` 形态。victim 饥饿确认是 decode 步时分配的结构问题，归口层 2 轮转窗票（lend/micro_for），非配置层可解。

### 15:05-15:16 连续起停与 TERM 归因

- 时间线：14:33 boot（E2 换臂）→ 15:05 停 → 15:09 起（restore 试跑）→ 15:11 两次恢复失败（恢复命令把 `serve` 子命令切掉：快照数组以 `serve` 为首元素，`${A[@]:1}` 写法错误，正确为整数组透传 `${A[@]}`）→ 15:14 E3 boot → 15:16 E3 收 TERM。
- 排除项：无 systemd unit 管理 legion；`prod-watch.sh` 只读探测（pgrep+curl，300 s 周期）无任何 kill 逻辑；`armsfast/armsfw/queue3/interf-arms` 均为 11 月旧脚本且当日无进程在跑；audit/journal 无 OOM 记录。
- **归因**：TERM 来自上一轮会话的臂切换序列（换臂脚本模式即 switch-slots.sh 的 `kill -TERM` 语义），会话中断于"停旧臂"与"电池注入"之间，新臂未按计划补拉 ⇒ 非守护误杀、非崩溃。15:23 以 bin-dashui1225 + 完整 argv + `--prefill-slots 2` 恢复，health 200、冒烟 0.5 s 通过（pid 3272837）。
- 纪律修正：换臂脚本必须"起新臂并确认 health 后才退出"，禁止在停旧臂与起新臂之间存在可中断的间隙；恢复命令统一用整数组透传写法。
