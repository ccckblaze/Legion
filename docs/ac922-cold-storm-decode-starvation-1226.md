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
