# C 票设计 · PP→TG 的 KV staging 预取（层 2 前置，bit 中性）

日期：2026-12-30（boot G / bin-1229g / tip f150e7af + P1 `55748139`）。
状态：设计稿，未实施。目标读者：下一实现窗口。

## 1. 问题

6 卡 PP 深窗形态下，host-tier 缺失块的 host→VRAM staging 拷贝在步内同步完成
（#352 机制：每 stage 让渡 `kv_stage_cost` 个 HBM 块换 `stage_blocks` 个
`k_stage`/`v_stage` 槽位，见 src/model/core/exec.rs:1652、src/model/core/paged.rs:1779）。
暖路每轮 revive/backfill 的 host-wait 是 TG 固定税的成分之一；P1 的
`step-end state copies` debug 行与 dashboard host-time 相位将给出分段占比。

## 2. 方案

QSA `select` 窗头在步计划期定型（src/engine/lm.rs plan_step，14427 起）。定型后、
注意力核发射前，把**下一窗**缺失块的 host→staging 拷贝提前下发到 copy stream
（与计算 stream 异步），使核执行与拷贝 overlap。带宽充分性已由实测背书：
深窗 ~30 ms/步 × 14-17 GB/s ⇒ 每步可遮蔽数百 MB，远超 staging 需求；
约束不在带宽，在 ring 深度、prefill 尾块一致性与 lend 预算记账。

## 3. 关键不变量（bit 中性论证）

1. **同数据同序**：预取只改下发时机，不改每步实际读取的字节序列；
   `same bits either way` 口径先例见 #689（verify_prefetch / d512_prefetch）。
2. **prefill 尾块**：仍在写入的块不得预取；窗头判定须排除 partial block，
   沿用 radix 永不持有 prompt partial block 的既有约定（save_end 同处逻辑）。
3. **lend/租约交互**：被 `--long-lent-step-cap 8192` 租出再收回的块，
   预取队列项需带代数（epoch）标签，收回时失配的项作废回退步内路径。
4. **失败回退**：copy stream 报错时该窗回退同步 staging 路径，结果不变。

## 4. 实施切面

- exec 层：`Stage::kv` 增 `prefetch_window(missing_blocks, epoch)`，
  仅 copy stream 入队，无核改动（CUDA graph 外的 memcpy 不入图）。
- lm 层：plan_step 窗头定型处调用；每步至多一次，队列深度 ≤ stage_blocks。
- 观测：P1 debug 行扩展 host-wait 分项 + freeze sampler 计数。

## 5. 验收

- same bits 对拍 → 三门禁 → deepprobe。
- 判据：host-wait 相位占比 26%→≤13%（P1/dashboard 分段），
  深窗单流 TG +5-10%，暖路每轮 prefill 税 med ~2.6-3.4s → 下探。
- 低峰 warm GB/tok 不劣于 E 臂基线 7.1-7.6。

## 6. 与轮转窗（层 2）关系

层 2 乘算修复前，本票只抬每因子常数；轮转窗判负后本票独立成立，
是当前唯一未证的 TG 结构性把手（④冷风暴整形为配置层，已并管）。

## 7. 口径修正（2026-12-30 bump-1230 复核）

生产 argv 已含 `--paged-piece-shadow`（上游 paged.rs 的步内 piece 双缓冲：piece 的
host→staging 拷贝跑 side lane，与上一 piece 的核读另一 staging 半区重叠）。因此本票
§2 的"步内同步填充"前提对**分层 prefill 路径不成立**，其残余增益只剩：
(a) 跨步/跨窗提前下发（本窗核执行期预取下一窗 pieces，收益随 piece 数减少而增大）；
(b) decode 单查询路（`staged()` 要求 n_tok>1，decode 不走 staging，其 host 读走
link 直读或 revive 上传，属 B1 revive-only 范畴）。
实施前先用 P1 的 `step-end state copies` 与 dashboard host-time 分段量化 staging
在暖路税中的实际占比，再决定 (a)/(b) 取舍；若 staging 占比 <5%，本票降为观察票。
