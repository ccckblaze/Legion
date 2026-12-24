# fb4 电池结果：spec-k / warmup-prompt 深窗并发裁决（2026-12-24）

## 环境

- 外置板 GPU 3,4 单车道（`--gpus 2`），bin-bump-1225b（c97f3f6e），
  argv = 生产克隆（`--pipeline-groups 2`，其余同生产 6 卡形态缩比）。
- 每臂独立 conv-disk 目录，互不污染；k1 臂与原 base 仅差 `--spec-k 1`（已 diff argv 核实）。
- 负载：warmwave fill 26246×4 → wave R1/R2（每请求 96 token，4 并发）。
- 首轮 k1 因脚本重复传 `--spec-k` 被 clap 拒绝（BOOT-FAIL），修复后以 fb4-k1b 重跑，数据有效。

## 结果

| 臂 | R1 wall(s) | R1 agg(tok/s) | R1 tg_med | R2 wall(s) | R2 agg | R2 tg_med | mtp_accepted_len |
|----|-----------|---------------|-----------|-----------|--------|-----------|------------------|
| base (spec-k 2) | 6.6 | 58.4 | 22.47 | 5.3 | 72.9 | 28.67 | ~1.90 |
| w3 (+--warmup-prompt 16384) | 6.1 | 62.9 | 23.38 | 5.9 | 64.6 | 24.58 | — |
| k1 (--spec-k 1) | **5.6** | **68.9** | **25.18** | **4.9** | **78.0** | **30.88** | ~1.81 |

decode 段 roofline：base 26.9/31.5%，k1 29.4/35.1%；两臂 decode_model_gb
（引擎字节/96tok）几乎相同（~1050-1090 GB），即 **k1 增益不是来自字节减少，
而是来自每步 verify 窗成本的下降**（4 行 × 草案深度 2→1 的批量形状收缩）。

## 裁决

1. **k1（spec-k 1）：采纳候选**。深窗 4 并发下 tg_med +8~12%、聚合 +7~18%、
   wall −8~15%，两轮方向一致；MTP 平均接受长度 1.90→1.81（−5%）但不损输出
   （verify 无损路径，接受前缀 byte-identical）。待做：同 prompt 跨臂 md5 对拍
   （无损门，fb5 内置）+ 6 卡 16 并发形态外推验证（生产 A/B）。
2. **w3（--warmup-prompt 16384）：拒绝**。R1 微好于 base、R2 反劣，无稳定收益；
   且使 fill 首请求直接吃内存前缀缓存（cached 7168），扭曲冷路径测量。
3. **口径修正**：`decode_model_gb/96` 是引擎总产出摊到单请求的伪指标
   （并发行互相计入），非 per-row 字节。此前"6 卡 B boot 22.40 GB/token 字节膨胀"
   的解读需降级为"带宽产出恒定下 tg 下降的反比投影"；per-row 真实字节恒定
   ~2.6 GB/token 的早前结论与本车道数据一致（243 GB/s ÷ 4×22.8 ≈ 2.67）。

## 后续（fb5）

- 无损门：同一确定性 26K prompt 打 base/k1 两臂比对 completion md5。
- T1 尾 prefill 速率臂：`--max-batch-tokens 8192` 与 `--long-batch-tokens 32768` A/B
  （判据：wave 内 prefill_seconds、R1 wall）。
- T3：`--itl-target/--ttft-target` SLO 臂。
