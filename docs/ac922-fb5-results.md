# fb5 电池结果：配对四臂 + 无损门（2026-12-24）

## 设计

外置板 GPU3,4 单车道（--gpus 2），bin-bump-1225b（c97f3f6e），argv=生产克隆缩比
（pipeline-groups 2），每臂独立 conv-disk 目录、boot→500s→cold(35.8K)→fill 4→
wave×2(4行)→wave(8行)。首轮 k1/b8192/l32 因 extra-flag 追加致 clap 重复参数拒收
（base 臂不受影响），改参数化 argv 以 fb5b 重跑，全部数据配对有效。

## 无损门（确定性）

fill 段三臂共用同 salt（f5bf-1..3），completion md5 跨臂逐一相等
（1b906c94e3 / 914817b628 / aa07ed5423 在 k1、b8192、l32 全同）。
spec-k 与批形旗标均不改贪心输出。**PASS**。
（此前跨臂"md5 不同"为测试构造伪影：波次 salt 含臂名，prompt 本不同。）

## 冷 prefill（35.8K token，2 卡道）

base 219.8s / k1 219.5s / b8192 220.0s / l32 220.3s —— 四旗标全同（±0.4%），
冷 prefill 不受 spec-k/批形影响，速率 ~163 tok/s/2GPU（≈49 tok/s/卡）。

## 波次（26K 窗 revive）

| 臂 | R1 wall/agg/tg_med | R2 wall/agg/tg_med | R8 wall/agg/tg_med |
|----|----|----|----|
| base | 5.7/67.6/24.56 | 5.0/76.2/32.05 | 8.4/91.1/19.47 |
| k1 (--spec-k 1) | 5.9/65.1/24.24 | 5.3/72.8/30.11 | 8.5/90.4/19.16 |
| b8192 (--max-batch-tokens 8192) | 5.6/69.1/25.95 | 5.0/76.4/29.19 | **6.8/112.4**/20.02 |
| l32 (--long-batch-tokens 32768) | 5.8/66.3/24.74 | 5.3/72.6/27.60 | **6.8/113.6**/20.09 |

c=8 明细：base/k1 每行 prefill_seconds≈1.5-1.7、decode≈14.4-15.4 tok/s；
b8192/l32 出现 prefill_seconds 0.24-0.32 的行、decode≈19.8-20.5 tok/s。

## 裁决

1. **k1（spec-k 1）：判负撤回**。fb4 的 +8-12% 在配对设计（独立冷目录、同 boot 流程）
   下不复现，反微劣；fb4 差异归因为跨 boot 车道状态方差。深窗下 MTP k=2 维持。
2. **b8192：采纳候选**。c=4 与 base 持平（不劣化），c=8 聚合 +23%、wall −19%，
   机理为 8 行 revive 波的尾 prefill 与解码窗打包进更大批，行等待被批内并行摊薄。
3. **l32：采纳候选**。与 b8192 同构收益（+24.6%），单旗标改动更小；
   c=4 微劣（R2 tg −14%，样本方差内）。
4. 两候选共同点：**高并发档批形上限**是 wall time 的一级把手；低并发档无收益。
   6 卡生产（max-seqs 16）的对应档位收益预期放大，需生产 A/B 证实。

## fb6（进行中）

base / l32 / slo（--itl-target 50 --ttft-target 3000）三臂，同 boot 内 c=8 波×3
轮间 300s 冷却，裁决 b8192/l32 收益的复现性与 T3 SLO 旗标。
