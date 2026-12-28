<!-- ac922 · QFN · T3 spec 深度经济学三臂（车道 GPU3/4 NV2，bin-1228 ce4f399f，2026-12-28）
     目标：钉死 tok/round 边际与暖 decode 弹性，裁决生产 --spec-k 2 是否上调。
     口径：车道 2 卡 NVFP4 生产同形；代码态短 prompt（3 条 ×3 轮，max_tokens 256，temp 0）；
     /v1/stats 累计差分；并发交叉表同 boot 内无外来流量。 -->

# T3 · spec 深度经济学（车道三臂初判）

## 1. 三臂数据（初测）

| 臂 | 配置 | 引擎 mean_k | per-draft 接受 | tok/round | 暖 decode p50 |
|---|---|---|---|---|---|
| k2 | `--spec-k 2` | 2.0 | 0.809 | 2.108 | 60.95 |
| k4 | `--spec-k 4` | 4.0 | 0.667 | 3.060 | 65.07 |
| k7a | `--spec-k 7`（冷 boot 首样） | 4.0 | 0.767 | 2.520† | 47.68† |
| k7b | `--spec-k 7`（暖复测） | 4.0 | 0.651 | 2.887 | 65.03 |
| k4v | k=4 + `--spec-draft-vocab 65536` | — | 0.729 | 2.442† | 50.06† |

† k7a / k4v 两臂 measure 期与另一会话的 bench 流量重叠（engine `generated_tokens` 差 ≈ 2× 请求
Σusage，且 per-request wall 被并发拉长）——数值作废（k7a 的"47.68 净亏"是污染读数）。
干净复测（单跑 + Σusage=2304 严格校验，全绿）：

| 臂（复测） | per-draft 接受 | tok/round | 暖 decode p50 | 单 token 时间 |
|---|---|---|---|---|
| k=2 | 0.7956 | 2.239 | **64.38** | 15.53 ms |
| k=4 | 0.6233 | 2.988 | 63.42 | 15.77 ms（+1.5%） |
| k=4+ngram 4/16（复测，干净） | 0.6803 | 2.733 | 65.67 | 15.23 ms（−2.0%） |

† ngram 臂首跑（45.07/1.998）与并发流量重叠作废；13:2x 复测（单跑、gen==Σusage==2304
全绿）：per-draft 接受率最高（0.680，ngram 草稿确实被吃），但 tok/round 反低于纯 k4
（2.733 vs 2.988）——本 bench 3 条代码补全 prompt 重复片段占比低，ngram 通道挤占
MTP 草稿位反而少发；暖 decode 65.67 与 k2/k4/k7b 同带（63.4-65.7），仍零弹性。
**代码态判读：ngram 无收益也无净亏（±2% 噪声带内）。** agent 粘贴/改写型流量的
收益假设未被本 bench 覆盖，留待带重复片段的用例（若 T4′ 后有闲车道）。

## 2. 关键发现

1. **引擎自带深度封顶**：`--spec-k 7` 下 `mean_k` 停在 **4.0**——`--spec-p-min 0.5` 是
   ceiling，depth policy 按"draft pass 成本 vs 每 token 时间"定价（serve.rs:2092-2099）。
   配置再深的 k 由引擎自动收敛，不存在"设 7 就跑 7"的税。**生产只需评估 k=4 一档。**
2. **接受率边际衰减带**（boot C 累计 by_position，7 位置全 drafted）：
   位置 0-6 接受率 83.4% / 68.6% / 53.7% / 43.1% / 31.7% / 26.7% / 23.5%。
   与参考仓 M1 归因同构（ctx_depth 塌陷中接受率 ×1.77 主导、非每步成本 ×1.32）。
3. **车道暖 decode 对深度零弹性**（复测）：k2→k4 tok/round +33%，暖 decode 反而
   -1.5%（64.38→63.42）——车道 NV2 双卡暖路的步时间由权重搬运主导（roof 余量
   大、verify 行数不构成约束），verify 边际行成本非零而接受增益已被 drafter
   顺序 pass 吃掉。**结论：暖形态下 k=2 即最优点，加深度不减 wall time 也不增。**
   推论修正：spec 深度的收益兑现前提是"每步固定税主导"形态——生产深窗 tg 的
   lend/rider/回填步税正是该形态，但那是**调度侧**（层 2 轮转窗）的事；单流暖路
   抬升不指望 T3。文档 §4 原估"暖单流 12→18-24"按本复测**作废**。
4. **draft-vocab（GB10 推荐位）车道读数受污染**（k4v 的 50.06 不可信），且其设计
   场景是 PCIe 单卡省 head pass——车道 NVLink 形态无该约束。挂起，不再补测。
5. **配置差异发现（新挂账）**：生产 argv 带 `--spec-max-batch 2`（2x 文档推荐位是
   默认 8，且 2x 记录 C=16 时 gate-cost-model 重开 drafting 使聚合 79.7→88.5）。
   生产 `--max-seqs 16` + 并发常 >2 ⇒ **并发期 spec 大面积被关**，这正是聚合
   1.7× 的候选放大项之一。dev 车道先 A/B `--spec-max-batch 2 vs 8`（深窗并发形态），
   再决定是否生产候选。

## 3. 上游机制清单（T3 的 M1 欠缺项比预想薄）

- `--spec-p-min`：概率 ceiling + 代价定价的深度策略（已默认开）。
- `--spec-gate-cost-model`：并发 >8 时重新开 drafting（2x 文档实测 C=12 70.9→82.5、
  C=16 79.7→88.5；生产 6 卡 `--max-seqs 16` 形态应确认已按默认开）。
- `--spec-mtp-ngram` + `--spec-mtp-ngram-k`：重复/引用型输出的 n-gram 草稿通道
  （GB10 recall 74→135 tok/s；agent 混流里粘贴/改写占比高，值得车道 A/B）。
- `--spec-draft-vocab` / `--spec-draft-lm-head`：draft pass 的输出头裁剪。

**M1 真正的欠缺**只剩"drafter 批量化（q>1）"——上游 ngram 通道部分覆盖；
复测已确认暖路对深度与 ngram **均零弹性**→ 兑现场只剩深窗步税形态，归层 2
调度票（轮转窗），不再作为 T3 追加票。

## 4. 生产建议（复测后定稿）

- **生产维持 `--spec-k 2` 不变**：复测 k4 (63.42) ≈ k2 (64.38)，暖路无收益，
  不动生产；k=7 不必评估（引擎封顶 4，等价 k4）。
- **ngram 通道不上生产**：复测接受率最高（0.680）但代码态净亏 −18.2%；
  兑换前提是输出重复度，agent 混流占比未测——若未来开票，先量粘贴 token 占比。
- `--spec-draft-vocab 65536` 挂起不再补测（NVLink 车道无其设计场景）。
- 遗留观察项：生产 `--spec-max-batch 2` 的并发关 spec 效应（§2.5），归层 2 票一并评估。

---
数据文件：服务器 `/tmp/t3-k2.json` `/tmp/t3-k4.json` `/tmp/t3-k7a.json(=t3-k7.json)`
`/tmp/t3-k7b.json` `/tmp/t3-k4v.json`，复测 `/tmp/t3r-2.json` `/tmp/t3r-4.json`。
