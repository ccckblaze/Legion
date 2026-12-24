# ac922 旗标电池汇总：生产候选清单（fb3–fb7，2026-12-24）

bin=c97f3f6e（bin-bump-1225b）。全部结论以配对设计（同 boot 流程、独立 conv-disk、
无损门 md5 对拍）为准；跨 boot 单样本结论一律作废重测。

## 已采纳候选（待生产 A/B，需单次授权）

| 旗标 | 收益 | 代价/边界 | 证据 |
|------|------|-----------|------|
| `--max-batch-tokens 8192`（b8192） | 暖波 c=8 聚合 +23%、wall −19% | c=4 持平，无已知代价 | fb5 |
| `--long-batch-tokens 32768`（l32） | 同上（+24.6%），单旗标改动更小 | 对冷 revive 崩塌无效（fb6 裁决） | fb5+fb6 |

两者收益同构，生产只需择一（l32 改动面更小；b8192 上限语义更直白）。生产现值
`--max-batch-tokens 4096`。

## 判负/撤回

- `--spec-k 1`（k1）：fb4 增益为跨 boot 方差伪影，配对下不复现（fb5）。深窗维持 k=2。
- `--warmup-prompt`（w3）：无收益（fb5）。
- fb3 两臂（mtp-window / long-dataflow-async）：判负（fb3）。

## 不适用于当前形态（上游约束，非性能判负）

- `--itl-target/--ttft-target`：要求 `--pipeline-groups 1`，与 6 卡 PP 双组形态互斥（fb6 BOOT-FAIL 实证）。
- `--deterministic`：与上述 SLO 旗标互斥，且关 prefix caching——仅门禁用，不上生产。

## 冷长窗崩塌（fb6 发现，fb7/fb8 裁决完毕，2026-12-24）

300s 空闲后 wave8：wall ×13.4（8.9→117s）、聚合 13× 塌缩，跨 boot 复现方差 <1.2%。
最终裁决＝**saved-states 槽容量挤占**（链数 12 > 槽 8+2），非哈希税、非批形、非带宽：

- fb7 scc（--conv-state-cache-mib 2048）：wall 116.1 vs 117.2 —— sidecar RAM 缓存无效；
  且 F1+F3 复活税修复已确认在主线（ba71a76c 起，生产 bin 已含）。哈希/盘读段不在关键路径。
- fb8 p16（--prefix-cache-states 16）：r2/r3 = 8.6/8.3s，全行 cached=7168 —— **完全消解**。
- l32/b8192 批形旗标对崩塌无效（fb6）；SLO 旗标与 pipeline-groups>=2 互斥（fb6 BOOT-FAIL）。
- 车道 states 默认 8（max-seqs 8 的配套档）；生产 max-seqs 16 下该默认更紧，但生产实测
  1720 条深窗仅 1.7% 全零命中 —— 生产为流式活跃流量、命中 97%，**不迁移该旗标**。

## 生产行动收敛

当前生产形态（热流 97% cached、roofline 24%、聚合封顶=引擎字节产出 ×1/c）下，
旗标电池无净收益项；行动收敛回三张立项票：T1 暖路固定税分解（r38k 臂）、
T2 MTP 深窗定价、层 2 轮转窗（聚合乘算唯一把手）。

## 挂账（低优先）

- SLRU 迁移：用户另线程评估中，勿动。
- 车道基线旗标建议：后续所有电池带 --prefix-cache-states 16（免再踩槽挤占）。
- C 票（窗间 KV staging 预取）：仅 1M/深冷条件挂账。
- MTP 伪 WARN（need_mib=0）：观测噪音，暂缓。
