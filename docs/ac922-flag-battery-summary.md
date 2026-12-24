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

## 冷长窗崩塌（fb6 核心发现，进行中）

300s 空闲后 wave8：wall ×13.4、聚合 13× 塌缩，**可复现且非批形问题**。根因=revive
护航串行（尾 prefill 按行序 16→98s 阶梯）+ prefix-cache-states 过期后全量冷复活
（含 sidecar SHA-256 ~0.95s/条税）。把手：

1. F1+F3 复活税修复（已在工作树，逐位对拍过）→ 上道验证 queue p50 1013→~500ms。
2. `--conv-state-cache-mib 2048`（fb7 scc 臂在测）：同 boot 二次 revive 免盘读免哈希，
   bit 中性（首验完整性门保留）。
3. F2（同 boot 自有写免哈希）：待拍板，弱化跨 boot 完整性门。

## 挂账（低优先）

- SLRU 迁移：用户另线程评估中，勿动。
- C 票（窗间 KV staging 预取）：仅 1M/深冷条件挂账。
- MTP 伪 WARN（need_mib=0）：观测噪音，暂缓。
