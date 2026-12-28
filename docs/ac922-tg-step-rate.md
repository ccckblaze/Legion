# TG 上限的真实约束：步率而非带宽（2026-12-28 实测）

**口径**：生产 `bin-1227i`（6 卡 PP6，QFN NVFP4）的 `/v1/stats` 采样，窗口 58.1 s，稳态 2 条解码流
（两条都是 ~160 K 上下文的深窗 agent 请求），14/16 slot 空闲。采样器 `/tmp/prodbase.py`。

## 实测

| 量 | 值 | 读法 |
| --- | --- | --- |
| 聚合 tg | **56.60 tok/s** | 2 流并发，聚合只有单流满速（参考矩阵 60.57）的 0.93 倍 |
| decode steps | 3263 / 58.1 s = **56.3 步/s** | 每步 17.8 ms 墙钟（decode.seconds 口径 73.3 步/s、13.6 ms/步） |
| tokens/step | **1.007** | 每步只产出约 1 个 token，与并发流数无关 |
| 每流 tok_s | 8.99 / 21.19 | 同一引擎里两流差 2.4 倍：时隙轮转不均，非带宽差 |
| itl p50 / p95 | 43.1 / 60.9 ms | 单个 token 跨 3-4 步（步率 56/s）才被采样一次 |
| ttft p50 / p95 | 2755 / 15587 ms | 深窗排队代价，wall time 的主要受害者 |
| decode roofline | ~26%（历史同型 boot） | 带宽余量 70%+，不是搬运受限 |

**结论**：聚合 tg ≈ 步率 × 每步 token 数。当前每步 token 数钉在 1，所以并发只分摊步率、不产生乘算；
要提聚合只有两条路：**提高每步 token 数**（投机草稿、或多槽同步步）或**提高步率**（削每步固定开销）。

## 每步 token 数=1 的直接来源：草稿门被钉死

生产 argv 带 `--spec mtp --spec-k 2 --spec-max-batch 2`。`src/spec/adaptive.rs` 的门是
`batch >= cfg.max_batch` 时不再草稿，`--spec-gated-depth` 默认 0（门后完全不草稿）。于是
**2 条流同时解码 = MTP 全程关闭**，每步每流只有 1 个 token。

上游默认是 `8`，且 `docs/serving.md` 对 `--spec-max-batch` 的量化正是同一形态（GB10，
Qwen3.8-Flash-Next UD-Q4_K_XL + Q8_0 MTP 头）：

> `--spec-max-batch 64` gives 8 users 81.6 -> 100.1 tok/s and 16 users 107-109 -> 146-147
> (at 8 and more users the default drafts nothing), 1-4 users unchanged, prefill unchanged.
> It moves greedy text at 8+ users (#827).

GB10 上收益有限是因为那里算力受限；本机的约束是步率（roofline 26%），草稿把步率直接换成 token 率，
理论上限是 `k+1 = 3` 倍。代价：8 流以上 greedy 文本会变（上游口径，非质量下降）；V100 无 FP8
tensor core，宽验证步的实际成本必须实测，不能照抄 GB10 数字。

**待测（A/B）**：`--spec-max-batch` 2 → 8 → 64，同 argv 其余不动。判据：聚合 tg、每流 tok_s 分布、
itl p50/p95、ttft p95，以及 `draft.experts_streamed`/字节每 token 是否恶化。

## 排除项

- `--long-alone-tokens` 是 **prefill 侧**旗标（`LongPrompts::alone_tokens`：无解码流时每步读 prompt 的
  token 预算，`src/engine/lm.rs:2578`），与解码步的槽位数无关。"长窗独占解码步"这一假设不成立。
- 带宽、专家命中率（p50 0.988）、conv-tier 健康度、queue p50（22 ms）都不是当前约束（历史同型 boot 数据）。

## 同日主线变更

- 面板：合入 `origin/dash-ui-1225`（`5f6b60ba` 服务端 history ring、`c53984a5` 墙条拆
  queue/revive/prefill/decode/preempt）。冲突解决原则为保留双方能力：`ADMIN_PATHS` 同时含
  `/v1/stats/history` 与我方 `/v1/setup`、`/v1/control_vector`（5 处冲突，见 `35d10c3a`）。
- bump：合入 `eel/main` 至 `9f0e62be`（#1456 Flash-Next NVFP4 宽验证步：`--shexp-side-max` 9→32、
  `--hc-fp8-mma-max` →128、`--hc-bf16-steps`、DFlash 2 宿主走查并行化；另修 CUDA graph 启动失败时
  未 join side stream 即返回、显存可能被复用的缺陷——与本机的偶发崩溃相关）。spec 字段冲突为
  双方新增字段并存（我方 `depth_stop` / 上游 `fixed_from`）。双 NVLink 岛相关上游工作
  （#1438 `--tp 2 --gpus 4`、#1478 输出头分块、#722 步gather 按空余显存）此前已在树内。
- **回归拦截**：生产线独有的 `dd0eb96c`（request-done 行补发 `hydrate_ms`/`preempt_ms`）不在
  `dash-web-polish` 谱系内，直接切产会让墙条的 revive/preempt 两段再次恒空。已 cherry-pick 为
  `d2717860`。切产验收必须跑一条真实请求并 grep 日志行的这两个字段（1227 夜的教训）。

## A/B 实测闭环（同日受控注入，同机同用例）

注入器 `/tmp/gateab.py`：8 条设计文档 prompt、temperature=0、MT=400（短窗）/1500（深窗）、
并发 C=1/4/8；同 boot 先后采样，排除版本间噪声。两臂均为 `bin-1229c`（git d2717860），
仅 `--spec-max-batch` 不同。

| 臂 | C | 聚合 tok/s | 每流 tok/s | tokens/step | drafted | accept |
| --- | --- | --- | --- | --- | --- | --- |
| gate=2 | 1 | 63.8 | 63.8 | 2.01 | 285 | 0.698 |
| gate=2 | 4 | 155.8 | 38.4-39.4 | **1.003** | **0** | — |
| gate=64 | 1 | 65.7 | 65.7 | 2.03 | 265 | 0.758 |
| gate=64 | 4 | **181.7** | 45.5-50.2 | **1.865** | 882 | 0.836 |
| gate=64 | 8 | **257.4** | 32.2-40.1 | **2.463** | 1989 | 0.763 |

判读：

- **C=1 两臂无差**（63.8 vs 65.7）：`batch >= max_batch` 门在 1 流时不触发，gate=2 的单流本来就带草稿。
  这钉死了"单流性能不是 spec 门的问题域"——单流瓶颈是暖路固定税与每步开销（见另票）。
- **C≥2 是断点**：gate=2 臂 C=4 时 `drafted=0`、tokens/step 钉回 1.003——门按设计把草稿全关，
  聚合被步率×1 钉死（155.8 靠的是 6 卡步率红利，不再乘算）；gate=64 臂 C=4 聚合 181.7（+17%）、
  C=8 聚合 257.4，且 8 流时每流仍有 32-40 tok/s（旧生产口径 5 流就塌到 ~9.4）。
- **深窗早测（前 boot 短样本）**：gate2 与 gate64 的深窗注入差异同向（63 vs 35.5 系暖机混杂，
  以本表同 boot 对照为准）。
- **代价核查**：gate=64 臂 `request done` 行 `decode_model_gb` ≈12.2 GB/请求秒（无字节膨胀回归迹象，
  #592/#1456 宽步担忧未复现）；`hydrate_ms`/`preempt_ms` 字段正常发射（d2717860 验收通过）。

## 最终生产配置

`bin-1229c` + `argv-prod-1229d-gate64.nul`：与 1228 基线**唯一差异 = 第 87 位 `--spec-max-batch 2 → 64`**。
其余参数不动（含 `--default-max-tokens 32768`）。上游文档口径：1-4 用户不变、prefill 不变，
8 用户以上 greedy 文本可变（#827）；本机实测 4 流每流 45-50（优于 gate=2 的 39），未见质量开关外副作用。
生产 pid 203965 @ :8090，日志 `legion-6-20261228-174310-g64.log`。

## 遗留（本票之外）

- 单流 tg 上限（65）与暖路 3.5-4.2 s 固定税：revive 修复件（F1+F3 已备，F2 待拍板）+ 回填 per-step 预算 + #598 适配。
- 轮转窗（层 2）：spec 门解决"每步 token 数"，轮转窗解决"步率本身的多槽同步"；聚合 257@8 流后下一步把手。
- `--spec-max-batch 2` 来历待 `git log -S` 追认（是否 V100 时代实测所设）。
