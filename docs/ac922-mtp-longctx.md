# AC922 · 长上下文草案（MTP / DFlash2）落地账

> 2026-12-09 起。这份是"长上下文的草案侧"唯一账本：loop-ops 记引擎与容量，这份只记
> `--spec` 一族在本机的定价、以及参考仓/上游里能借的机制。基线号一律标形（同 seed 复活形
> `eval/aggarm2.py`，`AGG_SEED=20261208`，`WIN=262144`，`DTOK=400`，真满窗，四条同前缀）。

## §1 · 现产形对草案门的复算（`eval/p4full2.sh`，10:47-11:06，bin-unstgfit `15c1dd469caf`，4 卡 0/1/3/4，`:8099`）

为什么要重算：`eval/p4full.sh`（12-08 20:2x）跑到第三臂就撞上 §50.10 的满窗崩溃，k2/mr12/gcoff
三行从未落地；此后二进制换了两次（`bin-unstgfit` 钉住未成窗深步的 compute buffer、
`LEGION_NVFP4_STAGE/_FUSED=1` 定档），生产 argv 里的 `--spec-depth-stop 65536` 一直没在本形状上重裁。
它的出处是 `src/cli/serve/adaptive_settings.rs:63-65` 自述的 **2 卡**账（"−2-3% at 32-131K on a
2-GPU layer split"），4 卡是 12 层/卡，micro 与带宽账都不同。

| 臂 | 额外旗标 | C1 | C2 | C4 聚合 | C4 每流 | GB/token(C1) | dense | greedy sha | spill/err |
|---|---|---|---|---|---|---|---|---|---|
| `control` | `--spec-depth-stop 65536`（现产） | 29.30 | 40.89 | 69.45 | 14.2-21.3 | 6.83 | 77% | `4326b174…` | 0 / 0 |
| `ds0mw` | `depth-stop 0 --mtp-window 32768` | 44.91 | 61.32 | 79.64 | 16.3-28.9 | **2.99** | 61% | 同 | 0 / 0 |
| `mr8` | `ds0mw + --spec-max-rows 8` | 40.64 | 52.38 | 75.72 | 14.5-23.3 | 3.90 | 67% | 同 | 0 / 0 |
| **`x3`** | `ds0mw + rows 8 + --spec-gate-cost-model off` | 45.47 | **62.60** | **86.63** | **21.4-23.2** | **2.98** | 61% | 同 | 0 / 0 |
| `gcoff` | `ds0mw + gate-cost-model off` | 40.38 | 56.31 | 76.58 | 15.3-28.3 | 3.92 | 67% | 同 | 0 / 0 |
| `dv` | `x3 + --spec-draft-vocab 65536` | **45.78** | 54.12 | 71.03 | 15.1-25.0 | 3.01 | 61% | 同 | 0 / 0 |

**读法**

1. **门的方向在这台机器上是反的**：`depth-stop 65536` 使 262K 档**永不起草**，于是深窗只付 MTP 头
   的装载与稠密切注意成本，拿不到任何摊薄 —— `control` 的 C1 `GB/token=6.83` 对 `x3` 的 `2.98`
   （**−56%**）是这件事的字节证据：草案接受长度直接把每词元要流过的专家量砍掉一半多。
2. **红利在并发端不塌**（推翻 §50.9 的外推）：`x3` 相对 `control` 是 C1 +55% / C2 +53% / C4 +25%，
   三带同号。§50.9 的"C4 −26%"来自 b245 + STAGE=0 + `aggarm.py` 异源旧夹具，在新形上不成立。
   `x3` 还把 C4 的每流摆幅压平（21.4-23.2，vs control 14.2-21.3）——多智能体场景要的就是这个。
3. **行预算不能单独用**：`mr8`（rows 8 且成本模型在）三带都低于 `ds0mw`；只有把批门一起关掉
   （`x3`）才转正。与 `adaptive_settings.rs:11-19` 的自述一致：`off` 让成本模型自己称重，
   而 `rows` 只是它的上界。
4. **`--spec-draft-vocab 65536` 出局**（`dv`）：C1 只多 0.3，C2/C4 明显回落。
   §50.5 在 2 卡看到的 +1.5% 不在 4 卡复现 —— 又是形状敏感，不是噪声能解释的符号翻转。
5. **崩溃面**：六臂 `spill=0`、`cuda_err=0`、`lends=4-6`、`deepwin=0-3`，且六臂短程 greedy sha 全等
   ⇒ 12-08 20:35 死在 k2 臂的那个形状，在开门+收窗后不再复现。**待验**：深窗内容锚点
   （三门禁 + `eval/bigreq.py` 尺寸梯）与 C8 档（见 §4）。

**尚未定档的原因**：单臂一测，本框内摆幅 ±2%、跨 boot 更大，而 `x3` 对 `ds0mw` 的 C4 差只有 +8.8%。
`eval/p4pair.sh` 取 control/ds0mw/x3 三形各三次（同 boot 内重复）后再定。

## §2 · 上游未合并工作里，真属于"长上下文 MTP"的三件

`git ls-remote --heads upstream` 537 条分支里，与草案定价直接相关的三条（都不在 `upstream/main`）：

| 分支 | 内容 | 我们的判断 |
|---|---|---|
| `1252-mtp-depth` (`c619602d`) | `src/spec/depth.rs` 43 行：一个 verify 形状**首步要建图**，首采样因此偏贵；策略爬坡时把浅档按首采样记账，于是"宁深不浅"，GB10 实测 8K 档"半个回复都停在 7 草案/步，比 2-3 草案慢约 1/5"。修法：只测过一次的数量，按"重测过的形状相对其首采样的比值"折算 | **已 cherry-pick**（`4e4173e5`），候选件 `bin-depth`。它正好解释 §1 的 `mr8`/`gcoff` 反常：人工行预算赢了自动策略，是因为策略的账本本身偏深。落地判据 = `x3` 的 `--spec-max-rows` 能否从 8 放开而不掉速 |
| `1246-mtp-sparse`（PR #300） | `--mtp-sparse-head`：safetensors 检查点的 MTP 头用它自带的 indexer 稀疏注意，"as its head GGUF does" | 对 qfn **不适用**：`src/model/qwen4.rs:266-267` 明写 "Flash-Next's head file has 0"（头的 compress ratio 为 0 ⇒ 稠密），且 `mtp_window_check`（`src/engine/lm.rs:492-494`）规定头一旦稀疏，`--mtp-window` 就被忽略。对 **q4a3b 适用**：它的头本就稀疏 ⇒ q4a3b 的深窗草案不必靠截窗省钱，若给它加 `--mtp-window` 反而是倒退 |
| `1235-mtp-fused` | 装载"路由专家被融合"的 MTP 头（Qwen4-35B-A3B NVFP4）；per-expert 权重优先于融合副本 | q4a3b 线的装载件；与 qfn 无关，挂账 |

## §3 · DFlash2 对 qfn：不是配置缺口，是被测试锁死的架构门禁

§50.11 判"DFlash2 在 Legion 原生、不必二开"只对**实现存在性**成立；对**我们的模型**不成立：

- `src/engine/lm.rs:5169` 硬性拒绝：`Drafting::Model(_) && !arch.external_drafters()` ⇒
  `external model drafters are not supported for qwen4exp models`；
  `src/model/qwen4.rs:3067` 返回 `false`，且 **`src/model/tests.rs:30` 有断言锁死**。同名单还有
  `glm5next`/`inkling2`/`deepseek41`/`kimik3` ⇒ 作者对"新架构 + 外部草案"是统一姿态，不是漏配。
- 上游量产 DFlash 的是**稠密**的 Qwen3.8-27B 线（`docs/run/spark/qwen38-27b-nvfp4-2x-tp.md:117`
  `--spec dflash`，`docs/tuning-integrated-gpus.md:139`），它的 verify 行"读它自己的 21 GB，
  与行数无关"（`src/engine/lm.rs:514-517`）——深行边际便宜，才养得起块状草案。
- 代价账：抽头走 `exec.capture_hidden(...)`，而其语义是"**每层都在该步的全部行上跑**，
  不管哪些行要 logits"（`src/model/core/exec.rs:2268-2270`）。在专家乘积占窗时 ~61% 的形状上，
  这正是把 §1 里被 `--spec-max-rows` 按住的行成本乘算放大。
- VRAM：草案塔 1.2 GB（BF16）+ 每序列 4096 位置环形 KV，落在 §50.10 证明"没有余量"的 4 卡形上。

**判定**：DFlash2 换 qfn 的深窗红利，要同时付"开门 + 与作者设计意图相反的抽头代价 + 一份 VRAM 预算"。
在 §1 的 MTP 门定档、`bin-depth` 验完之前**不立项**。留一份反证义务：若日后立项，
先按 §50.7 的离线路子（`STRATA_TAP_*` 取 taps + `dflash2_ref.py` 算接受率）出本机
`tok/round ≥ 2.5` 的数，再动 Rust。

## §4 · 排队中的下一批测量

1. `eval/p4pair.sh`（三形 × 三次，`WIN=262144`，bands 1/2/4）：定 x3 与 ds0mw 的胜负。
2. **`bin-depth` 同框**：`P2P_ARMS` 扩到 x3 的新旧两版二进制，判 `--spec-max-rows` 是否可放开。
3. **C8 档**：`--spec-gate-cost-model` 的作用域本就是 ≥8 解码序列（`adaptive_settings.rs:11-19`，
   `src/spec/adaptive.rs:24-30` 的 `cost_model_gated` 以 `--spec-max-batch 8` 为界）。满窗 8 条超预算
   （`--resident-window-budget 1310720` ≈ 5×262144），所以用 `WIN=131072` 跑 bands `1,2,4,8`
   （`AGG_BANDS` 已支持）——这才是生产多智能体的真实形状。
4. 三门禁 + `eval/bigreq.py` 尺寸梯（第四判据：端到端不许挂死）过了才改 `lane.env`。

**回滚**：`lane.env` 的草案门只是一段字符串，改回 `--spec-depth-stop 65536` 重启即复原。

## §5 · 待批 bump：6 个上游提交 = 4 件深窗机制，零冲突

`git merge-tree --write-tree HEAD upstream/main` 只吐一个 tree OID（无冲突段）⇒ **合入零冲突**；
本地已备好审校分支 `bump-20261209`（未推、未部署）。这六条与 §1 同源同题，且多数**位等价**：

| 提交 | 机制 | 对我们那一档 | 口径 |
|---|---|---|---|
| `3532a086` #1251 | `qsa_scores_dec` 一个 verify 步只读一次 pool key（原每 token 一次），warp 归约加和树与 ggml 链**逐位相同** | 深窗 **decode**：作者实测 Flash-Next 150K 每 verify 步 1.37 → 0.91 ms，greedy 文本 byte-identical | 位等价 ⇒ 免重跑精度链，只需 det 复核 |
| `ff841918` #1257 | 同一 kernel 每 warp 保持更多 key 载入在飞，把深窗打分推到接近 DRAM 带宽 | 同上，且点名 "Qwen4-35B-A3B / Flash-Next at long context" | 位等价（同 kernel） |
| `31a521bb` #1244 | 宽 indexer 行（40K+ pool、最多 768 选择）的 **prompt** top-k 每行只读约一次（原四次） | **PP**：直接砍 q4a3b 的深窗 prefill 主机/带宽账 | 作者自述一次读，未见位变告警；仍按非 bitwise 走门 |
| `2f1c98c6` #1247 | 解码步的 listed-pool 表（cells/indices/bias）在 GPU 上由已上传的 block table 生成，不再每步在主机算并拷贝 | 深窗每步 **O(context) 主机工作** ——正是 §50.13 里 host-wait 那一族 | 位等价（同一张表的另一个生成处） |
| `f6a30f6a` #1238/#1268 | 精确 prompt 打分就地读 F16 pool key（sm_80+ 走 cp.async 双缓冲，**Volta/Turing 走普通路**），免掉每 key 一份 F32 拷贝 | V100 拿不到 TC 红利，但省掉 F32 拷贝那份；与生产已开的 `--qsa-scores-tc`（`src/cli/serve/switches.rs:886-892`，仅 prompt 步）同域 | 位等价 |
| `cb249b1e` #312 | Kimi-K3 构建修复 | 无 | — |

**为什么现在提它**：§1 把深窗草案门打开，代价正好落在 verify 步的**多行打分**上（§54 的 Volta
教训就是每加一行 +18/+40 µs）。#1251/#1257/#1247 把这条成本的本体砍下来，等于抬高门可开到的
并发带；而它们与 `--spec-max-rows` 是**互补**而非替代——一个减少每行成本，一个限制行数。

**纪律**：位等价的三条只需 det×3 + `eval/bigreq.py` 尺寸梯复核；#1244 一条按非 bitwise 走三门禁。
合入需要生产窗口（重编 ~12 min + 一次定档 boot），与 §4.1 的复测可以并成同一晚。
