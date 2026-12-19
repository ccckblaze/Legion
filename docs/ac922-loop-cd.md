# LoopCD 的两条血统、实现状态与本机的价格（2026-12-12）

**起因**：外部提示"还有一个机制叫 LoopCD，看是否已有实现、能否再提升性能"，并给了
`arXiv:2609.24196`。本文只做三件事：分清同名却不同的两个机制；核实在谁手里已经实现；
用本机的字节/步时台账给它定价，并回答"能否据此把 loop 切进生产"。

## 0. 结论

1. **Legion 没有 LoopCD**：加载器**显式拒绝**它（`src/hf/loopq4.rs:150-156`，`loop_cd_omega != 0` 直接报错），
   采样层也没有对比项（`src/engine/sampling.rs` 只有 penalty / temperature / top-k / top-p / min-p）。
2. **它是质量机制，不是吞吐机制**。两篇原文自己给的都是"质量换极小的吞吐"：
   `2609.24196` 报 **0.98× tok/s**（相对 greedy）；`2610.02185` 的标题就是 "(Almost) Free"。
   真正的**速度**把手是同篇论文里的另一个东西——**early exit / 降低循环深度**（Huginn 上 1.98× tok/s），
   而那条在 qfn 的 `--loop-depth 2` 形状上**没有可减的深度**（T=1 就是非 loop，没有第二遍可对比）。
3. **本机价格与论文不同**：我们的 loop 是**中段循环**（48 层里第 16-31 层跑两遍），读出后面还挂着
   **16 层 coda + 248 320 词表的 head + 26.8 GiB 三元组 PLE**。论文用整模型循环的小模型（Huginn-0125、
   Ouro-1.4B/2.6B），它们的"多一遍读出"≈ 多一次 head 矩阵乘；我们多一遍读出 = **每 token 多约 0.7 GiB 权重流**。
   ⇒ **LoopCD-Logits 在本机约 −8~13% tg，不迁就论文的 0.98×**；只有 **LoopCD-Hidden**（隐空间外推，
   逐元素、零 GEMM）在本机也是"几乎免费"的，代价 ≈ 一次 kernel launch。
4. **生产门：不满足，loop 不切**。今日同夹具配对（§5）：loop 最优臂相对非 loop **C1 −52.8% / C2 −41.0%**，
   且 loop 档在真满窗上仍有决策级 EOS 回归（§59.16 未修）。"损失 30% 左右即可切换"的前提没有成立。

## 1. 同名两机制（务必分清）

| | `arXiv:2609.24196`（POSTECH，EMNLP 2026 Main） | `arXiv:2610.02185`（Apple，"Decoding Looped Transformers Better for (Almost) Free"） |
|---|---|---|
| 对比空间 | 只在 **logit** 空间 | 两个模式：**LoopCD-Logits**（多一次输出投影）／**LoopCD-Hidden**（隐状态外推，零输出开销） |
| 公式 | `s(v)=log p^(ℓe)(v) − λ·log p^(ℓa)(v)`，再叠自适应可行性下限 `log p_e(v) ≥ max log p_e + log α` | Hidden 模式：`h = h_final + ω·(h_final − h_ref)`，再按 `rms(h_final)` 归回（sushi 的 `per_stream` 逐流 RMS） |
| 目标 | 修 loop 不稳定造成的"难 token"（margin 非单调） | 同一目标，外加**用更浅的循环换同样的质量** |
| 报告的吞吐 | GSM8K/HumanEval 全线 +1.2~+6.1 pp，**0.98× tok/s** | Logits 与 Hidden 都算"几乎免费"；宣称折半循环深度仍追平全深度基线，前向 FLOPs −22.5~48.2% |
| 超参 | `ℓa` 取深度的 15~30%（Huginn {6,8,10}、Ouro {0,1}）、`λ∈{0.1,0.2,0.3}`、`α=0.1` | `ω`、参考遍（`first` / `prev`） |

官方代码：`byeonghoyu/LoopCD`（Huginn/Ouro 的 HF patch：`logits_a = lm_head(h_amateur)` 与
`logits_e = lm_head(h_expert)` ⇒ **每 token 多两遍 lm_head**，无额外主干计算）；
Apple 那条另有社区复现 `tchayintr/apple-loopcd-off-the-shelf`、`zhiyuansu0326/zjsu-loopcd`。

## 2. 实现状态盘点

| 仓 | 有什么 | 锚点 |
|---|---|---|
| `refs/sushi` | **LoopCD-Hidden 全套**（MLX/Zig）：CLI `--loopcd-omega <0..4>` / `--loopcd-ref first|prev`、参考实现、kernel、与 host f64 的逐位对拍测试 | `src/loop_spec.zig:151`（`CdRef`）、`:414`（`cdRefPass`）、`:429`（`cdReference`）、`src/dsv41/dsv41_loop_wire_test.zig:385`、`docs/flags.md:108-109` |
| `refs/loopedqwen-next` | 同族的 Python/MLX 参考实现，作用点在**进 coda 之前**（`L32` 前），两种 RMS 模式 | `src/looped_qwen_next/mlx_sidecar.py:220-234`（`apply_loop_cd`）、`loop_math.py:66`（`loop_cd_omega` 默认 0.15） |
| `refs/Strata@qwen4-titus-loop` | **拒绝**该机制：Titus bundle 的 `loop_cd_omega` 必须为 0 | loop-ops §59.31.4 |
| **Legion（本仓）** | **未实现**，且加载即报错 | `src/hf/loopq4.rs:25`（"Not carried over … LoopCD"）、`:150-156`（拒绝）、`src/model/qwen4/loopq4.rs:43`（只读 `delta_rms_match`）；采样侧 `src/engine/sampling.rs` 无对比项 |
| Legion 的 loop 本体 | 已在（两遍中段循环 + 跨遍 mixer/entry，MTP 草稿共存） | boot 行 `looped core: layers 48 -> 64 slots (2 x [16, 32) passes 2), mixers [16..31]`；`src/model/qwen4.rs:1690-1740` |

⇒ **"是否已有实现"的答案：参考仓里有（隐状态版，且带对拍），本引擎没有。**

## 3. 本机价格（字节与步时台账，2026-12-12）

同一台 6 卡机、同一夹具（`eval/6cap.sh`，prompt+gen=262144）、`decode step timing` 行的中位数：

| 形状 | boot | `step_ms` | `decode_model_gb`/步 | `dense_gb` | 专家字节 | `model_gb_s` | `mem_roofline_pct` |
|---|---|---:|---:|---:|---:|---:|---:|
| 非 loop | `legion-6-20261212-172351` | 34.8 | 5.639 | 5.305 | 0.0522 | 162.1 | 18.1 % |
| loop t2（debug 相位账 boot） | `legion-6-20261212-171326` | 94.8 | 8.833 | 7.080 | 0.0313 + 0.0209 | 93.2 | 10.4 % |

读法（三条都是硬事实）：

1. **稠密字节严格等于层数算术**：7.080/5.305 = **1.334 = 64/48**。第二遍的 backbone 权重不重复装载
   （`loop share: an extra pass's backbone is not loaded twice, tensors=452 gib=22.51`），但**每 token 仍要再读一遍**。
2. **专家字节几乎不变**（0.0522 GB/步 两形状同值）⇒ loop 税**不在**专家驻留/带宽上，
   与 §59.34 的 `cap0` 判负、§59.31.3 把手 #1/#2 判负一致。
3. 时间比 2.72×、字节比 1.567× ⇒ **每字节设备效率掉了 1.74×**：这就是 §59.35 钉住的
   "窗形状退化"（Volta 多行打分教训的同型），也是 loop 税里唯一可修的部分。

**读出的体积**（`weights per stage`，同 boot）：非 loop `[0.77, 0.71, 0.71, 0.71, 0.71, 1.44]`、
loop `[0.59, 0.44, 0.44, 0.53, 0.44, 0.44, 0.09, 0.06, 0.06, 0.55, 0.45, 1.17]`——末段比同规模的中间段
多出 **≈0.7 GiB**，即 norm + head（248 320 × 2560）+ PLE 三件套。于是：

| 形态 | 每 token 多付 | 本机 tg 估计 | 备注 |
|---|---|---:|---|
| LoopCD-**Logits**（2609.24196 / Apple 的 Logits 模式） | 第二遍读出 ≈ 0.7 GiB 权重流 + 一次 softmax/blend | **−8 %（loop 臂）～ −13 %（非 loop 臂）** | 论文的 0.98× 是"head 相对整模型很小"的整模型循环体，价格不可照搬 |
| LoopCD-**Hidden**（Apple 的 Hidden 模式，sushi 已实现） | `[hc×hidden, n] = [10240, n]` f32 的逐元素读写 = 40 KiB/token + 1 次 launch | **−0.3 ~ −1 %** | 与论文/参考仓口径一致：零 GEMM |
| early exit（2609.24196 §5.2，1.98×） | 少跑若干遍中段循环 | qfn **0**（T=2 之下没有可退的一遍：T=1 就是非 loop） | 需要逐 token 深度决策 + 两套图形状，属调度与 graph 层的周级件 |

**深度替代（`2610.02185` 的另一半卖点："折半循环仍追平全深度基线"）在本机的换算**：
我们唯一跑过 T=3 的档是 q4a3b（`docs/ac922-q4-loop-ops` §53 行 4：loop t3 tg 21.60 vs 非 loop 64.08，
税 −66.3 %）。槽数算术是 非 loop 40 → t2 56 → t3 72，按实测的**每遍设备效率损失 1.65×**（同一账本）折算：

- t3 → t2 ⇒ tg `21.60 × 72/56 ≈ 27.8`，对非 loop 仍是 **−56.7 %**；
- 若 t2 再叠 Hidden 版（≈ 免费），也只是守住 t3 的质量，**税的下界不变**。

⇒ 深度替代在 q4a3b 上值 **+29 % tg**，量级真实，但它打不动主导项（每遍 1.65× 的形状损失），
**因此 LoopCD 全族都不能把 loop 税带到 −30 % 门附近**。可用的浅档包在位：
`/data/models/LLM/Looped-Qwen4-35B-A3B/sushi/default_t2`（`num_passes 2`，`--loop-depth 2` 可直接指，
见 `docs/ac922-q4-loop-adapter.md:42/50`）。

## 4. 它能提升的是什么（以及不能提升的是什么）

- **不能**：tg、聚合、PP。三个税源——层数算术（1.334×，语义决定）、窗形状效率（1.74×，工程）、
  深窗 EOS 回归（采样侧）——LoopCD 一个都不碰；Logits 模式还会再加一遍读出。
- **能**：同深度下的**质量**，以及"用更浅深度换同质量"。参考仓的账：Titus 记分卡 stock 75.4 →
  T=2 76.5 → T=3 81.1（macro，681 题），且生成 token −32~67%；sushi 侧 T=2 开 Hidden **macro +1.99 pp**
  （LiveCodeBench v6 +6.67 pp、Agentic 95→100%）、任务级 wall −20.5%。
- **两个已知的坑**（都来自参考仓自己的账，必须一起接受）：
  1. **深度 3 上外推会翻车**：`loop_cd_ref = "prev"` 在 T=3 把 55.77% 打到 40.38%，改 `"first"` 才复原
     （`refs/loopedqwen-next/docs/PROGRESS_2026-11-30.md`），且 T=3 上 **ω=0 比 ω=0.15 高 3.85 pp**。
     ⇒ 收益只在**浅深度**成立；一旦我们为了速度压深度，它才配得上；
  2. **改采样分布 = 非 bitwise**：贪心输出会变，三门禁（det×3 / divprobe / quant_quality）+ NIAH 全链必走，
     1K-token 段不得为它背书（既有纪律）。
- **对我们真正可能的用处**：§59.16 的深窗空回复是**决策级**的（同 boot 下 `ignore_eos` 即 ctok=512、needle 命中；
  尾部 +58 token 位移就能翻），即"离悬崖只差一点决策量"。对比式打分正是作用在难 token 的 margin 上，
  因此它是**已登记把手之外，唯一有源码先例的 EOS 悬崖候选解**。这是假设，不是结论，需要一臂判别。

## 5. 生产门：今日配对账（判据 = 损失 ~30% 即可切 loop）

同一台 6 卡、同一 `f6/prod.argv.raw` 剥出的生产形（`eval/prodbase.py`）、同一夹具（`6cap.sh {1,2,4} 512`）：

| 臂 | 形 | C1 tg | C2 聚合 | C4 聚合 |
|---|---|---:|---:|---:|
| s103 **NN** | 非 loop（现生产形，自适应深窗 k） | **46.6** | **47.8** | **78.0** |
| s103 **NK1** | 非 loop + `--spec-k 1` | 50.3 | 47.1 | 74.1 |
| s101 **K1** | loop t2 + MTP + `--spec-k 1` | 21.99 | 28.2 | ~42（s98×1.15 外推） |

**loop 税 = C1 −52.8 %、C2 −41.0 %、C4 ≈ −46 %**（对 NN 控制臂）。

即使把 §3 的每字节效率损失全部修掉（1.74×→1.0×），T=2 的形状也只剩
`46.6 / (1.334 × 1.0) ≈ 35 tok/s`，即**税的下界约 −25~−34 %**（再算上 loop 侧接受率略低的现实）。
⇒ "−30% 左右"处在**修完全部工程税之后才可能触及的地板**，不是现在的位置。

顺带一条配置判决：**`--spec-k 1` 在非 loop 生产形上不成立**——C1 +7.9 % 但 C2 −1.5 %、C4 −5.0 %
（我们做的是并发账，不是单流账）⇒ 生产维持默认深窗自适应 k；该旗标只在 loop 档定带（§59.35 ②）。

## 6. 判决与排期

| 条目 | 判定 | 理由 | 动作 |
|---|---|---|---|
| 切 loop 进生产 | **否（本轮第三次判负）** | 税 −41~53 %，门在 −30 %；且深窗 EOS 悬崖未修 | 维持 8090 非 loop NVFP4 定档形 |
| LoopCD-**Logits** | **不做** | 本机 −8~13 % tg 换质量，且要重跑全链质量门；性价比低于 Hidden | 结案 |
| LoopCD-**Hidden** | **可做，但不排在速度线** | 逐元素、零 GEMM，`[hc×hidden, n]` 的张量在 entry/mixer 处**已在飞**（`src/model/qwen4/loopq4.rs:348`/`:388` 的 `s_prev`/`m_src` 即前一 pass 的出口） | 排期条件 = loop 进生产被质量证据重开；届时按 §7 落地 |
| early exit / 自适应深度 | **唯一能真正压 loop 税的 LoopCD 同族件**，但 qfn t2 无肉 | T=2 之下没有可省的循环 | 若为 q4a3b t3 立项再评估；先决条件是多形状 graph 缓存 |
| 深窗 EOS 悬崖 | 仍是 loop 线的**第一障碍** | §59.16 证据链完整，未修 | 先修它；Hidden 模式可作为它的候选解之一并入同一臂 |

## 7. 若要落地 LoopCD-Hidden：最小改动面（预估 1 天，含对拍）

1. **加载侧解禁**：`src/hf/loopq4.rs:150-156` 的拒绝改为"读 manifest 默认值，但运行时用旗标覆盖"；
   bundle 无新权重（ω 是推理期超参，非训练参数）——这点与 Strata 拒绝的理由（bundle 里没有该件）不冲突。
2. **图侧一件**：在最后一个 core pass 的出口、进入 coda 之前，插
   `h' = rms_match(h + ω·(h − h_ref), h)`。全部原语现成：`Q4Loop::rms`/`rms_match`/`cut`/`flat`
   （`src/model/qwen4/loopq4.rs:330-345`），`h_ref` 即该 pass 的 `s_prev` 源（`prev_head`，`:271`）。
   形状 `[hidden × hc, n]` F32，与 mixer 同域，**不动 KV、不动注意力、不动数值通路其它部分**。
3. **旗标**：`--loopcd-omega <0..4>`、`--loopcd-ref first|prev`，默认 `0` = 现网逐位不变。
4. **验收**：先与 `refs/loopedqwen-next/src/looped_qwen_next/mlx_sidecar.py:220` 的 `apply_loop_cd`
   做 **f64 逐位对拍**（sushi 的做法是 host f64 参考 + kernel parity，见 `dsv41_loop_wire_test.zig:385`）；
   再三门禁 + NIAH + `AC922-bench-catalog.md` 的卷子（ω 扫 {0, 0.1, 0.15, 0.2}，`ref=first`，
   我们的形状只有两遍，`ref=prev` 与 `ref=first` 等价）。
5. **不要顺带做**：论文的另一半（自适应深度 / early exit）——它在 T=2 上无收益，在引擎侧要两套图形状，属周级。

## 8. 口径提醒

- 本文所有 tg 数取自 6 卡 `f6/s103*`、`f6/s101`、`f6/s99` 的配对 boot；单流数字**不得**当并发背书（既有纪律）。
- `2609.24196` 的 0.98× 与 1.98× 是**整模型循环小模型**上的相对吞吐，换到中段循环 + 大词表读出需要重算，
  本文 §3 已按本机字节重算。
- 引用自 sushi / Titus 的质量增益是**他们卷子**上的数，不构成 qfn 的质量证据；qfn 要用它，必须过我们自己的卷子。

