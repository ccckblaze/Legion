# 稳态占空比拆分（12-25，600s 差分窗，boot 4bb622e8）

5-6 流稳态窗（waiting 0）：prefill 20.4% / decode 30.1% / **draft 54.7%**，
三项和 >100%（PP 各 stage 独立计时重叠），**gap ~0**。

## 三个改写的结论

1. **没有 46% 空转间隙**：此前 600s 窗的"其余 46%"实为 MTP draft 段
   （phase 计时器有 prefill/decode/draft 三个独立累加器）。引擎一直在干活。
2. **"in-decode 聚合 170-180"是测量伪影**：口径 gt/decode_sec 漏掉了比
   verify 更贵的 draft 段。正确口径 gt/(decode+draft) = **64.2 tok/s**
   （墙钟 54.4，余量被 prefill 挤占）。用户观察的"多流可到 170"对应
   短窗 MTP 突发或同口径伪影，非可持续上限。
3. **MTP 在深窗 PP 形态的账**：acc rate 0.873、tok/step 2.048、
   mean_k=1；每 MTP 步 draft 段 ~20.6ms + verify 段 ~11.3ms = 31.9ms。
   朴素解码若每步 ~11-13ms 出 1 token（=77-90 tok/s 流率），MTP 净亏。
   **待 dev 双车道裁决：spec on vs spec off 深窗 tg**（配置级把手，零代码）。

## 对既有票的含义

- 层 2 轮转窗：仍必要（prefill 20.4% 窗内暖行 tg 掉 2.3x 的挤占税），
  但"聚合乘算上限"要按 64 而非 176 定预期。
- PP<->TG overlap：间隙~0，重叠收益空间比预估小；把手转为**削 draft 成本**
  （draft 20.6ms > verify 11.3ms 不正常，draft 图是否走了未优化路径值得查）。
- C 票窗间预取：decode 段 roofline 内搬率正常，优先级降。

## 追加 · 聚合不乘算的机制闭环（12-25 下午）

600s 窗 15938 个 spec step（26.6 步/s），每步 drafted==steps、mean_k=1
⇒ 每轮只推进**一个组**的一行。生产 argv --pipeline-groups 6 --pipeline-min-group 1：
5 条解码行分成 5 个单行组轮转，pipe_round 每轮一组（pipe.rs 模块注释：
"每轮 pipe_round 轮转推进一组：采样、提交、起草"）。

算术自洽：轮频 26.6/s × 每轮 2.048 tok = **54.5 = 实测墙钟聚合 54.4**；
每流 = 轮频/组数 × 2.048 ≈ 10.9 tok/s。即聚合 ≈ 单流满速 × (1/G)，
G=组数——**轮转是时分复用，不是空分复用**。

- 与历史账一致：groups 4/1 配置臂"全部不破形态"（Wave05-08 判负）——
  共步（一行一 forward 改成 n 行一 forward）在 PP6 末级 2x 权重形态下
  步时按行乘算，省不下 per-row 的专家读。
- can 门 = prefilling.is_empty()：只要带 prompt 的步在飞就退回普通 step（多行共步
  continuous batching）——所以"有 prefill 时反而共步"，本轮 20% prefill 占空
  提供的共步窗远小于 1/(1+9) 。
- 结论修正：真正的乘算把手是**轮内多行共步 + 轮频不降**（exec 层，非配置层）。
  配置层唯一剩余的是让 lend 期也能共步。层 2 票按此重述。
