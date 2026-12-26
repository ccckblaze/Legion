# NemoChonk MTP on AC922 V100 host-tier — 实测结论 (2026-12-22)

夹具: bin-1222 (7db5407), NemoChonk-Nano-95B-A7B-Preview-MXFP4, 外置卡 GPU3/GPU4 各一,
ctx 32K, max-seqs 4, experts=cache (host-tier 流式, expert_host_mib≈45.7G)。
- mtp 臂 :8125 (GPU4): --spec mtp --spec-draft mtp-...MXFP4.gguf, k_max=4 (默认自适应)
- plain 臂:8127 (GPU3): 同参数无草案

## 容量税
refit 行: mtp_mib=70, slots 4800→4712 (-88 slot, -1.8% 常驻专家)。

## tg 对照 (request done decode_tok_s)
| 工况 | plain | mtp | Δ |
|---|---|---|---|
| warmup C=4 短行 (ct=16) | 28.4 | 26.2 | -8% |
| staggered C=4 (ct=19-28) | 10.4-11.0 | 6.0-8.8 | -20~-35% |
| burst C=4 T=128 (冷KV) | 20.78 | 8.83 | -57% |
| C=1 热 KV T=96 (rounds 2-3) | 23.5-33.4 | 21.1-30.9 | ≈0~-7% |

## 判读
1. C≥2 时 MTP 明确负收益: verify 步按行×草案 token 数乘算专家 host 读,
   流式专家工况下该乘算无法被接受率收益补偿 (Strata RTX 3090/5080 正收益的前提
   是专家基本驻 VRAM, 本机不成立)。
2. C=1 热态基本打平: 草案行唯一时 verify 乘数≈1+接受增益勉强盖过成本。
3. depth policy 自适应 (k=1..3 retime) 已在削减深草案, 仍不足以转正。

## 决定
AC922 生产/NVFP4 形态 **不开 NemoChonk MTP**。若日后走 Strata nc-volt2 路线把
NemoChonk 专家驻留率提到 >95% (纯 95B 单卡 32G 理论可行), 可重开 C=1 臂验证。
数据文件: /tmp/nemo-mtp.log, /tmp/nemo-plain.log (本 boot)。

## 追加 · --spec-draft-lm-head q4 试验（同 GPU4 boot，pid 382720）

草案打分改用 4-bit 副本头（Q4_K，131,072 行），每草案遍头读 ~640MB→~377MB：

| 并发 | plain warm | mtp(全额头) | mtp(q4头) | q4 vs plain |
|---|---|---|---|---|
| C=4 T=128 burst#2/3 | 25.31 | 14.62 | 19.22 / 23.65 | -24% / -6.5% |
| C=1 稳态 | 32-33 | 28-32 | 同右 | 无净增益 |

结论（本轮定案）：
1. MTP@NemoChonk V100 的负收益主因 = 草案遍全额输出头（131k×4096 fp16）+ 验证行
   挤占 decode 批形；q4 头把手把 C=4 损失从 -55% 收到 -6.5%，但 C=1 仍无净增益。
2. Strata VOLTA 条目 dcut=0.35 与 Legion --spec-p-min（默认 0.5，自适应下调）同语义；
   深度策略在本工况把 k 压到 1-3，与负收益自洽——**接受率红利 < 草案+验证成本**。
3. 生产建议：NemoChonk 档暂不启用 MTP（--spec none），等 grouped-f16 prefill
   与专家驻留（见 ac922-refs-nemochonk-map.md 第四节）落地后重评。
   qfn 生产档不受本结论影响（其 MTP 头小、走 --spec-draft-lm-head auto→q8_0，
   深窗 warm tg 34-42 为实测正收益）。
