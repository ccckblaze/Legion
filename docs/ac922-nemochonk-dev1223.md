# NemoChonk Nano dev 验证 @ bin-1223（2026-12-22，GPU3/GPU4）

## 结论

- nano（NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf，直载内核路线）在 bin-1223 上功能、确定性、质量三项全过；dev 验证闭环。
- `--dense-mmq-few --expert-mmq-few` 在 V100 为 no-op：8137 臂与 8135 基线 det3 六探针×三轮哈希完全一致（`f1de64ea 2abaca49 a0b5322a 2c624232 ef91b3fc 29e25af9`），与上游自述 "no effect on a V100" 相符，不启用、无 sm_70 泄漏。
- 生产 8090 已升 bin-1223（git 4ba7ee0），回滚指针 `lane.env.bak-1223switch`。

## bump 核查（上游 main = bin-1223 基线）

- origin/main 仍 `c3973fe`，相对 bin-1223 取版零新提交。
- 未合并 PR 48 个细查：#1405（sm70.cu WMMA m16n8k8 tile，即 Volta 原生 fp16-MMA 翻案路径的上游先例，跟进价值保留）、#1240/#1245/#1394/#1359 实质内容均已在树祖先链内，无需追加动作。

## nano@bin-1223 · GPU3 :8135（臂基线）

| 项目 | 值 | 备注 |
| --- | --- | --- |
| 加载 | 16.4 s | |
| ctx | 32768，F16 KV | |
| expert slots | 4982 | bin-1222 为 5059（−1.5%，refit 口径差） |
| VRAM | 31264/32494 MiB | |
| det3 | 三轮全自洽 | 六探针哈希同上 |
| C=1 wall | 4.8–6.8 s | 短请求 |
| C=4 wall | 10.2–11.0 s | tg med 21.2 / max 31.2，与 bin-1222 基线 C4=25.31 同量级 |
| 冷 prefill | 988 tok→4.48 s；3915→10.97 s；15563→40.08 s | 3915 档已接近 grouped-f16 原型 ≤11 s 目标 |
| 缓存命中 | 1.88 s（近全命中） | |
| decode 阶段 | hit_rate 0.83、decode_host_share 0.178 | 专家缓存 warm 后水位 |

## 质量探针（NIAH + 行为）

- NIAH-3（20K token 三深度 0.25/0.5/0.75，needle crimson-1000 / cobalt-1077 / amber-1154）：3/3 全中。
- 算术 27×43→1161、81−49→32 通过；格式 LOCUS-9 通过。
- 首轮空响应已归因作废：nano 输出走 `reasoning_content` 吃满 `max_tokens=160` 预算致 `content` 空，非模型故障；`max_tokens=512` 重跑全绿。评测夹具对 nano 一律 mt≥512。

## 裁定与挂账

- 裁定：nano 以 MXFP4 直载 + 不开 mmq-few 双旗标为 dev 标准形态；生产暂不切模型。
- 挂账不变：grouped-f16 prefill 原型（周级）、MXFP4 直载内核专项、bench-catalog 测评、q4a3b MTP 接线。

## 现场回收

- 8135（pid 402396）、8137（pid 403967）验证后精确 kill，GPU3/4 回落至 8092 基线占用。
