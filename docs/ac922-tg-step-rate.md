
### 更正（03:40Z）：--prefill-peer-stage 已在生产 argv（12-31 会话加入）
- `tr '\0' '\n' < /tmp/argv-prod-1231b.nul` 复核：90 项，末三项含
  `--prefill-peer-stage`。上一节"生产未启用"表述作废。
- 新疑问：with-peer 的 26K 冷 prompt 基线（boot 2463063，03:34Z，
  3 decode 并发背景）wall=49.7 s、prefill=49.6 s / 5 steps、
  link 增量 965.9 GB（25922 tok → 37.3 MB/tok）、
  link 速率 19.5 GB/s——远低于 peer 双链 ~135 GB/s 入口理论，
  甚至低于单卡 50 GB/s 满标的 40%。
- 候选解释：(a) peer 帮助条件"one stage GPU runs a prompt alone"在
  --prefill-slots 2 + ring3 下少命中；(b) link 计数器与 peer DMA
  归账口径不同；(c) 步间还有未 overlap 的串行段。
- 裁决：A/B 切臂（A=with-peer 现值；B=移除该 flag 同夹具重测），
  等 reqs=0 空闲窗执行。
