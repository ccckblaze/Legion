
## 生产并发采样（12-25 03:12-03:24 boot 14.4h，decode-time 口径）

- 单流解码速率（decode seconds 口径）：run=1 时 60-78 tok/s；run=2 时 86-94 tok/s
  （x1.2-1.4，非 x2）。tok/step 1.7-2.0（spec-k2 接受率印证，by_position pos1 接受 80.3%）。
- 墙钟口径差：240s 暖窗内 engine decode 仅推进 66s（占空比 27%）+ prefill 31s（13%）
  = 每请求 decode_tok_s 15.9-17.9 与程内速率 66+ 的缺口主体是**非解码间隙**
  （revive/尾 prefill/排队步），不是解码本身慢。
- 裁决补充：瓶颈③（聚合不乘算）与瓶颈②（暖路税）同源——都被"每轮 2.8-3.5s 尾 prefill
  + 间隙"支配。层2轮转窗与 R1 预热回填仍是主把手；本 boot 无冷风暴、无 LRU thrash 证据。
- conv-tier held 99.93% 持续贴顶（cap 512 GiB），revive_aborts/upload_fails=0，
  扩容授权挂账中，不动。

## 14h 生产复核（12-25，boot 1881838 / bin-bump-1225b，用户授权直接生产验证）

- **瓶颈①（字节 x2.3 膨胀）确认为暖机暂态**：14.5h 暖后 240s 差分窗
  decode device 字节 = 4.324 GB/token + draft 0.501 = 4.825 GB/token，回到 boot-A 的
  4.3-5.0 口径。#592 A/B 取消定案（无需复现）。
- **decode 程内单流 66-78 tok/s**（墙钟含 prefill 摊薄后 request decode_tok_s p50 15.9-17.9）；
  run=2 聚合 86-94（x1.2-1.4）——与并发分桶文档的乘法缺口一致，聚合上限受
  per-row 4.8 GB/token x host DRAM ~210-240 GB/s 封顶。
- **暖路尾 prefill 段税仍在**：recent warm-deep n=258 prefill_s p50=2.82 / p90=9.99，
  tail p50=470 tok（斜率 ~5.4-6 ms/tok，与 T1 文档 3.6ms/tok 同阶、boot 间方差大）；
  queue p50=40ms / p90=100ms 健康，last400 max 7.0s 无排队恶化。
- **conv-tier held=99.93%（511.56/512 GiB）持续贴顶**：revive_aborts/upload_fails/
  blobs_mismatch 全零，walks 814 无 thrash 证据；扩容决定留给用户（勿自行操作）。
- **冷 deep prefill p50=203.9s / p90=215.6s**，wall p50=447.7s——262K 满窗冷路径
  与既有 170-237s 口径一致，属计算受限段（非本票作用域）。
- 服务健康：14.5h 无 panic、stats 接口正常、请求持续完成。

下一步（dev GPU3/4 车道，空闲即动）：R1 预热回填先行（resume 判定后即发 host->VRAM
回填，不等首步）评估 + 上游 #598 resume-prefix 在 PP+host-tier 形态的适配核对。
