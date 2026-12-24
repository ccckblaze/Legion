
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
