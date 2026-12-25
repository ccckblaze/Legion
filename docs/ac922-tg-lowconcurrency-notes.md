# TG 低并发 wall 税：300s 差分窗归因（12-25 boot 4bb622e8，生产只读）

背景：用户观察多流聚合可达约 170 tok/s，故聚合并非首要问题，
低并发时单流 wall 偏高才是靶心。用 /v1/stats 300s 差分窗（生产
262144 满窗形态，窗口内 running=6，无冷风暴）裁决。

## 读数（05:36-05:41 UTC 窗）

- 墙钟 300s：dtok=12689，墙钟聚合 = 42.3 tok/s。
- decode 累计秒仅 71.8s = **占空比 23.9%**；prefill 累计秒 90.2s = **30.1%**；
  其余约 46% 为步间隙（revive/回填/状态上传/hydrate +6GiB）。
- **解码进行中的聚合 = 12689/71.8 = 176.8 tok/s**，与用户观察的约 170 一致：
  引擎解码本身不慢，慢在"不在解码"的时间。
- 每 token 解码字节（差分口径）：device 4.162 GB/tok、link 0.027、
  experts_streamed 0.011、kv_host 0.017；draft 0.476 GB/tok，tok/step=1.83。
  与上一 boot 14h 暖态判读（4.3 GB/tok）一致——**此前按 request-done 行
  decode_model_gb/completion_tokens 聚合出的 22-24 GB/tok 是并发行共享字节
  摊到单行头上的口径伪影，非字节回归**。#592 裁决进一步坐实。
- 专家 hit 0.9868；itl p50=102ms；ttft p50=5.5s / p95=104.9s（两条流
  ttft 134-161s = prefill 排队），waiting 队列 0。

## 结论与把手

1. 单流墙钟 tg（6-10）与程内速率的缺口主体 = **每轮暖尾 prefill（30% 墙钟）
   + 步间隙（约 46% 中的大头）**，即已立案的 T1/R1（预热回填先行、resume
   判定后即发 host-VRAM 回填）与层 2 轮转窗的作用域。
2. 聚合 176.8 说明并发乘算在解码段近似成立；限制聚合的是准入串行
   （ttft 排队）而非带宽（link 0.03 GB/tok）。
3. 用户新 5 票（PP-TG overlap：prefill 期为 decode 预铺专家/KV staging）
   与 R1 同根：把 prefill 的 30% 墙钟变成 decode 数据预铺的窗口，
   占空比即回升。dev GPU3 车道先行量化（LEGION_DEBUG_RAM_FILL_LAYERS
   口径下的 refill wait 序列）。

数据源：/tmp/diffwin3.out（同型脚本 diffwin.py/diffwin2.out 留档）。
