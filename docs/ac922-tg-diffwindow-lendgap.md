# TG 差分窗归因 + lend/restore 间隙发现（12-25 boot 4bb622e8，13:35-13:55 CST）

## 口径修正（重要）

- request-done 行的 decode_model_gb/completion_tokens ≈ 22-24 GB/token 是
  **并发行摊薄伪影**：多流共步时该字段计的是引擎步全部行的字节，摊到单行头上。
- /v1/stats 180s+300s 差分窗（引擎累计字节/新增 token）才是真单价：
  **decode device = 4.16 GB/token**，draft 0.48，专家 streamed 0.011，
  link 0.027（2.2 GB/s）——字节面健康，瓶颈①（#592 嫌疑）彻底关闭。

## 300s 差分窗（6 流深窗并发，无冷风暴）

- wall 300s：decode 71.8s（23.9%）、prefill 90.2s（30.1%）、draft 157.1s
  （与 decode 重叠计）。**in-decode 聚合 = 176.8 tok/s**（与用户观察 ~170 一致），
  墙钟聚合仅 42.3。**低并发墙钟差的主体 = 非解码占空比，不是解码本身。**
- step_phases：device 157.6s / exec 90.4s——device 等待（含 draft+并发行）与
  exec（prefill 主导）平分秋色。
- tok/step=1.77，spec 接受 90.4%——MTP 净赚维持。
- conv hydrate 窗内 +404K tok / +6 GiB：冷复活持续在进行。

## 暖路税复核（本 boot 567 条暖深请求）

- tail p50=473 tok，prefill p50=3.30s / p90=12.57s，wall p50=51.8s，tg p50=10.9。
- 斜率 p50=**6.56 ms/tok**（T1 文档 12-24 boot 为 3.6 ms/tok）——本 boot 尾 prefill
  单价恶化 ~1.8×，与下面的间隙发现相关。

## 新发现：lend→restore 间隙（⑤/层2 的直接证据）

- `restore_cache` 仅在 `prefilling.is_empty()` 时触发（lm.rs:10504）。本 boot
  lend→restore 间隙 **p50=16s / p90=132s / max=449s（n=113）**。
- 含义：只要长 prompt 持续到达（agent 流量常态），expert cache 长期滞留 lent 态，
  解码行的专家全部走 host 读——暖行 tg 从 60+ 掉到 10 档的结构性原因之一，
  也解释尾 prefill 斜率为何随并发上升。
- 候选把手（层2/⑤票合并评估）：
  1. restore 提前：prefill 进入尾段（剩余 token < micro 预算）即归还专家，
     不等待完全空（需核对 lend 的 VRAM 是否被在飞 prefill 引用）。
  2. 长 prompt 期间保留部分驻留（resident-window 已有近似物，quantify 命中率差）。
  3. 用户⑤票：PP 期为 TG 预铺专家/KV staging——与 1 互补（1 是还、5 是提前铺）。
- R1（resume 即发 refill）核查结论：上游 `LEGION_DEBUG_TAILS_AT_ADMIT`（默认开）
  已让 admit 步即 take-in refill；`LEGION_DEBUG_REFILL_TAILS_EAGER` 控制 tails 等待。
  R1 主体已在上游，**不必自研**；余量在间隙问题（上文 1）。

## 数据源

- /data/work/legion/logs/legion-6-20261225-090105.log（boot 09:01 CST，4bb622e8）
- /tmp/diffwin.out（180s）、/tmp/diffwin3.out（300s，含 step_phases/conv 增量）
