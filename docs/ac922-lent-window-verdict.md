# 生产 lent 窗定量裁决与 prefill-keep-cache 挂账（12-25）

## 现场数据（boot 4bb622e8，09:01 CST 起，14h+ 暖态）

180s 差分窗（4-5 深窗流并发）：
- decode device = **4.162 GB/token**（健康值）。此前 request-done 行的
  22-24 GB/token 是**行摊伪影**：decode_model_gb 记批内共享步的全批字节，
  摊到单行 completion_tokens 上被并发数放大。以 /v1/stats 差分为准。
- 墙钟 180s 内：decode_sec 49.7（27.6%）+ draft 与 prefill 余量；
  **解码进行中的聚合 = 150-177 tok/s**，墙钟聚合仅 41。
  印证用户观察（多流可到 ~170）：解码本身接近上限，损失在非解码占空。
- 600s 窗：decode 23.9% / prefill 30.1% / 其余 46% 为步间与间隙。

## lent 窗（专家缓存被长 prompt 借出）量化

114 个 lend→restore 周期，uptime 占比 ~35%（p50 16s / p90 132s / max 449s）。
按请求时间线与 lend 窗的重叠分桶（暖深窗 cached≥90%、tail≥50）：

- 重叠≥50%：n=55 **tg p50=4.8**（p10=2.2）
- 基本干净： n=513 **tg p50=11.2**（p10=7.4）
- **lent 窗内暖行 tg 掉 2.3×**。restore 后 refill 爬升（hit 0.6→0.94）
  再吃 15-20s，形成"冷风暴→全体暖行减速 2 分钟"级联。

## 根因：生产开着 `--prefill-keep-cache 0`（全量 lend）

上游 **#1430（f935c18d，12-24）"long prompts keep part of the expert
cache"** 已在本二进制内：缺省时 auto-keep 按 lend_need 保留每卡最热
~7-8 GiB 专家不被长 prompt 借走（boot 日志有 keep 计划行：
`long prompts keep the hottest cached experts kept_mib=6974-7910`），
但 argv 的 `--prefill-keep-cache 0` 把 lend_keep=[0] 置零 → 全量 lend。
该旗标来自早期 f13 时期的 carryover（72e64c64 已标注 "unverified
carryover"），在 #1430 合入后语义已变。

预期：去掉该旗标后 lent 窗内热专家仍在卡上，暖行 tg 4.8→接近 11 档，
restore 后回填爬升同步缩短。**bit 中性**（上游文档：The same outputs）。

## 行动

1. dev（GPU3+4，PP2 双卡）A/B：keep0 vs auto-keep，深窗冷+暖追问混合负载，
   量 tg 与 lend 窗重叠比。
2. 通过则申请生产切换（单次授权）；同时保留 `--prefill-keep-repack` 默认 40960。
3. 注意历史臂 906d6773 曾在**旧语义**下判 keep-cache 无益（当时 145 MB/token
   预填账不变），#1430 后需重测——本票即为重测。
