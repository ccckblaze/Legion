# 生产 lent 窗定量裁决（12-25，更正版）

## 现场数据（boot 4bb622e8，09:01 CST 起，暖态）

180s 差分窗（4-5 深窗流并发）：
- decode device = **4.162 GB/token**（健康值）。此前 request-done 行的
  22-24 GB/token 是**行摊伪影**：decode_model_gb 记批内共享步的全批字节，
  摊到单行 completion_tokens 上被并发数放大。以 /v1/stats 差分为准。
- 墙钟 180s 内：decode_sec 49.7（27.6%）+ draft 与 prefill 余量；
  **解码进行中的聚合 = 150-177 tok/s**，墙钟聚合仅 41。
  印证用户观察（多流可到 ~170）：解码搬率本身接近上限，
  损失在**占空比**——墙钟上解码窗只占 ~24%。
- 600s 窗：decode 23.9% / prefill 30.1% / 其余 46% 为步间与间隙。

## lent 窗（长 prompt 借出专家缓存窗口）量化

114 个 lend→restore 周期，uptime 占比 ~35%（p50 16s / p90 132s / max 449s）。
按请求时间线与 lend 窗的重叠分桶（暖深窗 cached>=90%、tail>=50）：

- 重叠>=50%：n=55 **tg p50=4.8**（p10=2.2）
- 基本干净： n=513 **tg p50=11.2**（p10=7.4）
- **lent 窗内暖行 tg 掉 2.3x**。restore 后 refill 爬升（hit 0.6->0.94）
  再吃 15-20s，形成"冷风暴->全体暖行减速 2 分钟"级联。

## 根因（更正：不是 keep 旗标）

初版误称"生产开着 --prefill-keep-cache 0 禁用 #1430"。核实：
生产 pid 2668915 的 argv **无** prefill-keep 旗标，boot 日志有
`long prompts keep the hottest cached experts kept_mib=6676-7910`，
即 **#1430 auto-keep 在生产本已生效**。

含义反转：暖行在 lend 窗内**热专家仍在卡上**仍掉 2.3x，说明惩罚主体是
**长 prompt 步与解码共享算力/带宽/步槽**（prefill 占 30% 墙钟、间隙 46%），
即层 2 轮转窗未修复的原症状——聚合不乘算、解码窗被 prefill 步挤占。
keep 旗标不是把手。

dev A/B（GPU3+4 PP2 keep0 vs auto）**判废**：两臂 auto-keep 均算出
kept_mib=0（双卡形态无余量可 keep），A/B 在该形态无区分度，
不能推广到 6 卡生产形态（kept ~7.7 GiB/卡）。车道已收摊释放。

## 行动

1. 层 2 轮转窗（lend/micro_for 预算前提）：让 prefill 步与解码步按窗
   轮转而非互斥抢占，直接抬占空比 24% -> 目标 40%+。这是聚合乘算与
   暖行 lent 窗税的同一把手。
2. PP<->TG 双向 overlap：prefill 期为下一条解码预置（KV staging、
   专家回填），解码期为后续 prefill 预置页（与 C 票窗间预取同族）。
   收益体现在非解码 46% 间隙的压缩。
3. 冷风暴整形（--prefill-slots A/B）为调度层的次级阀门，不动质量。
