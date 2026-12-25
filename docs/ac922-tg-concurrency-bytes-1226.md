# TG/PP 瓶颈定量归因（2026-12-26 夜，生产日志回归分析）

数据源：`legion-6-20261225-090105.log`（旧 boot，14h，1844 条 ≥100K 深窗请求）
与 `legion-6-20261226-000223.log`（shadowprod boot，含 C1）。

## 结论

1. **decode GB/token 随并发深度上涨**：按 5 分钟桶聚合（桶内 ≥3 条深窗窗口，
   180 桶），Pearson r(并发, GB/token) = **0.86**；conc<2.5 中位 13.7，
   conc>4 中位 **26.6**（×1.94）。机制：深窗（172K）多行步内每行独立的专家
   pick 与窗口扫描字节按行相加，聚合吞吐 = 步率 × 行数，而每行摊到的字节随
   行数近线性涨 —— 这就是聚合停在 ~68 的定量解释，roof 24-32% 不是没活干。
2. **昨日报告的 boot 间字节膨胀 ×2.3（9.73→22.40 GB/token）为负载伪影**：
   同 boot 内低载段即可复现 9.3-13.7；两 boot mtp_mib=52 相同、二进制差异
   仅 C1 旗标 ⇒ **#592 草稿宽度回归假设不成立**，撤销该立案。
   新 boot 9.3 残差归因：专家缓存冷（boot 时长短，residency 未爬到旧 boot
   水平）——属暖机暂态，与旧记录一致。
3. **prefill 饥饿账**：冷 60K `prefill_mem_roofline_pct` 3.97-3.98%，
   `prefill_model_gb_s` 35.5，`prefill_link_gb_s` 33.0-33.1 —— 拷贝主导，
   C1 piece-shadow 的目标区间。冷 60K wall（ON 臂，boot 内）：46.0/45.7 s。

## 把手优先级（更新）

- C1（已上生产 ON 位，等 OFF 配对墙钟）→ 直接压 prefill 饥饿段。
- 层 2 轮转窗（lend/micro_for）：并发字节账 ×1.94 的结构解，仍是聚合乘算
  唯一把手。
- 暖路 revive 税（tail-prefill 斜率 3.6 ms/tok 的 T1 票，见 flag-battery
  a1ec7abc 留档）不变。

夹具：/tmp/cb3.py（并发-GBtok 分桶+相关），可复用于后续 boot。
