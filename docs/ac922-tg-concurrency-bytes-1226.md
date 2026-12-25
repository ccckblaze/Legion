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

## decode 链路构成（shadowprod boot 快照差分，610 s 窗）

`/v1/stats` 两快照差分（16:57→17:07Z，负载 running=2）：

- decode link Δ550.5 GB，其中 **kv_host Δ380.3 GB = 69%**；prefill link Δ251.7 GB 中 kv_host 仅 4%。
- Δgenerated_tokens=20586 → 33.7 tok/s 聚合（轻载档），KV host 读 18.5 MB/token。
- 含义：**C 票（decode 侧 host-KV staging 预取）的字节上限 = decode link 的 69%**，其余 31% 为
  专家流/其它；窗内 1585 GB link 总量 ÷ 610 s = 2.6 GB/s，远低于单链路 35.7 GB/s 额定 ——
  再次确认深窗慢是**同步等待串行化**（每步 gather 的 link 往返），非带宽饱和。

## 挂账状态修正（同夜）

- **F1/F3 已在生产树**（`locked-4c-ctfix` 文档 57650c16 确认；fb8 已把 `--prefix-cache-states 16`
  带上生产 argv）——旧"B 票待上生产"记录过时，bin-ctfix 不再单独收割。
- **#648/#655 queued-copy（C 票上游依赖）已在生产树**（tip 附近 c2e19f95/d23e99b8），
  `--meta-co-init` 与 CO_INIT_VIEW_FACTOR 就位：窗间预取若加每步 views，缓冲已按倍数预留。
- **#592 撤销后剩余可动项**（本 boot）：F2 拍板（待主线程）、层 2 轮转窗、C 票、
  `--spec none` A/B 终判（tg170 §4.2，低优先，dev 裁决同夹具显示 spec 臂等价）。

## 把手优先级（更新）

- C1（已上生产 ON 位，等 OFF 配对墙钟）→ 直接压 prefill 饥饿段。
- 层 2 轮转窗（lend/micro_for）：并发字节账 ×1.94 的结构解，仍是聚合乘算
  唯一把手。
- 暖路 revive 税（tail-prefill 斜率 3.6 ms/tok 的 T1 票，见 flag-battery
  a1ec7abc 留档）不变。

## decode 链路构成拆解（同 boot 两快照 Δ，16:59-17:09Z，610 s）

`/v1/stats` 累计计数器差分（st1/st2，脚本内联）：

| 计数器 | Δ GB | 占比/速率 |
| --- | --- | --- |
| decode.link | 550.5 | — |
| decode.kv_host | 380.3 | **占 decode.link 69%** |
| prefill.link | 251.7 | 其中 kv_host 仅 11.0（4%） |
| generated_tokens | 20586 | 聚合 decode ≈ 33.7 tok/s（轻载段） |

推论：
1. **C 票（decode 侧 host-KV staging 预取）的收益上限坐实**——decode 链路
   字节大头（69%，18.5 MB/token）是 host-tier KV 读，非专家流（专家走
   residency 计数器，不在 link 账内）。prefill 链路 96% 是专家/权重搬运，
   KV host 只占 4% —— 印证 C1 打的是拷贝主导段、C 票打的是 decode 段，
   两票构成不重叠、可叠加。
2. 阶段 0 "深窗 host-wait 26% 构成拆解"就此以生产侧证据闭环，无需 lane 复刻。

注：本段轻载（2 活跃 slot），比率用于构成判读，不用于绝对速率外推。

## C1 终判（2026-12-26 凌晨，详见 ac922-kv-piece-shadow-c1.md）

日志侧 OFF 配对完成：OFF 历史六 boot 同尺寸段 solo 冷 prefill 中位
485-930 tok/s 封顶，ON 臂 62K=1415/1423、102K=1008（同 boot 内 102K 样本
高于 OFF 同尺寸带 604-852 全体）——旗标定档 ON，零 panic。ab-watch 切换式
配对废弃并清除。

- **上游依赖注**：queued-copy 修复（#648 拷贝等前片 / #655 半 host 步缓冲）
  已随 main 并入现生产基座（c2e19f95 / d23e99b8），shadow 支路的拷贝队列
  语义即含其中，无需另行 cherry-pick。

夹具：/tmp/cb3.py（并发-GBtok 分桶+相关），可复用于后续 boot。
