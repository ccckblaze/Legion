
## 结案补记（2026-12-22 bump-1222b）
上游 eelgaev/Legion 已独立实现 conv-tier 分段 LRU（31e51193/5395417d/343d40ba），
与本文五点设计逐条对应：probationary/protected 分段 + 75% 份额上限（2、3）、
sidecar 分区闸（4）、孤儿链 BFS 级联（5）、hits serde(default) 不 bump FORMAT（记账）。
已 merge 进 official-dash-build-1222 = 22550580，bin-official-dash2（sha a79bc267）
内嵌探针 states_first/protect_over/held_gib 命中、dev 冒烟绿。
我方二开 SLRU 臂（legion-src-slru / s104slru 三臂夹具）随上游版到货**停止推进**：
迁移票并入"回官方主线"路线，三臂 A/B 不再排队；上生产后的验证口径改为观察新日志行
`conv tier: trim evicted {dead} entries held_gib=... states_first=... protect_over=...`
与 blobs_stranded 计数字段。
