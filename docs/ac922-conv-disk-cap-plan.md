# 把手1 执行方案：conv-tier 预算扩容（待单次授权，勿自行切换）

**依据**：docs/ac922-conv-tier-saturation-1231.md。boot 15:45–19:53Z 实测：
512 GiB 预算饱和（held 506-511.9、trim 41 次、每 3-9 min 一次）→ 10 次断链
（`reuses nothing`）→ 6 段冷 prefill 风暴，最重单段 9 min、单请求冷 prefill 至 320 s。
物理盘 `/data` 5.7 T 用 3.3 T、余 2.5 T——饱和纯属配置上限。

## 变更内容（最小差异）

- 现役：pid 2261620，argv `/tmp/argv-prod-1231b.nul`，`--conv-disk-gib 512`。
- 新 argv：仅在原位把 `512` 改为 `1536`（第一档），其余零差异 →
  `/tmp/argv-prod-0101a.nul`；env 复用 `/tmp/env-prod-1231b.nul`。
- 取值依据：chains_present≈439 K、held≈510 GiB ⇒ ~1.2 MiB/链；1536 GiB ≈ 3.2× 现量，
  预期 trim 频率降到接近零（agent 会话链寿命 > 一整夜）；tier 目录峰值 ~1.6 T，
  盘余仍有 ~1.4 T，安全。若一夜后仍见 trim，再上 2048（不建议直接 2048——留盘余给
  kdump/日志/临时导出）。

## 执行序（流量窗内，参考 prod-switch-log 12-31 流程）

1. 两次采样 reqs=0（间隔 ≥60 s）确认无流量。
2. SIGTERM 2261620，等待干净退出（上次 36 s）。
3. 同一 bin-1231 起新 argv；日志名带 `conv1536` 标记。
4. health + 冒烟（短 chat + 一条 ~150 K 回填链请求验证 reuse）。
5. 更新 /tmp/starve-sampler.py 的 URL 不变（端口仍 8090），重启采样器。

## 验证判据（切换后 2 h）

- `conv tier: trim` 频率：512 档为 41 次/4 h → 目标 <3 次/4 h。
- `reuses nothing`：10 次/4 h → 目标 0-2 次。
- 冷 prefill >60 s 次数与墙钟占比：956 s/63 min → 目标 <200 s/4 h。
- 回归警戒：hydrate upload 失败/alloc_fails（health 字段）应保持 0；
  host RAM available ≥50 G（hydrate 走 RAM 中转）。

## 回退

- 任一项恶化（尤其 alloc_fails>0 或盘 used>5.2 T）→ 回 argv-prod-1231b.nul 原样重启。

## 风险与未决

- 上游 #604 提示旧目录可能持有错误 state（"delete it once"）——本 boot 同 bin 同目录，
  无需清目录；若未来换 bin 首启，先清 `/data/cache/conv-tier-dev2`。
- 1536 档为配置性止血；引擎侧票（把手 2 prefill 分片让路，层 2 rider/ring 关联）
  仍独立立项，不阻塞本方案。
