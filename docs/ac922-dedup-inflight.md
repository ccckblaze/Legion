# dedup-inflight 实现与 dev 冒烟记录（2026-12-25）

## 实现

- `src/server/dedup.rs`：`Registry`（key→Arc<Run> 表）+ `Run`（append-only
  事件缓冲 + per-subscriber 游标流 `DedupStream`）+ `pump`（leader 引擎流灌入
  共享 Run）+ `eligibility`（贪心、无 seed/logprobs/n>1/非文本内容 ⇒ FNV-64
  over `{req:?}` 规范文本）。
- 取消语义：每个活跃订阅者持 1 引用；仅当全部订阅者在完成前离开才 drop guard
  取消引擎请求；leader 单独离开不杀 joiner；完成后 detach，新请求走自己的
  prefill（吃 prefix cache，不吃旧回复）。
- 选型：不用 tokio broadcast（Lagged 会静默丢事件），用无锁丢失风险的游标缓冲，
  exactly-once。
- 接线：`config.dedup_inflight` / `--dedup-inflight`（默认 off）；routes/chat.rs
  在 flag 开且 eligibility 命中时走 Lead/Join 路由，非流式 collect 与流式 SSE
  同路。

## 验证

- `cargo check --lib --tests` 通过；`cargo test --lib server::dedup` 5/5：
  key 稳定性与门控、pump 扇出+detach、late-joiner 历史+尾读、leader 独差不取消、
  completed 后 drop 不追溯取消。
- **GPU3 dev 冒烟（qfn NVFP4 单卡，:8097，`--dedup-inflight`）**：
  - 130K 字符 ≈ 47102 token 冷 prompt，两请求间隔 3 s 发出。
  - A：http 200，wall 289.16 s，prefill 283.54 s（真冷跑）。
  - B：http 200，wall 286.49 s = A 剩余时间；`request done` 日志仅 1 条
    id=2（prompt_tokens=47102）⇒ 冷 prefill 只跑一次。
  - 输出逐字节一致（IDENTICAL，completion 24/24，timings 同源）。

## 已知限制（文档级）

- `/metrics` 暂未导出 dedup 计数（Registry::stats 已有 led/joined/cancelled），
  生产启用前值得补 3 行 gauge。
- joiner 记入 leader 的 fair-share 类与队列位（body 含 user 字段须逐字节同）。

## 状态

dev 全绿，待用户授权后上生产（单次授权纪律；生产有流量时不切换）。

## 快速对终验（同 build，短贪心 24 tok）

- A wall 10.7 s / B wall 8.7 s，内容逐字段一致，prefill_ms 完全相同（4821 ms，同一引擎跑）。
- 计数终态：led=2 / joined=2 / cancelled=1。取消语义：joiner 独走→不取消；leader 独走→不取消；
  全员离开→恰好取消 1 次。
- 提交：9cb2bd3a（build.rs ccache 注入同车）。
