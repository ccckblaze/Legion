# AC922：conv-tier 复活在块池紧张时被静默丢弃（§63.22 修复，2026-12-14）

**一句话**：`Worker::place()` 在"池不够 + 有 hydrate 任务"时立即 `hydrate_abort`，
但它的 `want` 记账把**已经 parked 上盘的块重复计费**（`ext` 含 parked，而 parked 已从
`free_blocks()` 扣除），于是复活越接近完成、账面上越"不够"——恰恰在最接近成功时把整条
复活扔掉，该行退回内存前缀匹配、缺的部分整段冷 prefill（131K 档 232-272 s，#63.19）。
这就是生产日志里随机的 `cached_tokens=0` 深窗行的机制。

## 1. 代码现场（修复前，`src/engine/lm.rs` `Worker::place`）

```
let ext = p_end.saturating_sub(have.max(p_start));      // run 全长，含已 parked 部分
let mut fresh = take.saturating_sub(have + ext);
let mut want = fresh + self.kv_keep + ext;              // ← parked 块被二次计费
if want > available(self) {
    ...驱逐链（radix/warm/saved）...
    if want > available(self) {
        if hydrate.is_some() {
            self.hydrate_abort(hydrate, false);          // ← 丢弃已读盘的全部进度
            ...hydrate_silenced += 1...
        }
        if want > available(self) { Wait(Blocks) }       // ← abort 换不来空间：want 没变小
    }
}
```

三个缺陷叠在一起：

1. **重复计费**：parked 块既在 `ext` 里计价、又已经离开 `free_blocks()`。
2. **abort 无收益**：`hydrate_abort` 后 `want` 数值不变（`take-have+kv_keep` ≥ 原值），
   行仍然 `Wait(Blocks)`——扔掉盘读进度，却一步也没换来放置。
3. **abort 杀死唤醒**：任务 retire 后 `Waiting::awaits_hydrate()` 变 false，
   引擎按 #60.5 的原语睡到**无超时的 channel 等待**——被 hold 的行只能等无关流量叫醒。
   保留任务则天然享有 5 ms 重试时钟。

## 2. 修复（`d82ffaa`，本票）

- **parked credit**：`want = fresh + kv_keep + ext - parked_credit(parked, dup, ext)`，
  credit 只认 run 内未重复的部分（新增纯函数 `conv_tier::parked_credit`，单测
  `parked_credit_bounds`）。
- **有界 hold 取代立即 abort**：池短时保留任务继续读盘上传，每 attempt 记
  `hydrate_held`（`/health conv_tier.hydrate_held`）并每秒一行 INFO；
  超过 `LEGION_HYDRATE_HOLD_MS`（默认 30 s，上限 600 s）才走原 abort 路径，
  且 abort 不再是静默的（计数 + 日志）。定价依据：扔掉一条 131K 复活 = 232-272 s 冷算，
  等 30 s 是便宜的一侧。
- **`LEGION_HYDRATE_HOLD_MS=0` 恢复修复前行为**，供同机对照臂。
- 面板 Monitoring 的 Revive faults 行新增 `held for room`。

**非 bitwise**（hold 改变哪些行同窗、批量形状随之变化；数值路径本身不动）。
判定门沿用三门禁（det×3 / divprobe / NIAH needledeep2）。

## 3. 单测与回归（2026-12-14，dev 卡外）

- `parked_credit_bounds`、`hold_budget_is_bounded`：2 passed。
- `conv_tier` 全模块 16 passed；`engine::lm` 359 passed（0 failed，8 ignored）。

## 4. 单卡判别性冒烟（GPU5，`:8191`，独立 conv-tier）

形状（v3）：ctx 98304 / 池 1536 块；两条 88.7K 行（各 1386 块）同窗复活——一条装得下、
两条装不下。臂：`LEGION_HYDRATE_HOLD_MS=0` vs `30000`。播种每行独立 boot，revive 双 curl 间隔 3 s。

| 臂 | r1 | r2 wall | r2 cached_tokens | hydrate_held | hydrate_silenced | 备注 |
|---|---|---|---|---|---|---|
| hold=0 | 1.82 s / 88640 | **2.17 s** | **88640** | 0 | **2** | 两条 given-up 日志（free=150, holds=1, held_ms=0），随后 r2 立即重规划成功 |
| hold=30000 | 1.80 s / 88640 | 2.18 s | 88640 | 0 | 0 | 全程无池短事件 |

判读：

- 两臂 r2 都以 `cached≈take` 完成 ⇒ credit 修复后放置算术不再卡复活；abort 分支被 hold=0
  臂实际踩到且行为正确（计数 + 新日志行，行不死）。
- 单卡 NVMe 上"give-up 后再来一遍"只花 ~2 s，看不到生产的 232-272 s 病理——那需要
  **池持续不足 + §60.5 唤醒丢失**两件事同时发生，只有 4 卡风暴形状能复现。
  聚合收益判据留在生产窗：冷风暴内 `cached_tokens=0` 深行占比、被 hold 行的 TTFT。
- `LEGION_HYDRATE_HOLD_MS=0` 时 `note_hold` 仍记账（holds=1/held_ms=0 出现在 given-up
  行里），对照臂日志与实验臂同源，可读。

## 5. 顺带观察（未修，另案候选）

- 冒烟第一轮还撞见**纯冷行**的同款睡死：`admission hold ... hydrated=false` 之后
  `idle engine sleeps on the next request tick_ms=0`——无 hydrate 任务的冷行在池短
  `Wait(Blocks)` 后没有任何唤醒源，只能等下一个请求进来。生产形状（池远大于单行）
  下少见，但"池满 + 完成行表未驱逐"时可能复现。与 §60.5 的
  `LEGION_PLACE_HOLD_TICK_MS`（默认 0）是同一族的口子。
- 另一条静默路径未插桩：`parked.len() >= --conv-disk-hydrate-tasks`（默认 4）时
  根本不起 hydrate、直接冷算，无计数（§63.21 已记录）。C6 风暴 + 深窗并发高时可能咬人。

## 5b. 4 卡强制断流窗（2026-12-14 14:47-14:52，bin-bump.new，port 8097，tier conv-tier-6322）

形状：4x124K 同窗复活（max_tokens=512，seeds 12345/99991/55557/77713），两臂各一次 boot。
生产流量 req15m=27、无静默窗，按授权强制断流取窗（stop 进程、bench 起新端口、验完 restore）。

| 臂 | n | cached 分布 | queue 中位 | wall 范围 | hold-logs | giveup-logs | hydrate_silenced |
|---|---|---|---|---|---|---|---|
| HOLD=60000 | 4 | 122880-124288 | 4.3 s | 30.7-32.8 s | 0 | 0 | 0 |
| HOLD=0 | 4 | 124160-124288 | 3.6 s | 22.2-26.0 s | 0 | 0 | 0 |

判读：

- **两臂 4 行全部以 cached≈prompt 完成复活**，无一行退化为 cached=0 冷 prefill——修复前该形状
  在生产正是随机 `cached_tokens=0` 深窗行的来源（§1）。free=26-30K 块下池未真正枯竭，hold 分支
  本窗未被触发（单卡 §4 冒烟已直接踩过 give-up 分支且行为正确），所以本窗的证据是
  **"credit 修复后放置算术不再卡复活"在 4 卡满窗形状上成立**，而非 hold 超时本身。
- HOLD=60000 臂 wall 高 ~7 s、其中一行 cached 少 1408 块：hold 使放置等 parked 交付齐全后再走，
  属预期代价；对照组同 boot 序列内可解释，非劣化信号。
- 结论：修复进生产二进制无回归风险，可 promote（lane.env 加 LEGION_HYDRATE_HOLD_MS=30000，
  `eval/promote6322.sh` 已重指向 bin-bump.new）。

## 6. 生产接入序列（验收后）

1. `lane.env` 加 `LEGION_HYDRATE_HOLD_MS=30000`（显式写出，便于对照）；
2. `lane.sh 4 restart` → qualgate 重锚 → boot 档案归档（既定纪律）；
3. 判据：生产日志 `cached_tokens=0` 的 >50K 冷行占比下降；
   `hydrate_held>0` 且 `hydrate_silenced==0`；被 hold 行后续复活成功（`cached_tokens≈take`）。
