# 冷风暴排队饿死 RCA 与 starve1219 修复（2026-12-19）

## 现象

生产 6 卡 boot（`legion-6-20261219-153156.log`，UTC 时区记日志）出现极端排队：

- 最狠一行：`14:06:55 admission waited queue_ms=1697518 pop_ms=1697518 place_ms=0
  first_pop_ms=1697512 last_wait="pop" hydrated=false prompt=214897`——
  该行缓存命中 99.98%（cached=214848），入窗后 wall 仅 25.06 s、prefill 8.18 s，
  却在 pop 侧活了 28.3 分钟。秒级能干的活排了近半小时。
- 次狠：`queue_ms=1184320`（130699 tok，命中 91.8%，queue 19.7 分钟）。
- 12:06 还有 `queue_ms=178659`（214897 tok 冷行，真正吃 prefill 2560 s 的那条）。

## 逐小时闸账（admission ledger，T14 时段 158 行合计）

`block_budget=0 park=3277 hydrate=80 slots=77 light=169`

`--resident-window-budget` 闸从未挡过人（budget=0）；starve 旁路只挂在 budget 判据
（`lm.rs:9587` 旧位），形同虚设。真正把门焊死的是三个不受 starve 管辖的闸与一个记账 bug。

## 根因（代码钉死，四处）

1. **slot 断路不受 starve**：while 入口的
   `prefilling.len() < self.prefill_slots || light_slot.is_some()` 在 named 槽耗尽时
   直接退出——`pop_fit` 根本不执行，任何 age 判据都没机会跑。每 pass 记
   `stop_prefill_slots=1`，T14 合计 77。
2. **named 池假满**：`prefilling.len()` 把走 overflow（light）槽进来的行也计入
   named 池。一条 named + 一条 overflow 就报"满窗"，实际还有一个 named 槽空着。
3. **⑥ park 无限续**：sibling 前缀只要还在推进，park deadline 就一直重挂
   （T14 `block_park=3277`）。冷风暴里 sibling 恰是那条 42.7 分钟的 214897 冷
   prefill——同分叉系的行全被 park 按住。
4. **light 闸反向惩罚**：light 行按"未公共前缀的冷算量"计价，sibling 未发布字节
   时人人都显得"重"，全拒（T14 `block_light=169`）。饿死的行恰恰因为风暴才重。

占闸者画像：214897 tok 冷 prefill（pf=2560 s，占 named 槽 42.7 分钟）+ 59322
（pf=394 s）/ 195976 接力，把 `--prefill-slots 2` 锁死；micro-chunk 被砍到
512 tok/步 ≈ 107 tok/s 有效推进，风暴时长进一步放大。

## 修复（starve1219，`src/engine/lm.rs`，+53/−7）

1. while 入口改内联扫 named 槽 `[max_seqs, max_seqs+prefill_slots)` 任一空闲——
   修假满，且让判据回到能执行 `pop_fit` 的位置。
2. budget fit 闭包引入 `aged = queued_at.elapsed() >= starve`：
   - park 闸加 `!aged`（aged 行不再被 sibling-prefix park 按住）；
   - light 闸 `Some(c) if c <= prefill_light || aged`（aged 行按满窗预算走
     overflow 槽，不再因风暴期的假"重"被拒）。
3. ⑥ park put-back 前加 `starve_now` 判定：aged 行不被 re-park，否则闭包旁路
   会被 put-back 撤销。
4. `slots_full` 改 named 口径；`admit_bill_stop` 新增 `head_ms` 参数，
   `admission ledger` 行输出 `queue_head_ms`——闸账从此能说清"谁在等"，
   不只是"停了"。

## 验证与门禁

- 改动动的是准入时序，不改数值路径；但排队顺序变 ⇒ batch 组成变 ⇒ 非 bitwise
  宣称（低负载时行为应与基线一致，需实测）。上生产前走 det 三跑 / quant_quality /
  divprobe 三门禁。
- **GPU3 bit-parity 冒烟（23:33-23:46，bin-starve1219 sha db597ad6ded0403f）**：
  正常流量（排队远低于 starve 阈值）下 det 六哈希与基线全同
  （e523274d2fdbebd7 / cd6edae3a498cda3 / b8127a16c9589c53 / c69f819b3c9c1feb /
  bdedced372b2d8b7 / 5309bdcffe872d1e），det_same=true 6/6，acc 6/6 ⇒
  补丁在 aged 分支不触发时逐位无影响；风暴场景下的时序收益需在生产或风暴夹具验证。
- 生产判据：hydrate/pop 组 `queue p50` 大幅下降；风暴期不再出现
  `last_wait="pop"` 且 queue>600 s 的行；新 `queue_head_ms` 字段入 bootfacts 对照。

## 遗留

- F2（同 boot 自有写免哈希）仍待拍板，与本票独立。
- 层 2 轮转窗（lend/micro_for 病根）不受本票影响，仍为聚合乘算主把手。
