# TG 优化重心修正（2026-12-25，用户观察 + 生产数据）

## 观察输入

1. **多流聚合上限可达 ~170 tok/s**（用户实测观察）。当前 boot 聚合峰值仅 ~68。
   含义：**聚合上限不低**，问题不在"每步只采样一次"的乘算天花板本身，而在
   - 低并发/少流时**单流速度差**（深窗单流 9-18，理论应有 30+），以及
   - 常态并发只有 2-3 流时聚合停留在低档。
   优化重心从"提聚合"移到"削低并发税"：暖路每轮固定税（②）与 PP↔TG 调度重叠（新⑤）。

2. **VRAM 调度 overlap 方向**（用户提出）：prefill（PP）阶段提前为 decode（TG）
   筹备数据（专家驻留搬入、KV staging 预铺），或反向在 TG 期预备下一轮 PP 的
   工作集。即把"阶段切换处的一次性搬运"移进另一阶段的计算影子里。

## 与既有票的关系

| 既有票 | 关系 |
| --- | --- |
| ②暖路 3.5-4.2s 固定税（revive 定时器 + 回填预算 + #598 适配） | 不变，仍是低并发单流税的第一把手 |
| ③轮转窗修复（层 2，lend/micro_for） | 定位修正：它是"把常态并发从塌速推回乘算"的结构件；170 上限说明修复后的收益空间比原估大 |
| C 票：窗间 KV staging 预取 | 与用户⑤同源（搬运藏进计算窗），⑤把覆盖从"窗间"扩到"阶段间"（PP→TG 预铺专家/staging） |
| ①#592 字节膨胀裁决 | 仍待 dev 复现，决定 22.4 GB/token 是否回归 |

## 新增候选（待 deepprobe 定量）

**⑤ 阶段间 VRAM 预铺（PP→TG overlap）**
- 现状：deep-chat 轮转里，PP 完成后首步 TG 同步加载该会话的专家热集与 KV
  staging；该串行段直接计入每轮固定税尾。
- 改法： admit 时已知 prompt 长度与模型几何 ⇒ PP 期即可按 profile 预测该会话
  TG 期 top-k 专家集（visit heat），在 PP 计算窗内用 copy stream 预搬；
  KV staging 环同理（本窗 select 定型后预取）。
- 判据：warm-round 首步 TG 延迟、②税实测拆分（PP 尾- TG 头段占比）。
- 风险：预铺与在跑行的驱逐预算竞争；须与回填 per-step 预算（A 票）共用闸门。

## 测量计划（GPU3 dev 对）

1. 单流深窗（ctx 131K/262K）纯净 tg：`--prefill-slots 1` vs 现值，分离 PP 干扰。
2. 暖轮时间线：一次 agent 追问的 revive→PP→首 TG 步分段计时（步级计时点，
   参照 sushi SUSHI_TIMELINE_TRACE 形态），定 ②/⑤ 各段份额。
3. C 票/⑤预取原型共用同一夹具。

## dedup-inflight 状态（同票附带）

代码完成：`src/server/dedup.rs`（Registry/Run/DedupStream/pump/eligibility），
lib+tests 编译通过、`cargo test --lib server::dedup` 5/5 通过（dev 树）。
release 构建中（CUDA 静态库重建）。下一步：GPU3 冒烟（2×相同深窗贪心请求并集，
断言字节一致 + joiner wall≈leader 剩余）→ 申请生产启用。
