# TG "170" 观察的对账与 PP/TG overlap 现状（2026-12-25 下午，生产 boot 2668915 = bin-bump-1225d）

## 1. "多流聚合可到 170"的口径

面板 `TG/s` KPI = `rate(generated_tokens delta)` 按 stats 轮询间隔折算
（legion-dash-wt web/js/dashdata.js:153，`dashboard.js:586` 显示近 10s 峰值）。
它是**瞬时差分**：浅窗请求带 MTP 突发（tok/step 2.07，verify 一步出 2 token）时
分子可跳 10-24 token 而分母只有几秒，读数可冲到 100+ 甚至 170。

用请求级日志归因（decode 区间摊分，`/tmp/aggmax.py`）复核同 boot：

- 12-25 boot 最大 10s 聚合 = **109.8**（conc=10，19:53Z，浅窗多流爆发段）；
- 12-24 boot 最大 = **70.0**；
- 深窗混流（生产常态，prompt>=100K 占 91%）聚合 p50 = **54.4**，稳定顶 **68-72**。

结论：**170 是差分窗口伪影 + 浅窗突发，不是深窗混流的可持续聚合**；
用户观察到的"聚合还说得过去"与测量一致（54-72 档），
"并发少时单流差"才是真问题，见 §2。

## 2. 低并发单流缺口的量化（跨 boot 对照）

`warm(<1K uncached)` 档按并发解码数分桶的单流 tg：

| conc | 12-24 boot p50 | 12-25 boot (1225d) p50 |
|---|---|---|
| 1 | 24.2 (max 68.4) | 未见 n>=3 样本（暖路最低 3-4 并发） |
| 3 | 14.4 | — |
| 4-5 | 10.0 | 9.5-10.6 |
| 6 | — | 10.1 |

- 12-24 曲线呈典型 **1/(1+0.55(n-1)) 时分复用税**：conc=1 时 24-38，conc>=4 塌到 9-14，
  聚合停在 ~70 —— 与 pipe.rs 轮内单组推进（`mean_k=1`）的 TDM 账吻合。
- **12-25 boot 的绝对水位比 12-24 低 ~2.4x**（同 conc=4-5：24→10 档），
  与晨间发现的每 token 流字节膨胀一致：本 boot `decode_model_gb/completion_tokens`
  中位 ~22-28 GB/tok（12-24 为 9.7），`decode_mem_roofline_pct` 仍只有 26-29% ——
  **不是带宽打满，是每 token 多付 2.4 倍搬运遍数**。
- 嫌疑仍是 merge 进来的 #592（DFlash draft 宽度定价）+ MTP 头 76MiB（vs 53）形态差异；
  dev 裁决臂（661cee42 vs 1225d 同夹具重放）是本 boot 第一优先票，
  生产 `--spec none` A/B 是第二票——**none 臂在 dev mix4 已证 -17%，但字节膨胀若在
  verify 遍数上，none 臂就是今天唯一能把单流拉回 20+ 的开关**。

## 3. "VRAM 调度耗时 overlap（PP 为 TG 备数据）"——上游现状核对

用户提的方向在上游已有三个对应机制，边界都已钉死：

1. **#253 `--expert-miss-overlap`**（overlap.rs）：decode 步内 miss 专家走 side stream 拷贝，
   与 cached 专家计算重叠。**V100 上实测 decode 无增益，默认 off**；
   原因写在模块头注释：V100 就地读 host 瓦片的 in-flight load 已经把 link 喂满，
   再拆双流反而互抢。
2. **#252 `--expert-peer-fetch`**（peer.rs）：层分片下空闲 NVLink 配对 GPU 代拷一半 miss 专家。
   自动条件 `nodes.len()==2 && pairs==[1,0]`（peer.rs auto()）——**6 卡 stages=6 不命中**；
   文档明载强开在 Qwen 4 卡实测无增益（GLM 才有效）。
3. **`prefetch_first`/`tp_prefetch_rows`**（first_rows.rs）：请求入队即预取首 token 专家，
   已是 PP 侧的"提前备数据"，但只覆盖 ngram/engram 专家，不覆盖窗间 KV。

即：**流级 overlap（side stream/peer）上游已试过并判平，不必重做**；
还活着的把手恰好是用户直觉的"数据面"而非"流面"：

- **PP→TG**：暖路 tail-prefill p50 3.19s（本 boot 实测）发生在 decode 开始前，
  与 R1 pre-warm refill 票（a1ec7abc）同源——revive 时把 tail 专家/状态上载与
  同批其它行的 decode 步重叠，每步预算制（`fill_per_step`，现仅 debug env 驱动）。
- **TG→PP**：窗间 KV staging 预取（C 票）——本窗 select 窗头定型后把下一窗缺失块
  提前搬进 staging ring，把深窗 host-wait 26% 藏进计算影子。
- 两者都不动数值路径（bit 中性），与层 2 轮转窗不冲突。

## 4. 行动序（更新）

1. dev 裁决字节膨胀：661cee42 vs 1225d 同夹具（GPU3/4 PP2 车道，chain6 重放），
   读数 `decode_model_gb/tok`、单流 tg p50、`mtp_mib`。
2. 生产 `--spec none` A/B（需授权窗口）：若字节账随 verify 遍数走，此项直接抬单流回 20 档。
3. R1 pre-warm（PP→TG 数据面 overlap）与 C 票（TG→TG 窗间预取）保持层 2 并行立项。
