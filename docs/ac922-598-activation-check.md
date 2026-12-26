# #598（returning chats keep cache）在 6 卡 PP 形态的激活核查（2026-12-25）

## 结论
**不激活。** 1225d 虽已含 #598，但其全部生效路径要求"无 KV host tier + 单/双 stage"，
与生产形态（`--pipeline-groups 6` + `--kv-host-tokens 1310720`）互斥。TG 瓶颈②
（暖路每轮 3.5-4.2 s 固定税）不因该 bump 得到缓解，适配立项仍然必要。

## 代码证据（legion-src-dashpolish @ 4bb622e8）
1. `src/engine/lm/kv_vmm.rs:239` `tier_default`：
   `tier && asked.is_none() && cache && stages == 1 && !shared && host_tokens == 0`
   —— 要求单 stage、无 TP/多机、**host_tokens == 0**。我们 stages=6、host_tokens>0，双重不满足。
   `TIER_HOLD`(300 s)/`tier_holds`（即 #598 的"回程对话保持已映射尾段"本体）只挂在 kv_tier 之下。
2. `src/engine/lm.rs` `kv_auto`：要求 `layout.stages.len() == 2 && tp_start.is_none() ||
   cfg.tp_pair.is_some()` 且 `host_tokens == 0`。我们 stages=6、无 tp_pair、host_tokens>0，同样不满足。
3. `KvLend::at_load` 的 `plain` 门还要求 `hbm_blocks == n_blocks`（即不存在 host tier 附加块），
   即使手工 `--kv-vmm` 强开，at_load 出借路径在 `--kv-host-tokens` 形态下也被拒
   （lm.rs:8397 附近；警告文案自述 "needs … no KV host tier … (a layer split)"）。
4. 运行时佐证：生产 boot 日志 grep "vmm" 仅有设备能力行 "VMM: yes"，无任何启用 INFO 行。

## 含义与把手
- 上游的 lend 语义（KV 尾段让位专家缓存 + 回程保持）与我们 host-tier 语义（KV 超 VRAM 部分下沉
  pinned DRAM）是同一目标的两种设计，当前互斥。适配方向二选一：
  a) 将 `tier_default`/`kv_auto` 的 stage/host_tokens 门放宽为 "PP + bounded host tier 亦可 lend"，
     需评估 lend 与 host tier 块记账的交互（`kv_make_room` 在 PP 下的恢复路径）；
  b) 保持现形态，用自有票偿还该税：R1 预热回填（docs/ac922-t1-warm-tax-decomposition.md）+
     revive 1.01 s 税修复（F1+F3 已在工作树过对拍，F2 待拍板）+ 回填 per-step 预算转正。
- 瓶颈③（聚合不乘算）不受本核查影响，唯一乘算把手仍是层 2 轮转窗 + #1430（已入树，暖机后观察）。

## 判定方法留档
任何"上游 X 对我们生效吗"的问题，按三查：argv 形态（/proc/PID/cmdline）→ 门条件源码 →
boot 日志启用行。三者一致才算生效。
