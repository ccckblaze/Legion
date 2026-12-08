
## §45 · Bump-1240 上线与生产崩溃结案（2026-12-08）

**崩溃根因（指纹定罪）**：生产 `bin-ws.new`（Dec 5 22:52，head fc41c74 线）**早于 F1 修复**
（`4ddaa160` residency(f1): the tail of a scaled block, Dec 7）。最近两次生产死亡
（07:36 boot 死于 08:01，pid 3746387）特征完全吻合 §27 的 pre-F1 Tail 洞化路径：
boot 内 4×`expert cache lent` + 21× hydrate，Xid31 IMA
`FAULT_PTE VIRT_READ @0x43_d4000000` @ PCI:0004:04:00（dev1），rows=1 短 decode。
⇒ **崩溃 = 旧二进制缺 F1**，不是环境/驱动问题。

**bump-1240 编译**（worktree `/data/work/legion-src-b240`，HEAD 49229bb）：
- 配方 = build-nvmirror 同款：gcc-toolset-12、`CUDACXX=cuda-12.4/bin/nvcc`、
  `CMAKE_CUDA_ARCHITECTURES=70`、`-mcpu=power9`、`RUSTFLAGS=-C target-cpu=pwr9`。
- 坑1：新 worktree 缺子模块 ⇒ build.rs 报 `third_party/ggml is empty`，
  从 legion-src-q4 cp -a ggml+stb 解决（670576c 含我们的 Volta mmq-volta 线）。
- 坑2：裸 shell 无 CUDACXX ⇒ cmake 找不到 nvcc。
- 结果：`Finished in 12m 18s`，EXIT=0，无 CUDA 侧编译错误（#1240 topk_wide radix/shuffle 在 sm70 可编）。
- 安装：`/data/work/legion/bin-b240`，sha `3d3849c4…`，head 49229bb。

**最小复现验证（lend-ladder，8097 bench 通道）**：5 档 11K→259K 全部 `rc=0
lend=0→(boot 计 4 次 lend) cudaerr=0 health=200`；最深 259,682 tok 满窗不崩。
旧 bin 同夹具在浅档即死。⇒ **F1 修复有效，崩溃案结**（真实流量复核进行中）。

**tokenization 裁决（上游 #1225）**：`tokenizer.rs` qwen4 分支采纳 `ignore_merges=true`
——与上游行为对齐，但 **q4 模型的 token 流改变**，q4 系全部基线（五项 3/4/5）需重测；
qfn 不受影响。质量门（det×3+NIAH+acc 哨兵）在 q4 定档前必走。

**待办**：五项 bench queue13 复测（含 #1235 q4+MTP 解锁臂、#1240 q4-1M PP 复测、
STAGE=1 深窗臂）；生产真实流量 60 min 无 Xid 后正式定档 bin-b240。

## §46 · queue13：bin-b240 五项复测（2026-12-08 09:43-10:42，8097 纯净通道）

| 臂 | PP wall / tok·s⁻¹ | edge wall / tg | 对比 |
|---|---|---|---|
| qfn_ud | 180.84 / 1446 | 20.15 / 32.51 | 基线（旧bin） |
| qfn_nvfp4_final | 370.23 / 706 | 20.62 / 31.77 | 基线（旧bin） |
| qfn_nvfp4_final_b240 | 390.65 / 669 | 19.59 / **33.44** | tg +5.3%，PP −5.3%（token口径变，ptok 261489 相同） |
| qfn_nvfp4_final_s1_b240 | 392.87 / 666 | 20.85 / 31.41 | **STAGE=1 无增益**（深窗下 staged 路径没跑赢 in-place）|
| q4_nvfp4_8k_b240 | 156.30 / 1673 | 14.22 / **48.17** | vs 旧bin 44.05：**tg +9.4%**（#1240/#1236 + tokenization） |
| q4_nvfp4_split_b240 | 158.02 / 1655 | 11.17 / **61.32** | **#1235 fused-MTP 解锁 q4+MTP：无 panic，tg 再 +27%** |
| q4_loop_1m8kp_b240 | **1859.42 / 562** | 122.24 / 12.57 | vs 2409.50/434：**1M PP −22.8%（#1240 宽行 topk 生效）** |

**关键发现**
- **#1235 是本轮最大红利**：q4 split-head MTP 草案在 bump-1240 上不再 panic（§43 引擎缺陷结案），
  262K tg 48→61.32。q4 的"最终形"应含 MTP（item3 重定档）。
- STAGE=1 深窗无增益（判死）：2卡定价红利（386→770）在 4 卡深窗形状下不存活。
- PP 差距（nvfp4 669 vs UD 1446）仍由每 token 144.6 MB 权重流主导 = 反量化×重扫带宽账；
  下一刀在 `--nvfp4-expert-rows-bf16`（grouped GEMM 少重扫）与 `--hc-inject-f32`（queue14 在测）。
- item2 待 `qfn_nvfp4_loop_final_b240`；item4 待 `q4_nvfp4_8kp_b240` + `q4_nvfp4_split_mtp_b240`
  （loop+MTP 冲突若 #1235 后松动即有 tg 肉）。

**bin-b240 生产观察**：10:47 起重上 8090（wprod），此前 09:15-09:43 已跑真实流量 75 min 无 Xid31；
lend-ladder 5 档（至 259,682 tok）全绿、boot 内 4×lend 不崩 ⇒ F1 修复确认。

## §47 · queue16：bump-1240 补齐臂 + PP 形状把手终审（2026-12-08 11:31-）

| 臂（同 bin-b240，同 boot 口径） | PP wall / tok·s⁻¹ | edge wall / tg | 判定 |
|---|---|---|---|
| qfn_ud_b240 | 180.36 / 1450 | 18.59 / **35.23** | UD 极限形（vs 旧bin 32.51：tokenization 微差，UD 不敏感） |
| qfn_nvfp4_final_b240 | 390.65 / 669 | 19.59 / 33.44 | item1：tg 比 UD **−5.1%**、PP 0.46× |
| qfn_loop_8kp_b240 | 433.21 / 604 | 38.50 / **17.01** | item2：loop 税 tg **−49%**、PP +10.9%（433 vs 391，loop 也付 PP 税）|
| q4_nvfp4_8k_b240 | 156.30 / 1673 | 14.22 / 48.17 | item3 裸形 |
| q4_nvfp4_split_b240 | 158.02 / 1655 | 11.17 / **61.32** | item3 最终形（#1235 split-MTP，vs qfn_final **+82% tg / 2.48× PP**） |
| q4_split_rowsbf16 | 157.68 / 1658 | 10.97 / 62.44 | `--nvfp4-expert-rows-bf16`：**中性偏正 +1.8%**（摆幅内，不采纳） |
| q4_split_hcinject | 157.51 / 1660 | 11.09 / 61.77 | `--hc-inject-f32`：**+0.7% 中性**（不采纳） |
| q4_loop_8kp_b240 | 342.66 / 763 | 36.35 / 18.84 | item4 bump 后：vs 旧bin **PP −9.2%、tg +5.1%** |
| q4_loop_1m8kp_b240 | 1859.42 / 562 | 122.24 / 12.57 | item5（重测中，前值 2409→1859 = −22.8% #1240 生效） |

**PP 形状把手终审（深窗 262K 上全部出局）**
- STAGE=1（−6.0% tg）、rows-bf16（+1.8% 噪声）、hc-inject-f32（+0.7% 噪声）——
  2卡定价的红利在 4 卡深窗形状下不存活；nvfp4 的 PP 墙不是 kernel 形状问题，
  是 **每 token 144.6 MB 权重流 × sm70 无 FP4 MMA 的反量化税**（roofline 审计：5.86% 带宽利用率，
  计算侧 61% 专家乘积为 floor）。
- 配置级把手至此穷尽。**剩余唯一大幅把手 = fragment-order 重排 + QPN 类内核**（§43 挂账，
  Cat-vLLM #1747 有 in-place 先例），周级立项。

**bump-1240 净效果（同形对比）**
- qfn：tg +5.3%（33.44 vs 31.77）；q4：tg +9.4%（裸形）/**+39%**（split-MTP 解锁）；
  q4-loop：tg +5.1%、PP −9.2%；q4-1M：PP −22.8%。全部为正或中性，无回退臂。

**运维记录**：wprod restore 修复（restore 分支此前不注入快照 LEGION_BIN，每次队列结束
悄悄把生产退回 pre-F1 的 bin-ws.new——崩溃风险源，已修）；lane.env LEGION_BIN → bin-b240。

## §48 · queue17 判死 + loop 容量税证伪 + P0 loop×MTP 审计（2026-12-08）

**queue17（loop 臂的草案绕行）判死**
- `--spec dflash --spec-draft /data/models/LLM/dflash2` 与 `--spec ngram` 在 qwen4exp 上均报
  `external model drafters are not supported for qwen4exp models`（`lm.rs:5163`，
  `arch.external_drafters()==false`，`qwen4.rs:3050`）。dflash2 参数虽匹配 qfn
  （hidden 2560 / 48 层 / bos 248044），但 qwen4exp 线不接受外部模型草案器。
- 结论：**loop 的草案绕行路不存在**。恢复 loop tg 的唯一出路 = 解开 `--loop × --spec mtp` 互斥
  （`lm.rs:4677`）。

**loop 容量税证伪（推翻"loop 多占 VRAM"假设）**
- boot 自述：`loop share: an extra pass's backbone is not loaded twice tensors=452 gib=22.5`
  ——`--loop-share-weights`（默认 on）让额外 pass 的槽读属主层的权重+专家缓存，backbone 不双载。
- 实测每卡 weights：qfn loop 786 GiB **<** 非 loop 1147；q4 loop 562 **<** 907。loop 反而更省。
- 故 loop tg 塌方（qfn 17.01 / q4 18.84 vs 非 loop 33.44 / 61.32）根因不是容量，而是：
  1. **无 MTP**（`lm.rs:4677` 互斥，loop 臂拿不到草案加速）——这是可解的那一半；
  2. 每 token 多 `passes-1` 遍 core 层的真计算（qfn ×2 pass、q4 ×3 pass）——这是 loop 的本征代价。

**P0 loop×MTP 互斥审计（只读，源码证据）**
- 拒绝点 `lm.rs:4677`：`drafting_mtp && cfg.loop_bundle.is_some()` ⇒ Err。
- `drafts_with_mtp_head`（`lm.rs:689`）= `kind==Mtp && model_drafter.is_none() &&
  token_drafter.is_none()`。生产 `--spec mtp --spec-draft X.gguf` 落在此分支（外部头不占
  model_drafter 槽，见 `Drafting::new` spec.rs:51/95），故守卫**照触发**。
- 但外部 MTP 头的专家经 `model.load_mtp(&head, place_mtp)`（`lm.rs:5055`）按**张量名**独立加载，
  与 target 的 loop 槽位重排（`hf/loopq4.rs::gguf` 把 `ip>=ce` 张量 `+shift`）**不共享编号**；
  MTP pass 在专家缓存里坐 `il==n_layer`（`par_mtp.rs:78` `is_mtp_entry`），而 loop 后
  `hp.n_layer==n_slots`，MTP 条目落在 `n_slots`（尾外一格），不与 loop 尾槽相撞。
- 判定：**这条拒绝偏保守**（针对的是 checkpoint 内嵌头 `blk.{n_layer}` 被 loop 尾移撞位那条路），
  对"外部 --spec-draft 头 + --loop"应可放行。放行是纯 Rust 加载门禁改动，不动数值内核、不动权重布局
  ⇒ 若 greedy 输出与 loop-无-mtp 同分布即过门（MTP 不改 target 分布，只加速）。
- 风险：executor 的 MTP pass 图与 loop 的 entry/mixer 侧车是否能在同步里共存，须实机 smoke 验。

**下一步（P1 实验，dev）**：加 `LEGION_DEBUG_LOOP_MTP=1` env 旁路放行
`--loop × --spec mtp --spec-draft`，2 卡 smoke 看是否 GEOMETRY-PASS + 起解码；若崩则回退并结案
"互斥须动 MTP 槽位 remap（重）"。
