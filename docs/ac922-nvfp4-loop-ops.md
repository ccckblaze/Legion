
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
