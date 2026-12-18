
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

## §49 · P2 loop×MTP 放行 + MTP 头重编号 + queue18 五项基线（2026-12-08 14:45-15:53，bin-b245，8099 纯净通道）

**P1/P2 落地（loop × --spec mtp 互斥放行）**
- `lm.rs:4677` 守卫按 §48 审计移除（外部 `--spec-draft` 头 + `--loop` 放行；checkpoint 内嵌头撞位路径仍拒）。
- MTP 头重编号：`tools/mtphead.py` 把 `blk.{n_layer}.*` → `blk.{n_slots}.*`（loop 尾移后的 MTP 落点），**metadata-only，数据段逐字节不变**。
  产物：`mtp-qfn-loop64-Q8_0.gguf`（qfn n_slots=64）、`mtp-q4-loop72-Q8_0.gguf`（q4 n_slots=72）。
- P2 2卡冒烟：loop+MTP **BITWISE-PASS**（greedy 与 loop-无-MTP 同分布 ⇒ MTP 不改 target 分布，成立），qfn-loop tg +27.6%。
- 4卡（queue18）复现：见下表。**注意** `LEGION_STRIP` 在 edge5-boot.sh 中是死代码（从未写入 lane.env.edge5）⇒ 全部 EXTRA 旗标生效，§47/§49 口径自洽。

**queue18 五项基线（bin-b245 = bump-1240 + §49 guard-removal + 9b5b032 profile-panic fix；生产同树）**

| 臂 | PP wall / tok·s⁻¹ | edge wall / tg | total wall |
|---|---|---|---|
| qfn_ud_b245 | 181.68 / 1439 | 17.44 / 37.56 | 199.12 |
| qfn_nvfp4_final_b245 | 409.65 / 638 | 17.47 / **37.49** | 427.12 |
| qfn_loop_l64_b245 | 443.71 / 589 | 34.73 / 18.86 | 478.44 |
| q4_nvfp4_split_b245 | 157.88 / 1656 | 10.69 / **64.08** | 168.57 |
| q4_loop_l72_b245 | 345.51 / 757 | 31.71 / 21.60 | 377.22 |
| q4_loop_1m_l72_b245 | 1980.37 / 528 | 105.83 / 14.51 | 2086.20 |

（ptok：qfn 261,489@262,144；q4 261,459@262,144 / 1,045,760@1,048,576。edge 全部 ok，errs 0。）

**五项判定**

1. **qfn nvfp4 vs UD（262K 满窗，b245）**：tg **37.49 vs 37.56 = −0.2%（decode 追平）**；PP 638 vs 1439 = **0.44×**。
   b245 vs b240 同臂：tg 33.44→37.49（**+12.1%**，#1240/9b5b032 + 深窗 MTP depth-stop=0 全窗放行），PP 390.65→409.65（−4.9%，摆幅上沿）。
   ⇒ **decode 侧 nvfp4 已回理论极致**（反量化税只伤 PP 的权重流重扫，不伤单 token decode 的驻留命中）；差距全压在 PP。
2. **qfn loop(+MTP) vs qfn nvfp4**：PP 443.71 vs 409.65（loop 税 +8.3%）；tg 18.86 vs 37.49（**−49.7%**）。
   vs b240 loop 无 MTP（433.21 / 17.01）：tg **+10.9%**、PP +2.4%。
   ⇒ MTP 放行兑现了 §48 预测的可解一半，但 loop 的本征多 pass 计算（×2 遍 core）不可解：**loop 不进生产**。
3. **q4 nvfp4 vs qfn nvfp4（262K）**：PP 1656 vs 638（**2.60×**）；tg 64.08 vs 37.49（**+70.9%**）。
   vs b240 q4_split（11.17 / 61.32）：tg +4.5%。q4 在 AC922 上整体快过 qfn（A3B 激活 + 35B 体量），item3 成立。
4. **q4 loop(+MTP) vs q4 nvfp4**：PP 757 vs 1656（loop 税 0.46×）；tg 21.60 vs 64.08（**−66.3%**）。
   vs b240 loop 无 MTP（342.66 / 18.84）：tg **+14.6%**、PP +0.8%。同 item2 结论：放行有效、本征税仍在，loop 是质量档不是速度档。
5. **q4 loop 1M vs qfn loop 262K**：PP 528 vs 589 tok/s（4× 长度仅 −10.4%，长窗外推近线性）；tg 14.51 vs 18.86（**−23.1%**，1M KV/host 流税）。
   vs b240 1M 无 MTP（1859.42 / 12.57）：tg **+15.4%**、PP −6.5%。
   ⇒ **q4a3b-nvfp4 loop 1M 满上下文跑通**（probe 1,045,760 tok 全窗 + 1,536 tok 解码，零 error 零 spill），工况 A/B 双绿。

**PP 残余差距归因（638 vs 1439 tok/s）**
- 每 token 权重流 144.6 MB（nvfp4）vs ~24-30 MB（UD Q4_K_XL 的等效驻留流）；sm70 无 FP4 MMA，matmul 走 W4A16 反量化，省字节不省算力/带宽重扫。
- 配置级把手已穷尽（§47：STAGE / rows-bf16 / hc-inject 全出局）。
- **唯一大幅把手 = fragment-order 就地重排 + QPN 类 sm70 MMA 内核**（§43 挂账；落点一 host arena 启动期重排，字节密度不变；Cat-vLLM #1747 `skinny_sm70_moe` 为上游存活先例）。周级立项，非本轮。

**生产定档（b245）**
- 8090 = qfn-nvfp4 非 loop + shared MTP + `--spec-depth-stop 65536`（现网形状）；lanefwd 8080→8090 已挂回。
- loop 臂、1M 臂留作评测档案；若业务要 q4 速度档，q4_nvfp4_split 是当前 4 卡最快形状（PP 1656 / tg 64），但需先过 q4 的三门禁（quant_quality+divprobe+NIAH，模型变更必走）。

**运维记录**
- wprod snapshot 停留在 bin-b240（10:47 晋升时记录）；lane.env LEGION_BIN 已指 bin-b245。本次 restore 后手动 `legion-lane.sh 4 stop/start` 用 lane.env 起正身 b245，health git=7265b72 确认。
- **snapshot 纪律补充**：promote 新二进制时必须同步 `eval/wprod.sh snapshot`，否则 restore 会退回旧档（本次已按此修正）。

## §50 · 参考仓 MTP / DFlash2 机制补齐盘点（2026-12-08 16:30-，dev 2 卡 b245，长上下文重点）

### 50.1 波次 1 · 深窗草案四臂（同夹具 `edge5.py` 131K，端口 8098，cards 2/5）

| 臂 | spec 形 | greedy sha | 冷 PP wall | 边测 wall | decode tok/s | MB 权重/tok | vs 无草案 |
|---|---|---|---|---|---|---|---|
| none | `--spec none` | `4326b174…` | 672.7 | 11.49 | 29.61 | 6975 | — |
| ngram | `--spec ngram --spec-depth-stop 0` | `4326b174…` **逐位一致** | 674.1 | 11.97 | 28.31 | 6659 | −4.4% |
| mtp-ds65536 | **现产形** | `4326b174…` | 679.8 | 12.45 | 27.26 | 7032 | **−7.9%** |
| mtp-ds0 | `--spec-depth-stop 0` | `4326b174…` | 679.7 | 11.66 | 29.34 | **5040** | −0.9% |

**四条结论**

1. **§48 的 loop×ngram 死因翻案成立**：`queue17/qfn_loop_ng` 的失败是被我们自己在 `7265b72` 移除的
   旧守卫（`cannot build a 512-token prompt step: a looped core in a speculative verify step is not supported`）拦下，
   不是架构门禁 —— b245 上 loop+ngram **起得来**（greedy `26954cdda7…` 582 tok，与 loop 无草案控制逐位一致）。
2. **草案系在 131K 全部 bitwise 保持**（模型草案与 model-free 草案都是"只提建议、目标逐步验证"），
   五题夹具的 sha 在两代模型上逐一复现 ⇒ 质量门的负担只剩"深窗数值路径"一项，不是分布漂移。
3. **MTP 深窗的正负号由"头成本 vs 摊薄红利"决定，不由旗标决定**：
   `ds65536 → ds0` 是 **+7.6%**（27.26→29.34，权重流 7032→5040 MB/tok = −28%），
   但 `none → ds65536` 是 **−7.9%**：头被装载、深窗又被闸门关掉，纯付成本（专家缓存 5373→5220 MiB）。
   两者相抵，2 卡 131K 上 `mtp-ds0 ≈ none`（−0.9%）。**§42 的 +6.1% 在 2 卡不复现，形状敏感**（4 卡 12 层/卡 vs 2 卡 24 层/卡，
   每行注意与头密注意的相对权重不同）⇒ 上产判断必须回 4 卡配对，不能用 dev 数外推。
4. **naive ngram 不是深窗把手**（−4.4%）；参考仓里的对位件是 **`--spec-mtp-ngram`**（#387：按匹配长度学习接受率、
   与头草案按深度策略择优、不需头遍），已入波次 2。

### 50.2 参考仓（Strata / GB10 调优线）有、我们生产没开的长上下文 MTP 票

`bin-b245` 已含全部旗标（`serve --help` 逐个确认），生产 argv 一个都没带：

| 票 | 上游自述实测 | 我们的适用性判据 |
|---|---|---|
| `--spec-draft-vocab 65536` | 草案遍只读输出头 65,536/248,320 行；Flash-Next 每草案遍 −2 ms，chats 38.8/37.1/37.0 → 40.8/40.5/41.8 tok/s；**只影响草案，输出不变**；≤32,768 反而亏 | 逐位中性风险最低；深窗每步都省 ⇒ 波次 2 的 `dv` 臂 |
| `--mtp-window 32768` | 头只回看最后 N 位置（源自 Strata `--mtp-window`，其默认即 32768）；GB10 qwen4exp 64K：**34-35 → 40-42 tok/s**（接受长度 2.5→3.1），头的稠密注意减半；验证仍精确。**默认：集成 GPU 32768，否则 0** ⇒ 我们离散 V100 上头正在读全窗 | 前置：`mtp_window_check`（`lm.rs:460`）要求 paged 且头非 QSA 稀疏，否则告警忽略 —— `mw` 臂的 boot note 直接给答案 |
| `--spec-draft-lm-head q4` | 草案用 4-bit 头行（131,072 行 671→377 MB；65,536 行 320→180 MiB/草案 token）；输出不变 | 与 `dv` 可叠；`q4` 臂 |
| `--spec-mtp-ngram 4 --spec-mtp-ngram-k 16` | 输出复制输入时：**recall 74→135、改码 78→113、引用 13K 文档 77→138 tok/s**；散文/聊天不变 | 需专用"复述"夹具（`eval/edge_recap.py`），否则测不到肉 |
| `--spec-max-batch` / `--spec-gate-cost-model` | AC922 2 卡专属账：≥8 序列时**关掉闸门让成本模型自己定深**（12 用户 71→83、16 用户 80→89；但 ≤8 行时草案会让矩阵-向量退化，8 用户 98→93）；**4×V100 无增益**（124.3→121.0 / 132.4→134.2） | 与生产并发档相关，不在本轮深窗单流账里；等并发档再议 |

**波次 2（进行中，同夹具同 boot 串跑）**：`base`(ds0) / `mw`(+mtp-window 32768) / `dv`(+draft-vocab 65536) /
`q4`(+draft-lm-head q4) / `ng`(+mtp-ngram 4/16，另跑 131K 复述夹具)。
判据：任一臂在 `base` 上 ≥+3% 且逐位保持 ⇒ 进 4 卡生产配对（**申请生产窗口**），三门禁后晋升 lane.env。

### 50.3 DFlash2 补齐：不是配置缺口，是架构门禁 + 缺中间层抽取

- **件在机**：`/data/models/LLM/dflash2`（`model.safetensors` 1,206,140,008 B + config），
  `dflash_config = {block_size 8, conv_kernel_size 2, conv_group_size 16, selector_rank 256, selector_top_k 16,
  target_layer_ids [5,15,25,35,45]}`，5 层滑窗 2048 草案塔、`num_target_layers 48`、`max_position_embeddings 262144`
  —— 与 `src/spec/dflash/config.rs:170-226` 的解析键一一对得上（GGUF `dflash.*` 或 `dflash_config` 两条路都支持）。
- **引擎侧代码齐**：`src/spec/dflash{,/config,/weights,/model,/v2,/fused,/head,/cache,/tiny}` +
  `src/cuda/dflash_draft.cu`（融合卷积 + 一次读 logits 取 top-k）+ `cache.rs` 有界 KV ring。
- **拒因链（本树坐实）**：
  1. `lm.rs:5169` 要 `hp.arch.external_drafters()`；`qwen4.rs:3067` 返回 **false**；
  2. 更深一层 `qwen4.rs:3017-3031` 硬断言 **"hyper-connection models capture the last layer only"**
     —— HC 栈只在末层吐出残差流，而 DFlash 要 5 个中间层 tap；
  3. `qwen4.rs:1523-1526`：loop 核 + 层 tap 直接 `Unsupported`（loop 形另计）。
- **语义锚（为什么末层不够）**：Strata 侧训练输入是**每层 4 条 HC 流的均值**
  （`ac922-strata-nvfp4/tools/dflash2/README.md`：`STRATA_TAP_FILE` 落 "the mean of the 4 hyper-connection streams,
  the quantity the drafter was trained on"，默认 tap 5/15/25/35/45）。Legion 等效物 = 在 `hc_chain` 每个 tap 层
  引 4 流均值；loop 件里的 `dflash_bridges.*`（9 张，10240→2560，`ResidualTapBridge.proj_b` 零初始化）
  正是这条投影，但目标贪心通路不经过它 ⇒ 启用草稿必须把桥接上。
- **伴侣旗标在 sm70 不可用**：`--nvfp4-wide-mv`、`--paged-verify-split` 要求 cc8.0+（已核）；只有 `--spec-draft-lm-head q4` 可用。
- **上游动向监视点**：官方 loop checkpoint 里已经带着 `dflash_bridges.*` 九张投影（`proj_b` 零初始化），
  说明作者已把"HC 残差 → 2560 维草案输入"的**权重位**铺好，缺的只是 arch 侧的中间层 tap 与门禁放行。
  若上游后续放开 `external_drafters()` 或给 HC 加 tap，本票立刻从"周级二开"降为"配置 + 桥接标定"，
  每次 bump 先查这两处（`qwen4.rs:3017-3031` 的断言、`qwen4.rs:3067`）。
- **收益参考不可直移**：Strata 的 DFlash2 数是 5090 短窗（215.2 vs MTP 200.2，+7.5%；2.66 vs 2.38 tok/round，
  草案件 564 MiB 小于 MTP 层）；多卡 / Volta 上游从未测。
- **判定**：**周级二开**（HC 中间层抽取 + 桥接投影 + 放行门禁 + loop 槽位映射 + 接受率实测），
  且上游无此计划 ⇒ 不是"跟上游对齐"能白拿的。排在 §50.2 的便宜票之后。

### 50.3b DFlash2 不是"必须二开"：Strata 线已原生支持，且我们恰在作者留白档

2026-12-08 复核参考仓，纠正 §50.3 的一处判断偏差：**"DFlash2 = 周级二开"只对 Legion 成立，
对 Strata 线不成立**。

- Strata 的引擎有完整实现：`--draft mtp|dflash2` + `--draft-model PACK`
  （打包器 `tools/dflash2_pack.py`，纯 numpy，不需要 torch）、`--draft-fallback mtp|none`、
  `--draft-conf P`、`--draft-cap N`、serve 侧 `--draft auto` + 每请求 `draft=dflash2`
  + `--draft-rule df2|mtp|learn`；内核 `src/kernels/cuda/dflash2.cu`（**1,171 行**，含
  `gemm4_kernel` 的 Q4_0 tiling）；文档 `docs/DETAILS.md:1409-1411` 说明 drafter 由
  Strata 微调过（`data/dflash2-tuned/`，Apache-2.0）。
- **HC 中间层这件事 Strata 已经解决了**：`src/core/verify.cpp` 的 `set_taps` 就是给 drafter 用的
  每层 4 流均值抽取（`STRATA_TAP_FILE` 只是同一机制的研究导出）。Legion 的
  "hyper-connection models capture the last layer only" 是**它自己的**缺口，不是架构上的不可能。
- **作者的留白正是我们**（`docs/NVFP4.md:577-585`）：Auto 只在
  **单张 CUDA 卡 + ≥7,500 专家槽（`FORK_GPTQ_MIN_SLOTS`，5090 约 9,700）+ GPTQ 集**上切 DFlash2，
  原文写明 *"Cards of 12-24 GB, several cards, the DGX Spark and other engine families keep the MTP
  **until they are measured**. NVIDIA's NVFP4 and the mix keep the MTP."*
  ⇒ 4×V100-16G + NVFP4 = **未被测量的那一档**，不是被判负的那一档。我们有条件做第一份本机数据。
- **件在机**：`/data/models/LLM/dflash2/{model.safetensors 1,206,140,008 B, config.json}`（11-29 取），
  工具链已镜像到 `/data/work/ac922-strata-nvfp4/tools/dflash2/`（含 `run_all2.py`/`dflash2_ref.py`），
  **但从未跑过**（无 `/data/work/dflash2` 工作目录、无 tap 文件、无接受率结果）。

**因此推进顺序改为（比 §50.3/§50.7 更便宜、信息量更大）**：

1. **P0 打包**（CPU，不占卡，1-2 分钟）：`python3 tools/dflash2_pack.py
   /data/models/LLM/dflash2/model.safetensors .../config.json /data/work/dflash2/df2-q8.pack`
   （可选 `--q4_0` 省 VRAM；16G 卡上 `--draft-cap` 默认取 `--spec`，需盯 VRAM）。
2. **P1 接受率**（dev 卡，单 verifier 才能出 taps，见 §50.7 的 `tap_whole` 约束）：
   `--draft dflash2 --draft-model PACK --spec 8 --spec-oracle/--spec-follow` 或对真实流量计数
   `tok/round`，与同形 MTP 对照。判据沿用 §50.7（≥2.5 为强正）。
3. **P2 端到端**（dev 2 卡起步，胜出再上 4 卡）：`generate --draft dflash2` vs `--draft mtp`
   的深窗 tg（147,870 与 262,144 两档，`eval/aggarm2.py` 同 seed 同前缀）。
   **并发账必须一起测**：§50.9 刚证明 MTP 的红利会在 C4 被 verify 行成本吃掉，
   DFlash2 的 `--draft-cap`（默认 6-8 窗）正是为这个设计的，是它相对 MTP 的结构性优势候选。
4. **P3 决策**：若 P1/P2 为正 ⇒ 三条出口择优 ——(a) strata 线直接开 `--draft dflash2`
   作为深窗档（不动 Legion）；(b) 把实测收益作为 Legion HC 二开的立项依据；
   (c) 回报上游我们这一档的测量结果（作者明说等这份数据）。

**Legion 侧不变**：`external_drafters()` 门禁仍在（§50.3），在 (b) 立项前不投人日。

### 50.4 挂账更新

- 生产晋升路径（长上下文 MTP）：**§50.2 三票先验 → 4 卡配对（含 ds65536 vs ds0）→ 三门禁 → lane.env**。
  注意 `--spec-depth-stop` 由 65536 改 0 是**非 bitwise 配置变更**（深窗起用草案路），必走门禁。
- DFlash2：立项前先做两件事 —— (a) 用 `STRATA_TAP_*` 口径在 Strata 侧取一份本机接受率参考（离线、不占 Legion 卡）；
  (b) 评估 `hc_chain` 中间层抽取对图形状/VRAM 的代价。**未做 (a)(b) 前不排产**。

### 50.5 波次 2 · 长上下文 MTP 成本旋钮（dev cards 2/5，`:8098`，19:00 收官）

同一 boot 内串跑五臂，夹具 `edge5.py`（131K 暖前缀续写，`ctok/wall` 即 tg），
每臂另跑短程 greedy 五问取 SHA-256。**五臂 greedy sha 全等于 `4326b174…`** ⇒ 四票都是
"只动草案、目标贪心输出逐位不变"，与上游自述一致。

| 臂 | 增量旗标 | 131K tg | vs base | expert_cache_mib |
|---|---|---|---|---|
| `base` | `--spec-depth-stop 0` | 25.81 | — | 3849 |
| `mw` | + `--mtp-window 32768` | **26.67** | **+3.3%** | 3849 |
| `dv` | + `--spec-draft-vocab 65536` | 26.21 | +1.5% | 3854 |
| `q4` | + `--spec-draft-lm-head q4` | 25.59 | −0.9% | **3505** |
| `ng` | + `--spec-mtp-ngram 4 --spec-mtp-ngram-k 16` | 22.48 | −12.9% | 1966 |

- **`mw` 是唯一净正的速度票**：离散 V100 上 MTP 头默认读全窗（`mtp-window` 的默认 32768 只给集成
  GPU），改回 32768 后头的稠密注意减半、验证仍精确。前置的 `mtp_window_check`（`lm.rs:460`）
  五臂 boot 日志**均无 "ignored" 告警** ⇒ 我们的头是稠密 paged，窗口确实生效。
- **`dv` 正但薄**（+1.5%，在 2 卡摆幅内）：草案遍只读 65,536/248,320 行，逐位中性 ⇒ 与 `mw` 同向可叠。
- **`q4` 定性为容量票而非速度票**：tg −0.9%，而 `expert_cache_mib` 读数 3849→3505（−344）与
  "头变短应腾出缓存"方向相反 —— 该读数取自关闭前最后一条自述行，受该臂自身驱逐历史影响，
  **不可当作预算账**。结论：2 卡不足以裁决 `q4`，它的价值（草案头 −~300 MB 可换深窗驻留专家）
  只有在 4 卡配对里连同命中率一起测才算数。
- **`ng` 出局**：深窗 −12.9%，且专用复述夹具（`eval/edge_recap.py`，131K 前缀内嵌待抄文本）报
  `n_spec = 0` ⇒ ngram 草案通道在本模型上**根本没起草**，上游那条 recall 74→135 的红利没有落地路径。
  挂账：先确认 `--spec-mtp-ngram` 是否要求 `--spec ngram` 而非 `mtp` 组合，再重测；不追。
- **形状敏感提醒**（§42 教训的镜像）：dev 是 2 卡 24 层/卡，4 卡是 12 层/卡。波次 1 的 ds65536 劣势
  与本轮 `mw` 红利都要在 4 卡配对里复算，**不在 2 卡数字上定档**。

**同批读 `--help` 新坐实的两条深窗账**（此前不在票表里）：

- **`--spec-max-rows` 的 V100 行悬崖**：help 明写 "Try 63 on V100s with `--spec-gate-cost-model off`:
  from 64 rows ggml runs quantized matmuls and the output head as cuBLAS F16 GEMMs over F16 copies
  of the weights (2.6 GiB per GPU …, taken from the cache)"。即 **verify 行数 ≥64 时，输出头会把
  F16 权重副本塞进每卡 2.6 GiB，直接从专家缓存里扣**。我们 `--max-seqs 16` × (`--spec-k`+1) 行
  正好跨在悬崖上，满窗 C4 不触发、16 用户档触发 ⇒ 高并发前先钉 `--spec-max-rows 63`（改贪心文本，走门禁）。
- **`--spec-row-cost` 默认 on**（草案行按"比填充行贵多少"计价）——正是 §54 Volta 多行打分教训的上游
  自动化版本，我们没关它；**不要**在深窗并发档上盲目关，关了等于让深度策略瞎猜行数成本。
- **`--mtp-ahead` / `--mtp-pipe-rows` 对我们不适用**：前提是"轮次之间没有别的东西跑（**no `--experts cache`**、
  单机、单遍在 gather 预算内)"，我们生产就是 `--experts cache` 多卡；且上游自述 GB10 上 −2\~8%。结案不测。

### 50.6 生产崩溃裁决 · 专家画像保存越界

- 现象：15:55 的 4 卡 boot 在关闭时 `legion-q35` 线程 panic
  （`src/residency/profile.rs:105`：`index out of bounds: len 25088, index 32413`）。
- 根因：`Drop for ExpertResidency` 把旧画像文件的 ranked 列表并进学习结果再写表；
  旧件由 `--loop` 运行写过（loop 把重复 pass 记成额外层，本例 65 层 × 512 专家 = 33,280 项），
  非 loop 运行的几何只有 49 层 ⇒ 越界。
- 归属：该 boot 跑的是 **旧二进制 `49229bb`**，早于修复 `9b5b032`（"loop profile merge indexed
  beyond the cache's layers"）。生产现役 `bin-b245` = `7265b72` **已含** layer 界守卫，
  16:00 boot 起 4 项请求全部正常、无 error/panic。
- 补刀（`fba9fa97`）：守卫只查了层界，**专家界仍未查**——同一越界在"跨模型复用画像"时还会发生；
  `to_bytes()` 现在按几何过滤 ranked（层、专家双界）后再写表，合并点同步补上专家界，
  并加回归单测 `pairs_outside_the_geometry_are_not_written`。
  画像文件是缓存种子、不进数值路径 ⇒ **bit 中性**，不需要重跑精度链。

### 50.7 DFlash2 前置票 (a) · 本机接受率的可执行 runbook（已核到源码与二进制）

结论先说：**这件事不需要 Legion 卡、不需要二开、1-2 小时就能出裁决**。上游实验本来就是
离线量尺 —— 引擎只负责吐 hidden-state taps，接受率由纯 torch 的草案参考实现算。

**能力核对（本机已具备）**

- `ac922-strata-nvfp4/src/core/verify.cpp:1062-1105`：`STRATA_TAP_FILE` 落
  `'STAP'` v1 头（`n_embd`、`n_taps`、tap 层表）+ 每行 `pos, token, n_taps × n_embd` float32，
  tap 内容正是**每层 4 条 HC 流的均值**（草案的训练量）。`STRATA_TAP_LAYERS` 默认 `5,15,25,35,45`。
- **硬约束**（`verify.cpp:1066-1068`）：`tap_whole = (lb_ == 0 && le_ == g.n_layers)`，
  否则 `tap_path` 被静默置空 ⇒ **层切分（多卡）下 dump 不会写**。所以取数必须单 verifier：
  单卡 + host-tier 流专家即可（NVFP4 权重不整包进 VRAM，这正是 strata 线的常态），
  且接受率是"权重×量化×文本"的属性，与部署卡数无关。
- 服务器现役二进制均含该路：`/data/work/ac922-strata-nvfp4/build/strata`、
  `/data/work/strata-nvfp4-src/build/strata`（`strings` 命中 `STRATA_TAP_FILE` /
  `--spec-oracle` / `--spec-follow`）。
- 草案件在机：`/data/models/LLM/dflash2`（1,206,140,008 B，`dflash_config` 与
  `refs/strata-nvfp4/tools/dflash2/dflash2_ref.py` 的 z-lab `DFlash2DraftModel` 移植对得上）。

**取数命令（Linux 化的 `run_one.ps1` "tap" 模式）**

```bash
# 夹具：真实续写的 token id 两段 —— <name>.first.ids（2 个 token 的种子）与 <name>.rest.ids
# 上游特意用 2-token prompt：native pack 的 spec 环不会从 1-token prompt 起步，
# 于是整段续写全部作为 oracle 草案被逐步 verify，每个 verified row 才留下一条 tap 记录。
STRATA_TAP_FILE=/data/work/dflash2/taps/<name>.bin \
  /data/work/ac922-strata-nvfp4/build/strata \
  --pack /data/work/strata-nvfp4.json --greedy \
  --expert-cache auto --prefill auto --kv int8 --max-context 4096 --vram-reserve-mib 700 \
  --spec 8 --spec-oracle <name>.rest.ids --spec-follow <name>.rest.ids \
  --max-new $(wc -w < <(tr ',' '\n' < <name>.rest.ids)) --tokens "$(cat <name>.first.ids)"
```

`--spec-oracle` + `--spec-follow` 的组合就是 teacher-forcing：草案被钉成真答案，
verify 环每步都跑满窗，taps 与文本一一对应。跑完 stderr 自述
`STRATA_TAP_FILE …: 5 taps of <n_embd> floats per row` 即成功。

**评估与判据**

1. `dflash2_ref.py` 载入 `/data/models/LLM/dflash2` + 从同一 GGUF 反量化 target 的 embedding/head
   （ppc64le torch 已在机），`test_port.py` 先跑一遍对 z-lab 原实现的 parity。
2. `run_all2.py` 逐 anchor 走 taps（可续跑），输出每锚点的选择正确率与 selector 置信度；
   `run_eval.py` 扫 block size（8 是 `dflash_config.block_size`）。
3. **判据（对齐 §50.3 的 5090 参考）**：本机 tok/round **≥2.5** ⇒ HC 中间层二开值得立项
   （上游 2.66 vs MTP 2.38）；**2.2-2.5** ⇒ 只在深窗/复述类流量上做，且必须与 `mw` 红利做减法；
   **<2.2** ⇒ 结案，把资源转回 §50.2 的配置票与 tier-TQ。
4. 顺带把 NVFP4 与 UD 各取一份 taps（同文本同窗）——量化是否改变草案可预测性，
   这是 §49 换权重后唯一没做过账的 MTP 侧影响。

**排期**：等 4 卡 MTP 配对收官、车道交还生产后，在 dev 卡（2 或 5）单独起 strata 做；
**不与 Legion 量尺同框**（CPU 与 C2C 带宽会互相污染）。
### 50.8 量尺口径修正 · `aggarm.py` 的档位标签不可信（12-08 配对期间发现）

两条独立缺陷，都影响"深窗聚合"历史账的**读法**（不影响趋势结论，但影响绝对档位）：

1. **字符系数偏深 +12.8%**：夹具按 `CPT = WIN × 3.6` 个字符生成，而该文本在本模型上是
   **3.191 字符/词元**。于是标着 `131072` 的臂实际灌进 **147,870** 词元（日志
   `request done prompt_tokens=147870` 坐实），标着 `262144` 的臂直接超出
   `ctx(262144) − max_tokens` ⇒ 引擎回 **HTTP 400**，**旧脚本从来没有真正测过 262K 满窗档**。
2. **内容种子不稳**：`TAG = abs(hash(LABEL)) % 100000`，而 CPython 的 `hash(str)` 每进程加盐
   ⇒ 同一 LABEL 复跑生成**不同文本**。后果有两层：A/B 臂之间悄悄混进了"异源路由"这个
   最大开放变量（正是 §50/解剖文档里"从未与行预算分离"的那个），以及 conv-tier 永不命中、
   每臂每档都要 40 分钟冷灌。

**新夹具 `eval/aggarm2.py`**（已入库并 `py_compile` 通过）：

- `AGG_SEED` 常量 ⇒ 跨臂、跨 boot **同 4 条前缀**，A/B 只剩引擎形；
- 先在同族短文上向服务端标定 chars/token，再按 `TARGET = WIN − DTOK − HEADROOM` 生成，
  warm 走非流式读 `usage.prompt_tokens` **自证偏差**（>0.5% 打 `CHECK`）；
- 同 seed + 同一 conv-tier ⇒ 第二臂起 warm 变复活（实测分钟级 vs 40 分钟），
  深窗配对从"每臂 50 分钟"降到"首臂 50 分钟、其余分钟级"。

**用法约束（此后一律适用）**：凡引用"131K / 262K 聚合"的历史数字，若出自 `aggarm.py`，
读作 **148K 档**；262K 满窗档视为**未测**，需以 `aggarm2.py` 重取。
本轮 `§50.5` 的 dev 波次用的是 `edge5.py`（`ptok=130768` vs depth 131072，差 304 为模板与问句），
**该夹具是精确的**，不受本节影响。

**262K 拒因已定位（20:20 复测）**：不是并发预算、不是显存，是**纯长度校验**——

```
HTTP 400 {"error":{"message":"prompt is 263754 tokens, the context is 262144",
                   "type":"invalid_request_error","code":"context_length_exceeded"}}
```

即 811,708 字符 = 263,754 词元 ⇒ **长文本真实 3.0777 字符/词元**，而短文探针给出 3.1011，
差 0.8%——正好把满窗顶出 2,610 个词元。这条 400 **不会进入 prefill**（127 ms 返回），
所以 `aggarm2.fit()` 直接解析报错里的词元数、一次反解出长文本比例再重投：
**零成本标定，且第一条成功的请求本身就是 warm0**。此后"满窗"由引擎自己盖章确认。

**同一轮还澄清了一次假崩溃**：调试时看到 `RemoteDisconnected` / `Connection refused`，
不是深 prefill 打死引擎——是上一臂的 `lane.sh 4 stop` 正常收尾与调试请求撞车
（`logs/legion-4-20261208-202002.log` 尾部只有车道自己的栈取证输出，无 panic 行）。
判据：真崩溃会在日志里留下 `panicked at` 或非零退出；这里没有。

**4 卡 control 基线（现产形 `--spec-depth-stop 65536`，147,870 深，暖前缀）**

| 并发 | 聚合 tg | 每流 tg | GB/token | dense 占比 | 设备读速率 | TTFT |
|---|---|---|---|---|---|---|
| C1 | 33.28 | 33.28 | 6.74 | 78% | 245 GB/s | 0.45 s |
| C2 | 61.31 | 30.67 / 30.64 | 6.75 | 78% | 426 GB/s | 0.37 s |
| C4 | **102.07** | 25.67 / 25.66 / 25.36 / 25.38 | 6.75 | 78% | 742 GB/s | 0.46-0.78 s |

**读数**：暖路是**近线性扩展**的（C2 每流只掉 8%、C4 掉 23%，聚合 3.07×），
此前"一条快道 30、其余 0.6-2"的塌方**只发生在冷深窗风暴窗口内**，与 §层2 的 `lend` 病根一致、
但暖路完全不受它影响 ⇒ 二开的靶子应是"冷风暴期让路"，不是"窗口本身批不动"。

### 50.9 4 卡配对首轮 · 深窗草案是"单流 +60% / 四流 −26%"的并发取舍

同机同形状，只差深窗草案路（`147,870` 暖前缀，`aggarm.py` 旧夹具，故含 §50.8 的异源缺陷）：

| 臂 | C1 | C2 | C4 聚合 | C4 每流 | GB/token | dense 占比 | expert_cache_mib |
|---|---|---|---|---|---|---|---|
| `control`（`--spec-depth-stop 65536`，现产形） | 33.28 | 61.31 | **102.07** | 25.4-25.7 | 6.75 | 78% | 7573 |
| `ds0mw`（`--spec-depth-stop 0 --mtp-window 32768`） | **53.22** | 66.75 | 75.75 | 18.6-19.1 | 4.11 | 71% | 7574 |

**这是本轮最大的单一发现，并且它推翻了"MTP 对长上下文无增益"的旧判断**：

- 旧判断来自两处**形状错配**的测量：dev 2 卡 24 层/卡（§50.1 的 −8%），以及现产形
  `--spec-depth-stop 65536` 本身——那道门**就是把深窗排除在草案路之外**，于是深窗永远只剩
  "付 MTP 头的成本、拿不到草案红利"。4 卡 12 层/卡 + 开门 + `--mtp-window` 收窄头的回看窗
  ⇒ 单流深窗 33.3 → 53.2（**+60%**，接受长度而非权重账：每流 GB/token 从 6.75 降到 4.11）。
- **代价在并发端**：C4 每流从 25.5 掉到 19.0，聚合 102 → 75.8（**−26%**）。机制是 verify 行数
  随并发乘算——4 条流各带自己的草案行，深窗 attention 与专家 gather 的行成本吃掉了单流红利
  （上游 help 的同款账："at large batches the drafts make the matrices degenerate"、
  `--spec-max-rows` 的 V100 64 行悬崖，见 §50.5）。
- **C2 是转折点**（61.3 → 66.8，+9%）：2 流仍以增益为主，3-4 流翻负。

**因此定档不能是全局一个形**，而应是"按并发带切草案深度"：

1. 立刻要补的量尺：`ds0mw + --spec-k 2`、`ds0mw + --spec-max-rows`（把 C4 的 verify 行数钉住）、
   `ds0mw + --spec-gate-cost-model off`（让成本模型自己收深度）——目标形状是
   **C1 ≥ 50 且 C4 ≥ 100**，即单流红利与并发地板同时拿到。
2. **前置纪律**：本轮三臂内容不同（§50.8 的盐值缺陷），C4 的 −26% 里有多少来自"异源路由"
   尚未分离 ⇒ 上述补测一律走 `eval/aggarm2.py`（同 seed、真满窗、复活形），脚本
   `eval/p4full.sh` 已备好，首臂冷灌、其余臂分钟级。
3. 现产形暂**不动**：`lane.env` 保持 `--spec-depth-stop 65536`，因为生产是多智能体并发场景，
   在 C4 回归未被排除前，+60% 单流不足以证明总账为正。

## §50.10 满窗 decode 崩溃根因（262144 · 4 卡 · bin-b245 · boot 20:21:58）

`logs/legion-4-20261208-202158.log:104-121` 是完整证据链，**满窗本身不崩，崩在预算**：

```
request done prompt_tokens=261184 seconds=535.29          # 满窗 prefill 成功, HTTP 200
ggml_backend_cuda_buffer_type_alloc_buffer: allocating 3431.11 MiB on device 0: cudaMalloc failed: out of memory
ggml_gallocr_reserve_n_impl: failed to allocate CUDA0 buffer of size 3597777664
WARN out of VRAM for a step's compute buffer: allocating it in unified memory stage=0 tokens=8192 need_mib=3431
INFO step compute buffer spills into host memory device=0 node=0 vram_mib=950 host_mib=2482 asked_mib=3431 keep_mib=512 free_mib=1463
CUDA error: out of memory ... in function alloc at third_party/ggml/src/ggml-cuda/ggml-cuda.cu:627
  cuMemCreate(&handle, reserve_size, &prop, 0)
```

**关键读法**：UM 兜底**成功了**（950 VRAM + 2482 host 已映射）；死的是它之后 ggml 的
**VMM 池**（`ggml_cuda_pool_vmm::alloc`，op 临时缓冲走 `ctx.pool()`）再要物理显存。

**预算账**（同日志 `memory plan` 行，MiB）：

| 卡 | weights | kv_vram | expert_cache | compute | other | free |
|---|---|---|---|---|---|---|
| CUDA0(stage0, +vision tower) | 1147 | 1744 | 7200 | 771 | 3238 | **2028** |
| CUDA1 | 1084 | 1729 | 8872 | 122 | 2295 | **1376** |
| CUDA2 | 1084 | 1729 | 8864 | 122 | 2313 | **1366** |
| CUDA3 | 1838 | 2252 | 7572 | 122 | 2321 | **1374** |

- load 期只量到 `step compute buffers tokens=512 prompt_mib=[223,228,228,228]`；而
  **8192-token 步的 buffer ≈ 228×8 ≈ 3431 MiB**（日志实测同值）。每卡 load 后只剩
  1.37-2.03 GiB ⇒ **8192 步在设计上必然溢出**：`--expert-cache-fill-prompt-room` 在 V100
  **默认开**（`lm.rs:6201`），cache 预算取 `cache_compute = compute − 2×measured_prompt`
  （`lm.rs:6208-6222`），把 prompt 余量整个吃进专家缓存。
- 溢出后 device0 剩 1463−950 = **513 MiB**，而 `SPILL_KEEPS_FREE = 512 MiB`
  （`residency/cuda/spill.rs:20`，硬编码），`CACHE_RESERVE = 1 GiB`
  （`residency/mod.rs:257`）此时早已被 KV/VMM 占走 ⇒ VMM 池一次增长即 abort。

**三条结论**

1. **与 NVFP4 无关**：这是 VRAM **超额认购**（expert cache / step spill / ggml VMM 池三者
   都按"剩余全拿"设计），UD 线同形同崩。之前把满窗崩溃记在"NVFP4 反量化税"上是错的。
2. **最小崩溃形 = 一条满窗 resident + 一个 8192-token prompt 步**。4 条同刻冷入几乎必崩
   （第 1 条 prefill 完就是最紧时刻），这解释了"偶发"。
3. 修必须在**预算层**留出 3.4 GiB 级步余量；指望 UM 兜底是自相矛盾的方案——兜底自己就是
   第二次挤爆的来源。

**候选与先验代价**（按"留出预算"的大小）

| 票 | 机制 | 预期代价 |
|---|---|---|
| `--expert-cache-reserve-mib 3584` | cache 预算 −2.5 GiB/卡 ⇒ 8192 步不再溢出 | slots −31%，深窗 host 读专家增多 |
| `--max-batch-tokens 4096` | 峰值步 buffer 3431→~1750 MiB（QSA indexer 每步本就最多打 4096 词元，"the same output"） | MoE 每步读全部路由专家，**小步摊薄变差** ⇒ PP 风险（旧账 `ac922-aggregate-tg-configmap.md:15` 的 4096 从未裁决，本轮同框量 PP） |
| `--no-expert-cache-fill-prompt-room` | 把 prompt 余量还给预算，prompt buffer 留在 VRAM | slots 同上量级 |
| `--prefill-slots 1` / 降 `--resident-window-budget` | 只降"深窗 resident 与大步共存"的概率 | 不治 1 条满窗 + 1 次大步的最小形 |

**量具**（本轮新增，可复用为固定回归件）

- `eval/oombudget.py`：逐条灌满窗，每级记每卡**显存谷值**、spill/abort 计数、`ptok` 与真实
  chars/token 自证、Ck 聚合 tg 与每流 tg。判据 = 崩溃发生在第几条满窗。
- `eval/oomladder.sh <prod|mb4096|res2048|nofill>`：起在 **8099 + 127.0.0.1**（生产够不到），
  lane 副本 `lane-oom-<arm>.env`，共享 conv-tier `/data/cache/conv-tier-p4full`
  ⇒ 首臂冷灌、其余臂复活，单臂分钟级。

## §50.11 DFlash2 在 Legion 侧的支持面（纠正 §50.3 的"必须二开"判定）

复核 `src/spec/dflash.rs`（bin-b245 现役树）后，**§50.3 与 §50.3b 的结论都要改向**：
DFlash2 在 **Legion 线本身就是原生机制**，不需要移植，也不需要 HC 中间层二开。

- **入口**：`--spec dflash --spec-draft <checkpoint>`（`--spec` 取值表含
  `dflash`/`dspark`）。工件两种都吃：**llama.cpp `dflash` 架构的 GGUF（任意量化）** 和
  **HF 目录（`config.json` + safetensors，F32/F16/BF16）**。
- **DFlash 2 自动识别**：`dflash.rs:52-55` —— `DFlash2DraftModel` 的 config（或 GGUF 的
  `dflash.conv_kernel_size`）置 `cfg.v2`，**同一个 `--spec dflash` 就跑**，"It always runs
  the whole block"。
- **我们手上的件就是给它用的**：`/data/models/LLM/dflash2/config.json` 自述
  `architectures=["DFlash2DraftModel"]`、`num_target_layers=48`、
  `dflash_config.target_layer_ids=[5,15,25,35,45]`、`vocab_size=248320`、`block_size=8`、
  `selector_rank/top_k=256/16`、`max_position_embeddings=262144` ⇒ 与 Flash-Next
  （48 层 + 1 头、248320 词表）**逐字段对上**，无需转换、无需打包。
- **`hc_` 拒收名单是误解**（§50.3 据此判"必须二开"）：`OTHER_NETWORKS`
  （`dflash.rs:365-371`）筛的是**草案网络自己**的变体张量（Gemma 式 norm、HC 式 drafter、
  LiLiCorr），不是"目标模型有 hyper-connection 就抽不出中间层"。目标侧每步把隐状态交给
  drafter，并有 `target_layers >= target.n_layer` 的显式校验（`dflash.rs:385`、`:1336`）。
  模块文档还写明 drafter 的 **convolutions 与 candidate selector**（即 DFlash 2 的两件特征）
  是已实现路径。
- **深窗的结构性优势（本票真正的卖点）**：`--spec-draft-window`（默认 4096）是**每条序列的
  位置环形缓存**，原文 "a very long sequence keeps only its newest context for drafting"
  ⇒ 一次草案 pass 的成本与上下文长度**无关**。对照 MTP 头默认 attend 全部位置——这正是
  §50.5 里 `--mtp-window 32768` 才买到 +3.3% 的原因。**262144 满窗档 DFlash2 应先验优于 MTP**。
- **反面证据同样在文档里**（不许只报好消息）：同模块 "Known result" 记录本机上以 Nemotron
  为目标时 DFlash 接受率仅 15-30%、**decode 反而变慢**（一个 block pass 赢不回成本）。
  ⇒ 判据沿用 §50.7：`tok/round ≥ 2.5` 为强正，且**必须并发同测**（§50.9 已证明深窗草案的
  红利会在 C4 被 verify 行成本吃掉，DFlash 的 block=8 会把这笔账放大 8 倍）。
- **配套的现成旋钮**（都作用于 DFlash）：`--spec-draft-weights q8_0|q4`（load 期降草案权重，
  文档给 z-lab 27B-DFlash2 3.3→1.75 GB/pass）、`--spec-draft-vocab 65536`（借目标头时只打前
  N 行，官方 Recommended 值）、`--spec-draft-lm-head q4`（默认 `auto` 在独显 V100 上是
  `model`）、`--spec-draft-batched-attn`（DFlash 2 多序列一次 pass，opt-in）。
- **VRAM 记账警告**：drafter 1.2 GB BF16 + 每序列 4096 位置环形 KV 要落在卡上，而 §50.10
  刚证明 4 卡形**没有余量**。⇒ DFlash2 冒烟必须在 OOM 修好之后，且启动自述要看
  `VRAM after load free_mib`，否则会把崩溃形从"大步溢出"换成"草案件溢出"。

**推进顺序（不改）**：先解 §50.10 预算崩溃 → dev 冒烟 `--spec dflash`（验 `--pipeline-groups`
相容性）→ 接受率 `tok/round` → 深窗 tg 配对 vs MTP → 胜出再谈生产定档。

### 50.10b 容量阶梯实测 · 4 条真满窗串行**全部可用**，崩溃的最小形是"两条深窗并行冷灌"

`eval/oomladder.sh prod`（生产形逐字，端口 8099，`oombudget.py` 逐条串行灌满窗，
`AGG_SEED=20261208` 同前缀）：

| 阶段 | ptok | wall(s) | 聚合 tg | 每流 tg | TTFT(s) | 每卡最低空闲 (CUDA0/1/3/4) | spill | OOM |
|---|---|---|---|---|---|---|---|---|
| warm0 冷灌 | 261,372 | **484.5** | — | — | — | 2275/1620/1608/1406 | 0 | 0 |
| **C1** | 261,372 | 7.6 | 26.4 | 29.19 | 0.70 | 2254/1598/1594/1390 | 0 | 0 |
| warm1 冷灌 | 261,959 | 563.2 | — | — | — | 2254/1620→1386 | 0 | 0 |
| **C2** | — | 9.1 | **42.65** | 24.74 / 22.58 | — | 2228/…/1374 | 0 | 0 |
| warm2 冷灌 | 261,959 | 576.6 | — | — | — | 2228/…/1374 | 0 | 0 |
| **C3** | — | 12.0 | **47.66** | 19.72 / 23.87 / 18.23 | — | 2224/…/1354 | 0 | 0 |
| warm3 冷灌 | 261,959 | 574.6 | — | — | — | 2220/…/1350 | 0 | 0 |
| **C4** | — | 14.1 | **53.93** | 16.57 / 19.67 / 21.57 / 16.64 | 0.94-5.40 | 2220/…/1350 | **0** | **0** |

**四条硬事实**

1. **深度是真满窗**：`ptok 261,372 / 261,959` vs 目标 261,920 ⇒ 误差 **0.015-0.209%**
   （`aggarm2.py` 的按 400 报错文本反解 ratio 生效，长文 3.0774 字符/词元）。
2. **4×262144 串行进入完全可用**：零 `spills into host memory`、零 `cudaMalloc/ cuMemCreate`
   失败、引擎全程 `alive: ok`。
3. **显存不是满窗并发的瓶颈**：四条满窗把每卡空闲从 1406 只压到 **1350 MiB**
   （每窗 ~15-19 MiB），因为 KV 走 host tier（`--kv-host-tokens 1179648` ≈ 4.5 窗）。
   ⇒ §50.10 的"深窗装不下"推测**被证伪**：崩的是**步形状**，不是**窗口容量**。
4. **并发是次线性的但不是塌方**：C1→C4 聚合 26.4→53.9（**2.04×/4 流**），每流
   29.2→16.6-21.6。对照 §50.9 的 147K 形（C1 33.3 / C4 102.1）**这一档聚合更低**，
   差在深度（262K 的 KV 全在 host tier 流式）与草案关断（现产形 `--spec-depth-stop 65536`）。

**崩溃的最小形（与 §50.10 合读）**

- 20:21 那一次（`aggarm2.py` 4 条**并行**冷灌）里 `need_mib=3431 tokens=8192`：**8192 词元的
  步只在两条 prefill 合并时成形**（`--prefill-slots 2 × --prefill-chunk 4096 ≤ --max-batch-tokens 8192`）。
  串行阶梯里最大步是 4096（日志 `chunk_tokens=[4096]`），该形状**从未申请 3431 MiB**，
  故 spill=0。
- ⇒ **修复位 = 不再让两条深窗的 chunk 并进同一步**。两条等价途径：
  `--prefill-slots 1`（**不动**缓存预算）或 `--max-batch-tokens 4096`（同时砍掉合法的
  8192 大批，且 4096 步在 CUDA1-3 的 1367 MiB 空闲下**仍会溢出** ~350 MiB）。
  ⇒ 优先前者。
- **PP 预测**（待 `oom-ps1` 证）：专家扫表成本按 **micro-chunk**（`--long-pipeline-micro 1024`）
  计，不按步计；`slots 1` 只是每步少喂一个 chunk，**每词元字节数不变** ⇒ 风暴墙钟应基本不变。
  实测判据：`oom-ps1` 的 storm 三条 `walls` 之和 ≈ 串行 484+563+577+575 的对应量级，
  且不出现 `tokens=8192` 的 WARN。
- **质量口径**：`--prefill-slots` 改批次形状（help 自述 "Batches change, so greedy text can
  differ"）⇒ **非 bitwise**，晋升前必走 det×3 + divprobe + NIAH（既有三门禁纪律）。

## §50.12 "MTP 对长上下文无增益"是**门限溯源错误**，不是模型性质

三个草案门限互相作用，生产形里只有第一个是我们自己加的，而它的出处**不是这台机器**：

| 门 | 上游默认 | 我们生产 | 出处与问题 |
|---|---|---|---|
| `--spec-depth-stop` | **0**（不设深度门） | **65536** | 抄自 `--help` 自述的 AC922 实测："MTP measured about +5-7% at 1-8K and about **−2-3% at 32-131K** decode on a **2-GPU** layer split"。4 卡从未重裁；§50.9 在 4 卡 147K 量到 **C1 +60%** ⇒ 门的方向在 4 卡是**错的**（每卡 12 层、micro 与带宽账都变了）。 |
| `--spec-max-batch` | **8** | 未设（=8） | ≥8 条解码序列直接停草案。多智能体满载档正好压在这条线上。 |
| `--spec-gate-cost-model` | 4 卡形为 **on**（例外只在 **2 卡** V100 层切分 + 专家缓存 + `--spec-max-batch ≤ 8` 时默认 off） | 未设 | 原文对 4 卡的判词是 "(4x V100: no gain)"，同样来自 §50.9 之前的旧臂，且**没和 depth-stop=0 组合测过**。 |

**上游已有我们想要的机制，不必二开**：`src/spec/depth.rs`（#280 MTP / #521 block drafters）
按 `sum_i G_i(k) / (V(b(1+k)) + D(b)·k)` 逐步最大化"批内每毫秒词元"，其中

- `V(r)` = 目标模型 `r` 行 verify 步的实测耗时，`D(b)` = 一遍草案在 `b` 条序列上的实测耗时，
  两者都是**在线指数平均** ⇒ 并发带自动决定深度，不需要我们手工切档；
- 成本**按上下文分桶**（`set_context`：<4K，之后按 2 倍分桶）⇒ 深窗的高 verify 成本不会
  污染浅窗档位（这正是 §50.9 想要的"按并发带切草案深度"）；
- `PROBE_EVERY` 周期性试邻档以保持测量新鲜，`HYSTERESIS` 防形状抖动，深度**升一步/降到底**；
- `--spec-row-cost`（#836）把"draft 行比 padding 行贵"的斜率计入下一步决策。

**所以正确的实验不是"扫 depth-stop"，而是让成本模型在深窗带真能出手**：

| 臂 | 形状 | 想证的事 |
|---|---|---|
| X1 | `--prefill-slots 1 --spec-depth-stop 0 --mtp-window 32768` | 开门+收窗：真满窗 C1 是否复现 §50.9 的单流红利（262K 档基线 29.96 ⇒ 目标 ≥45） |
| X2 | X1 + `--spec-max-rows 6` | **一个旗标实现并发带**：C1 允许 k≤5、C2 k≤2、C4 收到 ≈1 行/序列 ⇒ 用行预算把 C4 的 verify 乘算按住在门口，同时保住单流红利 |
| X3 | X1 + `--spec-max-rows 8 --spec-gate-cost-model false` | 放开 8 行门让成本模型自选；`--spec-max-rows 8` 只挡 V100 的 64 行 cuBLAS-F16 悬崖（2.6 GiB/卡，§50.x 已立案） |

**验收线沿用 §50.9**：真满窗 **C1 ≥ 45 且 C4 ≥ 55**（串行阶梯基线 = 29.96 / 53.93），
且 greedy sha 与内容锚点过三门禁。三臂都走同一 conv-tier、同 `AGG_SEED=81234567`
⇒ **首臂之后全部复活形**，单臂分钟级。

## §50.13 `--prefill-slots 1` 结案满窗崩溃 + X1 深窗草案开门（2026-12-08 22:55-，bin-b245，8099 纯净通道）

### 修复臂验收（`eval/oomladder.sh ps1`，`OOM_PARALLEL=1`，`AGG_SEED=81234567`）

boot 自述与生产形逐字一致（`--prefill-slots 1` 经 last-wins dedupe 覆盖脚本默认 2）：

```
expert cache layers=49 slots=12379 gib=31.877
VRAM after load used_mib=[13334, 13992, 13990, 13982] free_mib=[2025, 1367, 1369, 1377]
```

| 阶段 | 结果 | 对照 |
|---|---|---|
| warm0 冷灌 | ptok 261,389 / **478.9 s** / depth_err 0.203% | 生产形 484.5 s ⇒ **PP −1.2%（未劣化）** |
| C1 | 单流 **29.96**，agg 28.1，ttft 0.42 | 生产形 29.19 / 26.4 |
| **storm（3 条满窗并行冷灌）** | walls **1666.0 / 1112.2 / 557.3 s**，ptok 全 261,955，`err=[null,null,null]`，每卡最低空闲 2258/1582/1592/1388，**spill 0 / OOM 0 / alive ok** | 生产形同刻 = `cudaMalloc failed 3431 MiB` → VMM `cuMemCreate` OOM 崩溃 |
| C4（storm 后热态） | **agg 54.15**，每流 21.24/16.69/16.71/22.18 | 串行阶梯 53.93 |

机制：`--prefill-slots 1` 使任何时刻只有一个 prompt 占 micro-chunk，步形状最大 `chunk_tokens=[4096]`
（日志实证），8192-token 步永不形成 ⇒ 3431 MiB 的 compute-buffer 申请从未发生，`WARN tokens=8192 need_mib=3431`
计数 = 0。并行冷灌退化为**准入排队**（`admission waited queue_ms=557264`），三条各自 557 s 冷灌，
这是"串行不崩"的直接产物，不是新增降级。

代价账（诚实记）：storm 三条的完成时间是串行的（557/1112/1666），而非并行共享。但生产形在这一 shape
**根本跑不完**（崩），所以没有可损的并行度；且第 2、3 条的等待发生在 prefill 阶段、不占用 decode 带。

### X1 臂（`--prefill-slots 1 --spec-depth-stop 0 --mtp-window 32768`，复活形阶梯）

同一 conv-tier（`/data/cache/conv-tier-p4full`）、同 `AGG_SEED` ⇒ 四条满窗全部走 **revive**
（`warm* wall=3.7-3.8 s`，`depth_err_pct=0.013`，即冷层读回与冷灌数值一致到 0.013%）：

| 档 | X1 每流 tg | X1 agg | 生产形（冷建阶梯）每流 | Δ每流中位 |
|---|---|---|---|---|
| C1 | **35.77** | 20.85 | 29.19 | **+22.5%** |
| C2 | 28.99 / 28.31 | 33.11 | 24.74 / 22.58 | **+21.4%** |
| C3 | 23.93 / 23.53 / 24.16 | 39.39 | 19.72 / 23.87 / 18.23 | **+20.5%** |
| C4 | 21.75 / 24.62 / 24.30 / 21.39 | 48.57 | 16.57 / 19.67 / 21.57 / 16.64 | **+28.4%** |

每卡最低空闲反而**上升**（1756-2436 vs 生产形 1350-2220 MiB）：`--mtp-window 32768` 收小草案注意力窗，
草案 KV 不再随上下文线性吃 VRAM。**0 spill / 0 OOM 全档**。

两个未闭合口径，必须在晋升前清掉：

1. **形不对齐**：生产形基线（§50.10b）是**冷建阶梯**（每条现灌现测），X1 是**复活形**。
   `ps1` 臂当时走了 `OOM_PARALLEL` 分支、没留下复活形的 C2/C3 ⇒ 已挂 `eval/chain2.sh` 补跑
   `ps1s`（同 seed 同 tier 的串行复活阶梯）作为严格同形对照。
2. **agg 与每流背离**：X1 的 `agg_tg` 在 C1/C4 低于基线，但 `per_stream` 全面高 20%+。
   差异全在分母——X1 的 ttft 是 4-7 s（新 boot 的 4 条 hydrate 排队），基线是 0.3-5.4 s。
   `agg_tg = 总词元/墙钟` 把 revive 等待算进了解码档，所以**在 revive 形定型前，
   每流 tg 与 wall-中位才是判据，agg 只作旁证**。这条与 §430 的量尺纪律同源。

### 下一步（已挂链，自动接力）

`eval/chain1.sh`：X2 = X1 + `--spec-max-rows 6`（一个旗标实现"按并发带切草案深度"）→
X3 = X1 + `--spec-max-rows 8 --spec-gate-cost-model false` → p2 = `LEGION_LONG_MICRO=4096`（PP 单变量）→
p5 = 去 `--prefill-keep-cache 0` + `--max-batch-tokens 4096` + `--expert-cache-reserve-mib 2048`；
`eval/chain2.sh`：chain1 收工后补 `ps1s` 同形对照。

晋升候选（待对照闭合 + 三门禁）：`lane.env` 加 `--prefill-slots 1`，草案门形按 X1/X2/X3 胜者。

### 50.13b 草案门三臂定量（23:34-23:38，同 boot 形状、同 tier、同 seed，全部 revive 形）

| 臂 | 额外旗标 | C1 每流 | C2 每流 | C3 每流 | C4 每流 | C4 agg | OOM/spill |
|---|---|---|---|---|---|---|---|
| ps1 | —（草案门维持 `depth-stop 65536`） | 29.96 | 24.74 / 22.58† | 19.72/23.87/18.23† | 16.57-21.57 | 53.93† | 0 |
| X1 | `depth-stop 0 --mtp-window 32768` | **35.77** | 28.99 / 28.31 | 23.93/23.53/24.16 | 21.39-24.62 | 48.57 | 0 |
| X2 | X1 + `--spec-max-rows 6` | **44.92** | 33.57 / 34.12 | 23.18/25.44/25.99 | 21.12-22.92 | 49.89 | 0 |
| X3 | X1 + `--spec-max-rows 8 --spec-gate-cost-model false` | 44.15 | 33.23 / 33.18 | 23.77/25.43/23.61 | **23.45-28.67** | **53.03** | 0 |

† = §50.10b 冷建阶梯形（非同形对照，由 `eval/chain2.sh` 的 `ps1s` 补齐）。

**读数**

- 门的方向在 4 卡确实反了：`depth-stop 65536` 在 262K 档直接关掉草案 ⇒ X1 开门 = **C1 +19%**；
  再收 `--mtp-window 32768`（草案 KV 不随上下文线性吃 VRAM）⇒ **每卡最低空闲反而 +380~500 MiB**。
- **C1 的甜点在"允许深草案"**：X2/X3 把单流推到 44.15-44.92（**+47~50%** vs 65536 门），
  与 §50.9 在 147K 量到的 +60% 同量级 ⇒ "MTP 长上下文无增益"正式结案为**门限溯源错误**。
- **C4 的甜点在"让成本模型自由选行"**：X3（rows≤8 + cost-model off）拿到每流 23.45-28.67 / agg 53.03，
  比 X2（rows≤6）高 **+19%**。X2 在 C1 领先 0.8 个点、在 C4 落后 4 个点 ⇒ **成本模型自己选比人工行预算好**，
  与 §50.12 对 `src/spec/depth.rs` 的判读一致。
- 三臂全部 0 spill / 0 OOM，`depth_err_pct=0.013`（冷层读回与冷灌同前缀误差，说明 revive 数值路径稳定）。

**晋升候选 = `--prefill-slots 1` + X3 草案门形**，待 `ps1s` 同形对照 + 三门禁。

### 50.13c 聚合塌方的归因收窄：已观测 boot 里 `veto_shape` 100% 是串行负载，`lend` 未裁决（引擎自带计数器）

Legion 侧本就有比"看 tg 猜机制"更硬的尺：`src/engine/lm/pipe.rs:169-245` 的 `FormationBill`
（`LEGION_DEBUG_STEP_TIMING=1` 下每秒一条 `decode window formation`）。它的语义在源码注释里写死了：

- `single_seq_steps` = "steps that waited on a **single** sequence: there was nothing there to group"
  （负载本身串行，配置无从改善）；
- `subgroup_steps` = "≥2 条待解码但 shape 规则仍拒绝成组（`groups_of` < 2）：**唯一能被配置改动修好的 shape 情况**"；
- `veto_lend` / `veto_cache` / `veto_geometry` 分别对应 worker 借出、缓存借出、executor 几何三类否决。

对有账的三个 boot 求和：

| boot | bills | veto_shape | single_seq_steps | subgroup | veto_lend | veto_cache | veto_geometry | formed | `max_decoding` 峰值 |
|---|---|---|---|---|---|---|---|---|---|
| `141533`（4 卡） | 25 | 545 | **545** | 0 | 0 | 0 | 0 | 0 | 1 |
| `190334`（4 卡） | 25 | 631 | **631** | 0 | 0 | 0 | 0 | 1 | 2 |
| `184951`（6 卡） | 137 | 3692 | **3692** | 0 | 0 | 0 | 0 | 0 | 1 |

**三行里 `veto_shape` 与 `single_seq_steps` 逐字相等，且 `subgroup_steps=0`**：
按源码定义，这些"没成窗"的步**全部是同一时刻只有一条序列在解码**，不是调度器拒绝成组。

**但这三行不足以否证 `lend` 假设，口径必须收窄**（自查）：

- `PipeVeto::CacheLent` 在 Legion 是**真实代码路径**（`src/model/core/exec/pipe.rs:170-171`
  "The expert cache is lent to a long prompt: a group's step would swap inside the round"，
  由 `can_pipe` 返回、`engine/lm/pipe.rs:217` 记账）——它没计数，只说明这三个 boot 里没有
  "长 prompt 正在借专家缓存 **且同时有 ≥2 条序列在等解码**"的叠合时刻。
- 而那三个 boot 都**不是**出问题的那一轮：真正塌方的 15:18 生产 boot（n=34）**step timing 未开**
  （`grep -c "decode window formation"` = 0），等于对事故本身零证据。
- 所以正确的表述是：**shape 否决在已观测的 boot 里 100% 归因于串行负载，`subgroup_steps=0`
  排除了 `--pipeline-min-group` 这类配置性 shape 病**；`lend` 仍未裁决，需要定向复现。

所以此前那句"`lend`（`lm.rs:7903`）把专家 VRAM 借给 KV ⇒ `can` 恒假 ⇒ 轮转窗起不来 ⇒
其余流沦为 rider"在 **Legion 上不成立**（那是 Strata 侧机制的直接搬用）。真正的机制是：

1. **冷 prefill 独占引擎步**：NVFP4 满窗一条 `prefill_model_gb=38083 / 557 s`
   （**145.7 MB/token**，UD 侧同口径 ~24-30 MB/token），4 条并发冷入即 ~2200 s 的 prefill 独占；
   这期间其他序列的 `request done` 前根本没有解码步可分——所以观测到 "0.6-2 tg"。
2. **准入排队**：`admission waited queue_ms=557264`（§50.13 storm 实测，每满窗 revive 都要过这道门）。
3. 解码窗本身**在稳态下没问题**：X3 的 C4 `formed` 正常、`max_decoding=4`、每流 23.45-28.67。

**判别实验（D 臂，必须在 step timing 开启下复现塌方形）**：3 条已复活的满窗流持续解码，
中途注入第 4 条**冷**满窗 prefill，读风暴窗内的 `veto_prefilling` vs `veto_cache`/`veto_lend` 配比
+ 三条热流的每步 tg。若 `veto_prefilling` 吃掉绝大多数 ⇒ 病在 prefill 独占（层0 整形 + PP 字节账）；
若 `veto_cache`/`veto_lend` 起量 ⇒ `lend` 假设复活，且这次有带计数的证据支撑那个 3-5 天补丁。

**执行路径 v2 的重排**（原"层2 = 聚合乘算的唯一把手，3-5 天 Rust 调度补丁"**从立即排程降为待 D 臂裁决**）：

- 层2（`micro_for` / rider 交错 / `lend` step-cap）**先不做**：已观测数据里它没有落点，
  等 D 臂给出带计数的风暴窗归因再定。
- **把手换到 PP 字节账**：把 145.7 MB/token 压向 UD 量级，是聚合与崩溃的共同上游。
  正在测的两臂正打这里——`p2` = `LEGION_LONG_MICRO` 1024→4096（少 4× 扫表），
  `p5` = 去掉 `--prefill-keep-cache 0`（prompt 不再把专家缓存全借走，每 chunk 只拷未缓存专家）。
- 层0 其余项（`--deterministic-gather-ms`、`--resident-window-starve`）继续按原计划，
  它们的作用点（错峰/准入）正是上面 1、2 两条。

### 50.13d lane 考古：`--prefill-keep-cache 0` 是 f13 抄来的、没在 NVFP4 满窗上定档过

读 `/data/work/legion/lane.env` 的采纳注释，三个旗标的出身完全不同，直接影响本轮解读：

| 旗标 | lane 现值 | 出身 | 是否在 NVFP4 满窗上定过档 |
|---|---|---|---|
| `--long-pipeline-micro` | 1024（`lane.env:96` 覆盖掉 4096） | SS453 采纳 4096（风暴 −56%、深窗 tg +69%）→ SS458.1 **回滚**："4096 dying in the unified-memory spill path at n=1" | 是（UD/hol 线）。**b245 + NVFP4 从未重测** ⇒ 本轮 p2 补测：micro 4096 = **530.0 s / 145.3 MB-per-token / 专家槽 12379→12188**，比 1024 基线（484.5 s）**劣化 9.4%**，字节账一动不动。回滚结论在新 bin 上**依然成立**，且现在拿到了机制解释：micro 不改"每词元扫表"这件事，只改每步的 compute-buffer 尺寸（挤掉专家槽）。 |
| `--prefill-slots` | 2（`lane.env:108`，12-03 采纳，注释称"4×261,639 同窗 errs null"） | 12-03 在 UD/hol 线上认证 | **否**。b245+NVFP4 同形状直接 OOM（§50.10）⇒ 这就是"以前好好的现在崩了"的答案：**认证随 bin/量化线漂移**，不是并发数错了。 |
| `--prefill-keep-cache` | **0**（`lane.env:146`） | 注释逐字："**f13 nvf arm shape (verbatim from eval/f13.sh mkarm)**" | **否**——它是 12-07 切 NVFP4 时整条抄 f13 脚本的形状，从未作为独立变量在 4 卡满窗上配对比过。 |

`--prefill-peer-stage` 另有旧账（`lane.env:30`）："earned nothing measurable: dropped from the shape of record"，
而同批的 `--expert-peer-fetch` 单独复现了全部风暴红利（481.9 vs 482.9 s）——**风暴是 decode-bound 不是 admission 链路瓶颈**。
拓扑侧记一笔事实，供后续 NUMA 票用：`nvidia-smi topo -m` 显示 GPU **0/1/2 在 NUMA node 0**（CPU 0-87）、
**3/4/5 在 node 8**（CPU 88-175），组内 NV2、跨组 SYS ⇒ 4 卡道 0,1,3,4 是"每 node 两张、各自 NVLink 成对"。

**已排入的判别臂**（`eval/pparm.sh` + `eval/chain4.sh`，全部单窗冷灌即量尺，读 `prefill_model_gb / prompt_tokens`）：

- `p3` = 去掉 `--prefill-keep-cache 0`（回到"每层保留 load 期实测余量"的默认），其余逐字不变 ⇒ **纯测 keep0 是否就是 145 MB/token 的来源**。
  源码侧的依据：`serve.rs:455-462` "Whole layers' slots up to this size stay filled, and those layers copy **only the experts they do not hold** for each prompt chunk"，
  即 keep>0 时按 miss 流送（与 Strata-AC922 `a3dfde7` 同法），keep=0 时整层腾空、每 chunk 重拷。
- `p1` = `--prefill-keep-cache 4096`（定量档）。
- `pA` = 加 `--long-dataflow-async`（`serve.rs:1566-1572` 自述 "**Same kernels and bytes, same outputs**"、
  "use it for long prompts over 3-4 GPUs"、默认 off）⇒ **位中性**，正打"同一时刻只一张卡在算"，此前从未在本机测过。
- `pB` = p3 + pA（若两者各自成立，看是否同向）。
- `d1` = X3 形状 + 空 tier + `LEGION_DEBUG_STEP_TIMING=1` 跑 `eval/coldstorm.py 262144 4`，
  事后读同一 boot 的 `FormationBill` 配比 ⇒ 裁决 `lend`（`PipeVeto::CacheLent`，`exec/pipe.rs:170-171`）
  在真风暴里到底计不计数。

注意 p3/p1 是**非 bitwise**（keep 改了 prompt 结束时缓存里留着什么，`serve.rs:465-467` 明说 "Greedy outputs differ from 0's"），
胜者必须走三门禁；pA 按文档位中性，仍按纪律补 det×3 快门。

### 50.13e **机制突破**：长 prompt 整层借走专家缓存是 V100 的**默认行为**，且一个旗标就能关

`src/engine/lm.rs:6201` 与其上方注释（逐字）：

```rust
// `--expert-cache-fill-prompt-room`: the prompt steps' room goes to the cache where
// their buffers can spill into host memory. The default on V100s (an AC922) and a GH200,
// ... prompts of 2K and more lend the cache whole, so only short ones' buffers may spill;
// ~120 more slots on a 24 GB card.
let fill_prompt_room = cfg.residency.fills_prompt_room(spill_default || tier_whole);
```

`fills_prompt_room`（`residency/mod.rs:496-498`）= `self.fill_prompt_room.unwrap_or(spill_default)`，
而 `spill_default` 在 V100 上为真（UM spill 路径可用）。⇒ **我们不设任何旗标时，
2K 以上的 prompt 就把专家缓存整层借走**。借走之后的两个后果正好对上此前两份观测：

1. **PP 字节账**：`cache_compute = compute − 2 × measured_prompt`（`lm.rs:6207-6212`）在 load 期就
   把每个 stage 的专家槽按"两倍 prompt compute 需求"扣掉 ⇒ 深窗 prefill 期间几乎无命中 ⇒
   每词元重流专家，量到的 `prefill_model_gb 38083 / 261372 tok = **145.7 MB/token**`（UD 同口径 ~24-30）。
   p5 实测给的是**旁证而非解药**：同时改三处（去 keep0 + `--max-batch-tokens 4096` +
   `--expert-cache-reserve-mib 2048`）后 `slots 12379→10775 (−13%)`、`prefill_model_gb 37360`
   （**142.9 MB/token，仅 −1.9%**）、wall 467-545 s（**未优于 484.5 基线**）——
   说明 `--prefill-keep-cache` 这条路径**被 `fill_prompt_room` 架空**：先扣容量，再谈"保留多少 GiB"没有意义。
2. **`PipeVeto::CacheLent`**（`src/model/core/exec/pipe.rs:170-171`："The expert cache is lent to a
   long prompt: a group's step would swap inside the round"）——**这正是"深窗期别的流成 rider"的闸门**。
   只要 lend 生效，piped/grouped decode 窗直接被否。

于是此前分层的两处修正：

- **层2 的"病根"名字是对的，形态是错的**：不需要写 `micro_for` / 窗间轮转的 Rust 补丁，
  现成的 `--no-expert-cache-fill-prompt-room`（`serve.rs:322`，`conflicts_with` 正向旗）就是开关。
- **旧案要重开**：`lane.env:91-94` 记 SS458.1 "the control **4096** + `--no-expert-cache-fill-prompt-room`
  … still spilled 10 times and returned 500 on a truly cold 261,893-token prompt"——那是
  **micro=4096 捆绑臂**的失败，不是 nofill 单变量的失败。现在 micro 定档回到 1024，
  nofill 必须在认证形状上单独重裁。

**已挂链的干净臂**（`eval/pparm2.sh`，独立 tier `conv-tier-pp2`，单窗冷灌即量尺，链在 chain5）：

| 臂 | 相对生产形 | 要证的事 |
|---|---|---|
| pC | `+ --no-expert-cache-fill-prompt-room` | lend 是否就是 145 MB/token 的来源（PP 与 spill 双读数） |
| pF | pC `+ --long-dataflow-async` | 位中性 async 与 lend 关闭是否同向（async 自述 "same kernels and bytes, same outputs"） |
| pE | pC `+ --prefill-keep-cache 4096` | 容量回来后定量 keep 才有意义 |
| pD | pC `+ X3 草案门形 + --prefill-slots 1` | **晋升候选完整形**：PP + C1 + C4 三读数 |

判据：**pC 的 `prefill_model_gb/prompt_tokens` 若从 145 掉到 ≤80 MB/token 且 spill 不增 ⇒ 主矛盾定案**；
随后 pD 与 X3 配对，过三门禁即可晋升。

### 50.13f 同形对照闭合（`ps1s`，00:00:32）：X3 在真满窗上 C1 +52%、C4 聚合 +10.5%

`eval/chain2.sh` 把 `ps1` 以**串行阶梯（复活形）**重跑一遍，四臂现在完全同形
（同 seed 81234567、同 `conv-tier-p4full`、每档 `depth_err_pct=0.013`、全部 0 spill / 0 OOM）：

| 臂 | 草案门 | C1 每流 | C2 每流 | C3 每流 | C4 每流 | C4 agg |
|---|---|---|---|---|---|---|
| **ps1s 对照** | `depth-stop 65536`（现产） | 29.03 | 26.47 / 24.27 | 24.45 / 22.98 / 22.31 | 21.30 / 21.97 / 20.44 / 22.22 | 48.00 |
| X1 | 开门 + `mtp-window 32768` | 35.77 (+23%) | 28.99 / 28.31 | 23.93 / 23.53 / 24.16 | 21.75 / 24.62 / 24.30 / 21.39 | 48.57 (+1.2%) |
| X2 | X1 + `spec-max-rows 6` | **44.92 (+55%)** | 33.57 / 34.12 | 23.18 / 25.44 / 25.99 | 21.12 / 21.28 / 22.92 / 22.20 | 49.89 (+3.9%) |
| **X3** | X1 + `rows 8 + cost-model off` | 44.15 (+52%) | 33.23 / 33.18 | 23.77 / 25.43 / 23.61 | **24.10 / 23.45 / 27.76 / 28.67** | **53.03 (+10.5%)** |

**判读**

- **深窗草案红利是真的，且与"并发档"无关**：X1 只开门就买到 C1 +23%；X2/X3 再靠 `--spec-max-rows`
  /`--spec-gate-cost-model` 把单流推到 +52~55%。§50.12 的"门限来自 2 卡实测、方向在 4 卡是错的"到此结案。
- **X2 与 X3 的分野在并发档**：X2 把行预算硬编到 6，C1 最高（44.92）但 C4 掉回 21.88（与对照同水平）；
  X3 放开到 8 并关掉成本模型的保守门，C4 每流 **26.00 均值 / agg 53.03**，是四臂里唯一
  "单流 +52% 且并发也 +10.5%" 的形状。**成本模型自己选行比人工行预算好**这条，在 262K 档成立。
- C3 档四臂几乎持平（23-25）：红利集中在 C1/C2（草案深度不受行预算挤压的区间）与 C4（成本模型放开后）。
- 每卡最低空闲：对照 1834-2548 MiB，X3 1816-2544 MiB ⇒ **容量账没有变差**（`--mtp-window` 收小草案 KV 抵掉了 rows 8 的验证行）。

**晋升候选（待 PP 臂与三门禁）**

```
--prefill-slots 1 --spec-depth-stop 0 --mtp-window 32768 --spec-max-rows 8 --spec-gate-cost-model false
```

非 bitwise（改草案门=改解码路径），必走 `qualLegion.py det` ×3 + `needle` + divprobe + acc 漂移哨兵。

### 50.13g **负结果定案**：145 MB/token 的 prefill 字节账对三个形状旋钮完全免疫，且 roofline 只有 4%

同一把尺（单条真满窗冷灌，`oombudget.py`，同 seed 不同臂、每臂空 tier 保证冷）：

| 臂 | 相对生产形的改动 | wall(s) | `prefill_model_gb` | MB/token | `prefill_model_gb_s` | `prefill_link_gb_s` | roofline | 专家槽 | spill/OOM |
|---|---|---|---|---|---|---|---|---|---|
| prod 阶梯 | —（micro 1024 / keep0 / mb8192） | **484.5** | 38,016.97 | 145.5 | ~68.6 | ~32.7 | ~4.0% | 12,379 | 0/0 |
| **p2** | `LEGION_LONG_MICRO=4096` | 530.0 (+9.4%) | **37,983.05** | 145.3 | 71.97 | 33.57 | 4.30% | 12,188 | 0/0 |
| **p3** | 去掉 `--prefill-keep-cache 0` | 531.8 (+9.8%) | **37,983.00** | 145.3 | 71.72 | 32.65 | — | 12,330 | 0/0 |
| p5 | 去 keep0 + `mb 4096` + `reserve 2048` | 467-545 | 37,360.46 | 142.9 | — | — | — | 10,775 (−13%) | 0/0 |

**三条臂的字节账几乎逐字相同**（38,017 / 37,983.05 / 37,983.00 GB），wall 全部**变差**。
所以此前"字节账由 micro 尺寸或 keep-cache 借还决定"的猜想**被否证**：

- 改 micro（1024↔4096）：字节不变，只换 compute buffer 与专家槽（12,379↔12,188）⇒ 净亏。
- 改 keep-cache（0↔默认）：字节不变，wall 反升 9.8% ⇒ **`keep-cache 0` 对 PP 是对的**（f13 抄来的形状意外站住了）。

更有信息量的是**利用率**那一列：

- prefill `roofline_pct ≈ 4.0%`、`prefill_mem_gb_s ≈ 35.9`，而 decode `roofline 22.7%`、
  `decode_mem_gb_s 212`。⇒ **深窗 prefill 不是被显存带宽或链路带宽卡住**（link 32.6 GB/s，远未顶），
  而是**流水在等**：每个 micro-chunk 的 stage 之间有 host 往返与图提交空窗。
- 这把"PP 慢"的病因从"字节太多"改判为"字节搬运的**调度**太保守"。

**因此剩下的把手只有一个位中性的**：`--long-dataflow-async`
（`serve.rs:1566-1572`："hand each stage's residual over without the host waiting for it …
queue a stage's next micro-chunk while its graph still runs … **Same kernels and bytes, same outputs**.
Off by default; use it for **long prompts over 3-4 GPUs**"）——
我们的 4 卡深窗正是它的目标工况，此前从未在本机测过。已排 `pA`（单独）与 `pB`（+去 keep0）。

`pC`（`--no-expert-cache-fill-prompt-room`，`eval/pparm2.sh`）仍在链上：它改的是**容量分配**而非形状，
是"每词元扫表"这一族里唯一没被证伪的假设；若 pC 也不动字节账，则 NVFP4 深窗 PP 的余量
只剩 SpecPrefill（砍词元数）与 fragment-order 重排（砍每词元字节）两条路，二者都已挂账。

### 50.13h 上游 bump 评估（`cb249b1` + `f6a30f6`）：合入零冲突，但对 V100 现网形的收益 ≈ 0

口径先钉死：`git merge-base loop-mtp origin/main` = `07641b2`（#1223 Kimi-K3）⇒ 我们恰好落后 **2 个
commit**，且 `git merge-tree --write-tree loop-mtp origin/main` 退出 0、**零冲突**。零冲突的原因值得记：
我们的 Volta tc 打分路**已被作者收进上游**（`src/cuda/qsa_attn.cu` 与 `src/model/qwen4/qsa_attn.rs`
与上游父提交 `cb249b1` 逐字节相同；`src/model/qwen4.rs` 的差异 121 行**全是我们自己的 `loopq4`**）。
上游 f6a30f6 的 help 里也直接写了 "adapted from Strata-AC922"。所以这不是"移植"，是"跟车"。

两个 commit 的内容逐条对表：

| commit | 内容 | 对我们 |
|---|---|---|
| `cb249b1` | Kimi-K3 构造器补 `calls_end_reasoning: false`（#289 与 #307 各自过 CI、合起来 E0063） | 我们的 `src/engine/lm/chat_format.rs:137` **已有这一行**（上次 bump 手工带上）⇒ 无新内容 |
| `f6a30f6` a | `--qsa-scores-mma`：prompt 组走 mma.m16n8k16，"compute capability 8.0+… **Volta keeps the exact kernel**" | V100 = sm_70 ⇒ **死旗**（与 `--vram-elastic` 同类教训） |
| `f6a30f6` b | #1248：exact 打分**就地读 F16 pool keys**（`cells` 而非整池 F32 `get_rows` 副本），自称 bit-identical、GB10 +8-11%、**V100 32K 池 +5.6%** | 见下：分支顺序决定这条红利打不到现网形 |

`src/model/qwen4.rs` 里 qsa 打分的分支顺序（我们的树，行号按 loop-mtp）：

1. `scores_fit` → `--qsa-scores-tc`（sm7x、4 头×128、≥16 词元）：调用时**已经把 `pooled` +
   `inp.pool_cells` 直接交给内核**（`qwen4.rs:2430-2438`），无 gather ⇒ #1248 省的那次拷贝在我们这里**不存在**。
2. `scores_exact_fit`（≥8 词元）：只有 tc 不适配时才吃 ⇒ 现网只剩 **8-15 词元的步**；
3. `scores_dec_fit`（#1245，decode/verify 步）：注释已写明 "reads the F16 pool keys **in place**"，早已就地。

所以现网形（tc ON）下 f6a30f6 的真实受益面只有两处：`share` 分支（TP rank 的列——我们走 layer
split，不走）与**任何 indexer 形状不是 4×128 的模型**（tc 不适配 ⇒ prompt 落回 exact）。
这个活口今天关上了：Q4A3B 的 pack 元数据实测 `qwen4exp.attention.indexer.head_count=4`、
`key_length=128`、`top_k=2048`，正是 tc 内核写死的形状，而 `legion-lane.sh:299` 把
`--qsa-attn-chain --qsa-scores-tc --ple-ops` 写进了 FLAGS（两条 lane 都带）⇒ **prompt 步永远先被
tc 接走，#1248 在本机对 qfn 与 q4a3b 都是惰的**。真正服务 Q4A3B 深窗的是已在树上的 #1240
（宽行 coalesced top-k：524K +24%、1M prefill +35%，`top_k=2048` 正是它的"宽行"）。

**结论：晋升不带 bump**（保持 bin-b245 这个已验形状），bump 只作卫生性跟车。零冲突的合并提交已在
服务器上备好：`bump-303` = `c1e1594`（`git merge-tree --write-tree loop-mtp origin/main` 无冲突，
`git commit-tree` 直建，不动工作树）。下次要动它时，验收只需 `det3` bit-identity +
上游自带的 `qsa-bench --scores-prompt` 一次对照。

### 50.13i PP 单变量臂（p1/p2/p3/p5）：字节账逐字不变，wall 只分两簇

同一把尺（`eval/pparm.sh` ⇒ `eval/oombudget.py`：单条真满窗冷灌 + 一条 C1，每臂空 tier、每臂不同 seed）。
`prefill_model_gb` 从引擎 `request done` 行取（**只取 `cached_tokens<1000` 的那条**，否则会被 warm 后件的
`prefill_model_gb=0.0` 覆盖——这条口径曾经把 `pparm.sh` 的摘要打成空值）：

| 臂 | 相对生产形的改动 | wall(s) | `prefill_model_gb` | MB/token | `prefill_model_gb_s` | `link` GB/s | roofline |
|---|---|---|---|---|---|---|---|
| prod 阶梯 | —（micro 1024 / keep 0 / mb 8192） | 484.4 | 38,017 | 145.5 | 78.8 | 35.9 | 4.8% |
| **p1** | `--prefill-keep-cache 4096` | **478.2** | 37,983 | 145.3 | **79.8** | 36.3 | 4.9% |
| p2 | `LEGION_LONG_MICRO=4096` | 529.9 | 37,983 | 145.3 | 72.0 | 33.6 | 4.3% |
| p3 | 去掉 keep（用 load 期实测量） | 531.7 | 37,983 | 145.3 | 71.7 | 32.6 | 4.4% |
| p5 | 去 keep + mb 4096 + reserve 2048 | 486.0 | 37,982 | 145.3 | 78.5 | 40.3 | 4.3% |

**四条臂的字节账散布 0.09%**（37,982-38,017 GB）⇒ §50.13g 的"每词元扫全表"成立且**对形状免疫**。
wall 却干净地分两簇：**好簇 478-486**（prod / p1 / p5）与**坏簇 530-532**（p2 / p3），簇间 +9.5%、簇内散布 1.6%。

- 两簇的分界不在字节数，在**搬运速率**：`prefill_model_gb_s` 好簇 78.5-79.8、坏簇 71.7-72.0（−10%），
  而 `roofline` 两簇都是 4-5%、`link` 33-40 GB/s（C2C 远未顶）⇒ **慢的是流水节拍，不是带宽墙**。
  这把 §50.13g 的"调度缺口"判定从一条臂扩到四条臂。
- 量尺纪律：单臂 wall 的分辨力 ≈ ±2%（好簇内散布），所以**任何 <3% 的差不能定档**。
  p1 的 −1.3% 因此在噪声内；而 keep≠0 会改 greedy（help 原文 "Greedy outputs differ from 0's,
  as with another expert cache size"）⇒ **晋升保持 keep 0**，不为 1.3% 重跑精度链。
- 反直觉的一条：`--prefill-keep-cache` 的**默认**（"每层保留 load 期长 prompt 实测留下的那份"）比显式
  `0`（整池借给 prompt）**慢 9.8%**。f13 抄来的 `keep 0` 在 NVFP4 满窗上站住了。
- launcher 语义留档：`legion-lane.sh:246-257` 对同名旗标做 **last-wins 去重**（日志行
  `start: --X superseded by its later twin`，连同旧值一起删）。所以臂的 delta 追加同名旗标是**覆盖**。
  不做这件事的话，p1 的 argv 会被读成 `lend_keep=[0,4096]` 的每卡不对称形，结论就错了。

链上剩余：pA（`--long-dataflow-async`，自述 same bytes/outputs，位中性 ⇒ 首选把手）、pB（async + 去 keep）、
D（冷 storm + formation 账，裁决 §50.13c 的 `CacheLent`），再 `eval/chain5.sh` 的
`pC/pF/pE/pD`（`fill_prompt_room` 族：V100 默认让 ≥2K 的 prompt 整层借走专家缓存，`lm.rs:6201`）。

### 50.13j PP 阶梯收口（pA/pB/pC/pD/pE/pF，00:20-01:18）：地板 476-481 s，async 是唯一免费的把手

十个形状、同一把尺（`eval/ppbill.py`，只取 `cached_tokens<1000` 那条冷灌）：

| 臂 | 相对生产形的改动 | wall(s) | Δvs prod | `pf_gb` | MB/tok | GB/s | warm C1 tg |
|---|---|---|---|---|---|---|---|
| prod | —（micro 1024 / keep 0 / fill on） | 484.4 | — | 38,017 | 145.5 | 78.8 | 29.2 |
| p1 | `--prefill-keep-cache 4096` | 478.2 | −1.3% | 37,983 | 145.3 | 79.8 | 28.9 |
| p2 | `LEGION_LONG_MICRO=4096` | **529.9** | **+9.4%** | 37,983 | 145.3 | 72.0 | 31.5 |
| p3 | keep 用默认（去掉 keep 0） | **531.7** | **+9.8%** | 37,983 | 145.3 | 71.7 | 31.9 |
| p5 | keep 默认 + mb 4096 + reserve 2048 | 486.0 | +0.3% | 37,982 | 145.3 | 78.5 | 27.9 |
| **pA** | `--long-dataflow-async` | **476.4** | **−1.7%** | 37,983 | 145.3 | **80.1** | 30.5 |
| pB | async + keep 默认 | 477.1 | −1.5% | 37,983 | 145.3 | 80.0 | 31.0 |
| pC | `--no-expert-cache-fill-prompt-room` | **503.5** | **+4.0%** | 37,983 | 145.3 | 75.8 | 28.8 |
| **pD** | pC + X3 草案门 + `--prefill-slots 1` | 480.1 | −0.9% | 37,983 | 145.3 | 79.5 | **46.2** |
| pE | pC + keep 4096 | 481.3 | −0.6% | 37,983 | 145.3 | 79.3 | 29.9 |
| pF | pC + async | 480.8 | −0.7% | 37,982 | 145.3 | 79.4 | 29.9 |

**1. 字节账是定义性的，不是可调的。** 十臂的 `prefill_model_gb` 散布 **0.09%**（37,982-38,017 GB /
261,38x 词元 = 145.3 MB/词元），而 wall 散布 11.6%。所以"每词元扫全表"这件事**在 NVFP4 深窗上无法用
形状消除**；能改的只有它被搬运的**速率**（`prefill_model_gb_s` 71.7-80.1，与 wall 严格反相关）。
`roofline` 全臂 4.3-4.9%、`link` 32-40 GB/s ⇒ 带宽与算力都远未顶：**深窗 PP 的余量在流水的空窗里**。

**2. `--long-dataflow-async` 采纳。** 它在**两种容量形状**上各自独立买到 wall（fill-on：484.4→476.4；
nofill：503.5→480.8），且 help 自述 "Same kernels and bytes, same outputs"、明确点名
"use it for **long prompts over 3-4 GPUs**"——就是我们的工况。非位中性风险为零，晋升后仍用 det 复核。

**3. `fill_prompt_room` 判负（至少对 PP）。** 关掉它少 689 个专家槽（31.75→29.98 GiB、每卡多 450 MiB
空闲），wall 反升 4.0%；而把它买回来的两条路（pE keep 4096、pF async）都回到地板。⇒ **"≥2K 的 prompt
整层借走专家缓存"不是深窗 PP 的病根**；借还在，它是否伤害 **decode** 由 D 臂的 `veto_cache` 裁决。

**4. X3 的解码红利第三次独立站住，且不欠 PP。** pD 的 warm C1 tg = **46.2**，其余九臂 27.9-31.9
（+50% 以上）。这次是**冷灌形 + 独立 boot + nofill 容量形状**，与 §50.13f 的同形对照（44.15 vs 29.03）
和 §50.12 的 147K 量测（+60%）三条口径一致。同时 pD 的 PP wall 与 pA 同簇 ⇒ **草案门对 prefill 零代价**。

**5. 定档**：晋升形 =
`--prefill-slots 1 --spec-depth-stop 0 --mtp-window 32768 --spec-max-rows 8 --spec-gate-cost-model false --long-dataflow-async`
（`fill_prompt_room` 保持默认开、`--prefill-keep-cache 0` 不变、micro 1024 不变）。
待 D 臂（storm + formation 账，`eval/darm.sh d2`，`D_EXTRA=--long-dataflow-async`）通过后 boot 生产。

### 50.13k **PP 的 2.8× 一直躺在 env 里**：`LEGION_NVFP4_STAGE/_FUSED` 成对打开，深窗冷灌追平并反超 UD（2026-12-09 01:52-02:12，bin-b245，4 卡 0/1/3/4，8099）

**缘起**：§50.13g 把 145 MB/token 判成"对形状旋钮免疫、roofline 只有 4%"，§49 把 PP 残余 0.44× 归给
"sm70 无 FP4 MMA 的反量化税、唯一把手是 fragment-order 重排（周级）"。回头核 `lane.env` 才看见真正的
自变量：

```
lane.env:138  export LEGION_NVFP4_CACHE=1
lane.env:142  export LEGION_NVFP4_STAGE=0      # 12-07 18:5x 因 §34 的 lend-race SIGABRT 止血关掉
lane.env:143  export LEGION_NVFP4_FUSED=0      # 12-07 21:5x 因同型 Xid31 再降一档
```

这两把是 **env 不是 argv**（`src/residency/experts.rs:54-77`），所以 PP 阶梯的十条臂、§49 的五项基线、
§50.13g 的字节账**全部**测在未接线的 `mul_mat_id` 路上而无人声明。而 R5n 早在 12-05 就用 2 卡量到过
（`docs/ac922-nvfp4-residency.md:460`：32K 冷灌 386→770 tok/s、4×11.5K 聚合 4.78→9.20），
`f5/z1.txt` 还留着 4 卡配对（S0F0 124 s / S1F1 **53 s**，79,256 token）。**结论没进生产。**

**四臂配对**（同树 b245、同 boot 形、同夹具 `oombudget.py pp-<arm> 262144 200 1`、每臂独立空 tier、
`AGG_SEED` 由臂名派生 ⇒ 必冷）：

| 臂 | `STAGE` | `FUSED` | 冷满窗 wall (s) | tok·s⁻¹ | vs 现产 | C1 tg | 引擎自述 `expert fused` |
|---|---|---|---|---|---|---|---|
| p0 | 0 | 0 | 484.4 | 539 | — | 27.9-31.9 簇 | 无 |
| pF | 0 | 1 | 480.8 | 543 | +0.7% | 30.04 | 无（`fused_op=0`） |
| pS | 1 | 0 | 433.8 | 602 | +11.7% | 30.6 | 无 |
| **pSF** | **1** | **1** | **172.7** | **1513** | **+180%** | 见下 **33.5** | **1 行** |
| UD §49 参照 | — | — | 181.68 | 1439 | — | 37.56 | — |

**1. 两把是成对的，单开任何一把都不算数。** `experts.rs:54` 的注释就是机制：scaled cache 在
`STAGE=0` 下**永不 lend**，prompt 步就地沿链路读 tiered 张量，融合算子拿不到 staged 视图 ⇒
pF 白开；反过来 `STAGE=1` 只把"就地散射读"换成"整块搬运+`mul_mat_id`"，算子仍是逐专家 ⇒
pS 只买到 11.7%。**成对**才让每层每词元的专家乘积走批量融合 op。

**2. 采纳判据：PP 侧 §49 item1 的 0.44× 结案。** 1513 vs UD 1439 = **+5.2%**，且 spill=0、oom=0、
`min_free_mib` 与 p0 同簇（2306/1648/1656/1582）。§49 给这条差距开的药方（fragment-order 重排 +
QPN sm70 内核，周级）**降级为残余项**——它原本要修的是"散射读"，而 staged 视图把散射读删掉了。
R5n 第 3 点早已写明同一判语，这里只是把它接到 4 卡生产形上。

**3. C1 tg 的 28.53 是回填窗伪影，不是税。** 同 boot 续打 7 次同文 200 token（`cached=250048`
即 95.6% 复用）：tg = 30.02 / 33.94 / 33.28 / 33.86 / 33.16 / 33.90，**稳态 33.3-33.9**。
`pparm.sh` 的 C1 紧跟冷灌之后落进 `restore_cache` 回填窗（§50.13c 量过的 15-20 s），首测偏低
≈5 s 一次性的量尺污染。**夹具待修**：C1 前等回填完成（或首测丢弃）。

**4. 复活链在 staged 下工作**：`cached=250048` 由 conv-tier 供，零 `refused`；这是 §34.1 之后
第一次在 4 卡 staged 形上把"深窗冷入→驱逐→revive→稳态解码"整条走完。

**5. 风险登记（不掩盖）**
- **非 bitwise**：融合 op 改变累加形状（同字节同乘积）。三门禁必走，且 §49 的 `e523274d…` 哈希锚作废。
- **崩溃史**：STAGE 在 12-07 是被两次 SIGABRT + Xid31 关掉、FUSED 随后同型再降。但 **F1 的两个修复
  commit（`d67faf99` 借整不洞化 / `e39cc01b` lend audit）已是 `loop-mtp` 的祖先** ⇒ 现役 `bin-b245`
  本身就带着它们；当年"生产二进制早于 F1"的前提不再成立，而 `lane.env` 的注释没跟着改。
  采纳前必须在 b245 上重跑 `eval/lend-ladder.sh`（形状①spread-lend 阶梯）+ 深窗 revive 60 s hold
  （形状②Boot2 复刻），两臂全绿才算数（§34.1 的原始判据）。
- **Xid 现况**：`journalctl -k --since -24h | grep -c Xid` = 2，最后一次 12-08 08:00（GPU0，
  发生在 STAGE=0/FUSED=0 期间）⇒ 崩溃与 staged 并非唯一相关，止血面本身不完备。

**6. 定档（待 §5 的两臂 + 三门禁）**：晋升形在 §50.13j 五条之上再加
`export LEGION_NVFP4_STAGE=1; export LEGION_NVFP4_FUSED=1`。
工具补齐：`darm.sh` 收 `D_ENVS`（把 env 写进臂 env 文件）、`pparm.sh` 增 `pS/pF/pSF` 并在 up 行打印
`/proc/<pid>/environ` 的三把 flag 与 `expert fused` 行数（`edge5-qfn_nvfp4_f1` 当年设了 FUSED 却没打出
那行，无人发现）、`promote.sh` 收 `PROMOTE_ENV` 并在 boot 后打 WIRING 行。

### 50.13l **生产崩溃裁决：不是超卖并发，是 `restore` 与 `refill` 之间的准入**（2026-12-09 02:20-03:10，bin-b245，4 卡 0/1/3/4，8099）

**签名（三臂同一处）**

```
expert cache restored, refilling ms=6.4-8.6 kv_tail=false
admission waited queue_ms=166921-200962 ... hydrated=false prompt=261641
CUDA error: out of memory
  current device: 0, in function alloc at ggml-cuda.cu:627
  cuMemCreate(&handle, reserve_size, &prop, 0)
```

`lane.env` 现为 `--resident-window-budget 1310720`（5 窗）。用户报的生产崩溃即此路：一条深窗灌完 ->
`restore_cache()` 把专家缓存的 VRAM 拿回 -> 排队的下一条深窗被准入 -> 它的长步缓冲无处落脚 -> ggml 的
VMM pool 增长失败 -> **进程 abort**（不是请求失败）。与 NVFP4 无涉，UD 同形同崩（§50.10 已记）。

**为什么第二条而不是第一条**：`lm.rs:10114` 的 `refilling` 门。一次 restore 之后后台线程还在给槽位映射
VRAM，此时 `lend_cache` 被跳过（注释：*"a lend that stops that thread at a layer boundary stages against a
mix it cannot map ... The prompt runs unstaged meanwhile"*）。unstaged 的长 prompt 要把整条 long step buffer
一次性放进 VRAM，而首卡（CUDA0）此时只剩 plan 的 `free_mib`。**lend 路上有 `long_micro_cap` 自适应，
unstaged 路上没有**——这是崩溃的机制，不是容量玄学。

**配对三臂（同 boot 形 X3、同种子、空 tier、`--resident-window-budget 524288`=2 窗、2×262144 冷入）**

| 臂 | 变量 | CUDA0 `expert_cache_mib` | CUDA0 `free_mib` | slots | 结果 |
|---|---|---|---|---|---|
| d4 | 基线（默认 reserve 1024） | 7232 | **2025** | 12334 | **崩**（restore 后第 2 条进场） |
| f1 | `--no-expert-cache-fill-prompt-room` | 6786 | **2469** | 11646 (−5.6%) | **崩**（同一处，多活 2 min 是时序差） |
| f2 | `--expert-cache-reserve-mib 4096` | 4160 | **5085** | 7674 (−38%) | **活**（0 CUDA error，两条都完成） |
| f3 | `LEGION_LONG_MICRO=256` | 7232 | 2025 | 12334 | 未崩但**判负**：`hit_rate=0.0` |

三条判语：

1. **f1 判负**：prompt 的 compute room 留着也没用——崩因不在 lend 的 `lend_need` 账，在 refill 窗的准入。
   §50.13k 之后若有人想把 `fill-prompt-room` 当深窗并发的把手，此路封。
2. **f2 是止血而非答案**：CUDA0 free 从 2025 抬到 5085 就跨过临界（需求约 4 GiB），但代价是把专家缓存
   砍 38%——单流 tg 从 pSF 的 33.3-33.9 掉到 **10.2 / 22.1**，命中率账直接吃掉 PP 的全部红利。
   reserve 只买"不 abort"，买不到"快"。
3. **f3 二次坐实 §50.13 的反面教材**：micro 1024→256 让每步 stage 全部路由专家，`hit_rate` 沿
   0.0094 → 0.0（512 步粒度），prefill 墙钟拖到 11 min 以上。缩 chunk 换 VRAM 的路线**彻底出局**。

**修复（本轮的补丁，`src/engine/lm.rs` 准入处）**：refill 在飞时，把 `prompt.len() >= --long-min-tokens`
的行判 `Fit::Blocked`，两个分支（`window_budget == 0` 与预算分支）都加，且**不受 `--resident-window-starve`
覆盖**——starve 守的是"请求饿死"，这里若覆盖守的是"进程死"。refill 本身有界（日志 6-9 ms 的 restore +
15-20 s 的后台回填，§50.13c 量过），排队的代价是秒级，且落在本来就要排 170-200 s 的深窗准入上。

**待验（编译完成后）**：新臂形 = 生产 lane.env 原样（budget 1310720、默认 reserve、STAGE/FUSED=1）+
4×262144 冷入。判据 = 进程存活 + 四条全部 `request done` + 无 `CUDA error`。过了再谈 tg 与晋升。

**夹具补齐**：`coldstorm.py` 的自校准步长下限原为 `chars*0.002`（262K 上 = 500 token），比它要修的溢出量
还大，于是 f2e 的 B-evict 在 262444 上直接放弃；现改为按 token 定尺并额外留 8 token 落点余量。

### 50.13m 补丁裁决与晋升（2026-12-09 07:47-08:28，bin-refill `657a54334d73`，head 7bb8953，4 卡 0/1/3/4）

新夹具 `eval/rarm.sh`：**用生产原形判候选**（`darm.sh` 的 X3 形是为定档设计的，崩溃不在那个形状里发生——
生产是 `--prefill-slots 2`，restore 的时序与 X3 不同）。源码差 = `7bb89530`（准入 hold）+ `fba9fa97`
（画像保存的几何修复，不参与该路径）。

| 臂 | 形状 | bin | budget | reserve | 结果 |
|---|---|---|---|---|---|
| d4（对照，§50.13l） | X3 / slots 1 | b245 | 524288 | 默认 | **崩**（restore 后同毫秒 admit → OOM） |
| **r2** | X3 / slots 1 | **refill** | 524288 | 默认 | **PASS**：`errs=0 cuda_err=0 deep_done=2/2 lends=2` |
| r1（生产形） | slots 2 / spec mtp | **refill** | **1310720** | 默认 | **PASS**：`deep_done=4/4`，wall 903.9 s，0 CUDA error |

**r2 的机制证据**：`00:08:31.411 restored, refilling ms=8.1` -> `00:08:32.073 admission waited` ——
restore 与 admit 之间出现 **662 ms 的 hold**（d4/f1 是同一毫秒）。hold 之后 `lent to a long prompt ms=72.5`
成功。refill 的"映射槽位"这一段是亚秒级（hit_rate 的 15-20 s 爬升是后续回填，不在 `refill_in_flight` 内），
所以补丁的排队代价是**亚秒**，不是十几秒。

**质量门（生产 boot `legion-4-20261209-081739`，exe sha `657a54334d73`）**

- `DET1/DET2/DET3`：`det_same=true`、`acc 6/6`，六条哈希逐位一致，且首条 `e523274d2fdbebd7` **与 §49 的锚相同**
  ⇒ 准入改动不碰单流数值路径（预期如此：它只在多流并发时改时序，而到达时序本就非确定）。
- IMG 门 3/3 一致（`fc300818da0a24e4`）⇒ 传图未回归。
- `needle_ok=true`（123K，54.3 s）。
- 崩溃形状②（`eval/stagehold.py f3s`，dev 2 卡 STAGE=1+FUSED=1）：**STAGEHOLD-PASS**，五阶段全活，
  hold 120 s `log_err=(0,0)`，期间 `expert_lends=33 restore=53` —— 与 §34.1 的形状①（lend-ladder 5/5）合起来，
  staging 的两半失效域都过。**§34.1 的双形状判据至此满足**，STAGE=1 可以留在生产。

**遗留（下一个矛盾，不是崩溃）**：深窗并发 decode 不乘算。r1 四条满窗的 `tg=8.85/7.34/7.65/23.40`，
r2 两条 `7.91/23.26`——**凡有他行在 lend 期内解码的流，tg 掉到 7-9；独占的流 23.4**（单流满窗 pSF 是 33.9）。
机制与 §50.13 第二档同源：`lend` 把专家缓存的 VRAM 借给 prompt，借期内在解码的行只能读 host 专家。
聚合 PP 也付了并行税：4 条并行 prefill 1158 tok/s，单条 1513 tok/s（-23%）。

### 50.13n 撤回 §50.13m 的定档：准入 hold 自锁，深请求静默挂死（2026-12-09 09:0x-09:3x，bin-refill，8099）

**现象**：`eval/harm.sh h1` 起的生产形车道里，500 token 请求 2.7 s 正常返回，20K 与 261K 请求挂 35 min
不返回。`/v1/stats` = `running=0 prefilling=0 decoding=0 waiting=0`，186 线程全在 `futex_wait`，GPU 0%，
日志零 panic/零 warn；`ss -tnpi` 证明客户端 804205 字节全部送达并被内核 ACK，双方 35.7 min 零往来。
⇒ 请求被 HTTP 层接收、进了 `waiting`，再也没被弹出。

**谓词为真不是"碰巧"**：`expert_refill_in_flight()` → `experts.rs:4206` 读 `self.restoring.is_some()`。
`restoring` 只在三处被 `take()`：`refill_backed()`（`experts.rs:5181`，需 `wait || is_finished()`）、
`lend_for()` 内的 `refill_backed(None,true)`（`:4376`）、`Drop`（`:5520`）。而 `refill_backed` 的常规入口
是 `after_step`→`refill(None,false)`（`:3430`）——**必须由引擎跑过一步才会触发**。
`step_unlent` 那条本可在步首收编 refill 的路，前置是 `refill_at_admit()`
（= `tails_at_admit && !settle && restoring.is_some()`），而 `tails_at_admit`（`:1167`）**只在
`LEGION_DEBUG_TAILS_AT_ADMIT` 下赋值**（`:2569`）⇒ 生产恒 false，这条路在本机永远是死的。

**自锁闭环**：hold 挡住唯一会带来"引擎步"的请求种类（深 prompt）⇒ 车道里若无别的流量就没有步 ⇒
`restoring` 永不清除 ⇒ hold 恒真。多智能体车道恰恰常常只有深请求，所以这不是极端角落，是常态。
短请求能解锁（它会跑一步），但这等于把"服务是否挂死"押在"是否恰好有浅请求路过"上，不可接受。

**判据修正（本案的真正教训）**：三门禁（det/IMG/needle）+ 崩溃夹具（stagehold）**都不含"深窗请求端到端
能返回"**，所以 §50.13m 把挂死版判成了 PASS。此后准入/调度类补丁必须同框读三个数：
`eval/bigreq.py` 尺寸梯（500 / 20K / 261K 各自 wall，任一超时即判负）、`spill` 计数、`refill` 窗次数。
r1/r2 的 `RARM-PASS` 据此**不构成"补丁修好崩溃"的因果证据**：r2 的 662 ms hold 之后确有 `request done`，
但那是 boot 初期谓词尚假；谓词转真之后它就没有第二次机会。

**现行修法（`2823616e`，不动准入）**：崩溃签名是 `restore` 之后 refill 在飞 ⇒ `refilling` 门推迟 lend ⇒
深 prompt 以 unstaged 大步跑 ⇒ 那一步的 compute buffer 要吃 1735 MiB，而 `legion-4-20261209-022835` 里
该 stage 只剩 1722 MiB free（`plan` 的 `compute_mib` 按 *lent* 形状预留：CUDA0 1218 / CUDA1 578），于是
溢到统一内存，再下一步映射 KV 尾时 `cuMemCreate` 打死进程。计划里本该管住这件事的 #1216 上限
（`long_micro_cap`）依赖 `long_step` 的实测，而 `long_step` 只在 **glm5next** 架构填充（`lm.rs:6695`）
⇒ 对本模型恒空 ⇒ 深窗 unstaged 步从来没有任何上界。补丁把 unstaged 深窗那一步的 token 上界收到
`--long-micro`（本档 1024 ⇒ ~466 MiB，四卡都装得下），窗口长度是 refill 的亚秒到数秒，下一借期即回到
staged 大步；只在 `long && !self.lent` 时生效 ⇒ `can_lend=false`（STAGE=0）与正常 staged 路径不受影响。

**同时记录一个未结案的第二杀手候选**：`dmesg` 里 Xid 31 MMU Fault（`GPCCLIENT_T1_0`，
`FAULT_PTE ACCESS_TYPE_VIRT_READ`，地址 0x43_/0x45_/0x4e_ 段＝设备 VMM 映射区）在 12-07 17:51、18:07、
20:39 与 12-08 08:01 反复出现，其中 20:39 那次是 **STAGE=0、零 lend** 的崩法。它与 compute buffer 溢到
UM 的时序是否同源（ATS/HMM 页表与 VMM 解除映射的竞态）尚未裁决；若 `spill` 归零后 Xid 仍复现，
就是一条独立的内核级挂账，不能算在本补丁账上。

### 50.13o `bin-unstgfit` 裁决与晋升（2026-12-09 09:3x-10:2x，git 2823616，sha `15c1dd469caf`，4 卡 0/1/3/4）

**夹具必须能复现病害，否则 PASS 无意义**。§50.13l 的两条崩溃臂都是 **X3 形**（`--prefill-slots 1`）：
槽数 1 ⇒ 第一条 prefill 完 ⇒ `prefilling` 空 ⇒ `restore` ⇒ refill 在飞时下一条准入 ⇒ unstaged 大步 ⇒ 崩。
生产形（slots 2）反而不容易空出 `prefilling`，所以 r1/u1 只证明"不劣化"，不证明"修好了"。

| 臂 | bin | 形状 | 结果 |
|---|---|---|---|
| d4（对照，§50.13l） | b245 | X3 / slots1 / budget 524288 / n=4 | **崩**：`errs=4 RemoteDisconnected`，wall 177.5 s 即进程死 |
| f1（对照） | b245 | 同上 + `--no-expert-cache-fill-prompt-room` / n=2 | **崩**：`spill` 1735 MiB@4099 tok → `cuMemCreate` abort（`legion-4-20261209-022835`） |
| **u2** | **unstgfit** | **与 d4 同形**（slots1 / 524288 / n=4） | **PASS**：`done=4/4 errs=0 cuda_err=0 spill=0 refill=3 deepwin=3 lends=4`，wall 931.7 s |
| u1 | unstgfit | 生产形（slots2 / 1310720 / spec mtp / n=4） | `errs=0 done=4/4`，wall 899.8 s，tg `7.39/7.73/8.94/23.36`（r1 同形 `903.9 s`、`8.85/7.34/7.65/23.40`）⇒ **不劣化** |

**u2 的因果链（原日志逐毫秒）**

```
02:10:26.218  expert cache restored, refilling ms=8.1
02:10:26.219  expert cache: a lend waits for the restore's slot refill deep=true   <- f1/d4 在这一毫秒之后即崩
02:10:36.500  expert cache lent to a long prompt ms=89.7                            <- 本步起回到 staged 大步
```
中间 **10.3 s** 是深 prompt 以 unstaged 跑的窗口（f1 里同一段的 chunk 要 1735 MiB、该卡只剩 1722）；
本臂该窗口内 `out of VRAM for a step's compute buffer` 计数为 **0**。⇒ 上界生效，且生效时长可观。
**顺带修正 §50.13m 的一个数**：refill 窗不是"亚秒"，本机实测 **10.3 s**（`restored=4` 次、窗 3 次）。
这也解释了准入 hold 为什么致命：它每次会把深请求多压 10 s，且在没有他种流量时永远压下去。

**三门禁（生产 boot `legion-4-20261209-102403`，exe sha `15c1dd469caf`）**

- `DET1/2/3`：`det_same=true`、`acc 6/6`，六哈希逐位一致，首条 **`e523274d2fdbebd7` 与 §49 锚相同**
  ⇒ 与 `bin-refill` 的六哈希完全相同 ⇒ 该补丁不在单流数值路径上（预期：夹具是短中带，上界只在深窗 unstaged 生效）。
- `IMG 3/3` 一致（`fc300818da0a24e4`）⇒ 传图未回归。
- `--undeclared-tool-calls call` 的 `drifted.no_leak` 报 FAIL（`len=579`）**为夹具静默**，上一臂
  `promote-refillhold.out` 同样 FAIL ⇒ 非本补丁引入（该 fixture 需要能稳定诱发未声明调用，另案）。
- `warn_err=0`（boot 161 行）。

**新加的第四判据（§50.13n 的教训）**：同一 boot 上的尺寸梯端到端 —— `eval/bigreq.py` 500 tok `2.6 s`、
20000 tok `11.6 s`、`262000`（实到 `prompt_tokens=145549`，含 `cached=11136`）**`wall=91.6 s` 返回**。
对照 `bin-refill`：同一支探针在 20K/261K 两档挂 35 min 不返回。⇒ 挂死消除，且深窗 prefill 千余 tok/s 正常。
（`bigreq.py` 的 `CPT=3.0775` 在长正文上偏高，要正好打满窗请按 coldstorm 的 `cal` 现算，勿沿用本值。）

**定档**：`lane.env` 追加 `LEGION_BIN=/data/work/legion/bin-unstgfit`（`STAGE=1/FUSED=1` 保持），
8090 交还流量。备份 `lane.env.bak-unstgfit-1796783043`。

**仍未结案（记账，不阻塞定档）**

1. **聚合不乘算**：u2 的 formation bill `peak_decoding=1`、`veto_shape=129/135 步` ⇒ 四流同刻从未成窗；
   u1 四条 tg `7.4/7.7/8.9/23.4` 与 r1 同形一致 ⇒ 本补丁**不改变**这个矛盾，它仍是下一个把手（§50.13 第二档 `lend`）。
2. **Xid 31 候选**（§50.13n 末）：本臂 `spill=0` 后是否还会出 Xid，需要生产带流量观察。
3. `deepwin` 只在日志里，尚无面板计数。

## §51 · 长上下文草案账本迁出（2026-12-09）

`--spec` 一族的定价与 DFlash2 判定改由 `docs/ac922-mtp-longctx.md` 续记（§1 = p4full2 六臂在
现产形上的复算 → 配对 → 并发切档与定档，§2 = 上游未合并的 1252/1246/1235 三条，
§3 = DFlash2 对 qfn 的门禁裁决）。
本文件此前关于"MTP 对长上下文无增益"的判断（§48 起）一律以那份为准。

## §52 · 生产草案门改切档（2026-12-09 14:35，`eval/promote.sh mtpgate4`）

`lane.env` 末段追加 `--spec-depth-stop 0 --mtp-window 32768 --spec-max-batch 4`，二进制不动
（`bin-unstgfit`，sha `15c1dd469caf`），备份 `lane.env.bak-mtpgate4-1796798098`。
容量与崩溃面全部沿用 §50.13o：`VRAM after load used_mib=[13342,13988,13986,13984]`、
`expert cache layers=49 slots=12288 gib=31.75`、`expert_host_mib=67350`。

净效果（真满窗 262144 复活形，证据见 `ac922-mtp-longctx.md` §1.2/§1.3）：
**C1 29.6 → 45.2（+53%）、C2 41.4 → 52.8（配对轮最低 50.9，全部高于 control 最高 41.4）、
C4 持平**；每词元流过专家量 `GB/token` 在 C1 从 6.83 降到 3.0。
机制上一句话：**把"按上下文深度停草案"换成"按并发度停草案"** —— 深窗单流/双流是草案的
甜点位，四流同刻时草案挤占 verify 行而净亏，所以由批门（而非深度门）在 4 序列处收口。

DFlash2 保持暂缓（`src/engine/lm.rs:5169` 对 qwen4exp 硬拒 + `src/model/tests.rs:30` 断言锁死）。
下一个把手不变：C4 的轮转窗（`src/engine/lm/pipe.rs:259` 的 `can`、`src/engine/lm.rs:1763` 的
`micro_for`），草案侧已榨到本形状上限。

## §53 · 五项矩阵在 bin-unstgfit 上重取（2026-12-09 17:24-18:14，4 卡，8095，链 `eval/edge5-chain.sh`）

统一形状：no-spec（`--spec/--spec-draft/--spec-depth-stop/--mmproj` strip）、FUSED=1/STAGE=1、
chunk 8192、每臂独立 conv-tier（全冷 probe）、`bin-unstgfit`（sha `15c1dd469caf`）。
`probe`=满窗冷 prefill wall（PP tok/s = ptok/wall），`tg`=引擎 request-done 的 `decode_tok_s`。

| 臂 | 模型@窗 | probe s | PP tok/s | edge tok/s | tg |
|---|---|---|---|---|---|
| A | qfn-UD @262144 | 183.67 | 1,423 | 17.49 | **40.69** |
| B | qfn-NVFP4 @262144 | 164.18 | 1,593 | 13.96 | **32.60** |
| C | qfn-NVFP4 loop t2 @262144 | 321.76 | 813 | 39.57 | 17.25 |
| D | q4a3b-NVFP4 @262144 | 55.28 | 4,730 | 14.35 | **52.12** |
| E | q4a3b-NVFP4 loop t3 @262144 | 254.19 | 1,029 | 36.02 | 20.14 |
| F | q4a3b-NVFP4 loop t3 @1,048,576 | 1,357.84 | 772 | 100.89 | 15.45 |

**读数（vs 12-08 §49 旧账，bin-b245/STAGE=0 时代）**

1. **项1 nvfp4 vs UD**：PP 由 +5.2% 扩到 **+11.8%**（164.18 vs 183.67）；decode 税从 −10.6%
   走到 **−19.9%**（32.60 vs 40.69），主体是 UD 在快链上自己变快（37.56→40.69），nvfp4 侧
   33.3→32.6 持平。结论不变：nvfp4 的账是容量账不是速度账（§50.13k 口径）。
2. **项2/项4 loop 税**：qfn −41% PP/−47% tg、q4 −78% PP/−61% tg —— loop 不进生产的旧判维持。
3. **项3 q4 vs qfn（nvfp4 同量化）**：PP **2.97×**（55.28 vs 164.18）、tg **+60%**（52.12 vs 32.60），
   比旧账（2.60×/+70.9%）更整齐——A3B 的稀疏度红利在快链上兑现。
4. **项5 1M 满上下文**：1,045,760 tok 全窗再次跑通（零 error 零 spill）；4× 长度的 PP 衰减从
   旧 −10.4% 收到 **−5.2%**（772 vs 813，同 loop 形态对照 E→F），decode 税从 −23.1% 收到 −10.4%
   （15.45 vs 17.25）——§52 的画像/refill 链在 1M 上也吃到了。
5. 事故账：本轮第一次 run 死于 `eval/wprod.sh` 的 ENV 注入不引号（`LEGION_STRIP` 被 source
   截成首词 `--spec-draft`，`--spec mtp` 存活而模型无内建头 ⇒ BOOT-FAIL）；已修（引号包裹），
   同时 `edge5-chain.sh` 的 A 臂块修控制流（成功后误 `exit 1`）、strip 表去掉 `--expert-profile`
   （臂各自带画像）。12-08 旧矩阵出自 `edge5-boot.sh`+`queue18.sh`，形状不同，**两代数字不可互除**。

收尾：18:14 handback rc=0、8090 health 200，恢复 mtpgate4 生产形。

## §54 · 车道纪律两件（2026-12-09 ws 阶梯轮学到）

1. **boot 探针会毒化 quiet gate**：生产 boot 后数秒必有 3-5 条 `completion_tokens=1` 的
   health 探针（19:46:55 一簇即例），按"任意 request done 计数"的旧判据永远等不到静默。
   判据统一改为**排除 `completion_tokens=1`**（`eval/p4ws.sh` 的 gate 与 `eval/ws8590-watch.sh`
   已同步）。此改不动 §50.13o 的"深请求端到端"判据——探针本来就不是请求。
2. **看门狗要在服务端等**：交互 ssh 里跑 sleep-poll 一旦断网就孤儿（旧 rule 是同族），
   `ws8590-watch.sh` 用 setsid+pidfile+自带日志（`f5/ws8590-watch.log`），触发后直接接
   `p4ws.sh` 双 gate 复核。另外 `pgrep -f "p4ws.sh"` 会自匹配 ssh 的 bash -c——沿用
   `80[9]0` 的方括号技巧或 `-- "aggarm8"` 精确串。

## §55 · 生产定档改 ws90（2026-12-09 22:01，`eval/promote.sh ws90prod`）

**形**：mtpgate4 五条之上，`lane.env` 末段再追加 `export LEGION_DECODE_WALL_SHARE=90`
（后值覆盖 line 133 的 45；同 §52 的 mtpgate4 追加法）。证据链在 anatomy **§69.23**（阶梯
45/60/75）与 **§69.24**（85/90 收官 + 冷 PP 受挤裁决 + promote 三门禁）。一句话账：
C8(131K) 聚合 **78 → 181**（+132%），rider 地板 3.5-4.5 → 19-22，7 流同档近乘算；
受竞争冷 prefill 与 ws45 同水平（中位 0.93×、max 1.02×，判负线 2×）；C4 带不动（86-90）。

- boot `legion-4-20261209-220127`（exe `15c1dd469caf`，logsha12 `b6846369c8cb`），
  DET×3 + IMG + undecl 全过；undecl 的 no_leak FAIL 判为夹具词干自伤（§69.24），探针已修。
- 非 bitwise 票：跨 boot 文本对比失效，后续基线一律同 boot 内配对（既有纪律）。
- 回滚：删 lane.env 末段 PROMOTED 行（或还原 `lane.env.bak-ws90prod-1796824887`）重启即回 ws45。
- 挂账不变：prodbill 混合暖流 TTFT 复查（本 boot 起即可收集）、262K C8、bump-20261209、
  tier-TQ、loop 容量税。

## §56 · qfn loop 上生产 + loop 双尺账 + S82 冷门（2026-12-11 04:30）

**晋升**：lane.env `PROMOTED 2026-12-11` 行（备份 `lane.env.bak-loopqfn-*`）：
`--loop /data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2 --loop-depth 2
--resident-window-budget 983040 --spec-draft mtp-qfn-loop64-Q8_0.gguf` +
`LEGION_KV_VRAM=196608 / LEGION_KV_HOST=884736`。exe=`bin-ledger`(sha b7b1f5e0，
含窗账+字节台账 gauge)。三门禁全绿（DET×3 同 hash、IMG 3/3、undecl NODRIFT）；
DET hash 与非 loop boot 相同 = 短夹具 argmax 未变，质量终判挂 LCB40/GSM8K 面板。
boot 自述 `looped core: 48->64 slots (2 x [16,32) passes 2)` +
`loop share: tensors=452 gib=22.5` —— **loop 容量税为 0**（slot_owner 解，§55 挂账销）。

**loop 双尺账**（boots 002733/020348/035738；文件 `f5/p4w-131072-8-loop.txt`、
`f5/loop-fw-base.txt`、`anchor/rc_rcloop{,_gate0,_gate90}.jsonl`）：

- 冷风暴 C8(131K)：ws0 = 13.2/12.7；**share=90 无帽 = 131.5/135.2（×10.3，摆幅 2.8 %，
  逐流 11-22 无 rider）**。越过非 loop 算术上限 167.8÷1.4≈120 —— 深窗并发的墙让路在
  loop 上不只是补课，是净赚。
- 满窗 C1(262K)：tg **21.1**、cold_pp 786 tok/s、FULLWINDOW-PASS；单步 49.3 ms vs
  非 loop 26.7×1.333=35.6 ⇒ **超算术 +21 % 每窗成本**（gstat 定价 host 相位 vs graph
  capture，挂账）。
- 暖尺（46K 段 ×6 条，rows 1/2/4/6，同 boot 两 pass）：share=0 =
  21.7/33.9/38.1/43.1；share=90 无帽 rows=4 = **35.7（劣于 ws0）** 且暖 turn pp 被拉到
  59.7 s。机制实证：boot 日志唯一 grant 行 `rows=2 share=90 min_rows=1 budget=52443ms
  rounds=344` —— 暖形 2 行买了 52 s 的墙，把同窗新 prompt 的 pp 挤死。rows=6 = 46.95
  名义更高，但该 pass 缓存更暖（build 3-4 s vs 66-82 s），单样本不作数。

**裁决**：无帽 share=90 = 冷尺主药、暖尺毒药（非 loop S81 同构，loop 再证）。生产暂维持
ws=0；解锁 ×10 冷账需要按"这一步的 prefill 集是否真冷"发放，而不是按行数。

**S82 冷门（commit 5fe8830，binary `bin-coldgate`）**：
`LEGION_DECODE_WALL_COLD_MIN_TOKENS=N`（默认 0 = 现行为）——仅当本步 prefill 集中存在
`prompt.len() - n_past >= N` 的行才发放墙预算；`WallLedger.blocked` 计数被门挡下的发放，
经 `legion_engine_wall_blocked` gauge 出账。位中性（不改每行输出序列，只改窗内步墙分配）。
验证协议（boot B，同 boot share-file 拨 0↔90）：暖 rowcurve 两 pass 应重合（门中性）；
冷风暴 C8 应复现 ×10（门放行）。通过 ⇒ 定档 `ws=90 + COLD=65536 + MIN_ROWS=1`，
gate 复锚 + bootfacts 归档。

## 57. S83 · 正确的 bump 合并、4/6 卡满窗阶梯与冷层的形状账（2026-12-11）

### 57.1 bump 重做（一次真实的操作错误，记在此以免重犯）

`bin-bump1211` 是从**错误的基**上长出来的：merge 的父一是 `4a66996c`（`origin/nvfp4-folded-moe`
的尖），不是 loop/S82 线的 `ba0a1248`。 resulting tree 没有 conv-tier、没有 `--loop`、没有 S82
冷门，boot 直接死在 `--conv-disk` unknown arg。教训不是"解冲突要小心"，而是**合并前先钉住
`git log --format=%p` 的两个父**——一个 merge commit 的可用性由它的**第一父**决定，而第一父在
worktree 里看不见，只在 commit 里。

正确的合并 = `106bf1ae`（upstream `46fd68f9`）+ `52b779ac`（upstream tip `d940f6c4`），
第一父 `ba0a1248`。冲突 10 处（`lm.rs` 5、`hf/mod.rs` 4、`lm/tests.rs` 1），模式统一为**两侧全保留**：
我们加 loop/conv-tier/wall 字段，上游加 glm/mtp-sparse/vram-trace 字段。两处需要真判：

- `lm.rs` 的 `prompt_graphs`：保留我们的 `capped_graphs()` 封顶，再接上游的
  `saved_states_make_room()`（`fit` 要 `mut`）。丢任何一边分别是"忽略 `--prompt-graphs`"和"小卡放不下 saved states"。
- `vram_trace` 的 `after()` 放在墙轮次**之后**：轮次是这个引擎步的一部分，VRAM 窗口应当含它，
  且 `steps` 每迭代只加一次。

两处冲突之外的类型断裂（文本干净、类型不干净，`cargo check` 才抓到）：上游新的
`ExpertRefs` 初始化缺我们的 `scale` 字段（`src/model/glm_dsa.rs:631` → `scale: None`），
上游 #1378 的测试把 `Backend` 绑成非 `mut`（`src/model/qwen4/tests.rs:464`）。

上游本轮带来的、正打我们挂账的件：`--expert-warm-refill`（默认 2048，纯放置、同输出，
正是"复活后 hit_rate 爬 15-20 s"那笔）、`#1369` short lend、MTP 缓冲 OOM→spill 与回 VRAM、
`LEGION_DEBUG_VRAM_TRACE`、`--decode-fuse`、`--nvfp4-mmvq-glu`。

### 57.2 4 vs 6 卡：同一 binary（`bin-bump1211b`）、同一 loop 生产形的满窗阶梯

夹具 `eval/fullwindow.py`（`prompt+gen == 262144` 不变式），配 2 s 采样器 `eval/6cap.sh`
（每卡显存 + 引擎 gauge）。两轮各 3 个并发档，均在生产静默、端口=生产端口的独占 boot 上跑。

| 档 | 4 卡 tg/流 | 4 卡聚合 | 6 卡 tg/流 | 6 卡聚合 | 262K 冷 prefill（中位） |
|---|---|---|---|---|---|
| C1 | 18.3 | 18.3 | 20.6 | 20.6 | 410 s vs 381 s（6 卡 +7.6 %） |
| C2 | 14.3 / 14.0 | **28.2** | 13.1 / 14.5 | **27.6** | 同上 |
| C4 | 见 57.2.1 | 见 57.2.1 | 9.8 / 9.2 / 9.3 / 8.9 | **37.1** | 同上 |

峰值显存：4 卡 13.2-14.0 GiB/卡，6 卡 12.9-13.9 GiB/卡（`memory plan` 自述专家缓存
24.7 GiB/9599 槽 vs 39.4 GiB/15296 槽——**+59 % 常驻专家槽没有换来 C1-C2 的速度**）。

**读数**：

1. **聚合曲线是次线性的同一条**：两档卡数都是"每翻一倍并发 ×1.34"。多 2 张卡不改变斜率，
   只改变并发上限（6 卡能同时挂 6 个满窗，4 卡挂 4 个）。
2. **每窗成本才是天花板**，与 §54/§55 的结论一致：卡数在"每卡层数变少"上买到的是专家常驻
   槽位，而深窗 tg 由专家乘积（61 %）+ host 相位决定，卡数对它边际≈0。这轮把它从推演变成实测。
3. **6 卡唯一确定买到的仍是 PP**（+7.6 %，比 wave19 的 +25 % 小得多）：loop 把每遍的层数
   ×1.333，深窗 PP 的可用并行度已被 stage 数吃满，再加 2 卡只多摊薄每岛的内存带宽
   （拓扑：GPU 0/1/2=node0，3/4/5=node8，跨岛是 SYS/PCIe+OPI；4 卡=2+2，6 卡=3+3）。
   **每节点内存带宽是常数，卡越多每流分到的越少**——这是"基本整个过程 GPU1 load 攀升、其余围观"的另一半解释。
4. 口径警示：6 卡两档的输出长度更短（C1 264 tok vs 4 卡 484 tok，loop 在两种 stage 形下
   采样到不同 EOS 位置），单流 tg 的差值不可当精度用；聚合与 prefill 两列才是这轮的结论载体。

### 57.2.1 4 卡 C4 的真实账（boot 12:53，`bin-bump1211b`，生产形）

表面数字骗人：harness 报 `sum_tg 52.9`（各路自己的速率相加），但它跑在
**span = 1225.76 s** 上，四路各产 484/512/512/524 token ⇒ **真实聚合 = 2032 / 1225.76 = 1.7 tok/s**。
四路 ttft 依次 393 / 806 / 1199 / 440 s——**四条流从来没有同时解码**。

拆成两层，顺序不能颠倒：

1. **准入预算先杀死了第 4 路**。今天 loop 上生产那行（`lane.env:192`/`:206`）把
   `--resident-window-budget` 从 1310720 降到 **983040 = 3.75 个满窗**，而 4×262144 = 1 048 576
   已经越过它——第 4 条深窗**在这份配置下永远进不来**，只能排队（实测队列 429-480 s）。
   预算之下的池容量其实是够的：`--kv-cache-tokens 196608 + --kv-host-tokens 884736 = 1 081 344`
   tokens（16 654 块）≥ 4 窗 + 生成余量 1 050 624。也就是说**这是配置选择，不是硬件极限**。
2. **排队的那条把缓存丢了，而冷层当时救不回来**（§58）：fire 阶段每条仍付 342-801 s 全量 prefill。

对照 6 卡同件同形（boot 11:55 / run 12:25，`f6/fw4-122520`）：四条全部 `cached_tokens=261632`、ttft
0.78-1.38 s、span 52.89 s、ctok 508/447/462/343（三条提前自然收束）。harness 报
`sum_tg 37.1`，按"总产出 ÷ 总墙钟"是 **33.3 tok/s**——**六卡的暖路 C4 真值是 33 档，
不是 37**（差异全部来自三条没跑满 508）。6 卡形的预算是 1 605 632 tokens（6 窗），
所以它本来就允许四路同窗。

**形状臂（15:28-16:28，`bin-tierwhy`，预算仍是 983040，4 卡）**

| 臂 | span (s) | 真实聚合 | ttft 四路 (s) | tg 四路 | 盘上状态 |
|---|---|---|---|---|---|
| `--pipeline-groups 4`（生产形） | 527.84 | **3.85** | 156.8 / 501.4 / **0.71 / 0.69** | 12.74 / 19.32 / 6.52 / 6.56 | 两条命中冷层复活（秒级），两条冷灌 |
| `--pipeline-groups 2` | 1289.70 | **1.58** | 835.2 / 1262.8 / 912.3 / 414.5 | 11.35 / 19.04 / 14.07 / 11.65 | 四条全部冷灌（臂间盘态不同，见下） |
| `--pipeline-groups 1` | 1274.22 | **1.59** | 415.3 / 824.8 / 1246.6 / 892.1 | 9.93 / 11.15 / 18.52 / 14.27 | 暖场四条都 4.7-4.9 s 复活成功，开打后又回到 415-1 247 s 排队 |

（g1 那轮的 harness 客户端随 tmux 服务端一起没了，但 `.fw` 落盘完整：**三臂聚合 3.85 / 1.58 / 1.59**，
引擎成孤儿直到 17:19 收。）

读这四行要小心三件事：

1. **预算 983040 下根本没有"四路同窗"这回事**——第 4 条只能排队，所以臂与臂比的是
   "三条谁先解码 + 第四条什么时候挤进来"，不是批处理形状本身。
   g1 那一轮最干净：**暖场四条全部 4.8 s 复活成功**（冷层已经能用），开打时 `queue_ms`
   仍是 415-1 247 s ⇒ 慢的全是**准入排队**，四条解码速率 9.9-18.5 tok/s 各自健康。
2. **臂间的盘态不同**：g4 那轮有两条是从上一轮（13:19）留下的块里复活的，g2 那轮四条全冷。
   冷灌一条 262K 就是 300-1 300 s，它盖过任何形状差。**形状差只能读"同一次 boot 内第 2 遍"**
   （第 1 遍写盘、第 2 遍才是暖对比），这就是 `eval/s85.sh` 的 C 段每个臂跑两遍的原因。

顺带一条被这三行证实的推断：**三臂的 tg 均值都在 10-19 一档，差别全在 span**——
即"谁在等谁"，不是"谁算得慢"。生产形（groups 4 / min-group 1）在 262K 深窗带上的问题
不是算力，是**准入与排队的串行化**；预算抬到 1 056 768（4 窗 + 8 192 生成余量，
**不动宿主池、不削专家缓存**）才是这一档该先做的实验。

**因此 57.2 的"4/6 卡聚合只差 1.34×"这一条要打折读**：4 卡那一列里，C4 不是"批得慢"，而是
"没批"。修完 §58 再按预算臂重测（`eval/s84b.sh`），4 卡的 C4 才有资格和 6 卡比。

### 57.3 冷层的形状账：一次形状变更 = 一次冷层重建

`conv_tier::Signature` = `model / pack / digest / quant / block_bytes / block_tokens`，而
`digest` 与 `block_bytes` 都从 **stage 几何**导出（`Executor::kv_block_bytes()` 是各 stage
`bytes_per_block` 之和）。于是：

- 换卡数（4↔6，stage 8↔12）、换 `--served-model-name`、换量化、bump 改了 KV cell 布局
  （#1378 把 indexer pool keys 打进自己的缓存）——**任一**都让盘上旧条目全变 `foreign`；
- 实测本轮：bump 后 4 卡 boot 自述 `live 0 blocks ... 114890 foreign entries 338.6 GiB held to the cap, 28658 stranded`，
  同一目录里 08:2x 的两个旧形 boot 是 `live 4883 / foreign 109986`；
- `stranded` 的成因在 `adopt_block()`：认领邻居文件时按自身 `block_bytes` 量尺寸，不符即弃
  （截断写也 hash 得出自家 key，只有尺寸能证明它是这个池放得下的块）。

**不是缺陷**：`trim()` 明确把邻居条目一并列入 LRU 候选并 unlink 其 blob——注释原话是
"这就是防止一次几何变更留下几百 GB 无人认领的东西"。所以配额会自清，不需要新补丁。
需要的是**运维账**：切形状之后，返回的长会话在冷层重新攒起来之前一律走全量 prefill
（262K ≈ 6-7 分钟/条），这段窗口的 TTFT 成本要按"每条返回会话付一次冷算"计。

**挂账（不做）**：按几何分子目录（`<dir>/geom-<hash>`）让 4/6 两种形状各存一份暖数据，
切回来即可立刻复用。代价是同一盘上多份缓存、需要按目录 LRU 清旧；收益只在"频繁切形状"时才成立，
而我们的目标是把形状钉住。触发条件：若 4↔6 切换成为常态（例如白天 4 卡、夜间 6 卡做批量任务），再落这个补丁。

## 58. S83b · 冷层自己写的块自己认不出（2026-12-11 14:10-15:3x，`tierwalk` 定案）

### 58.1 现象：重启之后 262K 一律冷灌

`eval/xboot.sh 4`（同 binary、同形状重启，只验证"上次写进盘的还能不能用"）：

```
conv tier: live 0 blocks 72 states 348.7 GiB (0 missing, 114890 foreign entries 338.6 GiB
           held to the cap, 23611 stranded, 0 v3 migrated), restore on
warm 0 ok=True ptok=261660 ttft=344.14        # 应当是秒级
health: hydrated_tokens 0 blobs_ok 0 states_ok 0 stranded 3017
```

盘上 136 748 个块 / 387 GiB，**一个新 boot 一个都用不上**。后果直接落在生产口径上：每次重启
之后返回的长会话一律付 6 分钟全量 prefill，而"深窗并发上不去"的测量里始终混着这笔。

### 58.2 定位：三类签名对账 + 一次审计

对 `manifest-*.json` 与 blob 实际字节数对账（脚本 `ac922:/tmp/{sigs,sigbytes,dig,blobs}.py`）：

| 形状 | manifest 声明的 `block_bytes` | blob 实际字节 | 条目数 | 判定 |
|---|---|---|---|---|
| 6 卡形 | 1 359 872 | 1 359 872 | 109 986 | 自洽 |
| **本 4 卡形** | **1 835 008** | **1 769 472** | **22 849** | **全部 stranded** |
| 旧 4 卡形（无 loop） | 1 769 472 | 1 769 472 | 4 883 | 自洽 |

差 **65 536 字节**。第一反应是 `--spec-draft` 的 MTP 头池（它的 `bytes_per_block` 正好 65 536），
于是有了"签名含 MTP、写侧不含"的假设和第一版补丁 `bin-tiersig`——**它没修好**（两轮仍 344 s），
但把问题从猜变成了量：新程序自己写的 blob 实测仍是 1 769 472 字节。

改成逐池审计（`Executor::conv_block_audit`，boot 说一次）才看见真相：

```
conv tier: pool stage 0 counts 212992 bytes in a block, the dump can address 204800
... stage 1 .. stage 7 同一形状
```

**8 个 stage 各差 8 192**，合计正好 65 536。差值的性质到这一步已经清楚：**块长统计和块内容
走的是两套枚举**；但"每一层里具体是哪一份字节被多记"当时还不能定——`bin-tierwalk` 的审计只认识
"分层张量没有宿主区"这一种情形，所以它打印了"no single tensor explains it"。逐层对账的仪表在
`3f9204f9`（`block_layer_diff`：每层"记了多少 / 命名了多少"），它排除了 MTP 头假设、也排除了
"层不拥有缓存"假设，剩下的候选（池键 `cache_pkey-*` 无写侧分支、紧凑层的粒度算法不一致）
由 `bin-tierwhy` 的一行 boot 日志裁决。

### 58.3 根因：`bytes_per_block` 按维度算，块按"自有层"算

- `KvPool::bytes_per_block`（`state.rs:744`）遍历**每一个非 ring、有 dims 的层**，加
  `cell_bytes` + 索引缓存 + 池键；
- `KvPool::block_walk`（`state.rs:874`）只遍历 `source[il] == il` 的**拥有缓存的层**，
  `block_template`（写侧）和 `set_block`/`set_blocks`（回填侧）都按它走。

`bin-tierwhy` 的 boot 行把它钉死了：差额**逐层点名，每 stage 两份 4 096**，层号 3 与 7、11 与 15、
…、59 与 63，八个 stage 同形，合计 8 × 2 × 4 096 = **65 536**；原因串是
`bytes of a pool key the dump has no branch for`。多记的那一份是 **#1378 的打包池键缓存
`cache_pkey-{il}`**：`bytes_per_block` 按 cell 记了它（`state.rs` 里 `+ t.nb()[1]` 那一项），
`block_template`/`set_block` 却根本没有它的分支。

> 写盘是对的，回填是对的，**两者一致**；只有"一块该有多大"这个数虚高 65 536。

`adopt_block` 用长度当唯一可寻址证明（`src/engine/lm/conv_tier.rs:406`：邻居文件按自家块长量尺寸，不符即弃——
注释里写得很清楚，截断写也算得出同样的哈希，只有尺寸能证明放得下）。结果程序把自己写的每一块
都判成"放不下的外来块"。**这是自写自弃，不是数据丢失**：盘上的字节一直是完整正确的——
也正因为如此，虚高的声明只是让块"用不上"，而没有让它"用错"。

### 58.4 修法：块长按写/读同一条 walk 算

`KvPool::conv_bytes_per_block()`（`state.rs`）——按 `block_walk` 的枚举求和，即 `block_template`
真正命中的那些张量；`block_layer_diff` 报告每一层"记了多少 / 命名了多少"，`block_unaddressed`
把原因写成可读的一行。三处接入：

- `Executor::conv_block_bytes()` = 各池 `conv_bytes_per_block` 之和（`exec.rs`），签名取自它
  （`lm.rs:7094`）；
- `conv_hydrate_block(s)` 的切分偏移同口径；
- `set_block`/`set_blocks` 的长度断言同口径（原来断 `bytes_per_block`，那是"池该分配多少"，
  不是"块该有多少字节"）。

**分配仍用 `bytes_per_block`**：共享层确实要占缓存内存，只是它在块里不该被记两次。
数值路径未动，块集合一模一样，只是长度声明改对。

> **这一版留了一笔债，§59 还。** 虚高的 65 536 不是"没人读的余量"，而是打包池键：
> 把声明缩到写侧口径，复活就从"永远不发生"变成"每次都少读一份缓存"。
> 池键是**增量缓存**（`qsa_pool_keys` 只为本步补全的池写行，`fill()` 里目标行
> `new_rep = cell(blocks, last)`），不是每步从原始索引键重算的东西；打分却读整段历史
> （`qsa_top` 的 `inp.pool_cells`）。所以块里没有它 = 复活后的会话拿陈旧字节选块。
> 速度是回来了，**答的可能不是同一个问题**。

boot 现在会说一次：

```
conv tier: cache counts 1835008 bytes per block, a block carries 1769472 - the rest is
           shared layers' bytes and unreachable tiers, which no payload has
conv tier: pool stage 0 counts 212992 bytes in a block, the dump can address 204800 -
           layer 3 (bytes of a pool key the dump has no branch for) (4096 B),
           layer 7 (bytes of a pool key the dump has no branch for) (4096 B)
conv tier: live 4099 blocks 13 states 385.8 GiB (0 missing, 133410 foreign entries ..., 0 stranded, ...)
```
（`bin-tierwhy` 实录：stage 0-7 同形，层号 3,7 / 11,15 / … / 59,63。§59 之后这一行应当消失——
差额由补分支消化，而不是由缩声明消化。）

### 58.5 验证（`bin-tierwalk`，4 卡，8099 loopback，两轮同形重启）

| 轮 | 结果 |
|---|---|
| 第 1 轮（盘上旧数据全 foreign） | `warm 0 ttft=341.69` 冷灌，写盘 4 099 块 |
| 重启后第 2 轮 | `blobs_ok 8176`、`tokens_hydrated 523264`、`states_ok 2`、`stranded 18` |

`stranded` 从 **22 849 → 0**（新口径下无长度不符），复活路径活了。**344 s → 秒级**这一档第一次真正成立。

遗留三笔，都记着不藏：

1. **旧的 136 461 条救不回来**（385.8 GiB）：它们 manifest 里写的是错误的 1 835 008，新签名是
   1 769 472 → 判 foreign。要么等 trim 自然清（配额 512 GiB，超出即淘汰），要么手工删目录重建。
   **不做迁移兼容**：兼容代码要永久背着"两种块长"的分支，代价大于 385 GiB 的重灌。
2. **`stranded 18`**：复活轮里仍有 18 块长度不符，是个位数、不影响结论，但值得在下一次审计里看清
   （怀疑是关盘时在写的尾块）。
3. **形状臂的第一轮 g4 仍然冷**：`live 4099 blocks` 已认领，但 `warm 0` 报 `cached_tokens=0` /
   342 s。说明 harness 的暖场语料与 xboot 写的链不是同一条（或链前缀不同）。**这不影响 §58 的结论，
   但影响形状臂数据的解释**，已列为下一步要读的第一件事。

### 58.6 这一节的实际价值排序

- 修好的不是速度，是**运维账**：重启不再等价于"所有长会话全量重算"。
- 它同时是深窗并发测量的**前置条件**：不修，任何 C4 数字里都混着 4×342 s 的冷灌，
  形状比较无从归因。
- 它暴露了一条更普遍的配置教训：**块长与池分配是两套枚举**，凡是"按维度算容量"的地方
  （`--kv-host-tokens` 的宿主池预算、盘配额）都该问一句"共享/别名层是不是被记了两次"。

## 59. 池键进块：`754eada9`（S84，2026-12-11）

§58 把复活路径接通，代价是让复活少读一份缓存。这一节把它补齐：**一块该带上它自己的池键**。

### 59.1 布局事实（读码所得，`state.rs` / `qwen4.rs`）

- 打包池键张量 `cache_pkey-{il}` 是 `[indexer dim / kpool, cells + QSA_SCRATCH×kpool + kpool]`
  的 F16；`pkey_view` 给出行长 `indexer dim`、**行距只有一格的 1/kpool**，所以池键行是**互相重叠**的视图。
- 写侧 `fill()`：`new_rep.push(cell(s.blocks, last))` —— 键写在它**最后一个成员**那一格开始的
  `kpool` 格里；`pkey_pool()` 要求 `KV_BLOCK % kpool == 0`，于是一个池的成员绝不跨块。
- 于是：**块 b 的所有池键 = cell 区间 `[64b + kpool − 1, 64b + kpool − 1 + 64)`**。
  它自己开头的 `kpool − 1` 格属于**前一个块结束的那个池**；它自己结束的池伸到后面 `kpool − 1` 格。
  `qwen4/tests.rs` 里那条 `assert_eq!(spans[0].0, (kpool - 1) * 64)` 就是这个偏移。
- 缓存是分页的（`kv/blocks.rs:207` 从空闲栈 `pop`，会话的块号**不保证相邻**），所以这个偏移是
  **按物理块号**成立的：谁持有下一个块号，谁的头几格就归上一个块的尾池用——自己的写侧从不会去碰它
  （每块的池键流从第 `kpool−1` 格才开始铺）。补分支不会踩到别人的会话。
- 字节账：**没变**。`bytes_per_block` 早已按 cell 记了这份键（64 B × 64 格 = 4 096/层/块），
  补上分支只是让块真的带上它。盘、宿主镜像、VRAM 配额一个字节都不多要。

### 59.2 改动

- `KvPool::pkey_base()` / `pkey_shift()`（`state.rs`）：块模板里给池键一条自己的入口，基址带偏移。
- `block_template`、`set_block`、`set_blocks` 三处同一条 walk 加分支（顺序 k, v, idx, **pkey**，
  与 `cell_tensor_bytes` 一致）。
- `block_layer_named_bytes` 计入它 ⇒ `conv_bytes_per_block == bytes_per_block`，
  `block_unaddressed` 的池键情形变为不可达（留着当哨兵）。
- `conv_tier::FORMAT` **4 → 5**：4 号块里没有键可给，判 foreign 是**构造上正确**，不是将就。
  旧 manifest 不迁移（迁移要"块长相容"，而 4 号块恰恰少一段），盘上等 trim 清。
- 单测 `conv_blocks_carry_packed_pool_keys`（`qwen4/tests.rs`）：断言"需求量 == 可寻址量"、
  块 1 的键落在 cell 7 而不是 cell 0、且水合**不得**改写块开头那 `kpool−1` 格。

### 59.3 验收判据（`eval/revivetext.py`，只打印摘要哈希，不打印正文）

同一份 262 144 的满窗语料，贪心续写 508 token，跨一次进程重启比两次答案：

| 臂 | 期望 |
|---|---|
| `bin-tierwhy` 复活（盘上是 4 号块，缺键） | 若与冷灌答案不同 ⇒ §58.1 的质量债**实证成立** |
| `bin-pkey` 冷灌 | 写 5 号块，给出基准答案摘要 |
| `bin-pkey` 复活 | **摘要必须逐位相同**，且 `ttft` 秒级、`conv tier: hydrated blocks≈4 096` |

实测（4 卡，8099 loopback，同一份 261 636 token 语料，贪心 508，`f6/revive-*.json`）：

| 门 | 阶段 | cached | ttft (s) | ctok | finish | 答案摘要 |
|---|---|---|---|---|---|---|
| **A** `bin-tierwhy`（块内**无**池键，FORMAT 4） | 冷灌 | — | 341.67 | 508 | length | `6bfb829e…` |
| | 复活 | 261 632 | **4.82** | **322** | **stop** | `dbf244d4…` |
| **B** `bin-pkey`（块**带**池键，FORMAT 5） | 冷灌 | — | 341.97 | 508 | length | `27ace64f…` |
| | 复活 | 261 632 | **4.79** | **508** | length | **`27ace64f…`（同一份）** |

- **A 判负（质量债实证）**：复活只花了 4.8 s（`hydrated blocks=4 088`，§58 的速度是真回来了），
  但**答的不是同一件事**——冷灌跑到窗口边缘（`finish=length`，508 token），复活后 322 token 就
  自己收束（`finish=stop`）。对代理流量，这就是"长会话重启后偶发提前收尾 + 内容漂移"。
- **B 判过**：同一协议下摘要逐位相同，且复活仍是秒级。⇒ 速度不是拿正确性换的。
- **诚实记一笔口径**：A 的冷灌摘要与 B 的冷灌摘要**不相等**（`6bfb829e` vs `27ace64f`），而两个
  二进制的差别只在冷层块布局，不该动冷灌数值。两种解释必须分开：跨 boot 的冷灌本身不可复现，
  或 A 那轮的盘上残留（该目录有上一轮被中止的 boot 写的 18 块 + 5 状态）介入了。
  对照已排队（`eval/s85d.sh`：同二进制、清目录、两次冷灌比摘要）。
  **在对照落地前，A/B 的读法只认"同一次实验内部"**：B 的 PASS 是自证（冷==复活），
  A 的 FAIL 由计数器 + 代码路径共同支撑（块内确实没有那份缓存）。

### 59.4 运维口径（读码修正过一次，此处为准）

**先纠正一句直觉**：升到这个二进制之后，旧的 4 号盘块**不是**"判 foreign"，是**隐形**。

- `scan()` 只对 `format == FORMAT || format == FORMAT_LEGACY` 的清单建模，其余整片 `continue`
  （`conv_tier.rs:389`）。4 号清单因此既不进 live 图、也不进 `Foreign` 图。
- `trim()` 只遍历这两张图挑受害者（`conv_tier.rs:1513-1517`）⇒ 隐形块**永远不会被 unlink**。
- `flush_shards()` 用 live+foreign 重写整个分片并把 `format` 写成 5（`conv_tier.rs:1595-1624`）
  ⇒ 被重写过的分片里，旧条目连"记录"都没了，**盘上字节成了无人认领的泄漏**。
- 现网实证：`/data/cache/conv-tier-prod-nvf` = **397 GiB / 256 片全部 format 4 / 141 688 条目**。
  这 397 GiB 在新二进制上既不服务复活，也不计入配额，也不会被回收。

**所以切换必须搬走目录，不能就地升**（一次性冷灌的代价无论如何在所难免，搬走只是把它变得可见、可回滚）：

1. 停引擎（断流=停进程，不是防火墙）。
2. `mv /data/cache/conv-tier-prod-nvf /data/cache/conv-tier-prod-nvf.v4-$(date +%Y%m%d)`。
   `/data` 现有 2.6 TiB 空闲，同一文件系统内 rename 不复制字节。
3. 起新二进制（空目录，FORMAT 5 从头写）。健康 + GEOMETRY-PASS 后交还流量。
4. 观察一个业务日，确认复活计数与答案摘要正常，再删归档目录。

**后续小件（记账，非今晚）**：`Scanned` 应报出被跳过的旧格式分片数与其条目字节，
启动行里可见——"隐形死字节"这个 bug 类在历史上已经把生产冷层从 128 GiB 名义值养到 264 GiB 过。

- 复活不再等价于"内容可能不对"，所以 §57 的深窗并发测量才可以用盘上复活来配平。

### 59.5 准入预算：983 040 把第 4 路永久关在窗外（实测，非推测）

`lane.env` 里 `--resident-window-budget` 出现三次，last-wins 之后生效的是 **983 040**：

| 行 | 值 | 结果 |
|---|---|---|
| `lane.env:7`（基础 `LEGION_EXTRA`） | 1 310 720 | 被后面覆盖 |
| `lane.env:192`（loop 定档那行） | 983 040 | 被后面覆盖 |
| `lane.env:206`（CUT6 之后） | **983 040** | **生效值** |

- 983 040 ÷ 262 144 = **3.75 个满窗** ⇒ 四条满窗会话永远只有三条能进窗，第四条只在窗外排队。
- 但池子本身装得下四条：`--kv-cache-tokens 196608`（VRAM）+ `--kv-host-tokens 884736`（宿主）
  = **1 081 344** ≥ 4 × 262 144 = 1 048 576。**是预算写小了，不是容量不够。**
- 抬到 **1 056 768**（= 4 满窗 + 8 192 余量）的代价，同一台机同一配置，实测启动自述行：
  专家缓存槽 **9 599 → 9 566（−0.33%）**，宿主池字节不变，`gib` 差在小数点后第三位。
  日志：`logs/legion-4-20261211-162749.log`（983 040）对 `logs/legion-4-20261211-174207.log`（1 056 768）。
- 直接后果：§57 那条"4 卡 g4 span 527.8 / agg_real 3.85"的读数里，第 4 路慢**不是算得慢，是没进窗**。
  聚合上不去的第一层原因是准入排队，不是算力，也不是轮转窗（`lend`）——见 §57 的 tg-by-others。

**形状臂（`eval/s85.sh` C 段，进行中）**：同一二进制 `bin-pkey`、同一预算 1 056 768，
`--pipeline-groups` ∈ {4, 2, 1}，每档同 boot 两遍 n=4（`eval/fwparse.py` 读 `sum(ctok)/span`）。
判据与读数见 §59.6；预测只有形状一项：生产带 `--spec-depth-stop 65536`，262K 深窗**不开草稿**，
而 `src/engine/lm/pipe.rs:100-125` 的账是"无 MTP 时 4×1 组 = 94 < 整步 101"，故 decode 段 groups=1 应占优；
但冷灌段 groups 越多、prefill 并行度越高（§57 三臂里 g4 span 527.8 对 g2/g1 的 ~1 280，差 2.4×）——
**两段的最优形状相反，这就是这组臂要量的东西**。

### 59.6 p4 臂第一遍（`f6/fw4-174300.fw`，boot 17:42，预算 1 056 768 / groups 4）

四条 262 144 满窗、贪心 512、同 boot 第一遍（盘上目录 `conv-tier-s85c` 当时是空的）：

| 量 | 读数 |
|---|---|
| span | **873.4 s** |
| 每路 ctok | 508 / 508 / 508 / 508（四条都跑满，无一失败） |
| `agg_real = Σctok/span` | 2.33 tok/s |
| 每路 ttft | **846.4 / 450.5 / 0.71 / 0.72 s** |
| 引擎 `request done` | 两条 `prefill_seconds=446.2`、`842.2`；`decode_tok_s=13.2`、`18.9` |
| 窗口成形诊断（**整 boot 27 个 1 秒窗累加**，`pipe.rs:155` 的 `FormationBill` 每秒清零，单行读数无效） | `veto_shape=300`、`single_seq_steps=301`、`subgroup_steps=0`、`formed=1`、`veto_prefilling=1`、`veto_lend=0`、`veto_cache=0`、`veto_geometry=0`、`starved_seq_steps=301`、`max_decoding` 合计 28（均值 1.04，峰值 2） |
| 逐步 `rows` 分布 | rows=1 占 19、rows=2 占 26（从没出现 rows=3/4） |
| 解码墙账（`slo.rs` 族） | `window_s=407 grants=1 rounds=282 ms=36050 max_budget_ms=104220` ⇒ 407 s 里解码只占 **36 s**，282 轮 × 128 ms |

三条结论，按可信度排：

1. **窗口不是被"批不动"卡住的，是压根没有第二行可批**。整 boot 的账把两种情形分开了
   （`pipe.rs:151-154` 的注释就是为这个而写的）：`single_seq_steps=301`（那一刻只有一条序列在等，
   是**工作负载**）对 `subgroup_steps=0`（有 ≥2 条却因 `--pipeline-groups/min-group` 组不起来，才是
   **我们的配置**）。所以**groups 这一档没有可调的钱**，p2/p1 两臂在 decode 段预期差别很小；
   `veto_lend=0`、`veto_cache=0`、`veto_geometry=0` 同时把 §57 解剖文档的 `lend`（`lm.rs:7903`）
   归因判负——**记账，别再往那个方向下注**。
2. **这一档是 prefill 受限，不是 decode 受限**。407 s 的墙里解码只占 **36 s**（282 轮 × 128 ms），
   其余是 prefill。四条冷 262K 互相拖垮：空场单条 **341.97 s**（§59.3 门 B）→ 同刻两条 **450 / 846 s**
   （1.3× / 2.5×），且其中一条在波内被挤出、**重灌 446 s**。于是预算抬到 4 满窗后 span 从
   527.8（3.75 预算）涨到 **873.4**：抬预算的红利只在稳态驻留，冷灌风暴里它反而放进更多冷行。
   **两件事必须分开定档**（预算=稳态驻留上限，冷行并发=风暴整形，不是一个把手）。
3. **冷档别看 `agg_real`**。873 s 里 840 s 是 prefill，`Σctok/span = 2.33` 度量的其实是
   "prefill 吞吐 + 谁被挤出"。冷档要读的数是 **span** 与**每条的 prefill_seconds**（风暴总时长与公平性）；
   聚合 tg 只在暖档可比（同 boot 第二遍 / 复活后），这正是每 boot 跑两遍的理由。
4. **新坐实的第二条天花板**：`--kv-cache-tokens 196608` 只有 **0.75 个满窗**能压在 VRAM 上。
   四条满窗的 KV 名义装得下（4 × 262 144 = 1 048 576 ≤ 196 608 + 884 736 = 1 081 344，余量 3.2%），
   但同窗解码的行要把工作集压在 VRAM，池子只有 0.75 窗 ⇒ **行数靠轮转**，
   实测 `max_decoding` 峰值 2、`rows=2` 只占少数步。
   这是 §57"行间专家读不共享"之外独立的一条：**深窗同窗行数被 VRAM 侧 KV 份额限死**。
   它的价格可以算：每 +131 072 token（半窗）≈ +0.55 GiB/卡。当前四卡 NVML 读数 10.5-11.6 / 16 GiB，
   所以还有约 +0.5 窗的空间；再往上就要从专家缓存里换，而那正是 §57 的 61% 主项——**不划算**。

待同 boot 第二遍（四条都已驻留）与 p2/p1 两臂出来之后，再定"预算 × groups"的甜点位。
**（本条第 1 结论已被 59.8 推翻：`subgroup_steps=0` 在管道激活时是记账盲区，不能用来判 groups 无钱可赚。）**

### 59.8 形状账读错了：`seqs=1` 是我们自己切的（代码 + 实测双向对上）

59.6 第 1 条用 `subgroup_steps=0` 断定"没有第二行可批，是工作负载不是调度"。读了 `step_piped` 的
调用顺序之后这条**不成立**，原因是同一段代码里两处相互咬合的事实：

1. `pipe.form(decoding, ...)` 把序列从 `decoding` 里**整体搬进组**（`pipe.rs:83` 的 `std::mem::take(decoding)`（`form` 在 `pipe.rs:79`））。此后管道激活，每步在 `pipe.rs:272` 之前就被
   `formation_note(..., decoding.len(), ...)` 记账，而 `decoding` 已经是 **0**。
2. `formation_note` 的判据是 `if waiting < 2 { b.single += 1 }`（`pipe.rs:206-207`），
   `groupable = groups_of(waiting,...) >= 2`（`pipe.rs:267-271`）也跟着变成假。

⇒ **只要管道在跑，账本就是 `single_seq_steps ≈ veto_shape`、`subgroup_steps = 0`，与真实并发无关。**
59.6 读到的 301/300/0 正是这个形状，而不是"单流串行"。同一个 boot 的 `max_decoding=4`
（`pipe.rs:230`，取 `waiting` 的峰值，只在成组那一刻非零）才是真实并发。

真实并发确实到过 4，而窗口里确实没批：S86 暖臂（`logs/legion-4-20261211-183943.log`）的
`piped round timing` 整 boot **500 条全是 `seqs=1`**（`seqs=2` 0 条），
`in_flight=3`、`batch=4`，`round_ms` 均值 12.5，每路 `decode_tok_s` 9.39-9.63。
换算与实测对得上：4 × 508 = 2 032 个 token × 每 token 一个单序列 round ≈ 54 s 的
`seconds=`，`Σctok/span` 31.6-31.9 ≈ **一条流满速**（§57 快道 30-34）。
**四条流在时间上轮转，不在同一个 round 里**，所以没有乘算。

机制在 `groups_of`（`pipe.rs:112`）：`k = min(n_groups, n / min_group)`。车道现在跑
`--pipeline-groups 4 --pipeline-min-group 1`，n=4 ⇒ **k=4、每组 1 条**——每组一个 round，
round 里只有一条序列，权重读自然无法在序列间共享。上游对同一件事的定价在
`pipe.rs:99-107`（`DEFAULT_MIN_GROUP = 2` 的注释）：四卡 #752 实测"四组各 1 把每个 stage 填满
但不更快"，**带 MTP 时 2 组各 2 = 110**，不带 MTP 时 2 组各 2 = 94 **输给整步 101**。

顺带把 MTP 这一档的现网读数钉住：同一 boot 的 `rows` 分布 **rows=1 占 500、rows=2 占 1、rows=3 占 2**
（`rows` 是一个 round 内 MTP 验证补出来的行，不是序列数，见 `pipe.rs:325-326` 的注释）
⇒ 深窗暖路上 **MTP 实际没有参与**（`verify=false` 为主），上游那句"不带 MTP 整步更好"的分支，
才是我们该对照的那一支。这与 §57 之后"MTP 对长上下文无增益"的旧账一致，也说明
`--spec-depth-stop 0` 这条 dev 值本身没有掩盖任何红利。

可检验的两臂（`eval/s86c.sh`，只动形状，镜像/预算与 59.7 紧贴档同）：

| 臂 | `--pipeline-min-group` | `groups_of(4,4,m)` | 期望 round 形状 | 上游预测 |
|---|---|---|---|---|
| G2 | 2 | 2 组 × 2 条 | `seqs=2` | 无 MTP 时 94 < 整步；有 MTP 时 110 最优 |
| G4 | 4 | 0 ⇒ 整步 | `seqs=4` 一个 step | 无 MTP 时整步 101 最优 |

判据不是 `agg_real` 的绝对值（深窗与上游短窗不同量级），而是**同一 boot 两遍暖路的
`Σctok/span` 相对现档 31.6-31.9 的比值**，加 `seqs` 直方图（证明形状真的变了）。
预测：既然深窗暖路 MTP 不参与，**G4（整步）应 ≥ G2 > 现档**；若 G4 也拿不到乘算，
那说明 round 成本随序列数线性涨（专家集不同源，读不共享），
瓶颈回到 §57 的"行间专家读不共享"，形状这一档就此结案。

### 59.7 S86 · 闸门是宿主 KV 镜像的窗数，不是 groups，也不是 lend（单变量对照，实测）

59.6 把 groups 和 lend 两条都判负之后，只剩一条没测过的解释：**四条满窗从来没有同时被镜像过**。
`--kv-host-tokens 884736` 按启动自述换算 28 KiB/token ⇒ 7 168 MiB/满窗 ⇒ 镜像 = **3.37 个满窗**。
VRAM 侧 `--kv-cache-tokens 196608` 不是在窗外多出来的容量，是**在窗行的工作集**（59.6 第 4 条），
所以四条并发满窗需要四个同时镜像，3.37 装不下 ⇒ 第四条把第一条挤出去 ⇒ 波内重灌。

同一台机、同一个二进制（`bin-pkey`）、同一份 n=4 语料，只动镜像窗数（预算两臂都是 1 056 768）：

| 臂 | `--kv-host-tokens` | 镜像窗数 | 宿主 KV | 专家槽 | 暖路（同 boot 第二遍）实测 |
|---|---|---|---|---|---|
| p4（59.6） | 884 736 | 3.37 | 24 192 MiB | 9 566 | **重灌**：`prefill_seconds` = 413.5 / 826.6，一条 `queue_ms` = 889 325（≈ 14.8 分钟排队）后客户端断连，span 960.4 s，`agg_real` 1.59 |
| S86 | 1 310 720 | 5.00 | 35 840 MiB | 8 076 | **两遍全暖**：`prefill_seconds` 0.17-0.79，ttft [10.0, 8.4, 7.8, 11.4] / [9.0, 11.0, 9.9, 9.0]，span 64.4 / 63.8 s，`agg_real` **31.56 / 31.87** |

四条 `FULLWINDOW-PASS 4/4`，四条都跑满 508 token，无一被饿死。对照 6 卡暖 C4 的 33.28（52.9 s）：
**4 卡已达 6 卡的 95%**。此前挂在"4→6 卡增益不明显"上的账，这里给了解释的一半——
另一半是 6 卡本身的每卡层数红利，与 §57 一致。

**代价曲线（必须一起定档，不然会把一个坑换成另一个坑）**：宿主镜像的每一块都要在 VRAM 里配
staging 槽（`src/model/core/state.rs:389`：`stage_blocks = tier.stage_blocks.min(host_blocks)`），
槽位是从专家缓存预算里出的。三个实测点：

| 镜像窗数 | 专家槽 | 相对 3.37 窗 |
|---|---|---|
| 3.37 | 9 566 | — |
| 5.00 | 8 076 | −1 490 |
| 10.00 | 3 363 | −6 203（−65%） |

拟合 ≈ **每多镜像一个满窗掉 930 个槽（−9.7%）**，而 §57 的窗时账里专家乘积占 ~61%，
所以镜像不是免费容量：**甜点位是"刚好装下目标并发数 + 一点余量"，不是越大越好**。
10 窗那一臂（3 363 槽）只为钉这条曲线的右端，**不用于定档**。

推论与待验：

1. **紧贴档** = 4.25 窗 = `--kv-host-tokens 1 114 112`（预算同 1 056 768），预计槽位 ≈ 8 750，
   比 5 窗臂多留 ~680 个专家；若暖路聚合仍在 31 以上，就采纳紧贴档而非 5 窗档（`eval/s86b.sh`）。
2. **镜像只决定"驻留"，不决定"冷灌"**：p4 的冷 span 873 s / 本臂的暖 64 s 是两个不同的量。
   冷风暴整形另有把手（`--prefill-slots`、⑥同刻去重、SpecPrefill），别把两者混在一个数里读。
3. **改动非 bitwise**：镜像窗数改变驱逐与重灌时序 ⇒ 数值路径变。走三门禁
   （`eval/s85q.sh`：暖路自洽 + needle 冷 3/3 + 重启后同盘复活 3/3 比摘要），过门才上生产。
4. RAM 不是约束：三臂 `available_mib` = 333 436 / 324 909 / 293 048（机内 533 GiB，
   DIMM 插满后通道翻倍），10 窗也只吃掉 40 GiB 头部。约束全在 VRAM 侧。

### 59.9 聚合从 74.5 掉到 3.85 的那一刀，是 12-11 上 loop 时砍的（配置考古）

§1.3（2026-12-09，同 262 144 窗、同 `--pipeline-min-group 1`）的满窗并发账是
**C1 45.21 / C2 52.81 / C4 69.40-79.39**（`f5/p4b-262144-1,2,4.txt`）。
今天 S86 之前同形状的复测是 **C4 聚合 3.85**，暖路还要重灌（§59.6/§59.7）。
差在哪：`lane.env` 的三段历史。

| 时间 | `LEGION_KV_VRAM` | `LEGION_KV_HOST` | 预算 | 出处 |
|---|---|---|---|---|
| 11-30 → 12-09（拿到 74.5 的那档） | 默认 262 144 | **1 179 648**（4.5 窗） | 1 310 720（5 窗） | `lane.env:13`（注释在 `:14`，S435.8） |
| 12-11 上 loop | **196 608**（0.75 窗） | **884 736**（3.37 窗） | **983 040**（3.75 窗） | `lane.env:193-195`、`:204-206`（S82/CUT6 两次都写了同一组值） |

也就是说 loop 上线那次，**VRAM KV、宿主镜像、准入预算三样一起下调 25%**，为 loop 的共享骨干腾地方
（启动自述 `loop share: ... gib=22.5`）。§59.5 只抓到预算那一行，镜像那一刀没进过任何账，
于是"4 条满窗并发"在无人记账的情况下消失了整整一天。
腾出来的地方其实不多：196 608→262 144 差 65 536 token ≈ **448 MiB/卡**，
而实测紧贴档（镜像 4.25 窗）整波的 per-card 峰值是 13 805 MiB / 16 GiB——**这笔交易是亏的**。

紧贴档定档数据（boot 19:07，`f6/fw4-190820.fw` / `f6/fw4-190942.fw`，同 boot 两遍）：

| 镜像窗数 | `--kv-host-tokens` | 专家槽 | 暖路 span | **`agg_real`** | 每路 ttft | per-card 峰值 |
|---|---|---|---|---|---|---|
| 3.37 | 884 736 | 9 566 | 暖路不成立（重灌 413/827 s，一条排队 889 s） | 1.59 | ≤ 899 s | 13 590 |
| **4.25** | **1 114 112** | **8 779** | 62.0 / 61.4 s | **32.80 / 33.08** | 6.9-10.2 s | 13 805 |
| 5.00 | 1 310 720 | 8 076 | 64.4 / 63.8 s | 31.56 / 31.87 | 7.8-11.4 s | 13 807 |
| 10.0 | 2 621 440 | 3 363 | （该臂中途取消：冷标定 3 条各 ~4.5 min，收益不及形状臂） | — | — | 15 059 |

三个读数：

1. **紧贴档优于 5 窗档**（33.08 vs 31.87，+3.8%，两遍配对一致），并且多留 703 个专家槽。
   镜像的边际收益在"刚好装下并发数"处结束：槽位账是线性的
   （**每 +1 000 宿主 token ≈ −3.5 个专家槽**，三点拟合 −3.43/−3.50/−3.57），
   多镜像的第 4.25→5.0 窗只换来更差的聚合。⇒ **4 卡生产定档取 `1 114 112`。**
2. 紧贴档仍比 12-09 的 74.5 低 2.3×。这条缺口现在拆成两笔可分别检验的账：
   **模型账**（单流 45.2 → 33，NVFP4+loop t2 的算术与反量化税，§57 与本档 §52 同向）
   与**形状账**（每路占单流的比例 0.41 → 0.28，即 59.8 的 `seqs=1` 轮转）。
   `eval/s86c.sh` 的四臂判后者；后者清了再决定前者要不要单独开一轮 UD 对照。
3. `--kv-cache-tokens 196608` 这一刀同样没记账。它值 448 MiB/卡，
   而 §59.6 第 4 条说它把"同窗行的 VRAM 工作集"限在 0.75 窗——**这是下一档最便宜的候选**，
   但必须先过 59.8 的形状臂：round 里如果始终只有一条序列，加 VRAM KV 不会带来乘算。

### 59.10 形状三臂实测：59.8 的预测被判负，现档就是形状上的局部最优

同一紧贴档（镜像 1 114 112 / 预算 1 056 768 / 同盘目录 / 同 boot 两遍暖路，`f6/fw4-19*.fw`）：

| 臂 | 旗标 | `groups_of(4,4,m)` | 实测 round 形状 | `in_flight` | `submit_ms` | `round_ms` | **`agg_real`（两遍）** |
|---|---|---|---|---|---|---|---|
| 现档 | `min-group 1` | 4 组×1 | `seqs=1 rows=1` | 3 | 9.0-9.5 | 12.5 | **32.80 / 33.08** |
| G2 | `min-group 2` | 2 组×2 | `seqs=2 rows=2`（249/249） | **1** | 8.9 | 11.2 | 30.35 / 31.26（**−5%**） |
| G4 | `min-group 4` | 0 ⇒ 整步 | 无 `piped round` 行（走 `step()`）✓ | — | — | — | 28.52 / 29.01（**−12%**） |
| S8 | `--spec-max-batch 8` | 4 组×1 | `seqs=1 rows=2`（240/246 起草） | 3 | 10.1 | 22.4 | 33.55 / 34.11（**+2~3%**） |
| G2S8 | 上面两者合 | 2 组×2 | `seqs=2 rows=4 verify=true`（141/149） | 1 | — | — | 28.76 / 29.69（−10%） |

1. **59.8 预测的"整步 ≥ 2×2 > 现档"两头都错**：把两条序列塞进同一个 round，round 的墙钟几乎不涨
   （11.2 ms 对 12.5 ms 单序列），但**流水深度从 3 掉到 1**——重叠没了。把四条塞进一个整步更差。
   ⇒ 在 262 144 这一档，**行间没有可共享的东西**（四条会话路由到的专家集不同源，§57 的
   "行间专家读不共享"在 Legion/NVFP4 上以形状 A/B 的方式再证一次），
   于是"少而胖的 round"只丢重叠、不省字节。**现档 `min-group 1` 保留，形状这一档结案。**
2. **S8 顺手把 MTP 的并发门坐实了**：`--spec-max-batch 4` 确实在 batch≥4 时停草案
   （`src/spec/adaptive.rs:8`、`:26`；batch 取 `pipe.len()` = 序列数），换成 8 之后
   `rows=2` 出现（240/246 条计时轮次在起草），聚合 **+2~3%**（两遍一致、方向相同）。
   **而同一张草案票在 2×2 形上是 −5%**（G2S8 对 G2）：drafts 与 round 形状有交互，
   不是独立的加数。但 §1.3 的旧账（`f5/p4b-262144-1,2,4.txt`：C4 起草臂 62.8-69.9 落在 control 下沿、
   GB/token 3.4-4.4 自证在起草）说的是"起草在 C4 是负账或零账"。**本次是 loop+NVFP4 的新分布，
   +2~3% 也在 C4 的 ±8% 摆幅内，不足以推翻 §1.3 的切档形。** 记账：S8 是形状族里唯一没判死的票
   （现档 +2~3%，两遍同向），要落需要 C4 单带 × ≥5 测；它是**数值路径改动**（起草改变 greedy？
   不改变——但会改变批形与 `verify` 序列，三门禁仍要走）。

### 59.11 冷层签名对 loop 的覆盖：深度变化安全，换 loop 权重件不安全（盘上实测）

先看结论，再看证据。**我最初的读码推断（"签名不含 loop"）是错的**，用盘上清单验掉了：
`conv_tier::Signature`（`src/engine/lm/conv_tier.rs:109-120`）有六个字段
`{model, pack, digest, quant, block_bytes, block_tokens}`；构造处 `src/engine/lm.rs:7081-7091` 的
`digest = exec.kv_cell_tensor_bytes()`（`src/model/core/exec.rs:1505-1512`）
逐层枚举 KV 单元字节数（`src/model/core/state.rs:766-778` 按 `dims` 每层 push），
**looped 槽位自己也带 KV 单元**，所以 loop 一上，digest 就变。

盘上三处的清单摘要（`/data/cache/conv-tier-*/manifest-*.json`，只读）：

| 目录（各自最大分片） | 写入年代 | 该分片条目 | digest 家族 |
|---|---|---|---|
| `conv-tier-p4full` | 12-09 非 loop | 203 | `544-544-512-544-544-512-…`（每层 3 个值） |
| `conv-tier-s85c` | 12-11 loop t2 | 142 | `544-544-512-64-544-544-512-64-…`（每层多出一个 64 字节的单元） |
| `conv-tier-prod-nvf` | 两代混写 | 606 | 486 条非 loop 家族 + 120 条 loop 家族 |

⇒ **改 `--loop-depth` 或开关 loop：旧条目 digest 不符 ⇒ `sig_matches` 判 foreign
（`conv_tier.rs:420-423`）⇒ 不会复活成错误答案**。代价是整层作废：
切 loop 那一次，生产盘里非 loop 代写的块全部变成不可用字节（仅抽样那一个分片就是 486 条）（这就是 `prod-nvf` 要被挪走的另一半原因，
`FORMAT 4` 只是其中一半）。

**真正剩下的窄缺口**：`pack` 只指纹**主包**（`lm.rs:7086` 传的是 `cfg.model_path`），
loop 的权重目录不在任何字段里。所以**同深度下替换/改动 loop 检查点文件**
（例如把 `Looped-Qwen3.8-Flash-Next/mlx/default_t2` 换成另一份同结构 loop 包）
签名逐字段不变 ⇒ 旧块照样命中 ⇒ 复活出来是另一张权重算的 KV。
我方现状没有踩到（本轮 loop 件没换过），但它是一条**运维约束**：
换 loop 件必须换 `--conv-disk` 目录或清空。
上游修法很小：把 `pack_fingerprint(loop_dir)` 折进现有的 `pack` 串即可，不必升 FORMAT。
挂待上游（与 §59.4 的 FORMAT 6 提案同行），我们不自建第二套格式。

### 59.12 并发阶梯 + VRAM KV 两臂：4 路是聚合最大点，`--kv-cache-tokens` 回抬判负（实测）

**A · 阶梯**（同一 boot `logs/legion-4-20261211-192623`，紧贴档镜像 1 114 112 / 预算 1 056 768 /
`slots=8720`，带号 = 同时在解码的满窗会话数；聚合一律 `Σctok/span`）：

| 并发 | 暖路 span | `Σctok` | **聚合 tok/s** | 每流 decode tg | 每流占 C1 |
|---|---|---|---|---|---|
| C1 | 28.92 | 484 | **16.74** | 18.55 | 1.00 |
| C2 | 41.05 | 1 016 | **24.75** | 14.38 / 13.12 | 0.74 |
| C3 | 51.74 | 1 524 | **29.46** | 11.61 / 11.05 / 10.69 | 0.59 |
| C4 第一遍 | 59.53 | 1 936 | **32.52** | 9.79 / 9.75 / 9.95 / 10.08 | 0.49 |
| C4 第二遍 | 61.99 | 2 032 | **32.78** | 9.73 / 9.54 / 9.54 / 9.55 | 0.44 |

1. **边际增益始终为正**（+8.0 / +4.7 / +3.3 tok/s 每加一路），所以**聚合在 C4 取到最大**——
   生产不必把满窗并发压到 2-3 路来"保速度"。子线性是真的（4 路只有 1.96×），
   但压并发只会更少，不会更多。
2. 紧贴档的 C4 复现了两 boot 前的 32.80 / 33.08（`slots` 8779 → 8720），**1% 以内**——
   59.7/59.9 的定档数是稳的，不是运气。
3. **六次 C4 里有三次**（紧贴档第一遍、k262144 第二遍、k327680 第一遍）出现**同一序号的那一路**
   在 412 token 处 `finish=stop` 提前收尾，而不是 508。同一条内容、同一个 boot、两遍结果不同
   ⇒ 这是 **batch 形状相关的 greedy 翻转**（EOS 的 logit 在两条路径上差最后一位），
   不是截断，也不是错误答案。阶梯的聚合数不受影响（`Σctok/span` 用实际产出），
   但它再次确认：**跨 boot / 跨形状比文本一律无效**，三门禁只能比摘要与检索命中。

**B · VRAM KV 两臂**（同紧贴档、同盘目录、同 boot 两遍；判据 = 回抬 KV 池能否抬 C4）：

| 臂 | `--kv-cache-tokens` | 窗数 | 专家槽 | 两遍聚合 | 相对现档 |
|---|---|---|---|---|---|
| 现档 | 196 608 | 0.75 | 8 720 | 32.52 / 32.78 | — |
| k262144 | 262 144 | 1.00 | 8 086 | 31.10 / 31.49 | **−4.0 % / −3.9 %** |
| k327680 | 327 680 | 1.25 | 7 367 | 31.16 / 32.44 | **−4.2 % / −1.0 %** |

**判负**：把 loop 上线时砍掉的 VRAM KV 加回来，聚合不升反降，降幅与"每 −1 000 宿主 token
≈ −3.5 槽"同族的槽位账一致（−634 / −1 353 槽）。⇒ **`--kv-cache-tokens 196608 维持不动**。
这条把 59.9 第 3 条挂的"最便宜的候选"关掉了：**深窗并发的瓶颈在宿主镜像，不在在窗行的
VRAM 工作集**——每流 C4 的 tg 在三档里都是 9.1-10.1，没有随 VRAM KV 池变大而移动，
说明在窗行的 KV 本就装得下，多给的池子只是从专家缓存里借的。

**定档（4 卡 / qfn-nvfp4 / loop t2）**：
`--resident-window-budget 1056768 --kv-host-tokens 1114112`，其余不动
（`--kv-cache-tokens 196608`、`--pipeline-groups 4`、`--pipeline-min-group 1`、
`--spec-max-batch 4`、`--resident-window-starve 600`、`LEGION_DECODE_WALL_SHARE=90`）。
预期暖路 4×262144 聚合 **32-33 tok/s**，每路 ttft 5-11 s，per-card 峰值 13 805 MiB。

### 59.13 单流从 45.2 掉到 18.55 的账，全部是 loop，不是量化（口径修正）

§59.9 第 2 条把缺口拆成"模型账（NVFP4+loop）+ 形状账（0.41→0.28）"。阶梯出来后两笔都要改：

1. **形状账没有变差，是变好了**。每路占单流的比例：
   12-09 = C4 69.40 ÷ (4 × C1 45.21) = **0.38**；今天 = 32.78 ÷ (4 × 16.74) = **0.49**
   （用 `Σctok/span` 口径）。同一口径下今天的并发效率高于 12-09，
   所以**没有任何"轮转窗在 loop 上退化"的账要还**——那条挂账可以销。
2. **模型账的构成要改**。45.21 这一档**已经是 NVFP4**（`lane.env` 的
   `LEGION_MODEL=Qwen3.8-Flash-Next-NVFP4-…` 在 §52 的 mtpgate4 之前就在网线上），
   所以 45.2 → 18.55 **不是量化税**，是 loop t2 的税。同形状的直接证据：
   §49 的 `qfn_nvfp4_final_b245` C1 tg 37.49 → `qfn_loop_l64_b245` **18.86（−49.7 %）**，
   §53 的 B→C 臂 32.60 → 17.25（−47.1 %）。今天的 18.55 落在这两个 loop 读数的带里
   （§56 的 21.1 是 3.37 窗镜像、9 566 槽；今天紧贴档 8 720 槽，槽位 −8.8 % ⇒ tg −12 %，
   21.1 × 0.88 ≈ 18.6，**逐位对上**）。
3. **§56 的"非 loop 26.7 ms"基线因此不需要再核**：26.7 ms = tg 37.5，而 §49 同一 boot 同一形状
   的 UD 与 NVFP4 是 37.56 / 37.49（差 0.2 %）——**这个锚对量化不敏感**，
   loop 的"超算术 +21 %"结论不受它是哪一族影响。（§49 另外记着 NVFP4 的 decode 税在
   bin-unstgfit 上是 −19.9 %（32.60 vs 40.69），那是"快链上 UD 自己变快"造成的，
   与 loop 无关，两笔不要合并。）

**据此，聚合的剩余把手排序变了**：

- **loop 的本征多 pass（−50 %）是唯一大项**，且上游已有三项可对照的降价机制
  （`--loop-expert-weight` 的 loop-aware 驻留、slab-read 驱逐记账、MTP-under-loop 的接受率）。
  这三项都在调度/记账层，bit 中性，**是当前性价比最高的一族**。
- 镜像/槽位这条线在 59.7/59.12 已经榨到边界（3.37 → 4.25 窗 = ×20 聚合，再往上判负）。
- 轮转窗（`lend`/`micro_for`）**不再是解释聚合缺口的候选**——它在 12-09 非 loop 时代
  能拿到 0.38 的每流占比，今天拿到 0.49。若要重开那一票，理由只能是"绝对值还想再抬"，
  不能是"它比 12-09 差了"。

### 59.14 三门禁丢了两 boot 才跑起来：两个夹具自身的坑（记账，免得下次再交学费）

门禁本身没失败，是**驱动它的两个脚本**失败，且都伪装成"引擎有问题"：

1. **key 的字面引号**。`lane.env` 写的是 `export LEGION_API_KEY="sk-lm-…"`，而
   `eval/s85q.sh` 用 `sed -n "s/^export \(LEGION_API_KEY\|LB_API_KEY\)=//p" | head -1` 取值——
   这样取到的串**带着一对双引号**（37 字符而不是 35），`Bearer "sk-…"` 原样发给引擎
   ⇒ `HTTP 401 invalid_api_key`，`needledeep2` 直接死在标定步。
   之所以阶梯臂没事：`eval/6cap.sh` 自己写死了 key。**修** = 取值后 `tr -d '"'`
   （`eval/s85q.sh:30`），并且 `key()` 从此只经这一条路。
   运维口径：**任何从 lane.env 取 key 的脚本都必须去引号**，别再复制那行 sed。
2. **`warmself.py` 把结果塞进了自己预置的 `None` 槽**。`o = [None]` 之后 `post()` 是
   `out.append(...)` ⇒ 列表变成 `[None, {...}]`，而读取处写的是 `o[0]` ⇒ 永远是 `None`
   ⇒ 报 `'NoneType' object has no attribute 'get'`。这个坑与被测对象无关，
   **任何"一次成功"的解读都是错的**：它从写出来就没通过过一次。
   修 = 种子改成 `o = []`，读取处 `o[0] if o else None`（`eval/warmself.py:53,74`）。

**流程教训（写进纪律）**：门禁脚本在**第一次使用前**必须单独跑一次"只验通路"的空跑
（一条 4-token 请求 + 一条短 prompt），确认 key/异常路径都对，再挂进 boot 链——
否则每次都是 6 分钟 boot + 一次假失败，而 boot 期间整台机的卡是占着的。
本轮 `eval/s85r.sh` 是补跑链：它先等已在跑的冷门禁进程结束，再补 GATE-1，再重启做 GATE-3，
省掉一次无谓的 boot。顺序改动是安全的：GATE-1 是同一 boot 内的自洽，只有 GATE-3 跨重启。

## §59.15 · S85Q 冷门禁深窗空回复回归（2026-12-11 晚，判别进行中）

**现象**：boot `logs/legion-4-20261211-202216.log`（loop t2 + §59.12 容量定档）上
`eval/needledeep2.py`（label `qc`，WIN=262144，DTOK=512）frac 0.25 与 0.5 两行皆空：
`ok=false finish=stop`，正文与 reasoning 皆 0，`ptok=261377`，wall 0.6 s（热重放）。
排除 §1.4 的 DTOK=64 预算旧坑：本轮 DTOK=512，且**引擎侧同样记 `completion_tokens=0`**。

**对照锚点**：12-09 15:20 mtpgate4（非 loop）同夹具同形 **3/3 精确找回**
（`docs/ac922-mtp-longctx.md:104`）⇒ 回归发生在 loop 层引入之后。
另注：`--mtp-window 32768` 只收窄草案头注意力跨度（`src/cli/serve.rs:1881`，
"Verification stays exact"），不关闭深窗起草；首 token 出自目标模型贪心，草稿不是直接元凶。

**夹具新事实（第三个坑）**：`fit()` 的 `measure()` 是真实请求（`max_tokens=512`），
**但把正文丢弃**——本 boot 的 `request done` 证明同一 frac 的迭代序列里只有末形是空的：

| frac | ptok 259425 | ptok 261612 | **ptok 261377（=fit 返回形）** |
|---|---|---|---|
| 0.25 | 512 tok（12:32:27） | 88 tok（12:39:50） | **0 tok**（冷 321.9 s + 热 0.44 s 皆 0） |
| 0.5 | 512 tok（12:50:56） | 98 tok（12:56:23） | **0 tok**（冷 224 s，cached=129088；热重放亦 0） |

两个 needle 深度（65K / 130K）在**同一末形长度**上行为一致，且邻形（±235、−1952 token）
皆有答案 ⇒ 不是单条 prompt 的内容偶然，是可复现的**末形 cliff**。

**判别器（已就位，`eval/needlereplay.py`）**：同 boot 内重走 `fit()`（迭代全走缓存，秒级）
重建末形原文，再打四变体：`plain`（复现 0）/ `ignore_eos`（EOS 被拒后是否吐出正确九位码）/
`temp 0.7`（采样能否逃逸）/ `tail+1unit`（尾部平移 ~65 token，cliff 是否随形状移动）。
判据：`ignore_eos` 出正文且命中 ⇒ 模型"知道"答案，属**首 token 决策级回归**
（深窗数值把 EOS 顶到答案之上）——质量事故，生产升级必须先行修复；
`ignore_eos` 仍空或乱码 ⇒ 路径级错误（prompt-end 状态重建一类），转白盒二分。

**纪律**：判别落定前 **s86prod 不上线**。空回复是用户可见事故，比速率退化优先级高。

**判别落定（21:10，boot 202216，frac 0.25）**：
- `plain`：ctok=0，finish=stop，wall 8.05 s —— 复现。
- `ignore_eos`：**ctok=512，finish=length，hit=True** —— 拒 EOS 后正文完整、九位码命中。
⇒ **决策级回归**：模型在 261K 深窗里"知道"答案（检索与推理路径无恙），
只是贪心首 token 的 argmax 被 EOS 顶掉了。路径没有坏，坏的是答案/EOS 的边距。
- temp 0.7 / tail 平移两臂被 21:11 的 gate-3 重启打断（connection refused），已并入下面的复测链。
- 旁证修正：`warmself.py` 的 digest 是 **sha1(content-only)**（`eval/warmself.py:43`）。
  `da39a3ee5e6b` = sha1("") = 该请求 content 为空但 ctok=256 —— 即 §1.4 的"thinking 吃光预算"老坑，
  不是新的传输丢字；`determinism=DIFFERS` 在 2 并发 + spec 形下本就不作 bitwise 宣称。

**二分链（`eval/s85chain2.sh`，接 gate 3 之后自动跑）**——单变量、同二进制、同 conv-tier：
1. `revive`：重启后的 spec-on 形补全四变体矩阵（含 tail 平移），并落 `f6/rp-fit-*.txt` 文本缓存。
2. `x_specnone`：`--spec none`。判据：若 plain 出正文 ⇒ **loop64 草案头参与悬崖**（12-09 非 loop 形
   同样是 depth-stop 0 却 3/3 命中，单草案头无罪、单 loop 无罪，交互项才有罪）；若仍空 ⇒ loop 层数值本身。
3. `x2_band`：`--spec-depth-stop 65536`（12-09 之前的带闸）。若 x_specnone 命中而本臂也命中 ⇒
   **生产修复=配置级**（深窗停草案，浅窗保 MTP），零代码、零质量债。

**生产处置**：`s86prod.sh` 挂起。若 x2_band 过关，以"band 65536 + S86 容量形"上生产；
若两臂皆空，生产回退 **非 loop mtpgate4 形**（12-09 锚点 C1 45.2 / C4 69-79，内容健康），
loop 晋升判负、退回 dev 修数值，生产交还用户。空回复是用户可见事故，此判据不让步。

---

## §59.16 · loop 深窗空回复定案：决策级 EOS 回归，根因在 loop 层（2026-12-12 00:4x）

**判决**：`--loop default_t2 --loop-depth 2` 在真满窗（ptok≈261.4K）上把"回答"这件事整体替换成
"结束"。不是截断、不是传输丢字、不是草案头，是目标模型自己在 prompt 末尾选了 EOS。

证据链（每一步都只动一个变量）：

| 步骤 | 形 | 结果 | 结论 |
| --- | --- | --- | --- |
| 三门禁 cold | loop t2 生产形（boot 15:18） | 3/3 空，ptok=261377，ctok=0，finish=stop | 悬崖可复现 |
| 三门禁 revive | 同文本，跨重启复活 | 3/3 空，且与 cold **同 digest** | 与驱逐/复活路径无关，是确定性的 |
| `ignore_eos` | 同 boot，拒收 EOS | ctok=512，needle **hit=True** | 模型知道答案：内容在，只是不肯说 |
| `temperature 0.7` | 同文本 | 仍 ctok=0 | 不是采样落点问题 |
| 尾部 +58 tok | 同文本插一节填充 | 81/84 tok，hit=True | 位移能翻，说明离悬崖只差一点点决策量 |
| 非 loop 回退 | 同文本同二进制，去掉 `--loop`（boot 21:30） | 257 tok，hit=True | **单 loop 有罪**；单草案头无罪（12-09 非 loop 形 depth-stop 0 全开正常） |

**生产处置**：`eval/s86prod2.sh` 把 lane.env 的 loop 行注释掉，conv-tier 换成非 loop 形重灌
（旧的 397 GiB format-4 盘留在 `conv-tier-prod-nvf.loop-20261211-2130`，不参与 revive），
8090 回非 loop NVFP4 定档形。空回复是用户可见事故，这条不让步。

### 两处事实更正（此前记错，后续引用一律以本节为准）

1. **生产/测试形实际生效的是 `--spec-depth-stop 0`，不是 65536。**
   lane.env 第 7 行写 65536，第 159 行（promote 注释之后）又写一次；`legion-lane.sh` 的
   last-wins 去重取**后出现**的那个，所以带闸从未生效。"带闸 65536 形正常"这个印象来自非 loop
   形，与 depth-stop 无关。
2. **s85chain2 的两臂没有出数，之前的口头归属是错的。**
   `x_specnone` 是 BOOT-FAIL：`--spec none` 与 lane.env 里残留的 `--spec-draft` 在 clap 层互斥
   （要关草案得同时 `LEGION_STRIP="--spec-draft"`）；`x2_band` 被 21:30 的 prod2 `lane stop` 连带
   杀掉，NOHEALTH 无数据。那句"带闸判负"其实是 revive 臂的输出。
   → 纪律：**借 4 卡跑链与生产切换互斥**，链必须先停再切，或者链自己管自己的回滚。

### 本轮踩到的三个方法学坑（都已在代码里修）

- `lane.env` 在 `legion-lane.sh:14` 被 source，晚于 `:21` 的 `BIN=` 解析 ⇒
  **`LEGION_BIN` 不能用环境变量传**，会被 lane.env 里的 promote 行顶掉；换二进制只能走 lane 文件
  （`lane.env.dev` 的做法）。这次"假二进制预检"因此真的起了一个 2 卡引擎。
- `start()` 的字面 serve 行（`:305-313`）不在 last-wins 去重的作用域里（去重只扫 `FLAGS+EXTRA`）：
  把生产 argv 原样塞进 `LEGION_ARM` 会让 `--experts` 出现两次，clap 直接拒绝启动。
  新增 `eval/prodbase.py`：按显式 arity 剥掉字面行旗标与 `--pipeline-*`（顺手让捕获的底档与卡数
  无关），并拒绝携带任何 `sk-` 开头的值。
- shell 同行自引用 `export A=x B=$A` 在 `set -u` 下取空 —— 这条已经踩过一次（s87l4 v1），又踩第二次，
  以后链脚本一律拆行。

### 待补：margin 数值（S87，boot 00:37 起）

`eval/looppm.py` 读 prompt 末尾那一行的 top_logprobs。开关是 **`min_tokens: 1`**（`chat.rs:28`）：
其下的行禁止选 stop token（`spec.rs:166`），而原始行的克隆发生在掩码写 `-inf` **之前**
（`spec.rs:170` 的 `raw.push(row.clone())`，keep_raw 见 `lm.rs:12320`），所以 top_logprobs 里 EOS
带的是掩码前的真值；首个可见 token 的 logprob 减它，就是 margin。

| 臂 | 形 | plain ctok | first token logprob | EOS logprob | margin (nats) |
| --- | --- | --- | --- | --- | --- |
| L1 | loop t2 + loop64 头 + depth-stop 0（草案活跃，同生产） | 待填 | 待填 | 待填 | 待填 |
| L1b | 同 L1，只把 depth-stop 改 1（草案停驻满窗） | 待填 | 待填 | 待填 | 待填 |
| L0 | 生产原形（非 loop，depth-stop 0 同生产） | 待填 | 待填 | 待填 | 待填 |

读数解释规则（先写死，免得事后找说法）：margin 在 **0.5 nats 量级** ⇒ 决策只差一个 logit 偏置，
值得做"末层 pass 的 EOS 重标定/只在最后一 pass 取消 EOS 资格"这类形状级修复；margin 在 **3 nats
以上** ⇒ looped 状态携带的信息本身就不同，修复是数值级（重排/精度），周期以周计，不排进本轮。

### 补记 · 首轮的两条实测事实与一次外部中断（00:44-01:00）

- **悬崖在草案活跃时也成立**（L1 首轮，fresh tier，262136 tok 冷 prefill 含首包 426.6 s，
  有效 pp ≈ 613 tok/s）：plain ctok=0、finish=stop。生产底档核实带 `--spec-depth-stop 0`
  （`f6/prod.argv.raw`），即 L1 的 `--spec` 链与生产同形、草案未被停驻 ⇒ 悬崖不需要草案参与即可
  复现；L1b（depth-stop 1）现在回答的是反方向——停驻后悬崖是否消失。
- **`ignore_eos` 不是掩码**：首轮探针 `rows=0` 的机制——它只让序列在采到 EOS 后不终止，
  argmax 仍是 EOS，不可见 token 不产生 logprobs.content 行（`stream.rs:126` 的可见性门）。
  修复 = 请求加 `min_tokens: 1`（commit `d1b20f29`，含探针注释重写与 `eval/wallledger.py` 入库）。
- 01:00 整机重启（`last reboot` 佐证；L1b 死在 boot 期，日志无 panic/OOM 行）——外部运维事件。
  链已于 01:12 重头再跑：L1 的 fresh tier 会重付一遍冷 prefill，换来三个臂同 boot 序列的干净对照。

### 二修 · rows=0 的真身是 reasoning 排除（01:17-01:26，2 卡诊断 boot 定案）

新链 L1/L1b（min_tokens 版探针）仍 `rows=0`。三变量隔离在 dev 2 卡（8097，`f6/lpdiag.py`）：

1. **completions 端点 logprobs 正常**（8/8 行 + top 列表）⇒ 引擎捕获侧（keep_raw）活着；
2. **chat 非流式与流式同为零行**，与悬崖、与 min_tokens 掩码无关——普通短问题也是零 ⇒ 请求形状问题；
3. **`chat_template_kwargs: {"enable_thinking": false}` 一到，rows=1/可见 token**，且
   `min_tokens:1` 的掩码同时可见（finish=length、首个内容 token 带 top 列表）。
   根因在 `engine/mod.rs:253` 的自述：*“never reasoning or tool-call tokens”*——该模板**默认开
   thinking**，首 token 全被划成 reasoning，logprobs 一律不发。与 §59.15 的"ignore_eos 有正文"
   不矛盾：那是 content 侧观察，reasoning 文本本来就在回。
   修复 = `looppm.py` 每个请求钉 `enable_thinking:false`（commit `22511432`），即生产 LB 的形状。

### 首轮已入账的判定（margin 列待 `eval/s91loopm.sh` 补）

| 臂 | plain（悬崖读数） | margin |
| --- | --- | --- |
| L1 loop t2 + 草案活跃（同生产 depth-stop 0） | **ctok=0 finish=stop**（冷窗 364.9 s 含首包） | 待补 |
| L1b 同 L1，depth-stop 1（草案停驻，revive 5.0 s） | **ctok=0 finish=stop** ⇒ "停草案"不解除悬崖，生产修复降档为旗标的可能性已排除 | 待补 |
| L0 生产原形非 loop（同文本同二进制，冷 171.6 s） | **ctok=8 finish=length** ⇒ 对照无悬崖，悬崖 = loop 形独有 | 待补 |

L1m 臂（`eval/s91loopm.sh`，revive 同一个 s87l1 tier，~15 分钟）在 s90 之后跑，两档悬崖文本
（f0.25 / f0.5）各出一行 margin；判据不变（§59.16 预写规则：~0.5 nats ⇒ 形状级可修，>3 nats ⇒
数值级、周级，不排本轮）。

---

## §59.17 · 一夜两问：margin 数值与 4-vs-6 配对（链 `eval/s89night.sh`，2026-12-12 00:4x 起）

一次接管车道回答两个问题，生产只中断一次；链自己负责交还（`s87` 留 `S87_RESTORE=0`，`s88` 负责
把 8090 以生产形重启并归档）。两个脚本都先过静默门禁（`/metrics` 的
`in_flight/engine_running/engine_waiting/prompt_tokens/completion_tokens` 五项连续 180 s 不动才接管），
所以可以放着不管。

### 臂集与判据

| 臂 | 卡 | 形 | 变量 | 判据 |
| --- | --- | --- | --- | --- |
| L1 | 4 | loop t2 + loop64 头 + depth-stop 0 | 复现 §59.15 悬崖 | plain ctok=0 且 margin 可读出 |
| L1b | 4 | 同 L1，只把 depth-stop 改 1 | 草案在满窗是否参与 | plain 出正文 ⇒ 生产修复=一个旗标 |
| L0 | 4 | 生产原形（非 loop） | 对照 margin + 4 卡阶梯锚点 | 同文本 plain 必须命中 |
| B | 6 | 生产形的 6 卡换算 | 卡数 | C1/C2/C4 与 A 同框，另出 C6 |

L1 的一条硬事实（本轮新撞）：**loop 形不能只加 `--loop`**。MTP 头在装载期按层数校验，
`mtp-…-shared-Q8_0.gguf` 是 48+1 块，looped 形要 64 块，直接
`Error: missing or invalid metadata qwen4exp: not an MTP head for this model`。
也就是说 loop 的容量账里必须同时记：第二份 backbone 的共享（`loop share … gib=22.5`）之外，
还要一枚**按 looped 层数重训的草案头**（2.79 GB）。

### 6 卡换算（`eval/lane.env.six`）

只动随几何变的量，其余全部继承生产 lane.env 的 promote 历史：

| 量 | 4 卡 | 6 卡 | 依据 |
| --- | --- | --- | --- |
| `--pipeline-groups` | 4 | 6 | 车道自己按卡数发（底档已刻意不带 `--gpus/--pipeline-*`，捕获的形状与卡数无关） |
| `--kv-cache-tokens` | 196608 | 294912 | 池是每卡的；6 段每卡 ~8 层（4 卡是 12 层），腾得出 1.125 窗 |
| `--kv-host-tokens` | 1114112 | 1638400 | 保持 S86 的"镜像比预算多 0.25 窗" |
| `--resident-window-budget` | 1056768 | 1581056 | 门按整车道求和收费 ⇒ 卡数×满窗 + 8192 |
| `--conv-disk` | prod-nvf | `conv-tier-s88six` | 条目带写入者几何，两形绝不共盘 |

预期与诚实边界：4→6 的增益来自"每卡层数变少 ⇒ 同窗第 2/3 行边际成本变低"，
而天花板（专家乘积 ≈ 窗时 61%、深窗投送 26-28%）是逐窗成本，加卡对它边际收益极低。
所以 C1 不指望变快；**真正的 6 卡论据是 C6——四条满窗流是 4 卡预算定义上装不下的**。
若 C4 在 6 卡上没有可测的乘算（±8% 噪声内地面上升），结论就是"6 卡只在并发档 ≥5 时值得"，
生产维持 4 卡，把 2 号/5 号卡还给 dev。

### 上游扫描（`52b779a..upstream/main`，14 个提交，全部 12-11）

没有 loop / EOS / 深窗决策相关内容 ⇒ **悬崖没有现成上游修复**，二开仍在本地。
与本线有关、留作 bump 候选（暂不晋级的决定不变）：

- `c598059c #1371 --spec-pad-longest`：单序列的深度策略此前把"再加一次草案"只按草案遍计费，
  修正后按 verify 行计价。作者实测 4090：1 行 6.3 ms，之后每行 +1.2-1.5 ms，草案遍仅 0.4-0.55 ms。
  这条直接命中我们"满窗 C1 的 MTP 无增益"旧账——**下一轮 bump 的首选验证项**。
- `6ceca54a #1371`：全专家在 RAM 的一卡机上把驱逐余量设 0.5 并保留已占槽位。与我们
  `expert_cache` 5.5 swaps/步 的记账口径同类，可对照 `qwen4-titus-loop` 的 slab-read 记账。
- `9b4c34bc #1385`：DFlash 深度策略改为按稳态步标定 verify 形状（我们只借形态，不移植）。
- `4c46ad87 #1383`：MTP 长 prompt 上卡提速 **+4-9%**，**明示 non-V100** ⇒ V100 路径不受益，
  不列候选。
- `80a1891a / 28ba25ab / 877af325`（GLM-5.3-Flash）、`59cd57d9`（Gemma 4 31B）、
  `736561eb / dbb51908`（README 复测行）、`00337824`（`legion top` 显示每个 TP rank 的卡）、
  `fb7d5b4f`（测试后端 mut）：与本线无关或仅监控侧收益。

---

## §59.18 · 源码核实：两道从没用过的墙钟旋钮（纯 env，不需要重编译）

读 `src/engine/lm.rs:11995-12100` 得到的事实，与我们的生产账直接相关：

- **`LEGION_DECODE_WALL_SHARE`（生产 = 90，代码里 `.min(90)` 封顶）**：一个"带 prompt 的引擎步"的墙钟
  里，允许分给"这些步之间的解码轮次"的百分比。作者的理由：按轮数计价的 `LEGION_DECODE_INTERLEAVE`
  在不同形状上不是同一笔交易（同样 16 轮，在 7 s 的风暴步上是 7%，在 1.2 s 的暖步上是 40%），
  而 share 是"每个步大小上的同一笔交易"。**非 bitwise**（每轮共享的 step 求和变少），与改
  `--prefill-chunk` 同一类，三门禁照样走。
- 两道门把它限定形状（生产都在）：`MIN_ROWS=1`、`COLD_MIN_TOKENS=65536`。作者的实测边界值得抄进
  我们的判断里：两行时 share=90 把一个暖 turn 拉 8.2 → 34.5 s，而本该被救的 filler **更慢**
  （26.3 → 24.4 tok/s）；八行冷风暴里它是唯一让 rider 还能采样的东西（聚合 ×10.3）；暖形里它把一次
  复活的 prefill 拉 0.5 → 59.7 s。⇒ share 不是"越大越解码优先"，它是**冷风暴专用药**，误用到深窗暖形上
  就是自伤。
- **`LEGION_DECODE_WALL_CAP_MS`（生产未设 ⇒ 无界）**：每行轮次墙的界，
  预算 = `min(step_ms × share/(100-share), cap_ms × rows)`。按 share=90 与深窗冷风暴里 ~7 s 的步算，
  无界时一步允许 **63 s** 的解码轮。这与本轮生产日志的两个数同向：墙钟 ~93% 被 prefill 占据、
  准入排队 p90 8.1 s / max 27.9 s。**这是账上唯一一个能把风暴步封顶、且零重编译的旋钮**；
  候选 250 / 500 / 1000 ms/行。
- **`LEGION_DECODE_WALL_SHARE_FILE`**：引擎每步重读该文件 ⇒ **同一个 boot 内换 share 档**。
  作者写它的理由就是本机"identical fixture 上 boot-to-boot ±15%"。这推翻我们一直默认的前提
  （"每个臂必须重启一次，所以量尺不可比"）——以后 boot 内扫档，tier/缓存状态/语料全部共享。
  两个陷阱：① 两道门仍取 boot 值，**换档只在仍有 ≥65536 未缓存 token 的行时有效**，所以 sweep
  的每一档必须用**新语料**（按档切 `AGG_SEED`），否则全部落在暖门之外，测出来是恒等；
  ② share 非 bitwise ⇒ 每档都要留 greedy 摘要，但**不能拿跨档文本互相比**，只比速率。

### S90 提案（S88 之后跑，一次 boot）

4 卡生产形 + `LEGION_DECODE_WALL_SHARE_FILE`，冷 C2（两条 262K 新流）× 档
{90, 75, 60, 45, 30, 0}，每档新语料；每档读三个数：**C2 聚合 tg、第 2 行开解码的 wall、
该步的 step_ms 分布**。判据：若某档把第 2 行从 0.6-2 tok/s 抬到 ≥15，就找到了轮转窗之外的
配置级把手；若全档重合 ⇒ 病根确在 `lend`/行预算（§59.19 的层 2 二开），不再扫参。

---

## §59.19 · 夜窗链战报一：4 卡 rungs 落账、B 臂重启（2026-12-12 01:4x）

### s87 收官（01:12 重启后从头跑，rc=0，01:41:45 交还车道）

4 卡、bin-pkey、非 loop 阶梯（seed 20261208，WIN 262144，DTOK 400，bands 1/2/4 × 2 rep）：

| 带 | rep1（冷语料后首跑） | rep2（revive 路径） | 每流（rep2） |
| --- | --- | --- | --- |
| C1 | 39.63 | 33.89 | [33.9] |
| C2 | 40.74 | 41.22 | [23.9, 17.3] |
| C4 | 59.71 | 60.11 | [20.0, 12.0, 13.8, 14.3] |

- **乘算仍塌**：C4/C1 ≈ 1.5-1.6×（满配应近 4×）；C2 相对 C1 只有 +2~5。这就是层 2
  （rider/lend 病根）在本二进制上的量化形状，与 §59.14 的 deepprobe 读数同构。
- 对照旧锚（§1.3，旧二进制：C1 45.2 / C2 52.8 / C4 69-79）：本 boot 全线低 15-22%。
  boot 间噪声 ±15%，单看不可断言回归；**若 B 臂在 6 卡复现同幅下移，另立"bump 回归审计"票**。
- warm 相位：4×262K 冷灌 724 s（pp ≈ 1445 tok/s 聚合），rep2 只花 6.5 s 复活 —— tier 等价路径
  本身工作正常。
- margin 三臂 plain 列已入账（见 §59.16 二修），nats 列由 `eval/s91loopm.sh` 在 s90 后补。

### B 臂（6 卡）第一次尝试秒败：参数换位 bug

`ladder()` 的 `cards/lane` 形参被写反，`legion-lane.sh` 收到的是 lane 文件路径，
报 "cards must be 2, 4 or 6" 后一秒内退出（01:41:45）。已修（含注释），trap 已自动恢复生产，
01:44 以 `S88_ARMS=B S88_RESTORE=0` 重新起跑（f6/s89-B2.log）。

### 接下来的窗口序（生产只在 s91 结束时交还）

1. B 臂 ladder（bands 1,2,4,6 × 2 rep）→ 判 6 卡乘算与 C6。
2. s90sweep（4 卡，同 boot share {90,45,0} 扫冷 C2/C4，逐档落 ledger）。
3. s91loopm（loop 形 revive 一次，两档悬崖文本各出一行 margin）。
4. 依 §59.17 判据定生产：B 的 C4/C6 有增益 ⇒ 6 卡 promote（lane.env 追加换算行 + GEOMETRY 核对
   + parchive）；否则维持 4 卡，2/5 号卡还 dev。

## §59.20 · 夜窗链战报二：6 卡判定 = GO（2026-12-12 02:3x）

B 臂全跑完（rc=0，02:31:59 交还车道，未触发任何 trap 恢复，生产由序列尾 s91 负责）。
6 卡、bin-pkey、NVFP4 生产形状（seed 20261208，WIN 262144，DTOK 400，bands 1/2/4/6 × 2 rep，
tier=/data/cache/conv-tier-s88six）。s89sum 聚合口径（两 rep 均值）：

| 带 | 4 卡 A 臂 | 6 卡 B 臂 | Δ | B 每流（rep 中位带） |
| --- | --- | --- | --- | --- |
| C1 | 36.76 | **45.08** | +22.6% | 39.7 / 50.5（revive 态 / 冷灌态） |
| C2 | 40.98 | **57.87** | +41.2% | r1 [33.1, 33.2] 对称；r2 [28.6, 20.9] |
| C4 | 59.91 | **65.04** | +8.6% | [19.0, 12.3, 20.8, 14.8] |
| C6 | — | **72.79** | — | 双峰 [5.2-6.2 ×3, 16.0-21.1 ×3] |

**判据（§59.17 预写）**：C2 对称 ✓（r1 33.07/33.18，4 卡的 [23.9,17.3] rider 塌法在 6 卡消失）；
C6 > C4 ✓✓（72.79 > 65.04，两 rep 同向）。**⇒ 6 卡生产值得（GO）**。

### 记账与口径

- 深度误差门：`s88B-r1: depth error 0.205% (OK)`。
- 答案digest：B 臂每带 rep1=rep2（revive 逐字等价 ✓）；A-vs-B 全部"differ"——
  卡数改变每卡层数即改变贪心路径，属预期形状差，不是回归信号。
- C6 双峰 + TTFT 209-273 s：满窗 6 条的准入排队回来了（resident-window 预算），
  聚合 72.8 但仍付公平性。6 卡的公平甜点位在 **C2-C4**；C6 记为上限证据。
- r2（revive 态）比 r1（冷灌态）C1/C2 低 ~20%：6×revive 后的回填期读数
  （hit_rate 爬升窗），非形状结论。
- fused 车道证据（02:4x 复核，纠正本节日初稿的"零留痕"误报：那是 grep 打在了轮转前的
  `f6/s88B.boot.log`，运行日志在 `logs/legion-6-20261212-015619.log`）：prompt 图确认上道
  （`expert fused: a scaled (NVFP4) stack on the fused expert op layer=0`）；
  但 `a small step on the fused expert op` 零条 ⇒ **decode/verify 步（n < `MOE_FFN_MIN_TOKENS`=64，
  `core.rs:489/2140`）不进 fused 池**，走 `Nvfp4Mm::Auto` 的 matvec 道。
  ⇒ phase-4 红利在 PP 侧已兑现；**fragment-order 残值的全部空间在 decode 道的"每 lane 一列"重写**
  （§ac922-nvfp4-fragment-order 1b 的排序预言在此坐实）。

### 与旧锚/平台表的关系

- 平台权威表（短窗）：4 卡 decode 69.54 / 6 卡 60.57（6 卡 C1 反而低于 4 卡是短窗形状账）；
  本阶梯是 262K 深窗，口径不同，只作方向对照。
- 4 卡→6 卡的增益结构与 §57 推演一致：每卡 8 层 ⇒ 第 2 行边际成本收敛 ⇒ C2 对称、
  C4 +8.6%、C1 +22.6%（层数账 + host 分摊账）。

### 接下来的序

1. s90（同 boot share {90,45,0} 冷风暴扫，读 decode wall ledger）→ s91（loop 形 margin nats +
   交还生产）。两脚本 02:32 已自动起跑。
2. s91 结束后：生产按 GO 判定 **promote 到 6 卡**（lane.env 追加换算行、legion-lane.sh 6、
   GEOMETRY 核对、parchive 归档 boot）。
3. §59.21 对照基线（同 boot UD vs NVFP4，6 卡生产形状）：PP 墙钟 + 阶梯 C1/C2/C4 + fused 车道
   步级证据。NVFP4 平价线在此之前不宣布结论、只收数据。

## 59.21 s90 · 同 boot 的 share 扫参：夹具判 null，S82 定档不动

一 boot 三臂（share 文件热读，90→45→0；每臂新种子语料，同 tier）：

| 臂 | warm wall | pp 聚合 | C1 | C2 | C4 |
|---|---|---|---|---|---|
| 90 | 682.6 s | 1533 | 31.46 | 55.22 | 77.29 |
| 45 | 602.8 s | 1736 | 30.75 | 53.70 | 79.52 |
| 0  | 611.2 s | 1712 | 33.19 | 51.07 | 82.02 |

判读要点：**整 boot 的 `decode wall ledger` 零条 ⇒ 门一次没开**。开火条件在
`lm.rs:8583`：`prefilling` 与 `decoding` 须同时非空，且某 prefill 行欠费 ≥65536 冷 token
——aggarm8 的四行并行 micro-chunk 几乎同刻出 prefill（混合相位≈0），阶梯段 tier 已热
（cold_ok 恒假）⇒ 三臂差异只是语料/漂移，**不构成 share 的任何方向证据**。S82 的
share=90 + cold gate 维持；本夹具对 let-way 判 null（要判它，夹具得把冷 prefill 到达错峰）。

## 59.22 6 卡生产 promote 落地 + 两处链上缺陷

- **s91 起链即死**：`export AGG_URL=... PM_URL=$AGG_URL` 同一语句内展开，`set -u` 下第 20 行
  退出且早于 trap 安装 ⇒ 交还没发生。已修（PM_URL 独立 export），loop margin 两臂挂账重跑
  （loop 本就 DISABLED-PROD，不阻塞）。
- **promote**：lane.env 追加 59.17 换算行（KV 294912/卡、mirror 1638400、budget 1581056、
  tier 续用 conv-tier-s88six；备份 lane.env.bak-*），`legion-lane.sh 6 restart` →
  `start: gpus=0,1,2,3,4,5 kv=294912+1310720 groups=6/1`，六段 stages=[0..48] 每卡 8 层，
  health ok，bootfacts 已入 parchive（tag `promote6`）。用户可把 token 切回。
- **argv 再冻结**：`f6/prod.argv.raw` 换成 6 卡实 argv（旧 4 卡版留 bak）。s92 平价臂的 BASE
  由此继承正确容量线；模型改走 arm 通道 `--model`（lane.env 源在 `MODEL=` 行之后会覆盖外部
  export，实测钉死）。

## 59.23 s92 · 6 卡生产形状的 UD↔NVFP4 平价基准：判平价成立，NVFP4 留产

两 boot × 两臂交替（boot1 nvf4→ud，boot2 nvf4→ud），REPS=1，六流 262144 冷灌后打
C1/C2/C4/C6 阶梯（每档 400 tok/流），tier 隔离 `conv-tier-s92-{nvf4,ud}`，argv 冻结自
`f6/prod.argv.raw`（MTP、groups 6/1、prefill-slots 2、budget 1581056 全在位）。

**聚合 tg（每 boot 实测 / 两 boot 中位）**

| 档 | nvf4 b1 | nvf4 b2 | nvf4 中位 | ud b1 | ud b2 | ud 中位 | 比 |
|---|---|---|---|---|---|---|---|
| C1 | 44.64 | 50.33 | **47.48** | 54.27 | 45.01 | **49.64** | 0.957 |
| C2 | 58.68 | 65.73 | **62.20** | 46.62 | 68.68 | **57.65** | 1.079 |
| C4 | 79.15 | 77.52 | **78.34** | 69.88 | 91.68 | **80.78** | 0.970 |
| C6 | 140.06 | 135.20 | **137.63** | 87.76 | 178.87 | **133.31** | 1.032 |

**暖墙与 PP**：nvf4 1143.6/1079.6 s（pp 1373/1454）vs ud 1199.3/1149.0 s（pp 1309/1366）
——同 boot 内 nvf4 恒快 4.6-5.8%，configmap 旧账的"719 s vs 106 s 冷 prefill 悬崖"确认是
`max-batch-tokens` 截 4096 的形状问题，本臂全档不劣，**平价线 PP 侧判过**。

**判读要点**

1. **平价成立（±8% 内全档）**，验收线 ±10% 达成。且 NVFP4 的跨 boot 方差显著更低：
   nvf4 各档摆幅 ≤13%（C6 ±3.5%），ud 的 C6 两 boot 差 **2.04×**（87.76 vs 178.87）。
   boot1 的 ud 臂是双峰弱跑（C6 每流 10.5-17.8），boot2 才是该形状的常态（25-44 均匀）
   ——再次坐实"boot 间 ±15%、C6 档单 boot 禁结论"的既有纪律，量级上 ud 的窗公平性
   对本夹具的进入相位更敏感。
2. **C1 地板无税**：0.957 在噪声内。此前"单流 -18%"只是 boot1 两臂的运气差（nvf4 44.6
   vs ud 54.3），boot2 反转为 nvf4 50.3 vs ud 45.0。
3. **TTFT**：暖后首包 nvf4 4.7-9.2 s vs ud 同档或更差（C1 6.2/5.6 vs 14.2/?），换模型
   无首包代价。
4. **fused-small-step-hits=0 ×4 臂**：decode 从未进 fused 车道 —— 与 §59.20 附注的布局
   更正一致（matvec 道每 warp 读 16 个 K 向连续块 ≈ 理想扇区数），P1 fragment 模块维持
   "休眠资产"判定，开火条件不变（步级测量证明装载扇区是一阶项，现证据继续反对）。
5. **决定**：NVFP4 继续留产（容量红利 RAM −11.4%、专家槽 +13% 是净赚），UD 保二进制
   与模型文件作回滚轨。`bytes_per_token` 两臂同量级（3.2-6.7 GB 含 VRAM 本地读），
   C2/C4 档 nvf4 的 experts_host 份额 0.017-0.156 GB/tok，host 侧不构成平价障碍。

数据口径：`f6/s92-b{1,2}-{nvf4,ud}-r1.jsonl` + `f6/s92.table.txt`；主链 `f6/s92.log`；
交还 boot 已 parchive（tag `s92-back-rc0`），8090 HEALTH-OK。

## 59.24 s93 冷暴同窗探针：`--admit-gather-ms 5` 判采纳

夹具 `eval/s93storm.py`（6×262K 全新冷流同刻入 + 2×8K 暖探针 20 s 节拍穿过风暴，
恢复三轮尾测），编排 `eval/s93chain.sh`（base / gather5 交替 2 boot，每臂全新 conv-tier、
每暴新 CS_SEED），汇总 `eval/s93sum.py`。四暴全回、errs=0。

| boot | arm | 风暴 wall | 6 道 tg | 探针电平(风暴内) | 谷坑 | after +8 s | 静基线 |
|---|---|---|---|---|---|---|---|
| 1 | base | 1377 s | 17.0-21.6 | 17.1-20.2 | 2.1 | 49-55 | 66.4 |
| 1 | gather5 | 1287 s | 17.8-21.5 | 19.3-20.5 | 2.1 | 52-58 | 68.0 |
| 2 | base | 1335 s | **8.98**-18.5 | 18.7-19.8 | 2.0 | 35-61 | 53.5 |
| 2 | gather5 | 1280 s | 17.7-25.3 | 19.6-21.1 | 2.1 | 53-60 | 70.4 |

**判读**

1. **wall 双臂同号**：1287 vs 1377（-6.5%）、1280 vs 1335（-4.1%），配对中位 **-5.3%**。
   6 道同刻入时 gather5 让全波在同步进 prefill（`--prefill-slots 2` 的槽不再被先后到
   达错位浪费），风暴整体提前收。
2. **风暴道公平性是本票真红利**：base 的 b2 出现 8.98 的半速道（且该 boot 一条探针流
   全程 41 vs 65 半速——慢道病在 boot 内自相似）；gather5 两 boot 六道全部 ≥17.7。
   异源深窗下"最后 prefill 完的道掉队"被准入合批消掉。
3. **探针电平 +6-10%**（19.6-21.1 vs 17.1-19.8），恢复形态两臂等质（+8 s 回到基线
   75-85%，随后分钟级 hit_rate 爬完，与 §59.23 回填账同段）。
4. **两臂共同残留**：每暴一次 t≈1180-1280 s 的 ~2.0 谷坑探针——撞上最后一条 262K 道
   的 save-spaced 尾块。这是 lend/rider 病根（层 2）的形状，不是准入的形状；本旗不解决、
   也不加重。挂账不变。
5. **首包代价**：help 自述每 burst 首包 ≤gather 窗（5 ms 档），与 s92 平价窗的 TTFT 账
   （4.7-9.2 s 暖后首包）比是噪声级。

**决定**：采纳入 6 卡生产（lane.env 追加 `--admit-gather-ms 5`，重启+健康+qualLegion 快检
+交还；argv 再冻结入 `f6/prod.argv.raw`）。4 卡 lane 未测，暂不随动。

数据口径：`f6/s93-b{1,2}-{base,gather5}-s1.json` + 各自 boot 日志；链 `f6/s93.chain.log`；
夹具两处修复（探针槽表按流号、取槽 r[i]）在 e114260/6fe6255。交还 boot parchive tag
`s93-back-rc0`（07:50:46），采纳 boot 另行归档。

## 59.25 s94 · 冷暴夹具上的 `--long-dataflow-async`：判否

复用 s93 链（async 臂 0b30531 加入 case），S93_ARMS="base async" 交替 2 boot。BASE 取自
s93 采纳后再冻结的 `f6/prod.argv.raw`，即两臂都带 `--admit-gather-ms 5`——本票隔离的是
async 自身的增量。

| boot | arm | 风暴 wall | 6 道 tg 中位 | 探针电平 | 谷坑 |
|---|---|---|---|---|---|
| 1 | base | 1278 s | 19.2 | 18.3-20.3 | 2.1 |
| 1 | async | 1396 s | 18.6 | 18.2-21.2 | 1.5 |
| 2 | base | 1311 s | 18.5 | 18.8-21.6 | 2.0 |
| 2 | async | 1313 s | 19.1 | 19.5-20.6 | 2.0 |

**判读**

1. wall 配对不同号：b1 **+9.2%**、b2 +0.2%；两臂中位 1355 vs 1294（+4.7% 不利）。
   b1 的失利叠加慢道（15.97 尾道）——事件流与 peer 直传在 6 卡 pipeline 形状上抢的是
   同一条 C2C，异步化把"藏拷贝"变成"排队拷贝"，方向不成立。
2. 探针电平两臂等质（18-21 带），坑深两臂同现（1.5-2.1）——async 既不修尾块坑、
   也不加重暖流，唯一确定的账是 wall 不利。
3. help 自述 "use it for long prompts over 3-4 GPUs" 与实测一致：我们的收益面（6 卡、
   peer 已开、groups 6/1）不在它的目标集里。**挂账改判：6 卡冷暴已裁决 = 不采纳**；
   4 卡 lane 若重开可再验一臂（3-4 卡恰是其宣称甜点区），不阻塞。

数据口径：`f6/s94.run1/`（四 json + 链日志 + boot 日志）。交还 boot parchive tag
`s93-back-rc0`（09:55:22），8090 HEALTH-OK、argv 含 `--admit-gather-ms 5`、无 async 残留。

## 59.26 尾坑模式 · 层 2 病根在 6 卡 promoted 形状上的残形（P0 审计）

s93/s94 八场风暴（4+4 臂，全部 errs=0）把"尾坑"钉成了模式而非噪声：

- **每暴至多一个 ~1.5-2.1 tg 的探针轮**，出现在 7/8 场；凡读全序列的场（6/6）坑**都在
  轮内第二条探针**（stream 101），时刻 t/wall ∈ **0.87-0.95**——即最后一条深道的尾段
  micro-chunk 窗。第一条探针同一轮里正常（18-21）。
- 同类账：b2/base（s93）的 8.98 道、b2/base（s94）的 13.05 道、b1/async 的 15.97 尾道——
  **慢道 = 自己的 decode 相撞上他道的 prefill 大步**。

**机制（代码层）**：`big` 步成形（`src/engine/lm.rs:10866-10883`）里 lead 深道以
micro-chunk 流水占步，解码行按 rider 进图，**每引擎步只采样一次**（`ride` 预算再收
`micro - decoding×n_tok`）。单步 ~5-7 s 时 rider 速率地板就是 ~2 tok/s。探针 101 的到达
相位恰好落在最后深道的尾块，则整条请求在该相位里只拿 rider 席位。

**与解剖文档旧账的关系**：6 卡 promoted 形状已让**已入窗的深道全速并行**（六道 17-22，
聚合乘算成立——旧"一条 30 其余 0.6-2"不再是主形）；残形只剩"他道仍在 big 步时的新入行
降级为 rider"这一个口。修法即层 2 的 A/B 两案（窗间轮转交错 / rider 采样率下界），
判据改为：**风暴内探针谷值 ≥15 且慢道消失**（原 others≥2 档中位 ≥15 已达成）。

**不动的账**：s93 采纳的 `--admit-gather-ms 5` 已消掉冷入错位的整类慢道；本残形只在
风暴尾块 ~100 s 窗口内出现，暖路无感。二开排期等真实流量账（deepprobe tg-by-others、
queue_ms 分布）再定优先级。

> **结案（59.29）**：本节残形由 `COLD_MIN_TOKENS=16384` 在纯 env 层收口（0/2 复验），
> 层 2 的两条验收线（others≥2 中位 ≥15、风暴内探针谷值 ≥15 且慢道消失）就此双绿。
> `--deterministic-gather-ms` 查明属 `--deterministic` 重放模式专用（会 hold 他路请求），
> 无生产对位，层 0 清单闭合。

## 59.27 `--prefill-pace` 评估（refs/llama.cpp-v100）与复活税的新尺

**pace 机制**（`tools/server/server-context.cpp:3703-3738`）：同一 slot 的下一段 prompt
chunk 要等 `t_prompt_step_dur × (100-pace)/pace`（默认 30 ⇒ 2.33×）才能入批——用 TTFT 换
运行中请求的解码节拍。它是**按 slot 自我延迟**，不改变批形状、不动他道。

**对 Legion 的等价性判定：不单独移植**。理由三条：

1. 我们的对应把手已经在位：`--prefill-slots`（步进场的 prompt 数）、`--admit-gather-ms`
   （burst 合批，s93 已采纳）、`micro_for/even_micro`（步形自适应）。pace 想换的
   "decode 节拍"在 6 卡 promoted 形状上已成立（风暴期探针 18-21，非 0.6-2 旧形）。
2. pace 的收益面是"prefill 步进挤占同步 decode 行"的病；Legion 侧该病的残形是 §59.26 的
   **rider 席位**（每引擎步一次采样），pace 治不了它——缩短 lead 的步进间隙不改变
   rider 每步一次的速率，只是把大步切成小步。真正的把手还是层 2（rider 采样率下界 /
   窗间轮转），pace 移植属于绕开病根的第三次扫描。
3. 若层 2 落地后仍需按流量形状整形（多冷行同 boot 的公平性），届时以 `prefill-slots`
   + `resident-window-starve` 的组合调参优先，仍不需要逐 slot 计时器。

**复活税新尺（F1/F3 已随 52b779a 进产）**：采纳 boot 开机段 2 条 hydrate 请求
queue_ms = **587.9 / 632.0 ms**（对照 §445.6 的 1013.8 p50），与 118 MiB sidecar
@224 MB/s ≈ 0.53 s + 块窗口并行的账吻合。**F2（同 boot 自有写免哈希）剩余收益 ≈ 0.55 s**，
不再是 1.0 s——完整性门的代价比立案时贵了一倍性价比，**维持"用户拍板"挂账，默认不做**。
真实流量积累后以 `eval/revive-queue.py` 复测 hydrate 带（判据 p50 ∈ [0.5, 0.7] s 即确认
税改完成）。

## 59.28 s95 诊断暴：ws90 在位时尾坑 2/2 复现，grants 开了但救不动（`f6/s95/`，boot 104429）

生产形（prodbase + gather5，含 lane.env 的 `LEGION_DECODE_WALL_SHARE=90`、
`MIN_ROWS=1`、`COLD_MIN_TOKENS=65536`）+ `LEGION_DEBUG_STEP_TIMING=1`，一 boot 两暴：

- **尾坑 2/2 复现**：每暴第 4 个探针 tg **2.05 / 1.86**（其余轮 19-31）。§59.26 的模式
  在 promoted 形状 + ws90 在位时依旧成立 ⇒ 尾坑与 share 旗无关——它本来就开着。
- **grant 账**：整 boot `wall_grants=24`（metrics `legion_engine_wall_grants`），
  `blocked=7` 早段冻结；慢探针的 53 s 里 ledger 每 33 s 窗只开 **1 次 grant**、
  每次 ~52-133 rounds、round 成本 **~90 ms**（`ms/rounds`）⇒ rounds 便宜、开窗稀疏。
  探针 96 tok ≈ 50（grant rounds）+ 46（rider 每步一次）——**rescue 的钱探针拿到了，
  但只覆盖窗口的 ~1/6 时长**。
- **deepprobe 口径**（同 log）：深道 tg 17.4-23.0 全部发生在 **others=0** 的窗（12 道里
  10 道）——promoted 6 卡的聚合 110 是"窗间流水叠加"，不是同窗多行；两条 others=5 的
  （21.7/23.0）是风暴最后收口的道。
- **formation 行**（尾段 03:07:31-03:08:02）：`veto_prefilling=1..6` 与 `formed=1` 交替、
  `single_seq_steps` 大、`max_decoding=1`——窗成形的步与 lend 期 rider 步在同一段里穿插。

**判读**：慢探针的 token 流被切成两段——grant 窗内 ~11 tok/s（90 ms/round），
grant 窗外每引擎步一次。要抬地板，先问"**为什么 grant 每 33 s 才开一次**"：
gate 三条件（prefilling∧decoding∧cold_ok）在尾段的满足率是盲区——`decode wall rounds`
的 debug 行被默认 `RUST_LOG=info` 滤掉（logging.rs:23），boot 里只有 ledger。

**s96 判别臂**（同链、`COLD_MIN_TOKENS=8192`、`RUST_LOG=legion::engine=debug`）：
若 grant 频次随门降而升、探针地板 ≥10 ⇒ 病根 = 门的 65536 尺（改 env 即收）；
若频次依旧 ~1/窗 ⇒ 病根 = 慢探针多数时间根本不在 `decoding` vec（在 pipe 组里轮转），
层 2 需动 `step_piped`/formation 侧。`f6/s96/`。

### 59.28a s96 作废与解剖修正（`f6/s96/`，boot 114048）

- **臂未生效**：shell `export LEGION_DECODE_WALL_COLD_MIN_TOKENS=8192` 被 lane.sh 内
  `source lane.env` 的 65536 行覆盖（boot environ 实录 65536，debug 行 `cold=65536`）。
  s96 实为 s95 的重复：**慢探针 2/2 再现（2.05/1.86），尾坑在 ws90+cold65536 下 4/4**——
  作为重复实验入账。注入 env 必须走 `LEGION_LANE_ENV` 副本文件（s97 起）。
- **慢探针的账拆开了**（04:04:08 探针，`request done` 行）：`queue_ms=13974`、
  `prefill_seconds=7.19`、`seconds=54.38` ⇒ **坑全在 decode 段（47.2 s / 96 tok）**，
  rider 预填充正常。早段一条探针 `queue_ms=1077242`（1077 s 排队=整个风暴），
  准入饿的账也在同一相位里。
- **慢窗引擎相位**（04:03:30-04:03:50 全行原始序）：每 **6.65 s** 一条
  `step plan cut="save-spaced" prompt_len=262035 take=16382 budget=16382 ride=1022
  chunk=16384`+`verify step step_ms≈6650 tokens=2 seqs=1`——尾段深道以 16K 大步走，
  **零 grant、blocked 不涨**：门在该相位从不进入可判状态（`decoding` 与 `prefilling`
  从不同刻非空）。探针 96 tok 对 7.1 个可见大步 = **~13.5 tok/步**——与每步一次采样的
  rider 模型不合 ⇒ "步"的可见性与探针的采样路径还差一层（s97 全 debug 裁决）。
- **候选改判**：若 s97（16384）门开、探针仍 ~2 ⇒ 病根不是门的尺，是探针所在结构与
  wall_rounds 的 `decoding` 不是同一个 vec（pipe 组/verify 席位），层 2 需动
  `step_piped` 侧；若 s97 探针 ≥10 ⇒ 定档 env 一枪收（把 lane.env 的 65536 改 16384）。

## 59.29 s97 · 尾坑的 env 判死臂：`COLD_MIN_TOKENS=16384`（`f6/s97/`，boot 123943）

经 `LEGION_LANE_ENV` 副本注入（绕开 59.28a 的 source 覆盖坑），boot environ 与
debug 行均实录 `cold=16384`。一 boot 两暴（262144×6，CS_SEED 20261801/02）：

- **暴 1 during-floors = [18.6, 19.0, 19.2, 19.1, 18.0, 32.2, 36.1]** —— 65536 臂里
  每暴必现的 2.0 尾坑消失（s95/s96 为 4/4，本臂 0/1）。深道 tg 18.1-22.9 保持，
  风暴 wall 1358 s（vs 1336/1361 两对照，±2% 摆幅内），errs=0。
- **机制闭环**：grant 在尾段大步（step_ms≈7.1 s）照常开窗（04:59-05:02 UTC 每 ~26 s
  一条 `decode wall rounds`，rounds ≈101、~97 ms/round）——65536 的尺把"最后 16-64K
  欠费深道"的相位整段判负；16384 把救援续到深道真正出窗。
- **暖形安全边界**：探针自身 prompt=7548 < 16384 ⇒ 纯暖回合永不因本尺开闸；
  S82 的暖毒形（8K filler 触门）在 16384 下结构不可能，16384 只是把"冷尾段"接回救援。

**采纳**（暴 2 复核后）：lane.env 末段追加 `export LEGION_DECODE_WALL_COLD_MIN_TOKENS=16384`
（后行覆盖 199 行的 65536），restart、GEOMETRY、parchive。回滚 = 删末段两行。

**暴 2 复核 = GO**：`storm 1/2 wall=1286s tg=[17.81..28.04] errs=0
during=[18.2, 19.2, 19.1, 19.8, 17.5, 37.8]`——两暴 0/2 坑（对照 s95/s96 四暴 4/4 全坑）。

**已上产**（13:30 boot `legion-6-20261212-133008`，13:31 parchive `s97-adopt6`）：
lane.env 末段四行（两行注释 + 回滚说明 + `=16384`），boot environ 实测
`LEGION_DECODE_WALL_SHARE=90 / MIN_ROWS=1 / COLD_MIN_TOKENS=16384`；argv 不含
`--long-dataflow-async`、含 `--admit-gather-ms 5`；health ok、memory plan 复原
（34400/67350）、bind 0.0.0.0:8090。备份 `lane.env.bak-s97-*`。

**待真实流量复验**（挂账）：`decode wall ledger` 在冷尾段的 grants 频次、
`revive-queue.py` hydrate 带、以及暖形无回归（S82 暖毒边界：16384 下探针 7548 触不了门）。

## 59.30 s98 · 当前生产形上的 loop 全账：6 卡配对复测（`f6/s98/`，链 `eval/s98loop6.sh`，14:05-15:18）

**为什么补这一刀**：用户问"上一条 loop vs 非 loop 矩阵是 dev 还是生产"。答案是生产——§53 是
4 卡独占 boot 的 **no-spec 形**（`--spec` 整条 strip），§57.2 是 loop 生产形但**早于 shared-MTP
尾线**（12-11 的 budget 983040 时代）。当前生产（boot 133008 lineage：bin-pkey + shared MTP +
WS90/MIN_ROWS1/COLD16384 + budget 1581056）从未与 loop 同框配对。dev 卡只做冒烟/bitwise，
历史上不产任何 tg 数——引用自 §53/§57.2 的都是生产卡 bench。

**形**：双臂各 fresh boot、fresh tier（`conv-tier-s98{n,l}`）、127.0.0.1:8099、夹具
`eval/6cap.sh {1,2,4} 512`（prompt+gen=262144 不变式）。L 臂 = BASE + `--loop
Looped-Qwen3.8-Flash-Next/mlx/default_t2 --loop-depth 2 --spec-draft mtp-qfn-loop64
--spec-depth-stop 1`（lane.env:191 那条 12-11 上产形的复现）。BASE 由 prodbase 从
`f6/prod.argv.raw` 剥出，lane 去重实测 40/42 旗标 superseded，boot 干净。

| 档 | N 非 loop tg/流 | N 聚合 | L loop tg/流 | L 聚合 | loop 税 |
|---|---|---|---|---|---|
| C1 | 46.4 | **46.4** | 18.5 | **18.5** | −60 % |
| C2 | 23.1 / 23.0 | **46.1** | 12.2 / 13.2 | **25.4** | −45 % |
| C4 | 20.8 / 20.5 / 17.9 / 16.9 | **76.1** | 9.2 / 9.7 / 8.7 / 8.9 | **36.5** | −52 % |

冷 prefill 262K（warm 段 ttft 中位）：N **212-242 s** vs L **369-386 s** ⇒ loop PP 税 **−40 %**。
fire 段准入两臂都健康（queue_ms 0.69-7.1 s，6 窗预算下无饿死）。

**读数**：

1. **loop 不进生产的旧判在当前形上第三次成立**（§53 −47 % tg、§57.2 聚合、本轮 −45~52 % 聚合）。
   L 臂与 §57.2 同形数字（20.6/27.6/37.1）±10 % 内复现——**夹具可信**，两臂差可当结论用。
2. **N 臂 76.1 = 该夹具下的历史最高 4 路聚合**（§57.2.1 loop 4 卡真值 1.7、6 卡 loop 33-37、
   §49 4 卡 MTP 52.9 的另一夹具）。单流 46.4 也是深窗带记录值；shared MTP 的账在 6 卡兑现。
3. **乘算病没被 MTP 治好**：C2 聚合 = C1（×0.99），C4/C2 = ×1.65。§59.26 的 lend/rider 病根
   照旧——快道从"一条 30 + riders 0.3-4"升级为"一条 46 + 等分衰减"，形态变了，上限还在。
4. **loop 的 EOS 早停（§59.15 悬崖）未愈**：L 臂 7/7 条流全部 `finish=stop`（ctok 264-446 <
   512），非满窗；N 臂仅 2 条零星（n1 346、n4 第四路 322），C2 2/2 满窗 PASS。**loop 连"打满
   窗"这个前提都不稳**，二开若要复活 loop，速度税之外还得先修采样侧。

**交还**：链内 trap 15:18 恢复生产（boot `legion-6-20261212-151801`，parchive
`s98-back-rc0`，health ok）。真实流量首读账本仍挂账（本 boot 起 0 真实请求，用户未切流量）。

**勘误（16:10，见 59.31.1）**：本表 L 臂沿用了 lane.env:191 的 `--spec-depth-stop 1`，
草稿被该闸整体压零——**L 列是"无草稿 loop"的定价**。生产形（depth-stop 0）实测 loop C1 **21.23**、
C2 聚合 **26.4**（s99），loop 税应按 C1 −54 %、C2 −43 % 重读；结论方向不变（loop 仍不进生产），
但"草稿静默失效"的机制归因作废。

## 59.31 loop 落差的参考仓解法：Legion 侧四项缺口（只读审计，2026-12-12 下午）

起因：59.30 量出当前生产形上的 loop 税（聚合 −45~52 %）。用户要求"多看看参考仓的解法"。
读的是 `refs/Strata` 的 `aiordanescu/Strata@qwen4-titus-loop`（FETCH_HEAD `3d17150cd`，
docs `QWEN4_TITUS_LOOP.md` / `LOOP4HC.md`）、`refs/loopedqwen-next@4345f54`
（`mlx_flash/speculative_flash.py`）、`refs/sushi`（`src/dsv41/`、CHANGELOG #475/#477/#478）。

### 59.31.1 loop 下的草稿机制：初判误诊，s99 当日改判

s98 两臂的 `decode step timing` 行按 `verify=` 计数（`f6/s98/`，boot 140517 / 143221）：

| 臂 | `verify=true` | `verify=false` |
|---|---:|---:|
| N 非 loop | **11** | 1 |
| L loop | **0** | **24** |

最初的读数把 0/24 解释为"loop 下引擎不开草稿窗，Strata 的 loop-MTP 规则在 Legion 同样
成立、只是从报错改成静默失效"。**该归因不成立**：L 臂从 lane.env:191 抄来了旧上产形的
`--spec-depth-stop 1`。`depth_gated()`（`src/spec/adaptive.rs:43`：
`!cfg.fixed && cfg.depth_stop > 0 && n_past > cfg.depth_stop`）在 depth_stop=1 时对一切
n_past>1 的序列把草稿上限压成 0（调用点 `src/engine/lm.rs:10643`、`:11540`、`:11593`）。
这是臂形状的注入错误，不是引擎限制——`src/model/qwen4.rs:1711` 的注释本就允许 loop 与
spec 共存。

**s99 改判实测**（`eval/s99loopm.sh`，`f6/s99/`，boot 153851；loop 形与 s98-L 相同、仅
恢复生产 `--spec-depth-stop 0`）：22/22 `decode step timing` 全部 `verify=true`，含深窗
行（step 256-336，n_past≈262K）；**C1 tg 18.5→21.23（+15 %）**、C2 聚合 25.4→26.4、
ttft 0.72-3.8 s。结论：**MTP-under-loop 在生产形下本来就活着**，Strata"load loop 强制关
MTP"只是其 graph 路径的实现限制，Legion 非 graph verify 无此约束。剩余未知数收敛为一条：
深窗带草稿**接受率**（Strata 定价：code +16~24 %、thinking +36 %、prose −4~5 %）——真实
流量首读账本可给。

### 59.31.2 落差的性质：**卡住，不是饿死**（同一批 request-done 行）

| 档 | 臂 | tg | `decode_mem_roofline_pct` | `decode_link_gb_s` |
|---|---|---:|---:|---:|
| C2 | N | 23.0 / 22.9 | 25.8 / 25.8 | 6.75 / 6.73 |
| C2 | L | 12.2 / 13.2 | 24.5 / 23.5 | 4.65 / 4.15 |
| C4 | N | 16.8-20.8 | 49.8-58.9 | 7.79-8.85 |
| C4 | L | 8.6-9.6 | 36.2-38.1 | 4.40-4.88 |

loop 臂**读得更少、走得更慢、带宽远未饱和**（roofline 24-38 %，链路 4.1-4.9 GB/s，
而 C2C 上限的占用在 20-33 % 一档）。这排除了"loop 是因为 KV ×1.333 抢带宽才慢"的说法：
时间花在等待上（host 驱动的 pass 循环、bridge/mixer 启动、stage 6→12），不是搬运。
59.30 猜的"容量税是主犯"要降级——容量税真实存在（每卡 KV 空闲 12.88→6.24 GiB、
专家常驻槽 18335→14283，−22 %），但 §57.2 已实测槽位→tg 弹性只有 ~0.2，赎回约 +5 %。

算术税下界：N C1 46.4 含草稿增益，去草稿约 37，÷1.333 ≈ **27.7**；
s99 有草稿实测 21.23 ⇒ **可修等待约 1.3×**（原文 1.5× 系按无草稿臂 18.5 计算，作废），
这就是参考仓四项解法要吃的部分。

### 59.31.3 四项参考仓解法 → Legion 落点（按性价比）

**#1 loop-aware 专家驻留（最便宜，配置/记账层，bit 中性）**
Strata：`--loop-expert-weight F`（默认 = T）把核心层专家的热度乘 F 再决定驻留，
T=3 时 decode ~+2 %、prompt ~+9 %（`QWEN4_TITUS_LOOP.md` "Speed and memory" 末段）；
`LOOP4HC.md` 的对照更硬：同机强制弹性档下 86 % vs 77 %（weight=1）的专家上卡率，
decode 24.3-24.4 vs 23.2-23.3 tok/s（**+4~5 %**）。
Legion 侧：`--expert-heat-pass-cap` **不是**这个件——serve.rs:383-390 说它是"每 pass 只计一次"
的突发抑制闸（防 MTP 一步的爆发把专家拉进缓存），生产设 1 是收窄热度，不是按循环加权。
Legion 没有 loop 乘数。**改动面**：`src/residency/` 的热度打分处按 `loop_share` 的 owner
链给 alias slot 的专家补 T 倍权重（alias 表已有：core.rs:2226 `set_loop_share`），纯调度层。

**#2 slab-read 驱逐记账（同族，bit 中性）**
Strata `31094bc4c`：用量记账从"按 pick 计"改成"按 slab 读计"（生成 token 每 pick 读一 slab，
prompt 行共享专家，成本不同），再叠"近期读 + 长期画像"混合估值（`USAGE_BLEND=128`）。
生成 token 的专家上卡命中 96.9 %→**99.3 %**，二次跑 38.4→39.8 tok/s，**greedy id 不变**；
`STRATA_Q4_USAGE_READS=0` 回退旧口径。Legion 侧对应 `expert cache ... 5.5 swaps/步` 的
驱逐优先级（生产非 loop 也在受益面内，不只 loop）。

**#3 MTP-under-loop：host-cycle verify（收益最大，周级）**
Strata 的做法是**绕开 CUDA graph**（loop 下 graph 关着，graph-based verify 窗不可用），走引擎
host cycle：草稿提 K 个 → target 一个 verify 窗跑完 T 个 pass，**每 pass 的 GDN 状态槽与
attention KV 槽各留 undo record** → host 比较 → `spec_commit` 把每 pass 的槽回滚到保留前缀、
PLE 历史恢复重放、草稿行用真实残差重写。无损性验收：**12/12 与 8/8 全 byte-identical**
（T=2 与 T=3、greedy 与 `--spec-host` 采样接受、含 `</think>` 落在草稿窗内的 8 条）。
实测增益（RX 6900 XT，16 GB + 64 GB RAM、专家流式自 RAM = 与我们同构工况）：
**code T=2 +16 %、T=3 +24 %（接受率 87 %）；thinking +36 %（29.0→39.3，首/次草稿 88 %/72 %）；
prose −4~5 %（接受率 52-54 %，verify 窗成本盖过红利）**；代价 1.2 GiB VRAM@128K
（权重 203 + 专家 254 + scratch/KV 641 + embedding 131 MiB）→ 该卡少驻 ~720 专家、prompt −7~8 %。
`beea8d949` 一条重要反例：**K=3 比 K=2 慢**（37.4 vs 40.2），因为 45 % 专家在 RAM 时
4-row verify 窗的成本超过接受率红利——与我们"深窗 spec-k 要降"的旧结论同构。
参考实现另有一条可直接抄的协议：`loopedqwen-next@4345f54` 的
**Deferred-Commit Snapshot Verification**（`mlx_flash/speculative_flash.py:754`）——
拒绝时不回靶模型跑 1-token 重放，而是 `restore_cache` 把混合缓存零拷贝退回 pre-verify 快照
（ArraysCache 存引用、KV/QSA 只存整型 offset，`trim(offset)` 回滚，见 :71-138），
把已验证 token 前插到下一批。Legion 落点：`src/engine/lm/spec.rs` 已有
`crate::spec::accept::Target` 的行抽象，缺的是 loop 下开窗 + per-pass undo。

**#4 bridge/mixer 融合与少启动（kernel 级，中价）**
sushi CHANGELOG #475/#477/#478：融合循环 kernel（`loraUpPairSwiglu`、`loraUpAddRmsNorm`、
`loraAddRowMajor`、`loraAddExpand`、融合 `delta_rms_match`）+ bit-exact BF16-in→FP32-out
（消掉 FP32 输入级联）+ 末遍 **`settleLast` 跳过**，DeepSeek-V4.1 loop 的 LoRA 开销
**240 µs→120 µs/层（−50 %）**。Strata `3bb095118` 同源：`depth_attn_kernel` 原本每调用
285 µs、一 token 10 调用 = 2.85 ms（占 38.8 ms/token 的 7.3 %，含 ~5.8 ms 启动空隙），
拆成 `stats/q/w/mix` 四段带预取后 24.1→**25.6 tok/s（+6 %）**。Legion 侧 `node fuse` 日志
（两臂 boot 各 4 行 `gate=5..6`）说明小链已部分吸收，但 loop 臂 stage 6→12、mixers 16 站点
（`mixers [16..31]`，vs Strata/Titus 的 4 站点 `[15,19,23,27]`——bundle schema 差异，非 bug）
⇒ 启动面翻倍，59.31.2 的 1.5× 等待大半在这里。

### 59.31.4 参考仓也给的坏消息（不照搬的理由）

- **KV 容量税不可免**：`looped_qwen-next` 的 `make_loop_cache`（:960）同样**每 pass 一套
  cache 槽**（`prelude + T×core + coda`，`cache_slots` 同式），loop 的第二遍 KV 是真数据
  （mixer 折叠后 hidden 不同），Legion 的 ×1.333 不是实现失误，是语义。参考仓给的解药是
  **压 KV 位宽**（`LOOP4HC.md` 同表：int8 KV 让 205K 深窗 12.6→18.3 tok/s，+45 %，靠的是
  少挤专家）——对应我们已挂账的 tier-TQ（V-only −24 %），本票由此与 tier-TQ 打通。
- **LoopCD 不兼容**：Titus bundle 的 `loop_cd_omega` 必须为 0，Strata 与 Legion 的 loader 都
  直接拒绝非 0（`hf/loopq4.rs:150-153`），所以"任务级 wall −20 %"那条**在 qfn 上不可用**。
- **prose 会倒退**：草稿在散文中接受率只有 52-54 %，净 −4~5 %。若开 loop+MTP，必须按内容带
  切 `--spec-k`（与"spec-k 分带"既有结论一致），不能全局一个值。

### 59.31.5 修完的预期与决策点

四项全落地的乐观上限（把 59.31.2 的 ~1.3× 等待按参考仓实测比例收回；基线改用 s99 有草稿形
C1 21.2 / C2 26.4，C4 按 s98×1.15≈42 外推）：C1 tg 21.2→**26-28**、
C4 聚合 42→**55-62**，vs 非 loop 46.4/46.1/76.1 —— **仍不追平**，残差就是 1.333× 层数。

因此投入判据不在速度侧，在质量侧：Titus 记分卡（vLLM FP8，681 题）stock 75.4 % macro →
T=2 76.5 % → **T=3 81.1 %**，且生成 token **−32~67 %**（README 首行：同显存、更少 token）；
Strata 侧 AIME 是平手（24/30 vs 25/30，30 题不足判优），LiveCodeBench 才是红利最大的卷子
（他 29/60→40/60）。**结论**：loop 值得投的前提是它在 `AC922-bench-catalog.md` 的卷子上
兑现"更少 token 换更高分"——那是墙钟红利，可能盖过 tg 落差；兑现不了，59.30 的落差就是正确定价。

## 59.32 s99 改判落地 + lane.sh 事故 + s100 热驻留判别臂（2026-12-12 傍晚）

**s99（loop × 生产草稿形，`f6/s99/`，boot 153851）**：见 59.31.1 的改判数据。配对读法
（同机同形、仅 depth-stop 之差）：C1 **18.5→21.23（+15 %）**、C2 聚合 **25.4→26.4（+4 %）**；
深窗行 `verify=true` 直接坐实草稿窗在 loop 下开窗。s98 表 L 列自此定名"无草稿臂"。

**lane.sh 事故（已修复）**：给 `--expert-heat-pass-cap` 加 env 钩子（`LEGION_HEAT_PASS_CAP`）
的改写两次失手（perl 吞 `${}`、sed 变追加），第 310 行一度成为同一物理行含两份该参数——
guard 16:04:24 的自动重启因此 BOOT-FAIL（16:04:31 二次尝试走去了旧 argv 的分支才起来）。
16:07 用行级 python 重写恢复为
`    --expert-heat-pass-cap ${LEGION_HEAT_PASS_CAP:-1} \`，`bash -n` 过、`sed -n 305,315p`
复核过。教训入纪律：**改 lane 的 flag 行必须行级重写 + bash -n + 邻域打印三件套，
perl/sed 的行内替换在此文件上禁用**。生产当前 boot 160930（1186506，health ok，非 loop 形，
`--expert-heat-pass-cap 1`，与交还前一致）。

**s100 设计（`eval/s100heat.sh`，`f6/s100/`）**：参考仓把手 #1 的配置档——Strata
`--loop-expert-weight T` 的 Legion 零码对位是把突发抑制闸放开：生产 `--expert-heat-pass-cap 1`
（serve.rs:383：每 pass 只计一次）恰好压平循环层天然的 T 倍热度；`cap 0` = 每个
(token, expert) 对都计，循环 pass 自动把核心层热度翻倍上卡。臂形 = s99 逐字节同形
（loop default_t2 + `--spec-depth-stop 0` + mtp-qfn-loop64），唯一 delta 是 cap；
注入走 `LEGION_HEAT_PASS_CAP=0`（首跑 BOOTFAIL 即因臂内直接塞 flag 与 lane 行撞
clap "cannot be used multiple times"，已改为 env 钩子并在 restore 里 unset）。
对照 = f6/s99（C1 21.23 / C2 26.4）；判据：C1 tg ≥ +2 %（参考仓定价 +2~5 %、
prompt +9 % 的下沿）且 expert cache hit 线上移。首跑失败于 16:09，16:13 重投。

## 59.33 loop×MTP 的每步账：verify 窗税在 mixer 通路（s98/s99 日志反推，非新臂）

三形深窗 `decode step timing` 对照（同一夹具 262K C1；`verify=false` 即单遍采样步）：

| 形 | boot | n | mean step_ms | GB/step | GB/s | tok/step（=tg×ms/1000） | tg |
|---|---|---:|---:|---:|---:|---:|---:|
| N 非 loop×草稿 | 140517 | 11 | 40.9 | 5.64 | 138 | **1.90** | 46.4 |
| L loop×无草稿 | 143221 | 24 | 53.8 | 7.83 | 146 | 1.00 | 18.5 |
| L loop×草稿 (s99) | 153851 | 22 | **77.9** | 8.36-8.83 | **108** | **1.65** | 21.23 |

三条推论：

1. **Legion 的 loop 草稿不是没开，是开窗税太高——但税源不是"行没合批"**。
   `src/model/qwen4.rs:1711-1716`（§48 审计、§49 放行）明写：anchor/entry/mixer 全部
   按 step 的 token 列向（`[hidden x hc, n]` 流），**verify 的草稿行就是更多列**，
   与 prompt 步同形；extra pass 只读自己列的注意力、不跑自己的状态，per-sequence
   state save/restore 不动，验收即"greedy 与 `--spec none` 逐位同"。所以行合批已是
   设计事实。实测的 +24 ms/步（53.8→77.9、GB/s 146→108）要落在别处：
   (a) 多列路由发散 ⇒ 每列各挑 top-k 专家，host 回填在步内同步等（+0.53 GB 是它的
   字节面，但 24 ms 远大于搬运账 ⇒ 等的是同步点不是带宽）；
   (b) 新列数形状的 stage-graph capture miss 或逐 pass 的 host 驱动 handoff
   （bridge/aux 通道每 pass 交割）；
   (c) sampler/PLE 尾链在 verify 窗多走一遍。
   判别交给 s101 的 spec-k 阶梯（见推论 3 修订）。
2. **接受率不背锅**：1.65 tok/step vs 非 loop 1.90，同带；草稿质量没问题，是执行形状。
3. **可检验的下一步（s101，纯配置阶梯）**：`--spec-k 1`（生产形默认 k≥2，N 臂
   1.90 tok/step 佐证）下 loop verify 窗只剩 1 条草稿列。若税≈线性于列数（假设 (a)），
   步长回 ≈53.8+12≈66 ms、tok/step≈1.6 ⇒ tg≈24（**比 s99 再 +13 %**）；
   若步长几乎不动（假设 (b)/(c)），税在窗的存在本身（capture/handoff/尾链），
   配置刀口到顶，二开改瞄 pass 交割与 settle 跳过——sushi 的 `settleLast` skip
   （`src/dsv41/dsv41_forward.zig:445`：末 pass 免一次 settle drain，测试注记
   "1 fewer drain, bit-exact"）是现成参照形态。
   臂序：s101a `--spec-k 1`；s101b `--spec-k 1 + LEGION_HEAT_PASS_CAP=0`（读联效应）。

（s100 = loop×草稿×cap0，进行中，`f6/s100/`，判据见 59.32。）

## 59.34 s100/s101 判决：热驻留杠杆不成立；verify 窗税是"窗的存在"而非列数（6 卡，`f6/s100`/`f6/s101`）

**s100（loop×草稿×cap0，boot 161111）** vs s99（同形 cap1）：

| 档 | s99 (cap 1) | s100 (cap 0) | Δ |
|---|---:|---:|---:|
| C1 tg | 21.23 | 21.53 | +1.4 %（噪声内） |
| C2 聚合 | 26.4 | 25.7 | −2.6 %（噪声内） |
| 尾段 hit_rate | 0.91-0.94 | 0.79 | 不升反降 |
| 末段 step_ms | 66-86 双峰 | 65.7-66.9 | 双峰削平但均值不动 |

**判决 NO-GO**：`--expert-heat-pass-cap 0` 对位 Strata `--loop-expert-weight T` 在 Legion 当前形
上无收益——loop 核心层的专家本来就不缺驻留（命中率 0.9+），loop 税不在"上卡率"这一头。
参考把手 #1（配置档）结案；其代码档（loop_share owner 链 T 倍加权）随同一证据降级为挂账。

**s101 K1（loop×`--spec-k 1`×cap1，boot 163249）** vs s99（默认深窗自适应 k）：

| 量 | s99 (k≥2) | K1 (k=1) | 读法 |
|---|---:|---:|---|
| C1 tg | 21.23 | **21.99 (+3.6 %)** | 砍掉第二草稿列，单流赚 3.6 % |
| C2 聚合 | 26.4 | **28.2 (+6.8 %)** | 并发档赚得更多（窗占用时间变短 ⇒ 邻居少排队） |
| mean step_ms | 77.9 | 75.4 | 少一列只省 ~2.5 ms |
| tok/step | 1.65 | 1.66 | 接受账几乎没变（首列接受 ~0.66 已占大头） |

（K1 n=2 每流 13.93/14.28、ttft 与 s99 同带；greedy 下 k 不改输出 ⇒ 无需三门禁。）

**判别结论（钉死 59.33 假设 (b)/(c)，排除 (a) 列数线性）**：从"无窗"53.8 ms 到"有窗"
~75 ms 的 **~21 ms 是固定窗税**，与列数基本无关（第二列边际仅 2.5 ms ⇒ 之前"路由发散按列
付账"不成立）。税在"窗存在"这件事的执行路径上：draft-head 每 pass 复跑、accept/commit 的
host 比较与环交割、或 loop 下 stage-graph 新形状的 capture——日志层无法再分。
下一步不是继续扫参，而是**二开第一块砖：步内分段计时**（Strata DECODE_TIMING 同款；
锚点 = `decode step timing` 行生成处，把 draft/verify/accept 三段拆开打点），一臂定生死。

**59.34.1 步账修正（中位数口径，采样行）**：s98-L 无窗 med 51.2 ms/1.0 tok；s99 默认形 med
75.4（p10 65.8 / p90 85.7）；K1 med 68.2（p90 79.0）。⇒ 窗税并非全固定：**第一列（窗的
存在：accept/环交割/形状）≈ +10 ms，其后每列 +7~10 ms，且 tok/step 显示接受率只兑现首列**
（1.65-1.66 tok/step ⇒ 0.65 accepted ≈ 单草稿，深列在为空窗付钱）。K1 的 +6.8 % C2 来自
"少付两列空转 + 窗占时短、邻居早进"。二开含义：让成本模型在深窗带自动停在 k=1
（`depth.record_passes`/`verify_ms` 一族已量形状，缺 loop 列价），比手改调度轻。
s102（RUST_LOG=debug 相位账，零新码）将把 +17 ms 拆进 exec/device/sample 三段定生死。

## 59.35 s101 全表 + s102 相位账：窗税在 exec 设备段，host 侧无罪（6 卡，`f6/s101`/`f6/s102`）

**s101 四臂全表**（同夹具 6cap {1,2}×512，全部 `finish=stop` 早停 ⇒ 数值仍是"深窗带"而非满边）：

| 臂 | 形 | C1 tg | C2 聚合 | 窗步 step_ms | 相对 s99 |
|---|---|---:|---:|---:|---|
| s98-N | 非 loop | 46.4 | 46.1 | —（无窗 40.9） | 参照上界 |
| s98-L | loop 无草稿 | 18.5 | 25.4 | —（无窗 53.8） | 地板 |
| s99 | loop + 草稿 k≥2 | 21.23 | 26.4 | med 75.4 | — |
| s100 | loop + 草稿 + cap0 | 21.53 | 25.7 | 65.7-66.9 | 噪声内 |
| **s101-K1** | loop + 草稿 **k=1** | **21.99** | **28.2** | med 68.2 | C2 **+6.8 %** |
| s101-K1H | loop + k=1 + cap0 | 21.8 | 28.2 | med 71.8 | 与 K1 同值 |

1. **cap0 二次判负**（s100、K1H 都不出增量，hit_rate 还掉到 0.79）：参考把手 #1 在 Legion 配置面结案。
2. **`--spec-k 1` 是 loop 形上目前最便宜的正票**：单流 +3.6 %、C2 聚合 +6.8 %，
   greedy 下 k 不改输出（无质量门）。接受账 tok/step 1.66≈1.65 不变——第二列的草稿
   本来就基本不被接受，砍掉纯省。k=1 后每列边际仍 ~5-7 ms ⇒ 深窗带 k 自适应（若它选到 ≥2）
   在 loop 形上是净亏，`--spec-k 1` 应作为 loop 档的定带值。

**s102（RUST_LOG=debug，零新码，boot 171326）**：HostClock 每 5 s 一行的相位账，
纯解码窗（steps=59、seqs/step=1.0）每步中位：

    loop 2.3 | plan 1.5 | pack 1.2 | exec 79.3 ms | sample 17.6 µs | device 5.4 ms | finish 30 µs（µs 除注明）

- **host 合计 52.5 µs/步**——"host 驱动多遍循环的等待"正式排除：调度、建窗、采样、交接全在微秒级。
- **device 相位 5.4 ms**（verify commit + mtp drafts 3-4 ms + 状态拷贝）——小头。
- **税在 exec**：无窗步 51.2 ms vs 窗步 63-68 ms（+23~33 %），而窗步的模型字节只 +5.6 %
  （8.83 vs 8.36 GB）⇒ **多列 verify 步的设备效率随列数退化**（窗形状下 gather/路由的
  HBM 流式模式劣化，`decode_model_gb_s` 从 152-157 掉到 100-128），不是多读了多少字节。
  这是 §54"Volta 多行打分边际成本"在 Legion loop verify 窗上的同型再现，也是 K1 只赚
  3-7 % 的原因：省的是列数，付的是形状。
- 注意 debug 自身有开销（绝对值上偏），占比结论不受影响；无窗/有窗两形在同一 boot 内对照。

**把手排序更新**：① 生产非 loop 形试 `--spec-k 1` 配对（s103，配置票，若 C2/C4 同涨则直接上产）；
② loop 档定带 `--spec-k 1`（已定价 +6.8 % C2）；③ 真二开砖从"分段计时"改为**exec 相位内拆分**
（graph replay 的窗形状段：gather/路由/mixer 三段计时），目标钉住那 +12 ms 的形状退化；
④ 接受率路线（更强草稿器/dflash）仍是唯一能摊薄窗税的机制——每接受一个草稿列，
窗税被 N 列均摊，1.66→2.5 可把有效 tg 拉到 ~30。
**59.35 补记（同 boot 的 `decode window formation` 行）**：三臂深窗带全部
`veto_lend=0 veto_cache=0 veto_geometry=0`，唯一计数是 `veto_shape`（单序列 bench 下无邻可成窗）。
⇒ loop 档**没有踩 lend/rider 病根**——Strata §59.26 那条"深窗借 VRAM 给 KV 致轮转窗死"
在 loop 形上不成立（KV ×1.333 是挤了预算，但 `can` 未被借出闸拦下）。
C2 的每流 ~50 % 衰减来自窗内 rows=2 的步时增长本身（每列/每行都付 pass 循环的设备时间），
不是"没批"而是"批了且每行近似全额付账"——这与 §54 Volta 多行教训一致，也再次指向
**设备端列/行效率**这块周级砖，而非调度器。

## 59.36 s103 非 loop 的 `--spec-k 1` 判负 + LoopCD 两血统核实：loop 不进生产（第四次）

**s103（`f6/s103`，链 `eval/s103k.sh` + 补跑 `eval/s103c.sh`）**：形 = 现生产 argv（`f6/prod.argv.raw`
经 `eval/prodbase.py`），双臂 fresh boot + fresh tier，`6cap.sh {1,2,4} 512`。18:13 主机重启吞掉
NK1 的 C4，`s103c.sh` 单臂重跑（boot 18:45 交还生产，parchive `s103c-back-rc0`）。

| 臂 | C1 | C2 聚合 | C4 聚合 | 满窗 |
|---|---:|---:|---:|---|
| NN（控制） | 46.6 | 47.8 | 78.0 | n1 早停 346、n2 2/2 PASS、n4 3/4 |
| NK1（+`--spec-k 1`） | **50.3** | 47.1 | 74.1 | 同上形状（n1 346、n4 3/4） |

**判决 NO-GO**：单流 +7.9 %，但 C2 −1.5 %、C4 −5.0 %。做的是并发账，不上产；
`--spec-k 1` 只作为 **loop 档**的定带值保留（§59.35 ②）。控制臂与 s98-N 跨 boot 复现
（46.4 → 46.6，+0.4 %）⇒ 该夹具的跨 boot 引用可信，下面的 loop 税可以直接用今日控制臂。

**LoopCD 核实**（详见新档 `docs/ac922-loop-cd.md`，两条同名机制已在源码级分开）：

- **本仓没有实现**：`src/hf/loopq4.rs:150-156` 对 `loop_cd_omega != 0` 直接报错，采样层
  （`src/engine/sampling.rs`）无对比项。参考仓里 sushi 有 **LoopCD-Hidden** 全套
  （`src/loop_spec.zig:414/429`、`docs/flags.md:108-109`、f64 对拍测试），
  `refs/loopedqwen-next` 有同族 Python 参考（`mlx_sidecar.py:220`，作用点在进 coda 之前）；
  论文 2609.24196 的官方实现是 **Logits 版**（`lm_head(h_amateur)` 每 token 两遍 head）。
- **本机价格与论文不同**（用 §59.35 的字节尺重算）：我们是**中段循环**（48 层里 16-31 跑两遍），
  读出挂着 16 层 coda + 248 320 词表 head + 26.8 GiB PLE。`weights per stage` 显示末段比同规模
  中间段多 **≈0.7 GiB** ⇒ Logits 版每 token 多约 0.7 GiB 权重流 = **tg −8~13 %**（论文只报 0.98×）；
  Hidden 版逐元素 `[10240, n]` f32 = 40 KiB/token ⇒ **−0.3~1 %**，是参考仓口径的"几乎免费"。
- **它不动三个税源**：层数算术（1.334×，语义）、窗形状效率（1.74×，工程）、深窗 EOS 回归（采样）。
  同篇论文的 **early exit**（1.98×）才是速度把手，但 **qfn 在 `--loop-depth 2` 下没有可减的深度**
  （T=1 就是非 loop）；q4a3b 的 t3 才有肉。
- **唯一可能的额外价值是假设级的**：§59.16 的空回复是决策级且离悬崖只差一点
  （`ignore_eos` 即 512 tok 且 needle 命中；尾部 +58 tok 位移即翻），而对比式打分正是改难 token 的
  margin ⇒ Hidden 版可作为 EOS 悬崖的候选解并入同一臂。未测，不背书。

**loop 门（第四次判负，口径 = 用户给的"损失 ~30 % 即可切生产"）**：

| 对比 | loop（s101-K1 最优臂） | 非 loop（s103-NN 控制） | 税 |
|---|---:|---:|---|
| C1 | 21.99 | 46.6 | **−52.8 %** |
| C2 聚合 | 28.2 | 47.8 | **−41.0 %** |
| C4 聚合 | ~42（s98-L×1.15 外推） | 78.0 | ≈ **−46 %** |

即便 §59.35 的每字节效率损失被全部修掉（1.74×→1.0×），T=2 的形状也只到
`46.6/1.334 ≈ 35`，即**税的地板约 −25~−34 %**——"−30 % 左右"位于修完全部工程税之后才够得着的下界，
不是现在的位置；且 loop 档仍未过满窗（`finish=stop` 早停、§59.16 空回复）。
**⇒ 8090 维持非 loop NVFP4 定档形，loop 不进生产。**

## 60 上游 bump（30 提交）合入 + 6 卡配对基线：C2 聚合 +9.6 %，生产已切 `bin-bump1212`

**范围**：`loop-mtp` 分支合 upstream `3abe2c4b`（30 提交，`897f32d4`），编译产物 `/data/work/legion/bin-bump1212`
（sha256 `43df0b61d278…`，`.head=1b720b7f`）。上游 30 条里与我们相关的四组：
**#314** NVFP4 专家栈进 VRAM 缓存（scale pool / `--nvfp4-cache` `--nvfp4-stage` 由旗标化）、
**#1369** V100 prompt 步的 grouped `mul_mat_id`（`--expert-grouped`，并跳过从 host 读专家的层）、
**#1361/#1385** MTP/DFlash 的深度策略改为**按稳态步给 verify 形状定价**（新增 `untimed()` 二次计时同一形状）、
**#1375/#1371** `--head-fp8` / `--hc-fp8` / `--dense-fp8`（248 320 词表头与超连接混合器的 FP8 副本）、
Q8_0 hc 混合器回到 Legion matvec、`--spec-pad-longest`（c598059c）、#1131 meta 后端排队写。

**三处合并决策**（都是生产行为变化，记死在这里）：

1. **丢弃我们的 `first_sample_scale`**（#1252，`src/spec/depth.rs` 整体取上游）。理由：上游新增 `untimed()`
   会对同一形状**主动二次计时**，我们的首采样缩放与它语义冲突。代价=稳态深度定价换尺，深窗 verify 行数可能变。
2. **clap 布尔旗标的 env 形态**（`1b720b7f`）：`#[arg(env=…)]` 的 bool 只吃 `true/false`，而车道文件写的是 `=1`
   ⇒ 第一次链的 arm B 直接 `BOOTFAIL: invalid value '1' for --nvfp4-cache`。改成
   `BoolishValueParser + num_args(0..=1) + require_equals + default_missing_value="true"`，`1/yes/true` 与裸旗标都收。
3. **保留我们的件**：融合池 env `LEGION_NVFP4_FUSED`（3 处调用）、loop 线 `slot_owner`/`stage_dev`/`loop_share`、
   refill 窗的 `tracing::info!`（15-20 s 回填窗的唯一量尺）、`pack()` 的 scaled 分支取上游 `[0;3]`
   （上游已把 every-expert 尺寸移到调用侧 `grow_lend`）。

**编译**（RC=0，约 13 分钟，配方见 `/data/work/legion/eval/build-bump1212.sh`）：gcc-toolset-12、CUDA 12.4、
`CMAKE_CUDA_ARCHITECTURES=70`、`-mcpu=power9 -mtune=power9`、`RUSTFLAGS=-C target-cpu=pwr9`、`-j 24`。
`--version` 仍印 `ea46c05`（build.rs 不跟踪 `.git`，已知现象）⇒ **provenance 只认 `/proc/PID/exe` 摘要**，
`gate.sh` 的 `BIN` 行即是（本次 `43df0b61d278` 与 lane.env 所指一致）。

**配对基线**（`f6/b1212`，链 `eval/b1212.sh`，夹具 = 今日 s103 同形：`eval/prodbase.py f6/prod.argv.raw` +
`6cap.sh {1,2,4} 512`，每臂 fresh boot + fresh conv-tier，6 卡）。控制臂 = **今日同形 s103-NN**（`bin-pkey`，17:24）；
该夹具跨 boot 复现已证（s98-N 46.4 → s103-NN 46.6，+0.4 %）。

| 臂 | C1 tg | C2 聚合 | C4 聚合 | C1/C2 span | C2 满窗 | C4 满窗 |
|---|---:|---:|---:|---|---|---|
| NN（控制，`bin-pkey`） | 46.6 | 47.8 | 78.0 | 10.71 / 22.39 | 2/2 PASS | held 3/4（1 早停） |
| **B（`bin-bump1212`）** | **47.9** | **52.4** | 77.3 | 10.44 / 20.47 | 2/2 PASS | held 2/4（2 早停） |
| Δ | **+2.8 %** | **+9.6 %** | −0.9 % | −2.5 % / **−8.6 %** | 同 | −1 条 |

- **单步账**（`decode step timing`，rows=1、verify=true、**逐字节同尺 5.639 GB/步** 的那批行取中位）：
  `32.34 ms / 174.4 GB·s⁻¹` vs 控制 `32.90 ms / 171.4 GB·s⁻¹` ⇒ 步时 **−1.7 %**、每字节效率 **+1.7 %**，
  **字节数没变**（不是靠少读权重换来的）。roofline 仍 18-20 %，链路远未顶 ⇒ 增益是**计算/调度侧**的
  （#1361/#1385 稳态定价 + #1371 fused tail 族），与 §59.36 的"税不在带宽或驻留"同一口径。
- **C2 的 +9.6 % 不是单步增益**：单步只有 −1.7 %，2 行窗的 span 却 −8.6 % ⇒ 来自**并发形状**（verify 深度
  定价在 2 行时选到了更便宜的形状）。这是本轮最大单点，也解释了 C4 持平：4 行时新尺选的形状没有额外便宜。
- **TTFT**：C2 首包 0.83 vs 0.84 s（持平），C4 首两包 4.28/5.72 vs 5.41/4.44 s（异源噪声内，无劣化）。
- **n=1 早停点逐位同位**：两臂都 `ctok=346 / edge=262006 / finish=stop` ⇒ 深窗 EOS 悬崖（§59.16）**未被本次 bump
  移动**（既没修好也没加重）。C4 多一条早停（2 vs 1）列为观察项，n=1 样本，不作判决。

**门禁**（生产 boot `legion-6-20261212-202240.log`，`eval/gate.sh 6 bump1212`，20:23:58-20:25:47，车道静默）：

- `BIN pid=131727 running=43df0b61d278 lane.env=…/bin-bump1212 43df0b61d278` ✓；`warnerr=0` ✓；`DISK 1.6T free` ✓
- **DET1/2/3 全 `det_same: true`、`acc 6/6`、六哈希三轮一致、三轮窗口全净**（`requests=18/18, no deep session`）：
  `e523274d2fdbebd7 cd6edae3a498cda3 b8127a16c9589c53 c69f819b3c9c1feb bdedced372b2d8b7 5309bdcffe872d1e`
- **这六条与今日生产 boot（`gate-ledger` / `gate-stage0`）逐位相同** ⇒ 第 1 条合并决策（换深度定价尺）
  在短窗档**没有改变输出**；且注意第 5 条在 12-01 曾是 `698e84cbd43c1482`，说明它记录的正是近期这条线的形状。
- `IMG-OK 3/3 correct · 1 distinct digest` ✓；`undecl(call) RESULT NODRIFT` ✓；`ARCHIVE-OK` ✓
- 深窗端到端（`eval/bigreq.py`）与内容锚点（`eval/needledeep2.py`，满窗 262144、FRACS .25/.5/.75）
  **3/3 ok**（深度 65329 / 130658 / 195987 token），口径与限制见 §60.2（1）。

**容量守恒**：`expert cache layers=49 slots=18354 gib=47.3127` / `VRAM after load used_mib=[12330, 12956, 12947,
12981, 12949, 12943]` / `expert_host_mib=67350` 与控制 boot **逐项相同**（生产 boot slots 18345，−9 = 冷层复活
态差异，非预算变化）⇒ bump 没有偷偷重划内存计划。

**运维缺陷两处（已修，写进纪律）**：

1. **两条链并存**：19:41 那条 arm B `BOOTFAIL` 后卡在 `restore()` 的等待里，与 19:49 的重跑链**共享同一个
   `logs/b1212-chain.log` 写指针**（各自持有 fd ⇒ 追加会写出空洞），且任何时刻它的 `trap restore EXIT` 都会
   `legion-lane.sh 6 restart` **抢占 6 张卡毁掉测试道**。处置 = `kill -9` 旧链（**必须 -9**：TERM 会执行 trap）。
   纪律：**重跑任何带 `trap restore` 的链之前，先 `pgrep -af <链名>` 逐个 pid 核清，不许只截 `head -1`。**
2. **`restore()` 没清 `LEGION_PORT`**：链内 `export LEGION_PORT=8099` 泄漏到交还流程 ⇒ 生产被拉到 **8099 监听、
   8090 空转**（`8090=000` 但进程活着，health 循环白等 20 分钟）。已修 `eval/b1212.sh:30` 的 unset 列表。
   纪律：**凡是车道脚本消费的变量（`LEGION_PORT/PORT/LEGION_HOST_BIND/LEGION_LANE_ENV` 及 URL/KEY 族），
   `restore()` 必须整组 unset 后再交还**；交还的判据是 `curl :8090/health`，不是"进程存在"。

**晋级**：`lane.env` 末行 `export LEGION_BIN=/data/work/legion/bin-bump1212`（备份 `lane.env.bak-bump1212-202240`），
boot `legion-6-20261212-202240.log`，留档 `bootlog/legion-6-20261212-202240-bump1212-prod-20261212-202343`。
冒烟：`/v1/models` = `qwen3.8-flash-next-test`；短请求 16 token 全进 `reasoning_content`（思考模式，非缺陷），
`predicted_per_second 82.5`、`draft_acceptance_rate 1.0 / mean_accepted_length 3.0`（MTP 在位）。
回滚 = 删该末行 + `legion-lane.sh 6 restart`。

**本轮未跑的臂（挂账，脚本已支持 `B1212_ARMS="C D"`）**：**C** = `--expert-mmq --expert-grouped`（上游两者按
Q4_K/Q5_K/Q6_K + 全驻留门控，NVFP4 pack 上预期 no-op，只需读 boot 行取证）；**D** = `--dense-fp8 --head-fp8 --hc-fp8`
（FP8 稠密副本 + 词表头，**tg 字节把手**，非 bitwise ⇒ 三门禁 + needledeep 全链）；**E** = `--spec-pad-longest`
（单流/C2 把手，c598059c）。**判据不变**：纯净测 = 停生产进程 + 换端口起测试道（8099），结束后按上面纪律交还。

**§60 附：一条挂账在核实时发现早已落地（清账）**

- `conv-tier 容量记账补丁`（"`scan()` 只计 blocks 漏计 states ⇒ 盘上 275 737 MiB 对不上名义配额"）**已在树内并生效**：
  `ba740998 conv-tier: count state bytes in scan(), and let trim stop on the byte ceiling`，且它是 `ea46c05`
  的祖先 ⇒ `bin-pkey` 与 `bin-bump1212` 两个生产二进制都含它。代码位：`src/engine/lm/conv_tier.rs` 的 `scan()`
  对 `m.states` 走 `bytes += s.bytes`，`Foreign::bytes()` 同样两块相加（`foreign_bytes` 不进 `bytes`，
  注释钉住了原因：不能被 `trim` 驱逐的分量若计入墙，会让墙把活集合抽干）。
- 现场核对：`/data/cache/conv-tier-s88six` 实测 44 766 MiB，boot 自述 indexed 40.3 GiB，
  argv `--conv-disk-gib 512 --conv-disk-ttl-min 0` ⇒ 记账与墙一致、离墙很远。**该票结案，不再排队。**

### 60.1 两个未跑臂在源码层结案（省下一次约 40 分钟的车道占用）

**臂 D `--dense-fp8 --head-fp8 --hc-fp8` 判死（两层独立理由，任一成立即不可用）**：

1. **副本必须在文件里**：`--dense-fp8` 的 GGUF 读取路径是 `crate::hf::dense_fp8::listed(&gguf)`
   （`src/engine/lm.rs:4987`），它只认元数据键 `legion.dense_fp8`（`src/hf/dense_fp8.rs:67-71`）与
   `<base>.fp8.weight` / `<base>.fp8.scale` 张量；`head/hc` 的副本同样由 `finish()` 在**导出时**写入
   （`src/hf/mod.rs:87-95,197`）。现场核对：`Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf` 头部
   **既无该键、也无任何 fp8 张量**（`strings | grep -c '\.fp8'` = 0）⇒ 现件上 `serve --dense-fp8` 是**静默 no-op**
   （`dense_twins.rs` 的 `on = g.get(KEY).is_some()` 为假，双生张量查不到即回 BF16 路径）。
2. **更硬的一层在核上**：FP8 权重配的 16-bit 激活 GEMM 只编到 **sm_80 以上**——
   `src/cuda/fp8_mm.cu:270` "sm_80 and newer: the W8A16 GEMMs on mma.sync m16n8k16 BF16"，
   W8A8 更是 sm_89+（`:552`，且 `--dense-fp8-prompt` 自述 "sm_89+; elsewhere ignored"）。
   V100 = **sm_70**，`mma.sync m16n8k16` 是 Ampere 起的 BF16/A8W8 形态，Volta 只有 `m16n8k8` fp16。
   ⇒ 即便把副本烘进文件，本机也没有读它的 GEMM。**该票要活，得先写一个 sm_70 的 FP8→FP16 反量化乘路径**
   （与 NVFP4 的 W4A16 反量化税同族，属"动 61 % 本体"那一档），不是配置票。

**臂 C `--expert-mmq --expert-grouped` 判 no-op（旗标自己的门控就排除了我们）**：

- `--expert-mmq`：文档限定 **Q4_K / Q5_1** 专家的 9-63 token 步（`src/cli/serve/switches.rs:1081-1086`）——
  我们的专家是 **NVFP4**，不在这两个类型上。
- `--expert-grouped`：限定 **Q4_K / Q5_K / Q6_K** 且 "**a V100 whose expert cache holds every expert**"
  （`:1088-1094`），上游还专门补了一条提交让它在"**专家从 host 内存读的层**"上跳过（`3abe2c4b` #1369/#398）。
  我们的缓存 49 层 / 18 354 槽（47.31 GiB）是**流式**的（`expert_host_mib=67350`、5.5 swaps/步），
  两个条件都不满足 ⇒ 起不来。
- **结论**：两臂都不值得为取证停一次生产。取证并入**下一次因别的原因开的干净车道**（一条 boot 行即可），
  在那之前按 no-op 记账。

### 60.2 bump 后的三件新事实：窗确实成得了、每行字节"线性"（(3) 已由 §60.3 推翻）、外加一条 395 s 的准入停滞

#### (1) 深窗内容锚点 3/3（生产 boot `legion-6-20261212-202240`）

| f | ptok | needle 深度（token） | ok | finish |
|---|---|---|---|---|
| .25 | 261 377 | 65 329 | ✓ | stop |
| .50 | 261 377 | 130 658 | ✓ | stop |
| .75 | 261 377 | 195 987 | ✓ | stop |

**口径必须写清楚**（否则这张表以后会被读成它没测的东西）：`fit()` 为了把 prompt 顶到窗口，会把
**同一条 prompt 最多发 8 次**去读 `usage.prompt_tokens`（`eval/needledeep2.py:81-98`），所以判 ok 的那次
`ask()` 跑在**前缀已热**的路径上（`wall=2.2-2.6 s`、`cached_tokens=261376`），而冷 prefill 那一趟
（169-174 s）只用来取 token 数、不判分。⇒ 这张表量的是**"KV 经 host 镜像 / conv-tier 恢复以后还能否取回
正确内容"**，不是"冷 prefill 之后的检索"。与既有基线同夹具 ⇒ 可比；与"冷路径检索"不可比。

#### (2) 轮转窗的病根在 bump 后不再是 `lend`

`src/engine/lm/pipe.rs:135` 的 formation 账本（本线车道 `LEGION_DEBUG_STEP_TIMING=1`），在**纯净 bench
boot**（`f6/b1212/B-engine-194951.log.gz`，19:49-20:18）里读到的不是 §59/§60 那套"根本没批"的形状：

```
max_decoding 直方图 {1: 9, 2: 2, 3: 1, 4: 1}   formed=4   veto_lend=0   veto_geometry=0   subgroup_steps=0
```

即 **C2/C4 期间窗确实成形、并且真到过 4 行**，`veto_lend` 一分没有；被扣的 177 步全在
`single_seq_steps`（同刻只有一行可组）。生产 boot（202240）里 106 条账本全 `formed=0`，但
`max_decoding=1` —— needle 车道是单请求串行，按 `pipe.rs:145-152` 的注释这属于**工作量形状**而非调度失败，
不能拿它给 `lend` 定罪。**结论：层 2（`can_lend`/`micro_for`）从"必做"降为"先复核"**，复核的判据见 (3)。

#### (3) 每行字节近似线性 ——**本条已由 §60.3 推翻**（记账口径，不是物理）

同一 bench boot 的 `request done` decode 段（每流 tg、每 token 流过模型的字节、HBM roofline 占比）：

| 档 | 每流 tg | 每 token 模型字节 | 合计 gb_s | HBM roof % |
|---|---|---|---|---|
| C1 | 47.7 | **4.96 GB** | 237.9 | 26.0 |
| C2 | 26.3 / 26.0 | 10.39 / 10.45（**2.09×**） | 272 | 29.7 |
| C4 | 17.7 / 19.0 / 20.2 / 20.3 | 21.2-25.4（**4.3-5.1×**） | 440-522 | 48-57 |

**这张表不能读成"行间不共享"。** `decode_model_gb` 是**引擎全局计数器**在该请求生命周期上的差值，
代码自述即"一条 batch 里的步，对批内每条请求各记一次"（`src/engine/lm.rs:11949-11950`）。并发行因此
各自报回**整窗**字节，再除以自己的 token 数，必然随行数线性上涨——与共享与否无关。指纹就在数据里：
C4 四行的 `decode_model_gb` 近乎相等（10 780 / 10 511 / 10 835 GB，只有提前收尾的那条 7 442）。
正确的尺子是**每聚合 token 的窗口字节** = 窗口总量 ÷ 该档总 token：
**C1 4.96 → C2 5.23 → C4 6.12 GB**，4× 并发只多 23 % 字节 ⇒ **深窗确实在共读权重**。
round 级的直接证据（一条 round 服务两条序列时字节与墙钟同时下降）与由此重排的挂账，见 §60.3。

#### (4) 新发现的缺陷：空闲引擎上，一条 262 K 请求在准入里被扣了 395 秒

生产 boot 202240，12:38:39→12:45:13（UTC）之间**没有任何引擎日志**（只有面板轮询），而一条满窗请求正在等：

```
12:45:14.543 INFO admission waited queue_ms=395187 pop_ms=63 place_ms=395124 first_pop_ms=6
                 last_wait="kv-blocks" hydrated=true prompt=261612
```

- 395 s 全在 `place_ms` 一侧（`src/engine/lm.rs:8866` 起表、`:8493` 结算）＝ **`place()` 反复说"还不行"**，
  不是排在别的请求后面（`pop_ms=63`）。
- 结束它的是一条**无关**的探针请求：12:45:13.935 `admission ledger` → 12:45:14.370
  `conv tier: hydrate upload blocks=15 pending=true` → 同一秒放行。放行后 prefill 以 8192 tok / 7.3 s
  （≈1130 tok/s）正常推进，196 076 token 用 174 s。**即：这一条请求的墙钟有 69 % 是被准入扣掉的，
  而不是算掉的。**
- 代码里只有一处能解释"整段时间零日志"：`src/engine/lm.rs:8585-8630` 的空闲分支——`decoding`、
  `prefilling`、`pipe` 全空而 `waiting` 非空时，**只有** `waiting.any(|w| w.awaits_hydrate())` 才走
  5 ms 有界重试，否则 `rx.recv()` **无限休眠**，等下一个请求把它叫醒。而 `awaits_hydrate()` 的定义是
  `job.hydrate.is_some()`（`src/engine/lm/preempt.rs:108-113`），`place()` 在"池子不够"那条路上会先
  `hydrate_abort`（`src/engine/lm.rs:9160-9166`）——`hydrate.take()`（`:9019`）把 `hydrate` 置空——
  于是一个**因 KV 块不够被扣住的行，恰恰不再满足唤醒条件**。
- 这条把"生产很慢"从推测变成可判：**不需要 GPU 忙、不需要并发，单条深请求即可触发**，且它对用户表现为
  "请求发出后几分钟无响应"，与崩溃不同、与 prefill 慢也不同。

**已落地的取证件（本轮唯一代码改动，纯日志）**

- `HydrateTask::progress()`（`src/engine/lm/conv_tier.rs:2265`）：`(produced, taken, queued)` 窗口数。
- 三个站点各 1 Hz 的 `admission hold` 行（`place_held_due`，`src/engine/lm.rs:12099` 起）：
  - 站点 0 = 池子不够：`want / free / reserved / available / fresh / ext / kv_keep / resumed / warm_rows / parked`；
  - 站点 1 = 冷层未交货：`produced / taken / queued / blocks / budget / free / reserved`；
  - 站点 2 = 空闲引擎选了无限休眠：`rows / free / reserved / parked / warm_rows`，醒来再补一条
    `admission hold ended: slept_ms=…`。
- **判读法**：停滞再现时
  - 只有站点 2（无 0/1）⇒ 行是被"睡眠"扣住，不是被池子扣住 ⇒ 修复＝把唤醒条件从 `awaits_hydrate` 扩到
    "任何 place 拒绝"，并带**有界** tick（避免 5 ms 热转）；
  - 站点 0 在打 ⇒ 是 `want` 对 `available` 的容量账 ⇒ 顺着 `reserved`（`:9147` 从 `free_blocks` 里减掉）
    与 `warm_rows`/`parked` 不还块的路径查；
  - 站点 1 在打 ⇒ 生产者侧（读/哈希/门） stalled，回到 §445.6 那把尺子上加时间。
- 纯日志：不移动数值路径，因此**不重跑三门禁**，按普通换件跑一次 boot 冒烟即可。

**顺带一条观察（未立案，量级先记着）**：同一 boot 内 `conv-tier` 线程累计 **211.7 s CPU**，超过引擎线程
`legion-qwen35` 的 184.8 s，是进程里最大的 CPU 消费者；而该 boot 的 `bytes_hydrated` 只有 82 MiB（按
124 MB/s 的纯标量哈希尺 ≈ 0.7 s）。所以这 211 s 的大头在**写侧**（flush + 校验），不是读侧。它是否与
深窗刷盘挤占 host 内存带宽（§430 的量尺抖动来源）同源，下一个 boot 用站点 1 的 `queued` 一并看。

### 60.3 round 级账本推翻 60.2(3)：深窗确实在共读权重，墙在每轮的主机侧，不在带宽

**先立口径**（这一节的数字全部来自 `piped round timing`，与 `request done` 不同源）：`round_ms` 是一条
round 的全墙钟（launch + 出组的 sample/commit/draft + 等其余 stage），`submit_ms` 只是其中的 **launch**
（`src/engine/lm/pipe.rs:386-388` 的注释给的定义）；本轮字节同样是**全局计数器的差值**，所以只在**同一
in_flight 形状内**可比，不能当"这一组序列的净读"。采样 1/8、1/2、1（`LEGION_DEBUG_STEP_TIMING`=1/2/3，
`pipe.rs:394-399`）。

**4 卡同窗族两臂**（2026-12-11 的 §59.10 三臂，日志还在：`logs/legion-4-20261211-190732.log` = 现档
`min-group 1`，`-191103.log` = G2 `min-group 2`，`-192216.log` = G2S8）：

| 臂 | round 形状 | 轮数 | `round_ms` | `submit_ms` | submit/round | 本轮字节 | 每序列 token 字节 | `in_flight` |
|---|---|---|---|---|---|---|---|---|
| 现档 | seqs=1 rows=1 | 499 | 12.81 | 8.05 | **63 %** | 4.973 GB | 4.97 | 3 |
| G2 | seqs=2 rows=2 | 249 | 11.15 | 8.91 | **80 %** | 3.223 GB | **1.61** | 1 |
| G2S8 | seqs=2 rows=4 | 141 | 29.50 | 11.67 | 40 % | 4.426 GB | 2.21 | 1 |

6 卡纯 bench boot（`f6/b1212/B-engine-194951.log.gz`，261 条全是 `seqs=1`）另给一条：
`rows=1/2/3` 的 `round_ms` = 10.58 / 17.34 / 21.36 ms，而本轮字节 4.618 / 4.155 / 4.883 GB **几乎不随
rows 变** ⇒ MTP 补出来的验证行买的是墙钟，不是字节。`in_flight` 分布：=3 有 125 条、=2 有 51 条、=1 有 83 条。

**三条结论**

1. **60.2(3) 的"每行字节线性 ⇒ 行间不共享"是记账假象，作废。** `decode_model_gb` 的定义就是"一条 batch
   里的步，对批内每条请求各记一次"（`src/engine/lm.rs:11949-11950`），并发行各报整窗字节、再除以自己的
   token，必然线性上涨。改成**每聚合 token 的窗口字节**：C1 **4.96** → C2 **5.23** → C4 **6.12 GB**
   （4× 并发只多 23 %）。G2 的直接证据更硬：一条 round 服务两条序列时，每序列 token 字节 4.97 → **1.61**（3.1×）。
   **深窗在共读权重**，"同窗去重"这张票的前提不成立，**撤**。
2. **形状这一档从此结案（升级判据，不必再回锅）**：G2 在字节和墙钟上都赢（round 更短、字节更少），
   聚合理应翻倍，实测却 −5 %（§59.10）——原因写在同一张表的 `in_flight` 列：`min-group 2` 把在飞的 round
   从 3 压到 1，**丢掉的是重叠，不是共享**。现档 `min-group 1` 保留。
3. **剩下的墙在每轮的主机侧**：现档一轮 12.81 ms 里 8.05 ms 是提交（63 %），G2 是 8.91/11.15（80 %）。
   设备侧远未饱和——`decode_mem_roofline_pct` 在 C4 也只有 48-57 %，且这把尺子的分母是**单卡**
   （三个不同 boot 上 `decode_mem_gb_s ÷ roofline_pct` 都落在 ≈ 895 GB/s，`src/hw/roofline.rs:64-68`
   按 stage 的卡数相乘，本车道每 stage 一张卡）。C4 的 473 GB/s 聚合设备流量 ÷ 6 stage ≈ 每卡 79 GB/s
   ≈ 单卡 9 %：加卡、加带宽都不解决；**能解的是每轮 8-9 ms 的主机成本**。

**新发现的两把现成尺子（零改码，面板已经在触发它们）**

- `/v1/stats` 的 `engine.step_phases`：七相位每步 µs（`loop / plan / pack / exec / sample / device /
  finish`，`src/dashboard/hub.rs:19`、`src/engine/lm/host_time.rs`）。注意 `exec` 含"图提交 + 设备计算"，
  所以它**不能**单独把 launch 从设备时间里剥出来——能剥的是下一条。
- `/v1/stats` 的 `engine.stages[]`：**每 stage（每卡）**的 `device`（HBM 读）、`link`（C2C）、
  `experts_streamed`、`kv_host`、`seconds`、`steps`。这是"GPU1 忙、其余围观"这类判断的**直接证据**，
  不需要 NVML 猜。
- 两者只在 dashboard attached 时才计数：`hub::wanted()` 由"过去一分钟里有 `/v1/stats` 客户端"点亮
  （`src/dashboard/hub.rs:1-4`）——**我们的监控面板每 1 s 就在拉 `/v1/stats`，所以生产上一直是亮的**。

**挂账重排（本节生效）**

| 票 | 状态 | 依据 |
|---|---|---|
| ~~同窗去重~~ | **撤** | 共读已在发生（G2：1.61 GB/序列 token） |
| 层 2 轮转窗（`can_lend`/`micro_for`） | **撤到"只在证据出现时重启"** | 60.2(2)：`veto_lend=0`、窗真到过 4 行 |
| **新 层 2′：每轮主机成本** | **升为第一把手** | submit 占 round 的 63-80 %；设备只到单卡 9 % |
| 跨窗预取（KV/专家回填藏进计算影子） | 保留，第二 | host-wait 的串行等待仍在，与 launch 是两件事 |
| tier-TQ（V-only） | 保留，第三 | 字节票，收益 −24 % 搬运；前提未被本节触动 |
| 395 s 准入停滞 | **取证中**（站点 0/1/2 已上生产） | 见下"已落地" |

**取数计划（下一步，需要让道时打申请）**：`LEGION_DEBUG_STEP_TIMING=3` 全采样，同 boot 跑 C1/C2/C4 三档，
每档同时刻取 `/v1/stats` 的 `stages[]`+`step_phases[]`+`latency`，产出"每轮墙钟 = 提交 / 各 stage 计算 /
出组采样"的分解表；判据 = 找出随 `seqs`、`rows`、`in_flight` 变化的那一项，它才是聚合的乘数上限。

**顺带更正 60.2 末的 conv-tier CPU 观察**：该进程 188 条线程里 `conv-tier` 只有 **1 条**；913 s 采样窗内
均值 **0.073 核**（p90 0.10、max 0.95），引擎线程 0.039 核，全进程 112.6 核·秒（脚本
`eval/spin4.py`；上一版 `spin2/3.py` 把 `clk_tck` 漏除，读数放大 100×，作废）。引擎忙样本里 conv-tier
0.151 核、空闲 0.026 核 ⇒ **不是热转**，211 s 累计是风暴期写侧真实工作。**但这不给"刷盘挤 host 带宽"翻案**：
flush 走 DMA/memcpy，CPU 尺子看不见它；要判 §430 的量尺抖动，得在刷盘 burst 的同秒读面板 `bw_*`/`link_*`
与 `stages[].link`，已并入上面的取数清单。

**面板的一处衔接**：`admission ledger` 的词汇只有 `block_budget / block_park / block_hydrate /
stop_prefill_slots / stop_max_seqs`（`src/engine/lm.rs:12032-12036`、`:12070-12076`），而 60.2(4) 的停滞
`last_wait="kv-blocks"`（`WaitWhy::Blocks`，`src/engine/lm.rs:8936-8940`）**不在其中** ⇒ 面板永远命名不了
这类停滞。站点 0/1/2 正是补这个洞；值得把它并进 ledger 词汇再提上游，面板不改解析即可显示。

**本节落地记录（2026-12-12 21:20 CST）**：生产 6 卡道换件 `bin-hold1212`（sha `9a568dc7…`，git head
`405d883`，含站点 0/1/2 + `HydrateTask::progress()`；纯日志、不移动数值路径 ⇒ 不重跑三门禁，按换件跑冒烟）。
换件前确认 20:55 起无推理请求（面板轮询不计）。冒烟：`/health` ok，短请求两轮（17×23=391，`finish=stop`），
`WARN/ERROR` 计数 **0**。容量守恒：`slots=18 362 / 47.310 GiB / layers=49`（上一 boot 18 345 / 47.315，
差 +17 槽 = 自由显存探测舍入，±0.1 %）；conv-tier `46 284 blocks / 149 states / 77.1 GiB，0 missing`。
归档 `bootlog/legion-6-20261212-212053-hold1212-prod-20261212-212241`，面板随道起（`panel.pid`）。
取证期间**不手动打负载**，等真实流量把站点 0/1/2 喂出来。

### 60.4 面板接上七相位尺之后：它在流水形态下结构性不完整（含两处采集器缺陷）

给 `tools/ac922/perf_panel.py` 接 `/v1/stats` 的两把现成尺子时，先把"为什么这块屏一直空着"查清了。
三条结论，前两条是面板自己的缺陷，第三条是引擎的。

**(1) 采集器缺陷一：窗口守卫写在基线更新之后，条带永远不出数。**
`phase_split()` 原先每轮都先执行 `S.live_cum = (t, ...)` 再判 `(t - base[0]) < 1.5`；采集器主循环
`time.sleep(1.0)`，于是 `dt` 恒为 ~1.0 s，守卫恒真 ⇒ 条带在实时面板上**从未出现**，只有我手工按
1.5 s 间隔采 `/v1/stats` 时才出数（那组读数见下）。修法是基线只在"窗口被消费"或"确认无步"时推进，
短轮询保留旧锚点，让窗口自然长到下一次（`c2848eb4`）。

**(2) 采集器缺陷二：`wall_us_step` 是周期不是成本。**
它等于 `dt / dsteps`，即**平均步间周期**；只有车道饱和时才等于单步墙钟。车道刚闲下来时窗口被步间
空档主导：实机读到 11 步 / 1.6 s ⇒ "151 ms/步"，而同形状饱和轮是 12 ms。若照原样标成 `wall/step`，
面板会在一个正常的时刻宣布一次 12 倍劣化。现在标题改成相位之和 **`billed X ms/step`**（主机时钟真
记账的部分），周期降级为标尺并写出空档占比；新增"稀疏窗"夹具把这条锁住。

**(3) 引擎侧结构性局限：流水形态下七个桶只覆盖一轮的一小部分。**
`src/engine/lm/pipe.rs` 全程没有 `clock.lap`，`Plan/Pack/Exec` 只在走 `Worker::step` 的步上填充
（`src/engine/lm/host_time.rs` 的 `HostClock::step()` 只在非流水路径被调用）。所以面板上那截灰色尾巴
必须叫 **unlapped** 而不能叫 idle——它是**正在飞行中的那一轮的 launch 与设备等待**，引擎在别处记账：
`piped round timing` 的 `submit_ms / round_ms`。实机两次读数（6 卡道 `bin-hold1212`，一条 35 token 短请求）：

| 采样 | 步数 | 周期 | billed（lapped） | 相位分解 |
|---|---|---|---|---|
| 手工 1.5 s 间隔 | 84 | 17.98 ms | 3.04 ms（17 %） | exec 475.7 µs、device 2496.7 µs、loop 1.2 µs |
| 面板 2 s 窗（饱和段） | 21 | 92.10 ms | 30.1 ms（33 %） | exec 26.7 ms、device 3.0 ms、loop 0.2 ms |

⇒ **二开第一块砖的形状已经清楚**：在 `pipe.rs` 的轮次边界（`pipe_round_begin` / `pipe_round_end`）
加一对 `clock.lap`，把 submit 与收割分别计入新相位，面板与 `/v1/stats` 立刻能按桶给出 §60.3 想要的那张
"每轮 = 提交 / 各 stage 计算 / 出组采样"分解表；在它落地之前，**round 的分解只能用 `piped round timing`
日志行**（`tools/ac922/seqs.py`、`eval/g2.py` 已按此取数）。

**取证工具**：`tools/ac922/verifyphases.sh` —— 一条短补全 + 采样采集器，key 从采集器自身环境读
（`lane.env` 里有多个 key，任一都不得打印）。不是 bench，不产出任何速率结论。

### 60.5 395 s 准入停滞：不等日志，源码层已经钉死（并落成单变量 env 档）

站点 0/1/2 上生产后（`bin-hold1212`，21:20 起）本 boot 只被 warmup 触发过 site 1 三条
（`prompt=1024/256/128`、`produced=0 taken=0 queued=0`），395 s 那种 `kv-blocks` 停滞还没被真实流量喂出来。
但**不必等它**：把三个站点的唤醒条件读到底，这条停滞是代码结构必然，不是偶发。

**链条（每一环都是源码事实）**

1. `Worker::place()` 的池空间闸门：`want > available(self)` 时（`available = free_blocks − reserved`，
   `src/engine/lm.rs:9171`）先 `radix.evict` → `evict_warm` → `drop_tails` 三重回收；仍不够且这行**带着
   hydrate 任务**，就 `self.hydrate_abort(hydrate, false)`（`:9187`）。
2. `hydrate_abort` 里 `hydrate.take()`（`:9040`）把任务摘掉并 `pool.decref` 归还 parked 块；返回处
   `job.hydrate = hydrate`（`:8908`）⇒ **该行的 `job.hydrate` 现在是 `None`**，随后
   `return Placement::Wait(WaitWhy::Blocks)`（`:9216`）。
3. `Waiting::awaits_hydrate()` 就是 `job.hydrate.is_some()`（`src/engine/lm/preempt.rs:108-112`）
   ⇒ 被池空间卡住的行，**恰恰不满足**"等待生产者"的判据。
4. 引擎在主循环里遇到"无 admissible 行 + 队列非空"时分流（`src/engine/lm.rs:8585-8598`）：
   `awaits_hydrate` 为真才走 **5 ms 重试**；否则走 **无超时 `rx.recv()`**（`:8616`）。
5. 于是：一行因池空间被 hold、且引擎此刻无步可跑 ⇒ 循环睡在信道上，**唤醒条件是"下一个请求到达"，
   而不是"块回来了"**。块何时回来由别的行的生命周期决定，与本行无关。这就是 60.2(4) 那条
   `last_wait="kv-blocks"`、`place_ms=395 s` 的形状。
6. 顺带一条同源事实：`self.reserved` 只在 placement 成功（`:9374 += fresh`）与步内提交/让块
   （`:9414 / :9713 / :9743 / :9878`）时变动 —— **无步则不回收**。所以"等下一个请求"在
   `reserved` 虚高时根本不自愈。

**补丁形态（已落，`e710e79`）**：给 site-2 那条分支装自己的重试时钟
`LEGION_PLACE_HOLD_TICK_MS`（`src/engine/lm.rs`，与 `place_held_due` 同处），
**默认 0 = 逐位等于现网**（仍走无超时 `rx.recv()`），>0 时按毫秒 tick 重试。站点 2 的日志多带
`tick_ms` 字段，1 Hz 限流不变，现网取证口径不受影响。

**为什么默认必须是 0**：tick>0 不改任何数值路径，但它改变**下一个步成形时窗里有哪些行**——
batch 形状变 ⇒ 归约顺序变 ⇒ greedy 可在近平手处分叉（与 `--prefill-chunk` 同类）。所以这是一条
**要走三门禁的 A/B 臂**，不是可直接开的开关。

**A/B 设计（下一次因别的原因开干净车道时顺带跑，不为它单独停车）**

- 夹具：现成的风暴夹具把 KV 预算压到"必须 hold"的形状（`--resident-window-budget` 收到 ~1.2×满窗），
  先 3 条深冷行占满池，再撤掉其中一条的引用让块回来，观察第 4 行何时被 place。
- 两臂：`tick=0` vs `tick=100`，同 boot 各 ≥3 测。
- 判据：被 hold 行的 `admission waited` 里 **`place_ms` 中位 ≤ 200 ms**（现网该量级是分钟），
  且三门禁绿（det 三跑在 tick>0 下**不要求**与 tick=0 同串，只要求自身可复现；divprobe + NIAH 过）。
- 若判负（例如 tick 只是把停滞变成高频空转、`place_ms` 不降）⇒ 说明块确实没回来，
  病根在 `reserved` 的记账而非唤醒条件，届时改查 `:9878` 那条让块路径。

**与面板的衔接**：站点 0/1/2 的行仍不在 `admission ledger` 词汇表里（`lm.rs:12032-12036`、`:12070-12076`
只认 `block_budget/block_park/block_hydrate/stop_prefill_slots/stop_max_seqs`）——把这三条并进 ledger
是上游该收的小件，面板不改解析即可显示（60.3 末已记）。

### 60.6 顺带挖到一条已定价的配置级杠杆：末卡的结构性短板（`--pipeline-mtp-split` / `--layer-split`）

看 `bin-hold1212` 的 boot 行时发现现网 6 卡的层切分是**均分**，而末卡扛的常驻权重是别的卡的两倍：

```
weights per stage  layers=[0..8, 8..16, 16..24, 24..32, 32..40, 40..48]
                   weights_gib=[0.77, 0.71, 0.71, 0.71, 0.71, 1.44]
```

`src/engine/lm/pipe.rs` 的注释把机制说清了：`#762` 之后**出组那一轮的 sample / commit / MTP draft 都在
末卡上做**，而 `pipe_round` 只等自己提交的那段（`round_ms` 的全貌见 `:386-388`）——末卡的每轮份额 =
它的层 + 这些额外工作，其余 5 张卡在轮内**空等这个差值**。这与 §60.3 的 "submit 占 round 的 63-80 %"
是同一件事的两个侧面：一个量的是主机侧提交，一个量的是设备侧短板。

**上游已经有旋钮，而且是作者自己在同型号硬件上定过价的**（`src/cli/serve.rs:842-852` 的旗标自述）：

- 形态：`--pipeline-mtp-split` 载入后跑一段**合成解码**（8 条普通文本 prompt、每条 128 token，
  最多 3 次尝试，`src/cli/serve/pipe_split.rs`），用 `pipe_split::Probe` 量出每 stage 每层耗时
  `layer_ms` 与末卡每轮额外耗时 `last_stage_extra_ms`，折算成 `extra_layers`，若把层从末卡挪走能缩短
  轮长就**二次加载**（自述代价：约 25 s，四张 V100）。
- 实测数字（作者：4×V100 + Qwen3.8-Flash-Next，选 14/14/14/6 而非 12/12/12/12）：
  **C=4 129 → 137 tok/s（+6 %）、C=8 171 → 188（+10 %）、C=1 −3 %、32K prompt −33 %**。
- 判据链：`skip_reason()` 要求 `--pipeline-groups ≥ 2`、MTP 头在位、**未给 `--layer-split`**、
  非 `--node-rank`/非 TP、`--gpus ≥ 2`。**现网六条件全中**（groups 6、`--spec mtp`、argv 无
  `--layer-split`、`--gpus 6`）⇒ 这是一条**没被试过、且已知有正有负**的臂。

**为什么不能照搬**：−33 % 的长 prompt 劣化打的是我们最疼的地方——本轮日志账本里冷 prefill 占墙钟
93 %（§60 前的日志分析）。作者自己给的原因是"最长那一段层数变多 + 末卡的长 prompt staging 装不进
它的缓存槽"，即**末卡权重两倍这个事实会反过来惩罚 prefill**。所以直接开 `--pipeline-mtp-split`
对多智能体深窗车道可能是净负。

**建议的两臂（都要卡，需让道窗口，届时打申请）**

1. **只测不切**：起一辆 `--pipeline-mtp-split` 的 dev 车道，取 `--pipeline-mtp-split: measured the
   decoding groups' rounds` 那一行的 `layer_ms / last_stage_extra_ms / extra_layers / split` 六个字段。
   这就是 §60.3 取数计划里"每轮 = 提交 / 各 stage 计算 / 出组采样"分解表的**末卡税**那一列，
   不用写一行码；若 `extra_layers < 1` 则本杠杆整体结案。
2. **按量手工定幅**：拿到 `extra_layers` 后用 `--layer-split` 手工只挪它（例如 6 卡 48 层
   从 8/8/8/8/8/8 → 9/9/9/9/8/4），而不是接受探针为轮长最优选出的激进切法；A/B 判据同 §59.10
   的配对量尺（同 boot ≥3 测取中位剔首、C4 方差 ±8 %），且**必须同时读 262K 冷 prefill 的墙钟**，
   劣化超过 5 % 即判负。

**记账要点**：这条不改数值路径之外的东西，但改层→卡分配 ⇒ 每卡专家缓存份额随之变（旗标自述末段），
CUDA graph 形状亦变 ⇒ **按 batch 形状类改动走三门禁**，1K-token 段不得背书。

### 60.7 取证口径：`bin-hold1212` 这条 boot 是空道，任何速率结论都不能从它取

2026-12-12 22:05 复核（`logs/legion-6-20261212-212053.log`，起道 21:20，只读 + 两条自己的短请求）：

- **`request done` 仅 13-14 条**，`queue_ms` 14 个样本 **min=5 / p50=9 / max=1058**；面板侧解码速率全窗为 0。
  即 21:20 之后**没有用户流量**（用户先前"还是不行，我切掉了"，此后未切回）。
- `/health` 的 `conv_tier` 段坐实同一件事：`walks=7`、`tokens_hydrated=448`、`states_ok=3`、
  `chains_present=19` —— 一次真正的深窗驱逐-复活都没发生。
- 因此：
  1. **§60.5 的 395 s 停滞不会被这个 boot 喂出来**（它需要深窗并发风暴）；站点 0/1/2 只在 warmup
     触发过 site 1 三条，属正常。
  2. **C1 状态缓存的命中率无结论**：`state_cache_hit=1 / miss=2`（n=3）是噪声；且
     `state_cache_bytes=0.22 GiB`，预算 2 GiB **远未用满** ⇒ 现在既没有扩大预算的理由，
     也没有缩小的证据。`docs/ac922-revive-queue-1s.md` 的 1.01 s 税（旧 p50 1013.8）在本 boot 的
     唯一接近值是那条 `queue_ms=1058 / pop_ms=1058 / place_ms=0 / last_wait="pop"`，
     形状是**冷未命中的状态哈希**（C1 已定案的机制），不是准入停滞，也不是 tick。
  3. 想要真数字：要么等用户把流量切回并留够时间，要么在**停生产进程 + 换端口**的干净车道上按
     `AC922-bench-catalog.md` 的工况重取（这是纪律，不是可选项）。

**顺带一条面板口径修正**：`/health` 只在被拉取时反映瞬时值，采集器每秒拉的是 `/v1/stats` 与
`/metrics`，`conv_tier` 段来自 `/health` —— 计数器的**差分**口径与 `S.rates` 一致，但
`state_cache_*` 这类**只在 /health 出现**的量目前不进气泡图。若要把复活命中率上图，
需要采集器加一路 `/health` 差分（小件，挂账）。

### 60.8 轮次 lap 已在真机 C2 验收；§60.4b 的"重复计数"疑点结案（`loop≈1 µs` 是正确读数）

**先把度量语义钉死（只读源码，零改动）**

- `src/engine/lm.rs:8184` 是引擎主循环，`:8263` 的 `let mut at = Instant::now()` 在它**体内**（缩进 12），
  所以 `at` 每轮迭代重新锚定；`:8653` 的 `lap(Loop, &mut at)` 记的是"轮首"（收完请求之后的准入/成形），
  而步后的 `:8735` 又 `let mut at = ...` **遮蔽**了外层那个，于是 `:8826` 只记步后簿记尾段。
  ⇒ Loop 不覆盖 step 区间，Plan..Finish 与 Loop 不重叠，§60.4b 担心的重复计数**不存在**，
  `loop_us ≈ 1-2 µs` 是正确读数，不是漏计。四处 `clock.lap` 的锚点自 `67204d70`（初始提交）未变。
- 由此面板的 `unlapped` 有一个**设计上**的缺口：阻塞收请求在 `:8243 self.recv_idle(&rx)`，位置在
  `:8263` 锚点**之前** ⇒ 车道空闲时的等待天然不进任何桶。读数纪律：只有"确知有步在跑"
  （`steps > 0` 且 `wall_ms/step` 与 `piped round timing` 的 `round_ms` 同量级）时，`unlapped` 高才是问题。

**60.4b 验收（6 卡生产 `bin-tick1212`，14:23 UTC，两条 1200-token 并发，非 bench、不读速率结论）**

| 量 | 值 | 判读 |
| --- | --- | --- |
| `lapped` | **1.019**（428 步 / 2.87 s ⇒ 6.71 ms/步） | 修前 0.14-0.33；轮次的 launch 与尾等现已入账 |
| `exec` / `device` | 5758 / 1075 µs·步⁻¹ | 对得上引擎自述的 `submit_ms` 与 `round_ms - submit_ms` |
| `stage_busy` | 六卡 0.232-0.261 | 六张都在动，但各自只有约 1/4 时间在算 |
| 聚合（口径记录，非测量结论） | 68.08 + 65.70 = **133.8 tok/s** | 同 lane 早前单流 83.9 ⇒ **×1.60**，不是 ×2 |
| `piped round timing` | `submit_ms=5.5-6.3 / round_ms=8.6-9.4`（63-73 %） | §60.3 的"submit 占大头"在 6 卡复现 |
| 链路 | `decode_link_gb_s` 2.0-3.5、roofline 59-65 % | 带宽仍非矛盾（与 §60.1 一致） |

**C1 陷阱（本轮作废过一次读数的原因，现已写进工具本身）**：单条解码序列时
`groups_of(1, groups, min_group) == 0` ⇒ `step_piped` 直接落回 `Worker::step`
（`src/engine/lm/pipe.rs:283-291`）⇒ 轮次 lap 不可能触发。`tools/ac922/verifyphases.sh`
第三参数 `CONC` 即为此设，验收一律 `CONC >= 2`。

**日志侧的形状证据**：`decode window formation … veto_prefilling=0 veto_lend=0 veto_cache=0
veto_geometry=0 veto_shape=6 formed=1 max_decoding=2` —— 6 次 starved 全是 `single_seq_steps`
（第二条尚未进入解码），窗确实成过；且 `piped round timing`  sampled 行全是
`group=0 seqs=1 rows=3 in_flight=1 batch=2`（2 条序列 ⇒ 2 组 × 每组 1 序列）。

**由此浮出一条比 §60.6 更基础的开放变量**：`in_flight` 是在 `pipe_round_end`（全 barrier，
`src/model/core/exec/pipe.rs:264-265`）**之后**采样的，`=1` 有两种解释：

1. 稳态真只有 1 件在飞。`pipe_round_run` 要求 `pipe.iter().all(|p| p.stage > 0)` 才允许进件
   （`:369-373`），即每轮最多进 1 件、且 stage 0 必须空着；2 组 × 6 stage 时理论在飞可达 2，
   若实际停在 1，六卡流水**从未重叠**，`stage_busy≈0.25` 正是这个形状的直接后果——二开枪就在
   "加深在飞件数"，而非末卡税。
2. 1/8 采样恰好总落在出件之后（`every = 8`，`group` 交替周期 2 ⇒ 8 的整数倍总看到同一相位）。

两者对聚合的含义相反。裁决只需 `LEGION_DEBUG_STEP_TIMING=2`（每 2 轮一行；`step_timing()` 走
`OnceLock` ⇒ **必须重启**才生效）+ C2/C4 各 60 s：纯日志、不改数值路径、不需质量门禁。
现网该值为 `1`（`lane.env:47`），所以只能采到 1/8。
> 本节这条"开放变量"在 §60.9(1) 结案：`in_flight=1` 是**取值时点**（barrier 之后）加**采样相位**
> （`every=8` 在交替出件序列上锁死一个组）造成的，不是流水没重叠；且 `=2` 仍是偶数步长，
> 要破相位必须 `=3`。

**顺带修一处工具口径**：`verifyphases.sh` 的 `curl -w` 里我写过 `wall=%.2fs`（printf 语法混进了
curl 的 format），已改为 `%{time_total}s`。

### 60.9 轮次账本闭合：`in_flight=1` 结案、`--pipeline-mtp-split` 不采纳、6 卡聚合的结构条件

**(1) `in_flight=1` 不是"流水没重叠"，是取值时点 + 采样相位。**

- 取值时点：`piped round timing` 打在 `pipe_round_end()` **之后**（`src/engine/lm/pipe.rs:401-438`），
  而 `pipe_round_end` 是"等齐所有级"的 barrier（`src/model/core/exec/pipe.rs:264-265`）。
  出组那件已被取走 ⇒ G=2 时轮末在飞**恒为 1**，与流水是否重叠无关。
- 采样相位：`PIPE_ROUNDS` 只在**有组出件**的轮自增（`src/engine/lm/pipe.rs:371-409`），出件按组
  交替 A,B,A,B ⇒ `every=8` 必然总落在同一相位。实测该 boot 104 行**全部**
  `group=0 seqs=1 rows=3 in_flight=1 batch=2`，与此一致。
- ⇒ 破相位需要**奇数步长**：`LEGION_DEBUG_STEP_TIMING=3`（`every=1`）。`=2`（每 2 轮）仍是偶数步长，
  依旧只看得到同一个组——本节把 §60.8 的裁决臂从 `=2` 改成 `=3`。

**(2) C2 轮次账本（6 卡 `bin-tick1212`，两条 1200-token 并发，14:23 UTC）**

| 量 | 值 | 含义 |
| --- | --- | --- |
| `round_ms` / `submit_ms` | 9.42 / 6.23（中位，n=104） | **submit 占轮次 66 %** |
| `stage_busy` | 六卡 0.232-0.261 | 每级每轮只算 ~2.4 ms，每卡 ~75 % 时间在空转 |
| 接受 | `acc_len` **2.846**、`acceptance` 96.1 %（boot 累计） | MTP 在跑且接受率不低——不是"草稿白算" |
| 链路 | `decode_link_gb_s` 2.0-3.5、roofline 59-65 % | 与 §60.1 一致：带宽不是矛盾 |
| 聚合（口径记录） | 68.08 + 65.70 = 133.8 tok/s（单流 83.9） | ×1.60 |

轮次既不受算力限制（每卡 1/4 忙碌）也不受带宽限制，受的是**每轮固定 host 时间 × 在飞件数不足**：
`src/model/core/exec/pipe.rs:416` 的 `pooled = passes.len() > 1` —— 只有 1 件在飞的轮次，
launch 走引擎线程本体，6.2 ms 整个压在关键路径上。上游 `--pipeline-min-group` 的 help 自述同向：
min-group 1 时 **C=2 −4 %**、C=3 79→95、C=4 持平，并写明"each round's fixed host time outweighs
the stages it fills"。⇒ **聚合要乘算，结构条件是"在飞件数 ≥ 级数"**（6 卡 ⇒ 6 组 × 1 序列），
这正是"满窗并发"必须真多路同时在场的机制理由，也与 §60.4 的 `lend` 否决连成一条线。

**(3) §60.6 结案：`--pipeline-mtp-split` / `--split-last-extra` 都不采纳（现网二进制已含，无需 bump）**

- help 原文自带定价：C=4 129→137、C=8 171→188，但 **C=1 −3 %、32K prompt −33 %**；
- 我们冷 prefill 占墙钟 ~93 %（§60.1 取证）⇒ 那笔长 prompt 的税直接压在主要矛盾上，收益方向（深窗聚合）
  又正好被 §60.5/60.4 的准入与 `lend` 挡住，先修窗才是正序；
- `--split-last-extra` 是同一件事的静态形式，且 help 明示 **greedy 输出会变**（"differ from the even
  split"）⇒ 要过三门禁，税一样。
- ⇒ 两条臂记为"已定价、不采纳"；末卡税改由"件数 ≥ 级数"那条路解决，**不动层切分**。

**(4) 下一枪（免重启就能先做的那半）**：把并发推到 **C=6**（6 组 × 1 序列）跑短窗，判据两条——
`stage_busy` 中位从 0.25 抬到 ≥0.6，且聚合 ≥3× 单流（83.9 ⇒ ≥250）。若 C=6 仍不涨，
"件数 ≥ 级数"被否，矛盾回到每轮 host 时间本身，二开目标就变成把 `build_piped`/`fill_piped`
与上一轮的计算重叠（`src/model/core/exec/pipe.rs:427-466`）。

**(5) 需要一次车道让道**：把 `LEGION_DEBUG_STEP_TIMING=3` 与 §60.5 的
`LEGION_PLACE_HOLD_TICK_MS=0|100` 并到同两个 boot 里——每 boot 取 C2/C4/C6 各 60 s + 一次冷风暴，
轮次分解（谁在算、几件在飞、submit/尾等各占多少）与准入停滞一起出数。纯日志那一半不改数值路径、
不需质量门禁；tick 那一半非 bitwise、走三门禁。

## 60.10 两道草案门的源码语义、一次误读、以及 6 卡计数门的同形对照（2026-12-12 22:15-，`bin-tick1212`，6 卡，:8090）

### 60.10a 语义先钉死（`src/spec/adaptive.rs`，全部读码非推测）

- **计数门** `adaptive.rs:8` `adaptive_k`：`if batch >= cfg.max_batch { return 0; }`，函数注释原文
  "The batch gate takes precedence, even for a perfect drafter"。⇒ 它与草案质量、上下文深度无关，
  只看一个窗里有几条解码序列。上游 help：`--spec-max-batch <N>` "Disable speculative drafts at this
  many decoding sequences or more. **Not given: 8**"。
- **深门** `adaptive.rs:43` `depth_gated`：`!fixed && depth_stop > 0 && n_past > depth_stop`，help 原文
  "**0: no depth gate, the default**"。docstring 给了它存在的理由：深窗的 verify 行要对全上下文做
  注意力，host-tier 缓存下还要流读它读的 KV——"drafts that pay off at short contexts can cost more
  than they save there, while short sequences in the same window keep drafting"。
- **行预算** `adaptive.rs:48` `rows_depth_cap`：`min(k, max_rows/batch - 1)`，注释 "every sequence's
  token and its drafts within `max_rows` rows, so `max_rows / batch - 1` (0 once one row each fills
  it)"，默认 0 = 无上限。
- **`gate_until` 的适用条件**（`lm/vram.rs:99` `mtp_gate_until_default`）：豁免只在
  `mtp && !fixed && volta && cache && **stages == 2** && !tp && max_batch <= 8` 时成立。我们是 6 卡
  流水 ⇒ 拿不到豁免 ⇒ 成本模型门覆盖所有 batch。上游自述的豁免定价（Qwen3.8-Flash-Next：12 用户
  71→83、16 用户 80→89、8 用户持平 98→93）因此**不能直接搬到我们这一形**。
- **64 行悬崖**（`lm/vram.rs:112` `CUBLAS_MIN_ROWS = 64`、`:139` `head_pool_bytes` 的 docstring）：
  ≥64 行时 ggml 把量化输出头转成 F16 副本走 cuBLAS GEMM，显存从 CUDA 池取且不归还。上游记录的事故
  就是 `--spec-gate-cost-model off --spec-k 3` 在 16 序列要了 64 行 ⇒ 挤掉长 prompt lend 腾出的空间 ⇒
  32K 步缓冲往主机侧溢 284 MiB ⇒ **prefill −42%（#827）**。
- `--meta-co-init`（上游 `33da1d06`，本轮唯一新增提交）help 原文限定 "Tensor parallelism on one
  machine (`--tp` over a meta device)"，我们不使用 `--tp` ⇒ 仍不适用；但它记录的"verify 形状一变就要
  重建图，4 行步 25-60 ms 对稳态 22 ms，1600 步里两边各约 50 次"是我们开深门后要认真对待的成本项。

### 60.10b **我的误读**（本轮唯一的实质失误，按纪律单独记账）

§50.13f 的晋升串是

```
--prefill-slots 1 --spec-depth-stop 0 --mtp-window 32768 --spec-max-rows 8 --spec-gate-cost-model false
```

B1 把 `32768` 从 `--mtp-window` 旁边搬进了 `--spec-depth-stop`。按 60.10a，那个位置的 `0` 才是
"不设深门"，于是 **`n_past > 32768` 恒真的深窗一律不草稿**——而 100K-262K 正是多智能体流量的主力档。
结果 B1 修好了短窗的 C≥4，同时把 §50.13 花钱买来的深窗红利整段关掉，且关在唯一被测不到的地方。
`--mtp-window`（限制草案头自身注意力窗）留 32768 是对的，它和深门是两把不同的尺。

教训写成规则：**旗标值不能跨旗标搬运**；任何晋升串里的数字，落地前必须回到 `--help` 原文核一次
"0/默认值是什么语义"。§50.13b 的 C1 +19%/+47~52% 全部来自深门为 `0`，这一点在 60.10a 之前只是记忆。

### 60.10c 计数门的同形对照：B0 ↔ B3（浅窗，6 卡，冷臂）

形状：`cshape.sh`，win 4096 / gen 1536 / 每档两遍 / 全新标签（冷臂）/ `other=0`。
B0 = 现产基线（`--spec-max-batch 4 --spec-depth-stop 0`），B3 = 修正形
（`--spec-depth-stop 0 --mtp-window 32768 --spec-max-batch 16 --spec-max-rows 63`）。

| 档 | B0 agg（两遍 / 均值） | B3 agg（两遍 / 均值） | Δ | 该档在 B0 下是否被门 |
|---|---|---|---|---|
| C1 | 70.1 / 73.3 → **71.7** | 72.8 / 73.0 → **72.9** | **+1.7 %** | 否（两形都草稿）⇒ **空对照** |
| C2 | 107.5 / 99.5 → **103.5** | 108.4 / 102.3 → **105.4** | **+1.8 %** | 否（2 < 4）⇒ **空对照** |
| C4 | 117.7 / 123.3 → **120.5** | 143.7 / 145.2 → **144.5** | **+19.9 %** | 是 |
| C8 | 161.8 / 155.5 → **158.7** | 212.8 / 174.9 → **193.9** | **+22.2 %** | 是 |
| C12 | → **169.7** | 未跑 | — | 是 |
| C16 | 不可用（`errs`） | 245.6 / 196.4 → **221.0** | — | 是（`batch >= 16` 仍在门口） |

缩放曲线（÷C1）：B0 1.44 / 1.68 / — / 2.21；B3 1.45 / 1.98 / 2.66 / 3.03。

**为什么这组能引用而上一组不能**：C1/C2 两档在两个配置下**行为恒等**（4096 < 任何深门、2 < 4 不触发
计数门），它们给出的是 boot 间漂移的上界；本次是 **1.7 % / 1.8 %**，所以 C4 的 +19.9 % 与 C8 的
+22.2 % 落在漂移界之外。§60.10e 会看到同一把尺在别的 boot 对上给出 25 % 的空档漂移——所以**空对照档
必须每次都跑在同一个 boot 里**，不能引用别处的漂移数。

**机制指纹（同一批日志里，非推测）**：`aggbench.py:243` 的窗形键是 `mode/seqs/rows`，而
`lm/pipe.rs:425` 明写 `rows = seqs * n_tok`（每序列自己的 token + 草案）。

- B0 的 C4/C6/C8 轮次 overwhelmingly 落在 `piped/1/1`（n=279/648/600，round_ms p50 5.22-5.70）——
  每序列 1 行 = **不草稿**；只有 ramp 期少量 `piped/1/2`、`piped/1/3`（C4 共 87 个样本）。
- B3 同档 overwhelmingly 落在 `piped/1/3`（p50 9.6-13.4）= 每序列 1+2 草案，C8 起出现
  `piped/2/4`、`piped/2/6`（两条序列同窗、各自带草案）。
- `in_flight` 两形都到 5（= `--pipeline-groups 6` − 1），所以红利不是"更深的流水"，是**同一批流水里
  每次出词更多**。B3 的 submit_share 仍高（C2 0.645），与 §60.9 的主机侧墙一致。

**结案**：`--spec-max-batch 4` 是真实在案的配置级缺陷（它在 C≥4 无条件关掉整窗草稿，与深度无关），
6 卡实测把它抬到 `--max-seqs` 买到 **C4 +20 % / C8 +22 % 聚合**。B1 那组"+52~69 %"的幅度**继续作废**，
理由见 60.10e（坏 salt + 跨 boot），本表才是可引用的幅度。

### 60.10d 深窗（真满窗 260076，冷灌，同 boot）：深门打开之后

| 臂 | 深 C1 每遍 tg | 均值 | 深 C4 | 冷 prefill 吞吐 | 窗形/步级证据 |
|---|---|---|---|---|---|
| B3（`depth-stop 0`） | 41.5 / 39.8 | **40.65** | 见下 | pp 1062 / 1065 tok/s（253.8 s 灌完 256087） | `rows=1 verify=true`，step_ms p50 **40.67**（n=14，15:49-15:50 UTC） |

**深窗确实在草稿**，而且是单条深流自己草稿（不是被短流带进同一个窗）：`decode step timing` 的
`rows` 在 `lm.rs:10687` 是 `decoding.len()`（窗内序列数），`verify` 是 `plan.verify`
（`lm.rs:10796`：`let verify = n_tok > 1`）。整段深窗解码只出现 `rows=1 verify=true`，没有一条
`rows=1 verify=false`。

**每步出词的算术**：512 词元 / 12.3 s = 41.5 tok/s，步长 45 ms ⇒ **1.87 词元/步**（`steps=1`，草案与
验证在同一步计价）。对照 §50.13f 的 4 卡同形：门开 X1 = 35.77、X2/X3 = 44.15-44.92，门关 ps1s = 29.03。
6 卡 40.65 落在"门开"簇内、离"门关"簇有 40 % 距离，方向一致；**但这是跨 boot 比较，只作方向**。

幅度定案要靠同机对照（下一节 60.10e 的 ctl 臂）：上游 docstring 明确警告深窗 verify 行"可能比它省下
的多"，所以"门开了"不等于"门开了更快"，必须量。

### 60.10e 量尺裁决：为什么上一轮那张阶梯表必须作废（两条独立污染，都已修）

**(1) salt 互消 —— "冷臂"其实是 warm。** 旧 `aggbench.py:103` 用
`salt = sum(ord(c) for c in ARM + str(i))`：标签尾数字与流号在同一加法里**互为逆元**——
`sum(ord("...-c12-1")) + ord("1") == sum(ord("...-c12-2")) + ord("0")`（已验两臂 perm 同为
`[64,4,3,50]`）。于是一条臂的 stream 1 就是邻臂的 stream 0，块链去重照单全收。实测后果：B1 那条标着
`cold` 的阶梯里，`c12-1` 报 `warm=8/cold=4`、`c8-1` 报 `warm=6/cold=2`，即**一个从未用过的标签跑出了
一多半热请求**。修法：`salt = zlib.crc32(("%s\0%d" % (ARM, i)))`（`crc32` 对 `(ARM, i)` 有序混合，
无加法逆元；且不像 `hash()` 跨进程稳定——fill/measure 配对依赖这点）。

**(2) 标签跨 boot 复用 = 盘层复活。** `ARM = re.sub(r"-k\d+$", "", LABEL)` 是 regime 杠杆：标签以
`-kN` 结尾 ⇒ 同臂两遍共用一份文本（热/复活形）；以 `-N` 结尾 ⇒ 每遍独立冷文本。`cshape.sh` 旧版没有
标签前缀参数，两 boot 用同一个 `cshape-c4-1` ⇒ 第二个 boot 从 `--conv-disk` 直接 hydrate，
`cached_tokens ≈ prompt_tokens`，聚合被它没付的 prefill 虚高。**盘层是跨重启共享的**，这与本 boot 做了
什么无关。修法：第 6 参 `LP` 默认 `cs$(date +%m%d-%H%M%S)`（冷臂是默认，热臂要 `WARM=1` 明示），
并逐臂打印 `cold=/warm=`。

**(3) 因此三张旧表的处理**

| 表 | boot / 标签 | C1 | C2 | C4 | C8 | C12 | 判定 |
|---|---|---|---|---|---|---|---|
| B0 | `221555`，`cshape-*` | 71.7 | 103.5 | 120.5 | 158.7 | 169.7 | 冷臂可信（`cold=全部`），但与 B3 不同 boot，**只用于 60.10c 的空对照配对** |
| B1 "warm" | `225157`，`cshape-*`（跨 boot 复用 B0 标签） | 70.8 | 118.3 | 184.0 | 268.8 | 273.0 | **作废**：两条污染叠加，`warm=8/12` |
| B1 "cold" | `225157`，`1212-2309cold-*` | 57.8 | 72.3 | 108.4 | 147.0 | 170.8 | **作废**：C12 `cold=2/warm=10`；且 C1 空档比 B0/B3 低 19-21 % |

**(4) boot 间机器态漂移是实数，且带记忆**：同一个应该逐字等价的空对照档（C1 浅窗），三个 boot 给出
58.1（B1）、70.1/73.3（B0）、72.8/73.0（B3）。而 B1 的 `whole/1/1` step_ms p50 是 35.7-37.2 ms，B0/B3
是 28.4-31.2 ms ⇒ 慢在**步长**上，不在配置上。B1 boot 的前 15 分钟刚跑完那条热阶梯（盘层里正是它灌进去
的条目）。**结论：跑过热臂的 boot 不能用来量冷臂**；两条臂要换 boot，或者反过来（先冷后热）。
这一条也解释了为什么 60.10c 要自己带空对照档，而不是引用别处的漂移界。

### 60.10g 深 C4（冷形，B3 boot）：`agg_tok_s` 是每流速率之和，深窗冷形下它不等于并发

`b3deep-c4-1`（4×260076 冷灌，gen 512，`--prefill-slots 2`）：`wall_s 1040.1`、`agg 91.3`、
`per_stream 18.1/16.4`、窗形**只有** `whole/1/1`（n=69，p50 84.76 ms）。逐请求还原时间线
（`seconds` 不含 `queue_ms`；解码段 = `seconds - prefill_seconds`）：

| 流 | queue_ms | prefill_s | wall(=seconds) | 解码段 | tg | 解码区间（UTC） |
|---|---|---|---|---|---|---|
| 1 | 6.8 | 264.16 | 292.43 | 28.28 s | 18.07 | 15:59:28.3 → 15:59:56.6 |
| 2 | 7 176 | 516.22 | 547.10 | 30.88 s | 16.55 | 16:03:47.7 → 16:04:18.5 |
| 3 | 286 063 | 499.03 | 530.25 | 31.22 s | 16.37 | 16:08:09.7 → 16:08:40.9 |
| 4 | 545 238 | 481.27 | 493.95 | 12.69 s | **40.28** | 16:12:11.1 → 16:12:23.8 |

**四条解码区间两两不相交**（最近的间隙 = 流1 结束到流2 开始，231 s）。Σ解码 103.1 s ÷ 墙钟 1040.1 s
⇒ **重叠系数 0.099**；真实产出 = 2048 词元 ÷ 1040.1 s = **1.97 tok/s**。所以 91.3 只能读作
"四条流各自解码速率的和"，**不能读作"C=4 拿到了 91.3 的聚合"**。

**(1) 阻塞点是哪一个闸：日志直接给答案。** `admission ledger`（`src/engine/lm.rs:12091` 打印
`block_budget / block_park / block_hydrate / stop_prefill_slots / stop_max_seqs`）在 C4 时段
（15:55:00–16:12:30 UTC）命中 62 个采样秒，**62/62 全在 `stop_prefill_slots`**，其余四项为 0。
窗预算确实没拦：`--resident-window-budget 1581056 ÷ 260076 = 6.08` 行（准入判据按
`(prompt+max_tokens)` 求和，`src/engine/lm.rs:8371-8400`）。

**(2) `--prefill-slots` 不抬升聚合 prefill 吞吐，它只决定谁在排队。** 本臂聚合 prefill 速率 =
(256261+256004+255898+256140) ÷ 1040.1 s ≈ **984 tok/s**，而单流独占实测 pp = 1062/1065
（`b3deep-c1-*`）⇒ 两槽并行相对一槽**没有净增益**（−7% 以内，同 boot 噪声量级）。这与"prefill 是
算力受限段"一致：槽数把 1062 的单机吞吐切成两半各自 500，总和不涨。

**(3) gen=512 的深 C4 在结构上不可能同窗。** 每条流 256K 冷 prefill ≈ 250 s、聚合吞吐固定 ≈ 1000 ⇒
相邻两条的开解时刻必然相差 ≈ 250 s，而 512 词元解码只有 ≈ 28 s。要让解码阶段相遇，gen 要放大到
千级，或者让四条流同时从盘层复活。这既是本节读数的边界，也是下一节判别臂的设计依据。

**(4) 深窗解码被冷 prefill 挤压的幅度（本臂最有用的一个数）**：流 1/2/3 在"另有流正在 prefill"时
tg = 16.4–18.1，流 4 在全机独占时 tg = 40.28 ⇒ **−55%**。这与 §430/生产账里"prefill 占墙钟 93%"
是同一件事的两面：**深窗并发的对手不是别的深窗流，是并发 prefill 的引擎步分配**。

**(5) 已修的口径**：`aggbench.py` 现在随 `agg_tok_s` 一并打印
`decode_s`（Σ 解码秒）、`overlap_frac`（Σ 解码秒 ÷ 墙钟）、`out_tok_s`（Σ 产出词元 ÷ 墙钟）。
判据改为：**只有 `overlap_frac` 接近 C 时，`agg_tok_s` 才是聚合速度**。浅窗阶梯（C≥2 的
`in_flight` 达 3–5）overlap 本就接近 C，故 60.10c 那张表不受影响；受影响的只有深窗冷形。

**(6) 工具侧的两个自伤，都已修**

- `deepdraft.py` 的 `prompt_tokens` 每轮重算 `sum(len(w)+1 for w in out)` ⇒ 构造 260K 词元是
  O(n²)：跑了 7 分钟一个请求都没发出（`/v1/stats` 显示 `prefilling=0`，脚本却还活着）。改累加器。
  **教训**：任何客户端造长 prompt 的脚本，都要用 `/v1/stats` 的 `running/prefilling/decoding/waiting`
  四个数判别"卡在本地还是卡在引擎"，不要只看进程存在。
- 门禁队列里 `needledeep2.py` / `reburst_div.py` 各失败一次：前者 `LB_API_KEY` 在脚本末尾才导出
  （HTTP 401），后者需要 `win C tag` 三个位置参数。两处已在 `finalq.sh` 修正重跑。
- **`pgrep -f "bin-tick1212 serve"` 会匹配到包装脚本自己**（这些脚本把该字符串写进 heredoc，命令行里
  就带着它），于是 `head -1` 取到的是一个没有 `LB_API_KEY` 的 bash 包装 pid，取到的 key 为空，
  整个 ctl 臂 0 请求秒退（`wall_s 0.0 / requests_ok 0`，而 `/v1/stats` 显示 `running=0`）。
  修法：**pidfile `logs/lane-6.pid` 优先、`pgrep -x bin-tick1212` 兜底**，且任何长臂之前先跑一次
  两词的探针请求，key 失效就在 1 秒内失败，而不是烧掉一个 boot。

**(7) 一个必须记下的口径边界**：本臂 `running` 段（流 1/2/3 与冷 prefill 同窗）与独占段（流 4）之差
是**引擎步分配**的效应，不是"批得慢"。`src/engine/lm.rs:11006`（`ride`）与 `src/engine/lm.rs:11007`
（`budget`）给出机制：一步之内
`budget = max_batch - decoding*n_tok`、`ride = micro - decoding*n_tok`，即 `--max-batch-tokens 8192`
下解码行只占 5 行、其余 8186 行是 prompt ⇒ 解码流的相邻词元之间被整段 prefill 挤开。
保护解码的现成闸是 `--itl-target`（`src/engine/lm/slo.rs:91` 自述"prompt tokens per step sized for
the targets"），但 `slo.rs:74` 要求 `--pipeline-groups 1`，与生产形 `groups 6` 互斥——这条互斥就是
二开清单里"slo.rs 解禁"那一票的具体形状。

### 60.10h 一笔必须记下的安全账：生产 API key 曾以明文进入公开分支

**事实（2026-12-13 核查）**

- 远端 `origin` = `github.com:ccckblaze/Legion`，GitHub API 返回 `private: false`、`fork: true`
  （上游 `eelgaev/Legion`）⇒ **公开仓库**。
- 我们的 AC922 工具链把**在用的生产 key 字面值**写进了 **20 个 tracked 文件 / 20 行**
  （形态：`export LB_API_KEY=…`、`export LEGION_API_KEY=…`、`KEY=…`、`"${LB_API_KEY:-…}"`），
  最早一笔在 `4c7380e9`（2026-12-01）⇒ 公开暴露约 **12 天**。另有 22 个文件带测试 lane 的
  `sk-lm-dev-*`（非生产凭据）。
- 缓解面：引擎监听 `0.0.0.0:8090`，可达性受 VPN/内网约束，公网直接打不进来；但凭据本身已公开，
  且**任何向上游发 PR 的动作都会把它递到别人眼里**。

**已做（工作树层面）**

1. 新增 `tools/ac922/lbkey.sh`：key 只从**未入库**的 `lane.env` 运行时读取，`--check` 扫描 tracked
   文件是否残留字面量。
2. 42 个文件的字面量全部换成运行时读取（`"${VAR:-$(grep -oE … lane.env | head -1)}"`），
   `eval/lend-ladder.sh`、`eval/stagehold.py` 改为必须从环境传入；`bash -n` / `ast.parse` 全过，
   `lbkey.sh --check` = `LBKEY-CHECK-OK`。
3. `eval/gate.sh` 增加 `SECRET` 一项，boot 门禁顺带验证树里没有凭据（与 provenance / tier / 确定性同框）。

**未做（需要人来定，二选一或都做）**

- **轮换 key**：历史提交里的那份仍然有效且公开，唯一根治是让服务端换新 key 并更新 `lane.env` 与所有
  客户端配置。改写历史不能替代轮换（fork 的 commit 可能已被镜像）。
- **或把 fork 转私有 / 历史重写**：`filter-repo` 重写 `loop-mtp` 后强推可行，但会让已 clone 的
  `/data/work/legion-src*` 等副本需要重新对齐，故未擅自执行。

**纪律**：新脚本一律 `. tools/ac922/lbkey.sh; export LB_API_KEY="$(lbkey)"`，不在仓库里出现
`sk-lm-` 后跟正文字符的写法（文档中的省略写法 `sk-lm-…` 不受 `--check` 影响）。

### 60.10i 深门同机对照（**"等价交换"结论已由 60.10l 撤回**）：本节留下的可用资产是漂移界

ctl 臂 = 与 B3 只差一个 `--spec-depth-stop`（0 → 32768），计数门 `--spec-max-batch 16 --spec-max-rows 63`
保持一致，boot `legion-6-20261213-002418.log`。

**(1) 浅窗空对照给出本对 boot 的漂移界**：同一批应当逐字等价的档，
C1 = 78.4 / 70.8（均值 74.6）对 B3 的 72.8 / 73.0（72.9）⇒ **+2.3%**；
C2 = 87.5 / 93.4（90.5）对 B3 的 105.4/108.4 ⇒ **−14%**。两形在 4096–5632 词元处行为完全相同
（`depth_gated` 需要 `n_past > 32768`），所以这 2.3% / 14% **全是 boot 间噪声**：单流档紧（±3%），
一旦进批（C≥2）噪声到 10% 量级。⇒ **任何小于 10% 的 C2 级差异不能用单 boot 判生死**（与 §50 的
8-9% 并发方差一致）。

**(2) 深段初步读数（曾据此判"持平"，已在 60.10l 撤回）**

| boot / 形 | 段 | `cached_tokens` | `verify` | step_ms p50 | tg | 词元/步 |
|---|---|---|---|---|---|---|
| B3（门开，boot 233348） | 冷 C1 ×2 | 0 | **true** | 40.67 / 31.71 | 41.5 / 39.8 | **1.69** |
| ctl（门关，boot 002418） | 冷 C1 pass1 | 4 224 | — | — | 34.9 | — |
| ctl（门关，boot 002418） | 同文本复活 pass2 | **255 808** | **false**（n=32） | **24.04** | **40.3** | **0.97 ≈ 1** |

当时把 41.5（冷）与 40.3（复活）当成一对，得出"步长 ×1.70、出词 ×1.69 ⇒ 精确相抵"。**这个配对不成立**：
B3 的 41.5/39.8 是**冷灌形**，ctl 的 40.3 是**盘层复活形**，两者内存状态不同（同 boot 内冷→复活差
≈15%，见上表 ctl 自己的两遍）。拿不同内存状态互除，正好把门效应抹平掉了。

**(3) 本节真正站得住的产出 = 漂移界（(1)）**。深段的配对结论以 **60.10l** 为准，那里把内存状态
固定成"同文本复活形"之后，深门在 260K 单流上是 **+39%**，不是"平的"。

**(4) 对生产的含义（口径改，结论不变）**：`depth_gated` 是**逐序列**判的（`n_past > depth_stop`，
同一窗里的短序列照旧草稿，见 `src/spec/adaptive.rs:37-42`），所以门限只影响深行自己。保留
`--spec-depth-stop 0`（深行照旧草稿）的正当理由是 60.10l 的 +39%，而不是本节当初误算的"反正相抵"。
内容带保留意见继续适用：本量尺是 prose（上游代码带 87% 接受率、prose 52%），代码为主的深窗流量
红利更大。

### 60.10j 深窗并发是**乘算**的：复活形 C4 = 88 tok/s 聚合、重叠系数 3.62

同一 boot（`legion-6-20261213-003041.log`，B3 形），同一批 260076 文本（`b3deep-c4-1` 族），
gen 2048，两遍：

| 遍 | wall | 请求 | cold | **agg（Σ 每流 tg）** | **out_tok_s（Σ 产出 ÷ 墙钟）** | 每流 p50 | **overlap_frac** |
|---|---|---|---|---|---|---|---|
| k1 | 106.9 s | 4/4 | 0 | 84.6 | 76.62 | 21.0 | **3.623** |
| k2 | 99.2 s | 4/4 | 0 | **91.3** | **82.59** | 23.0 | **3.621** |

**四条深流真的在同一个引擎里并行解码**：`overlap_frac = Σ 解码秒 ÷ 墙钟 = 3.62`（4 条流满额是 4.0，
差值是 hydrate 与收尾的边角）。这与 60.10g 的冷形（0.099）是**两种完全不同的工况**，之前把它们混在
一个"深 C4"标签下比较，就是"看起来没批"这个误判的来源。

**(1) 增益的算术（分母已由 60.10l 修正）**：本表用的 40.3 是 **ctl boot 门关**时的单流速率，
同门（B3）的单流复活值是 56.0。所以"2.18×"是拿错分母的产物：**正确的深窗并发倍率 ≈ 88/56 = 1.57×**，
低于同 boot 浅窗的 1.98×（C1 72.9 → C4 144.5）。本节站得住的部分是"**深窗确实并行**"
（`overlap_frac` 3.62/4.0，与冷形 60.10g 的 0.099 判若两机）；站不住的是"缩放不比浅窗差"——
每加一条流净增 ≈ 15.9 tok/s 的同时把每条从 56 压到 21–23（**−60 %**），**每行边际成本才是深窗的钱**。

**(2) 窗形证据（`piped round timing`，16:31–16:36 UTC）**：`seqs=1 rows=1/2/3` = 389/675/137。
即 6 组流水下每轮推进一个组，草案深度自适应到 k=0-2（`rows_depth_cap = 63/batch − 1` 在 batch≤12
不 binding，所以是 `adaptive_k` 按接受率选的）。`decode step timing` 整步只出现 8 次 rows=1 —— 深窗
并发期基本全程走流水，不是整步串行。

**(3) 与解剖文档 §41.4 的关系（这条把话说清）**：那一节说"高并发聚合上不去是重叠问题"，本节的复活
形给它补上了边界条件——**重叠在"就绪深流"上是够的（0.905 满额），不够的是"冷风暴"里的准入**
（60.10g：62/62 秒堵在 `stop_prefill_slots`，`block_budget=0`）。所以 `d` 的修法分两条，不能混：
冷风暴要动的是 **prefill 与 decode 的步分配/准入次序**，就绪并发要动的是**每行边际成本**。

**(4) 口径修正的连锁影响**：本节之前所有"深 C4 聚合"读数，凡是 gen 只有几百、且冷灌的，
都应视为 **Σ 每流速率**而不是并发证据。补测计划：`chain4.sh` 用同一批已驻盘层的文本把
C2/C3 两点补齐（改 C 不改文本 ⇒ 零冷算），得到深窗完整曲线，再判 `--resident-window-budget`
该定在 6 行还是更低。

### 60.10k 冷风暴的墙钟是**词元守恒**的：配置项动不了它，只有"少算词元"能动

把 60.10g 的冷 C4 与单流冷档放在一起：

| 量 | 单条冷 256K | 四条冷 256K（`--prefill-slots 2`） |
|---|---|---|
| 每条 prefill 词元 | 256 087 | ≈256 000 |
| 该条 prefill 速率 | 1 062–1 065 tok/s | 970 → 496 → 513 → 532 tok/s（按 admit 先后） |
| **总 prefill 吞吐** | 1 062 | ÷墙钟：1 024 000 ÷ 1 040 s = **985 tok/s**。`aggbench` 的 `pp_tok_s 582` 不是这个数——它分母取"各条 `prefill_seconds` 之和"，两条并行时必然虚低，别当聚合速率引用 |
| 纯串行求和 | — | 4 × 253.8 s = 1 015 s（含每条 12 s 解码） |

**总吞吐 ≈ 单流吞吐（985 vs 1062，−7 %），而墙钟 ≈ 串行求和（1 040 vs 1 015 s）**。机制清楚：
6 卡上一条深 prompt 的 micro-chunk 已经占满整条 `--pipeline-groups 6` 流水，第 2 个 prefill 槽
只是把同一条流水的词切成两段交替喂，**没有第二份算力**。

**直接推论（否决一批配置票）**：`--prefill-slots`、`--resident-window-starve`、错峰/让路这一族
改变的是**哪一条先出 prefill**（尾流的 ttft、每流的 tg 分布），**不改变冷风暴总墙钟**，因此不能作为
"提速票"立项；只有能减少待算词元的机制才动这个数——即 §层3 的 **⑥同刻去重**（公共前缀按块链命中）
与 **SpecPrefill**（只 prefill 被选中的片段）。上一轮"风暴整形"的预期（冷 storm wall −20~40 %）
应据此下调到"分布整形、总墙钟近似不变"。

**唯一的例外**是 `--long-dataflow-async`：它的口径是**同一次 prefill 内部**流水与搬运重叠，
属于把 1 062 tok/s 往上推（分母变小），与槽位数无关——这条仍是活票，判据是单条冷 256K 的
`prefill_seconds`（现基线 **241.1 / 240.4 s** 两遍；`seconds` 253.42 / 253.22 里还含 12.3 s 解码，
两个字段别混用）。

### 60.10l 深门配对（同文本、同内存状态）：260K 单流复活形 = **+39 %**，60.10i 的"等价交换"作废

`chain3.sh` 把缺口补上了：在 B3 boot（`legion-6-20261213-003041.log`，`--spec-depth-stop 0`）上
复活 **ctl boot 用过的同一批文本**（标签 `ctl65k-c1-1-kN` ⇒ `ARM` 相同 ⇒ 逐字同文），两侧都是
**盘层复活形**（`cached_tokens ≈ 255 808`，`cold=0`），唯一变量是深门。

| boot / 门 | tg（两遍） | tg 均值 | `verify` | `decode step` rows=1 的 step_ms p50 | 词元/步（= tg·step_ms/1000） |
|---|---|---|---|---|---|
| B3 · 门开（`depth-stop 0`） | 54.6 / 57.4 | **56.0** | **true**（n=23，无一例 false） | **36.81 ms** | **2.01** |
| ctl · 门关（`depth-stop 32768`） | 40.3 | 40.3 | **false**（n=32） | **24.04 ms** | **0.97** |

**效应量 +39 %**（56.0/40.3），而 (60.10i) 的浅窗空对照把这对 boot 的单流漂移界定在 **±2.3 %**，
§50 的并发方差界是 8-9 %——单流档远超噪声，结论成立。

**(1) 算术拆解（把"为什么赚"讲清楚）**：草案把步长拉长 ×1.53（24.04 → 36.81 ms），但把每步产出从
0.97 抬到 2.01 词元（×2.07）。于是
`ms/token` = 24.04/0.97 = **24.8** → 36.81/2.01 = **18.3**，比值 **1.35**；实测 tg 比值 1.39，
两者在 (1) 的噪声界内吻合。⇒ **深窗草案赚的是"接受率 × 步长"的净差**，不是免费午餐：接受率若掉到
1.5 词元/步以下（prose 上 `adaptive_k` 会自己退到 k=0-2，见 60.10j(2)），这笔账就会翻负。

**(2) 另一个工况的方向一致性**：冷形配对（60.10i 表）= 41.5/39.8 对 34.9 ⇒ **+16~19 %**；
同 boot 内 冷 → 复活 ≈ **+15 %**（agent 追问比首触快）。两个符号相同的独立读数支持主结论。

**(3) 对 60.10j 的连锁修正（重要）**：那一节用 40.3 当"单流满速"分母算出 C4 = 2.18×。40.3 是
**门关**的速率，现网形（门开）单流是 56.0 ⇒ 修正后 **C4/ C1 ≈ 88/56 = 1.57×**，仍显著大于 1
（深窗确实批得起来），但**低于同 boot 浅窗的 1.98×**——"深窗缩放不比浅窗差"这句说过头了，
每行边际成本仍是深窗的钱所在（§60.4 的 `lend`/`micro_for` 族）。完整曲线见 60.10m。

**(4) 定档**：`--spec-depth-stop 0` 保留，且这次是**正向证据**（深行 +39 %）而非"反正相抵"。

### 60.10m 深窗并发曲线定档 C3，并把"聚合上不去"从"每行变贵"改判为"每轮只推一条序列"

`chain4.sh` + `chain5.sh` 在同一 boot（`legion-6-20261213-003041.log`，B3 形 = `--pipeline-groups 6
--pipeline-min-group 1 --spec mtp --spec-depth-stop 0`）、同一文本族（标签 `b3deep-c4-1-kN` ⇒ 同
`ARM` ⇒ 逐字同文）、全部**盘层复活形**（`cached≈255 898`，`cold=0`，`win=260076`，`gen=2048`）上把
C1-C4 取满。C1 补齐了 60.10l(3) 欠的分母（那一节拿 `ctl65k` 的 40.3 当单流满速，属跨文本族）。

| C | 遍 | wall_s | `agg_tok_s`（Σ 每流速率） | **`out_tok_s`（= C·gen/wall）** | `overlap_frac` | 每流 p50 |
|---|---|---|---|---|---|---|
| 1 | k1 / k2 | 45.0 / 45.5 | 50.5 / 50.0 | **45.5 / 45.1** | 0.90 | 50.5 / 50.0 |
| 2 | k1 / k2 | 69.3 / 62.6 | 67.0 / 74.9 | **59.1 / 65.5** | 1.77 | 35.0 / 39.4 |
| 3 | k1 / k2 | 79.9 / 79.4 | 88.0 / 87.7 | **76.9 / 77.4** | 2.63 | 28.6 / 27.8 |
| 4 | k1 / k2 / k3 | 106.9 / 99.2 / 100.0 | 84.6 / 91.3 / 90.1 | **76.6 / 82.6 / 81.9** | 3.62 | 21.0 / 23.0 / 22.6 |

**(1) 该读哪个数**：`agg_tok_s` 是每流速率之和，**C3 起就假饱和**（88.0/87.7，加到 C4 只剩 90.1）；
真正的产出 `out_tok_s` 在 C3 = **77.1**、C4 = **80.4**（三遍均值），即 **C4 比 C3 只 +3 %**。
倍率（对同族 C1 = 45.3）：C2 **1.31×**、C3 **1.70×**、C4 **1.78×**。⇒ **深窗并发的甜点位 = C3**；
`--resident-window-budget 1581056`（= 6.08 条深行）买到的第 4 条深行，只值 +3 % 产出，却把
`queue_ms` 的排队面摊给所有流（60.10k 的冷风暴账）。

**(2) 60.10l(3) 的 1.57× 修正**：那一节用门关态 40.3 当分母算出 C4/ C1 = 1.57×。同族门开 C1 是
45.3 ⇒ 正确倍率 **80.4/45.3 = 1.78×**。深窗确实是乘算的（1.78 ≫ 1），但**远逊于 4 路的线性**，
且低于同 boot 浅窗的 1.98×（60.10j）。"深窗缩放不比浅窗差"这句仍然作废，理由见 (4)。

**(3) 轮账本（`tools/ac922/rowcost.py`，只读解析 `piped round timing`）**：该行带全局计数器
`round=`，故真实轮数 = 计数器差，与采样率（`LEGION_DEBUG_STEP_TIMING=1` ⇒ 1/8）无关：

| 窗口 | 轮周期 ms | `round_ms` p50 | **DUTY**（轮占空） | rows=1 | rows=2 | rows=3 | 每行 ms（对 rows=1） |
|---|---|---|---|---|---|---|---|
| C2 | 32.80 | 13.99 | 43 % | 14.10 | 13.85 | 15.61 | 1.00 / **0.49** / 0.37 |
| C3 | 24.68 | 11.43 | 46 % | 10.70 | 11.53 | 15.56 | 1.00 / 0.54 / 0.48 |
| C4a | 22.76 | 15.69 | 69 % | 15.08 | 15.73 | 16.74 | 1.00 / 0.52 / 0.37 |

**(4) 三条硬结论（都推翻了我此前的猜测）**

1. **每一轮永远只装一条序列**：全 boot 2890 条采样行的 `seqs=` **无一例外是 1**，
   `rows = seqs × n_tok`（`src/engine/lm/pipe.rs:435`），故 rows=2/3 是**同一条序列的 MTP verify 窗**
   （1 + 草稿深），不是两条会话同窗。此前"深窗把 2 行装进同一轮"的说法（60.10j 尾）是**误读字段**。
2. **每行几乎免费，因此"每行变贵"不是病根**：同序列再加一行只多 1.2-1.9 ms（×0.37-0.54/行），
   `exp_host_gb` 0.0055-0.069 GB 量级 —— §54 的"多行打分边际 ×1.5"教训在**本路径不成立**。
3. **聚合的恒等式是 `tokens_per_step / round_period`**：一条轮只推进一条序列 ⇒ 组数（并发流数）
   **不进乘积**，只通过 (a) 把 `round_period` 从 32.8 压到 22.8 ms（占空从 43 % 抬到 69 %）和
   (b) `in_flight` 抬升来起作用。而 `in_flight` 恒 ≤ **组数 − 1**（C3 实测峰值 2、C4 峰值 3），
   且 C1 完全不进管道路径（`groups_of(1,6,1)=1<2` ⇒ 整步）——所以**加并发只是在填轮间隙，
   不是在加吞吐**，这就是 C3 之后 +3 % 的原因。

**(5) 因此把手换了方向**：要抬聚合只剩两条 —— **把每步产出 `tokens_per_step` 抬高**（草稿更深，
每行只 +1.2 ms），或**把 `round_period` 的 8-19 ms 间隙压掉**。§60.4 的 `lend`/轮转窗族仍是
深窗病的正解，但它治的是"单流速率"，不是"聚合乘算"；聚合乘算的近路是草稿深度。见 60.10n。

**(6) 口径纪律（本节新增）**：`agg_tok_s` 只可用于同 C 内的两遍对照，**不可跨 C 比**（它把
"每流慢"和"流少"混成一个数）。跨 C 一律读 `out_tok_s` 与 `overlap_frac`。

### 60.10n 判别臂 B（`--pipeline-min-group 2`）：每轮**真的**装进两条序列，但聚合更差 —— 跨序列的行不共享权重读

`chain6.sh mg2` 在同 boot（`legion-6-20261213-010028.log`，:8097 回环，其余旗标与 B3 逐字相同）上重放
同一文本族（标签 `b3deep-c4-1-kN` ⇒ `ARM` 相同 ⇒ 逐字同文，盐键在 ARM 上，`-kN` 只是复现遍）。
`groups_of(4, 6, 2) = 2` ⇒ 2 组 × 2 序列，轮账本第一次出现 **`seqs=2 rows=4`**：

| C | 臂 B `out_tok_s`（两遍） | 均值 | B3 基线 | 差 |
|---|---|---|---|---|
| 2 | 58.88 / 60.30 | 59.6 | 62.3 | **−4.3 %** |
| 3 | 70.53 / 71.06 | 70.8 | 77.1 | **−8.2 %** |
| 4 | 73.28 / 70.98 | 72.1 | 80.4 | **−10.3 %** |

**(1) 跨序列行 vs 同序列行的单价（本轮最值钱的一个数）**：臂 B 的 C4 轮里
`rows=2`（2 序列 × 1 行，`verify=false`）= **22.13 ms**，`rows=4`（2 序列 × 2 行）= **23.95 ms**；
而 B3 基线里同一序列的 `rows=1` = 15.08、`rows=2` = 15.73、`rows=3` = 16.74 ms。把三者对齐到
"每序列 2 行"这一形状：

| 轮的组成 | `round_ms` p50 | 每步产出 | 每词元成本 |
|---|---|---|---|
| 1 序列 × 2 行（基线） | 13.9-15.7 ms | ~2.0 词元 | **7.0-7.9 ms/词元** |
| 2 序列 × 2 行（臂 B） | 23.95 ms | ~3.1 词元 | **7.7 ms/词元** |

⇒ **第二条序列要 +8.2~10.1 ms，只换来 +1.1 词元**；同序列再加一行只 +1.0-1.2 ms。
机制在 (60.10m)(4) 已经钉死：行与行共享的是**同一条序列的权重读与 KV**；两条序列的专家集不同，
`exp_host_gb` 各付各的（臂 B rows=4 = 0.0848 GB/轮 vs 基线 rows=2 = 0.0055-0.069）。
**"把更多会话塞进同一轮"在 host-tier 流式专家的机器上不是免费午餐**——这与 4/6 卡时代
"每卡层数少 ⇒ 多行便宜"的直觉相反，也在 §54 的 Volta 教训之外多了一层：不共享的不是打分，是**权重字节**。

**(2) 轮间隙没被买到**：2 组 ⇒ `in_flight` 恒 = 1（`groups_of` 只给 2 组，轮交替出组），
DUTY 从基线 C4 的 69 % 掉到 **57 %**，`round_period` 22.76 → **42.10 ms**。组数是 `in_flight` 的上限来源，
所以"少组多列"恰好把 (60.10m)(4) 里唯一有效的机制（填轮间隙）也丢了。**min-group 维持 1**。

**(3) 由此把手换向**：聚合 = `tokens_per_step / round_period`，而 `round_period` 已被 `--pipeline-min-group 1`
的 4-6 组压到 ~23 ms（离 `round_ms` 15 ms 只剩 8 ms 间隙）；剩下的乘法空间只在 **每步产出**。见 60.10o。

### 60.10o 判别臂 C（`--spec-k 3 --spec-p-min 0.2`）：深窗 C4 聚合 **+16.5 %**，成因是"整轮不草稿"从 32 % 降到 2 %

`chain6.sh k3p02`（boot `legion-6-20261213-011409.log`，:8097，其余同 B3）。对照取同形状的
:8097 基线 boot（`legion-6-20261213-013602.log`，`base-arm.log`，两遍 82.36 / 82.50，复现界 **0.2 %**）：

| 档 | 臂 C（两遍） | 均值 | 基线 | 差 |
|---|---|---|---|---|
| 中窗 65K C4 | 85.0（k1 遍为冷形，不入账） | — | 109.1 / 75.5（**双稳，见 60.10p**） | 不可判 |
| 深窗 260K C2 | 59.12 / 59.37 | 59.2 | 62.3（B3） | −4.9 % |
| 深窗 260K C3 | 85.35 / 73.73 | 79.5 | 77.1（B3） | +3.1 % |
| **深窗 260K C4** | **102.05 / 90.01** | **96.0** | **82.4** | **+16.5 %** |

**(1) 机制不是"草稿更深"，是"草稿根本没启动"**：轮账本的 rows 分布（rows = 1 + 草稿深）——

| boot / 遍 | rows=1（不草稿） | rows=2 | rows≥3 | `round_period` | DUTY |
|---|---|---|---|---|---|
| B3 基线 C4a | **389/1201 = 32 %** | 56 % | 11 % | 22.76 ms | 69 % |
| 臂 C C4-k1 | 8/477 = **2 %** | 69 % | 28 % | **18.84 ms** | 71 % |
| 臂 C C4-k2 | 11/530 = 2 % | 97 % | 1 % | 18.89 ms | 79 % |

`--spec-p-min` 的语义是"MTP 头给出低于此概率的第一个草案即截断该序列的链"，且**没有 `--spec-fixed` 时它是上界**
（`src/cli/serve.rs:1918`）：默认 **0.5** 在深窗里把链**在第一稿就掐掉**，于是 32 % 的轮以 `verify=false`
过去（每轮只出 1 词元）。放宽到 0.2（并允许链到 3）之后，这类轮几乎消失。
k2 遍几乎没有 rows≥3（1 %）却仍比基线同遍 +9 % ——**增益主要来自"别再空转"，不是主要来自"链更长"**。

**(2) 代价可计**：臂 C 的 `round_ms` p50 14.97-13.46 ms vs 基线 15.69，`submit_ms` 6.2-7.4 vs 5.8-6.2
——深链多出的行每轮只多 ~1 ms，与 (60.10m)(4)/60.10n(1) 的行单价一致。

**(3) 质量账（未结）**：验证是精确的（接受的词元逐字由目标模型验证），但 (i) `verify_rows` 的形状改变会
让近平手词元翻转（`src/spec/adaptive.rs` 的 #327 警示：自适应深度下 greedy **不宣称逐字不变**），
(ii) `--spec-p-min` 从 0.5 到 0.2 是我们第一次动这个默认值。**采纳前必须过三门**（det×3 / acc 六件 /
divprobe），并挂 `DEEPDRAFT=1` 的深窗断言（`eval/gate.sh`）。中窗档在 60.10p 的双稳修好之前不得背书。

**(4) 现网定档建议（待 60.10p + bump 后复核）**：深窗聚合的第一把手续在 `--spec-p-min` 这一族，
性价比高于此前所有排队项；若中窗受损，正确形态是**按窗带切 `p-min`/深度**（二开，非全局一个值）。

### 60.10p 中窗聚合的 45 % 复现摆幅**不是噪声**，是"复活挤进解码轮"的驻留相变（§430 量尺抖动的正身）

同 boot、同形状、同文本，只换遍序（`legion-6-20261213-013602.log`，:8097，生产旗标）：

| 遍 | wall_s | `out_tok_s` | 每流 p50 | `overlap_frac` |
|---|---|---|---|---|
| mid65k-c4 k1 | 37.5 | **109.1** | 35.9 | 3.20 |
| mid65k-c4 k2 | 54.2 | **75.5** | 24.0 | 3.17 |

**−31 %，而 `overlap_frac` 几乎没动**——所以不是"批不起来"，是每轮变贵。轮账本给出两条独立证据：

| 窗口 | `round_period` | `round_ms` p50 | DUTY | **`kv_host_gb`/轮** | roofline |
|---|---|---|---|---|---|
| k1（快遍） | 14.35 ms | 9.06 | 63 % | **0.0000** | 67-85 % |
| k2（慢遍） | 18.69 ms | 14.82（×1.64） | 79 % | **0.021-0.038** | 41-46 % |

**(1) 代码级成因（日志逐条对上，17:37-17:39）**

- `step plan cut="room" prompt_len=64256 n_past=57344 len=983 room=983 take=983` ——
  **KV 池没有位置了**：`--kv-cache-tokens 294912`，四条 65536 流 = 262 144，但上一遍停放的会话仍占着
  池子，于是这一遍的复活链被 `room` 截断，只能在解码带里以 983 词元一口地补 prefill。
- `step timing step=5 groups=2 chunk_tokens=[20, 5929] decode_rows=6 verify=true`
  **`step_ms=4657.97` `model_gb=458.69`（98.5 GB/s）** —— 一个把 5929 个补 prefill 词元和 6 个解码行
  混在同一步的 **4.66 s 巨型步**，把全部四条流的解码一起按停。这正是"缩 chunk 会撞每步 stage 全部
  路由专家"的反面教材（此处 77 MB/词元，与深窗冷 prefill 的 144.6 MB/词元同族）。
- `conv tier: hydrate upload blocks=256 mb=256 upload_ms=64 pending=true` ×20+ —— 复活的 256 块
  （= `--conv-disk-hydrate-budget` 默认 256）以 ~4 GB/s 上传，与解码轮**并发抢 C2C**：慢遍每轮的
  `kv_host_gb>0` 就是这些字节落在轮账本里的样子。

**(2) 判语**：**任何中窗档的单遍读数都不可采信**（复现摆幅可达 45 %），要么取 ≥3 遍中位，要么
先按 (3) 把相变消掉再测。此前把 §430 的"boot 内摆幅"归给盘层刷盘抢带宽，方向对但机制小了一档：
真身是**复活/补 prefill 挤进解码带**。

**(3) 把手（都是配置级，逐条待验）**

- **`--conv-blob-mirror-mib`（默认 **0**，`src/cli/serve.rs:1790`）**：把本 boot 已验证过的块 blob
  镜像在 RAM，"the next revive of the same window skips the disk read and the hash for one memcpy"；
  一条 262K 满窗 ≈ 200 MiB。**这正是 agent 追问路径**（同窗反复复活），而 `--conv-state-cache-mib 2048`
  已经在用同一池子。RAM 现量 `host_available_mib≈308 532` ⇒ 给 4-8 GiB 不痛。判据：中窗复现遍的
  `out_tok_s` 摆幅从 45 % 收到 ≤10 %，且 `kv_host_gb` 回到 0。
- **KV 池余量**：`--kv-cache-tokens 294912` 对"4 × 65536 + 停放会话"只剩 1.1× 余量；每卡
  `free_mib≈2410`（memory plan），抬池子直接消 `cut="room"`。代价是每 512 MiB ≈ 107 K 词元 KV，
  会挤压 `expert_cache_mib`（现 8524 MiB/卡）——**必须与深窗档同测**，否则中窗赚、深窗赔。
- `--prefix-cache-states 24` vs `4 × 8`（65K 窗按 `--prefix-cache-interval 8192` 需 8 份快照 = 32）
  ——算术上偏紧，但快照每份 113 MiB、存/取一次约 1 ms（`--prefix-states-vram` 的帮助文本），
  量级不足以解释 +5.8 ms/轮，**列为次项**，只在前两条落地后单变量复测。

**(4) 对既有结论的影响**：60.10o 的中窗档因此**判为不可判**（臂 C 只有一遍可用值）；深窗档不受影响
（深窗遍的 `overlap_frac` 3.6 且 `out_tok_s` 复现界 0.2-7.7 %）。生产侧的含义更直接：**真实 agent 流量的
每一轮追问都是一次复活**，所以这条相变就是"生产有时很慢"的一个候选主因，优先级高于此前排队的
每一张 tg 票。

### 60.10q 上游跟进（`c8b7865` = 上游 `33da1d06` + `da418edb`）：对**本机形状中性**，别为它烧测量臂

只落后 2 个提交，合并无冲突（`git merge-tree` 预演 0 处 `<<<<<<<`）。但 #1361 这条线（`--meta-co-init`
把"同一序列的各草稿深度 verify 图"钉在一起，使深度切换不再重初始化整步图，作者实测 4 行步
25-60 ms → ~22 ms）**在我们的 lane 上不适用**，判据是代码而非猜测：

- `src/model/core/exec.rs:2580` —— `meta_co_init() = co_init::on() && self.last().backend.is_meta()`；
  帮助文本亦限定 "--tp over a meta device"（`src/cli/serve/switches.rs:1385`）。
- `src/model/core/exec/pipe.rs:192` —— `PipeVeto::MetaStage`：**任一阶段是 meta 后端就否决管道路径**。
  本 boot 的轮账本有 2890 条 `piped round timing` ⇒ 我们**没有** meta 阶段 ⇒ `meta_co_init()` 恒 false。

**(1) 因此 60.10o 的 +16.5 % 与"图重初始化便宜了"无关**：深度策略在我们这里之所以长期停在
`rows=2`，是因为 `--spec-p-min 0.5` 在第一稿就把链剪掉（32 % 的轮 `verify=false`），不是切换成本。
这也解释了为什么 #394 的"按稳态步定价"没改变我们的行为：那条定价支路本身以 `meta_co_init()` 为条件
（`src/engine/lm.rs:6995`）。

**(2) 采纳理由只剩纪律**：跟进 = 零成本保持与作者同轨（`da418edb` 是 README/ggml 读 GGUF 件）。
`bin-coinit` 编译完成后**先过冒烟与三门**，再定是否替换生产二进制；**不安排**任何"开 `--meta-co-init`
看 tg"的臂。

**(3) 同一次读 `serve --help` 顺手记下的两条候选（未验，属 TP/GLM 线的邻居）**

- `--glm-parallel-pair` / `--glm-parallel-split`（4×V100，Maya-S）：把**未驻留**专家（"read from host
  memory, about 12 times as slow"）按 NVLink 对（0,1 / 2,3）做负载均衡或按行劈开各自读半份，
  实测 C=1 60.5→63、C=4 63.2→69.1。这正是我们"单卡 Load 爬升、其余卡围观"的形状，**但它按
  IQ2_XXS/IQ2_S/IQ3_XXS 内核类型取路**，我们的 NVFP4/UD 权重是否被这些 kernel 接受未查；且帮助文本
  自述近平手处 greedy 可变。列为 4 卡 lane 的候选二开参照，不列现网票。
- `--tp-mtp-peer-rows` 一族：全部要求 `--tp-rank`，与我们无关。

### 60.10r 中窗相变的两张票同时作废：前缀快照容量与 blob 镜像都不是成因（2026-12-13 01:36-02:45，6 卡，:8097 回环，生产 8090 停机 = 无流量污染）

**数据（`out_tok_s`。同一条 `tools/ac922/chain6.sh` 形状：中窗 65K C4 三遍 → 深窗热身 → 深窗 260K C2/C3/C4 两遍）**

| boot / 臂 | mid k1 | mid k2 | mid k3 | deep C2 | deep C3 | deep C4 |
|---|---|---|---|---|---|---|
| base（01:36，`bin-tick1212`，生产形状逐字） | 109.1 | 75.5 | — | — | — | 82.36 / 82.50 |
| +bump（01:58，`bin-coinit` = 上游 c8b7865） | 108.95 | 71.21 | 73.81 | 74.06 | 72.06 | 82.65 |
| +`--prefix-cache-states 96`（02:11） | 104.0 | 73.46 | 73.34 | 71.11 / 56.03 | 72.59 / 81.2 | 81.23 / 86.5 |
| +`--conv-blob-mirror-mib 8192`（02:31） | 107.93 | 75.03 | 75.21 | 71.77 / 55.05 | 74.38 / 70.17 | 82.64 / 待补 |

`--prefix-cache-states` 那次在 `start:` 行留下 `superseded by its later twin`：last-wins 去重按预期取后者，生效值 96（不是 24）。

**(1) bump 结案**：深窗 C4 = 82.65（coinit）对 82.36 / 82.50（tick1212 两遍）= **+0.2-0.4 %**，与 §60.10q 的代码判据同向（`--meta-co-init` 需要一个 meta 阶段，`exec.rs:2580`；管道路径在 `pipe.rs:192` 见到 meta 阶段就否决，本 boot 有 2890 条 `piped round timing`）。**6 卡可直接换 `bin-coinit`，不必为它排队。**

**(2) 两张票都是负结果**：中窗的快/慢双稳在四张 boot 上完全同形——首遍 104-109、次遍起 71-75、摆幅 -30 %，与"前缀快照够不够存"（96 份 vs 算术需要的 32 份）和"复活要不要读盘 + 校验"（8 GiB 镜像足以装下全部测试窗）**都无关联**。§60.10p 排的两张票到此作废。

**(3) 机制重钉**：本 boot `grep -c cut="room"` = **0**，可 4676 ms 的混合步照样出现（`step=4 groups=2 chunk_tokens=[32, 6912] decode_rows=3 model_gb=540.29 @ 115.5 GB/s`，就在中窗首遍起点）。所以"复活链被 room 截断 → 在解码带里补 prefill"不是相变的必要条件。**判别量在轮账本里，是每轮的字节来源**：

- 快遍 k1：`kv_host_gb = 0.0000`，`roofline_pct` 74.9-80.6，`round_period` 23.29 ms，DUTY 60 %；
- 慢遍 k2/k3：`kv_host_gb = 0.0257-0.0369`，`roofline_pct` 44.7-48.2，`round_period` 18.07-18.39 ms，DUTY 79 %。

慢遍的轮次更密（period 短 22 %）反而更慢，因为它每轮的 KV 字节走 C2C 而不是 VRAM。⇒ **相变 = 设备 KV 驻留 vs 主机层流读**；"步长变大/轮次变稀"是它的下游症状。这也解释了盘层镜像为何不痛不痒：字节本来就在 host tier 里，卡住的是它们进不了 VRAM。

**(4) 可观测性缺口（顺手记，属二开最便宜的一块砖）**：`--conv-blob-mirror-mib` 的三个计数 `blob_cache_hit/miss/bytes` 只在 `src/engine/lm/conv_tier.rs:3446,3472` 的单测里被断言，**既无日志行也无 metric**。该档在生产上因此不可判定——只能靠结果反推，永远看不到命中率。补一条与 `conv tier: live {} blocks {} states {}`（`lm.rs:7168`）同级的统计行即可。

**(5) 判生死的下一臂**：`LEGION_KV_VRAM=393216`（设备 KV 池 294912 → +33 %，使 4×65536 = 262144 与停放副本同时装得下）。两条判据缺一不可：中窗慢遍 `out_tok_s` ≥ 95 **且** 同遍 `kv_host_gb` 回到 0；深窗 C4 中位跌幅 ≤ 3 %（现 `expert_cache_mib` 8542-8556/卡——池子挤专家缓存正是 §60.10p 警告的"中窗赚、深窗赔"）。

### 60.10s 第三张票也作废（`--kv-cache-tokens 393216`），并把中窗相变钉到草案深度控制律（2026-12-13 02:47-03:03，6 卡，`bin-coinit`，:8097）

**(1) 数据（`out_tok_s`）**

| boot / 臂 | mid k1 | mid k2 | mid k3 | deep C2 | deep C3 | deep C4 |
|---|---|---|---|---|---|---|
| `bin-coinit`（60.10r 第二行，对照） | 108.95 | 71.21 | 73.81 | 74.06 | 72.06 | 82.65 |
| +`--kv-cache-tokens 393216`（02:47） | 135.75 | 76.46 | 78.79 | 64.01 / 55.5 | 92.37 / 79.94 | 88.08 / 85.84 |

生效核对：`/proc/<pid>/cmdline` = `--kv-cache-tokens 393216`；memory plan `kv_vram_tokens=377728 kv_vram_mib=1590 expert_cache_mib=8258 free_mib=2404`（池 +35 %，专家缓存 −3.6 %）。**注意坑**：`LEGION_KV_VRAM` 从外层传不进去——`legion-lane.sh` 在第 10 行 source `lane.env`、第 36 行才读 `${LEGION_KV_VRAM:-262144}`，外层变量被覆盖（02:46 那次就是这样白起一张 boot）。改池子只能走 `LEGION_ARM` 的 flag twin。

**(2) 中窗双稳与容量无关（三票连负）**：前缀快照 96 份、blob 镜像 8 GiB、设备 KV +35 % 三张票都没把 -30 % 摆幅压住。深窗 C4 中位 86.96 对 82.65（+5.2 %），但 C2 反而从 74 掉到 64/55——**池子换来的不是稳定性**。

**(3) 判别量重钉**：本 boot 三遍中窗的轮账本里 `kv_host_gb` 恒为 0.0175（60.10r 的"驻留 vs 流读"读法在这里不成立，那只是当时那张 boot 的伴生现象）；真正随快慢遍变化的是**每轮 verify 行数直方图**（`rowcost.py`，同 boot 同文本同并发）：

- k1（135.75）：rows = 1:141 / 2:146 / 3:61 / 4:57 / 6:30；
- k2（76.46）：rows = 1:96 / 2:132 / 3:64；
- k3（78.79）：rows = 1:77 / 2:206 / 3:6。

**快遍唯一的不同是链跑到了 4-6 行，慢遍被压在 ≤3 行。**

**(4) 控制律（读码，已按调用点更正）**：MTP 这条路上深度由 **`DepthModel::choose`** 定（`src/engine/lm.rs:11581` 是唯一调用点；`adaptive::adaptive_k` 在这条路上没有被调用，只有 `rows_depth_cap` 参与上界，`lm.rs:11568`）。

- 上界：`k_max = min(--spec-k, MAX_GAIN_DEPTH)` 再过 `rows_depth_cap(draft_batch, k_max, --spec-max-rows)`。本机 `--spec-k` 默认 4、`--spec-max-rows 63` ⇒ batch=4 时 `63/4-1 = 14`，**不 binding**；慢遍的 rows≤3 不是行预算卡住的。
- 策略常数（`src/spec/depth.rs:70-90`）：`FIRST_DEPTH = 2`（未测量前的深度）、`PROBE_EVERY = 16`（每 16 次选择探一次**相邻**深度）、`HYSTERESIS = 1.02`（新深度要被预测快 2 % 才换档）、`EWMA = 0.2`（新样本权重）、`SPIKE = 1.25`（单样本最多计到均值的 1.25×）。
- `--spec-p-min`（默认 0.5）是**上界**：帮助文本 `serve.rs:1919-1921` 写明 "without `--spec-fixed` it is a ceiling: the depth policy lowers it to what a draft pass costs against the time per token"；运行时经 `confidence_floor(&gains, c, p_min)` 生效（`lm.rs:11583`）。**放宽草稿链 = 把 p_min 调低**，不是调高。
- 所以慢遍不是"没有探针"，而是三件事同时成立：探针只走**相邻**深度（从 1 爬到 4 需要连续四次各自过 2 % 换档门）；`EWMA = 0.2` 下首遍那个 4.68 s 的 prefill+decode 混合步把"深形状很贵"写进了均值（约 10 步才淡掉）；`SPIKE = 1.25` 的截面对整步级别的污染不设防。快遍 = 刚过 revive、估计还停在早期样本上。

**(5) 由此 60.10o 的 arm C 从"碰运气"升级为"有机制的解释"**：`--spec-k 3 --spec-p-min 0.2` 同时压低上界与置信门，使 `throughput()` 的比较发生在更深的档位——深窗 C4 的 +16.5 % 是**链深恢复**，不是草稿更准。本臂首次把它打到中窗（判据：k2/k3 ≥ 100，即双稳消失），并复测深窗一遍防回归；两种形状同 boot 同框读，避免 60.10e 那类跨 boot 混读。

**(6) 二开候选（比调参根本，greedy 输出无损；按性价比排序）**

- **a 隔离混合样本**：`record` 侧对同时携带 prefill 词元的步不按 1:1 计入（或按 `dec_steps/(dec_steps+pre_tokens)` 加权）。我们的巨型步正是 prefill+decode 混合，它是本形状里唯一的污染源。判据：中窗 k2/k3 与 k1 收敛到 ±5 %，深窗 C4 不 regress。
- **b 探针对称化**：`PROBE_EVERY` 的"相邻"改成 ±1 交替，并每 M 次做一次全深度重测（`retime` 已有"最后一个深度重测一次"的钩子，`depth.rs:664-672`）。判据：从 1 爬回 4 所需步数 ≤ 64。
- **c 补尺（最便宜，先做）**：`DepthModel` 的 chosen depth、各深度的 predicted throughput、以及一次 `retime`/probe 的结果**没有任何日志或 metric**（`depth.rs` 里没有一条 tracing）。生产里"策略停在错深度"完全不可见；60.10r(4) 的 blob 镜像缺尺是同一个病的另一处。补一行与 `piped round timing` 同级的记录，之后每张深度票都能省下一张 boot。

### 60.10t 第四张配置票作废（`--spec-k 3 --spec-p-min 0.2` 打进中窗）：双稳与链上界无关；`--spec-steady-prices` 成为唯一把手（2026-12-13 03:03-03:22，6 卡，`bin-coinit`，:8097，生产 8090 停机）

**数据（`out_tok_s`；生效核对 = cmdline 含 `--spec-k 3 --spec-p-min 0.2`；形状 = `chain6.sh spec 2 3`）**

| boot / 臂 | mid k1 | mid k2 | mid k3 | deep C2 | deep C3 | deep C4 |
|---|---|---|---|---|---|---|
| `bin-coinit` 裸（60.10r 对照） | 108.95 | 71.21 | 73.81 | 74.06 | 72.06 | 82.65 |
| +`--kv-cache-tokens 393216`（60.10s） | 135.75 | 76.46 | 78.79 | 64.01 / 55.5 | 92.37 / 79.94 | 88.08 / 85.84 |
| +`--spec-k 3 --spec-p-min 0.2`（本臂） | 117.24 | 79.46 | 76.87 | 71.71 / 58.99 | 79.93 / 75.44 | 88.48 / 87.46 |

**(1) 中窗判据未过**：k2/k3 = 79.46 / 76.87（判据 ≥ 100 即双稳消失）。快/慢双态（117 vs ~78，摆幅 -33 %）在**第五张 boot** 上完全同形地复现。至此四张配置票——前缀快照 96 份、blob 镜像 8 GiB、设备 KV +35 %、草稿上界与置信门放宽——全部动不了它。**配置层到此穷尽**。

**(2) 机制读数收紧**：`--spec-p-min 0.2` 已把上界与置信门同时放宽（60.10s(4)：p-min 是 ceiling，调低 = 放宽链），慢遍仍被压在 ≤3 行（windows 直方图 k2 `piped/1/2` n=266、k3 n=276，均无 4+）。卡住链的不是上界，是**形状单价本身**——换形步与 prefill 混合步按 1:1 进 EWMA，正是 60.10s(4) 点名的污染源。本臂等于给 fix-a 做了阴性对照：只动门、不动定价，双稳不动。

**(3) 深窗无回归**：C4 = 88.48 / 87.46 对同池位 boot 的 88.08 / 85.84（+0.5~1.9 %，带内）；60.10o 的深窗 +16.5 % 不是误读，C2/C3 在既知摆幅内。**spec-k3 保留为深窗带候选**，但中窗与其无关，两带定档须分开。

**(4) 行动**：二开票 `--spec-steady-prices`（默认 off = 现网 bitwise 不变；on = MTP 头的 `DepthModel` 按 steady 步定价、换形增量每次换深记一次——#1385 块草稿记账形态平移到头）。补丁五个锚点在 `562dcb9` 工作树 dry-run 全对；构建后 dev 做 on/off 配对臂，判据 = 慢遍 ≥ 快遍 95 % **且** rows 直方图在慢遍达到 4-6。

**(5) 运维**：bench 道整夜（01:36 起 5 张 boot × 多臂）零崩溃；本臂收尾后停 6 卡、按 lane.env 现形状恢复 4 卡生产并跑 gate.sh 重锚。

### 60.10u `--spec-steady-prices` 配对判负（6 卡，2026-12-13 04:38-05:05，`bin-steady` @`f1c3ea4+patch`，:8097，生产 8090 停机）

**形状** = `chain6.sh steady<on|off> 2 3`，两张 boot 只差臂 flag（`/proc/<pid>/cmdline` 核对生效）。dev 2 卡先行冒烟时 ON 臂曾给出 rows=4 占优的直方图，故 6 卡配对是判生判死臂。

**数据（`out_tok_s`）**

| 臂 | mid k1 | mid k2 | mid k3 | deep C2 | deep C3 | deep C4 |
|---|---|---|---|---|---|---|
| `--spec-steady-prices on` | 108.81 | 72.53 | 74.13 | 71.04 / 56.36 | 74.97 / 76.70 | 83.27 / 80.07 |
| `--spec-steady-prices off` | 108.83 | 74.49 | 71.77 | 74.60 / 56.88 | 69.93 / 79.29 | 83.57 / 82.29 |

**轮账本（mid k2+k3 慢遍 rows 直方图）**：ON `{1:421, 2:847, 3:156}`，OFF `{1:562, 2:857, 3:292}`。两臂都从未过 3 行，深度分布无可见差异。

**判定（负）**

1. **中窗双稳不在定价层**：60.10t 关掉了门（k/p-min），60.10u 关掉了 switch/mixed 步计价——两条正交的定价票全部不动摆幅（-31/-32 % 两臂同形复现，k1=108.8 两 boot 逐字同值，说明双稳本身高度可复现）。MTP 头的 `DepthModel` 定价路径到此排除。
2. **rows≤3 是症状不是病**：若深度被定价卡住，ON 臂应放开；没有。剩下的解释只有两种——`choose()` 的**输入**（各序列 `adaptive.gain()` 与 `record_step` 收到的 `ms`）在慢遍本来就该选浅，即**深行在流读相确实更贵**；或慢遍的深行从未被**提出**（探针走不动，`probe` 只在相邻深度间跳，从 1 爬 4 需连过三次 2 % 门）。前者是物理，后者是策略形状。
3. **深窗带平价**：C2-C4 两臂差全在带内（≤4 %），无回归 ⇒ 补丁本身无害，判负的是假设。
4. **dev 2 卡冒烟不作数**：2 卡没有复现出双稳（两臂都平），其 ON 臂的 rows=4 优势是另一几何里的噪声。教训并入测量纪律：**判别臂必须落在病灶几何上**。

**下一把手（改判）**：不再动定价，**给 `DepthModel` 补尺**（60.10s(6)c，本轮起成为第一优先）——一行 tracing 记 `choose()` 的 (输入 gains 摘要, k_max, 选深, 各深 predicted throughput, probe 与否)。判据：慢遍若 `k_max` 恒 ≥3 而选深恒 ≤2，则是策略形状问题（探针对称化/重测）；若 predicted 深行本就 ≥ 浅行 ×1.02，则是驻留物理，与调度层（轮转窗/lend）合并归因。尺子成本 <1 小时，一张 boot 即出结论。

### 60.11 queue19 五项矩阵复测（`bin-coinit`，4 卡，:8095，2026-12-13 05:20-06:11，链 `eval/edge5-chain.sh`）

**形状**：与 §53 同一脚本同一形状（no-spec strip、FUSED=1/STAGE=1、chunk 8192、每臂全新 conv-tier=全冷 probe、每臂一 boot、收尾自动 handback）。二进制 = 生产正身 `bin-coinit`（c8b7865，sha `890e0c90c8d8`）。取道前 `req5m=0`，06:11 handback rc=0 / 8090 health 200。

**注意口径**：矩阵臂全部 **无 MTP**（strip 规则，§15 延伸），此处的 tg 是 no-spec 地板，不能与带草案的生产账互除。与 §49（b245 代，STAGE=0/带 MTP）不可比——可比基线只有 §53（`bin-unstgfit`）。

| 臂 | 模型@窗 | probe s | PP tok·s⁻¹ | edge s | tg | vs §53 同臂 |
|---|---|---|---|---|---|---|
| A | qfn-UD @262144 | 178.24 | 1,467 | 16.43 | **43.22** | wall −3.0 %、tg +6.2 % |
| B | qfn-NVFP4 @262144 | 157.40 | 1,661 | 13.67 | **33.02** | wall −4.1 %、tg +1.3 % |
| C | qfn-NVFP4 loop t2 @262144 | 317.25 | 824 | 38.86 | 17.48 | wall −1.4 %、tg +1.3 % |
| D | q4a3b-NVFP4 @262144 | 77.39 | 3,378 | 13.26 | **57.43** | wall **+40.0 %**⚠、tg +10.2 % |
| E | q4a3b-NVFP4 loop t3 @262144 | 252.04 | 1,037 | 35.98 | 20.12 | wall −0.8 %、tg −0.1 % |
| F | q4a3b-NVFP4 loop t3 @1,048,576 | 1,344.90 | 778 | 101.80 | 15.30 | wall −0.9 %、tg −1.0 % |

（ptok：qfn 261,487；q4 261,457@262,144 / 1,045,758@1,048,576。edge 全 ok、queue_ms ≤ 71 ms、零 error 零 spill。）

**五项判定（逐条对用户验收清单）**

1. **项1 nvfp4 vs UD**：PP **1,661 vs 1,467（+13.2 %）**；tg **33.02 vs 43.22（−23.6 %）**。§53 同账 +11.8 %/−19.9 % —— decode 缺口在两代之间扩大 3.7 pt，**全部由 UD 侧自涨贡献**（40.69→43.22 走的是 coinit 链的修复），NVFP4 两代持平（32.60→33.02）。结论维持 §50.13k：**NVFP4 的账是容量账不是速度账**。
2. **项2 qfn loop 税**：wall **+101.6 %**（317.25/157.40）、tg **−47.1 %**。与 §53（−41 %/−47 %）同阶；t2 = core 两遍的层数算术，没有新税也没有旧税被吃掉。**loop 不进生产（第五次确认）**。
3. **项3 q4 vs qfn（同 NVFP4 量化）**：PP wall **2.03×**、tg **+73.9 %**。§53 报 2.97×/+60 % —— 差在 D 臂本身：本 boot 的 q4 probe 比 §53 慢 40 %（55.28→77.39），tg 却 +10 %。**单 boot 矩阵里 D 是方差最大的一格**（既有纪律：C4 级摆幅 8-9 %，单臂 probe 无配对更宽）。E 臂两代逐字持平（−0.8 %/−0.1 %）说明 q4 家族形没动，是 D 的一次抽样。**若 q4 的 PP 数字要进对外账，须先做 D 的两 boot 配对再引用**。
4. **项4 q4 loop 税**：wall 252.04 vs 77.39（+225.7 %）、tg −65.0 %；对 §53 的 −78 %/−61 % 同样受 3 的 D 分母影响；E 本臂两代持平，**loop×q4 的账没变**：t3 = 三遍 core 的算术。
5. **项5 q4 loop 1M 满上下文**：F vs C（用户口径 = 对 qfn loop 262K）：PP 778 vs 824（**−5.7 %**，4× 长度近线性外推）、tg 15.30 vs 17.48（−12.5 %）；§53 同对 −5.2 %/−10.4 %。E→F 同形对照两代逐字同值：PP −25.0 %（本轮 777.58/1037.36 对 §53 772/1029）。**1,045,758 tok 全窗 + 1,536 tok 解码第三次跑通，零 error 零 spill**。

**汇总口径**：矩阵复测没有翻任何旧案——UD/NVFP4 平价带、loop 算术税、q4 速度优势、1M 外推线性全部维持；唯一新信息是 D 臂的单样本方差边界（±40 % PP / ±10 % tg 同臂两代），并入"单臂 probe 引用需配对复核"的测量纪律。

**运维**：6 张 boot（05:20-06:10）零崩溃；handback 后 `eval/gate.sh 4 queue19-handback`（台账 `f5/gate-queue19.out`）。生产 8090 于 06:11 恢复正身。

### 60.12 复活税票结案（只读日志量尺，2026-12-13 06:20，无需 boot）

`eval/revive-queue.py` 打在生产正身 boot `legion-4-20261213-032130.log`（03:21-05:11，62 次 hydrate，真实用户流量）：

- hydrate 组 queue_ms：**p50 = 37.3 ms**（12-01 立案时 1,013.8），p90 = 593.8，max = 626.8；
- **0.9-1.1 s 税带命中 0/62**（立案时 162/205、56/57）——常数税带在生产上消失；
- 归因：F1（展开态 SHA-256，0.953→0.529 s）+ F3（sidecar 读哈希与块窗口 `thread::scope` 重叠）+ `b08c6e2`（verified sidecar 驻 RAM，二次复活免哈希）三件在 coinit 树里全部生效。
- 判据（queue p50 1013→<100 ms）**达成**。余下的 p90≈0.6 s 群 = 每 sidecar 首读（同 boot 一次性），不再立票。
- 上午 §430 记录里 789-816 ms 的中位读数出自更早的 boot 形状，与本尺不冲突（本尺是 coinit 正身）。

**挂账队列更新**：本票从"待办"移除。剩余把手 = 6 卡尺子臂（60.10u 判据，需车道窗）→ 轮转窗/lend（层 2）→ tier-TQ / ⑥同刻去重 / SpecPrefill / NVFP4 重排（周级）。

## 60.13 尺子臂首轮落空：判别臂的夹具必须先复活，否则观测恒真（2026-12-13 06:26-06:34，`bin-ruler`，6 卡，:8097）

目的（§60.10u 遗留）：钉死"深窗同刻 `choose()` 选深恒 ≤2"到底是**预算/形状约束**还是**选择策略偏置**。判据 = 在 k_max ≥3 的形状下重放同一批 picks，读选深分布是否仍封顶 2。

实测落空，三笔账：

- **夹具未成立**：boot 全新 ⇒ 6 卡 conv 池键（`cache_pkey`，#1378）首次落盘，mid 臂的 4×64,490 全部按**冷 prefill** 形状跑（`f5/ruler6.jsonl`：ptok 与 §60.11 的 65K 档同内容，wall 27.2-30.5 s = 冷速而非复活速）。冷形下序列根本进不了"深窗+候选行"的窗口成形点。
- **观测恒真**：picks 行 1,650 条，`k_max` 全部 = 2（`awk` 直方图 1650/1650）。核对 CLI 后确认 `--spec-k` 默认即 2 ⇒ k_max 是**草案宽度参数**，不是"窗内可选行数"。choose() 从未见过深候选，本轮读不出任何选择偏置信息。
- **新的测量纪律**：同 boot 内同 4 条请求重放三次（r1/r2/r3，ptok 逐字相同），`ares` 三组全不同（`b29f3c4e47…` / `5044ac481b…` / `7846fb3967…`）。⇒ **C4 冷风暴档的贪心答案在 boot 内跨重复即不稳**，任何"某机制改了输出"的单臂读数在该档一律无效，必须同形状配对 + 多重复。

后续：`eval/ruler6c.sh` 已备（两 boot 复放：boot1 生产原形 mid×3 造复活形，boot2 `--spec-k 3` mid×3 读 picks），需 6 卡车道窗（=停生产），排队中。若 boot2 的 picks 仍 `k_max≡2`，则该日志行与本命题无关，判别臂需换锚点（窗成形处直接埋选深计数，即 P1-A 步级计时点同批做）。

## 60.14 tier-TQ 移植到 coinit 基座：结构账精确、单测 10/10、跨复活分歧归因修订（2026-12-13 06:44-07:45，dev 卡 2/5，:8096）

分支 `tier-tq-coinit`（worktree `/data/work/legion-wt-tq`，基 coinit `0cf6a8f`），件 `bin-tq`（sha 前缀 6f3aa654f189）。改动 1,272 行 / 手工解 14 处冲突。编解码本体（`src/cuda/tier_tq.cu`、`src/model/core/tier_tq.rs`、两份 tests、`paged/tq/tests.rs`）与 coldtier 逐字节同形，只有 `paged/tq.rs` +4 行。

**移植必修三处**（每处都是一次真失败换来的）

1. `scan` 的 if 拼接残留：state 侧门在 coinit 是 `sig_matches_state`（5fc1992 的洞2 修复），我留了 coinit 半边的 `sig_matches` 行（`16987c2`）。
2. `serve.rs` 少传 boot 的第 10 参（`fb2d01a`）。
3. **writer panic 的根因**：coinit 的 #1378 让 conv 块多带 48 KiB 池键行，codec 段表不知道 ⇒ 首窗 gather 即 `1,409,024 != 1,359,872`。修向是把 pkey 张量纳入 `conv_tq` 段表、`conv_codec` 按可转码的走法定尺、加 `debug_assert` 钉住两条走法一致（`d4fa98a`）。
4. 本轮再修：`cfg(test)` 侧 11 处签名/字段未跟上（`boot` 少 `v_tq4`、`ConvTier::start` 少 codec、`ConvDiskCfg` 缺字段），且 `scan_drops_missing_and_counts_foreign` 保留了冲突两臂（同目录 boot 两次、同链签两次）→ `f3bd640`。

**结构账（盘上直测，非推断）**

- t4 件 786 条 = **1,200,128 B**，恰等于 coldtier 的 1,150,976 + 49,152（池键行原样不编码）；raw 件 1,409,024 ⇒ **整块 −14.8 %**，与 V-only 几何一致。
- 10 条 state 侧车 118,038,536 B 不经 codec（天然豁免）。
- 段表调用点逐个复核同形：`dump_block` / `queue_blocks` / `sig_matches` 与 coldtier 22 行窗口 md5 相同；`produce` / `adopt_block` / `scan` 的差异全部来自 coinit 基座（sidecar `thread::scope` 重叠、verified-state RAM 缓存、`blobs_stranded` 记账），codec 段（encode :1410、记账 :913、decode :2233、签名隔离 :382/:1516）位置与语义未变。

**三段冒烟（`f5/tqp-smoke`）**

- T1（v-tq4，空目录）：冷发写 t4 件。
- T2（v-tq4，同目录）：复活 `hydrated blocks=760 tokens=48640`，墙钟 15.1 s 对冷 179.7 s。
- T3（off，同目录）：**围栏正确**——786 件 foreign 计入配额、冷重算逐格复现 T1 哈希。
- **T2 对 T1 贪心分歧**：cell-8 同（35 B 短于翻转点），cell-32/64/128/512 前 104 字节全同、之后翻转。

**归因裁决（本轮结论）**

- 单测 **10 通过 / 0 失败**：`tier_tq` 的 `kernels_match_the_references`（GPU 内核 ≡ CPU 参考）、`round_trip_error_is_bounded`、`references_are_deterministic`、`whole_row_is_a_function_of_the_values`、`row_bytes`、`zero_rows`，加 `paged::tq` 三项与 `conv_tq_codec_row_split`（段表回环 + Raw 段不动 + 确定性）。
- 分歧形状读法：五格共享同一提示流，因此同一次扰动必然在**同一绝对位置**翻转（104 B = 8 B 前缀粒度下的第 13 格），这是"数值微扰改 argmax"的特征；若是段序/行宽错位，症状只能是尺寸门拒件（blob fault → 整单复活放弃）或首 token 即分岔，而不是确定性推进约 130 token 后才偏。
- **旧前提更正**：coldtier §8.2 的三条判据是盘上普查、复活墙钟、尺寸诚实，"367+8" 是 blocks+states 件数，**从未测过跨复活的输出哈希**；票面 §1.5 明写"不宣称 cold↔hot round-trip 恒等"。故本票待裁的问题不是"移植是否错位"，而是"质量债多大"。
- 后续判据（已起跑，`eval/tqgatep.sh`，:8096）：**OFF 臂是对照**（盘往返必须逐位同 = coinit 复活路径本身无损），**TQ 臂定债**（det×3 臂内自洽、needledeep2 3/3、prime-vs-live 分歧位置与 KL/PPL）。两臂之后才谈 4 卡 C2 配对性能与灰度。

**顺带结案一笔**：conv-tier 容量记账补丁已在生产件生效——boot 自述 `110856 blocks 524 states 203.1 GiB` 与盘上 `du` 208,063 MiB 吻合（state 侧车 57.6 GiB 计入），配额 512 GiB 未触顶。

## 60.15 两处运维/取证事实：面板被 dev 车道打死、相位尺的点亮协议（2026-12-13 07:35-07:50，只读 + 一个脚本修复）

**(1) 面板所有权缺陷（已修，`legion-lane.sh`，备份 `legion-lane.sh.bak-panel-owner`）**

- 现象：生产 `:8090/monitoring` 返回 **502**，采集器进程不在，而生产引擎正常。
- 机制：`start()` 只在端口 8090 拉起面板（auto 规则），但 `stop()` **无条件**调用 `legion-panel.sh down`。⇒ 任何 dev/bench 车道（:8096/:8097）的 stop 都会连带停掉**生产**监控，且永远不会自愈。本轮 06:44 与 07:05-07:17 的两次 tier-TQ 冒烟各打死一次，07:45 手工拉起时才确认。
- 后果（不止是页面）：面板是生产上唯一持续拉 `/v1/stats` 的客户端，它一死，七相位尺与硬件采样同时灭 ⇒ 这段时间的"每轮主机成本"类观测天然缺失。**任何以面板数据为前提的判断，先确认 boot 内面板在档**。
- 修法：`stop()` 先解出被停引擎的 `--port`，仅当它 = 8090（或该车道本无活引擎，面板只可能是孤儿）才收面板。`bash -n` 通过，下一次 dev 车道 stop 即按新规则执行（本轮配对门的后续 stop 正好是回归测试）。

**(2) 相位尺（`/v1/stats` 的 `engine.step_phases`）的点亮协议——零改码，但有前置**

读码定案：`hub::wanted()` 由**任意** `/v1/stats` 客户端点亮（`src/server/stats.rs:202-203`），60 s 无客户端由 reaper 熄灭（`:254-256`）；但发布点在 `HostClock::step()` 的**上一步**判定的 `self.dash` 上（`src/engine/lm/host_time.rs:106-119`）⇒ **attach 之后的第一个解码步仍不产出**。所以取数器必须：先打一发 `/v1/stats` 预热 → 等至少一个解码步 → 再读。空载 boot 读到 `[]` 是协议正确、不是尺子坏了（生产 :8090 此刻 `steps=3`、无解码流，实测 `step_phases: []`）。

有流量的对照实测（dev :8096，`bin-tq`，2 卡，2,451 步 / 126 s 窗）：

| 相位 | loop | plan | pack | exec | sample | device | finish |
|---|---|---|---|---|---|---|---|
| 累计 | 4.27 ms | 73 µs | 53 µs | **5.65 s** | 780 µs | 223 ms | 510 µs |

`exec` 含"图提交 + 设备计算"，仍不能单剥 launch（§60.4 结论不变）；剥 launch 用 `piped round timing` 的 `submit_ms / round_ms`。

**(3) 末卡税有一条免费读法（补 §60.6 的探针臂）**

`engine.stages[]` 每卡给 `device / link / experts_streamed / kv_host / seconds / steps`。同一窗内 dev 2 卡道：`steps` 2451/2451、`seconds` 125.83/126.17（轮长对齐），而 `device` 字节 **5.70 TB vs 7.23 TB（末卡 +27 %）**、`link` 3.15 TB vs 3.06 TB。⇒ 不需要 `--pipeline-mtp-split` 也能先量出"每卡分摊的设备字节不均"；两者口径互补：**stages[] 量设备字节分摊，split 探针把它折成 `extra_layers`（轮长税）**。§60.6 的臂 1 仍值得跑（一次 boot 的自述行即可裁决 `extra_layers < 1` 是否整体结案），但**不必再为"哪张卡在扛"等探针**。

## 60.16 窗成形账本的语义核实与三处改判（2026-12-13 07:40-08:20，只读日志 + 源码核实，未占卡）

本轮起因是要给 §60.4 以来的"深窗并发病根 = `lend`"这条票做终审。终审结果不是"判生判死"，
而是**先发现量尺读错了两次数**，所以本节先钉仪表语义，再给改判后的结论。所有数字可由
`eval/veto3.py`（按 boot 拆 `decode window formation`）与新工具的 `eval/overlap.py`
（按 boot 重放请求服务区间，给并发重叠与两种聚合速率）复现。

### (1) 仪表语义（源码钉死，`c8b7865` 与 HEAD 同形）

- 采样前提：`formation_note` 只在 `step_timing() > 0 && !decoding.is_empty()` 时调用
  （`src/engine/lm/pipe.rs:261-272`）。**只有 prompt 在跑、没有任何序列在解码的那些步，
  这条账本一条都不记** —— 冷风暴的主体时长落在盲区里。
- 分桶优先级：`if !formed { if !no_prompt {prefilling} else if !no_lend {worker_lent} else {veto…} }`
  （`pipe.rs:210-221`）。`Worker::lent` 只在 `lend_cache()` 置真、`restore_cache()` 置假
  （`lm.rs:10217`/`10335`），而 lend 的定义就是"长 prompt 正在读"（`lm.rs:10812`），
  于是 **lend 为真的步必然 `prefilling` 非空 → 先落进 `veto_prefilling` 桶**。
- `formed` 这个形参实际传的是 `can = prefilling.is_empty() && !self.lent && exec.can_pipe()`
  （`pipe.rs:259`），且 `can_pipe()` ⟺ `pipe_veto().is_none()`（`src/model/core/exec/pipe.rs:178-202`）。
  所以 `!formed && veto == None → shape` 这条支**结构上不可达**：`veto_shape` 只可能来自
  `formed && !groupable`，即"引擎能管道化、但形状规则不肯成组"。
- 形状规则：`groups_of(n, G, min) = min(G, n/min)`（≥2 才给，否则 0，`pipe.rs:112-115`）。
  生产形 `min-group 1` 下，只要 `n ≥ 2` 必然 groupable ⇒ **`subgroup_steps` 在生产形恒 0**。

### (2) 全量账本（12-12/12-13 的 74 个 boot、4125 个 1 秒窗、63 528 个计费步）

```
veto_prefilling 828   veto_lend 0   veto_cache 0   veto_geometry 0
veto_shape 63 227     formed 301    single_seq_steps 58 856   subgroup_steps 4730
```

- `subgroup_steps` 的 4730 全部来自单个 boot（`legion-6-20261213-010028.log`）。由 (1) 末条反推，
  该 boot 必为 `min-group ≥ 2` —— 它就是 §60.10n 的判别臂 B（那轮已判负，−4.3 %/−8.2 %/−10.3 %）。
  其余 73 个 boot 该列恒 0。**"该成组却没成组"从未在生产形上出现过。**

### (3) 改判一：`veto_lend ≡ 0` 不能证伪 lend（方法错误）

先前工作底稿把 `veto_lend` 恒 0 当作"§60.4 的 lend 病根证伪"的主证据。按 (1) 的分桶优先级，
这条推理无效 —— lend 为真的步会被 `veto_prefilling` 吞掉。**能证伪 lend 的是另外两条独立证据**：

1. `veto_cache`（`PipeVeto::CacheLent` = 专家缓存侧 `is_lent()`，`exec/pipe.rs:198-201`）
   在全部 63 528 步里恒 0，且不被任何优先级遮蔽：在"有解码行"的步上，专家侧的借出从未否掉管道化。
2. lend 事件本身极少：4 卡近期 boot 的 `expert cache lent to a long prompt` = 0/0/0/1 次
   （032130/054417/061021/063321），风暴 boot（12-12 02:32 / 01:18）才 9/11 次。

结论保留、依据更换：**层 2（`can_lend`/`micro_for`/轮转窗）不作为第一把手**，理由现在是
"独立尺测不到借出否窗 + §60.10n 已实测跨序列行更贵 + §60.10m 已钉死每轮只推一条序列"。

### (4) 改判二：4 卡"同刻并发≡1"是流量形状，不是引擎行为

`eval/overlap.py` 用 `request done` 的 `seconds`/`prefill_seconds` 重放每条请求的服务区间：

| boot | 请求 | 提示中位数 | ≥32K 深请求 | 最大重叠 | 重叠≥2 秒数 | `Σ产出/墙钟` | `Σ产出/Σ解码秒` |
|---|---|---|---|---|---|---|---|
| legion-4-20261213-032130 | 62 | 79 | 0 | **1** | 0 | 37.6 | 59.9 |
| legion-4-20261213-061021 | 62 | 79 | 0 | **1** | 0 | 25.8 | 51.2 |
| legion-4-20261213-063321（当前生产） | 3 | 256 | 0 | **1** | 0 | 0.8 | 3.0 |
| legion-4-20261212-011823 | 29 | 261 377 | 24 | **4** | 610 | 4.1 | 17.4 |
| legion-4-20261212-023230 | 39 | 261 750 | 33 | **4** | 1 380 | 3.0 | 22.7 |
| legion-6-20261213-045406 | 37 | 255 898 | 34 | **4** | 670 | 67.4 | 25.6 |
| legion-6-20261213-024746 | 41 | 255 898 | 38 | **8** | 675 | 71.3 | 25.0 |

- 近三个 4 卡 boot 的 `max_decoding=1` 与"最大重叠=1"同时成立，且提示中位数 79 token ——
  **那是串行小请求，不是 agent 深会话风暴**。拿它当"生产从未两条同刻解码"的证据是错的。
- 真正的 4 卡深窗并发记录只有 12-12 的两个风暴 boot。在那里：`max_decoding=4`、
  `formed=6`、`single_seq_steps=737` ⇒ **凡是 ≥2 条序列同刻的步，6/6 全部成窗**（窗成形无罪），
  但同刻 ≥2 条的步只占 6/743。
- 聚合塌方的量化：该 boot 的解码秒数合计 = 服务墙钟的 **13.4 %**（3.04/22.68），
  6 卡同形是 **26.3 %**（67.41/25.63 的倒数）。**4 卡的缺口首先是"解码不在场"，即 prefill
  与 decode 的相位互斥（prompt 步与解码步几乎不共存），不是"批得慢"也不是"批不下"。**

### (5) 新事实：let-way 预算（`LEGION_DECODE_WALL_SHARE`）在我们的形状上不可达

引擎有"prompt 步之间插解码轮"的机制（`lm.rs:8668-8727`），门是
`!prefilling.is_empty() && !decoding.is_empty()`，参数全在 env（无 CLI 旗标）：
`LEGION_DECODE_WALL_SHARE` / `_MIN_ROWS` / `_CAP_MS` / `_COLD_MIN_TOKENS`。
生产与 dev 现值（取自 `/proc/<pid>/environ`）：`SHARE=90 MIN_ROWS=1 COLD_MIN_TOKENS=16384`，
即**该机制已在生产打开**。但两个车道此刻的计数器都是：

```
legion_engine_wall_grants 0    legion_engine_wall_rounds 0
legion_engine_wall_ms 0        legion_engine_wall_blocked 0
```

`blocked` 与 `grants` 同时为 0 说明**门条件本身从未满足**（不是冷规则把门关上——那会累 `blocked`）。
配合 (4) 的"同刻 ≥2 条只有 6/743"，这是同一条因果：prefill 与 decode 相位不共存 ⇒
让路预算没有作用对象。全部归档 boot 里 `decode wall ledger` 行数也是 0（bin 里字符串在，
说明是真没开门，不是没有尺）。**待裁决项**：混合形状（1 条深会话在解码 + 1 条深 prompt 在读）
下这两个计数器是否离开 0 —— 一次 4 卡窗即可判，夹具现成（`eval/overlap.py` 先验证重叠≥2 成立）。

### (6) 运维事实：当前生产 boot 没有流量

`legion-4-20261213-063321.log`（06:33 起）访问日志里 **0 条 POST**，只有
`/monitoring/api/live` 1619 次、`/v1/stats` 843 次、`/metrics` 838 次；3 条 `request done`
是 06:33-06:34 的 boot 预热（pt 1024/256/128、ct=1）。所以：仪表行缺失属正常
（账本惰性刷新 + 无解码步），且**这一轮无法从生产日志对速率下任何结论**。流量没接到 :8090
这件事需要用户侧确认。

### (7) 路线重排（撤层 2 之后）

1. **占空比第一**：把"prefill 与 decode 共存"造出来并量化 —— 4 卡混合形夹具 +
   读 `wall_*` 四计数与 `formed/single`；若门恒不可达，则这是一块明确的二开砖
   （让路预算需要能被 prompt-only 步触发），不是配置问题。
2. **`--long-dataflow-async`**：自述逐位中性、正打"同一时刻只一张卡在算"，至今未验 —— 升为第一票。
3. **削减冷 prefill 工时本身**：⑥同刻去重（分叉型并发冷入，正是 4×262K 的形状）、SpecPrefill。
4. **每轮主机成本**：`PIPE_KEPT=4` 形状 LRU 踩踏假设 + `build_piped` 在共享分配器搬家时清空整缓存；
   `--stage-graph-stats` 已在 `bin-coinit` 解析通过，零改码可取 builds/runs/captures/reuses。
5. **tier-TQ**：质量配对门在跑（见 §60.14 续），性能臂待 4 卡窗（`eval/tqperf4.sh`）。

### (8) 纪律新增

- 引用 `decode window formation` 的任何结论，必须先声明两个盲区：采样要求"该步已有解码行"，
  且分桶优先级会遮蔽 lend。**跨 boot 汇总的 0 值不等于不发生。**
- 任何"聚合塌方"的证据必须先用 `eval/overlap.py` 证明该 boot 的请求区间真的重叠；
  不重叠的 boot 只能用来测单流，不能测并发（§60.13 的夹具教训在聚合尺上的对应物）。

## 60.17 `--long-dataflow` 族的生效门核实：第一票与一个静默地雷（2026-12-13 08:00-08:15，只读源码，未占卡）

§60.16(7) 把 `--long-dataflow-async` 升为第一票。落地前先把这一族三枚旗标的**生效条件**钉死，
因为其中一条会在换检查点时静默改变 prefill 形状。

### (1) 三枚旗标的分工与自述（`src/cli/serve.rs:1663-1680`）

| 旗标 | 作用 | 自述等价性 | 生产（4 卡 `bin-coinit`） |
|---|---|---|---|
| `--long-dataflow` | 长 prompt 借缓存期间，每卡按自己的输入就绪即开下一微块，不再按"轮"等最慢者 | "Same outputs" | **ON** |
| `--long-dataflow-peer` | 相邻级残差直接写进下一卡 mailbox，不走 host 中转 | "Same bytes, same outputs" | **ON** |
| `--long-dataflow-async` | 残差交给事件后的拷贝流（双输出缓冲），且图还在跑就排下一微块；"use it for long prompts over 3-4 GPUs" | "Same kernels and bytes, same outputs" | **OFF（未验）** |

生产是 4 卡 ⇒ 落在该旗标自述的适用域内，而它从未在本机测过。**这是当前最便宜的一票**：
逐位中性 ⇒ 质量门只需 `det` 三跑 + 答案哈希相等，不需要 NIAH/KL 全链（与 §60.14 的有损票不同级）。

### (2) 生效门（`src/model/core/exec/dataflow.rs:205-215`）

```rust
self.dataflow && n_micro > 1 && self.remote.is_none() && self.stages.len() > 1
    && !self.model.hp.arch.is_looped()
    && self.model.experts().is_none_or(|r| r.is_lent())
```

三条推论：

1. **dataflow 只在 lend 期生效**（最后一条要求专家缓存处于借出态）。这与 §60.16(3) 的
   `veto_cache ≡ 0` 不矛盾：lend 期的解码步按分桶优先级落进 `veto_prefilling`。
   但由此界定清楚它的作用域——它压的是**冷 prefill 段的墙钟**（首卡每轮空转 ~20 ms 的空洞，
   模块文档给的一次画像为 29 轮 714 ms），**不动 §60.10m 的解码乘积天花板**，
   所以它的判据只能是 prefill 速率与冷风暴墙钟，不能拿聚合 tg 当主尺。
2. **loop 地雷**：`!is_looped()` ⇒ 一旦换到 loop 检查点（`Looped-Qwen3.8-Flash-Next`），
   这三枚旗标**全部静默失效**，prefill 退回"整轮同步、等最慢级"。`serve.rs` 只做参数搬运
   （`2708-2710`），唯一的判定在 `dataflow.rs:213`，**没有 warn、没有日志、没有启动自述**。
   行动项：(a) loop 上生产前必须复测冷 prefill 速率并留对照；(b) 顺手补一行 warn
   （`--long-dataflow` 与 looped 架构同时出现时告警），属零风险可上游的小补丁。
3. `n_micro > 1` 意味着微块数 ≤1 的短 prompt 不进这条路，与 `--prefill-chunk 4096`
   / `--long-pipeline-micro 1024` 的组合下，只有长 prompt 受益。

### (3) 判别臂规格（4 卡窗，一次 boot 内配对）

- 夹具：≥2 条深会话同刻（先用 `eval/overlap.py` 验重叠成立），冷 262K 入 + 稳态解码尾。
- 每臂 ≥3 遍，同 boot 内交替（本机 boot 间 ±15 % 漂移，见 §60.10u 前的教训）。
- 主尺：`request done` 的 `prefill_seconds` 与冷风暴总墙钟；副尺：`decode window formation`
  的 `veto_prefilling`、`wall_*` 四计数（§60.16(5)）。
- 门：`det` 三跑 + 与基线臂逐位相同的答案哈希（旗标自述 bitwise，若不同即判该臂无效并重查）。

## §60.18（2026-12-13 上午）冷层编码确证、冷风暴塌方的两因子分解、两把尺子的适用范围修正

### (1) 控制组首次实测：coinit 的复活路径逐位无损

dev 卡 2/5，`:8096`，`--conv-disk-codec off`（bin 6f3aa654f189）：

- `det` 三跑 `det_same=true`，acc 6/6；
- 跨复活（驱逐前 prime / 复活后 live）在 L=8/32/64/128/512 五档上答案哈希**逐位相同**；
- NIAH 3/3；
- 盘上记账 15 187 MiB = 6 104 个块 × 1 409 024 B + 62 个状态 × 118 038 536 B。

coldtier 立项时没有做过跨复活哈希，这一轮是基准臂。

### (2) `--conv-disk-codec v-tq4` 生效，块字节 −14.83 %

- 启动自述行确认编码开启：`conv tier: live ... restore on, codec v-tq4`；
- 块文件 1 409 024 B → **1 200 128 B（−14.83 %）**；
- 状态文件字节不变（118 038 536 B）：编码边界只覆盖块内的 V 分量，状态不是 K/V，不参与；
- **修正 tier-TQ 立项的字节账**：方案里写的 −24 % 是按"V 分量占块一半"推的。本机块字节实测 −14.83 %；
  控制组里块占 8 202/15 187 MiB = 54.0 %，故整层盘字节收益 = 54.0 % × 14.83 % ≈ **−8.0 %**，不是 −24 %。
  据此，立项里"恢复墙钟 −25 %"应按 −8 % 一档重估（读流量的可压缩份额才是上限）。
- 待补：ptq 臂的跨复活哈希是否分歧、分歧深度、NIAH（质量债的实测位置）。

### (3) 冷风暴塌方 = 两个因子的乘积（4 卡、`--prefill-slots 2`、4 × 262 K 冷入）

`request done` 自带 `prefill_model_gb`（这趟 prefill 读过的权重字节）与 `prefill_model_gb_s`（流送速率），
且 冷 prefill 速率 = 流送速率 ÷ 每 token 权重字节。同 boot 三条深冷入：

| 次序 | prompt tok | prefill s | 每 token 权重字节 | 流送速率 | 冷 prefill 速率 |
|---|--:|--:|--:|--:|--:|
| 第 1 条（此前 0 条深窗驻留） | 260 012 | 169.9 | 73.05 MB | 113.5 GB/s | 1 530 tok/s |
| 第 2 条（1 条驻留） | 260 573 | 267.1 | 82.29 MB | 81.1 GB/s | 976 tok/s |
| 第 3 条（与第 2 条同窗重叠 267 s） | 260 577 | 533.6 | 154.1 MB | 76.0 GB/s | 488 tok/s |

- 塌方是两个因子的乘积：第 1 → 第 3 条，每 token 权重字节 **×2.11**，流送速率 **−33 %**；
- 每 token 字节上升的机制是专家缓存被驻留 KV 挤压：本 boot 有 3 次
  `expert cache lent to a long prompt ms=62.8/59.1/...`，逐卡 `expert cache lent device=0..3
  kept=true reused=true free_mib=4 646–6 194`；
- 与上午生产的冷风暴账同形：4 × 227 K 冷入的 `prefill_seconds` 203 / 491 / 565 / 26 s，同样按次序劣化；
- **修正层 0 的一票**：`--prefill-slots` 收小让冷行"串行以免抢 chunk"这一票，前提在此不成立——
  决定速率的是**驻留深窗数**（每 token 字节）而不是并行度本身；串行到 1 会把总墙钟拉长，
  只在"峰值挤压"确实高于"驻留挤压"时才可能有利。该臂的判据改为读上表两个因子的分解，而不是只看总墙钟。
  真正的把手是减少每条深窗对专家缓存的挤压：`--expert-cache-reserve-mib`、冷层字节压缩（tier-TQ）、NUMA 通道铺开。

### (4) 尺子修正 A：`--prompt-step-stats` 在流水线形状下只记尾部步

- 记录门在 `src/model/core/exec.rs:4084`：`match active[..] { [(s, k)] if ... }`——一个 round 内只有一对
  （stage, micro-chunk）活跃时才落一行；
- 4 卡管道 + `--long-pipeline-micro 1024` 下，一条 260 K 冷 prefill 有 ~254 个 1024-token 步，
  本 boot 只记到 8 步（**覆盖率 3.1 %**），且都落在尾部或唯一行时段；
- 因此上一轮"`--prompt-step-stats` 在本形状 0 行"的读法是错的：有行，但样本只覆盖尾部；
- 全相位替代口径：同文件 `:4436` 的 `step round` 行（debug 级，门限 `tokens > 64`），
  由 `src/cli/logging.rs:23` 的 `RUST_LOG` 打开，不需改码。

### (5) 尾部 8 步的主机相位分解（本机首次拿到）

- prepare 0–3.2 ms、inputs 1.1–6.7 ms、launch 52.8–134.7 ms、等 GPU 579–1 930 ms、步总 583–1 930 ms；
- 主机非等待段占步：独走段 9–12 %，两条重叠段 3–9 %；
- `allocstall=0`、`compact_stall=0`、`pgmajfault≈0`、majflt 0–1 ⇒ 这些步内**没有**内核直接回收或内存压实停顿；
- 即深 prefill 的时间不在页故障/回收上，而在 (3) 的两因子上。

### (6) 尺子修正 B：stage graph 的主机成本判小，撤票

同 boot 观测窗合计 855 s：capture 8.8 s（1.03 %）+ build 2.0 s（0.23 %）+ 缓存校验 0.88 s（0.10 %）
= 11.7 s ≈ **1.4 % 墙钟**（runs 5 648，每 run capture 1.6 ms、check 0.16 ms）。
⇒ §60.16(7) 第 4 项（每轮主机成本 / 图捕获与复用）正式撤票，不是把手。

### (7) 上游审读（bump 维持暂缓，只判方向）

`c8b7865..origin/main` 多 5 个提交，唯一可能相关的是 `7eb8da1`（#1375）：

- 它的 16 K 大步自动默认条件是 `integrated_gpu() && arch == "qwen4exp" && n_expert > 0 &&
  gpus <= 1 && tp <= 1 && !remote`，本机离散 V100 四卡管道不触发 ⇒ **与我们的线不冲突**；
- 但机制本身对我们有直接价值：`--prompt-step-grid` 使"大步与小步逐位同贪心输出"成立
  （router matmul 按 cell 分块；与解码行或其他 prompt 同步的步退回 cell 大小）。
  这正是我们"改 prefill 形状必须重跑三门禁"的解药，也是 q4a3b PP 大步臂的质量前提
  ⇒ 记为后续 bump 的第一理由；
- `6475206`（#1215 Hopper wgmma 稠密 BF16）与 sm_70 无关；其余 3 个为 docs/website。

### (8) 队列

- 4 卡：hostcost（本轮）→ `--long-dataflow-async` 两 boot 首读 → 交还生产；
- dev：ptq 臂的 needle/prime/park/live 完成后用 `eval/tqverdict.py` 出裁决表；
- 待申请窗口：4 卡 `tqperf4.sh`（tier-TQ 性能配对 + split 探针）、6 卡 `eval/ruler6c.sh`。


## §60.19（2026-12-13）让路预算的两点定价（无帽 / cap_ms=900）、三臂两因子分解、三处测量完整性缺陷

### (1) 生产配置事实：让路预算确实是开着的

`lane.env` 里同一变量被后写的行覆盖（132/171/194/200 四行都是 `LEGION_DECODE_WALL_SHARE`），
有效值取自两个 boot 的 `bootlog/*.bootenv` 快照（生产 08:29 boot、a4 base11 08:40 boot，二者一致）：

```
LEGION_DECODE_WALL_SHARE=90        LEGION_DECODE_WALL_MIN_ROWS=1
LEGION_DECODE_WALL_COLD_MIN_TOKENS=16384      # 226 行覆盖 202 行的 65536
LEGION_DECODE_WALL_CAP_MS                      # 未设 ⇒ 0 ⇒ 单步轮次预算无上界
```

即 S82 的冷门与 S71 的行门都处在"最宽松"那一侧，且没有绝对上帽。这一条以前只是推断，
现在有 bootenv 归档做实证。

### (2) 两道门的源码位置不同，语义也不同（把"lend 是唯一病根"改窄）

- **管道轮转窗**：`src/engine/lm/pipe.rs:258`
  `let can = prefilling.is_empty() && !self.lent && self.exec.can_pipe();`
  ⇒ 判据是三项合取，**冷 prefill 在场本身就否决轮转窗**，不需要 lend 参与。此前把聚合塌方
  完全归因于 `lend` 是不准确的：lend 只是三个否决项之一。
- **让路预算**：`src/engine/lm.rs:8668` 的 guard 是
  `if prefilling.is_empty() || decoding.is_empty() { return }`，之后
  `share > 0 && rows >= min_rows && cold_ok` 才 grant，预算
  `min(step_ms × share/(100−share), cap_ms × rows)`（`lm.rs:12287`）。
  两件事是不同机制：轮转窗是"同一窗里多行一起解码"，让路预算是"prompt 步之间插纯解码轮"。

### (3) 新夹具 `eval/wallmix.py`：混合形状定窗测量（第一轮，boot 10:21 之前那次）

**为什么必须新造夹具**：冷风暴尺 `eval/aggarm8.py` 的 warm 阶段用 `max_tokens: 1`（第 68 行），
解码带要等所有 prompt 落定才开始 ⇒ `prefilling` 与 `decoding` 从不同时非空 ⇒ 预算的第一道 guard
直接 return。**所以 `wall_grants=0` 是夹具性质，不是生产结论**——§60.16(5) 的"我们的形状不可达"
在此撤销。

**形状**：2 条已驻留的 65 536-token 解码行（每轮前用 `max_tokens:1` 复活，落在 box 之外）
+ 2 条 131 072-token 冷 prompt（box 开始后 2 s 进入），box=240 s，同一 boot 内用
`LEGION_DECODE_WALL_SHARE_FILE`（`lm.rs:12208`，逐步读取）交替写 0/90/0/90。

**第一轮读数**（`f5/wallmix/`，paired median）

| 量 | share=0 | share=90 | 变化 |
| --- | --- | --- | --- |
| 解码 credit | 9.04 /s | 20.60 /s | **+127.9 %** |
| prefill 权重字节 | 78 211 Mb/s | 8 312 Mb/s | **−89.4 %** |
| decode 权重字节 | 38 404 Mb/s | 59 940 Mb/s | +56.1 % |
| prefill+decode 权重字节 | 116 615 Mb/s | 68 252 Mb/s | **−41.5 %** |
| 墙账本 | grants 0 / blocked 0 | grants 3 / rounds 1 525 / ms 214 s | 预算确实在花 |

armed 两轮高度可复现（credits 20.83 与 20.38；prefill 字节速率 8 311.6 与 8 312.0；
grants 3/3；rounds 1 537/1 513）。unarmed 两轮差 8 倍（16.15 与 1.93），原因已定位：第一轮两条冷
prompt 在 88 s 与 182 s 落地，box 尾部 57 s 退化成纯解码窗，所以那是**两种形状的时间平均**，
不是同一形状的两个测量。

**裁决**

1. 机制可达，且**不是吞吐杠杆而是时间重分配**：预算把 prompt 步之间全部塞成纯解码轮
   （240 s 的 box 里花了 214 s 在轮次上），prefill 的权重字节速率掉到 1/9.4，box 总搬运量掉 41.5 %。
2. 单轮 grant 的量级：3 次 grant 花掉 214 s ⇒ **一次 grant ≈ 71 s**；配 7.9 s 的 prompt 步，
   正是 `share/(100−share) = 9` 倍。无帽 ⇒ 一个错形状的步骤成本无上界，这正是
   `decode_wall_cap_ms` 注释里写的担忧（"2.8 s 的次尾步在 share=90 下买到 25 s"）。
3. 因此生产侧 `MIN_ROWS=1` 是明确的可疑设置：代码注释自证两行形状曾被拖 8.2 s→34.5 s（S71），
   `lane.env` 第 186 行曾定 8、第 201 行改 1。为定这个值跑的第二轮阶梯
   （`f5/wallmix2/`，share 0/45/0/90/0/20）被 (6) 第 3 条的读数器缺陷整轮作废，
   **`MIN_ROWS` 至今没有配对读数**；第一个可用的是 (4) 的有帽轮。

### (4) 第三轮：给预算加上帽（`LEGION_DECODE_WALL_CAP_MS=900`），并把 box 改成落地驱动

两处改动使这一轮与上一轮不同：

- **box 的结束条件**（`d7f788d`）：一轮在"全部冷 prompt 落地"或"box 上限到达"任一成立时结束，
  并分别记 `box_capped` 与 `drain_s`。上一轮 240 s 的 box 里，尾部有 57 s 已经退化成纯解码窗，
  两臂实际测的是两种形状的时间平均；改成落地驱动以后，"没落地"与"被帽截断"在账本上可分。
- **绝对上帽**（`ce681fa`）：`decode_wall_cap_ms` 是 OnceLock（`src/engine/lm.rs:12270`），
  所以它是 boot 属性而非轮次属性 ⇒ 定价必须单独起一个 boot，与无帽轮不可共享进程。
  预算式 `min(step_ms × share/(100−share), cap_ms × rows)`（`lm.rs:12287`）里的第二项就是它。
**形状**：2 × 65 536 常驻解码行（每轮前 `max_tokens:1` 复活）+ 2 × 131 072 冷 prompt（box +2 s 进入），
arms 0,90,0,90，`cap_ms=900`，boot 11:56:58（`f5/wallmix3b/`）。冷行全部真实落地（`cold 2/0`），
所以 **prompt 币种（`pp tok/s`）在这一轮才第一次可用**——(6) 第 3 条记了为什么上一轮作废。

paired read（2 个 unarmed 轮的中位 vs 2 个 armed 轮的中位）：

| 量 | share=0 | share=90（cap 900） | 变化 |
| --- | --- | --- | --- |
| round wall | 208.0 s | 289.5 s | +39.2 % |
| decode credits | **0.99 /s** | **5.11 /s** | **+416.2 %** |
| per-row decode | 0.49 / 0.51 | 2.59 / 2.52 | ×5.3 / ×4.9 |
| prefill 权重字节 | 91 622 Mb/s | 64 901 Mb/s | −29.2 % |
| decode 权重字节 | 1 322 Mb/s | 14 045 Mb/s | +962.7 % |
| prefill+decode 权重字节 | 92 944 Mb/s | 78 946 Mb/s | **−15.1 %** |
| 冷 prompt 速率 | 1 259.2 tok/s | 891.5 tok/s | −29.2 % |
| 墙账本 | g 0 / r 0 / ms 0 / blk 0 | **g 29 / r 413.5 / ms 54 815 / blk 3** | 帽按预算生效 |

**帽被逐字验证**：54 815 ms ÷ 29 grants = **1 890 ms/grant**，而 `cap_ms × rows = 1 800 ms`，
超出 90 ms ≈ 一个引擎轮（本轮纯解码轮均长 132.6 ms）⇒ 预算在轮粒度上被兑现，上界来自 cap_ms
而非 `step_ms × share/(100−share)`（后者对本轮 ~8 s 的 prompt 步给出 72 s，正是无帽轮的观测）。

**可复现性**：armed 两轮几乎同值（credits 5.14 / 5.08，grants 29/29，ms 54 933/54 697，
prefill 65 229/64 573）；unarmed 两轮 1.25 / 0.73 差 1.7 倍，box 183/233 s、pp 1409/1109 随之漂移
⇒ 同一 boot 内混合形状本身仍在漂，配对必须取中位、不接受单样本。`wall_max_rows` 是仪表值不是计数器：
round 1 delta=2 表示首次出现双行 grant，round 2/3 delta=0 只表示未刷新历史最大值，不是退化。

**占空比分解（这才是可用的模型）**：把 grant 内的速率与 grant 的时间占比分开——

- grant 内：1 479 credits ÷ 54.9 s = **27.0 tok/s**（2 条深行同窗，≈单流深窗满速 30 的 90 %）；
- 占空比：54.8 s ÷ 289.5 s = **18.9 %**；其余 81.1 % 两条深行仍是 rider，合计 ≈ 0.99 /s；
- 于是 `credits/s ≈ duty × 27 + (1 − duty) × ~1`，取 duty=18.9 % 预测 5.90 /s，实测 5.11 /s
  （差值来自 rider 段在 prompt 步内更饿）。

**两点已把这个旋钮的两端都测到**：无帽 duty≈0.89（214 s ÷ 240 s box）→ credits ×2.3、
prefill 字节 −89.4 %、单次 grant 71 s；cap 900 duty=0.19 → credits ×5.2、pp −29.2 %。
中间任意 duty 由 `cap_ms × rows ÷ prompt 步长` 线性调出。**注意 (3) 的第一轮读数要按此重读**：
那是定长 box，尾部 57 s 已是纯解码窗，×2.3 里混进了"prompt 落地之后"的快速段。

**裁决：这不是吞吐机制。** 以"总搬运 token 数"为唯一尺度，armed 更差——
(262 144 + 1 479) ÷ 289.5 s = 910 tok/s vs (262 144 + 206) ÷ 208 s = 1 261 tok/s，**−27.8 %**。
`LEGION_DECODE_WALL_*` 的实质是**在 prompt 步与解码步之间分配墙钟的优先级旋钮**：
它的甜点由 SLA（新请求 TTFT/落地时长 vs 已驻留流的 tg）决定，不由硬件决定；
开帽把已驻留深行从 0.99 抬到 5.11 /s，代价是冷入落地 208 → 289.5 s。

**它替代不了层 2**：grant 内只有 27 tok/s（2 行），离批处理应有的量级仍有距离；
且 grant 的形态是"把 prompt 步之间挖空"，不是"让 prompt 步里也能带解码行"。
轮转窗（`src/engine/lm/pipe.rs:259` 的
`prefilling.is_empty() && !self.lent && self.exec.can_pipe()`）才是移动 27、而不是移动 18.9 % 的那把刀。

### (5) 三臂配置票：`--long-dataflow-async` 与 `--no-expert-cache-fill-prompt-room`

4 卡生产形状、`bin-coinit`、每臂一个 boot、`aggarm8` 的 4 × 262 144 冷入（`f5/async4/`）：

| 臂 | 冷 prefill 中位速率 | MB/token | GB/s | C1 解码 | warm wall |
| --- | --- | --- | --- | --- | --- |
| base11 | 758 tok/s | 109.45 | 78.8 | 33.45 | 730.6 s |
| async24 | 824 tok/s | 109.46 | 86.7 | 34.77 | 686.5 s |
| fill34 | 830 tok/s | 109.46 | 87.3 | 32.97 | 680.3 s |

- **两因子分解的关键读数**：`MB/token` 三臂相同（109.46 ± 0.01）⇒ 每 token 要流的权重字节没变，
  即专家驻留/容量调度项未被触动；全部差异都在 `GB/s`（达成速率）这一侧。若只报商（tok/s），
  会看不出这一点。
- **质量门**：`det` ×3 × 3 臂共 9 次，6 条答案哈希跨臂逐位相同
  （`e523274d… cd6edae3… b8127a16… c69f819b… bdedced3… 5309bdcf…`）⇒ 两票自述的 bitwise 中性成立。
- **但归因被 boot 序污染**：base11 是序列里最早的 boot（08:40），两个实验臂在其后（09:00、09:17），
  本机同夹具 boot 间漂移 ±15 %。两臂相对 base 的 +8.7 % / +9.5 % 与"较晚的 boot"这一次序效应不可分。
  **处理**：本轮不下采纳结论，改跑交替序 `A4_ARMS="base: async:--long-dataflow-async
  async:--long-dataflow-async base:"`（4 boot 夹逼）后再定。这一条同时说明 §60.18(3) 的
  两因子分解本身可用，但臂序必须交替。

### (6) 测量完整性缺陷（三处，都已修）

1. **`LEGION_LOGD` 泄漏**：`eval/async4.sh` 为测量 boot `export LEGION_LOGD=logs-a4`，
   结尾 `bash eval/wprod.sh restore` 继承了它 ⇒ 交还后的生产进程把日志写进 `logs-a4/`。
   而"生产是否静默"的判据 `r5()` tail 的是 `logs/legion-4-*.log`，该文件被冻结在最后一次测量 boot
   ⇒ 之后任何"静默"读数恒为真，**保护尺子的机制失效**。已在两脚本里对 restore 子进程
   `env -u LEGION_LOGD`（`196e2e7`），并把当前生产进程落回 `logs/`（09:34 与 10:20 两次交还实证）。
2. **取消只在下一个 token 生效**：夹具原本用 `Event` + `join(timeout)` 结束一行，而阻塞在 socket 读
   上的线程看不见 Event ⇒ 被"取消"的 prompt 实际仍占着引擎窗口直到自己跑完，污染后续臂。
   改为 `http.client` 显式关闭连接（引擎侧 `src/engine/lm.rs:12698` 把连接关闭读作 Cancelled，
   `:12712` 立刻释放该序列），并在 box 关闭后 10 s 复读 `running/waiting` 作为"窗口已排空"的证据
   （`752584a`）。同一提交还把 usage 加进流（`stream_options.include_usage`，
   `src/api/openai/chat.rs:38` 支持），使被 box 截断的 prompt 仍能报出 `prompt_tokens`。

3. **分块传输把读超时误报成协议错误**（`aaa5383`，本轮新发现，影响面最大）：
   `http.client` 的 chunked-transfer reader 在 socket 超时上抛 `IncompleteRead`/`RemoteDisconnected`
   而不是 `socket.timeout`。axum 的 SSE 一律 `Transfer-Encoding: chunked`，而深 prompt 在 prefill
   期间零字节输出，于是"连接活着、暂时没字节"与"连接坏了"无法区分。实测后果：11:34 boot 的
   4 条 131 072-token 冷行**全部**在轮询超时那一刻被判失败（`over=20.1 s`、box 恒 21.0 s、
   5 次 `cold_dropped`），900 s 的形状只跑了 21 s，**整轮 prompt 币种作废**。
   - 隔离：本地对同一端点分别以 chunked / 非 chunked 计时，前者在超时点抛异常、后者返回空读。
   - 修法：夹具不再用 `http.client`，改裸 socket + `select` + 自研 chunk 解码，`readline` 返回
     `None` 表示"仍活、暂无字节"，只有终止 chunk（`0\r\n\r\n`）或连接关闭才结束一行。
   - 同步改 mock：旧 mock 不分块，导致夹具**在 mock 上全绿、在引擎上崩**。stand-in 不分块就失去了
     存在意义，故 `eval/wmmock.py` 也改为分块 SSE 输出。
   - 两路冒烟判据（`/tmp/wm-smoke/`，mock 冷行 6 s）：`WM_READ_TOUT=1`（远小于 6 s）时必须
     `cold 1/0`（全部落地、零失败）——实测三臂逐位复现；`WM_BOX=3`（小于 6 s）时必须 `CAPPED`
     且 `cold 0/1`、`drain_s` 记账——实测 box 3.0 s、drain 5.0 s、running/waiting 归零。

### (7) 面板与账本（已上线，两树同步）

- `34d262f`：Monitoring 增加"解码步墙账本"——boot 累计 + 窗口斜率 + 该 boot 实际生效的门限
  （share/min_rows/cold/cap 取自 `/proc/<pid>/environ`，TTL 30 s）。加它的唯一理由是 §60.16(5)
  那个歧义：`grants=0 && blocked=0`（形状从未同时出现 prompt 行与解码行）与
  `grants=0 && blocked>0`（出现过、被冷门拒绝）在页面上必须可分，否则 bench 车道上定档的参数
  在真实流量上不可审计。
- `fcea23a`：host RAM 图按内核可确证的类别拆块，无法归因的部分只画形状不写名字
  （内核没有说它是什么）。

### (8) lend 窗口的实际体量（`2853fc2` `eval/refillwin.py`）

71 个 lend 周期：away 中位 7.2 s、p90 128.7 s、覆盖 boot 跨度 2.1 %；lend 期间完成解码的 78 条请求
中位 **33.7 tok/s**（≈单流满速）。⇒ **聚合损失不在 lend 窗内部**，而在其余流根本没进窗。
回填时长在 INFO 级不可观测（0 条 `ranked refill`），该臂要到 debug 级才能定标。

## §60.20 预注册：4 行 grant 的判别实验（pass 4，boot 12:23:18，`f5/wallmix4/`）

**为什么做这一轮**：`src/engine/lm.rs:8655-8700` 已核实 grant 覆盖窗内**全部**解码行
（guard 之后直接 `let rows = decoding.len();`，:8673），预算第二项 `cap_ms × rows` 随行数线性放大。
§60.19(4) 只测到 2 行，因此"duty 移动"与"批处理移动"两种解释在该数据下**不可分**——
2 行时二者对 credits/s 的预测值几乎相同。4 行是分离它们的最小形状。

**形状**：4 × 65 536 常驻解码行 + 2 × 131 072 冷 prompt = 524 288 token，
恰等于 `--resident-window-budget`；`cap_ms=900`，arms 0,90,0,90，box=900 s，同一 boot 内交替。

**先写死的两个假设（in-grant 聚合速率 = Δcredits ÷ Δgrant_ms）**

- **H1 串行轮（"没批"）**：in-grant 聚合 ≈ 27 tok/s，与行数无关 ⇒ 纯解码轮内部仍是逐行推进，
  grant 只移动占空比、不移动天花板。推论：4 行时每行 in-grant 速率 ≈ 6.8 tok/s，
  且 credits/s ≈ duty × 27 + (1−duty) × rider，duty 由 `29 × 3 600 ms ÷ round wall` 给出（≈ 27 %）。
  ⇒ 该旋钮对 C4 聚合不可乘算，层 2（`src/engine/lm/pipe.rs:259` 轮转窗）是唯一把手。
- **H2 真批处理**：in-grant 聚合 ≈ 13.5 × 4 = 54 tok/s（权重流读在批内共享）⇒ grant 确实在批，
  之前 27 是"2 行共享一次权重流"的一半而非串行。⇒ 采纳路径改为向上重定 `cap_ms`，
  层 2 降级为非必需。

**判据（不接受单样本；armed 两轮取中位）**

1. `wall_max_rows` = 4（否则窗从未形成 4 行，本轮作废）。
2. ms/grant ≈ `cap_ms × 4` = 3 600 ms + 一个轮（纯解码轮均长由本轮 `rounds/ms` 反解，
   §60.19(4) 的 2 行值是 132.6 ms）。
3. in-grant 聚合速率：< 35 tok/s 判 H1，> 45 tok/s 判 H2，之间判"部分共享"并报行数标度指数
   `log(A_4/A_2)/log 2`。
4. 冷 prompt 币种：armed 相对 unarmed 的 `pp tok/s` 下降幅度（§60.19(4) 为 −29.2 %），
   以及 `(prompt tokens + credits) ÷ round wall` 的总搬运量是否仍为负（H1/H2 都预期为负）。

**同时挂账**：本轮结束前不改 `lane.env`；生产继续跑无帽（`CAP_MS` 未设）一侧，
直到该旋钮的 SLA 甜点被定出来为止。

### (0) 轮未落地的源码补读：让路轮本来就是整窗批处理步（推翻"没批"这个说法）

pass 4 启动后（12:24）把 `wall_rounds` 读完，事实与 §60.19(4) 末尾的推测不符：

- `src/engine/lm.rs:10430-10453`：`while rounds < DECODE_WALL_ROUNDS && left > 0` 内部调
  `self.step(decoding, &mut Vec::new())`，即**把窗内全部解码行放进同一个整窗步**，
  只是把 `prefilling` 传空。`DECODE_WALL_ROUNDS = 2048`（`:12282`）远未触及
  （§60.19(4) 是 413.5 rounds ÷ 29 grants ≈ **14.3 轮/grant**）。
- 因此"2 行 in-grant 27 tok/s"不是"两条行排队"，而是**批处理步的速率**：
  轮均 132.6 ms、每行每轮 ≈ 1.8 token（含 MTP 接受）⇒ 2 行 × 13.5 = 27。
- 同理，prompt 步里解码行**也在推进**（`step_piped` 的 `can` 为假时落回
  `self.step(decoding, prefilling)`，`src/engine/lm/pipe.rs:283-290`），只是每步每个固定一次
  （+MTP）。所以深窗并发塌到 0.6-2 tok/s 的机制是
  **`每步前进次数 ÷ 步墙钟`**，其中步墙钟被 131 072-token 冷 chunk 拉到 ~7-8 s；
  不是"批了但批得慢"，也不是"根本没批"，而是**批了、但整窗每步只采样一次**。

**这把层 2 的靶点从"窗内批处理"改到"每单位墙钟的采样次数"**，三条独立把手随之重排：

1. **缩短 prompt 步**（配置级，已在测）：`--prefill-slots`、`--long-pipeline-micro`、
   `--long-dataflow-async` 都直接减小分母，收益按行数乘算。
2. **让 grant 的轮更便宜/更多**（已定价）：`cap_ms × rows` 的线性项就是它，duty 是乘数。
3. **每 token 前进多步**（MTP，已开）：`--spec-k` 与深窗接受率的乘数。

轮转窗（`pipe.rs:259` 三项合取）**不再是聚合乘算的必要条件**，它的真实作用是
把整窗步切成子步（4 组 ⇒ 同一墙钟内每行 4 次采样机会），属于第 1 条的一种实现形态。

**对预注册假设的影响**：H1/H2 的判据不变（都是实测量），但读码把先验移向 H2——
若 4 行的轮均时长仍 ≈ 132-180 ms，则 in-grant 聚合应 ≈ 54 tok/s，该旋钮是真吞吐杠杆。

### (1) 读数（boot 12:23:18，`f5/wallmix4/`，`same=0`）

| 轮 | share | box s | credits (/s) | 每行 tok/s | grants / rounds / ms | ms/grant | 轮均 ms | in-grant tok/s | duty | pp tok/s | 总搬运 tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 224.0 | 437 (1.95) | .49/.49/.51/.47 | 0/0/0 | — | — | — | 0 | 1 154.3 | 1 172.2 |
| 1 | 90 | 354.0 | 2 541 (7.18) | 1.87/1.84/1.67/1.80 | 30/346/112 573 | **3 752** | **325.4** | **22.6** | 31.8 % | 729.1 | 747.9 |
| 2 | 0 | 238.0 | 261 (1.10) | .27/.27/.26/.29 | 0/0/0 | — | — | — | 0 | 1 085.3 | 1 102.5 |
| 3 | 90 | 294.0 | 1 334 (4.54) | 2.02/.84/.75/.93 | 29/317/58 414 | 2 014 | 184.3 | **22.8** | 19.9 % | 879.0 | 896.2 |

配对中位（脚本自动）：box 231.0→324.0（+40.3 %）、credits 1.52→5.86 /s（**+284.3 %**）、
prefill 字节 81 674→58 675 Mb/s（−28.2 %）、decode 字节 947→11 227 Mb/s（+1 086 %）、
冷 pp 1 119.8→804.0（−28.2 %）、总字节 −15.4 %。

预注册判据逐条：

1. `wall_max_rows` = **4**（`counters.txt`），且 `/metrics` 累计 `wall_max_budget_ms=3 600`
   = `cap_ms × rows` ⇒ **4 行窗确实形成过，帽按行数线性放大**。判据 1 通过。
2. 轮 1 的 ms/grant = 3 752 ≈ 3 600 + 一个 184 ms 轮 ⇒ 预算在轮粒度兑现（与 §60.19(4) 的
   2 行 1 890 ≈ 1 800 + 132.6 ms 同形态）。判据 2 通过。
   轮 3 只有 2 014 ms/grant，原因是该轮 4 行里有 3 行的 TTFT 为 149-169 s
   （准入排队，见 (3)），窗大部分时间只有 1-2 行 ⇒ 预算的第二项随**当前**行数走，不是历史最大值。
3. **in-grant 聚合 = 22.6 与 22.8 tok/s**（同 boot 两轮，复现到 1 %）
   ⇒ 判在 H1 一侧（< 35）。2 行时的 27.0 来自另一个 boot（±15 % 漂移），
   所以只能说"行数翻倍**没有带来任何乘算**"，不能说精确衰减 16 %。

### (2) 分解：为什么"批了"却不乘算

轮均时长随行数：1 行（单流深窗 30 tok/s、每轮 1.8 token ⇒ 反解 ≈ 60 ms）→ 2 行 132.6 ms
→ 4 行 325.4 ms，即**每加一行约 +88~96 ms**，而每行每轮的 token 数不变（1.79→1.84）。
用 `ms ≈ a + b·rows` 拟合，截距 a 落在 0 附近甚至为负 ⇒ **一个解码轮里没有可共享的固定成本**。

机制上这是 MoE 的必然：轮的成本 = 本轮各行的**路由专家并集**的字节 + 各行自己的 KV gather。
异源语料 ⇒ 每行激活自己的 top-k，并集 ≈ 求和 ⇒ 字节随行数线性 ⇒ 时间随行数线性。
（姊妹结论在 Strata §54 也出现过：每加一行 +18~40 µs/row 的打分边际，同源时才有共享。）

所以"深窗聚合上不去"的完整因果链是三层，不是以前写的两层：

1. prompt 步里每行每步只前进一次（+MTP），步墙钟被冷 chunk 拉到 ~8 s ⇒ 每行 0.3-0.5 tok/s；
2. 让路预算能把这些行**同时**塞进整窗解码轮（已证实：`wall_rounds` 传空 `prefilling`
   调 `self.step(decoding, ...)`，(0) 节），但
3. 轮内**无共享红利**（本轮实测），所以预算买到的只是 duty，不是每 token 的字节 ⇒
   §60.19 的"总搬运 −27.8 %"结论在 4 行处复现（本轮 −27.7 %）。

### (3) 一个新暴露的次生问题：准入排队把窗打散

轮 3 三行的 TTFT = 158.7 / 169.0 / 149.1 s（轮 1 为 2.8-24.9 s，轮 0/2 为 0.7-2.8 s）。
形状是 4×65 536 + 2×131 072 = 524 288，**正好等于** `--resident-window-budget`，
即该形状处在预算的临界点上，任何一次 KV 未就位都会把后进入的行挤到窗外面，
于是 grant 的 `rows` 项变小、预算自己缩水。**这是"预算临界 + 帽随行数"两条相乘的自锁**：
越是需要 grant 的时刻（行多、都在冷），grant 越小。
生产侧含义：把预算定在恰好等于满窗总和是危险配置，应留出可容纳全部解码行的余量。

### (4) 裁决与下一步（pass 5 已在跑）

- **该旋钮的定性不变**：`LEGION_DECODE_WALL_*` 是 prompt 步与解码步之间的墙钟优先级旋钮，
  两端都已定价（无帽 duty≈0.89 / cap 900 duty 0.20-0.32），聚合口径下 −27.8 %。
- **层 2 的靶点改写**：不再是"让窗批起来"（它已经批了），而是
  **"降低每行的轮内字节"**。两条候选，均可测：
  (a) **提高窗内路由重叠**（同源 / 按专家热度共同调度 / per-seq 分区后共享）；
  (b) **提高专家常驻率**（NVFP4 −12 % 字节、`--trim-stage-weights`、loop-aware 驻留加权），
      常驻够高时并集不再需要流式搬运，a 的斜率才会被压平。
- **pass 5**（boot 12:52:12，`f5/wallmix5/`，`WM_SAME=1`，其余形状与 pass 4 逐字相同）
  就是 (a) 的**上界实验**：4 条解码行读同一份语料、greedy ⇒ 每步路由到同一批专家。
  判据用 in-grant 聚合速率，不需要同 boot 配对——预期效应是 ×2~×4，远大于 ±15 % 漂移。
  - 若 in-grant ≳ 45 tok/s 且轮均 ms 明显低于 325：轮内确有可摊销成分，
    二开枪 = **每轮按专家并集取一次 + 跨行共享 gather**（按重叠度共同排窗）。
  - 若 in-grant 仍 ≈ 23：per-row 流式是结构性的，聚合天花板只能靠 (b) 抬常驻，
    窗内共享这条路结案。
- 运维记录：本轮用 `WM_FORCE=1` 跳过 `r5` 自守卫——12:51:55 读到的 req5m=3 是
  **12:47:53 交还 boot 自身的校准探针**（`completion_tokens=1`、prompt 1024/256/128），
  非用户流量；判据本身没有失效，只是交还后 5 分钟内必然自触发。
  该情形应改判据为"排除 boot 校准探针后的 req5m"，记为待办。

## §60.21（2026-12-13 13:06-13:10）一次自伤测量：两条臂抢同一车道，pass 5 / pass 6 双双作废

**发生了什么**（时间线以两份 `bill.txt` 与 `ps` 快照为准）

| 时刻 | 事件 |
| --- | --- |
| 12:23:18 | pass 4 起 boot（`f5/wallmix4/`，4 行异源），12:47:53 正常交还 → **该轮数据有效**，见 §60.20 |
| 12:52:12 | pass 5 起 boot（`f5/wallmix5/`，`same=1` 同源 4 行） |
| 13:06:16 | **我在 pass 5 仍在测量时启动 pass 6**（`f5/wallmix6/`，浅行 8192），其 `legion-lane.sh 4 restart` 把引擎换掉 |
| 13:06:21 | pass 5 第 4 轮 `ConnectionRefused` → `fixture ERR`，并进入它自己的收尾路径 |
| 13:08:36 | 我发现后按显式 PID 杀掉 pass 5 的脚本，此时它已经执行过 `$LANE 4 stop` |
| 13:09:10 | pass 6 第 1 轮 `ConnectionRefused` → `fixture ERR`（被 pass 5 的收尾 stop 打死） |

**两轮的损失**

- pass 5：拿到 3 轮（`same=1`），缺第二个 armed 轮 ⇒ 按既有纪律（高并发档不允许单样本）**不作采纳**。
  可用残值：同源单一 armed 轮的 in-grant = 1 572 credits ÷ 57.856 s = **27.2 tok/s**、
  轮均 133.9 ms、每轮 3.64 token；unarmed 两轮 1.37 / 0.62 /s。
  与 pass 4 的异源 in-grant 中位 22.6 / 22.7 相比是 **+8~20 %**，
  **落在本机 ±15 % boot 漂移之内 ⇒ 既不能宣布同源有红利，也不能宣布无红利**。
- pass 6（浅行判别）：0 轮，全废。

**根因不是运气，是夹具缺一个不变量**：`eval/wallmix3.sh` 与 `eval/async4.sh` 都会
`$LANE 4 restart`（抢占整条车道的 4 张卡）并在结尾 `restore`，
但**没有任何机制阻止两个 harness 同时存在**。第二个启动时第一个的测量被无声打断；
第一个退出时又把第二个的引擎杀掉并交还生产。生产交还能自愈（13:10:46 `:8090` = 200），
测量不能自愈。

**修法**（`f5556bd`，两脚本各 4 行）：脚本启动即对 `/tmp/legion-lane.lock` 取 `flock -n`，
持锁于 fd 9 直到进程结束（正常退出、报错、被杀都会释放），拿不到锁就 `exit 7` 并说明原因。
这把"车道独占"从操作纪律变成夹具性质。

**顺带记下一条待修判据**：交还后的新 boot 会立刻打出 3 条自身校准探针
（`completion_tokens=1`、prompt 1024/256/128），于是 `r5` 在未来 5 分钟内必然非零，
`WM_FORCE=1` 变成常规而非例外。应把 `r5` 改成"排除 boot 校准探针后的 5 分钟请求数"
（按 `completion_tokens=1` 且 prompt ∈ {128,256,1024} 过滤），
否则这个自守卫在生产频繁重启时会退化成"永远要手动放行"。

**本轮我对外报过的错误数字**：在拿到 pass 5 完整账单之前，我曾引用过
"同源 in-grant 中位 24.5 tok/s / +8 %"这一组数——那是把并发会话的中间态误当成品读数，
**该数不存在**，以本节的 27.2（单样本、不作采纳）为准。

## §60.22（2026-12-13 13:13-13:31）让路轮的每 token 成本：与行数、窗深、路由重叠都无关

四个 boot 把同一件事测了四遍（全部来自各自 `bill.txt` 的 armed 轮；
in-grant = 该轮 credits ÷ 该轮 grant 总毫秒；ms/token 是其倒数）：

| boot | 行数 | 窗深 | 语料 | grants | rounds | ms/grant | **轮均 ms** | **每轮 token** | **in-grant tok/s** | **ms/token** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `f5/wallmix3b` | 2 | 65 536 | 异源 | 29 | 413.5 | 1 890 | 132.6 | 3.58 | 27.0 | 37.0 |
| `f5/wallmix4` r1 | 4 | 65 536 | 异源 | 30 | 346 | 3 752 | 325.4 | 7.35 | 22.6 | 44.3 |
| `f5/wallmix4` r3 | 4 | 65 536 | 异源 | 29 | 317 | 2 014 | 184.3 | 4.21 | 22.8 | 43.8 |
| `f5/wallmix5` r1 | 4 | 65 536 | **同源** | 29 | 432 | 1 995 | 133.9 | 3.64 | 27.2 | 36.8 |
| `f5/wallmixdep` r1 | 4 | **8 192** | 异源 | 29 | 627 | 3 723 | 172.2 | 4.69 | **27.2** | **36.7** |

三条不变量（每条都是单变量替换）：

1. **行数 2→4**：in-grant 27.0 → 22.6/22.8。没有乘算，甚至略降（跨 boot，受 ±15 % 漂移限制，
   只能说"未变好"）。
2. **窗深 8 192→65 536**（同一 boot 内的配对，`f5/wallmixdep`）：in-grant 27.2 vs 22.6，
   ms/token **36.7 vs 44.3**，只差 17 %。**窗深不是每 token 成本的主项**
   ⇒ 之前把"深窗 host 侧 KV 流读"当作聚合矛盾的主嫌疑人，这条被削弱。
3. **路由重叠 0→1**（异源→同源，专家集合完全重合）：in-grant 22.6→27.2（+20 %，跨 boot）
   ⇒ 即便一行都不必额外取权重，聚合也没有变成 ×4。**按专家并集共享取数这条路没有肉**。

**共同形状**：所有 armed 轮的 `ms/grant ≈ cap_ms × rows`（1 890/3 752/2 014/1 995/3 723），
且**每 token 成本稳定在 37-44 ms**，与上面三个变量都无关。

### (1) 这把"聚合上不去"的因由从三条减到两条路径

引擎里有两条解码执行路径，本轮数据把它们分开了：

- **流水线路径**：`stepped = if self.pipeline_groups > 1 { self.step_piped(...) }`，
  但 `step_piped` 的第一行就是
  `let can = prefilling.is_empty() && !self.lent && self.exec.can_pipe();`
  （`src/engine/lm/pipe.rs:259`）⇒ **只要窗里还有 prompt 行，流水线就整体不可达**，
  落回 `self.step(decoding, prefilling)` 的整步单发。
- **让路轮**：`wall_rounds` 直接调 `self.step(decoding, &mut Vec::new())`
  （`src/engine/lm.rs:10444`）⇒ **它绕开流水线，走的是同一发整步**。

于是两件事同时成立：冷风暴期 `can` 恒假（decode 行降级为每步一次采样 ≈ 0.5 tok/s），
而用来补救的 grant 又走同一条不可乘算的整步路径（每 token 37-44 ms，与单流同价）。
**"批了但不共享"不是 kernel 的问题，而是这两条路径都放弃了 `step_piped` 的分组成批。**

### (2) 判别实验（已排队，`eval/wm7.sh`）：纯解码窗

`WM_N_COLD=0` ⇒ 窗里没有 prompt 行 ⇒ `can` 的第一项成立。
两轮同 boot：`N_DEC=4 @ 65 536` 与 `N_DEC=1 @ 65 536`（`f5/wallmix7-4`、`f5/wallmix7-1`）。

- 若 4 行聚合 ≈ 4× 单行（≳ 90 tok/s）⇒ **流水线确实是乘算来源**，
  那么 §60.20/§60.22 全部指向同一个二开：**让 grant 走 `step_piped`**
  （或在 prompt 行在场时保留分组成批），这是唯一能让聚合乘算的把手。
- 若 4 行聚合仍 ≈ 25-30 tok/s ⇒ 流水线在深窗下也不乘算，
  天花板就是每 token 的模型遍历（37-44 ms），
  聚合只能靠**减少每 token 工作量**（层数/常驻/量化）而非任何调度改动，
  §60.20(4) 的两条候选里 (a) 结案，只剩 (b)。

夹具改动（`eval/wallmix.py`）：`WM_DEC_WIN` 支持逐轮深度（同 boot 内配对两个窗深），
`WM_N_COLD=0` 时 box 改为纯计时窗（原先 `all([])` 恒真，第一轮就会 0 s 结束）。

### (3) 更正并补全：§60.22 表格第 2 条的"同 boot 配对"此前取错了数

`f5/wallmixdep` 的第 3 轮（`win=65536`，armed）落地后才第一次拿到**同一进程内**的深度配对：

| 同 boot 轮 | 窗深 | grants | rounds | grant ms | 轮均 ms | 每轮 token | in-grant tok/s | **ms/token** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r1 `win=8192` | 8 192 | 29 | 627 | 107 973 | 172.2 | 4.69 | 27.2 | **36.8** |
| r3 `win=65536` | 65 536 | 30 | 613 | 110 540 | 180.3 | 4.73 | 26.2 | **38.1** |

- 上一版把 65 536 一侧写成 22.6 tok/s / 44.3 ms/token，那是**另一个 boot**（`f5/wallmix4` r1）的数，
  混进"同一 boot 配对"这句话里是错的。
- 用真实配对重算：窗深 8× 变化（8 192 → 65 536）只让让路轮的每 token 成本 **+3.5 %**。
  **深窗的每 token 成本几乎不含窗深项。**
- 同 boot 的 unarmed 侧却相反：`win=8192` 每行 own 0.47-0.54 tok/s，
  `win=65536` 每行 0.17-0.19 tok/s（**×2.8**）。
  ⇒ **窗深影响的是 prompt 步里"搭车一次采样"的价格，不影响纯解码轮的每 token 价格。**
  这条区分决定了两个把手各自该修什么：冷风暴期的聚合归 prompt 步（`--prefill-slots` /
  `--long-pipeline-micro` / 流水线可达性），让路轮的聚合归每 token 的模型遍历。

## §60.23（2026-12-13 13:41-14:03）判别实验落地：流水线窗是聚合的乘算来源，而它在冷风暴期一次都没有成形

§60.22(2) 预注册的判据被第一轮数据满足。两个 boot 用同一夹具（`bin-coinit`、`cap_ms=900`、
`arms=0,0`、`WM_N_COLD=0`、`win=65536`、`box=200 s`），唯一变量是窗里的解码行数：

| boot | 行数 | round 0 聚合 | round 1 聚合 | round 1 每行 | 每 token 的窗时间 |
| --- | --- | --- | --- | --- | --- |
| `f5/wallmix7-1` | 1 | **33.49** | **33.49** | [33.49] | 29.9 ms |
| `f5/wallmix7-4` | 4 | **78.96** | **91.06** | [14.51, 9.94, 36.55, 30.07] | **11.0 ms**（聚合口径） |

- 乘算系数 = 4 行 ÷ 1 行 = **2.36×**（round 0）/ **2.72×**（round 1）。
  判据写的是"≈ 4× 单行（≳ 90 tok/s）"，round 1 达标；纯解码窗的搬运同步涨到
  **336 / 354 Gb/s（≈ 42 / 44 GB/s）**，是 §60.19 整步路径那组 14-17 GB/s 的 2.6×。
- 行数 ×4 只让每行拿到单行时的 68 %（22.77 ÷ 33.49），**每加一行的边际成本 = 单行的 47 %**
  ⇒ 分批是次线性的，"批不动"从来不是 kernel 边际太贵，是根本没批。
- 每行份额不均（36.55 vs 9.94 = 3.7×）：`pipeline_groups 4 / min-group 1` ⇒ 4 组各 1 行
  （`groups_of`，`src/engine/lm/pipe.rs:112`），组内 `rows` 1.6-3.0 是 MTP 的 verify 行，
  不均等来自各行的接受长度差，属于次要靶点（见 (4)）。

### (1) 同一形状在冷风暴里只有 8.4 tok/s：路径分岔是唯一解释

| 同一形状（4 行 × 65 536） | 场景 | 聚合 tok/s | 每 token 窗时间 |
| --- | --- | --- | --- |
| 纯解码窗（无 prompt 行） | `f5/wallmix7-4` r1 | **91.06** | 11.0 ms |
| 2 × 131 072 冷 prompt 在场 | `f5/wallmixdep` r3 | **8.38** | 119.3 ms（整轮）/ 45.1 ms（grant 内） |

`f5/wallmixdep` 的第 3 轮里，让路预算拿到 110 540 ms（346 s 的 32 %）、613 轮、2 901 token
⇒ **grant 内每 token 45.1 ms**；纯解码窗是 **11.0 ms** ⇒ **同一批行、同一个引擎、同一 boot 世代，
grant 路径每 token 贵 4.1×**。

### (2) 窗成形计数：风暴期 `veto_prefilling` 恒正、`formed` 恒零

按 30 s 分桶读两个 boot 的 `decode window formation`（`src/engine/lm/pipe.rs:200-240` 的计费）：

| boot | `max_decoding` | `veto_prefilling` | `formed` | `piped round timing` 行数 |
| --- | --- | --- | --- | --- |
| `f5/wallmix7-4`（纯解码） | 1→4 | 0 | 每桶 1-2，稳态持续 | **2 017** |
| `f5/wallmixdep`（风暴） | **4（全程）** | 每桶 2-7 | 每桶 0-4（只在轮边界） | **19** |

⇒ 4 条解码行**全程在场**，流水线窗在整个风暴期只成形 19 轮（占时 <2 %），
其余全部走 `Worker::step` 整步。整步侧的实测价格也印在同一个日志里：
`decode step timing rows=4 step_ms` 均值 **176.2 ms**（n=78，风暴 boot）
vs 流水线侧 `piped round timing round_ms` 均值 **15.4 / 15.4 / 18.8 ms**（每组每轮，纯解码 boot）。
**每行每步：整步 44.1 ms vs 流水线 15.4-18.8 ms ⇒ ×2.4-2.9**，与 (1) 的 4.1× 同源
（整步还额外背走了同窗 prompt chunk 的时间）。

### (3) 结论与二开枪

1. §60.20(4) 的候选 (a) **成立**：聚合乘算的来源是流水线分组轮，不是每 token 的模型遍历。
   §60.22 那条"每 token 成本 37-44 ms 与一切无关"只描述**整步路径**，不是引擎地板。
2. 地板改由 (1) 的纯解码窗给出：**11.0 ms/token 聚合**（4 行），单行 29.9 ms。
3. 二开第一刀 = **让 grant 轮走流水线**：`wall_rounds`（`src/engine/lm.rs:10430`）里的
   `self.step(decoding, &mut Vec::new())` 换成带 `Pipe` 的 `step_piped` 分支
   （prompt 行在这段预算里本就不被触碰，`can` 的第一项按构造成立）。
   判据：风暴 armed 轮的 in-grant 26.2 → **≥ 60 tok/s**，且 grant 的总墙钟不变（prefill 让路不动）。
4. 这一刀同时是一台**测量仪**：计费器在 `no_prompt` 不成立时从不细看后两项
   （`pipe.rs:209-219` 的顺序是 prefilling → worker_lent → veto），
   所以"深窗 `lend` 是否也在否决流水线"这个挂账问题，只有在 grant 走流水线之后才会显形为
   `veto_lend` / `veto_cache`。若仍恒零 ⇒ 病根确认为 prompt 行在场这一条。
5. 顺序上先 (3) 再动 `pipe.rs:259` 的全局门：后者要让 prompt 步与在飞组共存，
   要同时处理 `lent` 与 `can_pipe` 的 `CacheLent`，风险面大得多；(3) 只在已经"只含解码行"的时间段里换路径。

### (4) 记账

- pass 7 交还生产：**14:03:42 WM handback rc=0 health=200**，新 boot 日志
  `logs/legion-4-20261213-140302.log`。
- 每行份额不均（3.7×）与 `pipeline_mtp_split`（`src/engine/lm.rs:1588`，#765）是下一层细节，
  等 (3) 定档后再敲；本轮不追。

## §60.24（2026-12-13 14:38-15:06）4 卡正式配对：流水线开关在深窗判负，封锁点从 veto_prefilling 精确到 veto_lend

§60.23(3) 把"让 grant 轮走流水线"预注册为二开第一刀，并声明它同时是一台测量仪
（"深窗 `lend` 是否也在否决流水线"只有走到流水线之后才会显形为 `veto_lend`/`veto_cache`）。
本轮在同一台机器上跑了两组配对，判据、形状、时钟都按 §60.23 的预注册执行，结果是：
**浅窗成立、深窗判负，而测量仪显形的否决项是 `veto_lend`，不是预算买法。**

### (1) 两组配对，形状决定成败

| 场景 | 车道/卡 | 形状（同 boot 4 轮 0/1/1/0） | pipe=0 | pipe=1 | Δ | decode 链路 |
|---|---|---|---|---|---|---|
| 浅窗冒烟 | lane2 / GPU 2,5 | 2×16384 + 1×65536 | 13.93 / 14.92 | **18.73 / 18.61** | **+34 %** | 53.7 → 122.3 Gb/s（×2.27） |
| 深窗 A/B | lane4 / GPU 0,1,3,4 | 4×65536 + 2×131072 | 9.41 / 8.66 | 8.76 / 7.54 | −9.8 % | 20.2 → 17.3 Gb/s（无变化） |

浅窗 +34 % 的机制前提，是 `2×16384` 的 KV 不需要借走专家缓存，流水线判据按构造成立；
深窗把这个前提抽掉了。4 卡四轮里 `pipe=1` 的两轮（8.76 / 7.54）与 `pipe=0` 的两轮
（9.41 / 8.66）在 boot 漂移 ±15 % 之内不可区分，故**不能宣称流水线有害，只能判定它在深窗未启用**。
round2 里第 2 行 ttft 181.88 s、0.92 tok/s 的饿死，恰好是"没批"而非"批得慢"的再现。

### (2) 计数器比速率硬：深窗流水线一次都没成形

对 `f5/wallpipe4/wp4.seg.log` 全量 `decode window formation`（208 条）分桶：

- **`formed=0`：208/208，无一例外。**
- 冷 prompt 在场段：`veto_prefilling≥1` 主导（86 条），`piped round timing` 零星；
- 冷 prompt 落地后段：否决项切换为 **`veto_lend≥5` 单独锁死（158 条，`veto_cache=0 veto_shape=0`）**；
- `piped round timing` 全程仅 **14 行**，聚成 5 个时间戳簇（06:42/06:47/06:59），与纯解码 boot 的 2017 行相比可忽略；
- `counters.txt`：`wall_grants=117 wall_rounds=2509 wall_ms=419507 max_rows=4 blocked=10`。

机制在 `src/engine/lm/pipe.rs:259`：`can = prefilling.is_empty() && !self.lent && self.exec.can_pipe()`。
深窗 4×65536 的 KV 在解码稳态持续占用，`self.lent` 恒真 ⇒ `!self.lent` 恒假 ⇒ `step_piped` 每一轮都
fall through 到整步（`wall_rounds_pipe` 的注释即为此形态），于是 `pipe=1` 与 `pipe=0` 走的是同一条整步路径。
冷 prompt 只是把否决项从 `veto_prefilling` 接力给 `veto_lend`——**两者都使 `formed=0`，且 `veto_lend` 是深窗的稳态，不是回填瞬态。**

### (3) 结论

1. **`LEGION_DECODE_WALL_PIPE` 单独不是深窗的答案**。它在浅窗证明的 +34 % 是真实的（乘算来源确为流水线分组轮），
   但其生效前提（深窗不触发 `lend`）在生产满窗形状上不成立。判负，不进生产灰度；开关保留为浅窗诊断工具（默认 off）。
2. **§60.23(3)4 预注册的测量仪达成**：封锁点从 §60.20 的"prompt 行在场"进一步钉到
   "深窗 KV 与专家常驻争抢同一块 VRAM（`veto_lend`）"。这是 KPI 优先级（KV > 专家）的结构性后果，
   即使冷行全部落地，深窗 decode 稳态仍处 `lent` 态，流水线被硬条件 `!self.lent` 挡死。
3. **二开靶面因此收窄、且改向**：§60.23(3)5 里那句"要同时处理 `lent` 与 `can_pipe` 的 `CacheLent`，
   风险面大得多"从"以后再说"变成"必经"。深窗要乘算，不能再绕开 `lend`，只能让流水线容忍"专家不常驻"。

### (4) 下一刀的三个形态（待 4 卡验证，均未动码）

- **形态 A · host-expert 流水线轮（最贴合设计取向）**：把 `pipe.rs:259` 的 `!self.lent` 由硬否决改为
  "允许流水线在专家走 host 读时轮转"，每轮付专家 host 读带宽，但优于整步的 44 ms/token 聚合地板。
  与"用 C2C 高带宽做时空转换、KV 优先驻留"的既有判断同向。锚点：`pipe.rs:259`（can）、
  `pipe.rs:209-219`（veto 顺序）、`lm.rs:7903`（lend 触发）。前置：先用 deepprobe 量出 host-expert 轮的每轮成本，
  确认它 < 整步/4，否则乘算不成立。
- **形态 B · grant 期冻结 lend**：深窗 KV 改走 host-tier 流式、不借专家 VRAM，令 `!self.lent` 在 grant 内可为真。
  风险：KV 装不下 → OOM 或驱逐加剧，需 `--resident-window-budget` 与 kv-host 预算联动核算。
- **形态 C · 热专家 NUMA 冗余（空间换时间）**：热专家在两 NUMA 节点各留一份，降低 lend 深度/频率，
  间接让流水线有可轮转窗口。属 tier 预算改动，与 A 可叠加。

优先级：A 的因果最直接且吃的是本机带宽余量（实测 C2C 仅 roof 的 20-33 %），但其"容忍 CacheLent 的 step_piped"
要过形状缓存与 gather 预算两道门；动手前必须在 4 卡深窗复现"formed>0"这一最小可证伪判据。

### (5) 记账

- 4 卡测量实例：`bin-wallpipe.new`（含 `wall_rounds_pipe`，本 boot `git=172e073`），boot 14:38:22，测绑 127.0.0.1:8097。
- handback **15:06:29 rc=0 health=200**，生产新 boot `logs/legion-4-20261213-150548.log`（`bin-coinit` 不变）。
- bootfacts 归档：`bootlog/legion-4-20261213-143822-wm-wp4-20261213-150528.bootfacts`。
- 结论：本轮**未推翻也未晋升**任何生产 flag；`pipe` 代码作为浅窗诊断工具保留、深窗判负已记录。

### (6) executor 审计：修正 (4) 的形态优先级（不占卡，15:11）

读 `src/model/core/exec/pipe.rs:163-235` 与 `src/engine/lm.rs:10209-10248`，两处推翻 (4) 里"形态 A 最优先"的判断：

1. **本轮 `veto_cache=0` 是短路假象，不是 executor 支持深窗。** `formation_note` 的计数顺序是
   `!no_prompt → prefilling / !no_lend → worker_lent / else → match veto`（`src/engine/lm/pipe.rs:210-221`），
   `self.lent=true` 时**先落 `worker_lent` 分支，根本不查 `pipe_veto()`**；同一步里 `can = prefilling.is_empty()
   && !self.lent && exec.can_pipe()` 又把 `can_pipe()` 短路掉。所以深窗的 executor 流水线能力，本轮**未被测量**。
2. **executor 拒绝 `lent` 态流水线有物理理由，不是保守。** `PipeVeto::CacheLent` 自述"a group's step would
   swap inside the round"；`lend_cache` 仅在 `exec.lend_experts()` 成功后置 `self.lent=true`
   （`src/engine/lm.rs:10217`），即专家 VRAM 此刻确已让给 KV；`pipe_begin()` 又 `decode.clear()` 掉整步的
   graph 与 compute buffer（`src/model/core/exec/pipe.rs:216-224`）。⇒ 在 `lent` 态强行走流水线，每轮的
   gather/compute buffer 与 KV 争同一块已借出的 VRAM，**无处分配**：要么退化回整步，要么撑爆。

**结论：(4) 的优先级反转。** 形态 A（仅软化调度层 `!self.lent`）**判为不可单独成立**，因为调度层的 `self.lent`
与 executor 的 `CacheLent` 是同一事件的两面，只解一面会撞 gather 预算。深窗乘算的前提被重钉为
"**让深窗的 KV 不占专家 VRAM**"，这恰是把本线与冷层线合并到同一根因：

- **omlx 式冷层下沉**（KV host/盘流式）= 形态 B 的正解：把 4×65536 的 KV 从 VRAM 挪走，`self.lent` 不再被置位，
  `!self.lent` 与 `can_pipe()` 自然成立，流水线无需软化任何判据即可成形。
- **NVFP4 省 VRAM 换常驻槽**（−12 % 专家字节 ⇒ 同预算 +13 % 常驻槽）= 降低 lend 触发频率，属缓解非根治。
- **请求池真实 VRAM 预算**（用户既有的调度诉求）= 给 KV 与专家划互不侵占的预算，是 B 的记账前提。

⇒ 下一刀不该再碰 `pipe.rs:259` 的调度判据，而应在**冷层下沉线**上验证"KV 离开 VRAM 后深窗 `formed>0`"这一最小可证伪判据。
形态 C（热专家 NUMA 冗余）仍在，但它是 B 的加速件而非替代件。

### (7) nolend 对照（4 卡，纯配置，15:30-15:40）：证伪"全局免 lend"，确立 VRAM 守恒律

用生产原生二进制 `bin-coinit`（`git=c8b7865`，非本轮 pipe 构建）在 4 卡跑 `--long-prompt-tokens 0`，
形状同 (1) 深窗臂（4×65536 + 2×131072），单臂 share=90。结果不是"formed>0"，而是**更硬的 null**：

- 引擎日志 `step plan cut="room"`（每块 4096 受 room 限），`step timing ... step_ms=7683 decode_rows=0`，
  `pre_exp_host_gb=346.68`——不借专家 VRAM 时 prefill 每块都从 host 反读专家；
- 一条 64065-token prompt 的 prefill 实测 **122.66 s / 75.1 GB/s**（vs lend 态的 ~175-200 GB/s）；
- 四条 65536 解码行**全程卡在 prefill**，`decode window formation` 计数为 0（grant 只发给在 decode 的行），
  故既无 `veto_lend` 也无 `formed`；box 内 `decode_rows>0` 的步仅 1 条。

⇒ 三臂合起来是一条**守恒律**，而非一个可全局拨动的开关：

| 配置 | 深 prefill | 深 decode 流水线 | 净效果 |
|---|---|---|---|
| lend ON（现产） | 快（~175-200 GB/s） | 被 `!self.lent` veto，formed=0 → rider | 聚合 ~8-9（本 boot 实测） |
| lend OFF（全局 0） | 慢（75 GB/s，单条 64K=122 s） | decode 从未开始 → 也 formed=0 | TTFT 灾难，不可用 |
| 浅窗（不触发 lend） | 不涉及 | 流水线成形 | dev +34 %（已证） |

**同一块 VRAM 上，"专家常驻"与"深 prefill 的 KV 落位"互斥**：`lend` 把专家挤出去换 KV 来喂 prefill，
代价是 decode 期专家不在场、流水线起不来；关掉 `lend` 则 KV 无处落、prefill 从 host 反读、慢到 decode 排不上。
所以 (6) 里"KV 离开 VRAM"这条**不能靠全局关 lend 实现**（那样 KV 是被逼去 host 反读、把 prefill 拖死），
只能靠**冷层把 KV 主动、成规模地搬到 host/盘且不反噬 prefill**——即 omlx 式冷缓存/分页，把 KV 与专家常驻
解耦成两块各自够用的账，而不是在 VRAM 内此消彼长。

### (8) 由此定档的下一刀（不是全局 flag，是分带调度）

深窗乘算的可行形态收窄为二选一，且都需要冷层把 KV 体量真正移出常驻预算才成立：

1. **分时免 lend（调度层，轻）**：仅当"本 boot 已无待 prefill 的深冷行、且已有 ≥2 条在 decode 的深流"时，
   临时清 `self.lent` 并允许 `step_piped`；冷行到达前恢复 lend。挂钩现成——`lm.rs:10818` 的 `long` 谓词
   决定何时 lend，可在 grant 入口按"是否还有 prefilling 的深行"反向 gate。风险低、bit 中性（只在纯解码段换路径）。
   判据：4 卡 round2 型稳态段 `formed>0`、in-grant ≥20（现 8-9）。
2. **冷层解耦（结构性，重）**：KV 分页到 host/盘、prefill 与 decode 都不整块占 VRAM，
   则 lend 不再是 prefill 的必要条件、专家得以常驻、流水线自然成形。这是 omlx 线（用户主线）的落点，
   本守恒律给冷层立项补了一条硬约束：**冷层必须同时接住 prefill 的 KV 写与 decode 的 KV 读，否则退化成 (7) 的 75 GB/s**。

本轮不动生产 flag（`--long-prompt-tokens` 保持默认 2048）；`nolend4` 为纯 dev 判负记录。

### (9) 机制收口（代码级，15:45）：storm 是 prefill-bound，不是调度偏置

`restore_cache` 的调用条件就是 `self.lent && prefilling.is_empty()`（`src/engine/lm.rs:8192`），
且 `long` 谓词 `self.can_lend && prefilling.iter().any(left>=min_tokens)`（`src/engine/lm.rs:10818`）。
两式合起来给出本轮全部现象的单因：**`self.lent` 只在"有 prompt 正被读"时held，prefilling 一空即自动 un-lend。**

- storm 形状 6 行全是 ≥2048 的长 prompt（4×65536 + 2×131072 自身也要 prefill），prefill 波次首尾相接，
  `prefilling.is_empty()` 几乎从不成立 → `self.lent` 全程 pinned true → `step_piped` 的 `!self.lent` 恒假 → formed=0。
  这不是"调度器偏向 LIFO"，是"引擎一直在 prefill"这一事实的直接投影。
- 少数 `piped` 行（06:42/47/59，共 14 条）正落在**两波 prefill 之间的 decode 空档**——那一刻 prefilling 空、
  self.lent 已 false，流水线**确实成形并跑到 ~2.3×**。证明流水线本身没问题，问题是 storm 里它拿不到空档。
- 所以 (7) 的 nolend 对照不是"证伪了乘算"，而是"证伪了在不消除 prefill 依赖的前提下乘算"：
  想在 storm 里给 decode 让出专家 VRAM，就得让正在 prefill 的深 prompt 改从 host 反读专家（75 GB/s），
  于是 prefill 把整个 box 占满、decode 排不上——**乘算的前提（prefilling 空）与 storm 的定义（prefilling 永不空）互斥。**

**定论**：4 卡（乃至 6 卡）深窗 storm 的聚合天花板是 **prefill 带宽/算力**决定的，不是 decode 流水线。
`--resident-window-budget` / share / pipe / lend 全在这一层之上，动它们不改 prefill-bound 的事实（与 §60.22
"每 token 成本与行数/窗深无关"、§60.23"乘算只存在于纯解码窗"一致，只是此前没归因到 prefill 占满这一点）。
⇒ 唯一能把 storm 聚合同时抬起来的，是**减少深 prompt 的冷 prefill 本身**：⑥同刻去重（分叉型并发冷入省公共前缀）、
SpecPrefill（砍真·新内容的算力）、以及让 KV 与专家常驻解耦的冷层分页（omlx 线）。纯调度/预算侧的票在 storm 形状下已无肉。

（暖路/纯解码窗的 +34 %、深窗地板 11 ms/token 这些结论不变——它们本就发生在 prefilling 空的时段。
本轮的增量是把"深窗并发聚合"这个具体诉求，从"调度待修"改判为"prefill-bound、归冷层/去重线"。）

### (10) ⑥同刻去重源码审计（只读，无卡，15:46）：re-walk 与登记已在，缺的是同批入队次序

原以为 ⑥ 需要"新增块链登记 + waiting 行准入重跑 chain_run"。读 `src/engine/lm/conv_tier.rs` 发现两者已具备：

- `HydrateTask::plan()` 自述是 "the walk shared by `place()` (re-plan) and `Self::start` (one-shot)"
  （`src/engine/lm/conv_tier.rs:1996-1998`）——即准入/复活会对 tier **重走 `chain_run`**，把 `resumed` 推到
  已登记链的最远处（`chain_run` 逐块查 `tier.block(c).is_some()`，:2012-2018）。
- 注释 :2014-2016 "the chain set is added at enqueue"：一条 prompt 的块链**在入队（admit 进 prefill）时即登记**，
  非 prefill 完成时。故 A 行被 admit → 登记其链；B 行若稍后 `place()` 重计划，`chain_run` 就能看到 A 的链、
  把 B 的 `resumed` 推过公共前缀 → **B 跳过公共前缀的冷 prefill**。跨批去重已成立。

⇒ ⑥ 的真实缺口不是"没有机制"，而是 **同批次序**：现产 `--admit-gather-ms 5`（`serve.rs:1678` 族）把同刻到达的行
拢进同一步一起 admit，于是它们**彼此竞争登记**，谁都没先建成链 → 同批内不去重（各自冷 prefill 公共前缀）。
可动的最小形态：把"同一 gather 内共享前缀的行"串行 admit（先 admit 者登记、后者 `place()` 即省），
或让 admit 时按 tier 已有链重算一次 `resumed` 再决定是否入队——纯调度/记账，bit 上只是"少 prefill 了些已在 tier 的块"，
但改变 batch 形状 ⇒ 仍走三门禁（divprobe/quant_quality/NIAH），1K-token 段不得背书。

量级仍受"分叉型并发冷入"的流量形状支配（本轮 storm 是 4×227K/2×131K 全异源、公共前缀短，去重收益上限低）；
真实 agent 流量的系统前缀若长且共享，⑥ 才是主省。故 ⑥ 排在 SpecPrefill 之后、按流量形状择机。

（本条为只读审计，未动码、未占卡；与 §60.24(9) 的"storm 是 prefill-bound"一致——去重省的是 prefill，不是 decode。）

---

## 61 loop 机制迁移评估（2026-12-13 16:2x CST，只读核码，不占卡）

见 `docs/ac922-loop-migrate.md`。三条修正与结论摘要：

1. **LoopCD 不是保真缺陷**：参照实现 `loopedqwen-next` 在 `loop_cd_omega == 0` 时就不施加
   （`infer_cache.py:1049`、`loop_math.py:518`），在用 bundle 的 manifest 均为 0.0；ω=0.25 是 sushi
   自己的 qwen4 默认（`qwen4_loop.zig:41-43` + `arch/flags.zig:196`）。⇒ 我们从输出同源角度无需跟。
2. **loop 容量税已在码上解决**：`--loop-share-weights` 默认开（`serve.rs:643-650`），省下的常驻量有实测
   （qfn t2 `tensors=452 gib=22.51`、q4 t3 `tensors=904 gib=16.19`），且声明 bit 中性；
   专家热度按 pass 聚合也已成立（记录经 `slot_owner` 落 owner 层，`experts.rs:3859-3865`）。
3. **剩余把手只剩两条**：P0 分组 LoRA 下投影合并（打 §59.33 mixer 税，bit 可保，收益带在 decode 不在 storm）；
   P1 把确定的剩余访问次数进预取前瞻（`victim_ahead`/`plan_ahead` 现靠猜测，Legion 无 `visit_schedule`，0 命中）。
   P2 是把"切深度即整层冷层作废"从副作用变成显式记账（`Signature` 无 loop 字段，隔离靠 `block_bytes` 巧合）。

未核实项已标注：1Cat 的 "−2.12..2.32 ms/轮、100% 无损" 在 `refs/1Cat-vLLM/docs/design/` 下未找到对应数字。

补充（16:3x CST）：§5.1 的共享完整性核对已完成 —— `904 / 452 = 2.000` 精确、两模型核心层数同为 16，
说明每个附加 pass 的骨干张量全部跳过、没有因两岛切分退回自带副本。故"调切分边界换共享"这条假设把手不存在，
评估表首位维持 P0（分组 LoRA 下投影合并）。

§61 修订（16:5x CST，读码续）：**排序的榜首换了，因为病根换了**。
带适配器的投影被六条融合快路整批否决（`src/model/core.rs:2768` joined / `:2948` lmm 链 / `:3206` 量化 /
`:3236` epilogue / `:3361` shared_q8 / `:5648` 融合 router），而适配器只落在附加 pass 的槽上
（`src/model/qwen4/loopq4.rs:166-170`："the reference runs pass 0 with the adapters off"）。
⇒ pass 0 跑完全融合的图、附加 pass 跑未融合的图。每 token 未融合投影数：qfn t2 = 312（含 24 个 router）、
q4 t3 = 416（含 32 个 router）。joined 只在 decode 尺寸生效（`joined.rs:316-318` 的 `1..=MAX_TOKENS`），
所以这笔损失全在 decode 带，与 §60.24 的 storm=prefill-bound 正交。
新榜首 P0 = 让带 LoRA 对的投影重新进入这些快路（共享输入的 A 堆叠成一次下投影，成员累加顺序不变，目标 bitwise），
不动权重字节、不动容量。折叠主干降为 P4：`src/hf/loopq4.rs:792-796` 记录了上游否决它的两条理由
（Q8_0 重量化非 bitwise + 按 pass 复制会回吐 `--loop-share-weights` 已省下的 22.51 / 16.19 GiB）。
详见 `docs/ac922-loop-migrate.md`。

§61 结案（2026-12-13 18:2x CST，loop 迁移程序收口）：
- **P0 已落地并判读**：`lmm_joined_run` 保留适配器成员进 joined 快路（commit `94294f5`，开关
  `LEGION_DEBUG_LORA_JOINED=0|1`）。dev 2 卡双臂三次独立跑输出逐位一致（probe 构建证明开关换图），
  但 2 卡形状下速度收益为噪声级：单流 decode 的未融合投影税 ≈ 0（mmvf 每行一 block，joined 只减
  launch 不减字节）。**本票价值改判为解锁性**：loop 包重新进入行合并类快路，后续按行批处理不再被
  适配器一票否决。详见 `docs/ac922-loop-migrate.md` §2.4。
- **loop 税定档（4 卡，同二进制，两侧无草案）**：C1 31.16 → 17.32（−44.4%），C2 聚合 47.7 → 25.85
  （−45.8%）；C2/C1 乘算比 loop 与非 loop 同构（×1.49 vs ×1.53）⇒ rider/lend 病与 loop 无关，
  loop 是等比例缩。mixer 全回收的理论地板 −25%（层数算术），贴 30% 门沿。**needledeep 在无草案臂
  复现悬崖（1/2）⇒ 病在附加 pass 数值，非 loop64 草案头**。质量事故 + 速度贴门 + 悬崖无解法：
  **loop 维持不进生产，迁移程序按用户"到此为止"条款结案**。重启条件已写死在 §2.6（bundle 侧修深窗
  EOS 偏置 + mixer 按行批处理过三门禁；届时优先 q4a3b t3 重估）。
- 当晚队列（frozen 18:25 起，`f5/night1213.log`）：async4 交替序 4-boot（§60.19(5) 落账）→
  同源 pass 重跑 `wm5b`（§60.21 作废轮补数，形状与 pass 4 逐字、bin-coinit）。r5() 已修
  （`d3f738d`，排除 boot 校准探针），两条腿各自 handback，测毕验 8090=200。

## 62（2026-12-13 18:38-20:15 CST）夜队列：交替序夹逼把 `--long-dataflow-async` 判成空转；同源 leg 补 §60.20 的 (a) 上界

### (1) 两处夹具缺陷（都在 eval 层，`c5fc814`，不动引擎一个字节）

1. **臂计数器被 det 循环踩掉**。`eval/async4.sh` 的臂循环用 `i` 编号，而 `boot()` 内部的确定性门
   写成 `for i in 1 2 3`。第一次 boot 之后 `i` 停在 3，于是第二、第三个臂都叫 `async4`：后一臂的
   `sed -n > "$OUT/$tag.seg.log"` **覆盖了前一臂的 seg log**，脚本末尾按臂名分组的汇总表因此丢了一个
   boot，而且 `arms[0]` 取到按字母序排第一的 `async`，把基线组反当成了对照组。
   - 现场处置：臂 2、臂 3 的 seg log 在 boot 结束时立即另存为 `arm2_async.seglog` /
     `arm3_async.seglog`（后缀故意不匹配 `*.seg.log`，否则会被同一个 glob 再吃进去），判读改用新加的
     `eval/async4tab.py`（臂名→文件显式映射）。
   - 修法：det 循环改用 `k`；开 boot 前断言臂名唯一，重复即 exit 8。
2. **`wallmix3.sh` 的生产静默尺把交还 boot 自己的校准探针算成流量**（§60.21(4) 记的同一件事，当时
   只记了待办）。夜队列靠 `sleep 360` 让探针过期，但 300 s 判据窗只比 360 s 小 60 s，一次拖延就会让
   整条腿白等。已补上 async4.sh 的同款 awk 过滤（排除 `completion_tokens=1`）。

### (2) 四臂读数：`base → async → async → base`，同形状同二进制（`bin-coinit`，4 × 262 144 冷入）

| 臂 | boot 起 | 冷 prefill 中位 | MB/token | GB/s | warm wall | pp 聚合 | C2 聚合 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base1 | 18:38:44 | **835 tok/s** | 109.46 | 87.6 | 676.1 s | 1 541 | 48.37 |
| async4 | 18:56:08 | **829 tok/s** | 109.46 | 86.9 | 681.4 s | 1 529 | 48.93 |
| async4′ | 19:13:30 | **830 tok/s** | 109.46 | 87.2 | 680.5 s | 1 531 | 53.30 |
| base4 | 19:30:52 | **833 tok/s** | 109.46 | 87.7 | 677.5 s | 1 538 | 48.82 |

**逐位次配对**（同一 boot 内四条冷行的到达顺序即位次；这比中位更硬，因为它把"臂"与"位次"分开）：

| 位次 | base1 | async | async′ | MB/token（三臂逐位相等） | GB/s |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 628 | 1 621 | 1 617 | 73.05 | 121 / 120 / 120 |
| 2 | 1 065 | 1 058 | 1 061 | 82.29 | 89 / 88 / 88 |
| 3 | 557 | 551 | 554 | 154.06 | 87 / 86 / 86 |
| 4 | 604 | 599 | 599 | 136.63 | 83 / 83 / 83 |

- 四次 boot 的 `MB/token` 逐位**完全相同**（73.05 / 82.29 / 154.06 / 136.63）⇒ 每 token 要流的权重
  字节没被触动，容量/驻留项不是该旗标的作用面。
- 逐位次差全部落在 −0.4 % ~ −1.1 %（八个样本同号）⇒ 中位 −0.6 %，方向是**轻微负**。
- 质量门：det ×3 × 四臂 = 12 次，6 条答案哈希与 §60.19(5) 同一组（`e523274d… 5309bdcf…`）逐位相同
  ⇒ 该旗标自述的 bitwise 中性成立。

### (3) 裁决：早上的 +9 % 是臂序伪影，该票结案，不进 `lane.env`

§60.19(5) 的三臂是 `base11(08:40) → async24(09:00) → fill34(09:17)`，base 独占最早的 boot 槽；本机
同夹具 boot 间漂移 ±15 %，所以 +8.7 % / +9.5 % 与"较晚的 boot"不可分。夜间把 base 放到两端
（18:38 与 19:30）后，两个 async 臂反而**都低于两个 base 臂**。

C2 聚合不能用作采纳依据：两个 async boot 自己就差 8.9 %（48.93 与 53.30），大于组间差；这与 §60.24
记的高并发档方差 8-9 % 一致。**可复现的尺是冷 prefill 速率（逐位次 sd < 1 %），不是 C2。**

- **判决：`--long-dataflow-async` 在 4 卡冷风暴形状上是空转**（略微为负）。它自述的靶子是"long
  prompts over 3-4 GPUs、同一时刻只一张卡在算"，而本形状的瓶颈是每 token 的权重字节流与专家缓存被
  在飞 KV 挤压（(4)3），不是轮栅栏。不写进生产。
- 方法学结论（写死给后续）：§60.18(3) 的两因子分解可用，但**臂必须交替**；只跑 `base → arm` 的三臂
  表一律视为未定。

### (4) 顺带钉下的三个事实

1. **风暴尺的语料是异源的，因此 ⑥ 从未在这条尺上被测过**。四条冷行 `cached_tokens=0`、整 boot
   `admission: yielding` = **0** 次（三臂皆然）。这不是机制失效：`aggarm8.py` 的四条 prompt 从第一个
   token 起就不同（`make(i)` 每行一个 seed），没有公共前缀可让位。⇒ 已加 `eval/aggfork.py`（同源语料
   版，尺不变），J 系列配对应走它。此前把"⑥ 已定档"当作已验证机制，其证据全部来自 `forkarm.py` 那条
   独立的 fork 尺。
2. **纯冷风暴期流水线窗的封锁位是 `veto_shape`，不是 `veto_lend`**（限定 §60.24 口径的适用范围）。
   三臂的 94-96 条 `decode window formation` 报告里，风暴段一律 `veto_shape=N formed=0
   max_decoding=1`，且 `veto_prefilling=0 veto_lend=0`；prefill 落定后（C2 段）才出现 `formed=1
   max_decoding=2`。含义：`veto_lend` 锁的是"已有 ≥2 条解码行 + prompt 在飞"的混合形状，而在四条行都
   还在 prefill 的纯风暴里**根本没有第二条解码行可配对**。两个封锁点分属两种形状，读到哪一个取决于
   夹具，不能互相顶替。
3. **冷入并发的位次阶梯是新的定量形状**（同一 boot 内，与臂无关）：单行 1 628 tok/s / 73 MB/token /
   121 GB/s → 第 2 行 1 065 / 82 / 89 → 第 3 行 557 / **154** / 87 → 第 4 行 604 / 137 / 83。GB/s 从
   第 2 行起贴在 83-89（达成速率封顶），此后靠**每 token 多流一倍的字节**才换来更慢的速率 ⇒ 冷入并发
   从第 3 条起是超线性亏损，且亏损项是专家缓存被在飞 KV 挤压（MB/token），不是链路带宽。这把
   §60.24(9) 的"storm 是 prefill-bound"进一步定位到"prefill 的第 3 条以后"。

### (5) 同源 leg（`wm5b`，19:54:56-20:15:09，形状与 §60.20 pass 4 逐字，`bin-coinit`，`WM_SAME=1`）

预注册判据沿用 §60.20(4)：in-grant 聚合 **≳ 45 tok/s** ⇒ 轮内有可摊销成分，立票"每轮按专家并集取
一次 + 跨行共享 gather"；**仍 ≈ 23-27** ⇒ per-row 流式是结构性的，窗内共享结案（异源锚点 pass 4 =
22.6 / 22.8）。

| 轮 | share | box s | credits (/s) | grants / rounds / ms | ms/grant | 轮均 ms | in-grant（§60.20 口径） | pp tok/s | 总搬运 Mb/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 170.0 | 231 (1.36) | 0 / 0 / 0 | — | — | — | 1 518.2 | 111 653 |
| 1 | 90 | 290.0 | 1 517 (5.23) | 29 / 428 / 57 671 | 1 989 | 134.8 | **26.3** | 890.6 | 79 122 |
| 2 | 0 | 233.0 | 155 (0.67) | 0 / 0 / 0 | — | — | — | 1 109.6 | 81 716 |
| 3 | 90 | 291.0 | 1 590 (5.46) | 29 / 513 / 57 704 | 1 990 | 112.5 | **27.6** | 888.1 | 81 403 |

配对中位：box 201.5 → 290.5（+44.2 %）、credits 1.02 → 5.35 /s（**+426.6 %**）、prefill 字节
−32.4 %、decode 字节 +1 436 %、总字节 −17.1 %、冷 pp −32.3 %。两次 armed 轮的 in-grant 复现到 5 %。

**判据落点**：同源 = 26.3 / 27.6，异源锚点 = 22.6 / 22.8，同口径 **+18 %**，距"×2~×4"一个量级。
若按 §60.20 的归因把非 grant 时段按 unarmed 速率扣除（轮 1：1 517 − 1.36 × 232 = 1 202 → **20.8**
tok/s；轮 3：1 590 − 0.67 × 233 = 1 434 → **24.9** tok/s），红利缩到 **0 ~ +10 %**。两种算法都落在
预注册判据的"仍 ≈ 23-27"一侧。

**裁决：窗内共享这条路结案。** 把四条解码行换成同一份语料、greedy、同步路由到同一批专家之后，一个
解码轮里仍然拿不出可摊销的固定成本 ⇒ 轮的成本就是各行 top-k 专家并集字节 + 各自 KV gather 之和。
"每轮按专家并集取一次 + 跨行共享 gather"**不立票**：它的前提（轮内有共享成分）被自己的上界实验否掉。
这与 §60.20(2) 的 `ms ≈ a + b·rows`（截距 a ≈ 0）在同源条件下再次一致。

**口径警告（必须记）**：`ms/grant = 1 989 ≈ cap_ms × 2` 而非 `× 4`。armed 轮里三条行的 TTFT 是
147-167 s（准入排队），grant 的大部分时间窗内只有 2 行 ⇒ 预算第二项随**当前**行数走。这是 §60.20(3)
那条自锁（预算临界 + 帽随行数）的复现，也说明本形状从未真正长时间存在"4 行 in-grant"，**同源 leg
读的是 2 行窗**。不影响判据方向（2 行窗若真有共享红利，同源该显出 ×2 量级），但影响绝对值解释。

### (6) 两腿合起来把下一票指到同一处

(4)3 把冷风暴的代价定位在 `MB/token` 随行数翻倍（73 → 154）；(5) 把混合形状轮内的代价定位在"每行
各流自己的字节"。两侧是同一个矛盾：**每 token 要流的权重字节**（容量/驻留项），不是达成带宽
（`GB/s` 早在 83-121 封顶，链路占用 20-33 %）。所以剩下的把手是抬常驻，而不是再改窗形状：

1. **按 slab 读计价的用量记账**（替代按 pick 计价：prompt 行共享专家、生成 token 每 pick 一 slab，
   两者成本不同）。这一条直接改写 `MB/token` 的斜率，且不改数值路径（上游先例自述 greedy id 不变）。
2. **按访问次数加权的驻留**（Strata fork `--loop-expert-weight` 的正确形态 = sushi
   `expert_stream.setVisitSchedule(visit_layers)`；对我们非 loop 的模型即"每层每步的 top-k 命中次数
   进驱逐定价"）。纯调度/记账层，bit 中性。
3. `--trim-stage-weights`（已实测 131K +14 %，非 bit 中性，走三门禁）。

验证尺就用本节的两件套：**逐位次两因子分解**（`eval/async4tab.py`，判据 = 第 3/4 位次的 `MB/token`
从 154/137 压向 82 一档，同时 `GB/s` 不掉）+ 混合形状 in-grant。两把尺都已证明在 ±5 % 内复现。

### (7) 交还与留档

- 19:48:56 async4 腿 handback `rc=0 health=200`；20:15:09 wm5b 腿 handback `rc=0 health=200`；
  `NIGHT1213-DONE 20:15:09`。五臂 boot 全部过 `eval/parchive.sh`（argv + bootenv + bootfacts +
  原始日志）入 `bootlog/`。
- 臂 2/3 的 seg log 因臂名冲突被手动另存为 `arm2_async.seglog` / `arm3_async.seglog`；判读以
  `eval/async4tab.py` 的显式映射为准，`f5/async4/bill.txt` 末尾那份自动表把今早的臂混进了同组
  （`base11` 与夜间 `base1/base4` 同组、基线取到 `async`），**不要引用那份表**。
- `f5/wallmix3/` 被 wm5b 复用（夜队列未设 `WM_OUTDIR`）：pass 1 的 `bill.txt` 与 pass 3 的
  `rounds.json` 已另存为 `bill.pass1.txt` / `rounds.pass3.json`。


## 63（2026-12-13 20:2x-22:08 CST）专家驻留的学习计价口径：长步 tally 绕过了 `--expert-heat-pass-cap`

本轮三件事：把两条 heat 路径的币值差钉到代码行、用一个 18 行的补丁统一它（逐位不变），
并在同一把尺上把"聚合上不去"的病根从外借（lend）改判为**每组只装一条序列**（63.3c/63.7）。
### 63.1 代码事实


两条把路由变成 heat 的路径,币值不同:

- 路由日志路径(`src/residency/experts.rs:3859`):`record_capped(mine, heat_pass_cap)`,即
  `--expert-heat-pass-cap` 在这里生效。生产值 1(`legion-lane.sh:329`)。`record_capped` 对同一
  专家在一个 pass 内的连续 run 取 `min(run, cap)`(`src/residency/policy.rs:405`)。
- 长步 tally 路径:步内 token 数 > `LOG_TOKENS`(256) 时不进日志,而是把该 chunk 前 256 token 的
  选择 one-hot 求和进 `expert_tally`(`src/residency/experts.rs:1542-1551`);`learn_tally`
  (`src/residency/experts.rs:3675`)把这个计数**原样**加进 heat,没有过 cap。

于是同一次"从 host 读一块专家"在两条路径上值不同的 heat:

- decode 步:每专家 +1(= 一次 slab 读)。
- prefill chunk(生产 `--prefill-chunk 4096`):样本 = 256 token × top-k 8 = 2048 pick,摊到该层
  本卡的约 300 个命中专家上 ⇒ 热门专家每 chunk +20~60。

时间维度:`decay = 0.95`/pass(`src/residency/mod.rs:488`),半衰期 ln2/ln(1/0.95) ≈ 13.5 pass。
prefill 期间热门专家的平衡 heat = 增量/(1-decay) ≈ 400~1200;decode 热门专家的平衡上限 =
1/(1-decay) = 20。 crossover 需要 ln(40)/(-ln 0.95) ≈ 73 pass —— 即一次深窗 prefill 结束后,
槽位仍被"提示词专家"占据约 73 个 pass,生成期专家在此期间走 host 读。

持久面:`--expert-profile` 文件在关停时由 `learned_profile()`(`src/residency/experts.rs:5819`)
写出,取的是 `counts`(原始 pick 计数)而非 heat。种子 heat 上界 `PROFILE_SEED = 16
`(`src/residency/profile.rs:50` 按名次线性给)⇒ 种子本身量级小,真正被同一口径污染的是
**每层槽位数分配用的排序**。

上游同状态:`origin/main` 的 `learn_tally` 同样 `add_heat(seen)`(#814 只封了日志路径),不是重复劳动。

### 63.2 补丁


`LayerSlots::add_heat_capped(heat, cap)`(`src/residency/policy.rs`),`learn_tally` 改用它;
`cap <= 0` 时逐位等价于今天(默认行为不变)。`counts` 保持原始 pick 语义(profile 文件仍按"路由频次"
排序),只统一 heat 的币值。单测两条:
`tally_cap_folds_a_long_step_to_one_slab_read`、`a_capped_pass_and_a_capped_tally_add_one_per_expert`。

### 63.3 先定价(解析上限),后动手


同一把尺在生产形状(C2 / 262144 / bin-coinit)量出的每 token 字节账:

    总 4.153 GB/token = dense 2.872 (69%) + 专家 device 0.981 (24%)
                      + 专家 host 0.165 (4%) + KV 0.123 (3%) + KV host 0.013

驻留/驱逐类改造只能动"专家 host"这一项 ⇒ **decode 的解析上限 +4%**(把它完全消掉),现实预期 +1~2%。
反向风险明确:prefill 同样依赖提示词专家驻留,而风暴期 prefill 占墙钟 ~93%,PP 退 2% 就吞掉 decode
的全部收益。所以判据必须同框读两侧:warm wall / pp tok/s 与 C2/C4 的 agg tg。

结论先写好:本票是记账纪律票,不是聚合乘算的把手。聚合的把手在窗成形(§62 的 rows=1 轮换)与专家
乘积自身的时间占比(QPN/重排,周级)。

### 63.3b 同一份字节账读出的机制(比本票更重要,记在这里)


打补丁臂 tally1 的两档读数:

    C2: agg 54.94 tok/s | per-stream [27.03, 27.91] | 4.20 GB/token | dev 319.9 GB/s
    C4: agg 68.62 tok/s | per-stream [16.56, 16.84, 18.05, 17.17] | 4.31 GB/token | dev 537.1 GB/s

三个可以直接下结论的事实:

1. **每 token 的字节数几乎不随并发下降**(4.20 → 4.31)。若多条流真在同一步里合批,共享段(dense,
   占 69%)应按行数近似摊薄,per-token 字节会掉到 1/2、1/3 一档;不掉 ⇒ 每条流各自付一遍完整权重读,
   即**没有合批**,与 §62(3) 的"一条快道满速、其余 rider 每步一采样"是同一件事的字节侧面。
2. **不是设备带宽到顶**:C4 总吞吐 68.62 × 4.31 = 296 GB/s,4 卡均摊 74 GB/s,V100 HBM2 峰值 900 GB/s
   ⇒ 8%。日志里 `decode_mem_roofline_pct` 同期 3-11%。所以深窗聚合是**每步固定成本/串行延迟**受限,
   不是字节受限。
3. 因此聚合的把手顺序是:(a) 让一个**组**里真的同时放多行(整步或 2×2;病根不是 §60.24 猜的 `lend`,
   见 63.3c 的否决分布);
   (b) 降每步固定成本(专家乘积的 61% 时间占比,需 QPN/重排,周级);(c) 驻留/驱逐记账(本票,
   上限 4%)。字节账把三档的相对大小钉住了,后续票先按这个序排。

### 63.3c 窗不合并的代码落点：不是 `lend`，是 `groups_of` 选了"每组一条序列"


§60.16 已改判过窗账本的语义，本轮把最后一块拼上。三个代码事实：

1. `src/engine/lm/pipe.rs:112` `groups_of(n, n_groups, min_group) = min(n_groups, n/min_group)`，
   小于 2 组就退回整步。生产 lane 传 `--pipeline-min-group 1`，于是 C=4 得到
   `min(4, 4/1) = 4` 组 × **每组 1 条序列**；上游默认是 2（`DEFAULT_MIN_GROUP`，
   `src/engine/lm/pipe.rs:110`），即 2 组 × 2 条。
2. `can = prefilling.is_empty() && !self.lent && exec.can_pipe()`（`src/engine/lm/pipe.rs:262`），
   而 `can_pipe` 的否决项只有四类：单级、GLM 并行步、meta 后端、专家缓存外借
   （`src/model/core/exec/pipe.rs:178-207`）。腿1 日志的账本给出否决分布
   `veto pf/lend/cache/geom/shape = 1/0/0/0/2125`：**外借项为 0**。"深窗把专家 VRAM 借给 KV ⇒ 轮转窗
   起不来"这条一直挂在层 2 的病根，在本形状的 decode 段里没有发生；`lend` 事件只在冷 prefill 进入时
   出现（`expert cache lent to a long prompt ms=55`，随后 `kept=true` 归还）。
3. 采样的 168 条 `piped round timing` 全部是 `seqs=1`（每组一条序列），`batch=4`
   （窗里确实有 4 条序列），`in_flight=3`（3 组同时在流水里）。每轮账单
   `dense 5.297 GB + exp_dev 1.521 + exp_host 0.258`，`round_ms` 均值 26.5。

把 2 和 3 合起来读：**窗是成的，序列是并进的，但"一轮"只服务一条序列**。dense 权重是每轮读一遍，
所以 4 条流各付一遍完整的 5.3 GB——这就是 §63.3b(1) 里"每 token 字节数不随并发下降"的机制，
也解释了为什么 `in_flight=3` 只把聚合推到 2.3×（流水线重叠）而不是 4×（合批摊薄）。

因此聚合的乘算不需要新调度机制，只需要**让一组里多装几条序列**：`--pipeline-min-group 2`
（2×2）或 `4`（`groups_of(4,4,4)=1 < 2` ⇒ 退回整步 = 4 条序列一次 forward）。上游把这条写进了
帮助文本，但它是在短窗上量的：with MTP 时 `4组各1` 与 `2组各2` 在 C=4 打平（110）、C=2 让 4 %；
without MTP 时 `4组各1` 的 94 < 整步 101。**深窗（262 144）从未配对测过**，而深窗每轮固定成本
远大于短窗，摊薄的收益应当更大——这是当前性价比最高的一票：改一个 env 值，不动一个字节。

### 63.4 A/B(4 卡,臂序 tally base base tally,AGG_BANDS=2,4,bin-tallycap vs bin-coinit,22:08 完)

| 腿 | 二进制 | C2 聚合 | C2 专家 host GB/tok | C2 专家 dev | C4 聚合 | C4 host | 冷 pp 中位 | 冷 wall | 暖阶梯 MB/tok |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tally1 | tallycap | **54.94** | **0.156** | 0.993 | 68.62 | 0.109 | 835 | 676.2 | 73.05/82.29/154.06/136.62 |
| tally4 | tallycap | **53.88** | **0.153** | 1.005 | 71.68 | 0.105 | 835 | 676.1 | 73.05/82.29/154.06/136.62 |
| base2 | coinits | 48.82 | 0.307 | 0.845 | 69.54 | 0.107 | 833 | 677.5 | 73.05/82.29/154.06/136.62 |
| base3 | coinits | 54.14 | 0.306 | 0.838 | 69.24 | 0.100 | 834 | 676.6 | 73.05/82.29/154.06/136.62 |

- **输出逐位不变**:12 次 det(4 腿 × 3 跑)同一组 6 条哈希(`e523274d… 5309bdcf…`,§60.19(5) 锚点)
  ⇒ 补丁只动学习口径,不动采样。
- **机制成立且硬**(低方差尺):C2 的 host 专家字节 0.3065 → 0.1545 GB/token(**−49.6 %**,组内
  sd < 1 %),device 侧 0.842 → 0.999(+0.157)。**字节守恒**:少读的 host 字节整块变成已在 VRAM
  的专家 ⇒ "深窗 prefill 把提示词专家买成热专家、约 73 pass 才换手"的直接显影。
- **代价为零**(低方差尺):四腿冷 pp 中位 833-835 tok/s、warm wall 676.1-677.5 s、每位次 MB/token
  **逐位相同**(73.05 / 82.29 / 154.06 / 136.62)⇒ **prefill 的字节阶梯是容量效应,不是优先级效应**;
  任何"更好的专家排序"都买不到 pp,只有更少的字节(NVFP4、`--trim-stage-weights`)能。
- **聚合不动**(软尺:本夹具 boot 间 ±9 %,§62(3)):C2 打补丁两腿均值 54.41 vs 基线两腿 51.48
  (+5.7 %),但两条基线腿自己就差 10.9 %(48.82 ↔ 54.14),区间重叠;C4 70.15 vs 69.39(+1.1 %)。
  **判读:聚合无可信增益。**本票按"记账纪律 + host 链路容量"落地,不按 tg 落地。

### 63.5 构建卫生(本轮踩到,记两条)


- 复用同一 `CARGO_TARGET_DIR` 时,链接可能吃进已回退实验的产物:`bin-tallycap` 里含
  `src/cuda/tier_tq.cu` 的 6 个符号(tier-TQ 实验残留),生产的 `bin-coinit` 没有。核
  `git diff --stat 172e073 c8b7865 -- src/cuda/` 只差这一个新增文件,其余内核逐字节相同 ⇒
  这些设备函数在本二进制里没有调用方(Rust 侧对应代码不在树里),是死代码,不影响本轮判读。
  采纳前仍在干净 target 目录重编并复跑一条腿。同一残留 build-script 产物也是 `cargo test`
  失败(rc=101,报 `src/cuda/tier_tq.cu: No such file or directory`)的原因,不是补丁的问题。
- 每条腿必须用独立的 `--expert-profile` 副本:boot 关停会重写该文件(63.1 持久面),否则腿与腿、
  腿与生产互相污染种子排序。

### 63.6 一次错误定价的公开更正:host 字节没有"每 GB 墙钟"汇率

判读过程中推过一个数:腿1 与腿2 配对,C2 的 host 字节少 0.151 GB/token、每 token 墙钟少 4.6 ms
⇒ "边际 30 ms/GB ≈ 33 GB/s",据此把驻留票的上限从份额账(4 %)抬到时间账(22 %)。

**这个汇率是假的。**腿3(基线)把 host 字节复现到 0.306(与腿2 差 0.001),聚合却跑 54.14 对 48.82
(+10.9 %):同一字节数配两个速度 ⇒ C2 的 tg 由 boot 决定,不由 host 字节决定。拿一对 boot 的墙钟差
除以字节差,等于把 boot 噪声换算成"汇率"。

正确口径:在本形状的 0.1-0.3 GB/token 区间,**host 专家读既没打满链路(实测每流 8-15 GB/s),也没有
串在步骤里,它们藏在每轮固定成本后面**。于是:

- 驻留/驱逐类票按**容量**计价(链路余量、风暴期互相挤压、复活墙钟),不按 tg 计价。
- **tier-TQ(V-only,host 字节 −24 %)降价**:原案 "+2~4 % deep tg" 撤回;留下的收益是刷盘流量
  −24 %(§430 量尺抖动)、restore 墙钟 −25 %、host 驻留深度 +1/3。
- 链1 的裁决把注意力交还给形状:见 63.3c 与 63.7。

### 63.7 形状扫链（`f5/shape4`，勿与 loop 线的 `eval/l4chain2.sh` 混称）设计与判据

> 夹具事故（22:29）：一次远端 heredoc 未加引号，字符串里的反引号被命令替换执行了
> `eval/l4chain2.sh`，它在 `mg4` 腿的健康检查后 `legion-lane.sh 4 restart` 把该腿打死
> （日志末 `shutting down, 1 requests in flight`，非崩溃、与该旗标无关）。mg4 臂由链3 的 m42/m43 双腿补样，未另开 `f5/shape4b`。
> 纪律回写：**远端 heredoc 一律加引号（`<<'PY'`），含反引号的编辑只在本地成文再 scp。**


臂：`mg2 = --pipeline-min-group 2`、`mg4 = --pipeline-min-group 4`（整步）、`bse` = lane 现值 1。
序 `mg2 mg4 bse bse mg4 mg2`（镜像，臂不独占早/晚 boot 槽），同二进制 `bin-coinit`，同夹具
（4 × 262 144 冷入 + C2/C4），`f5/shape4/`。生效核对：lane 在 boot 摘要行打印
`start: ... groups=4/<min_group>`，逐腿必须不同。

两级判据，按方差分工（§62(3) 的教训）：

- **硬尺（sd < 1 %）**：C4 的每 token 字节账。合批发生 ⇒ `dense` 项应近似 1/行 下降（5.30 → 2.65 → 1.33），
  `bytes_per_token_gb` 相应从 4.3 掉向 2.0-2.9。不掉 = 整步路径仍按序列重复读权重，那才是更深的机制问题。
- **软尺（boot 间 ±9 %）**：C2/C4 聚合 tg 与各臂 2 条腿的组内摆幅。只用中位比较，并要求同号样本；
  单腿差 < 9 % 不作结论。
- 形状票**非 bitwise**（批形状变 ⇒ greedy 可能变）：det 只在臂内自比；采纳前须补 divprobe +
  NIAH/needledeep2（现基线 3/3），且 `lane.env` 的改动要单独走一次生产灰度。

### 63.8 形状扫裁决（`f5/shape4` + `f5/shape4c` + `f5/shape4d`，2026-12-13 22:09 → 12-14 02:24）

夹具：4 卡，`bin-coinit`（生产同一二进制），臂 = `--pipeline-min-group` 取 **1**（bse，= lane 现值，
`legion-lane.sh:254` 从 `LEGION_PIPE_MIN_GROUP=1`）、**2**（mg2）、**4**（mg4，等效整步），镜像序，
每腿独立 expert-profile 副本与 conv-tier，det×3 臂内自比。链2 bands 2,4（mg2 mg4 bse bse mg4 mg2），
链3 bands 2,4,6（m2 m4 m4 m2），链4 band 6 基线双腿（bse bse，补链3 缺的 mg1@C6 对照）。
事故腿 `mg42` 作废（§63.7 的 heredoc 引号事故），由链3 的 m42/m43 双腿补样。
全部 det 同一组 6 哈希（`e523274d…5309bdcf…`）：单流探测不进组批，形状旗标不动输出，与既有锚点一致。

#### (1) 硬尺：每 token 字节与窗结构互证

| 臂 | C2 形状 | C4 形状 | B/tok C2 | B/tok C4 | B/tok C6 | dense% C4 |
| --- | --- | --- | --- | --- | --- | --- |
| mg1 (bse) | 2 组×1 行 | 4 组×1 行 | 4.261 / 3.414 | 4.229 / 4.254 | 3.240 / 3.180 | ~70 |
| mg2 | 整步×2 | 2 组×2 行 | 2.603–2.702（四腿） | 2.675–2.741（四腿） | 2.662 / 2.640 | ~55 |
| mg4 | 整步×2 | 整步×4 | 2.526 / 2.650 / 2.603 | 1.830（异常腿）/ 2.311 / 2.327 | 1.969 / 1.972 | 41.7 |

- 机理在码上：`groups_of(n,ng,mg)=min(ng, n/mg)`，结果 <2 退回整步（`src/engine/lm/pipe.rs:112`；
  上游 `DEFAULT_MIN_GROUP=2`）。mg2 在 n=2 时即落整步、n=4 起成 2 行组；mg4 全程整步。
  字节账与窗结构逐档吻合（镜像腿自差 <1 %），**合批确实发生**。
- 值得记下：mg1 在 C6 时 n>ng，6 行被摊进 4 组（2,2,1,1 混合），基线**天然吃到一半配对**——
  它的 C6 字节（3.18-3.24）已经低于它的 C4（4.23-4.25）。

#### (2) 软尺：聚合 tg（中位；带内 ±9 %，要同号）

| 档 | mg1 | mg2 | mg4 |
| --- | --- | --- | --- |
| C2 | **48.21 / 50.72**（+链1 的 48.82/54.14） | 40.27 / 37.01 / 40.04 / 36.26 | 36.47 / 37.99 / 37.86 |
| C4 | 67.24 / 69.97 | 72.16 / 62.77 / 67.28 / 61.64 | 48.33* / 63.05 / 63.06 |
| C6 | 74.91 / 73.09 | 75.56 / 73.96 | 71.73 / 69.48 |

\* mg45 的 C4=48.33 为孤样（同臂链3 双腿 63.05/63.06 稳定），弃用，按镜像双腿为准。

- **C2：mg2 −22 %、mg4 −24 %，同号判负。**两行整步把每流从 ~24 拖到 16.5-20.1：省下的 dense
  字节没有兑换成墙钟（§63.6 的"字节≠汇率"在形状维复发）。
- **C4：mg2 均值 65.96 vs 基线 68.61（−3.9 %，四腿跨度 61.6-72.2 覆盖基线带）；mg4 −8.1 %。**
  都不采纳，mg4 同号判负。
- **C6：mg2 74.76 vs mg1 74.00（+1 %，带内平手）；mg4 −4.6 %。**旗标连最后设想的优势带也没有。

#### (3) 裁决

1. **生产维持 `LEGION_PIPE_MIN_GROUP=1`，形状票结案。**六臂带（C2/C4/C6）× 镜像腿：
   mg2 全带无同号增益（且组内摆幅最大到 17 %，比基线更不可测），mg4 全带同号判负。
2. **dense 字节的合并红利不进入聚合墙钟**——这与链1 的 prefill 字节阶梯"容量效应非优先级效应"
   同构：这个引擎的深窗 tg 由轮壁钟（专家乘积 + 每步固定开销）定价，不由链路字节定价。
   驻留/压缩/合批类票的收益账都要先过这条汇率审查。
3. **n>ng 时基线自动出现 2 行组**（C6 的 2,2,1,1），即引擎已经把"该配的对我配了"；
   静态 `min-group` 干预在 n≤ng 的带里只会强推整步。**若将来要按 n 动态改组形，那是
   `groups_of` 的运行时改造（二开），不是这个旗标能表达的**，本轮无证据支持先做。
4. C8 前置（挂账不变，若开）：`--resident-window-budget` 1581056 < 8×262144=2097152、
   `--kv-host-tokens` 1638400 同缺；不抬则 C8 测的是 conv-tier 盘路，不是窗。

#### (4) 交还与卫生

- 三条链各自 `wprod.sh restore`：链2 rc=0 health=200（23:41），链3 rc=0 health=200（01:28），
  链4 rc=0 health=200（02:24）；`prod-state.sh` 全程 `WPROD_BIN=/data/work/legion/bin-coinit` 未变，
  测试旗标未进 lane.env，每腿 profile/tier 独立（§63.5 卫生条款执行）。

### 63.9 夜间收尾（12-14 03:0x）

- 三条链交还齐：链2 23:41 / 链3 01:28 / 链4 02:24，全部 `restore rc=0 health=200`，
  `prod-state.sh` 仍指 `/data/work/legion/bin-coinit`；boot 档案入 `bootlog/`（bootfacts+argv+
  lane.env+日志压缩包，链4 起 `--conv-disk-hydrate-gate-ms 5000` 等测试旗标未外泄进 lane.env）。
- tallycap 票合入仓库：干净 target 目录 release 构建 33m33s，`residency::` 275/275 通过
  （含两条新单测）⇒ 提交 `bf71c38`。**生产暂不采纳**：bin-coinit 停在 `c8b7865`，到
  `bf71c38` 之间还有 4 个 src 提交（loop P0、wall-budget groups 臂、choose_depth 追踪行、
  `--spec-steady-prices`），采纳 = 随下一次 bump 周期整树重建（§63.4 的裁决是容量/记账票，
  不单独为它开 bump）。
- 明日队列（按序）：
  1. **P2 rider/轮转窗票**（聚合的唯一剩余把手）。审计锚点已核：rider 步构成
     `src/engine/lm.rs:10994-11160`（lead 独占 micro-chunk 序列，decode 行 + 其余 prompt 挤进
     一个 rider 微块，每引擎步一次采样）；lend 的步帽挂钩 `:9957/:10188`；`groups_of/group_sizes`
     `src/engine/lm/pipe.rs:112-129`。今天的链2 数据把问题收窄了：**同窗 2 行近乎免费**
     （mg2 C4 每流 ≈ 单行基线），所以 P2 的靶不是"把行塞进一个窗"，而是 (i) rider 在 prompt 步里
     每步只采样一次、(ii) 快道偏置。判据沿用层2：`others≥2` 档 tg 中位 ≥15、C4 聚合 68→120+。
  2. conv-tier 额度记账票：核实后**已结案，无需重写**——`ba740998`（11-28，scan 计 state 字节 +
     trim 按字节上限停）在 HEAD，且是生产 `c8b7865` 的祖先；实测盘上 203 GiB < 512 GiB 配额，
     无超限。275,737 MiB 那笔旧账是补丁合入前的观测。
  3. F2（同 boot 自有写免哈希）等用户拍板；tier-TQ 维持挂账（收益预期已被 §63.6 撤回 tg 部分）。

### 63.10 暖带轮次账（12-14 03:1x-03:5x，离线挖掘 f5 腿 + bootlog，零卡时）：节拍恒定 25 ms、"占空比"读数作废、聚合饱和是两因子同塌

数据源：`/data/work/legion/bootlog/*.log.gz` 里 13 条带 `piped round timing` 的腿（win=262144、
DTOK=400、`AGG_SEED=20261213` 一族），配 `f5/*/agg.jsonl` 的聚合账。脚本 `tmp/rounds/duty.py`
（本地），节拍用**段内 `round=` 计数对时间跨度求斜率**，不用相邻两条日志的时间差：这台机器的
日志时间戳有 ±1 s 量级的回跳（13 条腿里普遍出现），逐对求 Δt 会把 25 ms 的周期读成 0-2000 ms。

#### (1) 形状不变量

| 形状 | 退出/s | 周期 ms | `round_ms` p50 | `submit_ms` | GB/轮 | dec_exp_host | dec_exp_dev | dec_dense | in_flight(max) |
|---|---|---|---|---|---|---|---|---|---|
| 2 组×1 行 | 20.8-29.6 | 33.8-48.2 | 16.4-37.0 | 10.9-15.5 | 4.91-4.96 | 0.11-0.34 | 0.77-0.98 | 2.96 | 1 |
| **4 组×1 行** | **38.8-40.7（五腿同值）** | **24.5-25.8** | **16.5 或 28.7（腿间双峰）** | 10.0-11.8 | 8.44-8.49 | 0.17-0.21 | 1.81-1.86 | 5.31 | 3 |
| 4 组×2 行 | 17.4-20.9 | 47.9-54.2 | 27.4-46.5 | 15.2-16.0 | 5.86-5.91 | 0.16-0.17 | 1.65-1.71 | 2.96 | 1 |
| 6 序列×2 行 | 22.1-28.8 | 34.7-45.2 | 33.9-47.1 | 15.3-16.5 | 8.20-9.45 | 0.27-0.29 | 2.46-2.52 | 5.31 | 2-3 |

- **4×1 的周期跨 boot 钉死在 24.5-25.8 ms，而 `round_ms` 在 16.5 与 28.7 之间摆**：轮子的时长不是
  节流者，"一轮只出一组"的节拍才是。反过来也说明 `round_ms > period` 是合法的（#762 的提前交还：
  本轮退出步在其余 stage 还在算时就交出去了），**所以 §18/§19 的"占空比 = round/period"读数作废**，
  base3/bse4 那两腿算出 115 % 就是证据——它不是测量误差，是模型用错了。
- 判管是否满员看 `batch`（= `Pipe::len()`，管内序列数）与 `seqs`，不看 `in_flight`（§42.3 已记：
  它在退出 piece 摘除之后读，稳态恒为 `G-1`）。

#### (2) 字节账闭合（把 §20 那句"6.45 GB 不是每 token 实付"结算到底）

一条 4×1 轮 = `dec_steps=1` 的**一次 48 层整扫**（dense 5.31 + exp_dev 1.81 + exp_host 0.17-0.21 +
kv 0.21）+ `dft_steps=1` 的**一遍 MTP 草稿**（dense 0.77）。整扫的 dense 与整步（rows=1）的 dense
同值（5.31 vs 5.30，§20 表）⇒ **流水形状不多付模型功**；先前"轮次比整步多 45 % 字节、专家流量 ×5"
是记账窗把四个 stage 的 piece 一并计入造成的（`credit_experts` 一次记整轮，§20 已指出两半基准不同）。

由此 8.45 GB / 25 ms ≈ 340 GB/s，摊到 4 卡 ≈ 85 GB/s/卡 ⇒ **每卡 HBM 上限的 9-14 %**（面板与日志的
`decode_mem_roofline_pct` 用单卡 ~950 GB/s 作分母、显示 52 %，横比时要么除卡数要么别看）；C2C link
14-22 GB/s = 其 roof 的 20-33 %。**暖带是节拍受限，不是带宽受限**——这正是"带宽充裕还能做时空转换"
成立的地方，也解释为什么压缩/驻留类票（tier-TQ、trim）在暖带的天花板很低：§63.6 的"字节不当汇率"
在暖带复发。

#### (3) 聚合饱和 = 节拍与接受长度同时塌（单流 262K 取 26 tok/s 口径）

| 档 | agg（腿间） | 周期 | 每轮每流接受长度 | 相对单流效率 |
|---|---|---|---|---|
| C2 | 48.2-54.9 | 34-38 ms | 1.88 | 0.94 |
| C4 | 61.6-72.2 | 24.5-25.8 ms | 1.70 | 0.66 |
| C6 | 69.5-75.6 | 34-35 ms | 1.31/序列 | 0.48 |

加组把节拍从 38 ms 压到 25 ms 就停住，同时**每轮每流的接受长度从 1.88 掉到 1.70、再掉到 1.31**
⇒ 聚合在 70-75 之间饱和。要越过它必须两件事一起做：把 25 ms 的轮节拍砍下来（拆轮内主机段），
以及保住接受长度（草案门 `--spec-max-batch` / `--spec-max-rows` 的分带）。

- **发现一处未记账的生产变更**：现行 argv 是 `--spec-max-batch 16 --spec-max-rows 63`，而 `ac922-mtp-longctx.md`
  §1.4 的定档是 `--spec-max-batch 4`（§1.3/§4.3 实测：mb4 相对现产形 C1 +52 %、C2 +28~49 %、C4 持平、
  C8 更好，"切档线维持 4，生产不改"）。16 这个值不在那条账里，来源未记 ⇒ 今晚补一臂对照，并在裁决前
  把它当作**待定档项**而不是既有结论。

#### (4) 采样混叠（测量纪律，写进 `eval/lendpipe4.sh` 头注）

`LEGION_DEBUG_STEP_TIMING=1` 每 8 条退出轮采一次；`--pipeline-groups 4` 下 `round mod 8` 恒落在
同一组索引上，于是 `seqs=` 列只反映那一组的形状——bse1 的 109/109 全是 `seqs=2`（6 序列摊成
2,2,1,1 时的第一个组）就是这么来的。形状类测量一律用 `TIMING=3`（全采）。lane.env 会在调用方之后
重新 export 这个值，所以必须走 lane.env 的副本。

#### (5) `decode window formation` 的 `veto_shape` 有两种含义

同一条 else 分支计两种情形：`can=false 且 veto=None`，以及 `can=true 但窗外剩余序列凑不出第二组`。
bse 腿的 2126 条全属后者（`single_seq_steps=2126`、`subgroup_steps=0`、`veto_lend=0`），它说的是
**窗正在跑、有一条落在窗外**，不是否决。⇒ §60.24 那套"formed/veto 比"判"窗不成形"时，必须先看
`single/subgroup/max_decoding` 三个字段，否则会把满流水的暖带读成封锁。


### 63.11 稳定性账面清算 + 131K 冷风暴 off 臂（12-14 04:1x-04:3x，零卡时）

今晚接手时的三个悬案（"链 1 的实例为什么消失"、"生产是否仍在崩"、"暖带 formation 读数能不能用来
判并窗失败"），逐条落到证据上。

#### (1) 今晚没有崩溃事件，两次实例消失都是链自身的 stop

- 04:08 那个 8099 实例（`logs-l4/legion-4-20261214-034938.log`）尾部是
  `2026-12-13T20:08:32 INFO shutting down, 1 requests in flight`，之后还有 3 s 的收尾步与
  1 s 粒度的 expert-cache 统计 ⇒ 收到的是 SIGTERM（`legion-lane.sh stop`），不是异常退出。
  harness 在 t=588 s 看到的 `Connection refused` 是它的"风暴后"腿撞上了同一次 stop。
- 04:1x 之前那次（pid 2841447）同理：日志尾部无 panic / CUDA error / OOM / Xid，journal 在
  04:00-04:12 无任何 warning，`dmesg` 只有 02:03-02:10 的 USB 盘（sda）复位记录，`free` 显示
  available 478 GiB ⇒ 没有内核侧死因，是被脚本停的（见 (4) 的事故链）。
- **停止时带 in-flight 请求**是这次真正伤到人的地方：`shutting down, 1 requests in flight` 意味着
  当时挂在引擎上的那条会话流被掐断，客户端看到的是"生产崩了"。⇒ 已在 harness 里加 `wait_idle`。

#### (2) 4 卡生产的异常死亡账（alarms 台账，非样本推断）

`logs/alarms.log` 共 75 条 = 47 `engine pid is gone` + 28 `FOREIGN HOLDER`。按天/卡数：

| 日期 | cards=4 | cards=2 |
|---|---|---|
| 12-06 | 4 | 14 |
| 12-07 | 4 | 2 |
| 12-08 | 3 | 0 |
| 12-09 | 3 | 0 |
| 12-10 | 1 | 0 |
| **12-11** | **1** | 0 |
| 12-12 / 12-13 / 12-14 | **0** | 0 / 2 / 0 |

- 12-11 19:07 那条是**假警**：同一日志里 `shutting down`（19:07:17）早于 alarm（19:07:25）8 s，
  是 `stop` 与 `stop_guard` 的竞争窗口，不是死亡。
- 12-13 的两条 `engine gone` 是 cards=2（dev 道），与生产无关。
- 唯一一次真 SIGABRT 是 12-13 15:39 的 `bin-coinit --port 8097`（bench 实例），
  `coredumpctl` 显示 `Storage: none` ⇒ **核心没有落盘，没有栈可看**。要抓下一次，得先放开
  systemd-coredump 的落盘或让 lane 记录 exit status；这属生产基础设施，未经确认不动（挂账）。

**结论**：用户报告的"请求生产还是崩溃"在当前 `bin-coinit` + 4 卡形态上，12-12 起没有任何台账证据；
最可能是 (1) 里那种"被 stop 掐断在飞请求"被读成崩溃。下一次交还生产前一律 `wait_idle`。

#### (3) 暖带 formation 读数不能当并窗判据（承接 §63.10(5) 的实例化）

04:08:31-33 三条：`veto_lend=0 veto_shape=12..23 formed=0 single_seq_steps=12..23 max_decoding=1`。
`formation_note`（`src/engine/lm/pipe.rs:194`）里 `b.shape` 有两条入计路径，此处全属后者
（`formed=true 但窗外凑不出第二组`），且 `max_decoding=1` 说明采样时刻**只有一条流在解码**：
两条探针是串行进出（`request done` 的 :18/:21/:31/:34 间隔 10 s/2.5 s 交替），不是"该并未并"。
⇒ 读 formation 账必须先核 `single_seq_steps / subgroup_steps / max_decoding` 三个字段；
**暖带聚合上限的证据在轮节拍与接受长度（§63.10(3)），不在这张表**。深窗的 `lend` 否决只在冷
prefill 期间为真，两者不可混为一条"窗不成形"。

#### (4) 事故：在运行中的脚本上原地改写（harness 卫生）

链 1 从 03:49 起用的是改写前的 `eval/lendpipe4.sh`；bash 按字节偏移续读脚本，文件被换后它从
**新文本的旧偏移**继续执行，于是：W 腿正常、风暴腿没跑、尾段落进了 `restore()` 的碎片里 ⇒
在 04:08 停了引擎（带 1 条 in-flight），并把 `/tmp/legion-lane.lock` 占到 04:1x。修法已落
`eval/lendpipe4.sh`：入口先 `cp` 到 `/tmp/lp4-run-$TAG.sh` 再 `exec env LP4_STABLE=1`，此后编辑
源文件对在场链无效。同批加固：静默门 120→300 s；取卡前 `wait_idle`（`legion_requests_in_flight`
必须为 0，最多等 120 s，否则 ABORT 不动卡）。

#### (5) 131K 冷风暴的 off 臂（同 boot 数据已在手，可作 A/B 基线）

`f6/lendpipe4/s0-035811.json`：4×131072 冷入（ptok 130419-130538），`GEN=300`，errs=0。

| 读数 | 值 |
|---|---|
| storm wall | **562.5 s** |
| 四条流 tg | 11.67 / 18.27 / 18.29 / 18.65 |
| 风暴前暖路基线 tg | 27.9（7.5K 冷入首包）/ 46.97（cached 7488） |
| 风暴后 tg | 28.99→27.35 / 47.07→42.69（无残留劣化） |
| 有效 prefill 速率 | 524K token ÷ 562.5 s ≈ **932 tok/s** |

- 墙钟的大头是 prefill（4×131K 全新内容），不是 decode：`agg=2.1` 这种"含 prefill 的聚合"读数被
  PP 主导，**allow_lend（form A）的收益上界只在并发流的 decode 段**，不改 wall 的主体。
  由此把 §60.24 对 form A 的期望从"聚合 ×2-4"下调为"tg_all 抬升 + wall 小幅缩短"，判据相应用
  tg_all 中位而非 wall。
- 两臂 A/B 的夹具口径：`CS_SEED=$(date +%s)` ⇒ 两臂文本不同、**都保持冷**（同种子会让第二臂
  吃到第一臂写进 conv-tier 的块，把预热红利误记成机制红利）；代价是内容方差，故每臂一 boot 内
  只读中位、不读单值。
#### (6) 撤回"未记账的生产变更"（更正 §63.10(3) 第三条）

`--spec-max-batch 16` 是有账的，两处：`lane.env:156-168` 记了 12-12 22:51 的 B1 与 23:33 更正后的
B3，理由与数字在 #60.10。要点是**计数门与上下文无关**：`--spec-max-batch 4` 会在 C≥4 起把草稿整段
关掉（实测 rows=1 verify=false 的轮次占 283/269/636），聚合阶梯因此压平；B3 把深窗保护换到深度维
（`--mtp-window 32768` + `--spec-depth-stop 0`；0 在 `src/spec/adaptive.rs:42 depth_gated` 意为
"无深度门"），计数门抬到 `--max-seqs`，另加 `--spec-max-rows 63`（13 批以下惰性）。
`ac922-mtp-longctx.md` §1.4 的"切档线维持 4"是短窗带的账，与 B3 不在同一维上，**没有冲突**。
⇒ mb 不需要对照臂，(3) 里那句"16 不在那条账里，来源未记"作废。

但这次误判暴露的真风险要留一条纪律：**`f6/prod.argv.raw` 是 12-12 16:09 那次 6 卡 boot 的快照**
（含 pre-B3 的 `--spec-max-batch 4` 与 `--pipeline-groups 6`），而 `eval/prodbase.py` 只丢 lane 自带的
固定旗标、其余逐字继承 ⇒ 用旧 raw 作 BASE 的臂会带上过期形状。结案方式不是推演，是读 `parchive`
落盘的 argv（`bootlog/<boot>.argv`）：

| 腿 | m42 | m43 | m24 | bse1 | bse2 |
|---|---|---|---|---|---|
| `spec-max-batch` | 16 | 16 | 16 | 16 | 16 |
| `pipeline-groups` | 4 | 4 | 4 | 4 | 4 |
| `spec-max-rows` | 63 | 63 | 63 | 63 | 63 |

⇒ §63.10 的暖带轮次账确实量在生产形上，**不撤回**。今后凡引用某腿的形状，一律从 `bootlog/*.argv`
读，不从 raw 快照推。已落进 harness：新增 `L4_RAW`，今晚起用 `/proc/<pid>/cmdline` 现取的
`f6/prod4.argv.raw`（臂自述 `mb=16 groups=4 min-group=1 rows=63 prefill-slots=2`，只把
`--conv-disk` 换到新 tier 目录）。

#### (7) 层 1（复活税）已在树上，今晚不再占工时（修正四层路线）

`docs/ac922-revive-queue-1s.md` 定案的 F1（滚动消息表的标量 SHA-256）与 F3（sidecar 读+哈希与块
窗口 `thread::scope` 并行）都在当前树里（`src/engine/lm/conv_tier.rs` 两处 `thread::scope`），随
`bin-coinit` 起已在线；深复活 2182→1000 ms。剩余 ~0.5 s 只有两条路：F2 同 boot 自有件免校验
（**弱化完整性门，待用户拍板**，不自行上线）与更大的 verify 线程池（`--conv-disk-verify-threads`
默认 8 已覆盖）。⇒ 四层路线里的"层 1 小补丁"是已结案项；且如 (5) 所示，冷风暴墙钟的大头是
prefill，复活税在风暴账里不是主项。

#### (8) 交还账与"崩溃"台账（12-14 03:4x-04:5x）

- 交还两次，都核验过：04:13:08 与 04:46:14 的 boot（`eval/wprod.sh restore` → `parchive` 落
  `bootlog/legion-4-20261214-044614-l4-back-rc0-*.bootfacts`），`/health`=200，
  `/proc/<pid>/cmdline` 与 `f6/prod4.argv.raw` 逐行 diff=0。
- **今晚没有引擎崩溃**。台账：
  - `logs/legion-4-2026121{3,4}-*.log` 共 45 个 boot，逐个 `grep -c shutting down`：43 个 ≥1，
    唯二为 0 的是 `13-080953`（113 B，内容是 `error: unexpected argument 'base:' found` 的 CLI
    用法失败）与 `13-222924`（758 B，停在 conv-tier 装载行，随后 23:40 换 boot）⇒ 都非运行中死亡。
  - 唯一 coredump：`bin-coinit --port 8097`（12-13 15:39 的 bench 实例），`Storage: none`
    （core-size 限制）⇒ 无栈可取。生产 :8090 无崩溃记录。
  - `logs/alarms.log`（14 825 B，止于 12-13 16:50）：12-12 的 4 条是 `FOREIGN HOLDER
    python src/v09_gpu.py`（外部抢卡），12-13 两条是 **2 卡** lane 的 `engine pid is gone`。
- ⇒ 用户报的"请求生产还是崩"，本侧唯一可归因的事件是 04:08:32 我方 harness 在**带 1 条
  in-flight 时停了引擎**（(4) 的事故，已修：取卡前 `wait_idle`）。需要一条可复现的请求序列才继续查；
  在没有 repro 前不再猜测，也不再以此为由改生产配置。

#### (9) form A 的同 boot A/B：判负，且是重复劳动

一 boot 两臂（`bin-lendpipe.new` = `0cb7c92`，生产 argv，`LEGION_PIPE_ALLOW_LEND_FILE` 换臂），
夹具 `s93storm.py` 4×131 072 冷入、`GEN=300`、`CS_SEED` 每臂现取（两臂都保持冷）：

| 臂 | storm wall | agg | 四条流 tg | 同 boot 暖路基线 tg | during/baseline | formation 计数（风暴段） |
|---|---|---|---|---|---|---|
| off `s0-042722` | 473.6 s | 2.5 | 18.72 / 20.12 / 21.72 / 23.48 | 60.04, 60.63 | 0.328-0.363 | formed=4 veto_shape=495 veto_lend=**0** veto_prefilling=6 max_dec=2 |
| on `s1-043556` | 561.2 s | 2.1 | 17.99 / 19.50 / 19.78 / 20.42 | 47.33, 47.42 | 0.397-0.425 | formed=4 veto_shape=508 veto_lend=**0** veto_prefilling=6 max_dec=2 |
| 独立 off 复现（03:58 boot，`s0-035811`） | 562.5 s | 2.1 | 11.67 / 18.27 / 18.29 / 18.65 | — | — | — |

- **判负**：`veto_lend` 两臂全程 0，`formed` 两臂同为 4，`max_decoding` 同为 2 ⇒ 开关**没有解锁对象**；
  wall 差 +18% 落在 off 臂自身的复现散布（473.6 ↔ 562.5，±9-16%）之内，按 §50.13 的分辨力纪律
  （单臂 wall ±2%、跨 boot ±15%）不构成劣化也不构成收益。
- **这条票不该跑**：本文档第 **5432 行 §62.4(2)** 已写明"纯冷风暴期流水线窗的封锁位是
  `veto_shape`，不是 `veto_lend`……四条行都在 prefill 时根本没有第二条解码行可配对"，
  三臂数据（94-96 条 formation 报告）当时就在手。form A 的作用域是"已有 ≥2 条解码行 + prompt 在飞"
  的混合形状，冷风暴夹具恰好不属于它。
- 纪律补一条（进 harness 的用法说明）：**动卡之前先把该票在文档里检索一遍**（`grep -n
  "<机制名|veto_|票号>" docs/*.md`），命中已判/已定档就写清"本次是复现还是新形状"，
  否则等于把 20 分钟 4 卡时换一条已知结论。

#### (10) 白盒节拍：冷风暴的墙钟是主机侧专家供给未饱和，不是带宽墙

同一 boot 的 `logs-l4/legion-4-20261214-042635.log`（`LEGION_DEBUG_STEP_TIMING=3`，2804 条
`step timing` + 144 条 `host time per step` + 1308 条 `pipe round`）按臂窗口切分：

- **单步节拍**（>500 ms 的步）：off 臂 86 步，median **5330 ms**，chunk 8416 token，
  `roofline_pct` median **9.69%**（max 14.05%），`link_gb_s` median **81.8**（max 115.9）；
  on 臂 68 步，median **7868 ms**，chunk 9216，`roofline_pct` **9.22%**，`link` 78.0。
- **主机/设备拆分**（`host time per step`，风暴窗）：`exec_us` 6.3-9.0 s，而 `device_us` 仅
  0.10-0.22 s、`plan_us` ≤0.1 ms、`pack_us` ≈1.1 ms、`seqs_per_step`=0 ⇒ 整步在等主机供给，
  不在算。
- **轮内不缺流水线**：`pipe round` 最大 total 36.6 ms（668 轮，无一 >1 s）⇒ 7 s 属于**一次 stage pass
  的内部**，不是轮间调度空转。
- **命中率沿**（专家缓存 `last 512 logged steps`）：0.806 → **0.0**（`decode_host_share` 0.935→0.998，
  `decode_vram_mib_per_ktok` 147 349→603）→ 风暴尾 0.858。深窗带（t=484-491 s）回到
  `formed`/`batch=3-4` 的 11.9-36.6 ms 轮。
- **逐位次冷账**（与 §62.4(3) 四次 boot 完全同形）：1 481 / 737 / 642 / 497 tok·s⁻¹，
  80.9 / 148.1 / 144.6 / 138.6 MB·tok⁻¹，121 / 121 / 101 / 83 GB·s⁻¹。

**口径钉死（避免与已关账混淆）**：`roofline_pct` 的分母是**该 stage 的设备内存读带宽**
（`src/engine/lm/bandwidth.rs:39` → `src/hw/roofline.rs` 的 `memory_gb_s`，V100 实测 **894 GB/s**；
同处 `link_gb_s` = 单卡近端 host 读 **68.5 GB/s**，同插槽两卡合计 133-135，对侧插槽 46-56）。
⇒ 冷风暴步把 **82-88 GB/s** 的搬运速率压在 **9.2-9.7%** 的设备屋顶上。

- 与 §50.13（第 **996** 行）不矛盾也不重复：那一票量的是"**每词元字节数**对形状免疫"
  （四条臂 `pf_gb` 散布 0.09%、地板 476-481 s），本票量的是"**同一字节数下的搬运速率**距屋顶一个数量级"。
  前者的结论是"改形状省不了字节"，后者的问题是"这些字节的搬运远未打满硬件"——是不同的自由度。
- **不是跨 NUMA 落位错**：若主机读落在对侧插槽，`link_gb_s` 会贴在 46-56 而非实测 82-116；
  分配器节点取自设备 NUMA 节点（`src/residency/cuda.rs:492`、`src/residency/cpu_share.rs:330`）
  与启动自述 `nodes=[0, 0, 8, 8]` 一致。⇒ 落位这条票在冷路径上已经没有肉。
- 候选解释剩下三条，都可量：**在飞拷贝并发深度**（一个 stage 的 lend 是否只有一条拷贝队列在跑）、
  **与刷盘/写回的 DRAM 端口争用**、**64 token/块的碎粒度**。现成量尺：
  `src/bench/bandwidth.rs`（`legion bench --workload bandwidth`，`src/cli/bench/bandwidth.rs:153`）
  可在本机做单流主机读标定，先量"这台机此刻能到多少 GB/s"，再判 82 GB/s 是供给不足还是介质余量本来如此。

#### (11) 三条"不要碰"与两条"值得试"（明早的排序）

不要碰（都有账）：

1. **`--expert-cache-reserve-mib 2048` 不调小**。它是 `docs/ac922-deepstorm-oom-abort.md:55` 的
   防 SIGABRT 票（4 次 `cuMemCreate` OOM 硬 abort，`ggml-cuda.cu:627`→`:109`）。附带发现：
   `src/engine/lm.rs:4856` 的 host-tier 自动档（`HOST_TIER_RESERVE` 512 MiB +
   `HOST_TIER_LEND_RESERVE` 768 MiB，`src/engine/lm/ssd_tier.rs:170-183`）**只在旗标等于缺省
   `CACHE_RESERVE`=1 GiB 时启用**，生产显式给 2048 ⇒ 自动档被跳过、`lend_reserve=None`
   （`src/engine/lm.rs:3970` 回落到 cache_reserve）。若将来要回收这 1.5 GiB/卡，前置条件是
   该文档"结构性方案 3"（给 VMM pool growth 一条软失败路径），不是调数字。
2. **`--expert-cache-fill-prompt-room` 无余量可吃**：V100 默认 ON，本次 boot 日志已自述
   `expert cache takes the prompt steps' compute room`。
3. **`--prefill-keep-cache 0` 保持**：§50.13（第 **1005** 行）实测显式 0 比"load 期实测余量"的默认
   快 9.8%，`docs/ac922-agent-storm-floor.md:341` 的 I2 臂判其使冷 prefill 3.4× 变差；且 keep≠0 改
   greedy，晋升不值。

值得试（各一 boot，量尺 = 逐位次 MB/token 与该位次 GB/s，不用 C2 聚合，因为 wall 被 prefill 主导）：

1. **`--prefill-peer-stage`**（`src/cli/serve.rs:528-533`：让本卡空闲的 NVLink 对偶（同 host NUMA
   节点的另一张卡）各拉一半 staged 层专家，AC922 上"两条链路带进一张卡 ~135 GB/s 而非 ~70"，
   自述 same outputs ⇒ **位中性**，正打 (10) 的"供给未饱和"）。**注意它的前置条件**：help 原文限定
   "while one stage GPU runs a prompt **alone**"，且要占用 peer 的 SM；四条冷行同时在飞时几乎没有"单独跑
   的 stage"，因此预期只在位次 1 起效 ⇒ 一 boot 即可证伪，判据看位次 1 的 GB/s（基线 121）与其余位次不变。
2. **纯 prefill 步的每步 token 预算**：`--long-alone-tokens`（`src/cli/serve.rs:1639`，缺省
   `alone_tokens`=262 144，`src/engine/lm.rs:1775`；选择点 `src/engine/lm.rs:10946` 的
   `if decoding.is_empty()`）自述"prompt 单独进时步数尽量少"（123K 两个 64K 步比小步 +9% prefill，
   `src/engine/lm.rs:1740-1744`）。但本轮风暴实测每步 8416-9216 token ⇒ **绑定项不在这个旗标**，
   在切步的网格上。而网格一侧已被判过：`--prefix-cache-interval 32768` 只收回 states 税的约 1/3，
   主体在**单次注册自身的成本**而非注册点数（`docs/ac922-decode-window-anatomy.md:3872` §70 r10），
   16384 这一档虽未测，按 r10 的归因预期收益有限 ⇒ **排在 1 之后，且应与"注册成本移出关键路径"的二开
   配对，不单独占 boot**。
### 63.11 (10) 的口径更正（同夜自查，05:4x）

上面 (10) 里"9.2-9.7% 的设备屋顶 ⇒ 距屋顶一个数量级"这句**读错了参照系**，据源码头尾重算如下。

**日志字段的真实定义**（`src/engine/lm.rs:10652` 附近、`src/bench/bandwidth.rs:72-91`、
`src/engine/mod.rs:372`）：

- `model_gb` / `mem_gb_s` / `roofline_pct` / `link_gb_s` 来自 `PhaseFigures::of_request(&b, roofline)`，
  其中 `b = self.exec.model_bytes().since(...)` 是**整步跨 stage 的合计**；
- 而 `roofline = self.stats.lock().roofline()` 返回 `self.rooflines[0]`，即**只取 stage 0 一张卡**；
- `roofline_pct = device_gb_s / roofline.memory_gb_s`，分母是 **HBM 读带宽 894 GB/s**（V100 实测），
  分子是"必须从设备内存读的字节"（dense + VRAM 内专家 + VRAM 内 KV），**不含链路**；
- `link_gb = exp_host + kv_host + staged`（host 就地读 + staged 拷贝），`link_gb_s` 才是链路速率。

**换算**（off 臂 86 个 >500 ms 的步，median）：

| 量 | 4 stage 合计 | 每卡（÷4） | 该卡屋顶 | 占比 |
|---|---|---|---|---|
| `mem_gb_s`（设备侧必需流量） | 86.6 GB/s | 21.6 GB/s | HBM 894 GB/s | **2.4%** |
| `link_gb_s`（链路侧流量） | 81.8 GB/s | 20.5 GB/s | C2C 68.5 GB/s | **30%** |

对照 `src/hw/roofline.rs` 的实测注："pinned host memory on the GPU's own NUMA node read in place,
**68.5 GB/s per GPU** at every CTA count and block size (two GPUs of one socket reach **133-135
GB/s** together; the other socket's memory **46-56 GB/s**)"。按插槽口径同样成立：每插槽 2 卡用掉
41 GB/s，对 133-135 的上限是 **31%**。

⇒ 修正后的结论，方向不变、量级改小：**冷风暴步的链路供给约在屋顶的 1/3，不是 1/10**。
仍然远未打满（若打满，`link_gb_s` 应贴 68.5/卡），所以"节拍未饱和"成立；但**不能**用它宣称
"距硬件极限一个数量级"。`roofline_pct` 这个字段在多 stage 形状下本身是**错位比值**
（合计字节 ÷ 单卡屋顶），今后引用它必须换算，或改用 `link_gb_s`/卡。这一条同时说明：

- 上一版用 `link_gb_s` 落在 82-116 GB/s 去否定"跨 NUMA 落位错"是不成立的——那是合计值，
  每卡 20.5-29 GB/s **同时低于**近端 68.5 与远端 46-56 两条线，日志无法判别落位对错，只能说明
  **落位不是绑定约束**（无论近远都没贴线）。
- 把手排序不变但预期要压低：`--prefill-peer-stage` 的上限是"每卡 68.5 → 每卡 ~133"（两链路并读），
  当前每卡用 20.5，**若瓶颈是单流延迟/队列深度**则该票有效；**若是 DRAM 端口或拷贝并发不足**，
  peer 拉流只是换一条同样未饱和的路径。⇒ 判据要落在"每卡 link GB/s 是否上升"而非 wall。
- 现成量尺：`legion bench --workload bandwidth`（`src/cli/bench/bandwidth.rs:153`，读
  `legion_engine_roofline_memory_gb_per_second{stage="0"}`）+ `docs/bandwidth.md` 的 hostbw 口径，
  可在不占卡的情况下先把"这台机此刻每卡能到多少 GB/s"标定出来，再判 20.5 GB/s 的缺口属于引擎供给还是介质。

### 63.11 (11) 的两条 peer 旗标需要分开记账（同夜自查，06:1x）

上面把"peer 拉流"写成一条票，实际源码里是**两个不同机制**，且一个已经在生产上：

1. **`--expert-peer-fetch`（decode/verify 步）**：`src/model/core/expert_mv/peer.rs` 头注 ——
   层切分时同插槽的对偶卡在自己的 stage 未跑时，把**一半未命中的专家**从 host 直接写进运行卡的
   staging buffer。**生产 argv 已带此旗标**（`f6/prod4.argv.raw`），且注释自述
   "`--expert-peer-fetch` forces it on elsewhere (all four GPUs: no gain measured)"，
   默认只在"一个 NVLink 对上的两卡层切分"时自动开（`auto`，#522）。
2. **`--prefill-peer-stage`（prefill staging）**：`src/cli/serve.rs:528-533`，同一形状但作用于
   prompt 的 staged 层，**默认关**，且同样要求"一个 stage 单独跑、对偶空闲"。

⇒ 对 (11) 第 1 条的修正：四条冷行在 4 卡流水上同时占着四个 stage，对偶卡并不空闲
（AC922 的 NVLink 对是 0-1、2-3），**两条 peer 路径在冷风暴形状上都不该期待收益**；
把它列为"值得试"是低估了前置条件。真正的信息量在那句实测引用：
**"55 GB/s from RAM into one busy GPU alone and 104-106 GB/s with its peer forwarding"**
（引 Strata-AC922 的 partner_fetch）。以 (10) 的每卡 20.5 GB/s 对照 **55 GB/s（忙卡独占）**，
缺口是 **2.7×**，而不是对照 68.5/133 的 3.3×/6.5×。⇒ 冷风暴的搬运仍远未贴线，
但"贴线"的参照应当是忙卡独占档的 55 GB/s，这是本机目前最贴近工况的实测地板。

由此 (11) 的"值得试"清单收缩为一条：

- **纯 prefill 的切步网格**（`--prefix-cache-interval`，见 (11) 第 2 条）仍是唯一未量的形状维，
  但 §70 r10 已把税的主体归到"单次注册成本"，预期有限。
- 新增一条更贴病的候选：**每卡并发拷贝深度**。`stage_copy` 的在飞拷贝数（`peer.rs` 的
  `slots`/`SHARE`、`overlap` 的 FORK/JOIN 对偶）决定 20.5 GB/s 是延迟受限还是端口受限；
  这一步需要 (10) 提到的 `legion bench --workload bandwidth` 先给本机地板数，再决定要不要动码。
- 撤回："peer 拉流"作为冷风暴把手。

### 63.12 零卡读码审计（12-14 06:2x-06:3x）：(10) 的速率是"需求侧"推算，不是实测 DMA

追 `--prefill-peer-stage` / staged 拷贝的发起点时，先撞到一个**口径边界**，它限制 (10) 里所有 GB/s 的读法：

- `src/ggml/model_bytes.rs:65-72` 的 `ExpertTraffic { host, staged }` 与 `:114-118` 注：
  "the distinct experts routed for passes the **route log** covers" ⇒ `model_gb` / `link_gb_s` /
  `mem_gb_s` 都是**按路由日志推算的"每步必须读的字节"**；
- `src/bench/bandwidth.rs:73-75` 同样写明 "Model bytes the steps had to read, GB
  (**required traffic, not measured**)"。

⇒ (10) 的"每卡 20.5 GB/s 对 55 GB/s 忙卡地板 = 2.7× 缺口"是**需求速率对供给地板**的比值：
它说明"每步搬运的量在纸面上远未吃满供给"，但**不能**证明 DMA 实际只跑了 20.5 GB/s
（真机搬运可能有重复读、行内碎读、拷贝放大，实测字节 ≥ 需求字节）。
要把这条变成硬账，需要**实测侧**的两个现成件：

1. `--hw-counters`（`src/cli/bench/bandwidth.rs` 的 `GpuCounters`，读
   `legion_gpu_sampled_seconds`/每卡计数器）：给出每卡实测采样，可与需求字节对照出"拷贝放大率"。
2. `legion_engine_model_bytes` 的标签集（`src/bench/bandwidth.rs:141`、`:177` 只取
   `phase=`，**roofline 只取 `stage="0"`**，`src/engine/mod.rs:372` 返回 `rooflines[0]`）：
   确认是否存在逐 stage 的 model_bytes 序列；若有，(10) 的"合计 ÷ 单卡屋顶"错位比值可以直接改成逐 stage 正确口径。

**审计未落地的部分（诚实记账）**：prefill staged 拷贝的**发起点在 Rust 侧没有命中**——
`stage_pass`（`src/model/core/exec.rs:347`）是 KV 的 `conv_io.set_blocks`，不是专家拷贝；
`ExpertTraffic.staged` 的写入方只出现在 `src/ggml/model_bytes.rs`（结构体）与
`src/model/core/expert_mv/peer.rs:322` 的注释（"prefill's staged ranges"），
实际拷贝在 C++/CUDA 层或经 FFI 记账。⇒ 明早的 P0 = 从 `share_host_parts`
（`src/residency/experts.rs`，peer.rs 头注提到它为对偶映射 host 专家）与 `overlap.rs` 的
FORK/JOIN 入手定位发起点，判"队列深度受限"还是"端口/落位受限"，再决定是否动码。
在此之前**不再开新的 4 卡臂**：(10)/(11) 已经说明形状族与驻留族都关账，剩下的分歧只在"搬运发起方式"，
那是读码 + `--hw-counters` 标定能定的，不需要卡。

### 63.13 实测 DMA 标定（12-14 05:08-05:26，4 卡旁端口 boot，NVML 计数器）

(63.12) 说清了"引擎的 GB/s 是按路由日志推算的需求量，不是实测"。本轮把它补成实测：
`eval/wprod.sh bench bin-coinit 8099 --hw-counters --hw-counters-interval-ms 1000`（生产已停，
`req5m=0`、in-flight=0，绑 127.0.0.1，流量进不来），跑一次 4×131 072 冷风暴
（`eval/s93storm.py`，`S93_N=4 S93_GEN=300 CS_SEED=$(date +%s)`，四条 `cached_tokens=0`），
同时以 5 s 粒度采 `/metrics` 的 NVML 计数器（`eval/nvsamp.py`，数据 `f6/nvsamp.jsonl`，104 行）。

**四条位次的引擎自述账**（与前几次 boot 同形，复现良好）：

| 位次 | prefill 秒 | tok/s | 需求 MB/tok | 需求 GB/s | tg |
|---|---|---|---|---|---|
| 1 | 87.8 | 1 485 | 81.1 | 122.1 | 20.55 |
| 2 | 178.3 | 731 | 148.2 | 119.6 | 19.44 |
| 3 | 205.5 | 635 | 144.2 | 100.2 | 18.44 |
| 4 | 258.0 | 506 | 137.6 | 82.9 | 19.56 |

**NVML 实测（nvlink_rx_bytes 差分，只取活跃窗 79 个）**：

- 每卡收流 **p50 29.9 / p90 35.9 / max 45.0 GB/s**，四卡合计均值 **114.9 GB/s**；
- 同期引擎"需求"口径（`staged + experts_host + kv_host`，prefill/decode/draft 三相）均值 **89.4 GB/s**
  ⇒ **实测 ÷ 需求 = 1.285**；
- `nvlink_tx_bytes` 与 `pcie_*` 在本负载下近乎不动（每卡累计 54 GB / 10⁵ 字节量级），
  即链路几乎单向 host→GPU，符合 staged 拷贝的形状。

**三条结论**：

1. **拷贝放大率 ≈ 1.29，不是数量级**。链路上真的比"必须读"多走约 29% 的字节；
   这 29% 是第一个可查的浪费（候选：跨行重复 staged、`prefill_learn` 的路由采样读、
   KV host 镜像的读回）。它是**字节账**，不是节拍账。
2. **链路远未打满：每卡 p50 29.9 GB/s 对 `src/hw/roofline.rs` 实测的 68.5 GB/s（本卡 own-NUMA
   pinned 就地读）= 44%**；按插槽口径同样成立（每插槽 2 卡 ~60 GB/s 对 133-135 = 45%）。
   峰值 45 GB/s = 66%（说明单卡在有别的卡不忙时能拉到这个数）。
   ⇒ (11) 里"忙卡独占地板 55 GB/s"的对照应更正为：**本 shape 实测地板在 30-33 GB/s 一档，
   距 55-68.5 GB/s 还有 1.7-2.2×**——这是冷 PP 真正的可用余量，比 (10) 初稿的"一个数量级"小、
   比"已贴线"大。
3. **两条把手因此同时成立且可叠加**：字节侧 −24%（tier-TQ 方案，已成形未实施）与
   速率侧 →~2×（拷贝并发深度 / 落位）。二者相乘的上界就是冷风暴墙钟 **−50% 左右**，
   这与 (10) 的"形状族已关账"不冲突：形状不动，动的是搬运的字节数与搬运的并发度。

**待补（同一次 boot 就够）**：`--hw-counters` 的导出集里**没有 utilization/gpm_dram_pct**
（本 build 只有 nvlink/pcie 四列，`src/hw/counters.rs:68` 的 `gpm_dram_pct` 未导出到 `/metrics`），
所以"GPU 在 6-8 s 步里到底闲多久"仍未实测——需要把该 gauge 接进导出（一行注册），
或在风暴期并行采 `nvidia-smi dmon -s u` 落盘。这一条是明早第一个 5 分钟动作。

**交还**：`eval/wprod.sh restore` 于 05:22:28 完成（boot `logs/legion-4-20261214-052146.log`，pid 2992012），核验 `/health`=200 与 `/proc/<pid>/cmdline` 对 `f6/prod4.argv.raw` **106 词 diff=0**。
实验 boot 日志归档在 `bootlog/legion-4-20261214-050828-nvsamp-bench.log.gz`
（`parchive` 只归档在跑的引擎，已停的 bench boot 需手工 gzip，这条也记进纪律）。整轮占用 4 卡 18 分钟。

#### 63.13 补（05:3x，自查采集器）：utilization 其实已导出，是我的名字过滤漏了

`src/server/metrics/bandwidth.rs:183-197` 的 `add_hw` 一共导出 **7** 个序列：
`legion_gpu_nvlink_{tx,rx}_bytes`、`legion_gpu_pcie_{tx,rx}_bytes`、
**`legion_gpu_memory_busy_seconds`**、**`legion_gpu_sm_busy_seconds`**、`legion_gpu_sampled_seconds`。
上一节说"没有 utilization/gpm 导出"是**错的**：utilization 以 **busy-seconds 累计量**的形式导出，
利用率 = `sm_busy_seconds 差分 ÷ sampled_seconds 差分`（显存同理）。
`eval/nvsamp.py` 的 `WANT` 名字表里只写了 `utilization`/`gpm_`，没有匹配到这三个后缀，
所以本轮 `f6/nvsamp.jsonl` 里没有它们——**数据不存在于样本，而非不存在于引擎**。

已修：`eval/nvsamp.py`（本机与 `/data/work/legion/eval/`）的过滤名加入
`memory_busy_seconds` / `sm_busy_seconds` / `sampled_seconds` / `stage_roofline_ratio`。
下一次带 `--hw-counters` 的 boot 即可直接答出"6.3-9.0 s 的冷风暴步里 SM 忙多少秒"，
不需要任何改码；判据：若 `sm_busy ÷ sampled` < 20%，则 (10) 的"整步在等主机供给"成立为实测；
若 > 50%，则 6-8 s 属计算/拷贝交织，节奏问题要让位给字节与 kernel 侧。

顺带更正 (10) 的一个措辞依赖：本节 (13 补) 之后，"实测侧"应优先用这三列 + `nvlink_rx` 差分，
`roofline_pct` 只作参考（口径错位见 (10) 更正文）。

### 63.14 冷风暴的忙分数与未记账字节（12-14 05:28-05:46，4 卡 bench @8099，双采样器）

(63.13) 的"待补"一条被本轮关掉：`--hw-counters` **确实**导出 utilization，形式是积分后的
`legion_gpu_{sm,memory}_busy_seconds` 与 `legion_gpu_sampled_seconds`（`src/hw/counters.rs:341-353`
把 NVML 的百分比按时长积分；`src/server/metrics/bandwidth.rs:182-197` 注册）。取数不需要改码。
形状与 (63.13) 同：`eval/wprod.sh bench bin-coinit 8099 --hw-counters --hw-counters-interval-ms 500`
（停生产、绑 127.0.0.1，`req5m=0` 后动手），`eval/s93storm.py` 4×131 072 冷入
（`S93_N=4 S93_GEN=300`，新 seed，四条 `cached_tokens=0`，wall 506.4 s，tg 9.03/18.69/20.2/21.75，
风暴前基线 48.5/60.2、风暴后 38.5/27.2/28.3），5 s 粒度并采 `/metrics`（`eval/nvsamp.py`，103 行）
**和** `/v1/stats`（`eval/nvstats.py`，90 行；后者带按链路类别拆分的字节，见 (2)）。
样本 `f6/nvsamp-6314.jsonl` / `f6/nvstats-6314.jsonl`，日志 `bootlog/legion-4-20261214-052829-nvsamp-bench.log.gz`。

**(1) 阶段分解：冷风暴的两半是两个不同的病**（`eval/nvan5.py`，按引擎自述字节给 5 s 窗分类）

| 窗类型 | 窗数 / 时长 | 每卡 SM 忙分数 p50/p90 | 每卡 NVLink rx p50 |
|---|---|---|---|
| prefill 活跃（staged >1 GB/s） | 64 / 320 s | **0.651 / 0.774** | 28.4 GB/s |
| 链路在动但记账为 0 | 30 / 150 s | 0.697 / 1.000 | 26.4 GB/s |
| decode 在读 host 层 | 15 / 75 s | **0.123 / 0.320** | 2.3 GB/s |
| 静默 | 1 / 5 s | 0.095 | 3.7 GB/s |

- 整场风暴"全部卡 SM<5%"的窗是 **0 个**（110 窗、551 s）——**冷风暴期间设备从不整体空转**。
  于是"6-9 s 的整步到底在等什么"有了分半答案：**prefill 段设备 65% 在跑内核，decode 段 88% 在等**。
  (63.11)(10) 的"整步等主机供给"对 decode 段成立、对 prefill 段不成立；两种说法此前混在一个数里。
- 对把手定价的影响（诚实修正，别当成实测增益）：
  - decode 段 rx 2.3 GB/s 是 68.5 GB/s 实测屋顶的 **3.4%**，SM 又闲 88% ⇒ 这一段的矛盾是
    **串行依赖造成的等待深度**，不是带宽。tier-TQ 的 −24% 字节在这一段几乎不动 tg，
    能动它的是**预取深度/流水化**（把等待搬到计算影子里）与轮转窗本身。
  - prefill 段 SM 已 0.65 忙、rx 为屋顶的 41% ⇒ 单纯压字节只作用在"未重叠的那 35% 空隙"上，
    **换算不出 (63.13)(3) 里那句"字节 ×24% 直接换墙钟"**。该段还剩下多少可压，要靠**内核级计时**
    （判别臂 A，即 Strata `DECODE_TIMING` 的等价物）才能定；本轮数据不支持、也不否定它。

**(2) 29% 拷贝放大：两条独立账路给出同一个数，且跨卡搬运被排除**

- `/metrics` 路（本 boot）：活跃窗实测 rx 合计均值 115.7 GB/s 对引擎需求量 89.7 GB/s = **1.290**
  （(63.13) 上一 boot 是 1.285 ⇒ 跨 boot 复现）。
- `/v1/stats` 路（同 boot，独立实现）：`nvlink_cpu` 的 NVML rx 增量对同一条目的 `legion_rx_bytes`
  增量 = **1.290**（`eval/nvan4.py`；均值 62.1 GB/s 对 48.1 GB/s）。
  两条路的分母来自不同代码（`model_kind_bytes` 累加器 vs `host_bytes`），却同一个比值
  ⇒ **1.29× 不是采样伪影，是引擎少记了约 29% 的 host→device 读**。
- 跨卡方向**不是来源**：整个 boot 每卡 peer 方向只走 **22.19 GB**（≈0.025 GB/s，四卡对称，
  0/3 发、1/4 收），`nvlink_peer` 的 rx 在发送侧恒 0。⇒ 多余字节全在 host→device 这一侧。
- 与 (1) 合起来看还有个更具体的漏洞：**150 s（占风暴 27% 时长）里链路平均 26.4 GB/s/卡在动、
  SM 忙 0.697，而引擎按路由日志记的字节是 0**。这既可能是 `model_kind_bytes` 的漏项
  （与 1.29× 同源），也可能是真存在一类不经过路由账的拷贝（MTP 草案环、conv-tier 复活读、
  KV host 镜像写回）。**下一步不需要新硬件数据**：把这些无主窗与同刻的 `request done` /
  `revive` / stage 日志对齐即可判生死。这是本票唯一的开放项。

**(3) 本轮不改变已定档结论**：轮转窗（层 2）仍是聚合乘算的唯一把手；
tier-TQ 的定位从"字节 ×24% 换墙钟"改为"decode 段换等待、prefill 段换空隙"（预期下调，见 (1)）。

**纪律新增（已按此执行）**：取卡前 `grep -n "待补\|open" docs/...` + 读同族旧节，
避免重复劳动；采利用率要**同时**跑 `nvsamp.py`（`/metrics`，字节/忙分数积分）与
`nvstats.py`（`/v1/stats`，链路分类 + 瞬时 gauge），单靠 `/metrics` 拿不到 CPU/peer 拆分。

**交还**：`eval/wprod.sh restore` 于 05:45:58 完成（boot `logs/legion-4-20261214-054249.log`），
核验 `/health`=200、`/proc/<pid>/cmdline` 对 `f6/prod4.argv.raw` **106 词 diff=0**。
整轮占用 4 卡 18 分钟（05:28:12 停、05:45:58 交还）。

### 63.15 (63.14) 的算法更正 + 冷风暴链路账的成分（12-14 06:00，纯离线再算，未动卡）

**更正：拷贝放大率是 1.22，不是 1.29。** (63.13)/(63.14) 用"按活跃窗求和后取均值"的算法，
分母偏低。原因是引擎**在一个 step 结束时才记账**，而冷风暴里一个 prefill micro-chunk step 是
6-9 s，采样是 5 s ⇒ 约有 1/4 的窗"链路在动、记账为 0"（(63.14)(1) 表里那 150 s 的
`link busy, no booked bytes` 就是这个，**不是漏项**），这些窗把比值抬高。
按**整段累计**重算（`eval/nvspan.py`，首末样本差 ÷ 首末样本时间差）：

| boot | 跨度 | NVML rx 合计 | 均值/卡 | 引擎记账（staged+experts_host+kv_host） | **NVML ÷ 记账** |
|---|---|---|---|---|---|
| 05:08 (§63.13) | 515 s | 48 879 GB | 23.7 GB/s | 39 985 GB（77.6 GB/s 聚合） | **1.222** |
| 05:28 (§63.14) | 551 s | 48 484 GB | 22.0 GB/s | 39 920 GB（72.5 GB/s 聚合） | **1.215** |

两个 boot 独立复现到 0.6% 以内 ⇒ **1.22× 才是可引用的数**，且它是整段口径、不受窗选择影响。
`nvlink_tx_bytes` 两 boot 都是 **215 GB**，对 rx 的 48.5 TB 是 0.44% ⇒ 链路几乎单向 host→GPU，
与 staged 拷贝的形状一致（也再次说明 peer 方向不是矛盾来源）。

**链路账的成分（新事实，比放大率更有用）**：05:28 boot 整段记账 39 920 GB 里

- **prefill `staged` = 35 876 GB（占 90%）**；
- decode `experts_host` 2 026 + draft `experts_host` 1 555（合计 9%）；
- KV host 层 244 GB（0.6%）；prefill 期的 experts_host 只有 219 GB。

折算：本次风暴 4×130 475 ≈ 521 900 个冷 token ⇒ **每 token 的 staged 上卡字节 ≈ 68.7 MB**，
整段相当于把 65 GiB 的专家集**重送约 550 遍**。而同期链路只用掉实测屋顶（68.5 GB/s/卡）的
**32%**、设备 65% 时间在跑内核。三条合起来把冷风暴的矛盾重新表述为：

> **不是带宽不够，也不是设备空转，而是"每 token 上卡 68.7 MB 专家"这件事本身按 micro-chunk
> 串行重做**——字节数（可复用性）与搬运节拍（并发深度）两个维度都还有余量，
> 且第一个维度是主项。

**这直接给出下一步的判据**（仍是只读代码问题，不需要卡）：`staged` 的记账单位是
"每个 step 为它选中的专家各拷一份"，那么跨 micro-chunk / 跨行是否复用同一份已上卡专家？
若不复用（同一专家在同一窗内被拷 N 次），那 68.7 MB/token 里就有一份可按比例回收的重复，
上限是 (1 − 1/N)×35.9 TB。**这一步要在 `src/model/core/` 的 staging 路径上读码定生死，
不要先动配置。**

**纪律新增**：凡用 `/metrics` 的累计计数器算速率，必须用**整段累计**或至少让窗宽 ≥ 记账周期；
按窗挑活跃样本求均值，在"步进式记账 + 窗宽小于步长"时会系统性偏高（此处 1.29 对 1.22）。
件：`eval/nvspan.py`。

### 63.16 只读源码审计：68.7 MB/token 的来源、它为什么**不是**把手，以及两半的新分型（12-14 06:08，未动卡）

顺 (63.15) 的判据读码，三个问题一次答完。全程只读，生产未打断。

**(1) 每 token 的上卡字节由 `--long-pipeline-micro` 决定，公式对上实测（误差 3%）**

- 启动自述（bench boot `logs/legion-4-20261214-052829.log:30`）：`expert cache layers=49 slots=8891
  gib=22.896`；`memory plan expert_host_mib=67350` ⇒ 每卡专家份额 ≈ 65.8 GiB ÷ 4 = **16.4 GiB**。
- 生产 `--long-pipeline-micro 1024`（`f6/prod4.argv.raw` 第 44-45 词），日志里的
  `chunk_tokens=[832]` 即其非整尾块。
- 于是一个 prompt step 把**该卡全部专家份额重送一遍**：16.4 GiB ÷ 1024 token = 16.8 MB/token/卡
  = **67.1 MB/token 聚合**，对 (63.15) 实测的 **68.7 MB/token** ⇒ 差 2.4%。
  这正是 anatomy §35/§43.7 那条"每步字节 ∝ expert_set ÷ micro"的第四次独立对上（本次是用 NVML 实测对上）。

**(2) 但"省字节"救不了冷 prefill：三条独立证据同向**

1. anatomy §43.5 已实测：`micro 4096` 把专家字节近乎砍半（2440→1307 GiB/窗），**墙钟不动**，
   判决原文"冷 prefill 是算力受限（attention+dense），不是专家带宽受限"。
2. (63.14)(1) 的设备侧数字给出为什么：prefill 活跃窗里链路只跑到实测屋顶的 **32%**
   （22.0 GB/s/卡 对 68.5），而 SM 有 **65%** 时间在跑内核 ⇒ 字节不是关键路径。
3. 门控开关 `LEGION_DEBUG_GATE_SPLIT=1`（`src/residency/route_gate.rs:326-345`）在我们形状下**也省不出字节**：
   一个 832-1024 token 的 step × 每 token 每层 8 pick，对每卡每层约 130 个槽做有放回覆盖，
   期望覆盖率 ≈ 1 − (1 − 1/130)^832 ≈ 100% ⇒ "只拷本步真正路由到的专家"与"全拷"是同一批字节。
   该分支的 `GATE_UPTO = 8704` 覆盖我们的步长，但如上，红利算术上不存在。
   ⇒ **不开这一枪，也不再为门控排窗口。** 门控在我们的 chunk 档上是空操作，这解释了
   12-03 那次 2 卡探针开了 `GATE_SPLIT` 后 `prefill_model_gb` 逐字节相同（3621.607065376）的现象——
   当时没有解释，现在有了。

**(3) `--long-pipeline-micro 1024` 是认证定档，不是配置漂移（纠正"可能该抬到 2048/4096"的念头）**

`lane.env:90-95` 的注释与 `calib/20261204-000541-*`：4096 在满窗 n=1 走统一内存回退路径直接挂
（SS458.1，加 `--no-expert-cache-fill-prompt-room` 归还 465 MiB/卡仍回退 10 次并对 261 893 token 冷入返回 500），
1024 是认证值（4×261K 风暴 errs 0、零回退）；calib4 A1 配对：4 卡满窗 sum_tg **97.8 @1024 对 91.1 @2048（+7.4%）**。
⇒ 该项**结案**：低 micro 换的是满窗稳定性与聚合 tg，代价是那 67 MB/token 的字节，
而 (2) 已证这些字节不在关键路径上。**这笔交易是赚的，不要动。**

**(4) 于是本轮真正的净结论：把"深窗慢"拆成两个不同性质的病**

| 半区 | 设备忙分数 | 链路用率 | 性质 | 对应把手 |
|---|---|---|---|---|
| prefill 活跃窗（320 s / 风暴 63%） | SM **0.65** | 32% 屋顶 | **算力/依赖受限**（搬得多但不等） | 只能砍计算：暖到站（前缀常驻 + 同刻去重）、SpecPrefill（anatomy §43.6 的 ①②） |
| decode 读 host 层窗（75 s / 14%） | SM **0.12** | **3.4%** 屋顶 | **纯等待**（既不等带宽也不等算力） | 预取深度 / 轮转窗（层 2），把等待搬进计算影子 |

decode 窗里 NVML 实测 rx 2.3 GB/s/卡（聚合 9.2）而 SM 闲 88% ⇒ 该段的等待不是带宽造成，
是**逐 token 的"取专家→算→再取"串行链**造成的延迟受限。
这就是"带宽充裕条件下做时空转换"这句话的**定量版本**：可转换的只有 decode 那 14% 的时长份额里的
88% 空闲，prefill 那 63% 的份额要靠减字节是换不出时间的。

**下一枪（仍不需改码，需一次安静窗口，约 20 分钟）**：decode 半区的"等待构成"要看
它是**每步等 host 回填**还是**每步等自己的下一个内核发射**。现成埋点：
`/metrics` 的 `legion_gpu_*_busy_seconds` 已能给出忙分数时间序列，
配合 `eval/deepprobe.py` 的 tg-by-others 分带与 `stage_busy_seconds`（`src/server/metrics/bandwidth.rs:129`）
即可判：若单流满速（others=0）时 SM 忙分数接近 1，则是** rider 少采样**造成的表观慢；
若单流时 SM 也闲，则是**取数串行**造成的真等待。两臂的修法不同（前者是轮转窗，后者是预取深度），
**这是本票唯一剩余的、值得用卡去分的岔路**。

**已入库的测量件**：`eval/nvsamp.py`（`/metrics`）、`eval/nvstats.py`（`/v1/stats`，链路分类）、
`eval/nvan3.py`（忙分数）、`eval/nvan4.py`（链路分类，注意绝对量按 (63.15) 只可取窗内差分）、
`eval/nvan5.py`（按阶段分桶）、`eval/nvspan.py`（整段比值，**唯一可引用的比值算法**）。

**63.16 附（06:20，只读补核）：机制已由两处独立证据钉死，不再是"数字巧合"**

- **重送的周期是 micro-chunk，不是 prompt step**。同 boot 的 `step plan` 行（大 prompt）：
  `prompt_len=130386 n_past=0 len=8192 room=262144 take=262144 ride=1024 chunk=262144`——计划块 8192，
  `ride=1024` 才是 `--long-pipeline-micro` 的节拍。所以上卡量按**每 1024 token 一次**计。
- **量纲核对（关键）**：实测 `68.7 MB/token × 1024 = 70.4 GB` 聚合 ÷ 4 卡 = **17.6 GB/卡/次**，
  与本卡专家份额 `67350 MiB ÷ 4 = 16.4 GiB = 17.6 GB` 对到 **0.1% 以内**
  ⇒ 结论不是"大概相关"，而是：**每个 1024-token micro-chunk 把本卡的全部专家份额整份重送一遍**。
- **打破循环论证的第三方证据**：anatomy §43.5 实测 `micro 2048 → 4096` 时窗内专家字节
  2440 → 1307 GiB，比值 **0.536 ≈ 2048/4096**——严格反比于 chunk 尺寸，
  即"每步字节 ≈ 常数（≈整份）"这一形状在**另一次 boot、另一个变量**上独立成立。
- 由此 (2) 的判决更硬：`--long-pipeline-micro` 是这条字节账的**唯一**旋钮，
  而 §43.5 已实测"把字节砍半，墙钟不动" ⇒ 冷 prefill 的 35.9 TB 里绝大部分**是可证明的无效功**，
  但它无效的原因在**算力/依赖侧**（32% 屋顶、65% SM 忙），不在链路侧。
  **不要再从链路/字节方向向冷 prefill 要时间**（tier-TQ、门控、抬 micro 三条同罪）。
- 诚实边界：门控开启后能否真的少拷，取决于"1024 token 的 top-k 并集"与本卡槽数的比值，
  本机没有每层专家槽数的直接读数，(2).3 的覆盖率是**估计**（≈100%）而非实测。
  要证死只需在下次 bench boot 里加 `ENV:LEGION_DEBUG_GATE_SPLIT=1` 一臂，
  读 `eval/nvspan.py` 的整段比值与 `prefill_model_gb`——**成本一次窗口，收益是给 tier-TQ/门控两条票同时结案**。

### 63.17 同 boot 双相：深窗解码有 **72% 的墙钟设备上没有任何内核**（12-14 06:00-06:16，4 卡 bench @8099）

(63.16) 留的那条岔路（"单流满速时设备到底忙不忙"）用一次窗口关掉。夹具 `eval/nvw2.sh`（本次首跑，
已知缺陷见末尾）：同一个 boot、同一份环境，先跑 **相 S = 1 条冷深流**，再跑 **相 C = 4 条冷深流**，
全程并采 `/metrics`（`nvsamp.py`，NVML 积分忙分数）与 `/v1/stats`（`nvstats.py`，链路分类）。
boot `logs/legion-4-20261214-060038.log`（`--hw-counters --hw-counters-interval-ms 500`，
停生产后起，`req5m=0`、in-flight=0、绑 127.0.0.1），样本 `f6/nv-w6317-{S,C}-{m,s}.jsonl`，
日志归档 `bootlog/legion-4-20261214-060038-nvw2-bench.log.gz`。**06:16:34 交还**
（`PROD-HEALTH 200`，boot `logs/legion-4-20261214-061553.log`，argv 对 `f6/prod4.argv.raw` 106 词 diff=0）。

**(1) 两相的引擎账（`request done` 行）**

| 相 | 工况 | prompt | 墙钟 | prefill | tg |
|---|---|---|---|---|---|
| S | 1 条冷深流（131 072） | 130 545 | 117.0 s | 104.1 s（1 253 tok/s） | **23.23** |
| C | 4 条冷深流同刻入 | 130 531 / 130 545 / 130 315 / 130 535 | 104.2 / 22.5 / 237.4 / 274.1 s | 89.1 / 1.4 / 221.6 / 259.8 s | 19.70 / 14.16 / 18.86 / 20.97 |

**单流 23.2 对 四流 19.7-21.0**：把四条流塞进同一时刻，**每条流的速率只降 10-15%**，
但聚合只有 4×20=79 → 见 (2) 的解释（它们并没有真的同窗）。

**(2) 设备侧：解码窗的忙分数在两相里几乎相同**

`eval/nvan5.py` 的分桶（按引擎自述字节判定该 5 s 窗在做什么）：

| 窗类型 | S 相 | C 相 |
|---|---|---|
| prefill 活跃 | 20 窗 / 100 s，**sm 0.684**，rx 28.1 GB/s | 47 窗 / 235 s，**sm 0.650**，rx 27.5 GB/s |
| 链路在动、记账未刷 | 7 窗 / 35 s，sm 0.612，rx 27.8 | 28 窗 / 140 s，sm 0.668，rx 26.8 |
| **解码在读 host 层** | 9 窗 / 45 s，**sm 0.284**，rx **3.7 GB/s** | 7 窗 / 35 s，**sm 0.288**，rx **4.4 GB/s** |
| 静默 | 12 窗 / 60 s，sm 0.000 | 11 窗 / 55 s，sm 0.000 |

**关键读法**：`legion_gpu_sm_busy_seconds` 的语义是"**该卡上至少有一个内核在跑**的时间占比"
（`src/hw/counters.rs:341-346`，NVML utilization 按时长积分）。所以 **0.28 不是"GPU 只用了 28% 算力"，
而是"解码窗里 72% 的墙钟，这台卡上一个内核都没有"**。同时 rx 只有 3.7-4.4 GB/s
= 实测屋顶 68.5 GB/s 的 **5-6%**。⇒ **深窗解码既不是带宽受限、也不是算力受限，是依赖链串行受限**：
每步"取本行专家→算→再取"，取数期间设备完全空着。

**(3) 于是聚合的账可以这么写（这是本轮的可执行结论）**

- 单行解码步里设备约 **72% 的时间是空洞**，空洞的成因是**本行的** host 取数在等；
- 同一时刻别的行也要取数、也要算 ⇒ 多行**同窗**时，A 行的空洞可以被 B 行的内核填上，
  这正是"批处理近乎免费"的机器级理由，且与 (1) 里"四流每条只降 10-15%"完全自洽
  （真同窗的话，代价本应接近线性；现在代价小、收益也小，说明**它们没有同窗**）；
- 反过来说：**这条空洞轮转窗（层 2）吃得到，预取深度也吃得到，两者不冲突**——
  轮转窗是把别人的内核塞进我的空洞，预取是把我自己的空洞缩短。
  先做哪个不必再靠推理排序：**(2) 的数字给出的是同一笔时间**，谁先把 0.28 抬上去谁就拿走它。
- C 相解码窗 `decode-host` 记账 17.3 GB/s 对 S 相 7.8 GB/s（**2.2×**，不是 4×）
  ⇒ 四流实际只有约 2 条在窗内产出（与 anatomy 的 `max_decoding=2` 一致，交叉印证）。

**(4) 链路分类归因：作废**（诚实更正）

(63.14) 说"实测/需求 = 1.290 在两条独立账路上复现"，其中 `/v1/stats` 那条**不成立**：
`/v1/stats` 的 NVML 累计值在 boot 头 30 s 与 `/metrics` 差约两个数量级
（该 endpoint 的累计起点/换算与 `/metrics` 不同），所以其绝对量与"peer 仅 22.19 GB"的归因**不可引用**。
可靠的是 `/metrics` 的整段口径（`eval/nvspan.py`）：
**S 相 1.118（单流）/ C 相 1.262（四流）/ §63.13 两 boot 1.215、1.222**
⇒ 放大率随并发上升，方向符合"每行各自重送"的形状，但**量级是个位数百分比到 26%，不是数量级**。
`eval/nvan4.py` 保留但只可用于"链路类别是否有流量"的定性判断（本次：peer 方向无 rx 流量）。

**(5) 首跑缺陷（已修，记账以免下次误读）**

`eval/nvsamp.py` 原先只认 `NV_OUT`、忽略第三个位置参数 ⇒ `nvw2.sh` 传的文件名没生效，
两相数据都追加进了 `f6/nvsamp.jsonl`。已改为"位置参数优先，其次 NV_OUT"，
并用 `eval/nvslice.py` 按时间轴把 S/C 两段切回 `f6/nv-w6317-{S,C}-m.jsonl`（本报告即按切段计算）。
下次跑 `nvw2.sh` 不受影响。

**仍未关的岔路**（各需一次窗口，优先级按本轮结果重排）：
① **门控臂**（`ENV:LEGION_DEBUG_GATE_SPLIT=1`）——(63.16)(2) 说本机算术上门控省不出字节，
   但那是估计，一次臂即可证死/证活；
② **单流深窗的步内构成**：现在知道 72% 是空洞，但空洞里"等 host 取数"与"等自身发射/同步"的份额未分——
   要 `DECODE_TIMING` 同款的步级内部分段（这是二开第一块砖，不改数值路径）；
③ 轮转窗补丁本身（层 2），判据现在可以更硬：**把解码窗的 sm 忙分数从 0.28 抬到 0.6+**，
   同时看聚合 tg 是否按行数乘算。

### 63.18 成形账单聚合：冷风暴与暖深窗是两种病，各自的否决项不同（12-14 06:20-06:35，纯离线，未动卡）

工具：`eval/billsum.py`（首稿聚合键名与引擎实际字段不符，已按 `veto_*` / `single_seq_steps` /
`subgroup_steps` 修正）。语义（`src/engine/lm/pipe.rs:139-176`）：有等待序列而未成窗的每一步，
记一笔到说"不"的那一项；`single`=当刻只有一行处于解码态（负载/到达形状所致，配置改不动），
`subgroup`=≥2 行在解码态但形状规则仍拒绝成组（**唯一可被调度/配置修复的情形**）。

**账本 A — 冷风暴**（boot `legion-4-20261214-060038.log`，与 §63.17 同 boot）：

| 相 | charged steps | formed | veto_lend | veto_cache | single | subgroup |
|---|---|---|---|---|---|---|
| S 单流 131K 冷 | 532 | 4 (1%) | 0 | 0 | 528 | **0** |
| C 四流 131K 冷同刻入 | 503 | 4 (1%) | 0 | 0 | 499 | **0** |

冷风暴 99% 的未成窗是 `single`：prefill 独占引擎步时后续行还没进解码带，**无组可成**。
轮转窗补丁治不了这个病；冷storm的钱仍在层 0 风暴整形与层 3（砍冷算本身/同刻去重/SpecPrefill）。

**账本 B — 暖深窗**（boot `legion-4-20261211-191450.log`，11:16:12-11:18:43 UTC，
4×262K 暖复活、单请求 508 完成 token，max_decoding=4）：

1003 charged steps：formed=**0**，veto_lend=0，veto_cache=0，**subgroup=996（99.3%）**，single=7。
同窗聚合产出 2032 token / 151 s = **13.5 tok/s**（≈单流地板；按行乘算应为 80-92）。

⇒ 暖深窗的聚合塌方在引擎自带账单上钉死为**形状规则拒绝多行成窗**：
不是 lend（`veto_lend=0` 全程成立，与 §62.4(2) 一致，"层 2 病根=lend" 的旧假设再次否定），
不是 cache/预算，也不是"没有行可组"——行一直在那里，规则不批。

**全盘扫描**：4 卡全部 boot 里 `subgroup_steps>0` 只出现在 12-11 的三个 boot（191103/191450/192216，
同一族暖深窗夹具）；12-13/12-14 的所有冷风暴 boot 均为 0。两类场景的否决项完全不重叠。

**结论（层 2 优先级重排）**：
1. 轮转窗/Layer 2 的主战场是**暖深窗 C≥2 带**（deepprobe 观察到的 others≥6 档 tg 0.3-4 即账本 B 机制）。
   验收夹具改用账本 B 同形：4×262K 暖、同 boot ≥3 测；判据 = `subgroup→0`、聚合 13.5 → ≥60 tok/s、
   解码窗 sm 忙分数（§63.14/17 口径）0.28 → 0.6+。
2. 冷风暴（账本 A）不指望层 2：每行只降 10-15% 本身就是该相的近似极限（到达串行化），
   此前"暖路 5 流聚合 75-100 健康"指的是**短窗带**，与本节深窗档不冲突、不可混引。
3. 层 2 补丁的设计输入现在有了：需要改的是 `pipe.rs` 形状规则对"≥2 行深窗"的拒绝条件本身
   （而非 lend/micro_for 族），下一步 P0 审计落点从 `lm.rs:7903` 改指 `pipe.rs:139-176` 的 shape 分支。

### 63.18a 对 63.18 的两处更正（12-14 06:45，读码核实，未动卡）

**(1) `subgroup` 项在当前生产配置下数学上不可达，账本 B 属旧配置。**
`formation_note`（`pipe.rs:205-209`）：`subgroup` = waiting≥2 且 `groups_of(n, G, mg) < 2`。
取 `mg=1` 时后者只在 n=1 成立 ⇒ **min-group=1 的 boot 里 `subgroup` 恒为 0**。
账本 A（今日 bench，`c8b77865` 道，`lane.env` 继承 groups 4 / min-group 1）的
`subgroup=0` 因此不构成证据；有效证据只有 `single`（waiting<2，负载所致的判定与配置无关）。
账本 B（12-11 191450 道，`52b779a`）`subgroup` 能触发本身即证明那辆道 `mg≥2`：
n=2-3 行被 `groups_of(n,4,2)=1` 拒组 ⇒ 那 151 s 的 `formed=0` 是**min-group=2 的配置税**，
不是"当前配置下形状规则拒绝暖深窗成组"。

**(2) 暖 262K C4 在当前 lane（groups 4 / min-group 1 / MTP on）下从未取过成形账单。**
12-11 的 13.5 tok/s 聚合塌方不能外推到当前配置。当前生产（061553，`LEGION_DEBUG_STEP_TIMING=1`
在 `lane.env:47`，无流量时不出账单行属预期）交还流量后会自动积累同口径账单；
补一次 bench 夹具（4×262K 暖复活 C4，同形账本 B）即可闭环。

**(3) 不变的部分（账本 A 仍成立）**：冷风暴 99% 时间 `waiting<2` ——解码带同刻只有一行，
聚合不乘算的原因在**到达与 prefill 串行化**，不在成窗规则。
`veto_lend=veto_cache=0` 全程成立，层 2 "lend 病根"假设继续被否。
生产 deepprobe 观察到的 others=6-13 档塌方与 `single` 主导不矛盾：
others 计入的是 HTTP 在飞行，多数在 prefill 态或已离场，不在 `decoding` 集内。

**(4) 层 2 判据随之改写**：起补丁前先看两个数——当前生产带流量后账单里
`formed/(formed+shape)` 与 `waiting≥2` 时段的 `shape`（`mg=1` 下 shape 只来自
`pipe.form` 成不了组或 `!can`，是真调度税的位置）。若暖窗带 `formed` 已经高，
层 2 的"轮转窗"没有靶子，钱全部转投层 0 整形 + 层 3 砍冷算。

### 63.19 暖深窗聚合阶梯与越容量塌方的定位（12-14 07:27-08:00，4 卡 bench @8099，生产让道）

夹具：`eval/coldstorm.py 131072 N warmc4 400`，CS_SEED=1797199278（与 §63.17 同源语料），
binary `bin-coinit`，argv = 生产 106 词（`--pipeline-groups 4 --pipeline-min-group 1 --spec mtp`），
`LEGION_DEBUG_STEP_TIMING` 继承 `lane.env:47`。boot `legion-4-20261214-072800.log`。

**(1) 暖态阶梯（conv-tier 已回填、同 boot 内单调可比）**

| 并发 | wall s | 聚合 tok/s | 每流 tg | 推算单步 |
|---|---|---|---|---|
| C1 | 11.1 | 36.0 | 40.3 | ~25 ms |
| C2 | 16.4 | 48.8 | 26.6-27.0 | ~37 ms |
| C3 | 21.0 | 57.1 | 20.1-26.4 | ~44 ms |
| C4 | 25.0 | **64.0** | 17.8-19.3 | ~54 ms |

边际增益 +12.8 / +8.3 / +6.9，**每加一行约 +10 ms 步成本**；暖深窗会成窗、会乘算（4 行 = 1.8× 单流），
过程中 `veto_lend=veto_cache=veto_shape=0`。⇒ §63.18a 挂的"暖窗在 mg=1 下是否仍塌"这一问，答案是**不塌**。
12-11 那笔 13.5 tok/s 与 `subgroup=996` 是 min-group=2 的配置税，mg=1 已治。
另记一次混淆样本：本 boot 头一轮 C4 得 26.9（首轮复活 + 冷尾 prefill 同窗），**不可引用**，
这正是"同 boot 先暖一轮再取数"纪律的由来。

**(2) 越容量（C6，2 行超出 4 卡承载）才是塌方**

| 臂 | budget | 轮 | wall s | 聚合 | 备注 |
|---|---|---|---|---|---|
| 072800 | 1581056（生产现值） | 1 | 353.3 | 6.8 | 尾流 212 s，`block_budget=0` |
| 074208 | **524288（收紧）** | 1 | 364.4 | 6.6 | 两条 `cached=0`，`prefill_seconds` 130.1 / 340.5 |
| 074208 | 524288 | 2 | 248.8 | 9.6 | 同 boot C4 对照 27.4 s / 58.4 |

收紧 `--resident-window-budget` **无效**（6.8→6.6）：该旗标只管准入计数，不管被拦在门外的行
需不需要 KV。真实机制在 `admission waited ... last_wait="kv-blocks" queue_ms=193728-281914`：
超额的行在门外等的这 200-280 s 里**不持有 KV**，等到时被放行，其 conv-tier 条目已不在
（`cached=0`）⇒ 130K 全量冷 prefill（140 MB/token 口径，340 s）。`block_park=0` 全程成立：
**park 路径从未触发**，即排队行没有被挂到盘上保存，只有被丢弃一途。

**(3) 结论与靶点重排**

1. 层 2 轮转窗（调度）在暖深窗带**没有靶子**：mg=1 下 C4 已经 64 tok/s，`veto_*` 全 0。
2. 聚合的真正上限来自 **KV 驻留容量**：被准入的行步成本 ~10 ms/行，若能稳定驻留 6 行，
   理论上 6×13 ≈ 78 tok/s（比现在 C4 的 64 更高）。矛盾不在调度器，在"超额行拿不到也不保留 KV"。
3. 于是二开刀口变成两条，且都很具体：
   - **A 排队即 park**：让被 `kv-blocks` 挡住的行在等待前把已算出的块写进 conv-tier（现有 writer 路径，
     仅需在准入失败分支挂一次 queue），使放行时是 hydrate（~2 s）而不是 recompute（130-340 s）。
   - **B 容量本身**：见 §63.20（盘满）。
4. 生产定档（4 卡暖深窗最佳点）：**C4 @ 131K = 聚合 58-64 tok/s**；>4 行满窗在现容量下只会退化，
   排队深度应由 §63.20 修完再评估。

### 63.20 `/data` 将满正在把深窗复活打成冷重算（12-14 08:10，只读核查）

- `df /data`：**5822 GB 总 / 已用 5602 / 剩 221 GB（97%）**。
- 元凶：**186 个实验期 conv-tier 目录，合计 3977 GB**（`/data/cache/conv-tier-*`）。
  当前生产用的是 `conv-tier-s88six`（253 GB，`--conv-disk-gib 512 --conv-disk-ttl-min 0`）。
- 名义配额 512 GiB **不可达**：文件系统只剩 221 GB，写到 ENOSPC 时引擎的语义是
  "drop out here rather than failing a request later"（`src/engine/lm/conv_tier.rs:377-378`）——
  即**静默丢条目**，代价以后来的冷重算形式支付。§63.19(2) 实测到的两条 `cached=0` 正是该形状的现场。
- 建议（**未执行，等用户确认**）：保留 `conv-tier-s88six`，删除其余全部 tier 目录，
  可回收 ~3.7 TiB。单个最大宗：`conv-tier-prod-nvf.loop-20261211-2130` 397 GB、
  `s85c` 112、`q4loop` 98、`p4full`/`s95`/`s96`/`s97` 各 78、`patrain` 77、`pp` 57。
  这些都是缓存（非真值），删除的后果 = 相应会话下次复活变冷算，不会损坏数据。

### 63.19a 对 63.19(2) 的归因更正：冷重算不是盘满造成（12-14 08:15，只读复核）

复核 C6r2（同 boot 第二轮）：6 条流 tg = 13.67 / 18.03 / 18.33 / 18.50 / 18.55 / 28.82，
**没有再出现 `cached=0` 的 130-340 s 冷重算行**（r1 有两条）。⇒ r1 的条目缺失是**瞬态**，
第二轮已能 hydrate，因此：

- §63.20 的 `/data` 97% 是**独立的容量风险**（且两 boot 的 bench 日志里
  无 `No space left` / `trim` / `held to the cap` / writer-dropped 任何一行，已 grep 证实），
  **不能**当作 63.19(2) 冷重算的成因；清理盘不会直接买到本轮那个 6.6→9.6 的差值。
- r1 两条缺失的候选机制（都待证）：
  ① `130266`：该语料在本 boot 首次出现，上一 boot 结束时（23:41:57 `shutting down, 0 requests in flight`）
     writer 是否已把它落盘未证 —— 属**关停刷盘**问题；
  ② `130209`：上一 boot 已多次命中过，却在排队 250 s 后 `cached=0`，且 r2 又正常 ——
     指向**准入等待期间被驱逐、且驱逐先于刷盘**（`last_wait="kv-blocks"` 正是要抢 KV 块，
     引擎为放行别人会回收驻留块）。
- 二开靶点因此更精确（比 §63.19(3) 更强）：**排队/驱逐路径必须先保证 conv-tier 刷盘，再回收 KV 块**。
  若这条成立，`block_park=0`（全程未触发）就是这个缺口的外显症状：设计里本应有 park，实际没走。
- 取证方式（不需取卡的下一步）：在源码里定位 `kv-blocks` 等待者的块回收点，
  检查其是否调用 conv-tier `queue_blocks`/flush；若无，即为补丁位置（写侧已有现成队列，改动小）。

### 63.19b 收紧臂已生效的直证，与 `block_budget` 记账洞（12-14 08:20，只读）

boot `legion-4-20261214-074208.log` 自述：

    resident window budget on: rows past it queue instead of entering (AC922 #418) budget=524288 starve_s=600

⇒ 63.19(2) 表格里"收紧预算"臂是**真生效**的（clap 后值覆盖前值成立，非重复旗标被忽略）。
配合 `admission waited ... queue_ms=193728-281914`：超额两行按设计在门外排队等前面批次让位，
且 600 s 的 `--resident-window-starve` 从未触发（排队最长 282 s）——**没有强插**。

因此 C6 的聚合 6.6 / 9.6 不是"配置无效"，而是**容量的账面后果**：
4 张卡承载 4×131K 满窗，6 行必然排成两批，聚合按总墙钟平均自然掉到个位数。
与 r1/r2 的差（364→249 s）也对得上：r1 多付两次冷重算（130.1 + 340.5 s prefill），r2 全部 hydrate。

**两处记账/口径洞（值得单独修，属可观测性而非性能）**

1. `block_budget=0` 全程成立，但同一时刻 `queue_ms` 高达 281.9 s 且 boot 自述预算 ON：
   预算阻塞没有进准入账本的 `A_BUDGET` 计数（`lm.rs:8330-8395` 的 `Fit::Blocked` 分支记账）。
   后果：只看 ledger 会误判"预算没拦住"，正如本节初稿所做。**判据应改用 `admission waited` 行。**
2. `--resident-window-starve` 实际是 **600 s**（非此前记账的 90 s 默认）；`lane.env` 未显式设置，
   即本 build 的 `DEFAULT_WINDOW_STARVE_SECS` 为 600。以后引用该值一律以 boot 自述行为准。

**据此重排的可执行结论（覆盖 63.19(3) 第 3 条的优先级）**

- 生产语义已经正确（超容量排队而非塌窗），**不需要**为 C6 场景改调度器。
- 真正该修的是**排队行的条目持久性**：r1 里 `130209` 这类"上一 boot 命中过、本 boot 排队后 cached=0"的行，
  说明等待期间的块回收早于 conv-tier 刷盘。枪口：`last_wait="kv-blocks"` 的回收路径先 flush 再回收；
  `block_park=0` 全程是旁证（park 语义在此路径没被使用）。
- 其次才是 §63.20 的盘容量（独立风险，非本轮成因）。
- 聚合基线定档（4 卡暖深窗）：**C4 @ 131K = 58-64 tok/s**；跨容量并发以"排队时长 + 不出现冷重算"为验收，
  不再用聚合 tok/s 单指标评判（它把两批串行的必然等待算成"劣化"）。

### 63.19c 取消失归因的边界（12-14 08:30，只读 + 盘上核查）

r2 逐行明细（boot 074208，23:51-23:55）把 §63.19a 的"排队期间被驱逐"假设也否了：

| pt | cached | queue s | prefill s | decode tok/s |
|---|---|---|---|---|
| 130266 | 130240 | 75.8 | 8.1 | 18.5 |
| 130445 | 130432 | 112.5 | 7.7 | 18.3 |
| 130437 | 130432 | 142.0 | 7.2 | 18.5 |
| 130431 | 130368 | 171.1 | 7.7 | 18.0 |
| 130209 | 130176 | 0.006 | 0.7 | 13.6 |
| 130399 | **0** | 0.33 | **232.6** | 28.7 |

⇒ 排队 76-171 s 的行**照常 hydrate**（只补 7-8 s 冷尾），速度 18-18.5 tok/s 健康。
冷重算不是排队的必然代价。它每轮随机命中 1-2 条：r1 = {130266, 130209}，r2 = {130399}，
且 130209 在 r2 又完全正常（cached=130176 / pf=0.7 s）。**同一 boot 内、同一语料，一次命中一次全冷。**

已排除的成因（逐条有据）：

- 盘满：`df /data` 剩 221 GB，但两个 bench boot 的日志里 `No space left` / ENOSPC **0 命中**。
- LRU/TTL 驱逐：`trim`（`conv_tier.rs:1515-1526`）在 `ttl_min=0` 且 `held<=cap` 时**直接 return**；
  本 lane `--conv-disk-ttl-min 0 --conv-disk-gib 512`，盘上 253 GiB < 512 GiB ⇒ 不触发，
  故"条目被删"不成立（且 r2 无写盘即复活，说明文件一直在）。
- 索引缺项：boot 自述 `conv tier: 140275 blocks 620 states 252.2 GiB on disk (0 missing)`。
- 调度/准入：见上表，排队行无恙。

**剩下的唯一候选**：链在**本 boot 内被消费后退化**——即 hydrate 走的是"链上第一处 miss 即停"
（`stranded` 注释：`a hydration miss, where the walk stops`），若某次复活/驱逐把该链的部分块
从本 boot 索引里摘掉，下一次同链请求就会 walk=0 ⇒ `cached=0` 且**全量**重算（232-340 s，
与 pt 成正比而非与缺失块数成正比，正符合"首块即 miss"）。

**下一个判别臂（需 15 分钟取卡，不必大窗）**：同 boot 内对同一 131K 语料做
`warm → warm → C6 → warm`，每步只读 `conv tier: hydrated blocks=N tokens=M` 与 `request done cached=`。
判据：若某次 `hydrated blocks` 明显小于 2037 或 `cached=0` 复现，则机制坐实为"复活后链退化"，
枪口即 hydrate/回收路径的 per-chain 索引维护；若始终 2037/全命中，则该现象依赖并发压力，
需再分臂（同流 ×4 与异源 ×4）才能分离。

**本轮可交付的定档结论（不受上述未决影响）**

- 4 卡暖深窗最佳并发 = **4**，聚合 **58-64 tok/s**（同 boot 复现两次：64.0 / 58.4）。
- 每加一行边际步成本 **≈10 ms**（25→37→44→54 ms）；`veto_lend=veto_cache=veto_shape=0`，
  层 2 调度补丁在暖深窗带无靶子。
- 越容量（>4 满窗）表现为**两批串行**（6 行 r2 = 249 s），其中被准入行速度正常；
  聚合按总墙钟平摊必然低，**不可再当作劣化指标**（改用"被准入行 tg + 排队时长"两数）。

### 63.21 根因（代码级）：块池不足时**主动放弃冷层复活**，且不计不报（12-14 08:20-08:25，只读 + 已落观测补丁）

§63.19c 留下的"每轮随机 1-2 条 `cached=0` 全量重算"在源码里找到了确定的出口，
位于 `Worker::place` 的显存阶梯末端（`src/engine/lm.rs:9194-9212`）：

```
want = fresh + kv_keep + ext                     // 本行需要的块数（含磁盘要回填的部分）
if want > available: radix.evict(short)          // 先驱逐内存前缀缓存
if want > available: while evict_warm() {}       // 再驱逐暖序列
if want > available: saved.drop_tails()          // 再交还保存态尾块
if want > available && hydrate.is_some():
    self.hydrate_abort(hydrate, false)           // ← 放弃整次磁盘复活，"place on memory alone"
    fresh = take - resumed / KV_BLOCK            // resumed 退回"仅内存匹配"的值
```

要点三条：

1. **代价是不成比例的**：被放弃的是整条 hydrate 计划（producer 只停在窗口上限），
   于是磁盘上已就位的 2037 个块（约 2 GiB / 131K 行）全部作废，未匹配部分从 token 0 重算。
   实测口径吻合：r1 两条 `prefill_seconds` = 130.1 / 340.5 s、r2 一条 232.6 s，
   且都伴随 `cached=0`（不是"少命中一块"，是**零命中**）。
2. **观测为零**：调用传 `count=false`，`revive_aborts` 不自增（该计数器只记 tier 侧故障），
   且函数注释明写"room shortages give the plan up **silently**"。
   两个 bench boot 的日志里 `warn|error|No space|trim` 全 0 命中，正是此因——
   所以此前所有"冷层没起作用"的猜测都无法从日志证伪。
3. **与既有结论不冲突**：63.18/63.19 已否掉 lend / cache / geometry / shape 各 veto；
   本节给出的不是"窗不成"，而是**成窗前的准入把冷层红利丢了**。
   越并发越容易命中（C6 才出现，C1-C4 未出现），因此深窗 C6 的墙钟里
   除了"两批串行"的必然等待，还叠加了随机整段重算——这就是 r1 364 s vs r2 249 s 的差额来源。

**已落地（观测，不改行为）**：commit `db9bee5`

- `/health` 的 `conv_tier` 段新增 `hydrate_silenced` 计数；
- give-up 现场打一行 INFO：`conv tier: hydrate given up for room, placing on memory alone`
  （带 `prompt / take / resumed / free`，可直接与该请求的 `prefill_seconds` 对齐）。
- `cargo check --release --features cuda` 通过（6m53s，仅既有无关告警）；
  release 构建 `bin-obs1` 进行中（`eval/build-obs1.sh`，日志 `logs/obs1-build.log`）。
  此补丁**不改数值路径**，三门禁可免，重启窗口内替换即可。

**下一步策略候选（等计数器给出频次再定，两者都会改 batch 形状 ⇒ 三门禁）**

- 候选 1 **部分复活**：保留 producer 已产出的块，`resumed` 停在产出边界，只重算真正的尾部。
  代价小（块已经在手里），把"零命中 + 整段重算"变成"命中到边界 + 尾部重算"。
- 候选 2 **让路等待**：把该分支从"放弃并内存放置"改为返回 `Placement::Wait`，
  下一轮池子空了再走 hydrate（该语义现成）。代价是排队时长上升，需与 §63.19 的 queue_ms 分布一起判。
- 判据（4 卡 C6 夹具，同 boot 三测）：`hydrate_silenced` 次数、`prefill_seconds` 总和、
  聚合 tok/s、queue_ms p90。若观测显示生产真实流量下该计数为 0，则本票降级为纯卫生改动。

**旁证一致性检查（不新增成本）**：本次 boot 里 `block_park=0` 全程成立——
park 计数与这条 give-up 路径无关（park 是另一条准入闸门），故不能作为其证据；记录以免误引。

---

## 64 light-admit：溢出 prefill 槽（小残差行提前入窗）P0 排队判据通过，wall 维度留 4 卡复验（2026-12-15 16:0x-17:1x CST，dev GPU5 单卡，实现提交 0051634）

动机：12-15 早晨风暴账本显示深窗冷 prefill 期间，warm 小请求在准入队列饿死——本轮干净盘基线复现实测 warm queue_med 1063.5 s。机制 = 正常槽（max_seqs 6 + prefill_slots 2）被 93K 深行占据，warm 行只能等位。

设计与实现（分支 light-admit，基于 tier 树 cfe388e）：
- 溢出槽 = max_seqs + prefill_slots + 1，仅 --prefill-light > 0 时存在。sizing 全链对齐：TargetInfo.max_seqs、state_bytes×2、Executor slots、fit Sched、glm_par_out_rows。
- 准入判据：residual(prompt − 可 resume 前缀) + max_tokens ≤ TOKENS。probe_light 做 radix match+unlock、saved.peek、warm_match；图像行判重返回 None。
- plan_step：light_reserve 模式 light 行吃 budget/2，heavy 行吃 budget − reserve；take==0 时后续 light 行 continue。
- flag=0 全路径旁路；实测基线轮 light_admits=0，bit 中性成立。

dev 配对（同种子 911001/911501：4×93K 冷 + 4×2.9K warm；两轮均先清 conv-tier-light；chunk2048/batch4096）：
- 基线 boot-161719-l0：warm queue_med 1063.5 s / max 1072.7 s；cold wall_med 772.1 s；admits=0。
- 实验 boot-164302-l4096：warm queue_med 1.96 s / max 62.0 s（−99.8%）；cold wall_med 786.2 s（+1.8%，未恶化）；admits=4，block_light 峰值 4。

混淆与边界（诚实记账）：
- 实验轮 warm wall_med 423.8 s vs 基线 39.9 s：提前入窗后 GPU5 单卡 compute buffer 反复 cudaMalloc 失败（oom_lines 67 vs 44，1.7 GiB/次）拖住执行墙钟。这是车道 VRAM 限制，基线轮同样带 44 条 oom，不能归因调度机制本身；wall 维度需 4 卡复验。
- 已知风险：reserve 模式 light 行整 prompt 块预留可致 capacity Wait（block_light 即此计数）；溢出槽同刻仅容一条 light 行；probe 对冷 tier 残留判重方向保守安全。

复现与运维：tools/ac922/build-light.sh <name>；eval/lightprobe.sh（LIGHT=阈值 start/storm/parse/stop）；eval/lpparse.py 汇总。风暴重跑前必须清 /data/cache/conv-tier-light。

生产前条件：promote 需用户批准；建议 --prefill-light 4096 起步，双指标观察 warm queue 与 cold wall；改动影响 batch 形状 ⇒ 三门禁适用，非 bitwise 宣称。

## 64.1 4 卡复验判决：wall 维度通过，VRAM 混淆排除，灰度上生产（2026-12-15 18:36-19:0x CST，lane=bin-lightadmit @ cc337d79，生产形状 verbatim + 独立 tier 目录 conv-tier-la4）

配对风暴（同种子 911001/911501：4×158K 冷 +t10s 6×2.4K warm(prefix 2048)；两轮均先清空 tier；max-seqs 16 / prefill-slots 2 / chunk 4096 / batch 8192 / budget 1581056）：
- 轮1 boot-183802（flag off）：warm queue_med **272.4 s** / max 354.5 s；warm wall_med 20.2 s；cold wall_med 167.3 s；admits=0；oom=0。
- 轮2 boot-184756（LIGHT=4096）：warm queue_med **20.0 s**（−92.7%）/ max 71.0 s；warm wall_med **13.7 s**（较基线还快 32%）；cold wall_med 176.9 s（+5.7%，light 行吃 budget/2 reserve 的定价）；admits=6（6 条 warm 全走溢出槽，逐条串行 ~12.7 s 间隔 = 单槽设计预期）；block_light 峰值 4（背压记账正常）；oom=0。
- dev 单卡的 wall 上移混淆被排除：4 卡 compute buffer 余量下 warm 行入窗后无 cudaMalloc 失败，wall 不升反降。总 makespan：基线最后一行 ~375 s 完成 → 实验轮 ~85 s，冷行完成时刻基本不变。

门禁（boot 184756，eval/gate.sh 4）：BIN sha 身份匹配 cc337d79；warnerr=0；det×3 同 6-sha 集合、acc 6/6；IMG 3/3；undecl(call) PASS 无泄漏；ARCHIVE-OK。注意 det 夹具在无深窗争用时跑——light 行只在风暴中共现改变 batch 形状，这正是三门禁中"风暴形状另测"由本配对覆盖的口径。

裁决：**P0（dev 排队）+ P1（4 卡 wall）双通过，cold +5.7% 在预算内**。lane.env 固化：LEGION_BIN=bin-lightadmit + EXTRA 追加 --prefill-light 4096（备份 lane.env.bak-la4-1215T1836；回滚 = LEGION_BIN 指回 bin-6323.new 并去掉 flag 重启）。灰度观察 30 min 生产真实流量：warm queue、cold wall、admits、无异常定档。

## 64.2 灰度定档（2026-12-15 19:00-19:4x CST，boot legion-4-20261215-190049 = bin-lightadmit cc337d79 + --prefill-light 4096 + 生产 tier s88six）

- 生产形状固化：lane.env LEGION_BIN=bin-lightadmit，EXTRA 追加 --prefill-light 4096（admit-gather-ms 5 同行）；备份 lane.env.bak-la4promote-1215T1900。回滚 = LEGION_BIN 指回 bin-6323.new + 去 flag + restart。
- 40 min 观察窗：3 请求全浅暖路（queue_med 0.6 s / wall 0.5 s），warnerr=0，无 OOM，准入 ledger block_budget=0 / block_light=0，health/面板(:8077)正常。**定档通过（无回归）**。
- 窗口内无真实深窗风暴，light admit 未触发——机制生效证据以 §64.1 配对风暴为准（warm queue 272→20 s 中位）；后续生产出现冷风暴时按 admits>0 且 warm queue 不出现数百秒台阶做一次顺风复核（prodbill 口径），不再单独占卡。
- boot 18:13-18:35（bin-6323.new aafc945）与两轮复验 boot 均已 parchive 归档。

## 64.3 promote-watcher 退役记录（2026-12-15 19:4x）

watch-promote.sh（PID 2020592）曾在 18:20 静默窗自动 fire：生产切 bin-6323.new（aafc945，gate rc=0）。随后本线 19:00:49 以 bin-lightadmit（= aafc945 树 + light-admit 补丁 + §64.1 判决）重启生产并固化 lane.env，血统包含关系成立，watcher 判据已被覆盖。watcher 已 kill：若它在下一静默窗再触发，会把生产回退到无 light-admit 的二进制。注意 promote6322.sh 本身仍在 eval/，勿再挂自动。

## 65. 6 卡生产切换：新拓扑 + light-admit 全链生效（2026-12-16 00:33 CST，boot legion-6-20261216-003322，pid 10414，bin-lightadmit @ cc337d79d8a4）

- 停止原因核实：boot-190049（4 卡）日志 21:03 CST 干净截止；服务器 00:02/00:09/00:20 三连重启（运维 DIMM/插拔），进程随重启退出，非崩溃。bootend 归档 20261215-190049-c4-bootend.tar.gz。
- 拓扑变更（nvidia-smi 实测）：GPU0,1,2=V100-16GB node0 岛A 全互 NVLink2；GPU3=新增 V100-32GB node8 无 NVLink（SYS）=dev 专用，生产排除；GPU4,5,6=16GB node8 岛B 全互 NVLink2。legion-lane.sh 映射更新：6)→0,1,2,4,5,6（备份 legion-lane.sh.bak-6swap-1216T0031）。
- 配置 = 12-15 light-admit 4 卡定档全链 verbatim（lane.env 未改值，仅卡数）：--prefill-light 4096 / admit-gather-ms 5 / prefill-slots 2 / KV 294912+1310720 / budget 1581056 / groups 6-min 1 / MTP spec-k 分带 / NVFP4 fused / conv-tier s88six 512G TTL=0。备份 lane.env.bak-6swap-1216T0031。
- bootfacts 核对：六卡 kv_vram_tokens=279424 全一致；expert_cache 6887-8558 MiB/卡（合计 ~48.3 GiB，6 卡岛B三卡走 node8 pin，pinnable 234901 MiB 达标）；host kv_host_tier_mib=34400、expert_host_mib=67350；budget=1581056 starve_s=600；fused NVFP4 expert op 逐层确认；conv_tier walk=3 chains=4 blobs_ok=4 states_ok=2，无 mismatch/stranded。
- gate.sh 6 六项全绿（00:38 完成）：DET×3 同 6-sha 集合 acc 6/6、IMG 3/3 单 digest、undecl(call) NODRIFT、warnerr=0、ARCHIVE-OK 20261215T163839。VRAM used 12327-12984 MiB/卡，free ≥2375。
- 灰度观察窗（交还 :8090，用户真实流量）：判据 = warm queue 无数百秒台阶、风暴期 admits>0、warnerr=0、hit_rate 复活爬升正常；30-60 min 后定档。

## 65.1 6 卡灰度定档（2026-12-16 00:33-01:28 CST，boot legion-6-20261216-003322，n=171 请求）

- 结果：**定档通过**。OOM=0；WARN 8 条 = 7× conv-tier resume clamp（既有类别，4 卡历史同样出现）+ 1× hydrate gate expired；无 foreign holder 告警（GPU3 两进程为用户 avatar/TTS 服务，与生产岛无冲突）。
- 浅路：light n=83，queue p50=9.1ms；>3s 慢尾 12 条、max 30.6s、p90=8.0s。机制证据：6 次 "light row admitted to the overflow prefill slot"——真实 agent 流量下 light 行确实走溢出槽并行，无机制时这 12 条会排在深 prefill 后上百秒。尾部来源 = 单槽逐条串行（~12.7s/条，§64 设计定价），83 条浅请求下首次显形；无第二槽可加，不改档，若慢尾占比升高再议双槽。
- 深路：deep n=88，tg_mean=17.9；暖复活行（cached≈prompt）queue 仍有 48-111s 档 = resident-window budget 让位 prefill，属层 2 轮转窗管辖，非 6 卡回归。
- 专家缓存：lend 5 次（75-111ms），每次 restore 后 refill 10.5s 完成、hit_rate 回 0.94-0.96 —— 6 卡双岛下回填账与 4 卡同档且更快。
- 4→6 参数吸收审计：lane.env diff 证实 6 卡 = 4 卡 light-admit 定档全链 + groups/geometric 6 卡值，无遗漏项、无多余项。已知无害项：--served-model-name 重复出现两次（12-12 尾 + 12-15 追加），后者生效，不动。
- §60.10k 口径复核：227K 冷行 prefill 607 tok/s（4 卡 ~320，+90%）、该条冷 wall 459s vs 4 卡 811s（−43%）——6 卡收益主要由 chunk 12288 + 双岛 C2C 提供，符合"prefill-slots 族只整形不提速"的判决。
- 挂账不变：层 2 轮转窗（lend→can→rider）为聚合乘算唯一把手；tier-TQ V-only；conv-tier 记账补丁。

## 65.2 form A 判负销账 + 6 卡生产 formation 记账 + peer-stage 立项（2026-12-16 01:5x CST）

- **form A（LEGION_PIPE_ALLOW_LEND）结案**：同 boot A/B 判负且系重复劳动（两臂 veto_lend=0、formed 同为 4、max_decoding=2），与 §63.11(9) 早先裁定一致——§62.4(2) 已定"纯冷风暴期封锁位是 veto_shape 非 veto_lend"，调度层 self.lent 与 executor CacheLent 为同一事件两面（§60.24(6)）。深窗乘算前提仍是"深窗 KV 不占专家 VRAM"（omlx 式冷层下沉=形态 B 正解），不再从 lend 开关侧找把手。
- **6 卡生产 formation 记账样本**（boot legion-6-20261216-003322，n=171 真实流量）：formed=105 / nofm=209，veto_lend=0，veto_prefilling=131——与 form A 判负自洽：封锁主项是 prefill 占用而非专家借出。深 n=113 queue p50=20ms（浅路健康），p90=7073ms、最长 111s = 深窗复活让位 prefill，归层 2 管辖，非当前把手。
- **冷风暴真瓶颈（§63.11(10)(11)）**：主机侧专家供给未饱和——每卡 link ~20.5 GB/s vs C2C 单卡 68.5 / 同插槽双卡 133-135 GB/s（占用 ~30%）；整步等主机供给（exec_us 6.3-9s vs device_us 0.1-0.22s）。候选三条：在飞拷贝并发深度、DRAM 端口争用、64-token 碎粒度。
- **下一活票（修正后）**：唯一活票 = --prefill-peer-stage（serve.rs:528-540，位中性）。旧账 production-shape.md:84 判负但留了复核条款"只在单节点双卡、单 prompt 独跑形态重测"——新 6 卡拓扑每 node 三卡（0/1/2=node0，4/5/6=node8），冷行错峰时同 node 空闲 NVLink peer 的形态首次可满足；判据 = 位次1 prefill GB/s vs 基线 121，其余位次不变。② --long-alone-tokens 撤票：§66.12 run4/run6 已盖棺（三旗 max 闭合；alone 单降被 batch=16384 顶回 +0.02%；三旗同降 4096 = A 吞吐 -17.7%、C.queue +28%、排空 +20%，rider 病根"不在步长，在不在窗里"）。三张"不要碰"不变：expert-cache-reserve 2048 不调小、fill-prompt-room 无余量、prefill-keep-cache 0 保持。
- **配置卫生**：lane.env 第 35 行 --served-model-name 注释去重（legion-lane.sh:334 恒发同名，行为不变；备份 lane.env.bak-dedupe-1216T0145），下次自然重启后 argv 恢复单份，不为此单独起 boot。

## §65.3 上游 lend 链审计：层1回填票改判、层2设计前必读（2026-12-16 03:4x CST）

bump 范围再确认（legion-src-light 引擎基线 ffb3e7e，落后 origin/main 250 commits）。
扫描与在测票重叠的提交，命中 4 条全部在 lend→restore→refill 链上，且全部合了 main：

- `043e9bb` #320：短 prompt 多卡 lend 后**首解码步不再等整表回填**——lend 的专家改从
  host 读、after-step 并行收割 refill（round 27 同款，同 matmul 同输出，hash 全等）。
- `2ddcbc5` #353：lend 只 unmap staging 实际占用的 slot tails——**refill map
  265-306→3-5 ms/GPU、refill 线程 390-451→159-234 ms**；`LEGION_DEBUG_LEAN_LEND=0` 回退。
- `13e341e` #314：lend 在 refill 仍 mapping 时**等一步**再起（防半映射 cache OOM/Xid 31）；
  附 `--nvfp4-cache/--nvfp4-stage/--lend-audit`（默认 off）。
- `835409f` #158：lend 后 RAM 重复槽位后台灌最热缺失专家（`Class::Extra`），≥50% 覆盖才开。

**改判（记账，不立即动作）**：

1. **层1 restore 回填提速票 → 销**：上游 #320+#353 就是这条票的代码答案，且 bit 中性、
   AC922 2 卡实测数据齐全。我们原计划"量化回填带宽再决定给回填让窗"的观测臂不再必要——
   等 bump 吸收即可，不自研。
2. **层2 轮转窗（lend→can→rider）二开前必读这 4 条**：我们的判据是深窗 lend 令 `can`
   恒假、其余流沦为 rider。#320/#353 大幅缩短 lend 后的回填/mapping 时长，**可能把
   "can 恒假"的持续窗从 15-20 s 压缩到亚秒**——若是，层2 的收益前提是"回填窗内的
   rider 降级"而非"永久降级"，补丁形态要先在新基线上重测 deepprobe others≥2 档再定。
   二开刀口设计冻结，直到一次 bump 后 deepprobe 对照（判据：others≥2 tg 中位是否
   已自然抬离 0.3-4 档）。
3. **bump 优先级上调**：此前"bump 缓等作者"成立的前提是作者未动我们的病灶；现在
   lend 链 4 连票 + §60 的 revive 修复（生产 F1/F3 已含）说明作者正在这条线上推进。
   建议窗口 = tier-TQ 质量门之后、下一个自然重启窗；bump 目标含 #314..#353 链，
   验收 = 三门禁 + deepprobe 分带 + 冷风暴夹具三情景。撞车风险核查：
   我们生产树独有的 light-admit/prefill-light 链与这 4 条无文件级冲突预判
   （serve.rs / lm lend 路径有邻接，需实际 rebase 试编译裁决）。

## §65.4 bump 方向确认与冲突面盘点（2026-12-16 03:5x CST，只读，无卡）

用户裁定 bump 缓等作者主线合并，本轮只做"无重复工作、方向不冲突"确认。

- 引擎基线 ffb3e7e（#1195）落后 origin/main 250 commits（fetch 于 03:42）。
- **NVFP4 线 30 commits**：含 #314 VRAM expert cache 的 NVFP4 scale pool /
  `--nvfp4-stage` lend / `--lend-audit`、#333 单 token NVFP4 expert op（MMVQ bits，
  sm70 之外默认开）、#428 `--nvfp4-a4` 4K prompt 起步 warm、#411/#397/#382/#379
  one-Spark 文档与 README 复测。方向与我们的 nvfp4 落地线一致，无相反裁决。
- **lend 链 5 commits**（§65.3 已裁）：#320/#353 直接结掉我们的 restore 回填票；
  #314 的"lend 等一步再 stage"是轮转窗补丁要尊重的新语义。
- **与我们 patch 面的冲突预估**（ bump 时按此排雷）：`residency/host_tier.rs` 系
  （#37 一族 4 条）、`model/core/paged.rs`（#258 q8 页缓存）、`cuda/paged_attn/common.cuh`
  （5 条）——light-admit 与 tier-tq 移植在这四族上有手工 splice，bump 后需重跑
  本仓既有 tqunit/单测 + boot 干跑门。
- 结论：**不 bump、不并线、不动生产树**。tier-TQ 质量门（bin-tqlt @be5b601f4a4e）与
  peer-stage 判别按既定队列在生产空闲窗执行；bump 等作者合并窗口，届时以上冲突表为排雷清单。

## §65.5 6 卡真实流量账本（boot legion-6-20261216-003322，03:5x-04:1x CST 分析，无卡）

夹具：`eval/bandstats.py`（tg×同窗流数分带）、`eval/aggr.py`（60s 桶
streams_avg×agg_tg）。样本 = 本 boot 全部深请求（prompt>100K）。

- **分带表不再显示 0.3-4 塌方**（others=10 中位 17.9）——口径差：bandstats 把
  "整区间重叠"计为同窗，冷行 decode 期被计到的 others 多数此刻在 prefill，
  行本身仍在轮转窗。真实塌方看聚合桶。
- **聚合曲线双态**：冷风暴段（min 20-55，4×200K+ 冷入为主）2-4.4 流同载时
  agg_tg 只有 **14.7-17.6**；暖路段（min 70-120）1-2.5 流 agg_tg **22-27**，
  峰值桶 77.8/74.7（min 0-1，浅行 warm 为主）。即单流速率在冷风暴里被拖到
  ~5 tok/s 一档（16/3.25），与 15:18 4 卡那轮同形——**6 卡没有解除冷风暴串扰，
  只抬高了地板**（深行中位 23 vs 4 卡 ~17）。
- `veto_lend=0 / veto_prefilling=131`（03:52 ledger 行）与此一致：现形封锁是
  prefill 占用，非专家借出；层 2 轮转窗仍按 §65.3 冻结待 bump。
- **把手次序不变**：①冷风暴整形（层 0 配置已定档 prefill-slots 2 / gather-ms 5，
  残余=深行冷入的引擎步独占，属层 2/3）；②tier-TQ 削复活与流读税（质量门已排）；
  ③peer-stage 判别（已入同窗队列）。

## §65.6 两路并发 prefill ≈ 2-3× 单路的机制分解 + coldpf 口径更正（2026-12-16 04:2x CST，只读，无卡）

**口径更正（先行）**：`eval/coldpf.sh` 旧过滤 `(prompt-cached)<2000` 选的是**暖增量行**
（cached≈prompt），不是冷行；§65.4 里"rank1 冷 GB/s 中位 34.5"一段据此写成，作废。
已改为 `(prompt-cached)>0.3×prompt 且 prompt>100K`（真冷行），pspair 判别臂的账单同步纠正。

**真冷行账本（boot legion-6-20261216-003322，13 行，`eval/coldpairs.py` 口径）**

| 同槽并发数 | n | pf_s 中位 | MB/token（每新 token 引擎读字节） |
|---|---|---|---|
| overlap=0（独跑） | 11 | 194.1（93.9-407.0） | 中位 79（75-94） |
| overlap=1（两路同槽） | 2 | 346.0（132.8/559.2） | 101 / 150 |

**分解（代码锚点：`lm.rs:12305 log_done` + `lm.rs:12854 done_timings`）**

1. **测量语义**：`prefill_seconds = started→first_token`，包含请求在 `--prefill-slots 2`
   槽内的全部轮转等待——两路冷行交替 micro-chunk 时，每行的 pf_s 里有一半是**对方的步**。
   同尺寸两行 ⇒ 各自 wall ≈ 2×独跑，这是时间片轮转的直接读数，不是额外损耗。
2. **字节记账放大**：`prefill_model_gb` 取"请求存活期引擎步读字节"，且注释明示
   *a batch's steps count once for each request in it*——共享步对两行都计一次。
   MB/token 从 79 → 101/150 的大头是**记账重复**，非真实翻倍搬运。
3. **真实增量项**（超出 2× 轮转的部分）：同窗有解码行时，冷行还要与 decode 带抢步预算，
   559.2 s 那行（177K，decode_tok_s=16.1）即三方抢窗形状；micro-chunk 间同热度窗口被
   另一行的路由集稀释，专家重读税上升——量级远小于 1、2 两项。
4. **VRAM 溢出假说不成立**：顶格记账在 conv-tier（盘侧），VRAM 侧
   `--prefill-chunk 4096 --prefill-staging-reuse true --prefill-slots 2` 为定档；
   `prefill_link_gb_s` 4-9 GB/s、roofline 3-5 %，链路远未饱和——**瓶颈是串行化（latency），
   不是带宽或容量**。

**推论**：降总 wall time 的正确把手不是压 pf 并行度（层 0 已判 `--prefill-slots 1` 负收益，
§65 前文 ps1 判负），而是（a）冷风暴错峰（`--admit-gather-ms 5` 已定档）；
（b）砍冷算本身（同刻去重 ⑥ / SpecPrefill，层 3）；（c）读数纪律——聚合口径要看
60 s 桶 agg_tg（`eval/aggr.py`），不能拿 per-request pf_s 直读并发效率。

## §65.7 pspair 账单口径注记（2026-12-16 04:3x CST，只读，无卡）

`eval/pspair.sh` 的 121 GB/s 基线出自**4 卡冷风暴逐位次**账（§66.12 表，位次 1 独跑）；
pspair 形状是 **2 卡（0,1=node0）单条 262K 独跑**，绝对值不可直比（切分度不同，每卡
micro-chunk 的专家乘积份额变化）。**判据 = 同 boot 内 off vs on 的 rank-1 冷行 GB/s 配对**
（`coldpf.sh` 修正后口径：真冷行），121 仅作参考锚。off 臂自身即新基线，on 臂增益
<0（同 boot 配对）即维持 §66.12 判负结论、销票。

## §65.8 静态账：冷 prefill MB/token 为什么是 79 而非 24-30（2026-12-16 04:4x CST，只读，无卡）

模型常量（GGUF header，shard1）：48 层、512 专家/层、top-10、expert FFN 2560×640×3 矩阵、
NVFP4 0.5625 B/值 ⇒ 单专家 = 4.915 M 值 × 0.5625 = **2.765 MiB**；全专家 = 512×2.765×48 =
**65.2 GiB**（与 expert_host 74.2 GiB 同量级，差值为 shared/attention/嵌入）。

micro-chunk 的激活覆盖：4096 token × top-10 = 40960 (token,expert) 对摊到 512 个专家，
每专家均值 80 对 ⇒ **每个 micro-step 每层几乎全部 512 专家都要在场**（激活数 ≈ 512×(1−e^{−80})→512）。
于是每 micro-step 的权重流 ≈ 65.2 GiB（未被 VRAM 缓存命中的部分走 host），
摊到该 chunk 的新 token：

- chunk 1024（`--long-pipeline-micro 1024`）：65.2 GiB / 1024 = **66.7 MB/token** —— 对上实测 75-94 的中位段（余量是 shared 专家、attention、KV 写）。
- chunk 4096：16.7 MB/token —— 这就是 §60"62K pp 崩 3.4×若缩 chunk"的账的另一侧：**chunk 越大，每 token 摊销的专家在场费越低**，但单步时长↑、decode 带等待↑（rider 税）。

**结论**：冷 prefill 的每 token 字节 = "每 micro-step 全专家在场 × step 数 ÷ token 数"，
是**覆盖度算术**，不是链路饱和（link 4-9 GB/s，roofline 3-5 %）。同尺寸独跑 vs 两路的
MB/token 差（79 vs 101/150）按 §65.6 的记账重复 + 稀释解释。二开候选（与轮转窗票正交）：
**冷 prefill 按专家分桶调度**——把同层激活专家集相近的 token 子块聚到同一 step（提高每次
expert 在场的摊销 token 数），等价于把 chunk 效应做到专家维度，字节不动、位中性待定。

## §66.13 NVFP4 深窗 decode 每 token 权重流静态账（2026-12-16 04:3x CST，只读，无卡）

模型头实测（`Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf` GGUF kv）：
`block_count=48, expert_count=512, expert_used_count=10(top-k),
expert_feed_forward_length=640, expert_shared_feed_forward_length=640,
embedding_length=2560, 37 层 MoE（recurrent 标记 1 的层非 MoE）`。

- 每专家 = 3 matmul × 2560×640 = 4.92M 参数；NVFP4 ≈ 0.5625 B/参数 ⇒ **2.77 MiB/专家**。
- 每 MoE 层路由读 = 10×2.77 + shared 2×2.77 ≈ **33.2 MiB**；37 层 ≈ **1.23 GiB/token 全走 host 上界**。
- 实测 decode 320 GB/s ÷ ~25 tok/s ≈ **12.8 GB/token** ⇒ 其中 MoE 权重流 ≤1.23 GB，
  **≈90 % 的每 token 读字节不是权重流**。
- 归属：q8_0 KV 的 top-k gather（深窗 ~2K token/次 × ~0.6 MiB，与 host-wait 26 % 账吻合）+
  attention 计算张量 + **`decode_model_gb` 的共享步重复记账**（§65.6 分解第 2 项同源）。
- 含义：专家命中改善（tier-TQ 削流读、+13 % 常驻槽）动的是这 10 % 里的 host 份额；
  61 % "专家乘积"旧口径在 NVFP4 线上要按本账重读——它统计的是 model_gb 里的类别份额，
  含重复记账放大，不等于字节流里的权重搬运份额。bump 后 deepprobe 重测时一并核对。

## §66.14 上游 +18 提交扫描（2026-12-16 04:5x CST，只读，无卡）

`HEAD..origin/main` 新增 18 条（§65.4 盘点时落后 250，作者主干在动）。与我们直接相关的四条：

1. **`3a884a3` #445 Q8_0 MMQ on V100（sm_70）**：#836 的 Legion q8_mmq op 编译到 sm_70，
   在 Volta 上跑 ggml 自己的 tile 码 + dp4a，**逐位等于 ggml bits**（`legion q8-mmq-check --fast 0` 全形状验证）。
   收益形状=9-16 token 的窄 verify 步：ssm_alpha/beta 0.55×、hc inject 0.61×、hc down 0.79×、
   shared expert gate/up + attn k/v 0.87×（对 ggml 三-launch 路径）。
   **MTP verify 窗正好是 1+3 行窄列形状**，这条是白捡的 decode 侧把手；sm_70 门放开后
   `beats_ggml_volta` 判定在载形状（≤5 tiles × 16 列、每 tile 16+ CTA）。
2. **`1e65d15` #454 n-gram fill 线程泡**：锁表 n-gram 每步起 4 线程 pin/join，16 用户时 GPU 首 launch 前空转
   ~1.15 ms（fill 1152→9 µs @4 用户）。改每线程 ≤4096 行拷贝后 fill 1152→47 µs。我们 spec mtp +
   `--spec-max-rows 63` 的 6-16 行带同形状受益。另 Q4-35B-A3B 的 [2048,8192] 宽链走 chain-table
   （17-48 token 0.53-0.63× cuBLAS、逐位）——q4a3b 线适用。
3. **`3db8d94` #450 GDN conv fold 去 SM 门**：折叠此前要求 value heads 留 ≥8 空闲 SM，
   **qfn 的 48 value heads 被挡在门外**；现在门去掉且 qfn 实测 prefill +1.6-2.3%（GB10 数据，
   Volta 需自测）。逐位（"Same values in the same order, same bits"）。
4. **`4985ba5` #457 `--gdn-state bf16`（opt-in）**：DeltaNet 递归态 F32→BF16 驻留，池尺寸/
   saved prefix states/KV fit 都按 BF16 字节——**GDN 状态 RAM/盘足迹 −50%**，直接减轻
   复活链的 state sidecar（本 boot 记账对象）与 hydrate 体积。非 bitwise（opt-in 档），
   若要上必须全链质量门；默认 off 不影响 bump。

其余 14 条（DGX Spark 主线的 QSA F16 注意力、BF16 A4、Gemma、meta 设备）对 sm_70 生产不生效或形状不符。

**行动**：bump 仍按用户决定缓行（等作者合并窗），但 **`#445` + `#454` 两条列入 bump 后第一批
backlog**——都是逐位/低风险的 decode 窄步把手，正打我们的 MTP verify 与 16-user 带。
判据：bump 后 deepprobe 短窗 C16 聚合 vs 现产 cc337d79d8a4，配对同 boot ≥3。

## §66.15 上游 12-16 增补：三条直接命中 AC922 的 bump 观察项（2026-12-16 04:5x CST，只读 fetch，无卡）

`origin/main` 新增 18 条中：

1. **`3a884a3` #1210 Q8_0 MMQ on V100**：Legion 的 `q8_mmq` op 放开到 sm_70，
   专打**窄 verify-step 权重**（MTP 草案验证的 9-16 列形状）——ssm_alpha/beta 0.55×、
   hc inject 0.61×、hc down 0.79×、shared expert k/v 0.87× ggml。我们 6 卡生产
   `--spec mtp --spec-k ≥2` 的 verify 行正落在这个形状带；bump 后 decode 带第一批收益。
   冲突面：`src/model/q8_mmq.rs`（我方 +1 提交）。
2. **`1e65d15` 16-user decode 免 n-gram gather 线程**：锁表行拷贝从 rows/64 线程改
   ≤4096 行/线程，16 用户步首 launch 前 GPU 空闲 1.15 ms→47 µs。我们 `--max-seqs 16`
   + MTP n-gram 同形状；C=8..16 档聚合直接受益。冲突面：`src/residency/lookup_table.rs`（+1）。
3. **`4985ba5` `--gdn-state bf16`（opt-in）**：DeltaNet 递归态 BF16 驻留，pool/保存态
   字节减半 ⇒ 同预算下 **KV/态容量翻倍**。对 1M 档与 hydrate 流量是容量票；非 bitwise，
   过三门禁才谈。冲突面：`src/model/core/state.rs`（+1）。

其余：`4ecc1c7/--qsa-attn-half` 与 `f6968f6/gdn_pipe` 门限都在 CC 12.x（GB10），sm_70
不取；`7ebc8e3 --nvfp4-a4` warmup 是 DGX Spark 账，Volta 无 W4A4。bump 排期不变（§65.4），
本三条进"合并后第一批复测"清单：量尺 = deepprobe C8 聚合 + done 行 decode_tok_s 分带。

## 63.1 conv-tier 驱逐策略：slru 二开落地（2026-12-18，`slru-tier` 分支，基 `14456808`）

**病根（07-30 生产 boot 取证）**：`trim()` 按 `last_used_ms` 排序驱逐，但全仓无人
在命中时刷新时钟（`touch()` 零调用者），实际语义 = 写入序 FIFO。冷风暴的 scan/flush
突发把活跃会话的前缀块整体挤出去：同一轮里 prefix-lost 行 pf 391-436 s，kept 行
8-10 s（40-47×放大），重算吃掉 74-82% 的 prefill 墙钟。另见 4657 个 state sidecar
（113 MiB/个）占满 512 G 配额后只剩 41 个 block 的位置——驱逐把"最不该死的链"杀了。

**机制（对齐 sushi `slruPickVictim`，字节口径）**：新增 `--conv-disk-policy fifo|slru`
（默认 fifo = 现行为 bitwise 不变）与 `--conv-disk-state-pct N`（默认 100 = off）。
slru 臂五点：

1. **读路径喂时钟**：`HydrateTask::plan()` 每完成一次真实 walk 就 `touch(chains[..m])`，
   `hits += 1`（封顶 3）——命中即证据，不看写入序。
2. **second-sighting 保护**：`hits >= 2` 入 protected 段，驱逐先清 probationary（单次
   过路件），大冷扫不再掩埋工作集。
3. **75% 份额上限**：protected 字节 ≥ 目录 75% 时限制解除，防"全保护"把硬墙变软。
4. **state 分区先死**：`(state_bytes >= cap * state_pct/100)` 时同一时钟序内 sidecar
   排在块前——sidecar 是链尾附属，块才是 walk 的依赖。
5. **孤儿级联**：块被驱逐后其 children（BFS）同批驱逐，不再留"prev 已死"的僵尸链占额。

**记账**：`BlockEntry`/`StateEntry` 增 `hits`（`#[serde(default)]`，不 bump FORMAT，
降级安全）。`trim_slru` 的 `unlink_*` 修复一处自死锁：同一语句内 `*bytes.lock() =
bytes.lock()...` 对非重入 Mutex 双取（守卫存活至语句末）——改为先绑守卫再算差值。

**验证**：服务器 `legion-src-slru`，`cargo test --release --lib conv_tier` **19/19 全绿**
（fifo 回归 17 + slru 新案 2：state 分区/级联、second-sighting 护窗）。

**实验夹具**：`eval/s104slru.sh`（s95tail v2 安全模型：预解析三臂二进制、/v1/stats +
done 行静默门、EXIT trap 恢复生产；lane.env 副本注入 LEGION_BIN）。三臂 = base
（bin-bump1217b）/ slruoff（bin-slru + fifo，回归）/ slru（bin-slru + slru + state-pct），
每臂全新 conv 目录 × 2 boot × 2 风暴（s93storm 6×262K + 暖探针）。判据：light-row
resume_ratio ↑（现 ~0.99 但风暴内塌）、风暴 wall/agg 不劣、queue p90 不涨、probe_mins
谷值抬升；三门禁 det/quant+divprobe+NIAH（slru 改变驱逐时序，非 bitwise 宣称）。

