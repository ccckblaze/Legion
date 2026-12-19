# LLM/refs — 参考仓索引

AC922 项目的**第三方/生态参考克隆**统一收纳于此（2026-11-30 迁入）。本目录不是工作树：所有生产与二开在 `LLM/Legion`（主力引擎）、`LLM/ac922-strata-nvfp4`（成果发布仓）、`LLM/Strata-V100-nvfp4`（自有线）、`LLM/ac922-llama.cpp`（开发 checkout）进行。

- 更新方式：`git -C LLM/refs/<name> pull --ff-only`（保持只读，不在此提交）。
- 历史文档（`AC922-bringup-runbook.md` 等）中的旧路径 `LLM/<name>` 一律读作 `LLM/refs/<name>`。
- HEAD 列为迁入时（11-30）的本地指纹。

## Strata 引擎家族

| 目录 | 上游 | 角色 | 关键锚点（被裁决引用的提交/路径） | 状态 |
|---|---|---|---|---|
| `Strata` | Niko1221/Strata | **引擎真主干**。我方 nvfp4 引擎基线 v0.2.13-nvfp4.1（`b08a70078`）所在 | main `13eedf55` 起 167 commits = 下个 tag 必含增量清单（MMQ row-id OOB ×3、#5697 CC parked 驱逐归还 RAM、#5715 会话内存公式、NVFP4 down-kernel overdispatch） | 活跃侦察 |
| `strata-nvfp4` | sergqwer/strata-nvfp4 | Strata 的 **NVFP4 发布线**（4×V100+256G 同代机）。旧生产线基座，已由成果仓接管 | 定档 `b08a70078`；纪律=等 `-nvfp4.x` tag 整版 bump、不 cherry-pick；工作树含 7 个本地 launcher 残留件 | 停维归档（11-30 用户决定，不再等 tag；机制迁移见 runbook §432.06） |
| `Strata-V100` | jmnargi/Strata-V100 | **姊妹机**（2×V100-PCIe 线）——同族 fork，大量可平移实现与实测表 | `docs/NVFP4.md:296-307`（2卡阶梯 68.8、decode 窗分解 35.6ms）；`qpn2_nvfp4.cu`（⑧平移源）；`e52a4eed`（HC_Q8）；`53a36c9b`（TOPK_COMPACT+parity 测试）；`36bd991b`（topk 实测 json）；`f11a3b3f`（QPN2 guard） | 活跃侦察 |
| `Strata-AC922` | eelgaev/Strata-AC922 | AC922 移植族（DPv4.1 世代，早期形态参照） | — | 冻结 |
| `strata-ac922-dpv4.1-F-1017` | isaac-bj/strata-ac922-dpv4.1-F-1017 | DeepSeek-V4.1 F-1017 参考线 | — | 冻结 |
| `super-ac922` | Sak-114514/super-ac922 | AC922 特调线（BMC 风扇/电源件来源） | `ac922/operations/bmc/`：`boot_guard.py`/`boot_pin.sh`/`restore.sh`+unit（runbook §9117 任务已移植） | 已吸收（保留对照） |

## 竞品与上游侦察线

| 目录 | 上游 | 角色 | 关键锚点 | 状态 |
|---|---|---|---|---|
| `1Cat-vLLM` | 1CatAI/1Cat-vLLM | 社区最活跃参考栈（11-14 曾 +290 commits） | `c5efe9f0a0`（retention-default 事故，同几何 4×V100——冷/缓不对称与 DRIFT-UNIQ 共案参照）；`b0785d5048`（host-tier 驱逐设计书：age+reuse、三水位、60s grace）；`vllm/v1/worker/gpu/spec_decode/draft_vocab.py`（`d3ada834ce`/`ced73ef5c3`，T3 草稿词表生产形状）；`4392c58536`（MTP 40-row 口径）；`profile/sm70-round-cost-ledger`（`a132e725`，T7 责任田模板）；`serve/replicas.py`（多栈并发线索）；新（12-02..08，本轮 +291）`bc0c16c5d0`（**SM70 上自述 100 % 无损的 Dynamic MTP5 / EntMTP-Async**）、`458226f13d`（MTP4 每轮 −2.12..2.32 ms）、`9ad5baa65b`（默认草稿词表保留 Flash-Next 角色/工具 token）、`ce8bfdb81b`（DFlash 草案越出原生上下文的守卫）、`e485976e9c`（延迟 shared-expert 门控修复） | 活跃侦察 |
| `ac922-monster` | Sak-114514/ac922-monster | monster 竞品线——小窗 tg 标杆（bench 对比栈之一，HumanEval S1 修复的对照对象） | 小窗 tg/PP 对比基线；满窗上限核查（258K vs 262144） | 对比栈 |
| `ac922-flashnext-lab` | Sak-114514/ac922-flashnext-lab | Flash-Next 实验场 | — | 冻结 |
| `IBM-Ac922-1cat-LLM` | rgajfullin/IBM-Ac922-1cat-LLM | IBM 官方 AC922×1Cat 部署记录 | 工具链/驱动门禁（CUDA ≥396.26 等） | 冻结 |
| `Duo` | inclusionAI/Duo | PD 分离 / EPLB 专家并行调度框架（结构性并发与路由的对照读物） | 工作树含 3 个本地实验残留文件（随迁保留） | 挂账读物 |

## llama.cpp / 量化族

| 目录 | 上游 | 角色 | 关键锚点 | 状态 |
|---|---|---|---|---|
| `llama-cpp-turboquant` | TheTom/llama-cpp-turboquant | TurboQuant KV 量化原语出处（Hadamard+Lloyd-Max tq4） | ⑨TQ 备胎与 Legion tier-TQ（V-only）路线的概念源 | 活跃参考 |
| `ComfyUI-TurboQuant` | Scottcjn/ComfyUI-TurboQuant | TQ 在图像/3D 管线的应用面（与 I2V 线交叉） | — | 冻结 |
| `llama.cpp-v100` | 1115714829/llama.cpp-v100 | V100 专用 llama.cpp 分叉（姊妹生态，11-27 仍在动） | — | 活跃侦察 |
| `v100-skinny` | dnv2003/v100-skinny | V100 裁剪/瘦身参考 | — | 冻结 |

## 内核与硬件适配族

| 目录 | 上游 | 角色 | 关键锚点 | 状态 |
|---|---|---|---|---|
| `power9-nvidia-nvlink2` | eelgaev/power9-nvidia-nvlink2 | POWER9×V100 NVLink2/ATS 补丁与指南 | `guides/power9.md`（P9 有 VSX 无 P10-MMA 的边界口径出处）；NVLink2 补丁已应用到我方构建线 | 已吸收 |
| `flash-attention-legacy` | sirCamp/flash-attention-legacy | sm70 FA 参考线之一 | I2V/3D 管线与 CPU 编码路线交叉验证 | 参考 |
| `flash-attention-v100` | ai-bond/flash-attention-v100 | V100 FA 另一路线（11-14 有更新） | 同上；GPU 编码器"BF16+FA 大图 cosine 差 11.2%"结论的语境 | 参考 |

## 复核命令（在新路径下重放）

```bash
cd ~/Projects/LLM/refs
git -C 1Cat-vLLM log c98a8d6648..HEAD --oneline | head -40
git -C Strata log b08a70078..HEAD --oneline | head -40
git -C Strata-V100 show --stat 36bd991b e52a4eed 53a36c9b | head
git -C 1Cat-vLLM show c5efe9f0a0 b0785d5048 4392c58536 --stat | head -30
```

### 同步记录（2026-12-13，25 仓）

```bash
cd ~/Projects/LLM/refs
for d in */; do [ -d "$d/.git" ] || continue; git -C "$d" fetch --all --prune -q; done   # 更新用 merge --ff-only，勿 pull
git -C sushi log --oneline --since=2026-12-10 | grep -iE "loop|exit-cos|expert_stream|prefix"
git -C sushi show 6932ee7 -- src/encoder/qwen4_loop_fold.zig | sed -n 1,40p
grep -rn "setVisitSchedule" sushi/src/expert_stream.zig
```

本轮增量（fetch 后快进）：`sushi +509`、`1Cat-vLLM +291`、`loopedqwen-next +33`、
`loopedqwen +15`、`Strata-V100 +147`、`MFlashKV +6`、`llama-cpp-turboquant +65`、`llama.cpp-v100 +2`、`nvdriver +1524`。
未动工作树（有本地改动或已分叉，**不等于最新**）：`Strata` 落后 153（分叉，仅 fetch）、
`strata-nvfp4` 落后 1301、`Duo` 脏 3 文件落后 1、`super-ac922` 脏 1、`strata-nvfp4` 脏 7。
其余 10 仓无新增。

## 循环结构与量化折叠线（loop / NVFP4 二开的最近邻读物）

| 目录 | 上游 | 角色 | 关键锚点 | 状态 |
|---|---|---|---|---|
| `loopedqwen` | jasontitus/loopedqwen | **vLLM 侧的 Looped Qwen3.8-Flash-Next 适配**（我们 qfn-loop 的第三方对照组） | `6eb74bd`（12-05：把 `ignored_layers`/`modules_to_not_convert` 传播到额外 loop-pass 层）—— 正是 loop×量化的槽位重映射问题，与我们"scale 随槽位重映射"二开同题；新 `24e130a`（12-09，PR #12 fast/slow 动态深度：H20 上 `L_eff` 48.2L 拿到 t3 分数、对 v22_t3 吞吐 +56 %、墙钟 −37 %，但需训 sidecar）、`6d56882`（12-06 Floodgates masked drafting under loop，作者自述未测吞吐） | 活跃参考 |
| `loopedqwen-next` | jasontitus/loopedqwen-next | 同上，Qwen4-Exp 代（`vllm_looped_qwen4_exp`） | `4345f54`（12-05，issue #5 同修）—— q4-35b-a3b loop 的外部实现口径；新 `9573e17`（12-05，README 记录"drafter under the loop on Strata"首跑）、`e3c3dff`（12-05，修 double-tanh 并把 `loop_cd_ref` 默认对齐 `first`）、`c1da462`/`6561df5`（12-06/07，TP 下 shared-expert LoRA 部分和保全） | 活跃参考 |
| `sushi` | beamivalice/sushi | **loop 运行时机制的主要外部实现**（Cooler/Metal 侧，含 LoopCD、折叠主干、专家日程） | `9af6eb8`（12-05，#505）折叠主干校准；新增（12-10..13，本轮 +509 commits）：`6932ee7` folded_trunk 零 adapter 税、`ad144cb` loop 缓存晋升加供体上限、`5e618d2` GDN 草案回滚写固定环槽、`7678ac1` PLE 预热叠在 mtp_draft/Layer0 后、`03c3c11` 边界追踪器、SLRU 一族 `f298fbf`/`ce4cfc8`/`f716c3f`。逐条迁移评估见下节 | 活跃参考 |

### loop 可迁移机制（12-13 同步后的裁决）

背景：Legion 侧 loop 已判负不进生产（§59.16 深窗空回复、§60.10 矩阵 t2 wall +101.6 %/tg −47.1 %）。下列把手改变的是"翻身成本"，不改变该判决。

| 把手 | 来源 | 机制 | 对应我们的缺口 | 代价 |
|---|---|---|---|---|
| **每层访问次数进专家调度** | `sushi/src/expert_stream.zig` `Engine.setVisitSchedule(visit_layers: ?[]const u16)` → `prefetch_ops` | loop 把展开后的访问日程显式发布给专家流式层，驻留/预取按真实次数计价 | Strata fork 的 `--loop-expert-weight F` 魔法系数的正确形态；Legion 现无（`visit_schedule` 全仓 grep 空） | bit 中性，最小 |
| **零新 kernel 的 mixer 融合** | `sushi/docs/qwen4-arch.md` "Zero-new-kernel fused execution" | 载入期把 `entry_a_t`/`mix_a_t` 重排成转置堆叠、`entry_b_t`/`mix_b_t` 拆分；运行时 `entryNormConcat→loraDown→entryUpMix` 无中间 delta 缓冲、cross-pass 走就地 `crossUpMixInto`；13 个预折叠 LoRA 目标按组并成**一次** `loraDown` + 就地 `loraUpAddInto`（含加在 top-k 之前的 `mlp.gate.lora_proj`） | §59.33 判的"row-unbatched mixer cost"，不动权重 | 布局/派发层改动 |
| **折叠主干（零 adapter 税）** | `sushi/src/encoder/qwen4_loop_fold.zig`（`6932ee7`） | 离线 dequant → `W + (a_t@b_eff_t)^T` → 按原表示重量化 → `folded_trunk.safetensors`（带 `adapter_sha256`/`base_trunk_sha256`/`core_start/end`/`coda_layers`/`rate_n` 自校验）；运行时 `LayerLoraGpu == null`，LoRA 派发归零 | mixer 项终极形态；字节量不变 ⇒ slot/预算假设不动 | **非 bitwise**，须过三门禁 + NIAH |
| **MTP-under-loop 走扩展回滚** | `sushi/docs/qwen4-arch.md`（extra-pass `LoopLayerExtra` 槽在 MTP 部分接受时随 pass-0 一并 `rollbackQsaAux`）；`5e618d2` 回滚直写固定环槽 | 不新建 host-cycle verify 路径，而是让既有 MTP 回滚钩子覆盖 extra-pass 的 GDN/QSA 槽 | 我们原设想的"per-pass undo record"周级件的轻量版 | 需 loop 与内置草案共存（sushi 仍拒外部 `--drafter`） |
| **LoopCD-Hidden（多行感知）** | `sushi/docs/qwen4-arch.md` + `usage-loop.md:96`；`loopedqwen-next e3c3dff`（ref 默认 `first`） | 隐藏态外推 `--loopcd-omega`/`--loopcd-ref`，joined 多行解码里按 per-row `thinking_mask` 逐行生效，`omega==0` 或 mask 全 0 时 0 次派发；实测 DSV T=2 85.5→86.4 tok/s（≈免费）换 token 效率 | Legion 只解析不实现，且**加载即拒绝** `loop_cd_omega != 0`（`src/hf/loopq4.rs:153`） | 质量票非速度票，需按 token 数口径验收 |
| **loop 形状必须进缓存键** | `sushi/src/qwen4_prefix.zig`：SSD 命名空间以 `LoopKey{depth, digest}` 加盐，extra-pass 状态在 RAM/SSD 两级 checkpoint pack/unpack | 不同 depth/adapter 的条目永不互洗，且复活携带 extra-pass 状态 | 我们 §1991 的 digest-foreign 现象 + 12-12 那次跨 boot 复活污染（§60.10e）；loop 若将来上生产，conv-tier 不加 depth 键则 262K 复活必错 | 键格式变更，旧件失效 |
| **逐 token 自适应早退（无需训练）** | `sushi/docs/usage-loop.md` `--loop-exit-cos <0.95..1>`（默认 1=off；`0.999` 最严 / `0.98` 平衡 / `0.95` 最快） | `depth >= 3` 时比较相邻 pass 的隐藏态余弦相似度，收敛即跳出剩余 pass，把"每 token 固定 T 遍"变成"按 token 变深度" | 唯一不动权重的墙钟把手：q4a3b t3 的 wall +225.7 %/tg −65.0 % 里，超出层数算术的部分可由此收回；qfn t2 用不上（无可减深度，见 §59 末注） | 上游当前仅 DSV41 实现；数值路径变化，非 bitwise |

不迁：`loopedqwen` fast/slow（需训 sidecar，且 t2 无深度可减，见 §59 注）、Floodgates 探针（未测吞吐）、`--loop-expert-weight` 字面量（仅 Strata fork 有，形态劣于上表第一行）。

顺带命中非 loop 两条在测项：`sushi 03c3c11` `SUSHI_TIMELINE_TRACE`（CPU/GPU/SSD 边界追踪 = 我们的"步级计时点"现成参照）、SLRU 一族（`f298fbf` 保护段 50 % 份额上限 + growth demotion、`ce4cfc8` 增量 protected_count 去掉 O(S²)、`f716c3f` 盘介质身份）= conv-tier 额度淘汰与按介质定尺。
| `silicon/omlx` | jundot/omlx | MLX 推理引擎——**冷层/conv-tier 机制的原始借鉴源**（本仓 KV 冷层与复活调度据此实现） | `12a577be`（11-25）；旧路径 `LLM/silicon` 读作此 | 已吸收 |
| `MFlashKV` | MiniMax-AI/MFlashKV | **KV 冷层分层的立项依据**：稀疏注意力 KV 下沉 SSD（页对齐块、选择时序前移、精确 LRU 规划器、两阶段批量异步 I/O） | `d9abc9d`（12-09，ascend v2）。本机符合性裁决见 `Legion/docs/ac922-mflashkv-coldtier.md`：**时序复用判负**（合并 lag-1 67-68 %，单层 LRU 要到 393 MiB/流才达 97 %），**容量式分层成立**；搬运单元 = (layer, pool)，1 pool=4 token≈4 KiB 页，用 `KV_BLOCK=64` 会 5.9× 读放大 | 已裁决（判负存档，勿重复立项） |
| `FBR-RAM-Downloader` | FBR-ROM/FBR-RAM-Downloader | Rust 内存盘高速写入器（锁页 arena / conv-tier 刷盘路径的量尺对照） | — | 读物 |
| `allo` | cornell-zhang/allo | HLS 编译器（Aloha）——sm70 定制内核的远期工具，非当前把手 | — | 读物 |
| `nvdriver` | QuixiAI/nvdriver | Rust 侧 NVIDIA 驱动/GSP 实验（VMM、ATS、卡重置问题的底层取证） | `faf69d5`（12-01，gsp_abi/boot recovery） | 读物 |

## notes/ — 归档笔记与未提交原型

| 文件 | 内容 | 用法 |
|---|---|---|
| `notes/legion-upstream-issue-lend-handoff-crash-draft.md` | 上游 lend/handoff 崩溃的 issue 草稿（深窗 `lend` 病根的对外报告底稿） | 提 issue 前对照 `Legion/docs/ac922-decode-window-anatomy.md` |
| `notes/qpn2-rp-phase0-2026-12-04.md` | fragment-order 重排 pack + QPN2 的 phase-0 记账（§432 挂账的下一次开机入口） | 触发条件见该文件；未启动前不动 |
| `notes/qpn2-nvfp4-prototype-2026-11-16.patch` | **未提交的 QPN2 NVFP4 内核原型**（7 文件 / +233 −26：`qpn2_nvfp4.{hpp,cu}`、`iq_kernels.cu`、graph/verify 挂钩、两个 parity 测试） | 原为 `ac922_v100_opt/Strata-V100-nvfp4` 快照里的脏工作树；在自有线 `git apply` 即可复活，勿丢 |

## 归档说明（`ac922_v100_opt` 已并入本目录）

`LLM/ac922_v100_opt`（11-20 的 `cp -al` 硬链接快照，17 仓）已于 12-08 校验并入：
逐仓 `diff -rq --exclude=.git` 证明 13 个重复副本与本目录**字节一致**，其余独有内容以
`notes/` 形式保留（见上表），快照随后删除。此后**参考仓唯一入口是 `LLM/refs`**。

需要一份新的只读快照时（例如冻结某个调研结论的证据）：

```bash
git -C ~/Projects/LLM/refs/<repo> fetch --all --tags
cp -al ~/Projects/LLM/refs/<repo> ~/Projects/LLM/refs/<repo>@<date>   # 硬链接，不占额外空间
```

注意：快照目录内**不要 checkout/写入**（会断硬链接并开始占空间）；`cp -al` 与原仓共享数据块，
删任意一侧不影响另一侧的完整性，但原仓 `git gc` 后快照仍指向旧包文件。

---

**位置说明（2026-12-16）**：本索引所描述的 refs 实体目录在操作机 `~/Projects/LLM/refs`（AC922 上无克隆副本；远端仅按需单仓取用，如 `/data/work/power9-nvidia-nvlink2`）。索引随仓库入册，便于后续在服务器侧统一引用锚点。
