<!-- ac922 · QFN · T4′ 裁决（2026-12-28，dev 车道 GPU3/4，bin-1228 ce4f399f）
     问题：--cpu-expert-share 机制已在上游（Strata --pcie-frac 移植，#268/#37），
     我们被什么挡住、移植 NVFP4 host 内核值多少、prefill 窗能不能靠它救冷 PP。
     实验：E1 拒收路径实测 / E2 单线程内核吞吐 / E3 池吞吐。均为实测非推算。 -->

# T4′ · NVFP4 host 内核与 cpu_share 适配裁决

## 1. E1 · 拒收路径实测（车道，`--cpu-expert-share 0.3`）

- 启动正常：worker pool 拉起成功（`node=8 threads=40 smt=2`，CPU 88-175 隔偶核），
  说明**机制骨架在 POWER9 车道上完全工作**，缺的只有格式。
- 每层每设备一行 `cpu expert share: unsupported expert type, layer left to the GPU`：
  **98 行 = 48 层 × 2 设备全拒收**，与 `format_of()`（cpu_share.rs:180-189，表内
  Q4_K/Q5_K/Q6_K/Q8_0/Q5_1，无 NVFP4 → None）逐行吻合。
- 旗标不带时行为零变化（gate 早退），**给生产加旗标无风险**——后续适配可灰度。

## 2. E2/E3 · host 内核吞吐实测（同形状 Q4_K，2560×640，3.07 MB/expert）

`legion cpu-bench experts --n-expert 512`（单线程，node 8 绑定）：

| tokens | vsx us/expert | GB/s | ggml vec_dot | scalar |
|---|---|---|---|---|
| 1 | **781.4** | 3.93 | 2900.3（vsx 3.71×） | 11519（0.25×） |
| 3 | 1554.4 | 1.98 | 8004.8 | 34551 |

`legion cpu-bench pool --cores 4,8,16 --smt 2 --experts 8`（Q4_K/Q5_1，DRAM 型 1024 专家循环）：

| 核 | 线程 | us/expert | GB/s |
|---|---|---|---|
| 4 | 8 | 196.4 | 15.65 |
| 8 | 16 | 100.8 | 30.46 |
| 16 | 32 | **56.4** | **54.45** |

要点：
- **边际成本 ≈ 每 token 每专家 ~386 µs**（tokens 3 行）：host 成本随 token 数线性走，
  链路成本不随 token 数变——这是 prefill 窗的死刑判据（§4）。
- vsx 比 ggml vec_dot 快 3.7-5.2×，专用内核路线成立。
- 池吞吐 4→16 核近线性（15.65→54.45 GB/s），20 核全开估 ~65-75 GB/s 等效。

NVFP4 外推：同 MAC 数、字节 4.72 MB/expert（gate/up 11840×2560 + down 640×11840 @ 0.5 字节），
内核为字节流主导 → 单线程 ≈ 800-900 µs/expert，16 核池 ≈ 65-75 µs/expert（**待真内核实测**，
此处为 Q4_K 数据的字节比外推，标注为推算）。

## 3. decode 窗收益账（NVFP4 内核落地后，cpu_share 现有机制直接吃到）

暖 decode 每 token 过链专家字节（生产 boot 实测口径）≈ 1.6 GB（link 26.6 GB/s ÷ 16.7 t/s）。
- host 做 share s：每专家每 token 的 host 边际 ≈ 65-75 µs（NVFP4 池估）vs 链上 177 µs
  （4.72 MB ÷ 26.6 GB/s）——**host 单价约为链的 0.4×**，且与链并行。
- 16 核/32 线程池 = 生产 node0/node8 各有大量空闲（lane 实测生产期 GPU3 外 CPU 富余）。
- tg 理论抬升：暖路每步 60 ms（16.7 t/s）中链等待 ≈ 26.6 GB/s 满负荷部分；s=0.5 时
  该字节半数转 host 并行 ⇒ decode 单流上限从"链 roof"移向"权重流 roof"：
  39-63 t/s 区间的**下半段**可达（+20-40%），与 v100-ref §4 T4 行的预估一致。
- 质量门：POWER9 非 exact 路径**输出移位**（mod.rs 口径：ISA 间 bitwise、对 GPU 不保证）——
  过 same bits 必挂，需走"三门禁"（输出一致性容忍度 + 评测）而非 bitwise 门。

## 4. prefill 窗裁决：cpu_share 救不了冷 PP（本票最重要的否定结论）

- 机制门：`ops::MAX_TOKENS = 8`（ops.rs:60，EXACT_MAX 也仅 64），prefill 大步
  "leave every expert to the GPU"——现状设计如此。
- **即使拆了门也不划算**：host 每专家成本 ×T（§2 边际 386 µs/token），链成本与 T 无关。
  交叉点 T* ≈ 940 µs（4.72 MB ÷ 车道 5.02 GB/s）÷ 386 µs ≈ **2-3 token**；
  生产链更快（26.6 GB/s）则 T* < 1。长批 micro=3072 时 host 每专家要 1.19 s，
  GPU 过链只要 0.95 ms（摊薄后）——host 在 prefill 形态下慢 **3 个数量级**。
- 冷 PP 的真瓶颈仍是链路搬运本身；host GEMM 路线（llm-d `PREFILL_CPU_SHARE` 的等价物，
  按批切专家矩阵到 host 算）需要 FLOPS 级重写（发布/回收协议、路由器 logits 下行、
  结果回传），是**另一张票**，且上游 #268 明确把 prefill 排除在外的理由是 bit 与
  成本双向的——**不推荐本线推进**。
- 冷 PP 的正解回到 T2（KV/权重字节减半）与链路带宽（4 卡布局双 NVLink 已用满）。

## 5. NVFP4 host 内核移植清单（若推进，2-3 天内核 + 1 天车道 A/B）

- 布局（nvfp4_a4.rs 模块头 + `BLOCK_BYTES=36/64 值`）：e2m1 码 4-bit（字节内
  `j` 低 nibble、`j+8` 高 nibble），每 16 值一个 ue4m3 子尺度；每矩阵一个 F32
  per-expert `.scale`。
- 接口点：
  1. `src/cpu/mod.rs`：`QuantFormat::Nvfp4` + `block_len 64 / block_bytes 36`
     （GROUP=32 不变——64 块 = 2 个 32 值组，子尺度折进 f32 term）；
  2. `src/residency/cpu_share.rs:format_of` + `types::NVFP4`；
  3. `HostExperts` 加 scale 表（F32[n_expert]）并在 `run_job` 出口乘 scale——
     publish 已传 ids，改动局部；
  4. `scalar.rs` 参考实现先行（oracle），`power.rs` VEC16 内核跟进（x86/aarch64
     可暂缓，我们只有 POWER9 生产）；
  5. `dispatch.rs` 表 + `cpu-bench check` 全绿 + `expert-cpu-proof time --model <NVFP4>`
     真内核吞吐复测（替换 §2 的字节比外推）。
- 风险：POWER9 移位输出（质量门，非 bitwise 门）；车道已证骨架无险（E1）。
- 上游化价值：GLM-5.3-Flash NVFP4 在生产 `--experts ssd` 形态同样吃这张内核——
  提交给 eel 的 PR 是通用件，非二开私货（与 looped 判废线不同）。

## 6. 裁定

1. **T4′ 立项为"NVFP4 host 内核"单票**（decode 窗收益 +20-40%，3-4 天，上游可交）；
   prefill 扩展**不立项**（§4 数量级否定 + 上游设计边界）。
2. 内核落地后先在车道复测 E2/E3 口径（真 NVFP4 形状），再谈生产灰度（旗标可关，E1 证零风险）。
3. 本票与 T2（v-tq4）独立；T1（轮转窗）不受影响。

## 7. 第一片实测裁决（bin-1229 = `af8c0d04`，2026-12-28，POWER9 44 核）

编译与正确性（服务器口径，Mac 不可编 lib test）：

- `build-1229.sh`（gcc-toolset-12 + CUDA 12.4 + `tgt-1227b`）：13m56s，rc=0。
- `cargo test --release --features cuda cpu::`：26 passed / 0 failed。其中
  `scalar_reference_matches_ggml_dequantization` 遍历 `QuantFormat::ALL`，
  NVFP4 自动进入对拍（`exact_dot` 走 ggml `dequantize` 通用路径，权重块由 ggml
  `quantize` 生成），2^-16 容差内通过；`every_kernel_of_this_host_matches_scalar`
  同步覆盖 NVFP4。`cpu-bench check`：1668 例跨 ISA 位一致（当前全 ISA 指 scalar，平凡成立）。

吞吐（同二进制、同形状，单线程 `cpu-bench kernels`，640×512，t=1）：

| 格式 | scalar | vsx | ggml | vsx/scalar |
| --- | --- | --- | --- | --- |
| Q4K | 0.845 ms | 0.044 ms | 0.074 ms | 19.15× |
| Q5_1 | 0.823 ms | 0.064 ms | 0.399 ms | 12.87× |
| Nvfp4 | 0.766 ms | 0.763 ms | 0.738 ms | **1.00×** |

即标量 NVFP4 已与 ggml 同档（0.97×），Q4_K 的量级优势全部来自 VSX 端口，而 NVFP4
的 VSX 端口尚未存在（本片刻意全 ISA 指 scalar）。整专家口径（`experts`，Q4K up/gate
+ 待测 down，2560×640）：Q4K/Q5_1 = **759.3 µs/expert**，Q4K/Nvfp4 = **4699.9
µs/expert**（6.2×）。

池上限（`pool`，16 核 / 32 线程 / 8 专家每任务 / 1024 专家驻 DRAM，t=1）：

| down | µs/expert | GB/s |
| --- | --- | --- |
| Q5_1（Q4K up/gate） | 93.8 | 32.73 |
| Nvfp4 | 356.7 | **7.75** |

单线程 0.24 GB/s 与 32 线程 7.75 GB/s 严格线性 ⇒ 当前宿主纯算力受限，未到 DRAM 壁。

需求侧（QFN 生产形态）：每 token 每层 9 专家（top-k + 共享）× 2.76 MB × 48 层
= **1.19 GB/token**；聚合 decode 68 t/s ⇒ 专家字节需求 **≈81 GB/s**。

**裁定（覆盖 §6 第 1 条的前置条件）**

1. `--cpu-expert-share` 对 NVFP4 的闸门**保持关闭**（`format_of` 仍不认 NVFP4）：
   7.75 GB/s 只占需求 9.6%，share>0.1 时宿主成为关键路径，会拖慢而非加速 decode。
2. §6 的 +20-40% 收益判据修正为：收益前提是 **POWER9 VSX SIMD 端口**，不是"标量内核存在"。
   VSX 达到 Q4_K 同等效率后受 DRAM 壁约束（≈33 GB/s = 需求 41%），share≈0.3 才进入可行域。
3. §2 的 65-75 µs/expert 外推作废，其错误来源是按 Q4_K 的 GB/s 外推字节成本；
   真值：标量端口 4100 µs（down 单矩阵），VSX 目标 ≤250 µs。
4. 本票剩余工作 = §5 第 4 条的 VSX 内核 + 第 3 条的 scale 通道；完成后才接车道 A/B。
