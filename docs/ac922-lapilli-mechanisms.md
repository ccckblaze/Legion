# ref/lapilli-ppc64le-power9 机制借鉴（AC922 6×V100-16GB）

静态代码与报告分析，未做 dev / 生产实测。参考仓：`refs/lapilli-ppc64le-power9`（引擎源码在上游，本地只有移植补丁、报告与实验补丁）；其上游同源引擎在 `refs/Strata`，peer 计算层实现读 `refs/Strata/engine/src/core/remote_experts.cpp`。

## 0. 可比性先钉死

| 维度 | 参考仓 | 我们 |
|---|---|---|
| 硬件 | AC922、2×POWER9 22C SMT4、6×V100-SXM2-16GB、NUMA 0/8 距离 40、GPU memory-only nodes 250-255 距离 80 | 同机型 |
| 并行形态 | 主卡计算 + 5 张 peer 卡存/算专家（专家副本，EP 取向） | PP6 层切分，每 stage 一卡 |
| 模型 | DeepSeek-V4.1-Flash-1214 763B，UD-IQ1_M，host 层每层 200 专家由 CPU 计算 | Qwen3.8-Flash-Next NVFP4 |
| 布局 | `main/10 · peer/184 · ram/200`（每层专家份数，`REPORT.md` §3） | 每 stage 本层专家驻留 + host 层 |

结论：数值不可直接对照（并行形态、量化、prompt 构成都不同），可迁移的是**机制**。

## 1. 值得学（有代码依据）

### 1.1 对等卡算 MoE，只回传激活/归约行（权重不跨链）

- 代码：`refs/Strata/engine/src/core/remote_experts.cpp:300-372`。主机把该层输入 `h_x_`（`n_tok × H` 个 float）与分组指针元数据 `h_meta_` 拷到 peer，peer 上跑 `native_expert_grouped` / `moe_grouped_s2_window`，回传 `compact_bytes = (reduce ? n_tok : dst_.size()) × H × 4`；同文件用 `full_row_bytes_` 与 `compact_bytes` 自证压缩比。`reduce` 路径每 token 只回一行，对应参考仓报告里上游 v0.18 的 `ds_peer_sums`（"one FP16 row per token, ~6× less PCIe traffic"，prefill +8~24%）。
- 我方现状：只有"搬权重"方向的对等卡用法 `--expert-peer-fetch`（peer 的 copy kernel 帮拷一半 miss 专家，见 `src/cli/serve/switches.rs:1075-1090`），没有"权重驻留对端、只回传结果"的通道。可复用的低延迟握手原语已有：`src/model/glm5next/par/exchange.rs`（pinned inbox + 序号 flag + parity 槽，跨 NVLink 或跨 socket，读端只轮询本节点内存）。
- 为什么对症：本机 prefill 阶段链路是 host→GPU 专家搬运，一次 miss 搬整专家（约 38.4 MB），链路均值 22.8 GB/s（见 `docs/ac922-tg-step-rate.md`）。回传激活的代价与专家大小无关，只与 `n_tok × H` 有关，把"每 token 付整专家字节"改为"每层付一次激活"。
- 代价：peer 卡要为副本专家留 VRAM；PP 内要多一个 stage 内的子并行步，需与 stage 串行链协调。

### 1.2 空闲 VRAM 优先换成专家副本槽位

- 参考仓：exact 无损三件套 `--peer-reserve-mib 128 --kv fp16 --exp dspark_moe_grouped=1` 把 peer 空闲预留 600→128 MiB，每层 GPU 常驻专家 185→192，c1 56.32→60.82（+8.0%，`benchmarks/gpuranked-exact-nonlossy-v018-receipt.json`）。反向证据：`--expert-cache 480` 被拒（`only 10 per layer fit (1.90 GiB free)`）——auto planner 已按 KV/长窗余量填满，"空闲"不等于可用。
- 我方对应旋钮：`--kv-vmm-keep`（KV 池尾部 VRAM 借给专家缓存，`src/cli/serve/switches.rs:2104-2119`，文档明确"同样的输出"）。自动开启条件要求 `stages == 1`（`src/engine/lm/kv_vmm.rs:261-270`），因此 PP6 不会自动命中；显式 `--kv-vmm --kv-vmm-keep N` 在层切分 + 长窗借还 + 无 KV host tier 的前置条件下可用（前置条件枚举见 `src/engine/lm.rs:9110-9140`）。这条直接对应"生产 VRAM 有余量但专家命中率没吃到"的观察，且不改输出位，风险最低。

### 1.3 CPU 侧算专家，而不是把 miss 专家全搬进 GPU

- 参考仓生产布局把每层 200 个专家放在 host 由 POWER9 核计算（`REPORT.md` §3），decode 靠它把链路压力转成算力。
- 我方已有 `--cpu-expert-share`（`src/residency/cpu_share.rs`，源自 Strata-AC922 的 `--pcie-frac`，每 NUMA 节点一个 worker 池），但默认值为 0：`src/cli/serve.rs:486-496` 写明默认只在 x86 单卡 `auto`，POWER9 与多卡为 0。
- 收益方向：miss 专家字节不再上链路，直接压 prefill 的链路负载。风险：POWER9 host 内核求和顺序与 GPU 不同，输出会变（非"同位"开关），上线前必须过固定用例质量门。

### 1.4 对端/协作等待用 spin，不用阻塞 sync

- 代码：`refs/Strata/engine/src/core/remote_experts.cpp:86-88`（`cudaDeviceScheduleSpin`，注释给出实测"一次阻塞 sync 的唤醒 ~0.3 ms，比这一小批专家计算本身还贵"）、`:383`、`:478-495`（改用 `cudaStreamQuery` 轮询）。
- 我方 `--cpu-expert-share` 的 collect 是"system-scope acquire 轮询 + 短睡"（`src/residency/cpu_share.rs:38`）。暖路每步固定税里含唤醒粒度，可用 `LEGION_DEBUG_SHARE_STREAM_WAIT=1` 与 spin 形态做对照，属机制层、不改语义。

### 1.5 host 多 token 行内核（权重解一次、算 k+1 token）

- 参考仓：`patches/lapilli-v018-ppc64le.patch` 的 `src/kernels/cpu/ppc_mt.cpp`，IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S 每次调用为一个 block 的权重只解码一次、token 循环在内（64 行 × 8 token：2.11 / 3.52 / 13.48 / 2.45 / 2.36 倍）。
- 我方已实现且更严：`src/cpu/power.rs`（寄存器驻留多 token 行、`vmsummbm` 整数点积、4×4 转置归约，结果与 `src/cpu/scalar.rs` 逐位一致；参考仓 IQ1_M 有 1.65e-5 相对差）。这条属"已有等价物"；可对照的是他们**按窗口去重取权重**的写法，用于检查我们 prefill 侧是否同样按 distinct 专家取字节。

## 2. 他们的负结果（别重复踩）

- `cudaHostAlloc` 取代 pageable + `cudaHostRegister`：63.8 GiB 钉住后 pooled 57.5 vs 56.3~58.9，无收益（`experiments/ram-hostalloc-experiment.patch`、`experiments/README.md`）。
- **开 NVLink2 P2P 无收益**：30/30 有序对启用（Volta 直拷在本机安全，是有效的硬件结论），但 c1 65.99 vs 69.81；根因是 decode 的 peer 行走 mapped host staging，P2P 只影响 prefill/feature 路径。
- **按岛 NUMA 绑定反而更慢**：`experiments/numa-islands-experiment.patch`（`mbind` MPOL_BIND + `move_pages`，40 层绑成 node0 19 / node8 21）c1 65.26、c4 29.03、c8 31.81，全面低于 flagsA 69.81 / 36.23 / 37.67；根因是 CPU 池 43 个 worker 全局共享，绑到 node8 的层被 node0 worker 命中远端内存，要成立必须 per-socket CPU 池 + per-node staging。**这条否证了"简单按岛 mbind 就能减跨岛流量"的设想**；我方 `--cpu-expert-share` 已是 per-NUMA 池，不受同一约束，但采纳前仍需按他们的教训配齐 per-socket 池。
- `--pool-workers 88 / 176`（SMT 超订）反而更差：conv 37.6 / 32.2 vs 55.5。44 物理核上别超订。
- 全量 CPU prompt 专家 offload 被否决：prefill 571 → 56 tok/s（因为六卡布局下一半专家落 host）。

## 3. 不适用 / 口径提醒

- `--route-prior 0.1`、`--route-tail-skip 3`：改变专家路由，贡献 60.82 → 69.81 的主要增益，属有损；本任务前提是"不降质量"，不采用。
- **DeepSeek prompt-skip（默认开）**：距读取末端超过 2,668 个位置的行只算到第 20 层，32K 时约 91% 的行只跑半层。这是他们 32K prefill 1,093 tok/s 高于 8K 867 tok/s 的主因，也是所有"长窗 prefill 参考值"偏高的主因。因此参考仓的 32K/44K prefill 数字不能当作我们深窗 PP 的同等标尺。
- 他们的并发同样是亚线性、而且比我们还差：exact+无损 c1 60.82 而 c4 35.02 / c8 36.19（单槽服务端排队），最优配置还固定 `--max-running 1`。说明"聚合不随卡数乘算"不是我方独有的结构现象；但他们的成因是单主卡计算，与我们 PP 的时隙共享不同，不能拿他们的曲线当我们已达极限的依据。
- 主卡 + 5 peer 的专家副本布局 ≠ PP6 层切分：`--peer-reserve-mib` 的具体数值不可照搬，只借鉴"用空闲 VRAM 换专家驻留/算力"的取向。

## 4. 动作排序（均需 A/B，守住同位与质量门）

1. `--kv-vmm --kv-vmm-keep N`：KV 尾部 VRAM 换专家副本槽位，同输出，直接抬 prefill 命中率（对应 1.2）。
2. `--cpu-expert-share`：POWER9 需显式开启，先做固定用例质量门 + 链路字节对照，验证 miss 字节下降幅度（对应 1.3）。
3. 对等卡算专家、只回传激活/归约行：新机制、工作量最大、收益上限最高（链路需求与专家大小解耦，对应 1.1；握手原语复用 `src/model/glm5next/par/exchange.rs`）。
4. 热路径等待改 spin 对照，量化唤醒粒度对每步固定税的贡献（对应 1.4）。
5. 不做：有损路由、prompt-skip、P2P 直拷、按岛 mbind 直搬（对应 2、3 节证据）。

## 5. 参考文件

- `refs/lapilli-ppc64le-power9/README.md`、`refs/lapilli-ppc64le-power9/REPORT.md`（§3 tier 布局与 NUMA、§8 prompt-skip、§9 v0.18 无损/有损分解）
- `refs/lapilli-ppc64le-power9/experiments/README.md`、`refs/lapilli-ppc64le-power9/experiments/numa-islands-experiment.patch`、`refs/lapilli-ppc64le-power9/experiments/ram-hostalloc-experiment.patch`
- `refs/lapilli-ppc64le-power9/patches/lapilli-v018-ppc64le.patch`（`src/kernels/cpu/ppc_mt.cpp`、`src/kernels/cpu/native_expert.cpp`、`include/basalt/platform/compiler.hpp` 的 POWER9 `or 27,27,27` yield hint / `lwsync` / `-ffp-contract=off`）
- `refs/Strata/engine/src/core/remote_experts.cpp`（peer 计算与激活回传）
- 我方：`src/cli/serve/switches.rs`、`src/cli/serve.rs`、`src/residency/cpu_share.rs`、`src/engine/lm/kv_vmm.rs`、`src/engine/lm.rs`、`src/cpu/power.rs`、`src/model/glm5next/par/exchange.rs`
- `docs/ac922-tg-step-rate.md`（本机 PP 链路瓶颈定位与已有更正）
