# AC922 PP6：预填充搬运字节账与调度缺口的静态分析

**范围**：仅静态读代码 + 已归档实测数据换算，本轮**未做任何 dev / 生产实测**。代码基线 `legion-gh` @ `994c8e64`（分支 `fix-empty-text-part`）。引用形如 `src/engine/lm.rs:2798`，仓库根 `/Users/steven/Projects/LLM/legion-gh`。

**一句话结论**：prefill 慢不是"跨岛链路带宽不够"，而是 **PP 轮次结构使每个 micro-chunk 都把整层专家带重搬一遍**（实测 28.4 MB/token 与"零命中"模型完全自洽，见 §1）；decode 聚合不乘算与"聚合乘算"和"ITL/TTFT 保护"互斥是同一枚硬币（§5）。最高价值的两个把手是**放大 micro-chunk**（纯配置、方向已被反向实验标定）与**为 stages>1 打开路由门**（需改代码，字节收益上限更大但会新增串行点）。

---

## 1. PP 搬运字节模型（与实测对齐）

**代码事实**

- 一个步里每个被 launch 的 stage 都独立开始一次 pass：`src/model/core/exec.rs:4713-4717`（`for &(s, k) in &active { ... self.begin_pass(n, |il| stages[s].layers.contains(&il), kind) }`）。
- 一次 pass 每层要搬的是**该层所有未驻留的专家**，与该 micro-chunk 的 token 数无关：`src/residency/experts.rs:574-587`（`stage_copies` 的 `miss` = 槽表中 `>= n_slots` 的全部专家）。
- 一层专家带 ≈ 1.9 GB（Qwen3.8-Flash-Next，`src/cli/serve.rs:545-549` `--prefill-ring` 帮助文本："every buffer past two takes another layer's experts (~1.9 GB ...)"）。
- 步内最后一个短 micro-chunk 仍会把该步触达的专家几乎全搬一遍：`src/engine/lm.rs:2808-2813`。

**模型**：`stages` 个 stage、每 stage 每轮搬 `B_stage` 字节、prompt 长度 `T`、micro-chunk 大小 `m` ⇒

```
rounds      = ceil(T / m)                 # 每轮 = 一次全 stage 的 staging pass
bytes/token = stages x B_stage / m        # 与 T 无关，只与 m 成反比
```

**与实测对齐**：PP6、每 stage 8 层 ⇒ `B_stage ≈ 8 x 1.9 = 15.2 GB`；取 `m = 3072` 得 `6 x 15.2 GB / 3072 = 29.7 MB/token`，与夹具实测 **28.4 MB/token** 偏差 4%。这条对齐有两层含义：

1. 反推有效 micro ≈ 3211 token，正落在 `micro_for` 的上限 3072 上（§2），说明长窗确实按 `--long-pipeline-micro` 跑；
2. 实测字节数≈"整带全搬"的理论值 ⇒ **prefill 期间的专家驻留命中率实际接近 0**（否则字节数应按命中率打折）。这与 decode 侧 `hit_rate` p50≈0.988 形成 ~80 倍差，说明这些字节绝大部分是轮次结构造成的重复搬运，不是模型必需的字节。

**由此直接否掉的假设**：任何"提高链路带宽/减少跨岛跳数"类方案在本模型下收益为 0，因为分子是 `stages x B_stage`（搬几遍）、分母是 `m`（每次搬完服务多少 token），与链路拓扑无关。

---

## 2. micro-chunk 大小由谁决定（真正的杠杆是哪一个）

```
src/engine/lm.rs:2798  micro_for(tokens, stages):
    if micro_per_stage <= 0 || stages < 2:  return micro          # 钉死为 --long-pipeline-micro
    want = ceil(tokens / (micro_per_stage x stages))
    return clamp(next_multiple_of(want, 256), min(MIN_MICRO, micro), micro)
src/engine/lm.rs:2639  MIN_MICRO = 2048
```

- `--long-pipeline-micro` 是**上限**（当前生产 3072）。长窗（`tokens/(mps x 6) >= 3072`，即 `tokens >= 36864 @ mps=2`）恒等于该上限。
- `--long-micro-per-stage`（默认 2.0，`src/engine/lm.rs:2594-2595`）只影响**中尺寸** prompt：把它调大 ⇒ 中窗提前触顶（字节↓、气泡↑）；设 0 ⇒ 全部钉在上限。
- 气泡与字节对同一个 `m` 反向：气泡占比 `(p-1)/(m_count+p-1)`，`m_count = T/m`。`m` 越大字节越少、气泡越大；因此**只在中窗区间**二者冲突，长窗区间 `m_count` 本来就大（106K/3072≈35 轮），气泡占比 ≈ 5/40 ≈ 12% 量级且对 `m` 不敏感。

**方向已被反向实验标定**：`--long-pipeline-micro 1536` 实测 MB/token **+79%**（`/Users/steven/Projects/LLM/AC922-pp-1231.md:108-114`）。模型预测是翻倍（+100%），实测 +79% ⇒ 反比关系成立、且存在少量非搬运开销。**外推**：3072→4096 应得 `28.4 -> 21.3 MB/token`（−25%），3072→6144 应得 ≈ 14.2（−50%）。

**代价（必须写进验收条件）**

- 显存：长窗步的计算缓冲随 `m` 增长（`src/engine/lm.rs:2649-2665` `LongStep`，按载入时实测的最短/最长态线性插值），且与 `--prefill-ring` 的每层 1.9 GB staging 缓冲抢同一块借来的 VRAM。本 boot 已有 stage5 差 1.0 GB 而 OOM 的先例（`/Users/steven/Projects/LLM/AC922-pp-1231.md:53`），因此**放大 micro 与 ring 3 不能盲目叠加**，需逐臂验 `HEALTH-OK`。
- 时间粒度：一个 decode 行只能在 micro 边界挤进一步，`m` 越大单边界越长（§6 的个位数 tok/s 现象会被放大）。
- 检查点位置：`--prefix-cache-interval` 与 `--long-dataflow` 下长窗状态保存在 micro 起点（`docs/serving.md:75`），`m` 变大使复活点变稀、重算尾变长。

---

## 3. 路由门（唯一"按字节削减搬运"的机制）在 PP 下被硬关

- 机制本身：一次 pass 只搬本 micro 的 token 真正路由到、且未驻留的专家，输出逐位不变；上游收益记载 2K token 时一层约 42% 专家零命中、8K 约 29%（`src/residency/route_gate.rs:1-8`）。按 §1 的 `m≈3072` 插值，未命中份额 ≈ 35% ⇒ **字节上限收益 ~35%，高于 §4/§2 的任何配置臂**。
- 硬关条件：`cfg.residency.route_gate` 只在 `layout.stages.len() == 1` 时被赋值（`src/engine/lm.rs:6739-6746`），默认门限 `GATE_UPTO = 8704` token（`src/residency/route_gate.rs:38`）。⇒ **PP6 永远不为门，无论怎么配参数**。这是"参数层已试尽、必须改代码"的唯一一项。
- 其他互斥（改代码时必须一并满足，否则静默失效）：
  - 对等卡帮忙搬时关门：`gated = !help && self.gates(n)`（`src/residency/experts.rs:2930`）⇒ 与 `--prefill-peer-stage` 互斥。当前 boot 无 peer 旗标（commit `994c8e64` 记为 no-peer 基线），不构成阻塞。
  - 与 `--prefill-stage-pieces` 互斥：`gates()` 要求 `stage_pieces == 0`（`src/residency/experts.rs:2993-2996`；`src/engine/lm.rs:2736` `short_gate_steps`）。`--prefill-stage-pieces 4` 已判负（`/Users/steven/Projects/LLM/AC922-pp-1231.md`），不构成阻塞。
  - 关门时链接预取（把下一层的首批拷贝提前排入）也随之关闭：`stage_ahead` 的 `&& !self.gates(n)`（`src/residency/experts.rs:2978`）。
- **代价与不确定性**：门要求每层把 router 的选择读回主机（一次小拷贝 + 等待）。台账 §437 的分账结论是"prefill 才是搬运相，但链路只用 25% ⇒ 瓶颈是串行"。本仓的实现靠"拷贝流提前跑到下一层的热专家"掩盖该等待，预算 `AHEAD_PER_TOKEN = 96 KiB/token/层` 是按 RTX 4090 + ~26 GB/s 链路标的（`src/residency/route_gate.rs:40-42`），本机单卡对本节点 pinned host 实测 68.5 GB/s（`docs/ac922.md:19-25`），预算需按 `LEGION_DEBUG_ROUTE_GATE_AHEAD` 重标。**因此门的净收益取决于"省 35% 字节"与"每层多一次同步"谁赢，不能先验判定**，立项时必须带分账尺（`eval/mread.py`）做门开/门合同 boot 对照。

---

## 4. 轮次栅栏与 dataflow 家族（现状：该做的已做，async 已判负）

- 轮次栅栏的定义：round `r` 里 stage `s` 算 micro `r-s`，下一轮要等本轮所有 stage 完成且主机读完行、填好下一批输入、交接残差、让专家缓存学到路由并排好首批拷贝（`src/model/core/exec/dataflow.rs:3-8`，并记载 4×V100/123K 上首 stage 每轮被主机侧 ~20 ms 拖住）。
- `--long-dataflow` 去掉轮次：每个 stage 只等自己的前一个 micro、下游取走残差、上游的残差到达；CUDA 上残差写进下一张卡的 mailbox，首卡可提前 `MAILBOX` 个 micro 跑（`src/model/core/exec/dataflow.rs:9-35`）。
- **生效前置（关键，容易被忽略）**：`dataflow_for` 要求 `self.model.experts().is_none_or(|r| r.is_lent())`，即**只在专家缓存被借出时**（或没有专家缓存）走 dataflow（`src/model/core/exec/dataflow.rs:208-214`）。⇒ 该旗标只管长窗 prefill，与 decode 侧的聚合无关；把 decode 慢归因于"没开 dataflow"是错的。
- 生产现状：`--long-dataflow` 与 `--long-dataflow-peer` 均已在生产 argv（`/Users/steven/Projects/LLM/AC922-qfn-window-budget-policy.md:182`，与 `docs/run/ac922/qwen38-flash-next-ud-q4-k-xl-4x.md:24-29` 官方档一致）。
- `--long-dataflow-async`（去主机等待 + launch-ahead）**已判负**：风暴不动（479 ≈ 483 s）、单流冷灌 +2%、暖态差异小于该工况方差（`/Users/steven/Projects/LLM/AC922-next-iterations.md:226`）。
- `--long-dataflow-peer` 需要相邻 stage 开 P2P。**外置 V100-32GB 无 NVLink，开 P2P 必崩**（本机已定位的崩溃类别），因此该旗标只在内建卡布局下合法；lapilli 侧另有"开 P2P 无收益"的负结果（`docs/ac922-lapilli-mechanisms.md`）。
- 结论：**dataflow 家族没有剩余空间**，不要在此立项。

---

## 5. decode：单流慢与聚合不乘算，是同一个互斥的两面

**(a) 上游已有、我们因自身配置用不了的 SLO 机制**：`--itl-target` / `--ttft-target` / `--decode-floor` 用在线最小二乘拟合的步时模型，给每步只留预算内的 prompt 块，at-risk prompt 优先，writing floor 补步（`src/engine/lm/slo.rs:1-30`；`docs/serving.md:47-49,1007-1042`）。它们正对"个位数 tok/s 长尾"和"大面积超时"两个症状。

**(b) 两道拒用门**（都在 CLI 硬校验里）：

- 与 `--pipeline-groups > 1` 互斥（帮助文本 `src/cli/serve.rs:1535-1541`；`docs/serving.md:1042`）。生产带 `--pipeline-groups 6`（`/Users/steven/Projects/LLM/AC922-qfn-window-budget-policy.md:5,95`）⇒ 三个参数当前**被 CLI 拒**，不是"没配"。
- 与 `--deterministic` 互斥：`src/cli/serve.rs:2249-2256` 直接 `anyhow::ensure!` 报错。

**(c) 成组条件决定了聚合乘算拿不到**：组只在"没有 prompt 在读、且专家缓存未被借出"时成形，一旦出现待读 prompt 就排空回整步（`src/engine/lm/pipe.rs:14-19`）。我们深窗混流下 prompt 常态在读 ⇒ groups 实际很少成组，聚合停在 ~1.7× 单流与此吻合；而文档里的收益样本（4×V100 C=8 107→155、16 并发 254-261 tok/s，`docs/serving.md:51`、`docs/tensor-parallelism.md:44-45`）都是**固定 8 条 prompt 读完之后**的纯 decode 工况（`--deterministic`，非混流）。

**(d) 所以真正的缺口**：不是"缺一个参数"，而是**在混流下同时拿到聚合乘算与 ITL/TTFT 保护的调度器**。可选路径只有两条：

1. 保留 `--pipeline-groups`，把超时保护从步内挪到**准入层**（深度感知准入：按待读 token 数与本 boot 承载力决定是否立即开读）。本地已有草案 `/Users/steven/Projects/LLM/AC922-issue-draft-depth-admission.md`（未发布，发布前需用户确认）。
2. 放弃 groups、用 SLO 三参数换步内保护 —— 但会拿掉当前唯一的聚合乘算来源，与"聚合优先"矛盾，需用户拍板。

**(e) decode 侧字节的真实构成（台账分账，不是本轮新测）**：深窗 decode 的字节里 dense 权重占 73.9% 且**按窗重复读**，`experts_device` 20.1%、`experts_host` 4.0%、`kv_host` 0.4%，链路占用 23-27 GB/s（`/Users/steven/Projects/LLM/AC922-next-iterations.md:238-245`）。⇒ decode 的把手是**合窗**（多个窗口的行合进同一步，摊薄每步的 dense 字节），不是挪 KV/专家槽位（该两项已判负并写死：同文件 240-242）。

---

## 6. "多个冷窗一起处理到底好不好"——代码给出的答案

一次借还（lend）把**所有**待读 prompt 的剩余 token 求和后一起定步（`src/engine/lm.rs:14901-14905`，注释即"Every prompt's tokens: they share the big steps a lend sizes for"），借的是 host tier / KV 尾部腾出的那块 VRAM；`--prefill-slots` 只限制同时预填的窗口数（准入闸门 `prefilling.len() < prefill_slots`）。

按 §1 模型：K 个各 T token 的窗口，合并 ⇒ `rounds = ceil(KT/m)`；分开 ⇒ `K x ceil(T/m)`。合并**严格不劣**（省掉 K-1 次向上取整的尾轮，而那正是"短尾轮仍搬整带"最浪费的地方，`src/engine/lm.rs:2808-2813`）。所以"多冷窗并行"在**字节上是优的**，它变坏的唯一途径是：合并后每步的墙钟变长 → 步边界变稀 → decode 行与 TTFT 被拖（§5），以及准入不封顶导致队列雪崩。

⇒ 结论与建议：**保留合并（不降承载力），把"何时允许再来一个深窗"上移到准入**，并用 `--prefill-slots` 作为唯一的手动旋钮；`--prefill-slots 1 vs 2` 的实测同效与此一致（合并发生在步内，slot 只改排队位置）。

---

## 7. 纠正一个前提：跨岛链路不是"已打满的 25 GB/s 管子"

用户口径："两岛靠 PCIe 4.0 x16 桥接（~25 GB/s）已打满，各 stage 在排队等跨岛链路喂专家。"

代码与文档给出的事实不同：

- 专家权重来自**本 socket 的 pinned host 内存**，走该卡自己的 NVLink2 host 链路（C2C），不跨 socket。实测：单卡读本节点 pinned host **68.5 GB/s**；同 socket 两卡合用 133-135 GB/s；跨 socket 读 46-56 GB/s（`docs/ac922.md:19-25`）。`--numa auto` 已把线程与各卡 pinned arena 绑到各自节点（`src/hw/numa_bind.rs:1-12`；绑错节点会让 GPU2/3 从 93 掉到 62 GiB/s，见 lapilli 借鉴文档）。
- 面板 `link` 那根柱子的口径：`links_of` 给每卡一条 host link（C2C）gauge，`full_scale` 由 NVML 的 C2C links 数与每链路 MB/s 推算（`src/server/stats.rs:709-720`，`scale::c2c_gb_s`），分子 `legion_rx_bytes` 是 Legion 自己计的 host→设备字节。因此"均值 22.8-29.3 GB/s"应对照**单卡实测 68.5 GB/s**，约 33-43%，**不是 100%**。
- 跨岛 PCIe 4.0 x16 承载的是 PP 的残差/激活交接（`--long-dataflow` 的 mailbox），量级是 `tokens x hidden x 4 B`，与专家带相差三个数量级，不是那 16 TB 的通道。

**所以准确的定性是**：prefill 的墙钟 ≈ `bytes / 有效吞吐`，而有效吞吐只有链路标称的 1/3 —— 约束是**每轮的串行链**（读 router → 排拷贝 → 等拷贝 → matmul，ring 深度 2-3 决定的重叠窗口），不是链路的字节容量。这与台账 §437"prefill 是搬运相但链路只用 25% ⇒ 瓶颈是串行"一致。两条改法都成立：**减少每轮字节**（§2 放大 micro、§3 路由门）或**提高重叠**（ring，已判胜到 3；`--prefill-stage-pieces`、`--prefill-keep-spread`、`--prefill-keep-repack` 均已判负）。

---

## 8. 与旧 A/B 台账衔接（避免重复劳动）

| 旗标 | 状态 | 出处 |
|---|---|---|
| `--prefill-ring 3` | **判胜，已在生产** | `/Users/steven/Projects/LLM/AC922-pp-1231.md:128` |
| `--long-pipeline-micro 1536` | 判负（MB/tok +79%），方向已标定 | 同文件 `:108-114` |
| `--prefill-stage-pieces 4` | 判负 | 同文件（§wave） |
| `--prefill-peer-stage` | 带载下判负（对端不空闲即不触发；工况需同节点 2 卡对） | 同文件；`/Users/steven/Projects/LLM/AC922-next-iterations.md` §436.11 |
| `--prefill-keep-spread` / `--prefill-keep-repack 65536` | 判负 | `/Users/steven/Projects/LLM/AC922-pp-1231.md:136` |
| `--long-dataflow-async` | 判负 | `/Users/steven/Projects/LLM/AC922-next-iterations.md:226` |
| 把 VRAM 从专家挪给 device KV（`--kv-cache-tokens`） | 判负并写死（收益上限 0.4%） | 同文件 `:240` |
| `--pipeline-mtp-split`、`--split-last-extra` | 判负（深窗三点同号负） | 同文件 §8.1、`docs/serving.md:53-54` |
| `--expert-peer-fetch` share/ctas | 关闭为速度票（decode 的 host 字节仅 4.0%） | 同文件 `:241` |

**未被任何台账测过、且静态分析支持的方向**：① 放大 `--long-pipeline-micro`（4096 / 6144）；② `--long-micro-per-stage`（含设 0 钉死与调大两臂，中窗区间）；③ `--long-micro-even` / `--long-micro-taper`（省短尾轮，代价是贪心文本与默认不同）；④ 为 `stages > 1` 开路由门的代码票；⑤ 准入层深度闸门（§5(d)-1）。

---

## 9. 候选把手排序（机制 / 理论收益 / 代价 / 验收）

| 优先级 | 把手 | 机制 | 理论收益 | 代价与风险 | 验收尺 |
|---|---|---|---|---|---|
| P0 | `--long-pipeline-micro 4096`（再 6144 一臂） | 字节 ∝ 1/m（§1/§2） | 搬运字节 −25%（−50% @6144），夹具 97 s → ~73 s | 长窗步缓冲随 m 增长，与 ring 3 抢 VRAM，有 1.0 GB 差量 OOM 先例；步边界变长放大 §6 现象；复活点变稀 | `MB/token`（应 ≈21.3）、`link`、夹具墙钟、`HEALTH-OK`、det 门禁 sha 不变 |
| P0 | 准入层深度闸门（新代码） | 按本 boot 承载力与待读 token 数决定是否即刻开读，把超时保护移出步内 | 保住 groups 的聚合乘算同时压住队列尾；queue max 57.2 s / wall 425.8 s 那类事件（`AC922-qfn-window-budget-policy.md:101`） | 需要承载力口径（§1 模型 + 面板分账），策略需可关；不改数值 | 队列尾 p90 < 5 s、暖流 tg 不降、无新增超时 |
| P1 | 为 `stages > 1` 开路由门（代码票） | 每层只搬本 micro 路由到且未驻留的专家（§3） | 字节上限 −35%（高于 P0 的 −25%） | 每层多一次 router 读回 = 新增串行点；`AHEAD_PER_TOKEN` 按本机 68.5 GB/s 重标；与 peer-stage / stage-pieces 互斥 | 门开/门合同 boot 的 `staged` 字节占比、`link`、墙钟；输出逐位一致 |
| P1 | 合窗（rider/lend 代码票，台账 #1） | 多个 decode 窗合进步，摊薄每步 dense 字节（§5(e)） | 深窗 decode dense 占 73.9%，是唯一聚合乘算来源 | 二开门条件（`can_lend` 与 `!short` 早退）易饿死流；需 ≥3 次重复量尺 | `bytes/row-token` 随并发持平或降 + decode 相 dense 占比下降 + 满窗冷灌劣化 ≤3% |
| P2 | `--long-micro-even` / `--long-micro-taper` | 消掉"短尾轮仍搬整带"（`src/engine/lm.rs:2808-2813`） | 每步省 ~1 轮 ≈ 1-3% | 改变浮点求和顺序 ⇒ 贪心文本与默认不同，需门禁/产品决策；多模态哨兵必须进门禁 | 省下的轮数 + det/IMG sha 记录 |
| P2 | `--long-micro-per-stage` 两臂（0 / 4） | 中窗是否提前触顶（§2） | 中窗（20-40K）区间字节 ±，气泡 ∓ | 与 P0 耦合，必须单因子；长窗臂无效 | 中窗夹具的 MB/tok + 墙钟 |
| — | dataflow 家族（含 peer/async） | — | 已在生产 / 已判负（§4） | peer 遇外置卡必崩 | 不立项 |
| — | 链路带宽类（跨岛改道、按岛 mbind） | — | 前提被 §7 否掉；lapilli 侧 mbind 实测更慢 | — | 不立项 |

---

## 10. 本轮未决事实（下一步开工前先核对）

1. **当前生产 argv 需只读复核**：本机台账记为 bin-1231 + anchor + `--prefill-ring 3`（`/Users/steven/Projects/LLM/AC922-pp-1231.md:156`），而窗口预算文档记的是另一组关键档（`--pipeline-groups 6 --long-batch-tokens 4096 --max-batch-tokens 4096`，`prefill-slots` 未设=默认 4；`AC922-qfn-window-budget-policy.md:5,86`）与 wave 记录里的 `--prefill-slots 2` 不一致。**开工前以远端 `/data/work/legion/start-prod-512.sh` 与 `/tmp/argv-prod-*.nul` 为准**（只读 `cat`），并确认是否含 `--deterministic`（决定 SLO 三参数是否根本可用）。
2. **P0 的显存余量**需先离线算：`LongStep` 缓冲在 `m=4096/6144` 下的增长，与 ring 3 的 3×1.9 GB 之和是否落在单卡 16 GB 的借出预算内。这一步可以用启动日志的既有实测（`first`/`last` 两点插值，`src/engine/lm.rs:2649-2665`）静态推，不必起服务。
3. **`--prefill-slots` 语义提醒**：它不是"slots 预留影响单流性能"的旋钮（`src/cli/serve.rs:1650-1658`：只决定同时预填的窗口数与状态槽数量，`src/engine/lm.rs:1338` 只影响行数预算），面板上看到 3 个并行 prefill 与此一致。

## 11. 下一步（按序，等实测授权）

1. 只读核对生产 argv 与 `--deterministic` 状态（§10.1）。
2. 静态算 P0 显存（§10.2），给出可安全尝试的 `m` 上界。
3. 单因子 A/B：`m=4096` 一臂 →（通过则）`m=6144` 一臂；每臂记录 `MB/token / link / 夹具墙钟 / HEALTH`。
4. 并行开两张代码票：准入层深度闸门（P0）、`stages>1` 路由门（P1，先用 `LEGION_DEBUG_ROUTE_GATE` 在 1 卡上验输出逐位一致，再改 `stages==1` 判据）。
5. 合窗票按台账既有靶子与三件套验收推进，不重复开账。
