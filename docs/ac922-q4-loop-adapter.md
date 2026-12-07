# AC922 Qwen4-35B-A3B 循环核心适配器（`--loop`）

状态：**已编码、编译验证中**（2026-12-06）。目标 = 在 NVFP4 栈上跑通
`sliderforthewin/Looped-Qwen4-35B-A3B` 的 `T=3` 侧车，并把它作为一次**质量换深度**的立项，
不是速度立项。
配套：`docs/ac922-nvfp4.md`（NVFP4 权重线与 q4 基线）、`docs/ac922-bench-catalog.md`（评测口径）。

**行锚（工作树 @ `23b741a1` + 未提交改动）**

| 锚 | 位置 | 是什么 |
|---|---|---|
| 侧车读取 | `src/hf/loopq4.rs:68` | `Bundle::open`：manifest 契约与 `SafetensorsFile` |
| 折叠 | `src/hf/loopq4.rs:445` | `folded()`：`+1` / `tanh` / 转置，产出 `blk.{slot}.loop_*` |
| 未知键守卫 | `src/hf/loopq4.rs:528` | 未被折叠读取的键必须只是 `*_tanh` 冗余件 |
| 槽位改写 | `src/hf/loopq4.rs:280` | `apply()`：复制权重、重写 `block_count`/`compress_ratios` |
| 权重复制 | `src/hf/mod.rs:341` | `Builder::replicate_layer`：克隆前缀下的 tensors/recipes/stacks |
| 图侧编号 | `src/model/qwen4/loopq4.rs:45` | `Q4Loop::parse` 与 `slot/phys/head/is_entry/mixer_at/aux` |
| 图侧算子 | `src/model/qwen4/loopq4.rs:241` | `entry`（`:241`）与 `mixer`（`:271`） |
| 权重结构体 | `src/model/qwen4/loopq4.rs:295` | `EntryW`（`:295`）/ `MixerW`（`:324`），使单测能脱离 `Model` 驱动同一份代码 |
| 挂进 HC 链 | `src/model/qwen4.rs:1560` | 三个钩子（anchor `:1562`、entry `:1570`、mixer `:1586`） |
| anchor 跨 stage | `src/model/core.rs:884` | `Inputs.aux_in/aux_out`（`InputParts` `:913`） |
| 通道判定 | `src/model/core/arch.rs:161` | `Arch::loop_aux` / `is_looped` |
| 搬运 | `src/model/core/exec.rs:4212` | `parts()` 取 flags，`hand_off*` 复制 aux |
| 拒绝 | `src/engine/lm.rs:4565` | `--loop` + `--spec mtp` |
| CLI | `src/cli/serve.rs:530` | `--loop DIR`（env `LEGION_LOOP`）、`--loop-depth N` |

---

## 1. 上游契约（实测，不是抄文档）

模型 = `Qwen/Qwen4-35B-A3B`（`qwen4_moe`，40 层 = 10×[3 GDN + 1 QSA]，hidden 2048，
`hc_count` 4 流 ⇒ 展平 `S = 8192`，256 选 8 + 1 共享专家，10.2B 3-gram PLE 落在 **L2**，
ctx 1 048 576）。侧车只循环**中间 16 层 L12..27**，prelude L0..11 与 coda L28..39 每 token 各跑一次。

仓库里三种等价投放（`/data/models/LLM/Looped-Qwen4-35B-A3B/`）：

| 路径 | 张量数 | 说明 |
|---|---:|---|
| `mlx/default_t3/` | 54 | 完整 v4 契约：额外带 `gm_tanh`、`gamma_tanh`、`one_plus_dkappa_tanh` 预折叠件 |
| `sushi/default_t3/` | 36 | 同一检查点的子集：`gs_tanh` 只存折叠态，其余存原值 |
| `loop/` | 36 | `sushi/default_t3` 的副本（同 `sha256 c589e2b94a15703f…`） |
| `sushi/default_t2/` | 26 | 少一份 `pass.2.*`（10 键）；结构与 t3 同构，`--loop-depth 2` 可直接指它 |

**元数据实值（`loop_adapter_mlx.json`，2026-12-06 直读，非抄 README）**，三份投放完全同构：

| 字段 | t3 | t2 | 对我们的意义 |
|---|---|---|---|
| `tensor_count` | **36** | **26** | 与 safetensors 头逐键相符；README 正文写的 22/16 是按逻辑组的笔误，不采信 |
| `core_start/core_end` | 12 / 28 | 12 / 28 | 循环域，与 §2 的 `[12,28)` 一致 |
| `num_passes` / `max_trained_passes` | 3 / 3 | **2** / 3 | t2 包只带 2 遍；`--loop-depth` 超过 `num_passes` 必须拒 |
| `mixer_source` / `s_hat_mode` / `delta_rms_match` | core_exit / rms_match / true | 同 | §1 的放行三条件 |
| `loop_cd_omega` / `loop_cd_ref` / `loop_cd_rms_mode` | **0.0** / first / per_stream | 同 | LoopCD 关闭（ω=0），与 §5 一致；非 0 直接拒 |
| `has_dflash_bridges` | **false** | false | 无需 dflash 桥件；本适配与 dflash2 正交 |
| `gate_lora_rank` / `coda_gate_lora_rank` / `coda_lora_layers` | **16** / 0 / 0 | 同 | rank 描述训练配置；`strip_zero_loras=true` 且 Phase A 的 B 全零 ⇒ 包内确实无 lora 键，**校验不得要求 `gate_lora_rank == 0`** |
| `sushi_compat` / `dtype` / `format` | true / bfloat16 / `mlx_serve_looped_qwen4_exp_v1` | 同 | 我们读的虽是 `sushi/…_mlx.json`，格式名带 mlx，勿据此误判投放 |

**键集实测**（纯 stdlib 读 safetensors 头，非推断）：`sushi/default_t3` 与 `loop/` 各 36 tensors /
2 个 `_tanh` / **无 lora 键**；`mlx/default_t3` 54 tensors / 20 个 `_tanh`（= 36 base + 18 折叠孪生
+ `gs_tanh`）。⇒ 与 §4 的键表一致，未知键守卫在两个投放上都可放行。

我们读 `sushi/default_t3`（= `loop/`），并在 `Bundle::open` 里**按 v4 契约校验**：
`mixer_source = core_exit`、`s_hat_mode = rms_match`、`delta_rms_match = true`、
`loop_cd_omega = 0`；其余形态（`layer_tap` 混源、LoopCD、LoRA 门）一律**加载期报错**，不静默降级。

**`*_tanh` 双生键关系（本机实测，非推断）**

| 断言 | 最大绝对残差 |
|---|---:|
| `one_plus_dkappa_tanh == 1 + tanh(one_plus_dkappa − 1)` | 1.19e-07 |
| `gamma_tanh == tanh(gamma)` | 1.16e-10 |
| `gm_tanh == tanh(gm)` | 1.87e-10 |

⇒ 折叠口径与官方一致；`mlx/` 多出的 18 个键正是这 3 类冗余件，因此"未读取键必须形如
`<已读键>_tanh`"这条守卫对两个投放都成立（`src/hf/loopq4.rs:528`）。

**权重规模**：侧车折叠前 22.8 MB（entry rank 128、4 个 mixer rank 128、若干 `[4, 2048]` 门向量），
`0` LoRA GEMM，`strip_zero_loras: true`。

**真 manifest 的额外键（实测，纯 stdlib 读 safetensors 头，本机无 numpy 也可跑）**

| 键 | 值 | 本适配器 |
|---|---|---|
| `sushi_compat` / `strip_zero_loras` | `true` | 容忍，不参与构图 |
| `gate_lora_rank` / `coda_gate_lora_rank` | `16` / `0` | 门 LoRA 若**非零且未被折叠**才拒绝；实测 36 键里无 lora 张量 |
| `max_trained_passes` / `coda_lora_layers` | `3` / `0` | `--loop-depth` 上界取 `min(trained, max_trained_passes)` |
| `loop_cd_ref` / `loop_cd_rms_mode` | `first` / `per_stream` | `omega = 0` 时忽略 |
| `format` | `mlx_serve_looped_qwen4_exp_v1` | 前缀检查同时放行 `…_q4_v4` |


---

## 2. 槽位虚拟化：卡数不是轴，槽号才是

引擎的一切（stage 分配、KV 环、`owns_kv`、`is_delta_net`、`compress_ratios`）都按
`il ∈ 0..block_count` 索引。适配器**不新增机制**，只是把核心层再编一次号：

```
[prelude 0..11][pass0 12..27][pass1 28..43][pass2 44..59][coda 60..71]
slot(cs,pass,ip) = pass == 0 ? ip : core_end + (pass-1)*core_len + (ip - core_start)
```

T=3 ⇒ `block_count` 40 → **72**（`n_slots = ce + (T-1)*len + (n_layer - ce)`）。

| 账 | T=1 | T=2 | T=3 | 比 |
|---|---:|---:|---:|---:|
| 层槽 | 40 | 56 | 72 | ×1.8 |
| QSA 槽（`(il+1)%4==0`） | 10 | 14 | **18** | ×1.8 |
| GDN（delta-net）槽 | 30 | 42 | **54** | ×1.8 |
| 每 token 的核心计算 | 1× | 2× | **3×** 核心层 | — |

**层型不变量**：`core_start = 12`、`core_end = 28` 都是 `full_attention_interval = 4` 的倍数 ⇒
`slot − ip = pass × core_len ≡ 0 (mod 4)` ⇒ `(slot+1)%4 == (ip+1)%4`。
所以引擎现有的"按槽号判层型"的规则**自动**给出正确答案，无需任何 arch 侧补丁
（单测 `slots_number_the_core_again` 把这条钉死）。

**代价（必须诚实记账）**：

1. **KV ×1.8**。深窗驻留预算不变时，4 卡满窗并发数会从 4 掉到 2-3；`--resident-window-budget`
   要按 T=3 重取。
2. **核心权重 ×T**。`replicate_layer` 克隆张量条目；**NVFP4 专家栈是 `Arc` 共享**，host 侧不复制
   （RAM 只涨稠密部分），但每 stage 的 VRAM 里是各自独立的槽。
3. **tg ÷≈1.8**。40 → 72 槽的每 token 层功；官方在 H100 上报 `T=3` 1 120-1 360 tok/s、
   `T=2` 1 490-1 740（同机 `T=1` 未给），量级一致。

---

**coda 与循环槽号相撞（真检查点才暴露，2026-12-06）**

槽号 `[prelude 0..11][pass0 12..27][pass1 28..43][pass2 44..59][coda 60..71]` 与 backbone 自己的
命名**重叠**：40 层检查点把 coda 的 L28..L39 注册成 `blk.28..39`，而 pass1/pass2 正要占这段号。
首次真机 boot 即在 `src/hf/loopq4.rs:328` 报
`slot 28 (layer 12, pass 1) is already named`。合成夹具测不到这条，因为它的 `n_phys` 与槽号是分开
造的。

解法是**先搬尾、再复制**（`Builder::move_layer` / `Builder::numbered_layers`，`src/hf/mod.rs:376/388`）：

- 取所有 `>= core_end` 的块号（含 MTP 的 `blk.40`），**降序**逐个改名 `+ (passes-1)*len`；
  降序是为了让某次改名不会落在另一次还没读的号上。
- 搬完 coda 落在 60..71，与 `Q4Loop::phys(il) = il - (passes-1)*len` 完全对齐；MTP 落在 72，
  越出 `block_count` 因而不被引擎构进模型。
- 之后才做 `replicate_layer(ip → slot)` 的复制，此时守卫检查的槽号确实全空。

改名只动 `tensors` 的名字与 `recipes`/`stacks` 的键，**字节与配方不变**，所以 NVFP4 的
`Arc<Nvfp4Stack>` 共享（host 专家数据不复制）不受影响。

---

## 3. 数学（与 `mlx_sidecar.py` 逐项对齐，全 F32，eps 1e-6 在根号内）

约定 `N(x,w) = x · rsqrt(mean(x²)+eps) · (1+w)`、`M(src,ref) = src · rms(ref)/rms(src)`，
**mean 沿 hidden 轴、逐流**（`[hidden, hc, n]` 视图，`src/model/qwen4/loopq4.rs:241` 的
`cut/gate/flat` 三个视图函数负责换形，不产生拷贝）。

**entry**（跑在每个额外 pass 的首槽：T=3 时在槽 28、44）：

```
ns = N(s_prev, norm_s)          # s_prev = 本 pass 进入核心前的流（= entry 的输入）
na = N(anchor, norm_a)          # anchor = 进入槽 12 的流，全程不变
s_hat = M(ns, anchor)
delta = M( ([ns|na] @ entry_a) @ entry_b , anchor )
out   = anchor + gs_tanh·(s_hat − anchor) + tanh(gm)·delta
```

`entry_a_t` 是 `[2S, 128]`，加载期切成两半 `loop_entry_a1` / `loop_entry_a2`，
图里 `add(mm(a1,ns), mm(a2,na))` ⇒ 不物化 `[2S, n]` 拼接（4 卡 16K chunk 下那是 1 GiB）。

**mixer**（跑在槽 `slot(pass, 15|19|23|27)`，**在其层块之前**）：

```
u     = N(m_src, mix_norm)      # m_src = 本 pass entry 的输入（core_exit 语义）
delta = M( ((u @ mix_a) @ mix_b), x )
out   = (1 + tanh(kappa − 1))·x + tanh(gamma)·delta
```

`+1` 与 `tanh` 全部在**加载期折叠**，所以图里"读到的就是乘数"，节点数最少。

---

## 4. stage 边界与 anchor 通道

规则（`Q4Loop::aux`）：`aux_in = !produces && reads`，`aux_out = (produces || aux_in) && ∃ head(p) ≥ layers.end`。
纯过路 stage 直接把 `aux_in` 标成 `aux_out`（零额外拷贝）；搬运仿 `res_in/res_out` hop-by-hop。

切分约束：**每个额外 pass 必须整段落在一个 stage 内**（切点不得落进 (28,44) 或 (44,60)），
否则一个 entry 的 `s_prev` 与其 mixer 分属两卡 ⇒ `passes_whole` 判假并 `Unsupported`，不会静默算错。

| 4 卡候选 | 槽段 | 判定 |
|---|---|---|
| `24 20 20 8` | 0-23 / 24-43 / 44-63 / 64-71 | ✓ pass 边界 28/44/60 全在段界外 |
| `28 16 16 12` | 0-27 / 28-43 / 44-59 / 60-71 | ✓ 且每 pass 恰好一 stage（最规整） |
| `20 20 20 12` | 0-19 / 20-39 / … | ✗ 36 落在 pass1 内部 |

---

## 5. 拒绝清单（加载期报错，不静默）

| 条件 | 位置 | 原因 |
|---|---|---|
| `--spec mtp` / spec verify | `src/engine/lm.rs:4565` | verify 步需要额外的 draft 行形状，且 MTP 头注册在 `blk.{n_layer}`（`src/hf/qwen4.rs:436`）。§2 的尾部上移会把它一起带出`block_count`（不再压占循环槽），但 spec 路径本身仍未在循环栈上实现，照旧拒绝 |
| `--tp-seq-par` | `src/model/qwen4.rs:1505` | 序列并行会切列，entry/mixer 的 `[S, n]` 展平视图不再成立 |
| layer taps | `src/model/qwen4.rs:1500` | 逐层探针会记录到错误的槽 |
| `loop_cd_omega ≠ 0` | `src/hf/loopq4.rs:118` | 参考实现的 LoopCD 未启用 |
| PLE 落在 core | `src/hf/loopq4.rs:579` | 每层 n-gram 嵌入只跑一次，被复制的层拿不到它 |
| `mixer_source ≠ core_exit` / `s_hat_mode ≠ rms_match` / `delta_rms_match=false` | `src/hf/loopq4.rs:97/104/111` | 未实现/未经训练的契约 |
| 未知侧车键（非 `*_tanh`） | `src/hf/loopq4.rs:528` | 可能是一份被丢弃的门控 |
| ↳ 但 `pass.{q}.`（`q >= --loop-depth`）**不算丢弃** | `src/hf/loopq4.rs:528` | 一份包服务所有深度，浅跑时更深 pass 的门控本就不读；首版守卫把 `--loop-depth 2` 判死（报"10 tensors unread" = `gs`+`gm`+每 mixer 的 `dk`/`gamma`），已修并加用例 |
| GGUF 输入 | `src/cli/serve.rs:530` | 侧车在 HF 构图期接入，GGUF 路径没有槽位改写点 |

---

## 6. 测试

`tools/ac922/q4loop_synth.py` 造一个**同契约、测试尺寸**的合成侧车（hc 4 × hidden 8、
core [4,12)、mixers 5/7/9/11、T=3、rank 4、BF16 矩阵 + F32 向量、36 键与 `sushi/default_t3` 同构），
约 36 KB，落在 `tests/data/q4loop/synth/`。两份夹具对应两份契约：

| 夹具 | Rust 测试 | 钉住的东西 |
|---|---|---|
| `folded.{json,f32}` | `folded_matches_the_sidecar` | 加载期折叠：`+1`、`tanh(gm)`、`tanh(gamma)`、`1+tanh(k−1)`、转置进 ggml 序。容差分档：`*_gs/*_gm/*_dk/*_gamma` 1e-6，其余 1e-7 —— 门控由 float64 `tanh` 下取整，加载器是 float32 `tanhf`，差一两 ulp 属正常；`+1` 与转置是数据搬运，须到末位 |
| `chain.{json,f32}` | `entry_and_mixers_match_the_reference_chain` | 用**同一批折叠权重**在 CPU 后端跑图，对齐参考链 1e-4。夹具同时落盘**逐级中间量**（`ns/na/shat/dpre/dmatch`、`mu/mdpre/mdmatch`），图里为每个中间量建独立探针节点，失败时一次报全部，直接指名是哪一段先偏 |
| — | `slots_number_the_core_again` | 生产几何（12..28、T=2/3）的槽号、层型不变量、aux 通道、stage 判定 |

`ggml_mul(a, b)` 只把**第二个**操作数广播到第一个（`ggml_can_repeat(b, a)`）。所以 `rms_match` 的
`mul(src3, ratio)`、entry/mixer 的 `mul(x3, gate)` 一律**宽张量在前**；低秩乘积进 `rms_match` 之前
必须先 `cut` 成 `[hidden, hc, n]`，直接喂 `[hc·hidden, n]` 会在图构建期 SIGABRT。

**读回被比较的节点前必须 `ggml_cont`（本轮踩实）**：测试把 46 个 `reshape` **视图**当图叶子。视图不占
自己的 compute buffer —— ggml 在父节点的最后一个消费者跑完就回收那段地址，于是两个不同阶段的视图可以
落在同一地址上，各自读到**别人的数**。症状极具迷惑性：`entry_p1` 读到的是 `mix_p1_L7` 的参考值、
`mix_p1_L11` 读到 `entry_p1` 的、`mix_p2_L9` 干脆是未写过的 `-0.0`，看起来像数学错，其实计算全对。
修法是把每个被读叶子 `ctx.cont()` 实体化（它成为真正的节点，分配器保留到图结束）。判别用的第二条独立
证据：同一张图里再手工搭一条裸节点链，**hand-vs-numpy 1e-8、hand-vs-adapter ≈1** ⇒ 表达式对、读数错。

⇒ 定下的口径：**任何"多叶子共图"的数值对照测试，叶子必须 `cont`**。生产路径不受影响，因为它每层只有一
个下游消费者，读的是刚算完的节点。

```
cargo test --release q4loop          # CPU，无需 GPU
```

`tools/ac922/q4loop_fixture.py` 另外可对**真实**侧车跑同一条参考链，并交叉验证
`sushi/default_t3` 与 `mlx/default_t3` 输出差 < 1e-5（本机已过）。

**基线位**：`--loop-depth` 无法取 1（`apply` 要求 `2..=trained`）。T=1 的等价物是**不加 `--loop`**，
它必须与不加旗标逐位一致 —— 这是循环适配器自己的 bitwise 门。

---

## 7. 启动

```bash
/data/work/legion/bin-q4loop serve \
  --model /data/models/LLM/Qwen4-35B-A3B-NVFP4 \
  --device cuda --gpus 4 --layer-split 28,44,60 --experts cache \
  --loop /data/models/LLM/Looped-Qwen4-35B-A3B/sushi/default_t3 --loop-depth 3 \
  --ctx-size 262144 --resident-window-budget <按 T=3 重取> ...
```

`--layer-split` 在 Legion 是 `Vec<usize>` 且 `value_delimiter = ','`（`src/cli/serve.rs:520`）：
**空格分隔会被 clap 判为多余位置参数**。而它的内容是**切分边界**、不是每段层数：
`n_stages = layer_split.len() + 1`（`src/engine/lm/layout.rs:178`），`Layout::plan` 再按
`want = gpus.max(n_stages)` 索要显卡（`layout.rs:213`）。

| 卡数 | 写法 | stage 划分 |
|---|---|---|
| 4 | `28,44,60` | `[0,28)` prelude+pass0 / `[28,44)` pass1 / `[44,60)` pass2 / `[60,72)` coda |
| 2 | `28` | `[0,28)` prelude+pass0 / `[28,72)` pass1+pass2+coda —— **仅 T=2 可用**，见下 |

**2 卡 × T=3 实测装不下**（2026-12-06 09:05，`Q4_SPLIT=28 Q4_DEPTH=3`）：boot 与折叠全部成功、
自述行正常，死在 warmup 建图 —— `cannot build a 512-token prompt step: out of GPU memory on CUDA1:
a 512-token step needs a 241 MiB compute buffer and 152 MiB are free with the other step graphs
dropped`。stage 1 独扛 44 槽（pass1+pass2+coda），稠密段 + 专家缓存把 16 GiB 吃到只剩 152 MiB。
⇒ **2 卡只能做 T=2 机制冒烟；T=3 的任何数字都必须来自 4 卡 `28,44,60`**（`--max-batch-tokens 256` +
缩 `--expert-cache-gib` 的残形能起来，但那种形状测出的 tg 不代表生产）。

**别写 `28,16,16,12`**：那是 4 个边界 = 5 段 = 索要 5 张卡，实测报
`3 GPUs asked for, 2 found`（2 卡 + `28,44` 时）。合法边界只能落在 pass 头上（28/44/60），
否则 `Q4Loop::passes_whole` 会在加载期拒（§4）。

一键双臂（同一二进制，loop / no-loop 公平对照；会先停生产、绑 `127.0.0.1:$PORT`）：

```bash
bash eval/q4loop.sh                 # T=3 循环臂
Q4_NOLOOP=1 bash eval/q4loop.sh     # 同二进制对照臂
bash eval/wprod.sh restore          # 交还生产（必须）
```

启动自述行：`looped core: layers 40 -> 72 slots (3 x [12, 28) passes), mixers [15, 19, 23, 27],
rank 128/128, bundle c589e2b94a15`。**没有这一行 = 旗标没生效**。

## 8. 收益与验收

官方 8 套件（681 题，`Qwen4-35B-A3B-FP8`，stop-only）：`T=1` 宏平均 **75.37%** → `T=3` **81.08%**，
**7 胜 1 平 0 负**；LCB v6 48.33→66.67（+18.33pp）、AIME24 86.67→93.33、BFCL 90.00→93.33、
HumanEval+ 77.44→78.05。

我们的验收次序（红线：**不许用质量换速度**，改数值路径必过三门禁）：

1. **`--loop` 关闭时逐位复现基线：已通过**（§16 臂 P）。旧二进制 `bin-q4.new`（04:29，树里还没有循环代码）
   与新二进制 `bin-q4loop.new` 在同 argv（4 卡 0/1/3/4、`--layer-split 10,20,30`、budget 524288、无 `--spec`）
   下 `det3r` 六题哈希逐位相同：`678feff2118c3405 56372bad7b4e339b 892086b912bf3e84 1e7358bb8cdb9cb8
   2871971bb6514cd5 2eeb792ef39ca594` ⇒ 循环代码在关闭时**完全惰性**，共享路径零回归。
2. T=3 单流：tg 预期 **≈34.7**（无 spec 对照 62.4 ÷ 1.8；§8.1 的 34-40 是从含 MTP 的 76.0 起算的，
   循环臂带不了 MTP 头，锚必须是 62.4）。实测 **30.4**（−12%，定位见 §15），满窗 C2 聚合 34.4（§15）。
3. 质量链重跑（模型行为变了）：det×3、quant_quality、divprobe、NIAH 多深度、HumanEval、acc 漂移哨兵。
4. 满窗并发定档复核：KV ×1.8 之后 4 卡 4 路满窗大概率保不住，按"至少 2 路满窗"重取预算。

## 9. q4 对照基线（2026-12-06，4 卡 0/1/3/4，NVFP4 未循环）

同一二进制、同一 lane 形状，仅差 `--loop`。日志 `logs/legion-4-20261206-043936.log`，
汇总 `f5/q4meas*.summary.txt`。

| 工况 | tg |
|---|---:|
| 单流 2K（短窗地板） | **76.0** / 68.6（两次 boot） |
| 并发 8K / 20K / 33K | 73.3 / 71.2 / 73.0 |
| 并发 64K | 54.5 |
| 满窗 262144 × 2 | `FULLWINDOW-PASS`（edge-exact） |

启动自述：`expert cache layers=41 slots=10496 gib=18.375 profile=None`；
`KV host tier device_tokens=251392 host_tokens=1179648 host_gib=19.83`；
`resident window budget=1310720 starve_s=600`；`hit_rate=1.0`、warn 0。

**两条口径坑（都已结案，勿重犯）**

1. **`det3.py` 对思考模型是假通过**。它只哈希 `message.content`，而本栈答复落在 reasoning 通道，
   于是 6 题全哈希成空串 `e3b0c44298fc1c14…`，`DETERMINISM-PASS` 毫无信息量。改用 `det3r.py`
   （哈希 `content + reasoning`）。§8 次序 1 的"逐位复现基线"必须用后者背书。
2. **`--layer-split` 必须逗号**：空格写法会被 clap 拒（见 §7）。

**未结观察**：`s8k_x4 tg [1.4, 1.7, 26.0, 27.9]` —— 4 并发下两快两慢，与深窗 rider 病根
（`docs/ac922-rider-lane-plan.md`）一致；循环栈把 KV 抬到 ×1.8 之后这个偏置只会更重，取 T=3 数字时
同框记录每流 tg 分布，不只看均值。

## 10. 挂账

- **`--loop` 用于 flash-next（`alesha-pro/Looped-Qwen3.8-Flash-Next`，2026-12-01）——已核到底，
  分四段**（详见 §13）：arch 侧**零改动**即可（`general.architecture=qwen4exp` 正是 `src/model/qwen4.rs`，
  `loop_aux`/`is_looped`/anchor 通道都在这一份文件里；48 层、`full_attention_interval=4`、
  core `[16,32)` 过 §4 整除律）。缺的是**件**（该仓只发 `ckpt_final` v3、不发 `loop_adapter_mlx`）、
  **折叠器两项**（非零 LoRA 真折叠、`dflash_bridges.*` 键）、**部署形状**（生产只有 GGUF，而槽位
  虚拟化在建包期；机上无 flash-next 源 ckpt）。
- `ckpt_best_alesha_v3.safetensors`（T=1..8 多时长，vLLM/Strata 用的规范件）：本适配器只吃
  `loop_adapter_mlx.*` 侧车件，多时长件需要另一套键表。
- LoopCD（`omega=0.15` 官方还有一档 +3.11pp）：当前拒绝。
- KV ×1.8 与 `--resident-window-budget` 的联动，以及深窗 rider 病根（`docs/ac922-rider-lane-plan.md`）
  在循环栈上的复现。

## 11. 真机冒烟（2026-12-06 08:51-09:1x，dev 2 卡 2/5，`bin-q4loop.new` sha `3cd6eea7`）

生产 4 卡全程未受影响（`/health` 200，卡 0/1/3/4 占用不变）。

| 项 | T=2（`--layer-split 28`，`--resident-window-budget 262144`） | 读法 |
|---|---|---|
| 自述行 | `looped core: layers 40 -> 56 slots (2 x [12, 28) passes 16), mixers [15, 19, 23, 27], rank 128/128, bundle c589e2b94a15` | 折叠生效，槽数 = 40+16 |
| 专家缓存 | `expert cache layers=56 slots=4925 gib=8.116` | 56 槽全进缓存（未循环同 binary 是 41 层 / 10496 槽 / 18.375 GiB，槽粒度不同） |
| KV 分层 | `device_tokens=260544 host_tokens=786432 host_gib=16.41 nodes=[0,8]` | ×1.8 KV 后 host tier 承接更重 |
| 168K 深窗 | `prompt=168038 completion=45 wall=528 s`（prefill 527 s）、`decode_tok_s=24.8` | 跑通、无 OOM、无 panic |
| 输出正确性 | 针线题答复 `The Kestrel coupling is rated at 41.5 Nm.` | 检索与语言通路正常 |
| 算术 | det3r 题 `27 × 43 = 1161`（正确） | 网络未被折叠数值破坏 |
| 确定性 | `DETERMINISM-PASS`（det3r，6 题 ×3 跑，逐题哈希一致） | 温度 0 稳定 |
| T=3 | warmup 建图即 OOM（§7） | 2 卡不可测，必须 4 卡 |

**三条别再踩的**

1. **答复字段名**。Legion 的思考通道是 `reasoning_content`（`src/server/routes/chat.rs:64`），
   冒烟原先读 `m["reasoning"]` ⇒ **每一次**冒烟都打 `smoke text: ''`，与循环无关，几乎把一条
   通过的臂判死。已修（`content + reasoning_content`），并把冒烟窗做成 `Q4_SMOKE_K`（行数，
   ×26 ≈ token；5600 行 ≈ 168K，不是当初注释写的 131K）。
2. **深窗会越过物理 VRAM**。168K 时 `stage_mib=[15793,15795]`，而 `total_mib=15360`、boot 自报
   `free_mib=1345`：每 512-token chunk 涨 ~3.9 MiB，越过物理边界后走进 UM/ATS 回落 host。请求
   仍跑完，但**这类越界一旦发生，tg 不能算循环栈的固有代价**。`eval/q4loop.sh` 现在每次 boot 打
   `stage_mib peak=… MiB (physical 15360; inside|OVERSHOOT)`，取数字时先看这一行。
3. **窗长要按实际 token 记账**。5600 行夹具实测 `prompt_tokens=168038`（2.466 字符/token），
   与早先按 3.262 估的 131K 差 28%。深窗对比一律以引擎回包为准，不以脚本名准。

**每 token 字节账（2 卡 T=2，供 4 卡对照用）**

- 解码：`decode_model_gb=7.15 GB/步`（`dense_gb=6.18`、`exp_dev=0.15-0.42`、`exp_host=0.24-0.48`、
  `kv_gb=0.18`），`step_ms=37-39`，`decode_mem_gb_s=170-192`、`roofline_pct≈19`、`link_gb_s≈10-12`。
  ⇒ 深窗解码由**稠密段逐 token 重读**主导（86% 的字节），C2C 链路远未顶满，专家置换只占小头。
- prefill：`step_ms≈1570`、`chunk_tokens=[512]`、`model_gb≈31`、`prefill_model_gb_s≈20`、
  `roofline_pct≈1.07` ⇒ 与解码相反，是 host 侧权重投送受限（0.85-0.9× 的 host 读落在
  `pre_exp_host_gb=16.65`）。

## 12. 同框配对（2026-12-06 09:07-09:22，dev 2 卡 2/5，同一二进制，只差 `--loop`）

两臂都是 `Q4_CARDS=2 Q4_SPLIT=28 Q4_BUDGET=262144`，臂 A 带 `--loop sushi/default_t3 --loop-depth 2`
（56 槽），臂 B 不带（40 槽）。**比值 = 成本的唯一干净读法**（跨卡数比绝对值会被 stage 形状污染）：

| 档 | A 循环 tg | B 对照 tg | A/B | A pp | B pp | A/B |
|---|---:|---:|---:|---:|---:|---:|
| `s2k_x1` | 38.9 | 56.5 | **0.688** | 310.4 | 432.7 | 0.717 |
| `c8k` | 35.7 | 52.3 | 0.682 | 405.1 | 569.0 | 0.712 |
| `c20k` | 35.4 | 52.6 | 0.673 | 437.6 | 600.2 | 0.729 |
| `c33k` | 36.3 | 51.4 | 0.706 | 439.9 | 617.5 | 0.712 |
| `c64k` | 33.5 | 49.2 | 0.681 | 435.1 | 610.3 | 0.713 |

**读法**

1. **成本就是串行层数**：tg 比值全部落在 **0.67-0.71**，槽数比是 `40/56 = 0.714`。五个窗深无一例外
   ⇒ 2 卡 T=2 **没有触发 VRAM 悬崖**（两臂 `stage_mib peak` 分别 14546 / 14542，都在 15360 以内），
   付出的是纯计算。pp 同步按 ~0.71 收缩，说明 prefill 也在同一条串行链上，不是只打在 decode。
2. **外推 T=3**：槽数 `72/40 = 1.8` ⇒ 预期 tg 系数 **0.556**。用 4 卡未循环基线 76.0 起算，
   T=3 单流应落在 **≈42 tok/s**（§8 原先写 34-40，偏保守）。**低于 38 就说明撞了 VRAM 而不是层数**，
   按 §8 次序 2 处理；4 卡满窗并发按 KV ×1.8 重取预算（`Q4_BUDGET=524288` = 2×262144 满窗）。
3. **循环不改贪心输出到"全变"的程度**：两臂 `DETERMINISM-PASS`，且 det3r 六题里第 1 题
   （算术 `27×43=1161`）在**两臂哈希逐位相同**（`678feff2118c3405`），其余五题变——模型行为变了但
   短确定性通路未变。这条不是 bitwise 主张，只是给质量链一个已知锚。
4. `agg_rows_s` 两臂同形（`c8k` 1.58 vs 3.54、`c64k` 0.22 vs 0.29）：深窗并发**在两臂里都塌**，
   与循环无关，坐实它属于 rider 病根（`docs/ac922-rider-lane-plan.md`）而不是循环栈的新增代价。

## 13. flash-next（`qwen4exp`）能不能循环：逐项取证

> 问：`https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next` 现在能直接喂 `--loop` 吗？
> 答：**不能直接喂，但缺口全在件与键，不在引擎。**

### 13.1 引擎侧：已就绪（实测元数据，非推断）

生产 GGUF `Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf` 的头部：

| 键 | 值 | 对适配器的意义 |
|---|---|---|
| `general.architecture` | `qwen4exp` | 运行时就是 `src/model/qwen4.rs`（文件首行自称"`qwen4exp` (Qwen3.8-Flash-Next)"），`loop_aux`(:2664)、`is_looped`(:2668)、`Q4Loop::parse`(:303) **全在此文件** ⇒ arch 钩子零改动 |
| `qwen4exp.block_count` | 48 | 与 35B 的 40 层不同，但 `apply` 的搬尾/槽号是按 `core_end` 派生的，不写死 40 |
| `qwen4exp.full_attention_interval` | **4** | §4 整除律：`16 % 4 == 0`、`32 % 4 == 0` ⇒ `[16,32)` 是合法循环域 |
| `qwen4exp.expert_count` / `hyper_connection.count` | 512 / 4 | hc=4 与侧车契约一致；专家数只影响缓存尺寸 |

`set_remote`（`src/engine/lm.rs:6306`）才是 `assert!(!is_looped)`（`src/model/core/exec/remote.rs:290`）的
唯一触发者，而它只在**两进程跨节点切层**（"rank 1 runs the layers from N"）时调用；本机 4 卡是单进程
布局 ⇒ **跨 NUMA 不构成阻碍**（boot 若出现 `node rank 0:` 行才需要重新判）。

### 13.2 件侧：该仓发的是训练件，不是我们的侧车件

`ckpt_final.json` 实值（直读，2026-12-06）：

```
arch qwen4_exp · core [16,32) · num_passes 4 · max_passes 8 · mode gated_workspace
mixer_rank 128 · entry_rank 128 · lora_rank 16 (alpha 32, routing_and_out, lora_moe_router)
coda_lora_rank 16 · coda_lora_layers 8 · per_pass_conditioning true · deep_supervision true
enable_dflash_bridges true · dflash_tap_layers [5,15,25,35,45]
loop_cd_omega 0.0 · loop_cd_ref prev · loop_cd_thinking true · step 200 · stage flash_stage2_rlvr
```

- 文件只有 `ckpt_final.{json,safetensors}`（281 MB FP32 / 70.2M 参数）+ eval jsonl，**没有
  `loop_adapter_mlx.*`、没有 `sushi/` 或 `mlx/` 目录**。`Bundle::open` 找的是
  `loop_adapter_mlx.json`，且它读的是**平铺**键（`num_passes`/`core_start`/`mixer_layers`/`s_hat_mode`…），
  v3 件是 `loop_config` **嵌套** + `mode/mixer_rank/entry_rank` 另一套名 ⇒ 直接指过去会在 `want(...)` 就失败。
- 生成器在 **`refs/loopedqwen-next/scripts/export_mlx_serve_loop.py`**（206 行）——35B 那份 sushi 件就是它产的：
  预折叠 `FourStreamWorkspaceEntry` 与 4 个 `GroupedCrossPassMixer`、把 LoRA `(lora_a, lora_b)` 折成
  `(a_t, b_eff_t)`、`--sushi-compat` 追加 `tanh` 孪生、`--strip-zero-loras` 丢零对、
  末尾写 `has_dflash_bridges` / `tensor_count`。**跑一次就得到我们的格式**。

### 13.3 我们侧的三项缺口（全在 `src/hf/loopq4.rs`）

1. **非零 LoRA 折叠（真活）**。35B 件里 B 恰为 0（Phase A `lora_frozen`）才被 `strip_zero_loras` 剥干净，
   我们的折叠器因此**从未施加过一份非零 LoRA**。flash-next 件 `lora_rank 16` + `coda_lora_layers 8` +
   `lora_moe_router true` ⇒ 必须把 `base + (alpha/r)·(B@A)` 烘进 trunk（routing / out / 8 个 coda 层）。
   这是改权重，**非 bitwise**，质量链全走。
2. **`dflash_bridges.*` 键**。`check_config` 现明确拒 `has_dflash_bridges != false`，未读键守卫也会拒
   `dflash_bridges.` 前缀。**语义证据**：`mlx_flash/looped_qwen38_flash.py:1014 _contract_tap` 显示桥只在
   "把 4 流 HC 态 `[B,S,10240]` 压成单流 `[B,S,2560]` 喂 DFlash2"**这条草稿通路上**，且
   `ResidualTapBridge` 的 `proj_b` **零初始化**（:149）⇒ 目标模型贪心通路不经过桥。首版按"**识别并忽略**"放行，
   代价只是**不启用 dflash2 草稿**（想启用则是另一张票，须先证 `apply_bridge=False` 的调用面）。
3. `num_passes 4` ⇒ `--loop-depth 2..4`。守卫已通用（`passes > bu.trained` 在 `:304` 拒），无需改。

### 13.4 部署形状：只有 GGUF，缺源 ckpt

`--loop` 的槽位虚拟化发生在**建包期**（`src/hf/qwen4.rs:249` → `loopq4::apply`），运行时只
`Q4Loop::parse` 从模型文件元数据**读回**。而机上 flash-next 只有量化 GGUF（`legion-models/Qwen3.8-Flash-Next-UD-Q4_K_XL-*`、
`-NVFP4-*`、`qwen3.8-flash-next-gsq-rco/download/*-IQ3_XXS-*`），**没有 125B-A6B + 51.2B PLE 的源 checkpoint**。两条路：

- **(i) 取源 ckpt 走 convert**：干净，但要下百 GB 级原始件，convert 的 RAM/时长也要排窗。
- **(ii) 写 GGUF 循环注入器**（推荐先做这个）：对既有 GGUF 按 `N >= core_end` 重排 `blk.N.*`、
  追加折叠件、写 loop 元数据。`apply` 本来就"**只改 name/map 键、字节与 `Arc<Nvfp4Stack>` 共享不变**"，
  这条是其天然延伸；且省掉整包重转。

### 13.5 值不值得做（按本轮实测成本律重算）

上游 scoreboard（H200 FP8，paired greedy，T=1→T=2，仅循环 [16,32)）：
`LCB v6 77.71→85.71（+8.0pp，token −33.5%）`、`GPQA-D 91.41→91.41（token −37.3%）`、
`AIME25 96.67→93.33（−3.34pp，token −32.9%）`。

槽数 `64/48 = 1.333` ⇒ 按 §12 的线性律 tg 系数 **0.75**（4 卡短窗 76 → ≈57）。
但**墙钟 ∝ tokens / tg**：`0.665 / 0.75 ≈ 0.89` ⇒ 若 token 缩减在本机复现，**同任务墙钟 −11% 左右**，
即 flash-next 的 T=2 循环**不是纯亏速度**，这与 35B T=3（1.8×、token 账尚未知）性质不同。

## 14. 循环把同一批专家在 VRAM 里存了多份（T=3 实测坐实，**位安全**的性能把手）

### 14.1 证据（同一台机器、同一二进制，只差 `--loop`）

| boot | 自述行 | `expert cache layers` | `slots` | `gib` | 每层槽 | 驻留率 |
|---|---|---:|---:|---:|---:|---:|
| 4 卡未循环（§8.2 基线） | — | **41** | **10496** | 18.375 | 256 | **100%**（`hit_rate=1.0`） |
| 4 卡 T=3（2026-12-06 10:41 boot） | `40 -> 72 slots` | **72** | **13227** | 21.797 | **≈184** | **≈72%** |

缓存注册在 `src/residency/experts.rs:1735`：

```rust
for il in 0..n_layers {
    let ts = KINDS.iter().map(|k| find(&format!("blk.{il}.{k}.weight"))).collect();
```

**键是 `il`（槽号），不是物理层号。** `loopq4::apply` 的整个设计就是"只改 name/map 键、字节与
`Arc<Nvfp4Stack>` 共享不变"（§2），所以 `blk.12` / `blk.28` / `blk.44` 的 `find()` 拿到的是**同一份张量**；
但循环把 `n_layers` 抬到 72，于是同一批物理专家被注册成 3 个独立的 `Layer`，各自分配自己的槽存储。

- 需求：全驻要 `72 × 256 = 18432` 槽 × 1.72 MiB ≈ **31 GiB**；实际只给到 21.8 GiB ⇒ 每层摊 184 槽。
- 而未循环 `41 × 256 = 10496` × 1.79 MiB = 18.4 GiB **本来就装得下**。
- 也就是说：**循环并没有多需要 1.8× 的专家字节**（权重是共享的），它多要的是**拷贝**。
  稠密段 `weights_mib` 在 2 卡对照里也确实没按 1.4× 涨（CUDA0 2454 / CUDA1 3436，§11）——共享生效了。

### 14.2 后果（原判据已被字节账推翻，改口）

原判"tg 的额外缺口来自驻留率 1.0 → ~0.9" —— **`tools/ac922/decodebytes.py` 直接否掉了它**
（Arm A 4 卡 T=3 boot，116 个解码步取中位）：

```
per token: total 8.65 GB = dense 7.63 + exp_dev 0.94 + exp_host 0.07 + kv 0.002 + kv_host 0.000
host-read share 0.9% of bytes; step_ms 30.6 -> tg 32.7; residency-only tg if host reads
went free: 33.0
```

⇒ **专家 host 读只占解码窗字节的 0.9%，全免也只换 +0.9% tg。** §14.1 的重复拷贝因此**不是 tg 把手**，
它浪费的是**容量**（约 13 GiB VRAM，可转给 device KV / 并发窗），不是速度。归因修正见 §15。

判据（改动后重测，同尺）：`expert cache layers` 仍应报 72（视图不变），但 `slots` 应回到
**≈10496 且每物理层 256**，`gib` 回到 ≈18.4，`hit_rate=1.0`，深窗 `dec_exp_host_gb` 归零。

### 14.3 两种改形（都属**位安全**：搬运布局改变，权重字节与算式不变 ⇒ 贪心输出逐位不变）

- **(a) 轻：按物理层共享槽存储。** `Layer` 以 `Q4Loop::phys(il)`（`src/model/qwen4/loopq4.rs:117`）
  归并成 41 个，**每槽的路由重映射表仍各自保留**（三遍独立路由，表必须逐槽；表是
  `I32[n_slots]`，几 KB 级，不构成压力）。改动面在注册循环 + `Layer` 的引用计数。
- **(b) 更轻但更脆：跨槽锁定同一驻留集。** 让 pass1/pass2 的槽直接复用 pass0 的槽内容与
  `SLOT_COPY_DIRECT` 式整块搬运（省的是驱逐-回填重复付费）。风险：三遍热度不同，
  驱逐决策互相踩，需要 `--expert-split-misses` 那套分层记账配合，不确定性好。

先做 (a)。**注意**：(a) 之后 KV ×1.8 才是真墙（`device_tokens` 已从 260544 降到 258368），
专家这头的 13 GiB 一旦释放，正好可以拿去补 KV——这与"容量换并发"的红线不冲突（不动数值路径）。

### 14.4 先跑的判别实验（零代码、位安全，臂 A2）

不必等 (a) 的改造：`--expert-cache-gib` 直接抬高缓存预算，从 **KV 的 device 段**手里换。
本机 T=3 boot 的每卡账：`total 15360 = weights 2454-3436 + kv_vram 3596 + expert_cache 5424 + compute 30 + other 3249-3366`。

- 全驻 72 层需要 `18432 × 1.72 MiB ≈ 31 GiB` = 每卡 **7.8 GiB**（比现状多 2.4 GiB）。
- 从 `--kv-cache-tokens` 扣：device KV 每卡 3596 MiB / 258368 token ⇒ 2.4 GiB ≈ **172K device token/卡**。
- 代价直接落在满窗：**device 段缩到 ~87K/卡，2×262144 满窗要靠 host tier 承接更深**（`host_gib` 已 31.6）。

⇒ 臂 A2 = `Q4_EXTRA="--expert-cache-gib 32768 --kv-cache-tokens 350000"`（按 boot 实测再定），
判据两读：**短窗 tg 是否上抬**（若上抬，说明 0.90 的驻留率确实在收税，(a) 值得做），
以及 **2×满窗是否仍成立**（若不成立，(a) 就从"可选"变成"必须"——因为 A2 用配置买到的东西，
(a) 用去重免费买）。这一步同时就是"容量换并发 vs 容量换命中"的定点裁决。

**臂 A2 实测结果（2026-12-06 13:08-13:21，见 §16.5）——判据已落，结论如下。**


## 15. 4 卡 T=3 验证链（2026-12-06 10:39-11:39，生产让道，链已交还）

同机、同二进制（`bin-q4loop.new` sha `3cd6eea7`）、同预算（`--resident-window-budget 524288`）、
同 `--prefill-slots 2`，两臂只差 `--loop`；`--spec` 两臂同被 `LEGION_STRIP` 剥掉。
产物归档 `/data/work/logs/q4four-A-20261206/`（ladder/det/boot/引擎日志 ×2 臂）。

### 15.1 配对结果

| 工况 | A（T=3 looped）tg | B（对照 40 槽）tg | 比值 | 槽数律 0.556 |
|---|---:|---:|---:|---|
| 单流 2K | 30.4 | 60.9 | 0.499 | −10% |
| C4 8K | 29.8 | 59.9 | 0.497 | −11% |
| C4 20K | 29.5 | 59.2 | 0.498 | −10% |
| C4 33K | 28.3 | 58.7 | 0.482 | −13% |
| C4 64K | 27.3 | 56.1 | 0.487 | −12% |
| **满窗 262144×2** | **17.42 / 16.99**（聚合 34.4，span 31.0 s） | **30.75 / 31.48**（聚合 62.2，§9 boot `f5/q4meas.fw`） | **0.553** | **≈命中** |

- 两臂 `DETERMINISM-PASS`（`det3r` 口径），A 臂答对 `27×43=1161`；A 满窗 `FULLWINDOW-PASS 2/2`
  edge-exact（`prompt+gen=262144` 两行全守），`vetoes=0`、warn 0，结束态 `hit_rate=0.9955-0.9972`。
- pp 同框：短窗带 A 247.9-330.5 vs B 504.4-582.8 tok/s（比值 0.49-0.57，同一条形状律）。
- **满窗带没有额外塌陷**：对照在满窗自己已经从 62 掉到 31（host-wait），循环臂落在同一慢带里，
  相对比值回到纯槽数律。**深窗不是循环栈的软肋，短窗带才有那 10-13%。**

### 15.2 那 12% 的字节账定位（`decodebytes.py`，两臂短窗 ladder 段各 18 个解码步）

| | B（对照） | A（looped） | 比值 |
|---|---:|---:|---:|
| 每 token 总字节 | 5.28 GB | 8.75 GB | 1.66 |
| 其中 dense | 4.68 | 7.67 | 1.64 |
| 其中 exp_dev | 0.57 | 0.92 | 1.61 |
| 其中 exp_host | 0.00 | 0.11 | host 份额仅 **1.2%** |
| step_ms 中位 | 16.0 | 32.8 | **2.05** |
| tg | 62.3 | 30.4 | 0.488 |

**时间比 2.05 > 字节比 1.66 ⇒ 每 GB 成本 +24%**（3.03 → 3.75 ms/GB）。三段证据合起来钉死：

1. **不是带宽**：聚合读速 ~267 GB/s 对 4×900 GB/s HBM ≈ **8% 利用率**；`decode_link_gb_s` 3.4，
   C2C 远未顶。墙钟花在步内串行段，不在搬运。
2. **不是专家 host 读**：全免也只换 +0.9-1.3% tg（§14.2 的改口在 4 卡复现）。
3. **是每槽的串行开销**：dense 段字节 ×1.64 但时间 ×2.05——循环把"同一份权重的第三遍"变成了
   **独立的 launch 序列 + 独立的 KV 读写点 + 独立的路由/heat 记账**，每槽的固定成本（launch、
   gather 索引、mixer 的 4 个 cross-feed）不随字节摊薄。这正是 Strata 姊妹线"微基准红利不存活到
   serve"的同款形状：成本单位是**窗**，不是字节。

### 15.3 把手排序（按本账修正）

- **多行解码窗**（rider 病根，`docs/ac922-rider-lane-plan.md`）：循环把每 token 的固定成本抬高，
  ⇒ 行共享同一窗的红利比未循环栈**更大**（B 臂满窗 C2 只有 31，A 臂若轮转窗起得来，聚合应按行乘）。
  循环栈上的复现挂账（§10 已有条目，判据改为 others≥1 档 tg 分布）。
- **(a) 专家槽去重（§14.3）**：释放 ~13 GiB → device KV / 并发；tg 只 +1%，动机是容量。
- **臂 A2**（`--expert-cache-gib` 抬高，§14.4）：判别"驻留税"剩余部分，配置级、15 分钟一臂。
- **每槽 launch 合并**（循环特有）：pass0/1/2 的 [12,28) 段是同一组图执行三遍，图缓存按
  `phys(il)` 命中即可免重排 launch——若引擎已按槽缓存（`src/model/qwen4/loopq4.rs:108` 的
  slot→phys 映射就是给它准备的），这条是 0 改动，只是确认项。

### 15.4 定档口径

- 4 卡生产（flash-next UD + MTP）不受影响：本次链用毕即 `wprod.sh restore`，
  health 401（鉴权正常）、`/v1/models` 200、boot 已归档（`lane-archive`，logsha 6070b2e6）。
- 循环臂**当前不进生产**：质量链（quant_quality/divprobe/NIAH/HumanEval/acc 哨兵）未跑——
  模型行为变了（非 bitwise），这是硬前置。性能侧结论已可背书：**T=3 在 4 卡上几何、容量、
  确定性、满窗全绿，速度按 1/1.8 形状律，无 VRAM 悬崖、无深窗塌陷**。
  （**本节成文时质量链尚未跑；12:01 起已补完，终态见 §16/§16.1/§16.6 与 §18。
  结论未变但理由换了**：不是"没验"，而是"验完是天花板打平、测不出增益，而代价 tg ×0.55"。）
  性能侧结论已可背书：**T=3 在 4 卡上几何、容量、确定性、满窗全绿，速度按 1/1.8 形状律，
  无 VRAM 悬崖、无深窗塌陷**。

## 16. 质量链窗口（2026-12-06 11:47 起，4 卡让道，`/data/work/logs/q4qual/`）

红线是"不许用质量换速度"，所以 `--loop` 当作**新模型**过门：代码路径的位中性由臂 P 背书，
行为变化由**同二进制同 argv、只差 `--loop`** 的配对臂 B 度量，而不是拿 flash-next 的旧锚比。

| 臂 | 二进制 | argv | 目的 | 状态 |
|---|---|---|---|---|
| **P** | `bin-q4.new`（无循环代码，04:29） | 10,20,30 / 无 loop | **逐位重锚** | **PASS**（哈希与 B 全等，见 §8.1） |
| **A** | `bin-q4loop.new` | 28,44,60 + `--loop T=3` | det×3 ✅ / acc 6/6 ✅ / needle ✅ / NIAH 131K×3 深度 ✅ / HE 64 ✅ | **完成** |
| **B** | `bin-q4loop.new` | 10,20,30 / 无 loop | 同套件的**配对对照**（A−B 才是循环的质量账） | **完成** |
| **A2** | `bin-q4loop.new` | 同 A + 专家缓存抬到全驻 | §14.4 判别臂：72 槽驻留税是否还在收 tg；顺带证缓存容量位中性 | **BOOT-FAIL 后重排**（见 16.3） |
| **A6** | `bin-q4loop.new` | 同 A | 有分辨力的质量夹具：`humaneval_plus 48` + `lcb 8`（chain6） | **完成**（见 §16.6） |
| **B6** | `bin-q4loop.new` | 同 A 去 `--loop` | A6 的配对对照 | **完成**（见 §16.6） |
| **A7/B7** | `bin-q4loop.new` | 同上 | 分辨率：`gsm8k 60` + `lcb 40` 双臂同题配对（chain7） | **完成**：LCB 19:19、GSM8K 58:60 ⇒ §18.4 判「测不出增益」 |

夹具说明（都是本轮为可复现加的，纯客户端，不动引擎）：
`/data/work/logs/q4qual/niahp.py` 取 `LB_URL/LB_MODEL/LB_API_KEY`，沿用 `/root/niah.py` 的定种子针（20261113），
并**记录实际 `prompt_tokens`**（§17：这两个夹具在移植到本栈时都失真了）。
HumanEval 走 `/root/ac922-eval/eval_runner.py`（`ask()` 已回退 `reasoning_content`，思考模型不会全零）。

## 17. 两个继承夹具在本栈失真（先修夹具，再谈质量结论）

链跑到 12:20 时 NIAH 首探未命中，解剖后**两条都是夹具缺陷，不是模型缺陷**：

1. **窗深换算错**。`/root/niah.py` 用 `tgt/9.55` 把"目标 token 数"换成填充单元数，是在 flash-next
   分词器上标的。本栈实测：13,717 单元的填充 → 引擎回包 `prompt_tokens=192066`
   ⇒ **14.0 token/单元**（该填充句 69 字符）。所以"131000"那一档实际打到了 **192K**，
   比名义深 47%，且随分叉文本变化——**它测的根本不是它命名的那个窗**。
2. **答题预算太小**。旧探针 `max_new=24`。本栈是思考模型（答复落 `reasoning_content`，
   见 §9 的 det3r 教训），24 token 只够写出前言，
   实测回包正是 `"The user asks for the access code stated..."` 被截断 ⇒ **那次 miss 不可结论**。

修法（`/data/work/logs/q4qual/niahp.py`）：`NIAH_TOK_PER_UNIT=14.0` 具名常量、`max_new=256`、
每行回包都带 `ptok` 与 `offtarget`（偏离目标窗 >15% 的行**不计入分数**）。
同理更正本档 §16 的口径：`qualLegion.py needle` 用的是同一句填充、`units=5001`
⇒ 实际约 **70K** token（不是 168K；其 span 471.8 s 与 ~148 tok/s 的深窗冷 prefill 自洽）。
`q4loop.sh` 的 smoke 是另一句填充（86 字符/行），实测 30.0 token/行，5600 行 = 168,038 token，
**两个夹具的换算常数不可互抄**——这条写死在此，免得下次又拿 A 的常数去解释 B 的窗。

⇒ **纪律**：任何"窗深"数字，只有与引擎回包的 `prompt_tokens` 同源才算数；
字符/token 常数属于分词器与文本形状的函数，跨栈、跨填充模板都要重标。

### 16.1 落地的数（12:01-13:05，`/data/work/logs/q4qual/`）

| 门 | A（T=3 循环） | B（对照） | 读法 |
|---|---|---|---|
| `det3r` ×3 | PASS，两次 boot 哈希逐位相同 | PASS，且与 **P（旧二进制）全等** | 循环关闭位中性；开启 boot 间稳定 |
| `qualLegion` acc 哨兵 | **6/6** | **6/6** | 短答正确性无退化 |
| needle（~70K，见 §17） | `needle_ok: true`，span 471.8 s | （未跑，被 NIAH 覆盖） | 单针可找回 |
| **NIAH 131K × {0.25,0.5,0.75}** | **3/3 PASS** | **3/3 PASS** | `ptok=131025-131026`，0 行脱靶 ⇒ 深窗检索两臂等价 |
| **HumanEval 64** | **64/64 = 100.00%** | **64/64 = 100.00%** | **天花板效应，无鉴别力**（A `tok_s 26.4` / B `52.9` ⇒ 比值 **0.499**，与 §15.1 短窗 tg 比值互相印证） |

**所以另开判别臂（chain4，13:06 起）**：`humaneval_plus 64`（同题、隐藏测试 ×8）+ `lcb 12`（上游最大增益项 48.33→66.67）。
没有这一步，只有"无退化"，答不了"循环买回了什么"——而它的代价是 tg 62→30。

### 16.2 一次夹具假阴性（记档，别再拿它当质量结论）

链第一次跑（`chain.log.bak1/2`）时 A 臂 NIAH 首探 `hit:false`，`ans` 停在
`"The user asks for the access code stated"`。原因不是模型：**探针给 24 token 预算**，
思考模型连前言都没写完（§17）。修成 256 token + 换算常数具名后，A/B **同码同 `ptok` 双双 3/3**。

### 16.3 A2 的旗标语义（写死，免得再撞）

`--expert-cache-gib` 是**每卡**上限，不是总量；而且它和 `--kv-cache-tokens` 抢同一块空闲。
失败自述：`needs 33554432 MiB for the cache and 1321 MiB for the step compute buffers,
and 3882 MiB are free next to the weights, the KV cache and the states. The size is per GPU:
at most 2.50 here`。⇒ 抬全驻（72 槽 ≈ 每卡 7.9 GiB）**必须同时缩 device KV**，
`chain5` 已改成自适应：读引擎给的每卡上限退让重试，并只在**不受 KV 容量影响的短档**（s2k/c8k/c20k）
读 tg，`c33k/c64k` 在该档被 KV 缩容污染，不作判据。

### 16.4 生产扰动（如实记）

chain3 于 13:05 恢复生产（health 200，归档 `logsha12=ae8a32719c26`），
排队的判别链 chain4 在 13:05:30 又按 `wprod.sh bench` 停了一次（该次 boot 记录 `req5m=65`
——**你的流量当时正在进**）。交还时间随 chain4+chain5 顺延，见回报。

## 16.5 臂 A2：驻留税的定量下界（并顺带证明缓存容量是位中性的）

`--expert-cache-gib` 是**每卡**语义，且与 device KV 抢同一块空闲。本形状下引擎给的每卡上限是
**3-4 GiB**（比定档默认 5.45 GiB/卡还小），所以这一臂**买不到全驻**，只能反向做：把专家缓存
从定档的 21.8 GiB / 13227 槽压到 **11.6 GiB / 7023 槽**（`hit_rate 0.667→0.823`，定档是 0.835→0.90+）。

| 档 | 定档 A（13227 槽）tg | A2（7023 槽）tg | Δ |
|---|---:|---:|---:|
| s2k_x1 | 30.4 | 28.2 | −7.2% |
| c8k | 29.8 | 27.3 | −8.4% |
| c20k | 29.5 | 26.8 | −9.2% |
| c33k | 28.3 | 25.7 | −9.2% |
| c64k | 27.3 | 24.6 | −9.9% |

**三条结论**

1. **驻留税存在但很小**：缓存 −47%（槽 −47%）只换来 tg −7~10%，且随窗深略增（深窗更依赖命中）。
   线性外推：从定档 0.90 抬到全驻 1.0 只能买 **≈+3~6%** tg——与 §14.2 字节账的
   "全免 host 读只值 +0.9%" 同一量级，两条独立证据互相咬合。
2. ⇒ **§14.3(a) 的槽去重不是 tg 把手，是容量把手**：它省下的 ~13 GiB 应当转给 device KV / 并发窗，
   而不是指望解码变快。这条现在有定量下界，不再是推断。
3. **12% 短窗缺口的分配收窄**：对照臂 B 的驻留是 1.0、定档 A 是 0.90，
   由 (1) 的斜率这段最多解释 ~3 个百分点 ⇒ **余下 ~9% 落在每槽串行开销**（§15.2 的
   "每 GB 成本 +24%"），把手是多行窗与图/launch，而不是搬运或容量。

**附带的门禁收益（比速度更值钱）**：A2 的 `det3r` 六题哈希与定档 A **逐位相同**
（`7d02f5cc912aa84b c046a597302360c6 6cd07c6aa3b56492 ca9d67ad1f1cfff9 af1fbe2863200bab`），
而两臂的驻留率差了 23 个百分点 ⇒ **NVFP4 专家缓存的容量/驱逐路径是位中性的**（host 读与
device 读反量化逐位等价）。这意味着以后所有"只动缓存预算"的票（含 §14.3(a) 的槽去重、
`--trim-stage-weights` 那一族的搬运侧）**不必再走全链精度门**，只需 det + acc 哨兵。

## 18. 分辨率套件：循环臂的质量账怎么才算测得出来（2026-12-06 12:22 起，`/data/work/logs/q4qual/`）

### 18.1 为什么必须换夹具

红线是"不许用质量换速度"，所以 `--loop` 的价值必须**被测出来**，而不是"没测到退化"。
本轮跑完后各面板的鉴别力如下（A/B 均为同 boot、同 argv、只差 `--loop`）：

| 面板 | A（T=3） | B（对照） | 鉴别力 |
|---|---|---|---|
| `det3r` ×3 | PASS（两次 boot 哈希一致） | PASS，且与旧二进制 P 逐位相同 | 只判"稳定性"，不判"好坏" |
| acc 哨兵 6 | 6/6 | 6/6 | **无**（天花板） |
| NIAH 131K ×3 深度 | 3/3 | 3/3 | **无**（天花板） |
| HumanEval 64 | 64/64，26.4 tok/s | 64/64，52.9 tok/s | **无**（天花板）；只给出 tg 比 **0.499** |
| **HumanEval+ 48** | **48/48**，26.6 tok/s | **48/48**，53.5 tok/s | **无**——隐藏测试 ×8 也全过 |
| **LCB 8** | **3/8**，27.4 tok/s，mean 18.41 s | **3/8**，53.3 tok/s，mean 9.79 s | **有**（37.5% 远非天花板） |

**LCB 两臂不但同分，而且通过题集逐题相同**（`/data/work/logs/q4qual/A6.lcb.jsonl` 与
`B6.lcb.jsonl` 的 `hit=true` 键集合相等，`A only`/`B only` 皆空）⇒ 在 8 题档上循环
**既没救回任何一题，也没弄坏任何一题**，而 `mean_s` 比值 1.88 与 §15 的 1/1.8 槽数律吻合。

### 18.2 判据（先写死，再取数）

chain4 的 `lcb 12` 当时给过 4/12 vs 2/12，但 n=12 的单题方差就是 8.3pp，**不足以背书 +18pp**。
所以最终裁决臂 = **LCB 40 + GSM8K 60**（chain7，双臂同题序）：

- 两臂差 **≤ 1/40** ⇒ 判定"**增益在本栈测不出**"，配合 tg ×0.553 的确定代价 ⇒ **T=3 不定档生产**；
- A 高 **≥ 4/40（+10pp）** ⇒ 增益成立，进"速度换质量"换算表，由用户裁决是否值 0.55× 的解码速度；
- 中间带 ⇒ 记为不可判，维持"不定档"，并停止在这条路上继续花卡时。

### 18.3 chain7 实测（13:39-14:19，4 卡让道，`/data/work/logs/q4qual/`，双臂同 boot 同题序）

配对逐题读法用 `tools/ac922/paircmp.py`（按 `key` 对齐、只报翻转、并报 headroom）：

| 面板 | A（T=3） | B（对照） | 翻转 | tok/s 比 |
|---|---|---|---|---|
| **LCB 40** | **19/40 = 47.5%**，29.4 tok/s，mean 24.95 s | **19/40 = 47.5%**，56.2 tok/s，mean 11.99 s | **A-only 1（`v5:abc377_c`）/ B-only 1（`v5:abc376_f`）** | **0.523** |
| **GSM8K 60** | **58/60 = 96.7%**，28.2 tok/s | **60/60 = 100%**，55.9 tok/s | **B-only 2**（`gsm8k:12` 真错 12 vs 13；`gsm8k:36` 是**夹具抽取失败**，见 18.5） | 0.504 |

**截断对照**：A 臂 LCB 有 4 题打到 2000 token 上限且全为失败题；**剔除任一侧截断题后 n=36，仍是 19 对 19、同一对翻转** ⇒ 截断不是这次读数的来源。

**统计口径（McNemar 精确二侧）**：LCB 不一致对 b=1/c=1 ⇒ **p=1.00**；GSM8K 剔除夹具失败后 b=0/c=1 ⇒ p=1.00（含夹具失败 b=0/c=2 ⇒ p=0.50）。**两档都不可判为差异**。

### 18.4 裁决

按 18.2 的先写判据：**LCB 40 差 0/40，落在"≤1/40 ⇒ 增益在本栈测不出"这一格**，
而代价是确定可测的 **tg ×0.52（短窗）/ ×0.553（满窗）**，且 GSM8K 侧还净倒 1 题。

⇒ **`--loop T=3` 不定档生产**（这条现在同时有性能账 §15 与质量账 §18）。
上游宣称的 LCB v6 +18pp / AIME +6.67 在本栈**未复现**；如实记：本栈是 Qwen4-35B-A3B-NVFP4 +
`sushi/default_t3`（T 上限 3），与上游评测的模型与采样设置（temp 0.7/top_p 0.9）不同口径，
贪心档本就测不到温度依赖的多样性红利。

**这条线如果继续，只剩两个理由**（都不在本轮）：把 `--spec mtp` 在循环栈上打通（§5 的拒绝项，
能补回 tg 的一半以上），或做 §13 的 flash-next 循环注入件。

### 18.5 夹具第三缺陷（§17 追加，影响一切用 GSM8K 当门的路径）

`eval_runner.py` 的 `pred_int → last_int` 抓不到 **"$75.00"** 这种"货币符号 + 小数"的答案
（`gold=75`、`pred=None`），而模型正文里算式完全正确。B 臂同题写 `75` 被判对。
⇒ **本题的丢失是抽取器缺陷，不是模型缺陷**；GSM8K 若要当质量门，先给 `last_int` 加
"去掉 `$`/千分位/尾随 `.00`"的归一化（本轮**不改**夹具：改了会与已跑出的 A7/B7 读数不可比）。

### 18.6 本轮生产状态

chain6/chain7 用毕已 `eval/wprod.sh restore`：14:19:33 `PROD-HEALTH 200`，boot 已归档
（`logsha12=e7defbf0d301`，`git=66c6295`），`/v1/models` 回 `qwen3.8-flash-next-test` + `capabilities=["vision"]`，
`since boot revive=3 retry=0 refused=0 http400=0`，4 卡 VRAM 13.8-14.6 GiB。
面板 `spec` 自检（`:8077/api/live`）：`model="qwen3.8-flash-next-test · Qwen3.8-Flash-Next-UD-Q4_K_XL"`、
`ctx=262144`、`cuda=0,1,3,4`、`name=bin-hgate`。**停机窗口 13:39-14:19（40 分钟）**。

## 20. flash-next 的 `alesha_v3` flavour：件、代数、旁路与可行性（2026-12-06 取证 + 当日实现）

### 20.1 件盘点（全部在 `/data/models/LLM/Looped-Qwen3.8-Flash-Next/`）

| 件 | 大小 | 来源 | 说明 |
|---|---|---|---|
| `ckpt_final.{json,safetensors}` | 280,990,760 | sliderforthewin merged v3.1 | 合并件 |
| `mlx/default_t2/loop_adapter_mlx.*` | 131,773,408 / 515 张量 / 65.3M 元素 | 生成件 | **与 `merged_v31_t2` 同 sha**（b5840135…），即 merged 源的 T=2 |
| `mlx/default_t3/…` | 157,094,784 | 同上 | T=3 形（拓扑不可行，见 20.5） |
| alesha 原件 `ckpt_final.safetensors` | 268 MB（70.2M 参数 FP32） | alesha-pro repo | Mac 侧下载后跑导出器生成 **alesha 源 T=2 件** |

NVFP4 pack 侧：`qwen-nvfp4-gptq-dense.gguf` `context_length=262144`、`block_count=48`、
`ple.layers=[1]`（在核 [16,32) 之外 ✓）。alesha manifest 关键字段：
`format=mlx_serve_looped_qwen4_exp_v1`、`source_schema=alesha_v3`、`s_hat_mode=mul_ref_rms`、
`delta_rms_match=false`、`core 16..32`、mixer=核内每层、`num_passes=2`、`max_trained_passes=9`、
`coda_lora_layers=8`（层 32..39）、rank 全 16（entry/mixer 低秩 128 走缺省，与件内形状一致）。

### 20.2 v1 与 v3 是两套代数（`loop_math.py` 实证，`hf::loopq4::Bundle::open` 双 flavours）

| 项 | v1（35B，已实测） | v3（flash-next） |
|---|---|---|
| `s_hat` | `rms_match(ns, af)` | **`ns * sqrt(mean(af^2)+eps)`** |
| `delta` | `rms_match(delta, af)` | **原始 lowrank 积** |
| 门 | `tanh(gm)` / `tanh(gamma)` / `1+tanh(dk-1)` | **原始 gm/gamma；dk 已存成 `1+dk`** |
| mixer 层 | [15,19,23,27] | **16..31 每层** |
| LoRA | 全零（strip） | **非零 rank16**；pass0 核关、**coda 恒开** |
| dflash 桥 | 无 | **9 张非零**，目标路径不读（vLLM 同样跳过）⇒ 装载点名后忽略 |

### 20.3 LoRA 走图侧旁路，不并权重（定案与算术理由）

- pack 的目标张量是 **Q8_0/BF16**（如 `attn_qkv [2560,10240] Q8_0`）。把 `B@A` 折进权重 =
  重量化质量债 + 复制槽 VRAM 翻倍（专家缓存的立足之地）。
- 旁路：`blk.{slot}.{proj}.weight.lora_a/.lora_b` 兄弟张量（F32，+45 MB 件、稠密段 +1.2% FLOPs），
  收口在 `Model::mm`：有兄弟则 `add(mm_base, mul_mat(b, mul_mat(a, x)))`。
- **融合路径一律在无 LoRA 时才走**：`lmm_add`（退回 lmm+add）、`lmm_gated`/`lmm_q`/
  `dense_weights`/`lmm_joined_run`/`fp8_dense`/`q40`（返回 None 或跳过，调用方落回 `lmm`）、
  router 的 `router` 旗（LoRA 存在时走 ggml 链，其 logits 经 `lmm_q→mm`）。
- 无 `--loop` 时兄弟张量不存在 ⇒ 两次哈希查找后全路径原样 ⇒ **bitwise 不劣化**；pass0 核不挂
  适配器 ⇒ 未循环步逐位不变（§12 的口径继续成立）。

### 20.4 名称映射（site→引擎张量，已逐个用形状核对）

`in_proj_qkv→attn_qkv`、`in_proj_z→attn_gate`、`in_proj_a→ssm_alpha`、`in_proj_b→ssm_beta`、
`out_proj→ssm_out`、`self_attn.{q,k,v,o}_proj→attn_{q,k,v,output}`、
`mlp.shared_expert.{gate,up,down}_proj→ffn_{gate,up,down}_shexp`、`mlp.gate.lora_proj→ffn_gate_inp`。
`a_t=[in,rank]`、`b_eff_t=[rank,out]`，`alpha/rank` 与每遍门已由导出器折进 `b_eff_t`。
装载末 `check_loras` 对每个兄弟对核 shape（rank 对齐、目标存在、乘积形状），映射错=boot 拒绝。

### 20.5 拓扑：只有 T=2 可行；且 loop 臂必须关 MTP

- T=2 ⇒ 64 槽；4 卡 `16/卡` 时 pass1 槽 [32,48) 整段落在 stage2 ⇒ `passes_whole` ✓。
  T=3 ⇒ 80 槽（4×20 或 6 卡均违反 stage 边界整遍）⇒ **T=2 是唯一档**。
- `src/model/qwen4.rs:1508` 硬拒 `a looped core in a speculative verify step`；生产 `--spec mtp`
  ⇒ loop 臂 `--spec none`，tg 再掉一截（解禁与否后议）。

### 20.6 价值（alesha-pro 官方 scoreboard：H200 vLLM FP8、paired greedy、64k、thinking）

| 套件 | pass | Δ | token | wall |
|---|---|---|---|---|
| LCB v6 | 77.71 → **85.71** | **+8.0pp**（18胜4负，p≈0.004） | −33.5% | −5.1% |
| GPQA-D | — | 分持平 | −37.3% | — |
| HE+direct | — | **−4.27pp** | — | **+61%** |

⇒ 定位是 **thinking 长会话的"质量+省 token"件，不是提速件**；tg 折算 ≈0.55×（短）/0.70×（长），
比 §12 线性律的 0.75 更差。旧账更正：§13.5 引用的 +8pp **属实**（alesha T2 thinking），非 T3。
`sliderforthewin merged_v31_t2` 在 direct@4096 下 LCB −1.92pp / HE+ −1.22pp(p=0.69)、token −56%。

### 20.7 双重 tanh 修正（35B 旧件，结论不变）

`folded()` 对 `sushi_compat` 预折件会二次 tanh——本轮按 `pre_folded` 位修正。门量级 ±0.04 ⇒
误差 ~0.03%，**§15/§18 的 35B T=3 判负结论不受影响**。

### 20.8 测试与验收面

- 夹具：`tools/ac922/q4loop_synth.py --flavour alesha_v3 -o tests/data/q4loop/synth3`
  （mul_ref_rms 代数、8 mixer、非零 LoRA+桥键、coda 2 层、LoRA 方向探针 `lora_x/lora_y`）。
- Rust：`folded_matches_the_sidecar`/`folded_matches_the_alesha_bundle`（loader 合同）与
  `entry_and_mixers_match_the_reference_chain`/`alesha_chain_and_loras_match_the_reference`
  （图合同 + LoRA 旁路方向）。
- 实机：dev 2 卡冒烟（`--loop … --loop-depth 2 --spec none`，期望自述行含
  `looped core: layers 48 -> 64 slots (2 x [16,32) passes 2), …, N adapters, s_hat mul_ref_rms,
  delta raw`）→ 4 卡三臂配对（NVFP4+loop / NVFP4 无 loop / UD+MTP+ws45）+ LCB40/GSM8K60
  配对（`paircmp.py`，token 与 pass 都记）+ 质量全链（quant_quality/divprobe/NIAH/det3r×3）。

### 20.9 源件对账：alesha `ckpt_final` ≡ 现用 `default_t2`（结案，无需第二臂）

`refs/loopedqwen-next/scripts/export_mlx_serve_loop.py --ckpt <alesha ckpt_final.safetensors>
--num-passes 2`（不加 `--sushi-compat`/`--strip-zero-loras`）在本机 torch 2.12 生成，与服务器上
由 `sliderforthewin merged_v31_t2` 导出的 `mlx/default_t2` 逐键比对：

| 键组 | n | 逐字节相同 | 最大差 |
|---|---|---|---|
| `mixer.*`（norm/mix_a_t/mix_b_t） | 48 | 48 | 0 |
| `workspace_entry.*`（norm/entry_a_t/entry_b_t） | 4 | 4 | 0 |
| `dflash_bridges.*` | 9 | 9 | 0 |
| `coda.layers.*.{a_t,b_eff_t}` | 140 | 0 | 9.8e-4 |
| `pass.1.*`（LoRA+gamma/dkappa） | 314 | 34 | 9.8e-4 |

- 两侧 sidecar 同为 515 张量、`s_hat_mode=mul_ref_rms`、`delta_rms_match=false`、
  `max_trained_passes=9`、`coda_lora_layers=8`；唯一非数值差是 `loop_cd_ref`（alesha `prev`
  vs merged `first`），而 `loop_cd_omega=0.0` 使该项不进入任何乘加 ⇒ 结构等价。
- LoRA 437 对的全局相对 Frobenius 差 **5.2e-3**，量级 = bf16 舍入地板（2⁻⁸≈3.9e-3，两路各自
  舍入合成 ~√2 倍）；最差单张量 7.7e-2 出现在近零范数的 `pass.1.layers.23.self_attn.o_proj`，
  是分母消去造成的相对放大，绝对差仍 4.9e-4。⇒ 同一权重、不同融合舍入路径，**不是第二个 checkpoint**。
- 结论：**alesha-pro 记分板（§20.6）直接适用于我们的档**，无需并行双臂。导出件已留证于
  `/data/models/LLM/Looped-Qwen3.8-Flash-Next/alesha/mlx/default_t2/`（sha `6e71031c…`，
  现用档 `b5840135…`）。

## 21. 预写判据（4 卡三臂，取数前钉死）

**度量学前提**：loop 用"更深计算换更少输出 token"，`tg (tok/s)` 对它系统性不利——同题它只吐
约 2/3 的 token。因此**主口径 = 任务墙钟**（提交→终答的秒数），`tg`/`聚合 tg` 降级为诊断量。
两个口径都必须记，缺一判负无效。

| 层 | 判据 | 阈值 | 不满足则 |
|---|---|---|---|
| L0 可行性 | 自述行 `looped core: layers 48 -> 64 slots (2 x [16,32) passes 2)`；GEOMETRY-PASS；`check_loras` = 210；needle 命中 | 四项全过 | 判负，回炉 loader |
| L1 自洽 | `det3r.py`×3 同 prompt 同输出（loop 态，非 bitwise 宣称） | 3/3 一致 | 判负 |
| L2 质量 | quant_quality + divprobe + NIAH 多深度 + acc 漂移哨兵（模型变更加全链） | 各项 ≤ 现生产档劣化界 | 挂账不上线 |
| L3 收益 | LCB40 `paircmp.py`：Δpass、输出 token、任务墙钟三列同框 | **Δpass ≥ +3pp 且 token ≤ −20% 且墙钟 ≤ 现生产 ×1.15** | 不上线（质量件而非性能件） |
| L4 并发 | 满窗 C2 聚合 tg（NVFP4+loop vs NVFP4 无 loop） | ≥ ×0.60 | 仅按"精选路由"挂账 |

- 三臂同框：`NVFP4+loop(T=2, --spec none)` / `NVFP4 无 loop(--spec none，控 MTP 变量)` /
  `UD+MTP+ws45（现生产）`。第二臂存在的意义：把"loop 的代价"与"NVFP4 的代价"分离，
  否则 L3/L4 的差值无法归因。
- 干扰纪律：4 卡臂须先确认 5 分钟无生产请求、取得让道、**kill 生产进程**（非防火墙），
  测试实例绑 `127.0.0.1` 且端口 ≠ 8090；每轮 boot 跑 `eval/boot-archive.py 4` 归档。
- 判负后手（不排队）：`--loop-depth 2` 的 rider 交互、把 loop 只用于 thinking 路由（按请求开关），
  以及 §20.5 的 MTP×loop 互斥解禁（须先解 `src/model/qwen4.rs:1508` 的槽位冲突）。

## 22. NVFP4 pack 是 GGUF：折叠改在打开期做（2026-12-06 落地）

**为什么必须做**：`--loop` 原先只在 safetensors 构建路径上折叠（`src/hf/qwen4.rs` 末尾的
`loopq4::apply`），CLI 文档写死了"A GGUF model cannot take it"。35B 线能做实验是因为机器上有
它的 HF NVFP4 件（`Qwen4-35B-A3B-NVFP4/model-000*`），而 **flash-next 只有 GGUF 分片**
（`legion-models/Qwen3.8-Flash-Next-NVFP4-*.gguf`，102 GB）——照原路走，loop 上不了主力模型。
重转一份 looped GGUF 也不成立：GGUF 的张量索引在数据段之前，加张量要把偏移整体后移，等于重写
102 GB。

**做法**：把同一套折叠搬到**打开之后**（`src/hf/loopq4.rs::gguf`，钩在
`src/engine/lm.rs` 的 `GgufFile::open_with` 之后、`Hparams::from_gguf` 之前）。三件事：

| 项 | 内容 | 代价 |
|---|---|---|
| 槽位号 | `blk.{32..48)` 的每个条目 = `blk.{16..32)` 同名条目的 **别名**（同 `file_index/offset/size`）；coda `[48,64)` 由物理 `[32,48)` 改名而来 | **pack 字节零重写**，只多几百条索引 |
| sidecar | `folded()` 的产物原样进 `Recipe::Computed`（F32） | 与 checkpoint 路**同一个 `folded()`**，不会两套代数 |
| 元数据 | `block_count` 48→64、`attention.compress_ratios`、`attention.recurrent_layers`、`qwen4exp.loop.*` | 数组必须重编号：48 长的 ratios 配 64 槽会让图越界索引 |

共用件是刻意的：`validate()`（几何校验）/`write_meta()`（元数据）/`report()`（自述行）由
`apply` 与 `gguf` 同调，两条路的判负条件与 `looped core: ...` 日志**不可能漂移**。
判别用 `GgufFile::checkpoint()`：HF 件在构建期已折叠过 ⇒ 只走一条路，不会折两次。

**必须记账的代价（不是免费午餐）**：`replicate_layer` 的语义是"每个槽位得到自己的一份权重副本"
（`src/hf/mod.rs:343` 原话），因为引擎的 `Layout` 假定一个槽的权重/KV/state 同处一张卡。所以
extra pass 会**再付一遍核内层的权重字节**：核 [16,32) 占 48 层的 1/3 ⇒ 常驻集合 +33%，
host 锁页 arena 与每卡 expert cache 都要按这个尺寸重新核预算。冒烟里读 `memory plan part=` 与
`stage_mib` 峰值就是为这件事。

**拓扑不变**：T=2 ⇒ 64 槽；2 卡 32/卡时 pass1 `[32,48)` 与 coda `[48,64)` 整段落在 stage1，
4 卡 16/卡时 prelude/pass0/pass1/coda 恰好各占一卡 ⇒ 两档都无需显式 `--layer-split`
（§20.5 的结论在 GGUF 路上同样成立）。

**单测**（`src/hf/loopq4.rs` 的 `mod gguf_tests`，服务器 `eval/test-loop.sh` 跑）：
- `the_gguf_route_numbers_the_same_core`：夹具 GGUF 的基座形状由 `folded()` 反推（不手写，避免与
  loader 合同漂移）；逐条断言别名与物理层 `file_index/offset/size` **全等**、coda 改名后旧号
  **不存在**、两个数组长度 = 槽数且按 `phys()` 重编号、每个 sidecar 张量的字节 = `folded()` 的
  f32 小端、`loop.*` 十个键齐备。
- `the_gguf_route_refuses_a_model_that_is_not_the_bundle_s`：hidden 尺寸不符、PLE 落在核内 ⇒
  **拒绝启动**，而不是静默不循环（后者会让冒烟假通过）。

## 23. GGUF 路的首次真机冒烟（2026-12-06 20:37 / 21:12，2 卡 dev，`bin-loopq4` sha `70c53daf`）

**结论先说**：折叠在发布 pack 上成立，L0/L1 四项全过，且 loop 的代价第一次被量化到计数器上。

### 23.1 L0/L1 实录

| 判据 | 实测 | 判定 |
|---|---|---|
| 自述行 | `looped core: layers 48 -> 64 slots (2 x [16, 32) passes 2), mixers [16..31], rank 128/128, 210 adapters, s_hat mul_ref_r…` | ✅ 与 §21 逐字吻合 |
| argv | `--loop /data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2 --loop-depth 2` 在位 | ✅ |
| 深窗 needle | `{"needle_ok": true, "units": 5001, "span": 852.8}`（≈130K） | ✅ |
| det×3 | 六题哈希三轮逐位相同 ⇒ `DETERMINISM-PASS` | ✅（非 bitwise 宣称） |
| 告警 | `warn/err=0`；lane 正常收尾、卡 2/5 释放 | ✅ |
| `GEOMETRY-PASS` | 本条**不是** Legion 锚（Strata 遗留），等价证据改读 `decode window formation … veto_geometry=0`；脚本已改 | 口径修正 |

**adapters=210 是独立核算出来的，不是沿用 q4 的数字**（读 bundle 的 safetensors 头）：
pass.1 覆盖核 [16,32) ⇒ mlp 4 站 × 16 层 = 64、`linear_attn` 5 站 × 12 层 = 60、`self_attn`
4 站 × 4 层 = 16 ⇒ 140；coda 8 层 ⇒ 8×4 + 6×5 + 2×4 = 70。**140 + 70 = 210** ⇒ loader 的站名映射
无漏站（漏一站就少 2·层数 对，`check_loras` 会直接判负而不是静默少挂 LoRA）。

### 23.2 loop 的代价，第一次落在计数器上（同 lane 无 loop 对照 = 今日 17:30 臂）

| 量 | 无 loop | loop T=2 | Δ |
|---|---|---|---|
| host 专家 arena（`memory plan part=host expert_host_mib`） | 74 224 MiB | 84 384 MiB | **+10 160 MiB（+13.7%）** |
| 专家缓存层数（`expert cache layers=`） | 49 | 64 | +30.6% |
| 专家缓存槽数 | 2 772 | 1 680 | **−39%** |
| 每层驻留专家（共 512 个） | 56.6 | 26.3 | 11.1% → 5.1% |

读法：§22 预告的"+1/3 核权重"确实发生，但**份额按字节算不是按层数算** —— host 侧只涨 13.7%
（核 [16,32) 的专家字节占全 pack 的约 1/6，非注意力权重不翻倍）。真正被稀释的是 **VRAM 槽位**：
同样一个缓存预算摊到 64 层，每层能驻留的专家从 56.6 掉到 26.3。所以 4 卡臂记账要看
**每层槽数**，不是 GiB。这条稀释正是 §14 的同一个机制（缓存键是槽号 `il` 而非物理层号，
`src/residency/experts.rs:1735`），§14.3 的两种改形在这里同样适用，且**优先级照 §14.2 的定价**：
它是**容量把手**（省下的 VRAM 转给 device KV 与并发窗），不是 tg 把手（decodebytes 实测 host
专家读只占解码窗字节 0.9%）。flash-next 的差别只在倍数：T=2 是 64/49 = +30.6%，不是 T=3 的 +76%。

### 23.3 两个配置层自伤（都已在 lane 文件里修，注释写明来源）

1. **`LEGION_EXPERT_CACHE_GIB=4.5` 直接把 64 槽的 2 卡 boot 打死**：CUDA0 在权重/KV/state 之后只剩
   4135 MiB，step buffer 还要 1312 ⇒ 可用上界 2.76 GiB，引擎给出"leave it out for the most that
   fits"。⇒ 2 卡臂去掉了钉值；4 卡臂有余量，仍显式给。
2. **`LEGION_NVFP4_FUSED` 默认 0，但该设（设了也不解决 prefill）**。不为 1 时 scaled stack 被
   `moe_ffn::supported` 挡在融合专家乘积外，退回 `mul_mat_id`；UD 产线没有这个选择——
   `MoeKernel::Auto` 在 `src/model/core.rs:480` 的 `MOE_FFN_MIN_TOKENS = 64` 以上自动给它融合——
   所以漏设这一位就等于拿未接融合的 NVFP4 比已接融合的 UD（R5n 撤回报错时踩的同一个坑）。
   **但今天两臂实测把它定价清楚了**：`STAGE=0` 下打开融合（自述行 `expert fused: a scaled (NVFP4)
   stack on the fused expert op layer=0` 在位，130K 冷 prefill 仍 791 s ≈ 158 tok/s，与 `FUSED=0`
   臂的 787 s 同值）。也就是本形状的 prefill 不在算子上，在**就地分层读**——`HOST_TIER_FUSED_TOKENS`
   的注释说清了条件（bounded host tier 下 ≥256 token 的步就地跑融合，不产生 staged 副本），而
   `nvfp4_stage()` 的文档给的是代价（#43：一层就地 235 ms 对 staged 22 ms）。
   ⇒ **prefill 的把手是 `LEGION_NVFP4_STAGE=1`（R5n 定价 386 → 770 是在这个形状里取的）**，
      fused 是它上面的第二级。4 卡臂必须先定形状，再谈 loop。
   质量账（正面证据 + 未结案项）：`FUSED=0` 与 `FUSED=1` 两次 boot 的 **det 六题哈希逐位相同**
   （`63da336efa43fb5c … 5815279eea8e143e`，两轮各自 3/3 稳定），而 det 的 prefill 步早已越过
   `MOE_FFN_MIN_TOKENS` ⇒ 融合至少在该夹具上输出不变。R5e 的 fixture5 **logits** digest 分歧
   （`746c2d4e0ca2f745` vs `d788cf68a4affcba`）仍未裁决，三门禁照走，本票不做 bitwise 宣称。

### 23.4 单测里被写错的不变式（代码没错）

`the_gguf_route_numbers_the_same_core` 原先断言"coda 的旧编号必须消失"。但别名槽号正好落在
`[ce, ce+shift)`，与 coda 的原编号区间重合 ⇒ `blk.12.attn_norm.weight` 作为**核层的别名**合法复现。
断言改为：旧号可以复现，但其 `file_index/offset/size` 必须等于别名源层（`cs + (ip-ce) % (ce-cs)`），
绝不允许仍是 coda 的字节。这才是 `move_layer` 实际保证的东西。

## 24. loop 容量税的可解性拆解（2026-12-06，代码取证）

直觉"loop 复用层 ⇒ 不该多占 VRAM"对了一半：复用的是**权重**，税也分三本账，可解程度不同。

### 24.1 税为什么存在（一个不变式）

- `engine/lm/layout.rs:5-6`：`One stage per device. A layer's weights, KV cache and states
  live on its stage's device` —— 槽位的放置是**连续 Range**（`stages: Vec<(Option<Device>,
  Range<usize>)>`），每卡恰好一段槽。
- `hf/mod.rs:342` `replicate_layer` 的注释自证动机：`The loader gives each slot its own copy
  of the weights, which is what lets a slot's weights, KV cache and states sit on one stage's
  GPU like any other layer` —— 复制副本是为维持上面那个不变式付的钱，不是语义必需。
- 反查表其实已经在：`model/qwen4/loopq4.rs:132` `LoopPlan::phys(il)` 给出槽→物理层映射，
  且 `phys` 是**周期映射**（`(il - core_end) % core_len`）——相邻 pass 的同一物理层是**同卡
  周期复现**，不是只在远处出现一次。缺的只是放置层对它的利用。

### 24.2 三本账与可解形态

| 账 | 实测 | 可解性 | 形态 |
|---|---|---|---|
| host arena 复制 | +13.7%（84 384 vs 74 224 MiB） | 结构性可解，有降级版 | R1 共享源 / R2 重入放置 |
| VRAM 缓存键 49→64 | 每卡驻留专家 56.6→26.3 | 只有 R2 能消 | 同物理集两槽绑同卡 |
| KV/窗口字节 12→16 层 | 满窗流 host 驻留 ×4/3 | **不可约**（pass1 的 K/V 是不同隐状态的函数） | — |

- **R1 · 共享源、私有缓存（RAM-only，轻）**：pass1 的 stage arena 直接指向 pass0 所在 NUMA
  节点的 arena 区段（同一段 pinned 字节，两份 VRAM 缓存）。省 ~10 GiB RAM；代价是 miss 路径
  跨 NUMA 读。按 decodebytes 账（host 专家读仅占解码窗字节 0.9%），这个代价在命中主导的稳态
  近零。改动面：Layout.arenas 允许 stage 间共享 BufferType + 区段 NUMA 归属标注。
- **R2 · 重入放置（RAM+VRAM 同消，结构性）**：把"每 stage 连续 Range"放宽为"每 device 槽位
  集"，同物理集的两 pass 槽钉同卡同 NUMA；`residency/experts.rs` 缓存键从 `il` 改 `phys(il)`
  （`place(il)` 查表化）。红利：常驻专家字节 −25%（64→48 物理集）、同 VRAM 预算驻留槽 +33%、
  RAM 回到 49 槽口径。代价：同 device 两个流水位置互斥 ⇒ 调度器要认"设备级序列化"，且深窗
  lend、conv_tier block table、anchor 跨 stage 判定（`passes_whole`）都要跟着改。周级二开。
- **不可行的共享**：两卡共一份 VRAM 副本（跨卡读）违背本机"每卡跟着各自 NUMA"的设计原则，
  红利被搬运吃掉，直接排除。

### 24.3 速度账（诚实定价）

R1/R2 都是**容量/稳定性把手**，不是 tg 把手：深窗 tg 的主矛盾仍是 lend→rider 轮转窗
（`docs/ac922-decode-window-anatomy.md`），expert 读字节占比 0.9% 说明命中率红利传导到 tg 的
弹性有限。R2 的真价值在：深窗并发上限、trim 余量、revive 回填窗口三处。

排期建议：本轮挂账，序在 ①4 卡崩溃定位（§25 待写）→ ②rider 轮转修复 → ③R1 → ④R2。

## 25. 深窗崩溃取证（2026-12-06 晚，五台 boot；初版"旗标假说"已证伪，下表为终版）

真值表（全在 `expert cache lent to a long prompt` 时刻或其 ±90 s 内死亡）：

| boot | 卡 | loop | STAGE | 两 staging 旗标 | micro | conv 目录 | 结果 |
|---|---|---|---|---|---|---|---|
| 20:37 | 2 | - | **0** | - | 1024 | 旧 | 120K+125K 冷过，0 错（在案 §23） |
| 21:12 | 2 | ✓ | 1 | 无 | 1024 | 旧 | 120K/125K 冷过：**KV=272512 时窗口装得下，从未 lend**，0 错 |
| 21:40 | 2 | ✓ | 1 | 有 | 1024 | 旧 | 只打 ≤30K 浅窗（不触发 lend），0 错，det 全过 |
| 21:52 | 2 | ✓ | 1 | 有 | 1024 | 复用 | lend → 25 s 后 `out of VRAM→unified memory`（6 MiB 之差）→ moe prep 700 |
| 22:12 (stage3) | 2 | ✓ | 1 | 有 | 512 | 新 | lend 后 ~90 s 深窗步中双 device sync IMA，**无 UM 告警** |
| 22:20 (stage4) | 2 | ✓ | 1 | **无** | 512 | 新 | **lend 完成 0.2 s 后 `conv_silu: CUDA error 700`** |
| 21:48 | 4 | ✓ | 1 | 有 | 1024 | 新 | 首请求 lend → 4 device sync IMA |

排除法（每行都在翻掉上一行的一个旗标后仍崩）：

- 两 staging 旗标 `--prefill-keep-cache 0 --prefill-staging-reuse true`：**无关**（stage4 无旗标，0.2 s 即崩）。
- `--long-pipeline-micro 512`：**无关**（stage3/4 都减半仍崩）。UM 溢出只是 stage2 那台的同行人，不是因。
- conv 目录复用/重放：**无关**（全新目录照崩）。
- 卡数拓扑：**无关**（2 卡与 4 卡同指纹；此前"4 卡特有"的初判作废）。

判据收敛：**凡是真正发生 `expert cache lent to a long prompt` 且带 loop 的 boot，0.2-90 s 内
必死；凡是没发生 lend 的 boot（STAGE=0 永不 lend；KV 够大不触发；浅窗不触发）全部干净**。
非 loop 的 scaled cache lend 在 R5 线上跑过满窗（只有一次 UM 溢出旧案），所以崩溃域 =
**`--loop`（64 槽）× NVFP4 scaled cache 的 lend 转换**，正在跑的 `noloop` 对照臂（loop 关、
其余与 stage4 同构、强制触发 lend）钉最后一颗钉。：lend 把 scaled 缓存的槽借给长 prompt 的 KV/步缓冲，而 loop 的同一物理层
在两个槽号（pass0/pass1）各有一份 scaled 栈、分属不同 stage 的 arena/放置表；转换瞬间对侧副本
的失效路径没有随 lend 走，第一或第二步的内核（moe prep / conv_silu，谁先读谁先死）拿到悬垂
指针。`headroom::step_allocator` 的 `lent && pass` 分支只覆盖 unscaled 缓存的 staged pass，
`slo`/`take_staging` 的失效粒度也不认槽号别名。

修法候选（按代价）：

- **M1 放置**：让同物理层的两槽钉在同一 stage（R2 重入放置，§24.2 同款）⇒ lend 时不存在
  "对侧副本"可悬垂。顺带把容量税的 ①② 全消。改动最大但方向唯一自洽。
- **M2 转换护栏（轻，先行止血）**：在 scaled cache 且 loop 元数据在场时，把 lend 的两 pass
  副本当作**同一缓存条目**引用计数（`residency/experts.rs` 的 place 表按 `LoopPlan::phys(il)`
  归一）；释放lent槽前等两槽的在途内核。预期把"0.2 s 必崩"变成活，性能另测。
- **M3 判定底线（不改码）**：loop 臂暂时 `LEGION_NVFP4_STAGE=0`+无旗标 —— §23 已证 120/125K
  冷窗可活，pp 慢 4×；等 M2 过门再谈开 staging。

终判（22:35，noloop 对照臂已出）：**noloop 同样在 `expert cache lent to a long prompt`
（ms=264）后 0.2 s 死于 `conv_silu (node 1115): CUDA error 700`** —— 与 stage4（loop 版）逐位
同指纹。至此 loop、两 staging 旗标、micro 512/1024、conv 目录新旧、卡数（2/4）全部证伪。

崩溃域收敛为一个：**NVFP4 scaled cache × `LEGION_NVFP4_STAGE=1` 的 lend 转换**——
凡日志出现 lend 行的 boot 全部死亡（stage2/3/4、4 卡、noloop 共 5 台，死于 lend 后
0.2-90 s 内的 conv_silu / moe prep / sync），凡未发生 lend 的 boot 全部干净（STAGE=0 永不
lend；KV 272512 时 120K 不触发；≤30K 浅窗不触发：203750/211243/214021 三台，合计
60 万+ tok 深冷 prefill 零错）。**这阻塞的是整条 NVFP4 staging 线，不是 loop 支线**——
R5n 的 770 tok/s 定价从未在"真触发 lend 的深窗 + 本机"上活过一次，此前所有 NVFP4 深窗
存活记录实际都走的是 STAGE=0 就地读。

推论修正：§23.1 的 "STAGE=1 185K 201.2 s 不崩" 那台是 lane-loopq4.env（STAGE=0，
KV 272512）；657.9 tok/s 的 10K pp 来自 21:40 那台（浅窗不 lend，活着）。两者拼成了
"STAGE=1 深窗能活"的错觉。

下一步（判生判死的取证）：noloop 形状 + `CUDA_LAUNCH_BLOCKING=1` 直接复现，钉死犯罪内核；
按内核再定 M2 的形态（候选：lend 转换时 kept 图输入表里指向被让出 VRAM 的节点未随
`same_memory` 失效 —— `exec.rs:same_memory` 只认 lent 类型，不认 spill/UM 型 buffer，
而 stage2 正是先 UM 后死）。M3（NVFP4 一律 STAGE=0 上线）仍是可交付底线：60 万 tok
深冷 prefill 零错记录在手。

### 25.4 四项新证伪 + 最小 repro（23:00-23:19，dev 卡 2/5，基线 `lane-loopq4-noloop-f0.env`）

每台都只翻一个变量，判据 = 日志出现 `expert cache lent to a long prompt` 后进程是否活着：

| boot | 翻掉的变量 | 结果 |
|---|---|---|
| 23:00 | `LEGION_DEBUG_LEND_HANDOFF=0`：借出的槽位句柄当场 `cuMemRelease`，不经交接池（`src/residency/cuda/lent_pool.rs:39`） | lend 后 **0.07 s** 死，指纹 `ggml_cuda_mul_mat_id` → `cudaMemcpyAsync(ids->data, …, DeviceToHost)` IMA |
| 23:03 | `--no-stage-graphs`：完全不烤图，指针不再被图固化 | lend 后 **0.00 s** 死，同一指纹 |
| 23:07 | `--no-expert-cache-fill-prompt-room`：专家缓存不再吃 prompt step 的 compute 空间（生效证据：缓存槽 4386 → 4042） | lend 后 **0.00 s** 死，同一指纹 |
| 23:10 | 深度阶梯（同 boot 逐档加深，`eval/lend-ladder.sh`） | **≈9.5K token 的 prompt 就触发 lend 并当场死亡**（150 单元 ≈ 30,990 字符 / 3.262） |

三条推论：

1. **最小 repro 是 9.5K，不是 130K**。此前每一台都用 130K 冷窗（≈200 s prefill）去撞，纯属浪费；
   `--max-batch-tokens 4096` 之上被判 long 的请求都会 lend，lend 即死。
   结合 20:37/21:12/21:40 三台"从未 lend 的 boot 全干净"，结论加强为：
   **`LEGION_NVFP4_STAGE=1` 这条路在本机没有任何配置活过一次** —— R5n 的 386 → 770 tok/s
   定价不可能来自本机这一形状；过去所有"STAGE=1 深窗能活"的记录，实际都是"没触发 lend"。
2. **交接池、图固化、compute 空间归属三者全部无关**：三个开关各自改变被借出显存的生命周期形态，
   死亡时刻（0.00-0.07 s）与指纹不变 ⇒ 毒化在 lend 函数体内，被 lend 之后第一个会检查的 CUDA 调用捕获。
3. **时间夹逼**：`CUDA_LAUNCH_BLOCKING=1` 下报 `cublasSgemm: the function failed to launch`
   ——LB 让每次 launch 同步，说明 lend 返回时 context 已死，崩在 step 的**第一个** launch；
   关 LB 时报在 `mul_mat_id` 的 ids D2H（第一个会等待的调用）。两端都指向 `ExpertResidency::lend`
   内部，而不是 step 的用法。

在测（23:19 起）：同形状包 `compute-sanitizer --tool memcheck`（`/data/work/legion/bin-mc`，
注意 CUDA 12.4 的 memcheck 不认 `--max-reports`，boot 因此慢到 5 min/单步 30-80 s）钉出首个非法
访问的分配来源；以及 **`LEGION_PEERFLAG=""` 臂** —— lane 脚本把 peer 授权默认塞进 argv
（`--long-dataflow ${LEGION_PEERFLAG---long-dataflow-peer}`，`legion-lane.sh:301`），而
`src/residency/cuda/spill.rs:145-152` 自述："peer access 只覆盖 `cudaMalloc` 的内存，
lent step buffer 是 mapped VRAM，要在范围上另行授权"，且这条通道曾在两台 V100 上以
`cudaMemcpy: invalid argument` 现形。崩溃恰在设备 0 对一个 ids 缓冲的 D2H 上 —— 那是被借出/回取
的 mapped VRAM 的典型形状。

修法候选重排（据 25.4 收窄）：M2 的"释放前等在途内核"已失去依据（LB 下无在途内核仍死），
改为**在 lend 体内做指针有效性断言**（对每层 pool / staged range 调
`cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_RANGE_SIZE)`），把"谁在 lend 之后成了悬垂指针"打印出来；
M3（NVFP4 一律 `STAGE=0`）仍是可交付底线，且现在有 9.5K 级的快速回归夹具兜底。

## 26. "容量税解不掉吗"——实测台账与逐条判决（2026-12-06 深夜）

直觉是对的，只是税的来源不是 loop 的语义。**loop 复用的是权重；税来自"放置的单位是槽位号
`il`，不是物理层号"**。§24 给过定性拆解，这一节把它换成机器上的数字。

### 26.1 台账（干净配对：同 lane、同 `micro 512`、同 `FUSED=0`、同 2 卡；22:28 noloop vs 22:20 loop）

| 量 | 无 loop | loop T=2 | Δ |
|---|---|---|---|
| host 专家 arena（`part="host" expert_host_mib`） | 64 800 MiB | 86 400 MiB | **+21 600（+33.3%）** |
| host KV tier / saved states | 14 400 / 453 | 19 200 / 604 | +4 800 / +151（**恰 4/3**，= 槽数比） |
| host 可用（`host_available_mib`） | 185 287 | 156 482 | **−28 805** |
| 专家缓存（layers / slots / GiB） | 48 / 4 386 / 11.29 | 64 / 2 390 / 6.15 | 键 +33%、**槽 −45.5%** |
| 每层驻留槽 | 91.4 | 37.3 | **−59.2%** |
| CUDA0 weights / kv_vram / other / **expert_cache** / free | 2232 / 2815 / 2960 / **6077** / 1273 | 2956 / 3752 / 3748 / **3567** / 1335 | +724 / +937 / +788 / **−2510** / +62 |
| CUDA1 weights / kv_vram / other / **expert_cache** / free | 2826 / 2809 / 2933 / **5487** / 1303 | 3795 / 3746 / 3812 / **2734** / 1271 | +969 / +937 / +879 / **−2753** / −32 |

**台账是一个恒等式**：CUDA0 新增 +724+937+788 = +2 449，专家缓存 −2 510，free +62；
CUDA1 新增 +2 785，缓存 −2 753，free −32。也就是说 **loop 的 VRAM 账单 100% 由专家缓存支付**，
`free_mib` 不动 —— 引擎没有多要显存，它把缓存吃掉了。这就是"loop 一开，深窗 tg 塌"的全部机制。

按可解性给同一笔账分类（CUDA0，MiB）：

| 账 | 金额 | 性质 | 消掉它需要什么 |
|---|---|---|---|
| ① host arena 复制 | +21 600（全机） | **实现选择**：`replicate_layer`（`src/hf/mod.rs:342`）把核层张量再登记一份，loader 给每个名字一份 arena 拷贝（`load_io::Options::aliases` 是"再拷一份"，不是"指向同一份"） | 别名槽的专家张量做成源槽 arena 区段上的 view。位级中性（同一批字节）。代价 = 回源读跨 NUMA |
| ② VRAM 每槽复制 | +724 weights +788 other | **实现选择**：`Layout` 的不变式"一个 stage 一块设备、stage 的层是连续 Range"（`src/engine/lm/layout.rs:5-6`），所以别名槽必须在自己的 stage 上再放一份非专家权重与 staging 缓冲 | 同物理层的两槽钉同一张卡（§24.2 的 R2 重入放置） |
| ③ KV / states 槽份 | +937（每卡）+ host 侧 4/3 | **数学不可约**：pass1 的 K/V 是另一份隐状态的函数，与权重是否共享无关 | 无 |

即：**账单的 60%（②）+ 全部 RAM 侧（①）是实现选择，38%（③）才是 loop 的本质。**

### 26.2 只消 ①② 之后，loop 还剩多少

按恒等式回代：专家缓存 = 6 077 − 937（③）= 5 140 MiB/卡，键回到 48 ⇒ 每层驻留
91.4 × 5 140/6 077 ≈ **77 槽/层（−15.6%，而不是 −59.2%）**。再白赚一条红利：
两 pass 共用一份缓存 ⇒ 同一 token 的一步之内，pass1 命中 pass0 刚填入的专家行
（`phys` 是周期映射，两槽相距恰好 16 层，驱逐压力之内）。
⇒ **修好放置后，loop 的 VRAM 代价只剩"窗口 4/3"，命中率反而优于 UD。**

### 26.3 为什么现在不动它（顺序判断，不是能力判断）

1. **① 便宜且位级中性，但它是 RAM 票不是 tg 票**：换回 21.6 GiB pinned（本机 host 可用 −28.8 GiB
   的主凶），直接改善满窗并发与 revive 余量；decodebytes 账上 host 专家读只占解码窗字节 0.9%，
   跨 NUMA 回源的惩罚在命中主导的稳态近零。**排在 lend 修复之后、R2 之前**。
2. **② 需要放宽放置**，而放宽放置与当前正在崩的机制同族：`spill.rs:145-152` 说明"跨卡读被借出的
   mapped VRAM"要在范围上单独授权，作者已在这条路上踩出过 `cudaMemcpy: invalid argument`。
   §25 的毒化还没钉死就去改多 stage/设备，等于在坏地基上加盖。**判负前不排**。
3. **③ 不碰**：任何想靠"两 pass 共一份 KV"省掉它的路径都是语义变更，触质量红线。

一句话回答"解不掉吗"：**能解 60%（②）+ 全部 RAM 账（①），剩下 40% 是 KV 的 4/3，那是 loop 的
定义本身。** 现在压着的不是可解性，是 §25：scaled cache 的 lend 从未活过，先修它。

### 25.5 Xid 把矛盾从"越界"改写成"页表失效"（23:20，内核态证据优先于用户态报错）

每次用户态崩溃在 dmesg 里都有一个同刻的 NVRM Xid 31，形状完全一致：

```
[23:12:10] NVRM: Xid (PCI:0004:06:00): 31, Ch 00000013, intr 00000000.
  MMU Fault: ENGINE GRAPHICS GPCCLIENT_T1_10 faulted @ 0x4e_800c0000.
  Fault is of type FAULT_PTE ACCESS_TYPE_VIRT_READ
```

| boot（本地时刻） | Xid | 类型 | 触fault 的 VA |
|---|---|---|---|
| 22:15 | 31 | FAULT_PTE VIRT_READ | `0x42c_fe2ef000` |
| 22:23 / 22:31 / 22:37 / 22:43 | 31 | FAULT_PTE VIRT_READ | `0x48_e0070000` / `0x4d_400d0000` / `0x4d_40332000` / `0x4d_c0281000` |
| 23:02 / 23:06 / 23:08 / 23:12 | 31 | FAULT_PTE VIRT_READ | `0x4f_400bf000` / `0x4d_c00bf000` / `0x4e_002a8000` / `0x4e_800c0000` |
| 23:20（memcheck 台） | 43 | （userswerr 上报，无地址） | — |

读法（三条，都是硬结论）：

1. **不是越界，是 PTE 无效**：`FAULT_PTE` = 该虚拟地址**没有映射**；越界会是 `FAULT_PROTECTION`
   一类。与"memcheck 一声不响、只留 `COMPUTE-SANITIZER` 表头、错误码 719/700"完全自洽——
   没有任何非法*偏移*，是被读的 VA 已经不映射了。此前 §25.4 的"悬垂指针"推断由此升级为直接证据。
2. **读方向**：`ACCESS_TYPE_VIRT_READ` + 用户态报在 D2H 拷贝/第一个 launch ⇒ 内核读一块**已被 lend
   解除映射的槽位/暂存区**。写路径无辜。
3. **VA 落在 `0x42–0x4f_…` 高位段并随 boot 序号单调上移**（同机连续 boot：48→4d→4f→4e…）：
   这些是 VMM 自留的 CUdeviceptr 区段，即 `tiered_buffer` / `spill_map` 自己的地址，
   **不是模型权重也不是 KV**。§25.4 的三个排除臂（交接池、图、compute 空间归属）与这条 VA 指纹
   共同把域收到一个形状上：`ExpertResidency::lend` 解除槽位映射之后，仍有表项/暂存视图指向
   被清掉的行 —— scaled（NVFP4）缓存的 id 空间是 `n_slots + e` 的**不解包**布局
   （`nvfp4_stage()` 文档、`Layer::pack` 保持 scaled 层 unpacked），而 `keep` 把 `n_slots` 改了，
   护栏 `tier_lent_unread`（`experts.rs:3039-3064`）只守 `l.tier` 层。

**下一个动作（要重编，非配置可及）**：在 lend 之后、下一次 launch 之前加一次审计——
对每层把 `slots.table()` 的行号与该 tiered buffer 的 `split`/`cut` 区间比对，命中被解除映射的
行就把 `(layer, kind, expert, row, split)` 打进日志；命中即钉死修复点（表项随 `keep` 重映射，
或 scaled 层一律 `Lend::Whole` 不做部分保留）。

**夹具入仓**：`eval/lend-ladder.sh`（同 boot 逐档加深，读日志判 lend/存活）。
它把 repro 从"130K/200 s"降到"9.5K/20 s"，是这条线后续每票的守门件。

### 25.6 操作记录（本机 CUDA 调试两个坑）

- **`compute-sanitizer`（CUDA 12.4）不认 `--max-reports`**，只认 `--print-limit`；传错参数时它把
  usage 打进被守护的日志后直接退出（表现为"boot 无输出即死"）。
- **sanitizer 的 `TreeLauncherSubreaper` 被 TERM 后，被它 launch 的 `bin-loopq4` 子进程会留在
  VRAM 上**：本次 `legion-lane.sh 2 stop` 之后卡 2/5 各留 14 209 MiB，`kill -9` 子 pid 才回落。
  规则：包 sanitizer 的臂必须**显式回收子 pid**，收尾用 `nvidia-smi` 逐卡确认归零再交还。

## 27. lend 崩溃根因判决：scaled cache 的 Tail 视图几何（2026-12-07，F1 已修）

§25.5 预言的审计跑起来了，判决落在它给的第二颗钉上，但机制在第一颗之外：
**Tail 模式下 scaled 层的 staged 视图几何错误**（`staged_over_hole` 连 kept head 一起洞化）。

### 27.1 机制（三段式，逐段有码）

1. `Layer::pack()`（`src/residency/experts.rs:899`）对 scaled 层清空 `stage_ids`，返回
   `(n_expert+1) * expert_bytes[k]`：scaled 缓存**不做 packed 重排**，暂存区是 tiered id 空间的
   直接镜像（专家 `e` 在行 `n_slots + e`）。
2. `LendWork::lend()` 的视图选择（`src/residency/experts.rs:6383` 起）：
   `packed → staged_packed`；`mode == Keep → staged`；**否则 → `staged_over_hole`**。scaled 层
   永远 `packed=false`，于是 Tail 模式下拿到的视图来自 `staged_over_hole`。
3. `staged_over_hole`（`src/residency/cuda.rs:3507`）把 **整个槽段 `[0, vram_bytes)` 留成
   未映射洞**，暂存 `mem` 映在 `va + vram_bytes` 之后。

而 `Lend::Tail` 只做 `slots.clear_from(keep)`：**表里 `[0, keep)` 行的 kept 专家仍是 Ready、仍指
向槽行**——这些行在**原 buffer** 里落在还映射的 head（`split` 之前），设计上合法；但在**视图**
里它们落进洞。第一个 staged pass 读 kept 槽 ⇒ Xid 31 `FAULT_PTE VIRT_READ`。

unscaled 不死的原因就是第 2 步：它 `stage_ids` 非空 ⇒ `staged_packed` /
`staged_range(packed=true)` 会把 head 分配映射回视图（`packed_head(b)`，`src/residency/cuda.rs:3289`）。

### 27.2 取证配对（审计台账 vs dmesg，三次 boot 全中）

| boot（本地） | Xid 31 VA | 同 boot 台账的 layer 0 视图基址 | 差值 |
|---|---|---|---|
| 23:53（`legion-2-20261206-235324`） | `0x4d_801b0000` | `ffn_gate_exps view=0x4d80000000` | `+0x1b0000` |
| 23:54（nograph，`…-235453`） | `0x4e_801ab000` | `ffn_gate_exps view=0x4e80000000` | `+0x1ab000` |
| 00:00（`…-000019`） | `0x4e_001ab000` | `ffn_gate_exps view=0x4e00000000` | `+0x1ab000` |

三台同指纹：**视图基址 + `at`（`0x1a0000`，槽 0 在 range 内的起点）+ 行内偏移** ⇒ 被读的是
**槽 0 自己的字节**，而视图把 `[0, 86) MiB` 全留成了洞。`GGML_CUDA_DISABLE_GRAPHS=1` 那台照死，
图形假说同时结案。

同一时刻的台账（`tag="post-lend"`，`legion-2-20261207-000019.log`）：

```
lend audit: tiered range unmapped layer=0 kind="ffn_up_exps" base=0x1940000000
  unmapped=[0x2a00000, 0x5600000) at=0x1a0000 vram_mib=86 split_mib=42 tail_hole=true
lend audit: staged view range     layer=0 kind="ffn_up_exps" view=0x4d80000000
  vram_mib=86 host_mib=484 total_mib=570
```

**原 range 只洞化尾部 `[42, 86) MiB`；视图把 `[0, 86) MiB` 全洞化**。崩溃地址 = 视图基址 +
`at` + 行内偏移 ⇒ 读的正是 kept 槽 0。

`table rows name unmapped tiered bytes` 命中数 = **0**：审计 v1 只比对原 range，而 Tail 的 kept
行在原 range 合法。这就是这颗雷能一路躲过 R5/§25 五台 boot 的检出、只在内核态现形的原因。

### 27.3 F1（已实现，最小改动）

`ExpertResidency::lend_for` 的 Tail 赋值（`src/residency/experts.rs:4329`）加
`&& !l.scaled()`：**scaled 层一律 Whole**（表全清 ⇒ 所有 id 落 `n_slots+e` ⇒ 全在视图的 `mem`
段；`pack` 的 sizing 本就是全量镜像；`fill_below(Whole)=0` 有既有单测支持）。`Keep` 循环
（非 spread 时）对 scaled 安全（走 `staged()` 全映射），未动。

审计 v2 同步升级：`audit_lend_tables` 把**每个 kind 的两条 range（tiered 原 range + staged
视图）都**拿去比对表项，命中即在 note 里标 `ctx="range"|"view"`。本 bug 的形状在 v2 下会被
`post-lend` 直接 warn（level 2 时判负），不再依赖内核态 Xid。

F1 的代价（待测）：spread prompt 下 scaled 层不再有 kept 槽，prompt 期间该层全部专家走镜像/
host 读，restore 后重填 ⇒ **pp 变贵**。若 pp 税过大，F2 是正解：新增
`staged_over_lent_tail`，视图把 head 分配 `[0, split)` alias 映射 + `mem` 在 `va+vram_bytes`
（`TieredBuffer{vram:0, tail:0, vram_bytes:hole, split:head_bytes, host_bytes:mem.size,
hole:false, tail_hole:true, cut:0}`，`release()` 的 `(false, true)` 分支恰好先 unmap
`[0, split)`）——既保住 kept 命中，又不动数值路径。

### 27.4 纪律

F1 不改数值路径，但改**执行形状**（lend 模式），按既有规矩走三门禁（det×3、acc 漂移哨兵、
NIAH）后才谈定档。守门件 = `eval/lend-ladder.sh`（9.5K 档即触发，20 s 判生死）。

## 28. 容量税清账：M1（slot 别名）+ Design B（一卡双 stage），2 卡 PLAN 实测（2026-12-07 凌晨）

### 28.1 判决

§26.1 的三行税，逐条对照 2 卡 PLAN_ONLY（同二进制 `72d011d5`、同形状、只差
`LEGION_LOOP_SHARE`，03:30/03:31 两个 boot）：

| 税行 | off | on | Δ | 判定 |
|---|---|---|---|---|
| ① host arena 复制 | expert_host 86 400 | **64 800** | **−21 600** | **归零**（回到 §26 无-loop 基线 64 800，一位不差） |
| ② VRAM 每槽权重复制 | weights 合计 6 751 | **5 304** | **−1 447** | **归零**（48 层各一份；§26 预测 −1 693 的大头） |
| ②′ VRAM 每槽 other（staging/池） | 7 560（截断行合计） | 18 437/三行 | 见 4 卡 | 部分（2 卡行截断，4 卡臂定量） |
| ③ KV/states 槽份 | kv_vram 合计 9 352 | 9 333 | ≈0 | 保留（数学不可约，如 §26.3 所述不动它） |
| 缓存键 | layers **64** | layers **48** | −16 键 | 别名槽不再有自己的条目 |
| 缓存容量 | slots 1 680 / 4.33 GiB | slots **2 192 / 5.64 GiB** | **+30%** | 腾出的 VRAM 自动回灌专家驻留 |

`loop share:` 行原文：`an extra pass's backbone is not loaded twice
tensors=452 gib=22.51` —— 452 个张量、22.5 GiB 的第二份 backbone 不再进任何一份
驻留集。质量账：share 只改**加载哪些字节的副本**，不改任何算术；`2sh-verify.sh` 的
完整臂（含 det×3 对照）判同源。

### 28.2 M1：slot→owner 别名（commit `0e7aaa1e`）

9 文件。核心三件：
- `src/model/qwen4/loopq4.rs`：`owner(s)`（slot→其物理层的 pass0 slot）、
  `owners()`（全表）、`skipped()`（别名槽的全部张量名）。
- `src/engine/lm.rs` + `layout.rs`：装载前 `loop_share()` 过准入（每个别名槽与
  其 owner 同设备才放行），`left_out` 进 loader 的 skip 集、fit 计算与
  `ResidencyConfig::slot_owner`（`src/residency/experts.rs` 的 `found` 建完后把
  别名槽置 None ⇒ 缓存键数 = n_phys）。
- `src/cli/serve.rs`：`--loop-share-weights`（`LEGION_LOOP_SHARE`，默认 on）。

### 28.3 Design B：一卡双 stage（`layout::loop_split`）

M1 的准入把"同设备"写死成 Layout 不变式"一个 stage 一块设备"的推论，于是 4 卡
的 even split 从物理层的 pass0/pass1 中间切开 ⇒ share 必拒。Design B 打破的正是
这条不变式：**stage 数可以多于 GPU 数，一个 GPU 承载多个流水位**，设备序允许重复
（`Layout::gpu: Vec<Option<usize>>` = 每 stage 的 CUDA 序号）。

几何按实际 bundle 核 `[16,32)`（§27 时的 `[32,48)` 假设作废）：
- g=2：`k=1` ⇒ cuts=[16,48]、devs=[0,1,0]（GPU1 独得两 pass，GPU0 拿 prelude+
  coda；本次 PLAN 实测形状）。
- g=4（生产形）：`k=2` ⇒ cuts=[8,16,24,32,40,48,56]、devs=[0,1,2,3,2,3,0,1]，
  8 个 stage 位、每卡 16 槽、权重零重复、48 个缓存键、核组的两个 pass 各自同卡。
- g=6：`k=3`，groups [6,5,5]。

为什么连续切分在 pass-major 执行序下无解（先排除的路）：核层两 pass 相距
`core_len` 槽，任何每卡 ≤core_len 槽的连续切分必把两 pass 分给相邻两卡 ⇒ 跨卡读
权重走 PCIe/SYS（dense 段 ~5.3 GB/token）⇒ 判死。一卡双 stage 是唯一同时保住
"权重一副本"和"设备内搬运"的形状。

下游改账（全部按 `gpu_of` 而非 stage 号）：arena 的 NUMA 选择与 device 去重
（`expert_arenas`）、专家缓存预算按卡聚合（`build_expert_cache` 的 per_gpu 循环，
place.cuda = 真实 CUDA 序号 ⇒ residency 天然把同卡两 stage 并成一个 device 行）、
`free_for_split` 按同卡租户数均分、KV 账本一卡多行带 `stage=` 标注且专家槽只记
首行（`GpuPlan::stage`）、`--stage-dev` 旗标与 NUMA 绑核范围。

### 28.4 遗留判项

- 4 卡（生产形）：`loop split` 自动生效、`loop share: on` 行、123K C4 与满窗
  n=4 配速、三门禁 —— 见 §28.5（跑完补数）。
- 2 卡 by-byte split 会切核的教训 ⇒ 首轮 PLAN 的 `loop share: off: slot 32 runs
  layer 16` 拒绝行是 Design B 的立项证据；`cfg.gpus > 1` 起 loop_split 才进得来。

### 28.5 4 卡 PLAN 账本（bin-share.new `b8d5368b`，2026-12-07 06:18）

`PLAN_ONLY=1 bash eval/4sh-verify.sh`：同一二进制、同一 env（含生产的
`--resident-window-budget 1310720`），唯一变量 `LEGION_LOOP_SHARE`。4 卡自动切分给出
Design B 的 8-stage 形（每卡两站、核段切在 [16,24)|[32,40) 等处），且**建图通过**：

```
stage 0..7 -> CUDA0, CUDA1, CUDA2, CUDA3, CUDA2, CUDA3, CUDA0, CUDA1
loop share: an extra pass's backbone is not loaded twice tensors=452 gib=22.506597
expert cache layers=48 slots=10966 gib=28.24   (off: layers=64 slots=10813 gib=27.84)
```

| 账行 | off（4 stage） | on（8 stage Design B） | Δ | 判读 |
|---|---|---|---|---|
| ① host arena `expert_host_mib` | 86 400 | **64 800** | **−21 600** | 回到无-loop 基线，一位不差 ⇒ 税①归零 |
| ② CUDA2 weights | 1 669 | 723 + 118 = **841** | −828 | 别名站只剩 sidecar/adapter，backbone 零复制 |
| ② CUDA3 weights | 2 126 | 723 + 103 = **826** | −1 300 | 同上 |
| ② weights 合计 | 6 750 | 6 302 | −448 | CUDA1 +657 是 coda 末段+输出头挪站，不是新增 |
| ③ kv_vram_mib | 2 342 / 2 336×3 | 2 342 / 2 336×3（两行合计） | ±0 | KV/states 每槽一份，数学不可约，如 §26.3 |
| 缓存键 | layers **64** | layers **48** | −16 | 别名槽不再有自己的条目 |
| 缓存容量 | slots 10 813 / 27.84 GiB | slots **10 966** / 28.24 GiB | +153 / +0.4 GiB | 腾出的 VRAM 回灌专家驻留（4 卡回灌少：见下注） |
| `free_mib` 每卡 | 1 281 / 1 349 / 1 319 / 1 341 | **1 631 / 1 643 / 1 623 / 1 615** | +274…+350 | 每卡多出 ~0.3 GiB 余量 |

> 记账口径（本轮踩到的）：一卡双站 ⇒ `memory plan part=CUDA*` 该卡出现**两行**。
> `weights/kv_vram/expert_cache/compute` 是**每站**的占用（相加），`free_mib` 是**每卡**的余量
> （两行同值，取一次），`other_mib` 是该行未逐项列出的余量——它把同卡另一站的份额也算进去，
> 跨行相加无意义。聚合器已按此改写（`eval/4sh-verify.sh` 末段）。

4 卡的缓存回灌比 2 卡（§28.1 +30% slots）小得多，原因是形状本身：2 卡 on 臂每站 16 槽，
4 卡 on 臂 8 站每站 8 槽 ⇒ 每站的步缓冲更瘦，但站数翻倍又吃回一块。真正的红利在
**host arena −21.1 GiB**（"能否同时开更多满窗流"的预算项）与每卡 ~0.3 GiB 的 VRAM 余量。

| 臂 | det×3 | 123K C1 | 123K C2 | 123K C4 agg | 满窗 n=4 | needle 185K |
|---|---|---|---|---|---|---|
| off | `e523274d…` ×3 一致 | — | — | — | — | ok（786.9 s） |
| on | **与 off 逐位相同** | agg 17.44（per-stream 17.44） | agg 29.67（15.1/14.6） | agg **40.15**（6.55/10.65/11.47/11.48） | 同 boot 的 warm 报 `cudaMalloc` OOM（18-207 MiB，dev 0/1/3）——"C4 残量挤占"还是"形状装不下"待新 boot 裁决（§30.2） | ok（788.3 s） |

要点：
- 两臂 det 摘要逐位相同 ⇒ loop-share 只动放置、不动算术（M1 的账面承诺在 4 卡形成立）。
- 两臂 needle（120K 深窗、whole-step 路）都找回 vault code ⇒ aux 通道在整步路交接正确。
- C4 的 per-stream 不均是旧 `fill_piped` 缺 loop 通道拷贝的既有形状问题（§28.7），修后复测见
  on2 臂（§30.1）；fw 需新 boot 单独复跑判"C4 残量挤占还是形状本身装不下"（§30.2）。
  注意后续 4sh-verify/on2 的 fw 臂死于夹具 URL 错误（`fullwindow.py` 缺省打 8090 生产口，
  连接被拒 rc=3），那些 rc 不是容量证据；本行的 OOM 才是同 boot 的引擎观测。

### 28.6 aux2：把 pass 切在核内（4 卡生产形的前置）

§28.5 之前，4 卡臂停在建图。`layout::loop_split` 给出 k=2 的 8-stage 形（每卡 16 槽、零权重
复制），但 `Q4Loop::passes_whole` 要求"一个 pass 的核段整段落在一个 stage 里"——entry 的
`s_prev`（上一趟的出口，mixer 的第二个输入）与该趟的 mixer 必须读同一个 stage 的张量。4 卡把
核切成两半，正好把 pass1 的 [32,48) 剪成 [32,40)@CUDA2 与 [40,48)@CUDA3 ⇒ 后半段的 mixer 读不到
`s_prev`。2 卡合法只因 k 只能等于 1（核 16 槽整段合为一站）。

修法是把 `s_prev` 变成与 anchor 同机制的第二条跨站通道（`Arch::loop_aux2`）：

- `src/model/core.rs`：`Inputs.aux2_in/aux2_out`（F32 `[hc×hidden, n]`，与 aux 同形）、
  `InputParts.aux2_*`、`list()/to_fill()/from_parts()` 的槽序、`Pass.aux2_*`、
  `stage_inputs` 建槽、栈末尾 `as_output` 交接。
- `src/model/core/exec.rs`：`parts()` 读 `loop_aux2`；`hand_off`/`hand_off_queued` 各多一条与
  aux 同批的拷贝（成本 = 每 micro-chunk 一次 `[dim, n]` 的搬运，n≤1024 ⇒ ≤16 MiB）。
- `src/model/qwen4/loopq4.rs`：`prev_head(il)`（该 mixer 读哪个槽的出口）与
  `prev(layers) = (takes, gives)`。**单通道足够的理由**：pass q 的 mixer 落在
  `[head(q), head(q+1))` 内，故"两趟的出口同时要越界"不可能——本段最后一个 entry 的 `s_prev`
  就是后面唯一还会被读的那个。
- `src/model/qwen4.rs`：entry 处 `pass.aux2_out.set(src)`；无 entry 的段原样转发
  `pass.aux2_in`；mixer 读 `pass_src.or(pass.aux2_in)`；`passes_whole` 的拒绝换成
  "mixer 越界必须有通道"的自校验（`passes_whole` 留作测试与形状判据）。

顺带修一条同族的**旧缺陷**（不是新约束）：`aux`（anchor）的 takes 原先只看"本段自己是否
re-entry"，所以"producer 与 reader 之间还隔着第三个 stage"的形会 panic 在 `hand_off` 的
`expect("a stage after the anchor's has it handed on")`。现在 `Q4Loop::aux` 的判据是
"anchor 在本段或本段之后被读、且是在本段之前算出的" ⇒ 中间段也登记通道。4 卡 8-stage 形
正命中这条：[24,32) 不 re-entry，但必须把 anchor 从 [16,24) 带到 [32,40)。

自检（通道链不变式：take 的段，其前一段必须 give）：

- 单元件 `a_cut_pass_hands_its_anchor_and_s_prev_across_stages`（`src/model/qwen4/loopq4.rs`
  测试模块）对 flash2/flash3/prod2/prod3 四种真实几何、等宽与随机切分共 ~19.2 万例断言
  不变式（镜像实现全绿，Rust 件随 `cargo test --lib loopq4` 复跑）。
- 实机：§28.5 的 on 臂建图 + 185K needle + 满窗 n=4 即端到端证据。

| stage | [0,8) | [8,16) | [16,24) | [24,32) | [32,40) | [40,48) | [48,56) | [56,64) |
|---|---|---|---|---|---|---|---|---|
| anchor take/give | F/F | F/F | F/**T** | **T/T** | **T**/F | F/F | F/F | F/F |
| s_prev take/give | F/F | F/F | F/F | F/F | F/**T** | **T**/F | F/F | F/F |

### 28.7 pipelined 路与 dataflow 路：通道拷贝补齐（bin-share2.new `abf8aa10`）

跨 stage 通道（anchor、s_prev）此前只有**整步路**搬：`hand_off` / `hand_off_queued`
（`src/model/core/exec.rs`）。另外两条多 stage 执行路漏了：

- **pipelined 路**（`src/model/core/exec/pipe.rs::fill_piped`）：decode 窗 ≥2 组、无
  prefill、未 lend 时，每步按轮在 stage 间推进；`fill_piped` 原先只从上一 stage 的同形
  kept graph 拷 `res_out → res_in`。补上 `aux_out → aux_in`、`aux2_out → aux2_in` 两条
  拷贝后与整步路同构——轮内"后 stage 先填、先读走上一轮值、再重启前 stage"的时序对
  三种 hand-off 同样成立（piece 逐轮 +1 stage 同步推进，buffer 复用点在读取之后）。
- **dataflow 路**（`src/model/core/exec/dataflow.rs`）：mailbox 只运 residual。路本身
  默认 off（`--long-dataflow*`），但对 looped 核直接**否决**（`dataflow_for` 加
  `!is_looped()`），防止将来谁把旗开在生产上读到陈旧 anchor 槽而静默错值。

触发面（为什么此前没炸）：`groups_of(1, 4, 1) = 0` ⇒ 单流 C1 从不进 pipelined 轮；深窗
`lent` ⇒ `can_pipe` 恒假走整步。受影响的是**短窗多流并发档**（C2/C4 浅上下文）——修前
这些档的 mixers 读的是通道槽的**历史值/零值**，第二趟的交叉混合退化，输出仍流畅但数值
不等于整步语义。判别（同二进制、同 env，`LEGION_PIPE_MIN_GROUP` 1 与 4 对跑
`eval/pipeprobe.py`，digest 必须逐序列一致）：**结果（bin-share2.new，08:39/08:42 双臂 boot）**

| 流 | mg1（pipelined） | mg4（整步） | 一致？ |
|---|---|---|---|
| 0 | `045895409770acf6` | `6e05a3e9a51836f0` | 否 |
| 1 | `7ede094ef5bf7533` | `5bf015e343cb7b1f` | 否 |
| 2 | `5e408587662a41b0` | `5e408587662a41b0` | **是** |
| 3 | `43cddf0fabbbe1dc` | `8738c2c1480e5d29` | 否 |

歧义必须诚实记账：**同一 boot 内重探针（mg1-r2）四条全数与首探针不同**（如流 2
`5e408587`→`3170b317`，mg4-r2 同值）——短窗 C4 的行入窗/退窗时机在 boot 内就不稳，
跨 boot 的 mg1 vs mg4 差值里混着"批形改变 greedy 归约"这一合法项，不能直接读成"修后
仍有数值 bug"。stream2 首探针跨 boot 相等是该合法混淆下的唯一正对照。裁决靠 old-binary
臂（`eval/pipeoracle-old.sh`，链内排队）：old mg1 ≠ new mg1 且 stream2 恒同 ⇒ 修复确实
动了 pipelined 数值、剩余差属批形；old mg1 == new mg1 ⇒ 修复未生效，需重查。
两臂 det×3 均 `e523274d…`（单流不进 pipelined 轮，与 §28.5 同值，符合预期）。

---

## 29. q4a3b 的 2 卡冒烟（bin-share.new `72d011d5`，2026-12-07 04:00）

`Q4_CARDS=2 Q4_AUTOSPLIT=1 Q4_SHARE=1 Q4_FUSED=1 eval/q4loop.sh`（sushi/default_t3，无
`--layer-split`）：Design B 在 40 层模型上同样成立，且 T=3 时把**三个 pass 并成一个连续
stage**——`nodes=[0, 8, 0]` 即 3 stage 落位 [0,12)@CUDA0、[12,60)@CUDA1、[60,72)@CUDA0，
别名槽与其 owner 同卡，准入通过。

| 账 | 12-06 旧版 4 卡（`bin-q4loop.new`） | 本次 2 卡（`bin-share.new`） | 判读 |
|---|---|---|---|
| `loop share:` | （无此旗） | `tensors=904 gib=16.19` | 两趟 extra pass 的 backbone 不再复制 |
| expert cache | layers=**72** slots=13227 / 21.80 GiB | layers=**40** slots=3545 / 5.84 GiB | 缓存键=物理层数，税①清账在 q4a3b 账本同样成立 |
| expert_host_mib | 31 104 | **17 280** | 恰为 31104×40/72 —— arena 从"每槽一份"回到"每层一份" |
| stage_mib | — | peak 15293 / 物理 15360（inside） | 无超配 |

冒烟 needle：168 038 token 冷入，wall 727.6 s，答案正确（`41.5 Nm`）。注意
`expert peer fetch: no other stage GPU on this GPU's node` 两条 WARN 是 2 卡形状的
固有告警（同节点没有第二张 stage 卡可借），不是缺陷。

4 卡两工况（qfn 同档 123K/262K + 1M 满窗）见 §29.1（跑完补数）。

### 29.1 4 卡两工况（qfn 同档 262K + 1M 满窗）——进行中（phase2，见 §30.5）

### 30. 修复后复跑与 4 卡首_boot_的两处新账（2026-12-07 上午）

#### 30.1 on2-rerun（bin-share2.new `abf8aa10`，08:45 boot，8096）

- **det×3 = `e523274d…` 与 4sh 双臂逐位相同，warns+errors=0**：整步路的通道交接在修后二进制
  上重新确认；fill_piped 的读侧钳制与否不影响此路（单流 C1 不进 pipelined 轮）。
- **123K 速度 cell 未取到**：`timeout 3000` 恰好用尽——4×138730 冷暖预热的引擎日志显示前两条
  wall 1072/1067 s（`prefill_model_gb_s` ≈ 25），四条串着排完就要 ~4300 s，cell 还没开始跑。
  这是夹具预算问题，不是引擎异常（风暴内同刻小请求 0.2 tok/s 的挤压与 §429 冷风暴账一致）。
  复跑 = phase2 的 `4sh-on3` 臂，预算 6300 s。
- fw 步 rc=3 为 URL 夹具错（打 8090 连接被拒），见 §28.5 注。

#### 30.2 fw 的时长账（为什么两轮都该重划预算）

loop-on 4 卡 NVFP4 形的冷 prefill 引擎总速率 ≈ 130-260 tok/s（138K@~1070 s 与旧臂
138K@~660-770 s 两个口径之间，差别主要是同窗并发数）。4×262144 = 1.048M token ⇒ 纯冷入
**~60-80 分钟**，加 follow-up 轮与 gen 尾 ⇒ `timeout 3300` 必被裁。fw4-rerun（旧二进制，
8096，进行中）预计裁在 ~10:35；容量判定改由 phase2 的 fw4b（新二进制，预算 7200 s）收口，
fw4-rerun 已完成的 warm 条数（`request done prompt_tokens=261889 cached_tokens=0`）仍计入
"无 OOM、能装几条"的观测。

#### 30.3 q4a3b 4 卡 boot 在 warmup panic：`MAX_STAGES` 读侧未钳制

`Q4_AUTOSPLIT=1` 的均衡形给 q4a3b **10 个 stage**（`stages=[0..6,…,66..72]`，18 槽/GPU 的
k=2 两站形），而账本数组是 `[StageTotals; MAX_STAGES=8]`。写侧全部 `s.min(7)` 归并，
唯独 step-timing 日志的读侧 `lm.rs:9847` 按 `0..n_stages` 直读 ⇒ 第一个带 chunk 的 warmup 步
`index out of bounds: the len is 8 but the index is 8`，model worker 猝死，后续请求全 500。
qfn 形 ≤8 站不踩；2 卡 q4a3b 只有 3-5 站也不踩——这就是 2 卡冒烟绿、4 卡首 boot 红的原因。

修复 = 读侧同样钳制（`bin-share3.fix` `58c712f3`，纯记账读路径，不动引擎决策与数值）。
lane 默认开 step-timing（4 卡生产观测要求），所以此雷必须拆在 4 卡 q4a3b 验证之前。

#### 30.4 1M 工况的池子账修正

脚本自注：looped 核 KV 每 token 1.8× ⇒ 1M 流需 **~1.88M 池位**。q4b 首跑沿用了
`Q4_KVHOST=1179648`（生产口粮），池 = 250944 dev + 1179648 host ≈ **1.43M < 1.88M**，
装不下是必然。phase2 改 `Q4_KVHOST=1703936`（45.6 GiB host tier，池 ≈1.96M），RAM 侧
512 GiB 预算内（expert_host 16.9 + host_weights 20 + KV 46 + CC 48 + 页缓存）。

#### 30.5 phase2 队列（`eval/phase2.sh`，FAST 链后自动接，时钟护栏）

1. **q4a2**：q4a3b 262K 工况（det+ladder+fw n=1，bin-share3.fix）。
2. **q4b2**：q4a3b 1M 工况（§30.4 参数，fw n=1×1M，预算 10800 s）。
3. **4sh-on3**：123K C1/C2/C4（bin-share3，预算 6300 s）——§28.7 pipelined 通道的速度证据。
4. **fw4b**：新 boot 4×262144（预算 7200 s）——loop 形满窗容量判定。
5. 挂账不动今日预算：off 臂对照复跑、123K 聚合精扫、精准基线（用户 09:16 指示：先初步通过，
   精准最后）。

#### 30.6 fw4-rerun 提前处决与 CUDA3 容量裁决（10:07，log `legion-4-20261207-093954.log`）

- 该臂（bin-share.new，8096，4×262144）27 条 `cudaMalloc failed` **全部**是 device 3 的
  236.30→237.72 MiB 递增分配，伴随 `ggml_gallocr_reserve_n_impl: failed to allocate CUDA3
  buffer`——即 ggml 为逐轮增大的深窗图形状反复重 reserve 计算缓冲而不可得；每次失败后引擎
  退到 eager，`exec_us≈3.6e6 / steps=2` 连续 26 分钟、0 条请求完成。**裁决：§28.5 的
  "C4 残量挤占 vs 形状装不下"取后者**——CUDA3 双 stage + 28.2 GiB expert cache + KV carve
  之下，4×262K 的 loop-share 形 gather/compute 预算不存在，属容量墙而非瞬态残留。
- 次要污染：conv-disk 与 cells 臂共用（`conv-tier-4sh-on`，persist/ttl 0），该 boot 的 4 条
  calib 全 `CACHED`——"fresh boot 冷容量"前提也不成立。两案并罚：10:07 连 FAST 链一起处决，
  pipeoracle-old 与 4sh-on3/fw4b 精准臂并入挂账（非失败）。
- 4×满窗若将来要过：动容量侧（expert cache 缩比 / KV 设备池再分 / reserve 旋钮），不是重跑能绕。

#### 30.7 phase3 重排（用户 09:16 指示：初步通过优先，16:00 交还）

- `eval/phase3.sh`（10:09 起，pid 3356832）：P1 = q4a3 262K（det+fw n=1，3000s）；
  P2 = q4b3 1M（§30.4 参数，fw n=1，8400s）。ladder/agg/cells/fw4b/pipeoracle-old 全部挂账。
- P1 实测：det3 **DETERMINISM-PASS**（10:11:53，bin-share3.fix 上 q4a3b loop t3 首过）；
- **P1 完全通过（10:30:33，rc=0）**：`FULLWINDOW-PASS 1/1` edge-exact 262144（prompt+gen 边缘严格相等，不差一个字节）；geometry formations=129 vetoes=0；warn=0。P1 提前 ~30 分钟完成，"P1∥P2" 的并行诉求自然消解——P2 已于 10:30 立刻接管 4 卡车道。
- P2 启动证据（log `legion-4-20261207-103040.log`）：`ctx_size=1048576` 成立，`kv_cache_tokens=1954880`（250944 dev + 1703936 host，≥ 1.88M ask，§30.4 修正后的池子账闭环）；det 在 1M 形上再次 PASS；0 条 cudaMalloc；fw n=1×1M 预估 ~4500-5000s（P1 定标：262K+gen 实测 1118s ≈ 235 tok/s），预计 ~12:00 出结果，TMO 8400s 内。
- 2 卡并行车道尝试（`eval/q4loop-2c.sh`，TAG 隔离修复了与 P1 共享 q4loop 记录的竞争）判废：2 卡 lane 的 lane.env 把 ctx 钉在 262144，且引擎拒绝 `--kv-cache-tokens < --ctx-size`；1M 工况在 2 卡只能证容量、跑不完 warm，放弃。
  boot 自述 40→72 slots（t3）、loop share −16.19 GiB、expert cache 16.875 GiB/10240 slots、
  `stage_mib peak=10373`（15360 内）、`cudaMalloc failed`=0；短窗 decode 22.0-22.5 tok/s、
  `decode_model_gb=8.66/step_ms=44.1`（rows=1，Route-2 门控的窗口分解样本已就位）；
  fw 262K prefill ~512 tok/2.05s ≈ 250 tok/s（NVFP4 深窗投送账在案），ETA ~10:30。

#### 30.8 Cat-vLLM #1747 支线核对（10:1x，纯读码，见 docs/ac922-catvllm-1747-notes.md）

- 上游在**加载期把专家权重就地重排为 mma.m8n8k4 fragment 序**并有 AC922 活证实证——
  "落点一"由周级赌注升档为有参考实现的移植；但它是算力侧（全驻 VRAM、≤28K 窗），
  不碰我们的投送侧（host-tier 流式/lend 轮转窗）。QPN 重开按既定门控走：先本机
  窗口分解坐实 61%，再 dev 原型；侧会话简报的 `FP8_BLOCK_128` 系字段名混用（实为
  `SCALE_MXFP4_E8M0_32`），不影响结论。

### 31. 深窗"步计算缓冲墙"定名与旋钮（11:03 尸检，log `legion-4-20261207-103040.log`）

- **P2（q4a3b 1M，无旋钮）判负方式**：非超时——**引擎步死**。calib 到 33.6K 单位即
  `http=500`，引擎自述：`WARN out of VRAM for a step's compute buffer: allocating it in
  unified memory ... stage=4 tokens=512 need_mib=400` → `ERROR batch step failed: out of GPU
  memory on CUDA2: a 512-token step needs a 401 MiB compute buffer and 417 MiB are free with
  the other step graphs dropped; lower --max-batch-tokens`。即 §28 早前"满窗 500 事故=compute
  buffer 溢出走 UM 崩"的同款数学，这次抓到了完整两行因果。
- **墙的精确定义**：NVFP4 loop 形（qfn-t2 / q4a3b-t3 皆然）里，**expert cache 的 fill 吃掉了
  prompt 步的图计算预留**（boot 自述行点名 `--no-expert-cache-fill-prompt-room` 可让回）；
  深窗每增一档形状，gallocr 重 reserve 递增失败（262K 平台在 ~237 MiB；1M 形从 299→367 MiB
  仍在涨），CUDA2/3（6 stage 重载卡）先死。失败本身只降级（eager），**让无可让才步死**。
- **推论修正**：§30.6 "4×满窗要动容量侧"方向对、把手错——不必缩专家缓存命中率，
  先让位 prompt 计算空间即可（flag 语义 = prompt 缓冲溢 host，只伤 prefill 微秒不伤 decode）。
- **验证臂（在跑/排队）**：p3 = qfn loop n=2×262K + 旋钮（boot `legion-4-20261207-110456.log`，
  OOM 行截至 11:27 = 0）；p4 = 同臂 n=4；P5 = q4a3b 1M + 旋钮 + `--max-batch-tokens 4096`
  （`eval/phase5.sh`，fresh conv-tier `conv-tier-q4b5` 保冷）。交还保险：phase5 末尾自动
  `lane.env` 重启生产 + 8090 health。
- lane.env 运维：9 行同值 `LEGION_BIN=bin-wsprod.new` 去重为 1 行（备份 `lane.env.bak-*`），
  指向不变。

#### 31.1 旋钮臂实测（12:0x-12:2x）

- **p3b 复活账（同 boot 重发 stream0）**：`warm 0 ok=True ptok=261660 ttft=1.68`——其中
  261632 tok 命中 conv-tier，**262K 满窗从盘复活首 token 1.7 秒**；boot 全程 0 条 cudaMalloc。
  这条比容量判定更贴生产体感：驱逐-复活的 TTFT 账在 loop+NVFP4 形上成立。
- stream1 的 7.7K 未对齐尾段重算 60.8 s（~126 tok/s，尾部无流水）——conv-tier 块边界与
  8192 段对齐即可消尾账，挂账、非墙。
- P5 预算修正：p3 实测冷 prefill ~145 tok/s（262K/1810s），1M 满窗 warm ≈ 7250s；
  `phase5.sh` 的 `Q4_FW_TMO` 5400→**9300**，p4 时钟护栏（<13:30）使其在 P5 之后自然
  DEFERRED——4×262K 的 n=4 判定转夜间批次，今日以 n=2 实据收口。

#### 31.2 p3b 收口判定（12:56 手动关闭让位 P5）

- **CAPACITY = PASS**：boot 110456 同 boot 双 262K 满窗先后 byte-exact 完成
  （stream0 复活 ttft=1.68s / stream1 冷算 1964.8s），全程 0 条 cudaMalloc、0 步死
  ——`--no-expert-cache-fill-prompt-room` 在 262K loop 形拆墙实锤。
- 未取项：n=2 同窗净 decode 速率（终局窗在 recalibration 尾巴上被预算掐断）；
  转夜间批（`eval/night-q4b.sh` P4 臂）与暖路 ladder。
- 判据文件：`f5/pp3b-verdict.txt`。

#### 31.3 P5 尸检（q4a3b 1M，boot 125310，13:55 收 rc=3）

- **判负原因是 harness 超时，不是引擎墙**：`fullwindow.py` 的单发 urllib 超时
  `AB_TIMEOUT` 缺省 3600s，而 1M 冷 prefill 实测需 ~7250s（145 tok/s 口径）。
  客户端在 12:55 发出、13:55:47 整点掐断；引擎当时刚推到 step=1280（655K tok，
  66%），无一条 ERROR/WARN，`pre_kv_host_gb=7.73`（prompt KV 溢 host 的旋钮语义
  正在工作），重载卡 stage_mib 13916/16384。
- **P2 死点的翻案证据已经拿到**：无旋钮臂 33.6K 步死；带旋钮臂同形状跑到 655K
  仍健康——**步缓冲墙确认拆除**。1M 的 FULLWINDOW-PASS 判定本身待 P5b 重跑收口。
- 外推账：2048 步 × ~3.0s ≈ 6100s 冷 prefill 完成于 boot 后 ~1h45m；1M 窗 decode
  ~12-18 tok/s（256 tok ≈ 20s）；整臂预算 = AB_TIMEOUT 11000 / FW_TMO 13000。
- 末端贴线风险记档：重载卡 stage_mib 线性 ~2.8 MiB/步，外推 2048 步 ≈ 16.1 GiB
  （线 16.4）——P5b 若崩在末端，崩相会是 cudaMalloc 而不是 401/417 步缓冲墙。
- harness 修复：`q4loop.sh` 的 fw 段新增 `AB_TIMEOUT=${Q4_AB_TMO:-3600}` 透传。

### 32. PP-first：q4a3b 深窗 prefill 的瓶颈定性 + 夜间判决计划（2026-12-07 午后）

用户红线：满窗的前提是 **PP 速度和劣化趋势趋近 UD 或理论极限**；未达极限前不推 n≥2 满载
（满载也进不了生产）。故本夜批把"PP 根因"排在"并发甜点"之前，先判 chunk 放大能否收口，
再据 1M n=1 的 VRAM/RAM 分布推甜点位。

- **步墙诊断（P5 boot `legion-4-20261207-125310.log`）**：21 条 `step timing` 全为
  `chunk_tokens=[512]`、`step_ms` 2.2–3.45 s ⇒ **150–230 tok/s**；每步 `model_gb≈52.6 GB`
  ≈ **103 MB/token**。但 `roofline_pct` 仅 1.2–1.7%、`link_gb_s` 4.4–5.0（C2C 远未满）
  ⇒ **不是带宽墙，是步太小、每步全专家扫的摊薄税**（每 token 付一遍全路由）。
- **lend 从未发生**：`grep -ac "lent to a long prompt"` = 0；boot 自述
  `expert cache: long prompts keep... kept_mib=0 need_mib=0`；`veto_shape` 持续。即 §27/§31 的
  lend 路径在这条形上根本没触发 ⇒ `big=false` ⇒ chunk 落 `self.prefill_chunk`。
- **512 的来源链**：`PREFILL_CHUNK=512`（`src/engine/lm.rs:127`），`default_prefill_chunk`
  非 integrated 即 512；gather 路径钳制注释 `lm.rs:10206-10210`；`qwen4.rs:2838` 的 `paged()`
  有 qsa 即 false、Auto 分支要求 `!kv.is_host()` ⇒ 满窗 host-tier KV 必走 gather ⇒
  chunk = prefill_chunk。**要放大只能直接给 `--prefill-chunk`**（Z0 臂即此）。
- **UD 锚点（135551 生产 boot 实测，同机 NVLink2/NUMA 落位）**：冷 208–209K prefill
  **1247–1850 tok/s**（`request done` 的 prefill_seconds 口径）。q4a3b 当前 150–230 ⇒
  差 **~10×**。Z0 判的就是"prefill-chunk 从 512 放大到 8192/12288 能吃掉这个差距的多少"。
- **夜间批 rev3 顺序**（`eval/night-q4b.sh`，`at` 22:15 CST，时钟门控已修：`10#` 十进制 +
  跨午夜 `d>=2200 || d<100`；交还生产恒执行）：
  - **Z0**：q4a3b loop 4 卡、131K n=1 冷，`--prefill-chunk` 阶梯 1024/2048/4096/8192/12288
    （chunk>4096 时 `--max-batch-tokens` 同抬以载得住该 chunk，`MB=$([ $CH -le 4096 ] && echo
    4096 || echo $CH)`），臂后 `rm -rf` 私有 tier 保冷，01:00 截断保护，取 BEST。
  - **A**：1M n=1 冷 probe（`PROBE_CHARS=3300000`，`pplong.py` 单发不做 byte-exact 校准——
    1M 校准需多次 1M post，一夜付不起）@ chunk=$BEST + `mem-p5b.csv` 全程采样（含复活）。
  - **B**：qfn-loop 262K n=1 FULLWINDOW + 采样（06:00–12:00 deadline 门）。
- **验收**：明早读 `f5/summary-night.txt` + `f5/mem-p5b.csv` ⇒ Z0 胜档、1M PP@胜档、n=1 分布
  ⇒ 推断甜点位。**PP 未趋近 UD 前不推 n≥2**。

#### 32.1 生产 4 卡拓扑与 NVLink 取证（pid 4107126，13:56 boot）

- **实际用卡**：`CUDA_VISIBLE_DEVICES=0,1,3,4`，argv `--gpus 4`，bin `bin-wsprod.new`
  （非早前误判的 2670——那是别的 serve 行）。
- **NVLink 岛**：`nvidia-smi topo -m` ⇒ GPU0/1/2 互为 **NV2**（NUMA 0 侧），GPU3/4/5 互为
  **NV2**（NUMA 8 侧），**跨侧 = SYS**（无 NVLink，走 PCIe/C2C）。每卡 6 条 link 全活
  （`nvlink -s` 各 25 GB/s；`nvlink -c` 每 link P2P supported=true）。生产组合 0,1,3,4 =
  **在两岛各取 2 卡**，岛内 NVLink、跨岛 SYS。
- **专家 peer fetch 与岛对齐**：boot 自述 `expert peer fetch device=0↔peer=1 / device=2↔peer=3`
  （逻辑序号）= 物理 (0,1) 与 (3,4) ⇒ **peer 复用恰好落在两个 NVLink 岛内**，`--expert-peer-fetch`
  与拓扑匹配，无需改动。
- **KV host-tier NUMA**：boot 自述 `KV cache ... nodes=[0, 0, 8, 8]` ⇒ stage 0/1 落 NUMA 0、
  stage 2/3 落 NUMA 8，与用卡一致；进程本身 `Cpus_allowed=0-175 / Mems_allowed=0,8,250-255`
  （不全局绑核，靠引擎 per-stage NUMA first-touch）。
- **主数据路仍是 host↔GPU C2C NVLink2**（面板 Host-link tile 即此），引擎实测 decode 期
  `link_gb_s` 中位 14–17、roof 20–33%，C2C 远未顶 ⇒ 带宽充裕，符合"做时空转换"的前提。

### 33 五线对账（2026-12-07 16:2x，全部为 4 卡 0/1/3/4 生产形状，`f5/` 留痕，身份逐 boot 核实）

**线① qfn-nvfp4 262K vs qfn-UD 262K — 有完整数**

- 满窗 C4（n=4，ptok 261636，gen 512）：nvfp4 `f13-nvf.b1-fw` sum_tg **78.5**（19.55-19.71/流）
  vs UD `f13-ud.b1-fw` **91.0**（22.6-22.9/流）⇒ **−13.7%**。
- 短窗聚合 123K：nvfp4 C1/C2/C4 = 29.2/55.9/93.3 vs UD 36.5/67.5/110.6 ⇒ 同向 −12~-20%。
- 满窗几何：nvfp4 **FULLWINDOW-PASS 4/4**（edge-exact）；同 fixture UD 反而 held_edge 3/4
  （`f13-ud` FAIL、`f18-ud` FAIL 3/4）⇒ nvfp4 窗口纪律更好，速度略输。
- UD boot 间摆幅大（91.0 vs 76.0），−13.7% 取同日同 boot 对的 f13 组；跨 boot 区间 −0%~-16%。

**线② qfn-nvfp4-loop 262K vs qfn-nvfp4 — 无有效数（4 卡未跑通）**

- qfn loop（`bin-loopq4 70c53daf`，mlx bundle `default_t2` x2，48→64 slots，210 adapters）：
  4 卡 boot 全部 **stage_mib 23261 MiB > 15360 OVERSHOOT → 进程死**（`summary-lf-loop.txt`），
  五轮 loop-smoke 无一活到 fullwindow。
- 与 q4a3b 的关键差别：sushi bundle（0 adapters、pre-folded）能进 4 卡，mlx+adapter 路不能
  （§24/§26/§28 容量税链）。二选一：sushi 化 qfn bundle，或 Z0 胜档后重估预算。
- **今晚 NIGHT-B（22:15 at#1）是权威尝试**：n=1 满窗 + 分布采样；若过，线② 即有第一组数。

**线③ q4a3b-nvfp4 262K vs qfn-nvfp4 262K — 单流初步反超，并发与 PP 缺口**

- 满窗 C2（n=2，ptok 261631）：q4a3b `q4meas.fw` sum **62.2**（30.75/31.48/流）
  vs qfn-nvfp4 C2 **55.9**（27.9/流）⇒ q4a3b **单流口径 +11.3%**（35B-A3B 激活 3B，窗口内每 token 读字节更少）。
- C4 满窗未测（q4meas 只跑 n=2）；挂账。
- 冷 PP 缺口大：q4a3b 262K 冷 **152-244 tok/s**（`q4meas.fw` cold_pp 397-402 s；P1 log 824 s@201K）
  vs UD 锚 **1247-1850**（§32）；qfn-nvfp4 262K 冷 ~205-230（123K warm 复用后）。
  ⇒ **线③ 的钱在 tg、输在 PP**，Z0 chunk 阶梯正是为它排的。

**线④ q4a3b-nvfp4-loop 262K vs q4a3b-nvfp4 262K — loop 税实测：满窗 tg 减半**

- loop T3（`bin-q4loop.new 3cd6eea7` 12-06 / `bin-share3.fix 58c712f3` 12-07 复现）：
  满窗 n=1-2 decode **16.95-18.17 tok/s**，FULLWINDOW-PASS（edge-exact）+ DETERMINISM-PASS，
  hit_rate 0.995-1.0，stage 峰 14542 MiB 在 15360 内。
- 非 loop 同机满窗 **30.8-31.5 tok/s**（`q4meas.fw`）⇒ **loop×3 深窗 tg ≈ −42%**。
- 归因（§24 机制账）：loop 把 40 层展开成 72 slots，深窗每步专家/路由读量 ×~1.8（72/40），
  叠加深窗 host-tier 流式占比升高；不是 adapter、不是 VRAM 越限。
- 附带：loop C2 满窗曾测过 22.36/22.48（P1 boot 早期 warm，512 chunk 时代）——与 T3 后口径有 boot 间漂移，取 n=1 定档更稳。

**线⑤ q4a3b-nvfp4-loop 1M vs qfn-nvfp4-loop 262K — 两侧皆无数，今晚补**

- 1M：q4b3（10:30）与 q4b5（12:53，+`--no-expert-cache-fill-prompt-room --max-batch 4096`）
  两轮 fullwindow 均 **rc=3 超时**（`q4loop.fw` CALIB-FAILED TimeoutError）；det3 过、热路可用，
  死因与 §32 相同 = 512 chunk 的深窗步进税，非容量（host_gib 45.7、device 250944 都在位）。
- qfn-nvfp4-loop 262K 本身无数（线②）。
- ⇒ **今晚 NIGHT-Z0→A→B**：chunk 阶梯定胜档 → 1M n=1 冷+复活（`f5/mem-p5b.csv` 全程采样）
  → qfn-loop 262K。明早读 `f5/summary-night.txt` 出②⑤终值。

**一句话矩阵**

| 线 | 对比 | 结果 | 状态 |
|---|---|---|---|
| ① | qfn-nvf vs qfn-UD @262K C4 | **78.5 vs 91.0（−13.7%）**，几何 nvfp4 更稳 | 定案 |
| ② | qfn-nvf-loop vs qfn-nvf @262K | loop 4 卡 boot 全灭（OVERSHOOT） | 待 NIGHT-B |
| ③ | q4a3b-nvf vs qfn-nvf @262K | 单流 **+11.3%**（62.2/2 vs 55.9/2）；PP 差 5-8× | C4 待测 |
| ④ | q4a3b-nvf-loop vs q4a3b-nvf @262K | 满窗 tg **17-18 vs 31（−42%）** | 定案 |
| ⑤ | q4a3b-nvf-loop 1M vs ② | 两侧均超时/无数据 | 待 NIGHT-A |

#### 33.1 同五线改按 PP / TG / wall time 三口径（`request done` 原行提取，boot 级对齐）

**冷 prefill（262K 满窗首触，单发无竞争档）**

| 线 | 冷 PP tok/s | 262K 冷算总时长 | 相对 UD |
|---|---|---|---|
| qfn-UD | **1339-1431**（148K 实测外推 262K≈190 s） | ≈3-4 min | 1.0× |
| qfn-nvfp4 | **1461-1574**（同 148K 对位，配对快 8-9%） | ≈3-4 min | **≥1.0×（不打折）** |
| q4a3b-nvfp4 | **389-402**（261631 全冷 673 s） | ≈11.2 min | 3.4-3.7× 慢 |
| q4a3b-nvfp4-loop | **214-241**（全冷 1088-1221 s，两 boot 三点） | ≈18-20 min | 5.5-6.5× 慢 |
| qfn-nvfp4-loop | 无数据（boot 全灭） | — | 待 NIGHT-B |

- 关键更正：**nvfp4 的冷 PP 不比 UD 差**（148K 配对 93.9 vs 103.3 s、101.2 vs 110.4 s）。
  此前"冷 prefill 6.8× 亏"的旧账确系那辆道 `max-batch-tokens 4096` 的形状问题，随 f13 组结案。
- loop 对 PP 另加 **~1.7×** 税（389→233 tok/s 中值），与 tg 税（−42%）同源：72 slots 每步读量 ×1.8。
- 竞争态（同 boot 两条并发冷入）：两组都从 ~95-110 s 劣化到 ~157-165 s（−40%），q4 线未见此悬崖。

**暖满窗 decode（cached≈262K，gen 512）**

| 线 | n | tg/流 | sum_tg |
|---|---|---|---|
| qfn-UD | 4 | 22.6-22.9 | 91.0 |
| qfn-nvfp4 | 4 | 19.6-19.7 | 78.5（**−13.7%**） |
| q4a3b-nvfp4 | 2 | 30.7-31.4 | 62.2（**单流 +34% vs UD@C4**） |
| q4a3b-nvfp4-loop | 1-2 | 17.0-18.2 | —（**−42% vs 非 loop**） |

**单请求 wall（暖满窗 E2E = queue+复用 prefill+512 decode）**

| 线 | wall s | 构成 |
|---|---|---|
| q4a3b-nvfp4 | **16.8-17.0** | tg 主导，最快 |
| qfn-UD | 22.4-22.4 | — |
| qfn-nvfp4 | 26.1 | tg −14% 全映射到 wall（+17%） |
| q4a3b-nvfp4-loop | 28.8-30.7 | tg 税全映射（+28~39% vs 非 loop） |

- 冷入场 wall（首触 262K 单请求）排序与冷 PP 同形：**qfn ≈3-4 min < q4a3b ≈11 min < q4a3b-loop ≈18-20 min**。
- 结论按口径分化：**暖路多轮 agent 场景 q4a3b 赢 wall（−25% vs UD）；冷入场/续写比 qfn 赢 3-6×**。
  loop 在两口径上都是税，除非 NIGHT-Z0 把深窗 chunk 步进税打掉大半。

#### 33.2 q4a3b 冷 PP 慢的定量归因（2026-12-07 17:1x，`request done` 带宽行直读）

**每 token 权重字节（prefill_model_gb ÷ 新 token 数）**

- qfn-nvfp4：10690 GB / 147871 tok = **72.3 MB/tok**（10980/147870 = 74.3，两测一致）
- q4a3b-nvfp4：16283 GB / 201271 tok = **80.9 MB/tok**（5231 GB / 60415 新 tok = 86.6，同量级）

⇒ **字节数几乎相同**。A3B 的激活稀疏省的是 FLOPs，不省权重读——MoE 冷 prefill 每 token
要为 top-k 命中的专家付全量字节，而专家池 q4a3b(52.4 GiB) ≈ qfn(67 GiB)，规模小没有红利。

**送达带宽才是分野**

- qfn-nvfp4 冷 prefill：**110-115 GB/s**（`prefill_model_gb_s`），roof 远超链路 ⇒ 大头由
  VRAM 专家缓存（31.75 GiB、49 层、**profile-trained**）+ peer 承接，host 只补差额。
- q4a3b 冷 prefill：**19.8 GB/s**、`prefill_mem_roofline_pct=2.2`、`prefill_link_gb_s≈0`
  （走的是 UM/统一寻址读，不计链路）——**≈ C2C 实测带宽墙（14-17 GB/s 中位，roof 20-33）**。
  即 q4a3b 的权重流几乎 100% 从 host 挤过一条 C2C 域。

**为什么它驻留不起来（三个配置层自伤，全可修）**

1. `expert cache layers=40 slots=10240 gib=16.875 **profile=None**`——q4loop.sh 的 LEGION_STRIP
   把 `--expert-profile` 剪了（因旧画像属 qfn 专家集），**q4a3b 自己的画像从未训练**。
2. 夜间/白臂全带 `Q4_CTX=1048576` ⇒ KV carve 挤掉专家缓存；262K 生产形状下本可给到 30+ GiB。
3. `--prefill-chunk 512`（§32）：每 micro-pass 固定 gather/launch 税摊在 512 token 上；
   qfn 的同款账由 SS453（micro 1024→4096，storm −56%）付过学费。Z0 阶梯就是它。

**账外佐证**：loop 的 214-241 = 80.9 MB/tok × ×1.8 slots ⇒ 145-175 MB/tok ÷ 19.8 GB/s ≈
**380-480... 实测 214-241 tok/s 对应 ~85 GB/token 有效**——loop 臂还有额外步进税，Z0 一并裁决。

**修复排序（按"不碰质量"的先后来）**

- P-a **驻留**：262K 形状 + 训好的 q4a3b 画像 ⇒ 缓存 16.9→30 GiB 级，host 字节近似减半，
  冷 PP **目标 ×1.8-2.2**（389→700-850 tok/s）。位中性 = 画像只改放置（引擎自述 placement only）。
- P-b **chunk**：Z0 阶梯 1024→12288 找胜档（与 P-a 正交，可叠加）。
- P-c **peer-fetch/双链路**：qfn 已证 storm −34%；q4 臂需确认 `--expert-peer-fetch` 在位（与岛对齐）。
- P-d 深读：若 P-a/P-b 后 roof 仍 <50%，则瓶颈转为 UM 散射读布局，届时才轮到
  fragment-order 重排（§33.2 之外，周级挂账不变）。

**判定**：q4a3b PP 输给 qfn **不是模型规模问题，是驻留配置问题**。字节账（72 vs 81 MB/tok）
注定两者同量级；送达带宽（115 vs 19.8 GB/s）全由缓存形状决定。P-a+P-b 后 262K 冷算
11.2 min → **5-6 min 可及**；再到 UD 的 3-4 min 需要 QPN2 类 kernel 红利，属另一档。

## 34. 生产 NVFP4 定档 STAGE=0：崩溃止血 + §69.16 兑现（2026-12-07 18:49-19:10，4 卡生产）

**触发**：今日生产（f13-nvf 形状，`STAGE=1`+`FUSED=1`）两次 SIGABRT——17:51（pid 519460）与
18:06（pid 672640），dmesg 同指纹 Xid 31 `FAULT_PTE VIRT_READ`，两次都 fault 在
PCI:0004:04:00（GPU0），位置均在 decode 稳态、紧跟 `expert cache ... swaps` 行 ~0.4 s。
这与 §25/§27 的 lend 域完全同型：**生产二进制（`bin-ws.new` a31f20ec，12-05 22:52 构建）早于
F1（d67faf99，12-07 00:41），Tail 洞化 bug 原样在场**；而生产带 `--spec mtp` 与深窗流量，
 lend 真实发生，就是 §27.2 那台"每档都死"的形状。

**止血（配置层，不动码）**：`lane.env` `LEGION_NVFP4_STAGE 1→0`（`CACHE=1`/`FUSED=1` 保留），
18:49 重启（新 boot `legion-4-20261207-184951`，pid 870015）。依据是双重且同向的：

1. §25 崩溃域：`STAGE=0` 的 scaled cache 永不 lend（`experts.rs:54` 文档）， lend 域整体消失；
2. §69.16 三臂：`STAGE=0` 把 hit_rate 从 0.463-0.581 带回 **0.871-0.874**，tg 回到 ud 的
   92-106%，pp 持平（660）——该形状下 staging/借槽交互本身就是命中率病灶。

**门禁（gate.sh stage0-fix，18:50-18:56）**：BIN 哈希对账通过（a31f20ec 在位）；WARN/ERROR=0；
**det×3 同哈希**（`e523274d…` 六题全稳）、acc 6/6、conv-tier sweep stranded=0、
IMG 3/3 单摘要、undecl NODRIFT。非 bitwise 票（env 改执行形状）按三门禁走完。

**已知代价与后手**：`STAGE=0` 砍掉的是冷 prefill 的主把手（§23.3：130K 就地读 ≈158 tok/s 对
staged 770 tok/s 档）。qfn 生产靠 31.75 GiB 训练画像 + peer fetch 承接，qfn 深窗 pp 实测
110-115 GB/s（§33.1）不假——但 **q4a3b 线的 PP 目标（P-a/P-b）不能靠这条形状**，夜批臂走
`ENV:..._STAGE=0` 硬编码同值，两侧可比。**根治 = 把 F1 编进生产二进制**（服务器树
`legion-src-ws`/`src-tier` 均未含 d67faf99；`origin/q4loop` 含）。F1 上线并过
`eval/lend-ladder.sh`（9.5K 夹具 20 s 判生死）后，生产可重开 `STAGE=1` 找回冷 PP 把手；
若 §27.3 的 pp 税（scaled 全 Whole）显著，F2（`staged_over_lent_tail` alias 映射 kept head）
是正解。在那之前生产保持 STAGE=0。

### 34.1 崩溃取证的修正：两次死亡不是同一形状（19:2x，journalctl Xid + 两 boot 日志对账）

- **Boot1（17:51，pid 519460）**：崩溃前 10 行 `expert cache lent`（09:49 起），Xid 31 VA
  `0x7fea_14e00000`——低段，像普通 cudaMalloc 区而非 VMM。
- **Boot2（18:06，pid 672640）**：全 boot **0 行 lend**（`veto_lend=0`、`kv_lent_mib=0`、
  memory plan 无 staged 告警），最后事件 = 10:05:53 conv-tier `hydrated blocks=3251
  tokens=208064` 深窗复活，33 s 后 decode 稳态（rows=1, step_ms≈29）死在 device 1 的
  `cudaStreamSynchronize`；Xid 31 VA `0x45_0fa00000`——VMM 高段，§25.5 的 tiered/staged
  地址指纹。

**读法**：lend 只是 scaled staged 路径的**触发器之一**。Boot2 形状（无 lend、纯 swaps + 复活后
回填）同样死在 `FAULT_PTE VIRT_READ`——即 **STAGE=1 下 scaled 缓存的整条 staged-range 生命周期
（含 swap 回填与 hydrate 后的 refill）都在危险域**，§25 早期"无 lend 即干净"是 loop 臂样本的
幸存者偏差。含义两条：

1. **STAGE=0 是当前最宽的止血面**：`experts.rs:2071` `stages = (!scaled || nvfp4_stage()) && …`
   在 scaled && !stage 下整条 staged 视图路径对生产消失——Boot1、Boot2 两类形状一起规避。
   生产维持 STAGE=0 不变。
2. **F1 验证臂必须双形状**：①§27 的 spread-lend ladder（Tail 洞化，F1 正面靶）；
   ②Boot2 复刻（深窗 hydrate → 稳态 decode ≥60 s，验 F1 之外的 staged 生命周期是否还有雷）。
   两臂全绿才允许生产重开 STAGE=1；②若仍死，挂 F2/更深的 range 生命周期票，生产继续 STAGE=0。

**观察项（本 boot 起）**：`expert cache lent` 行应恒 0（STAGE=0 机制上不可能 lend）；
swaps 速率与 hit_rate 对照 §69.16 预期（0.85+）；若再崩即 FUSED=0 二档对照（mul_mat_id 路径
不读 scale 池，可再剥一层）。

## 35 F1 双形状验证与生产升级预案（2026-12-07 夜，执行中）

**工件**：`bin-ws.f1`（sha `9800f1919a1c…`，服务器 `/data/work/legion`，分支
`f1-cherry` = 6dd2867 + cherry `e39cc01b`/`d67faf99` + tiered_range_base 适配 c6856e6）。
**夹具**：`eval/f1-ladder.sh`（形状①：spread-lend 阶梯 150/470/940/2000/3500 cuts，
判据 = 每档 `lend>0`、`auditwarn=0`、`cudaerr=0`、health 200）；
`eval/f1-hydrate.sh`（形状②：深窗冷入→crowd→revive，post-revive 60 s 稳态 hold，
判据 = health 200 且 `cudaerr=0`）；`eval/f1-relay.sh`（等 PA 交还卡 2/5 后串行跑两臂）。

**升级预案（两臂全绿后，用户点头才执行）**：
1. `lane.env`: `LEGION_NVFP4_STAGE=0→1`（其余不动），备份快照。
2. `bin` 指到 `bin-ws.f1` → `lane.sh 4 restart` → GEOMETRY-PASS + `gate.sh 4 f1-stage1`
   （三门禁：det×3 同哈希 / acc 6/6 / IMG 3/3）。
3. 深窗复测：`eval/fullwindow.py` C2 满窗配对（同 boot ≥3 测丢首取中位），读
   `request done` 的冷 prefill 速率——把手预期：q4a3b 线 §23.3 定价 STAGE=1 冷 PP
   386→770；qfn 线预期冷 PP ≥ 现 STAGE=0 值（110-115 GB/s 口径不变则维持）。
4. boot-archive 留档；观察项改为 `expert cache lent` 行**允许非零**，Xid31 须为零——
   若再崩，回滚 = STAGE=0 重启（一步）。

**判决记录**：（待填：ladder/hydrate 各档 lend、audit、alive 数据与结论）

## 35 F1 双形状门：判生（22:01 CST，bin-ws.f1 `9800f1919a1c`，卡 2/5）

### 35.1 形状① spread-lend ladder（`eval/f1-ladder.sh`，8097，STAGE=1+FUSED=1+LEND_AUDIT=1）

- 五档 needle2（11K/35K/70K/96K/117K，ctx=131072 内）全部 `rc=0 health=200 cudaerr=0`；
- **每档 `expert cache lent` = 3**（§27.2 的 pre-F1 指纹是"过 9.5K 档后 boot 死"——F1 后
  lend 正常发生且不再洞化）；
- `lend audit: unmapped slot ranges ... hits=0`（每档复查一次，共 5 行，全 0 命中）——
  F1 把 scaled 缓存的 Tail 整段 lend 后，staged 视图对 kept slots 的引用清零。
- 一次笔误记录：首跑 BOOT-FAIL 是脚本模型目录写错（`/data/models/LLM` 少了 `legion-models`），
  与引擎无关，已修（两脚本同点）。

### 35.2 形状② boot2 复刻（`eval/f1-hydrate.sh`，自举 STAGE=1 lane）

- 深冷 prompt 117,241 tok（boot2 死前 hydrate 是 208,064，同量级超预算形状）→ chainA 48 s、
  chainB 76 s 冷入；对 chainA 的追问 4 s 走通（tier 读回）；revive 后 **60 s 稳态 decode
  hold 通过**（pre-fix boot2 在同类事件后 33 s 死）。
- `F1-HYDRATE-DONE health=200 hydrate_lines=5 lend_lines=9 cudaerr=0`。

### 35.3 判决与被证伪的旧账

- **F1-GATE-PASS 已写 `f5/F1-GATE-PASS`**。"F1 单独不足以保 STAGE=1"的 §34.1 保守读法，
  在其点名的两个形状上都被推翻：**F1 后 STAGE=1 双形状全绿**。
- 但当晚新增第三种死亡形状，必须记账（boot3 取证见 35.4）——它不推翻 F1 的价值，
  而是推翻"STAGE=0 是安全面"。

### 35.4 boot3（18:49→20:39 CST，pid 870015）：STAGE=0 + FUSED=1 照死

- 生产当时 `LEGION_NVFP4_CACHE=1 STAGE=0 FUSED=1`，`expert fused: a scaled (NVFP4) stack`
  自述行在位（新 boot 已为 0——H1 臂生效）。
- **零 `expert cache lent` 行**、`veto_lend=0`；死亡时刻 12:39:02 UTC 引擎正在跑
  rows=1 稳态 decode（step 3696，step_ms≈29.5，自 10:53 最后一个用户请求后 idle-decode
  巡检流量已跑了 ~105 分钟）——**非 lend、非 hydrate、非深窗**触发。
- Xid 31 `PCI:0004:04:00`= **GPU 0**，VA `0x45_1e400000`——与 boot2 同一 VMM 高段指纹
  （boot2 是 `0x45_0fa00000`）。同 PCI 在 00:01 也死过一次（0004:06=GPU2）。
- **读法修正**：scaled 栈的 VMM 危险域不只在 staged range 生命周期（§34.1 的结论），
  FUSED=1 的**融合专家乘积直接读 scale 池**（VMM 分配）在纯稳态 decode 也会踩；
  STAGE=0 只删掉 staged 视图，删不掉 fused 路径对 scale 池的读。⇒ 生产降级为
  **STAGE=0 + FUSED=0（H1 臂）**：`mul_mat_id` 不碰 scale 池，且 §23.3 实测该位代价≈零
  （冷 PP 787 vs 791 s、det 六题哈希逐位相同）。
- 待办账（挂账，不排队）：a) 融合 kernel 读 scale 池的地址生成审计（0x45 段的映射/释放
  时序 vs 在飞 kernel）；b) F1 上生产后 STAGE=1+FUSED=1 需带 boot3 形状（idle 深 decode
  ≥2 h 巡检流量）复验，而非只过双形状。

## 36. boot3：STAGE=0 + FUSED=1 也死（20:39 CST）——危险域比 §34.1 认定的更宽

**事实**（`logs/legion-4-20261207-184951.log`，pid 870015，18:49 起）：
- 死亡时生产 = **STAGE=0 + FUSED=1**（boot 自述行 `expert fused: a scaled (NVFP4) stack` 在位）；
- 全 boot **0 行 lend**、`veto_lend=0`；最后一个用户请求 18:53，此后 **105 分钟只有面板
  巡检流量**；死在 rows=1 稳态 decode（step 3696、step_ms≈29.5、hit_rate 0.906）；
- Xid31 `PCI:0004:04:00` = **GPU0**，VA `0x45_1e400000`——与 boot2（`0x45_0fa00000`）同一
  VMM 高段指纹；同机 00:01 还死过一次 GPU2（`0004:06:00`, VA `0x4e_…`）。

**推论修正**：
1. **§34.1"STAGE=0 是最宽止血面"被证伪**。STAGE=0 删的是 staged **视图**
   （`experts.rs:2071`），删不掉 scaled 栈在 **FUSED 融合专家乘积里对 scale 池**
   （VMM 映射）的读。boot3 = 零 lend、零 hydrate、纯 idle decode 照死。
2. 三种死亡形状归一：**凡 scaled(NVFP4) 栈 + FUSED=1，稳态即可死**，触发器
   （lend / hydrate / 无）只改概率不改性质。真正的公共分母是 **FUSED 路径对 VMM
   scale 池的地址生成**，不是 staged-range 生命周期本身。
3. **H1 降级臂**（已上线）：`STAGE=0 + FUSED=0`，单变量。§23.3 已为该位定价≈零
   （冷 PP 787 vs 791 s；det 六题哈希与 FUSED=1 逐位相同）。`mul_mat_id` 不读 scale
   池，是三个已知形状 + boot3 形状的全规避面。

**验证状态**：
- **F1 双形状门（21:40-21:59，卡 2/5，bin-ws.f1 `9800f1919a1c`，STAGE=1+FUSED=1）：全绿**。
  形状① 5 档（11K→117K）每档 lend=3、audit `hits=0`×5、health=200、cudaerr=0；
  形状② boot2 复刻（117K 冷入 + tier 复活 + 60 s 稳态 hold）hydrate=5、lend=9、cudaerr=0。
  ⇒ F1 修的是 **Tail 洞化**（§27 正靶），两形状下 STAGE=1 不再是雷。
- **H2 soak（进行中，22:07 起，同 bin）**：boot3 形状复刻——rows=1 短 decode 巡检流 ≥2 h。
  绿 ⇒ FUSED=1 的稳态死亡另有机制（嫌疑降级为"需 >2h 才暴露"或环境性），F1 上生产后
  STAGE=1 冷 PP 把手可谈；红 ⇒ scale 池审计（下条 a）成为 FUSED 重开的硬前置。
- 挂账：a) fused 内核 scale 池寻址 vs VMM map/unmap 时序审计（`STRATA_DECODE_TIMING`
  同款插桩，只读）；b) 00:01 GPU2 那次死因与 17:51/18:07/20:39 对表（若同指纹，则与本
  栈无关的环境变量——ECC/Xid 历史要查 BMC）。

**生产现状（H1）**：`bin-ws.new a31f20ec` + `STAGE=0 FUSED=0`，8090/8077/8080 在位；
三门禁过（det×3 同哈希 `e523274d…`、acc 6/6、IMG 3/3、undecl NODRIFT），boot-archive
`20261207T140342-4c-legionboot20261207T214441`。P-a 画像第 2 轮产物（`21:40`，147,372 B）
将随夜批 Z0/A 臂首次上测。

### 36.1 fused scale 池静态审计（只读，22:2x）：读到的洞与排掉的路

- **scale 池本体**（`experts.rs:2209-2245`）：每层三个 per-kind F32 池 + 一个 FUSED 专用
  `ffn_scales_fused`（`[n_slots+n_expert, 3]`），经 `Context::alloc_tensors(p.buft)` 落在
  **arena buft** 上——即 `cuda.rs` 的 `arena_map/arena_release`（`cuMemMap/cuMemUnmap`）路径。
  这就是 0x45 VMM 高段里"会被 fused 内核读"的东西。
- **池的生命周期只在 boot 期**：分配与 re-plan（`no_vram` 重试）都发生在建缓存时；运行期
  没有任何路径 unmap scale 池——`arena_release` 只随 buffer free。⇒ **排除"池被释放后仍被读"**。
- **运行期唯一的 VMM unmap 面**是 slot 路径：`unback/unback_keep/unback_tail`（`cuda.rs:1482/2856/…`），
  其 SAFETY 注释的前提是"**no kernel reads its slots**——the caller points the layer's table at
  host memory first"。调用方是 `lend_for`（`experts.rs` lend 序列），前置 = `copy_and_wait`
  （repack 的流同步）。**F1 修的 Tail 洞化正是"表指错了未映射槽位"**——形状① audit `hits=0`
  证明修复后 scaled 缓存的 lend 不再留下悬表。
- **但 boot3 零 lend 也死**，这把"表→洞"假设逼到两个残余解释：
  1. **swap 换入换出与 fused 步的表版本**：`swaps=65347` 说明槽表在持续改写；若 fused 内核
     按**旧表项**去读一个 swap 后已 `hole=true` 的槽区间（`unback_keep` 之后、`reback` 之前），
     就是 FAULT_PTE VIRT_READ。**已核实 lend 行是事件级实时打点**（每次 lend = device×N +
     汇总行，F1 ladder 日志 13:45:54/13:46:03 逐事件可见）——boot3 的零 lend 是真零 lend；
     而 hole 只在 lend 时制造，故本解释对 boot3 仅剩"swap 表项 vs 未 hole 的稳定映射"这一
     弱化形态（即下述 3 的新变体），audit 级 H2 复跑仍是有价值的对照。
  2. **arena buffer 运行期释放重映射**：scale 池经 `alloc_tensors(p.buft)` 活在 arena buft 上，
     `arena_release` 随 ggml buffer free 而 `cuMemUnmap+cuMemRelease`。若运行期任何路径
     （graph 重建 / context free / 预算回收）释放了承载池的 arena buffer，而内核仍按旧基址
     读，即 FAULT_PTE——该路径与 lend 无关，可解释 boot3。静态未找到触发者，列为 H2 之后的
     审计对象（`arena_free` 的调用栈 = ggml 侧，需 dyn 记录）。
  3. **非 Legion 因素**：同 PCI 在 00:01（另一 boot、另一栈）也死过；若 H2（同形状 F1 bin）
     绿而生产（H1 FUSED=0）继续死，则要向 BMC/ECC/电源侧查。
- **H1 决策不受影响**：FUSED=0 规避 1 与 2 中所有"scale 池/槽洞被 fused 读"的组合，且 §23.3
  已实测该位代价≈零（det 哈希逐位同、冷 PP 同值）。恢复 FUSED=1 的前置 = H2 绿（≥2 h boot3
  形状）+ 一次 24 h 生产无 Xid31。

## 37. 夜批 Z0/Z1：q4a3b chunk 阶梯 +274%，FUSED=1 冷 PP 定价 2.3×（2026-12-07 22:19-22:46，4 卡，`f5/` 留痕）

**Z0 · `--prefill-chunk` 阶梯（q4a3b loop，85,319 tok 冷入 n=1，bin-share3.fix，profile 已注入）**

| chunk | prefill_s | tok/s | decode_tg | roofline | 备注 |
|---|---|---|---|---|---|
| 512（今日基线） | ~440-640 | 133-193 | ~18 | 1.2-1.7% | 白天实测区间 |
| 1024（boot 221951） | 193.36 | **441.2** | 19.0 | 3.10% | 探针 client_s=200 |
| 2048（boot 222406） | — | 无 done 行 | — | — | 探针 RemoteDisconnected@140s，server 被 shutdown 抢跑（脚本竞态，臂作废） |
| 4096（boot 222713） | 146.65 | **581.8** | 18.1 | 4.09% | formations=6 |
| 8192（boot 223040） | 134.29 | **635.3** | 18.1 | 4.47% | warn=0 |
| 12288（boot 223355） | 134.00 | **636.7** | 18.1 | 4.48% | 与 8192 差 0.2%，饱和 |

- **判决：q4a3b 深窗冷 PP 的把手是 chunk 形状，不是带宽**。512→8192 = **+274%**（165→636 tok/s），8192 后饱和。
  机理与 §33/decode-window-anatomy §37.1 一致：每 chunk 都要重扫全部路由专家，小 chunk 的固定扫描成本
  被步数放大；大 chunk 把同一份专家流读摊到更多 token 上。roofline 全程 ≤4.5%，带宽墙从未逼近。
- **decode_tg 不受 chunk 影响**（18.0-19.0 恒定）——shape 票只动 PP，符合"每步 stage 全部路由专家"的
  decode 侧结构。
- 链内 `pprate()` 全部报 none 的根因：其正则 `[0-9]{6}` 匹配 85319（5 位）失败——**脚本 bug，不影响臂本身**；
  归属脚注：boot 日志不记录 argv 中的 chunk 值，上表按臂启动时刻与 boot 创建时刻配对，
  与 441→582→635→637 的单调性自洽；2048 臂的断连实为上一臂 lane stop 与下一臂 boot 的 launcher 竞态
  （222406 日志里的 `shutting down` 即上一臂留下的），非引擎问题。
  数字以 boot 日志 `request done` 为准，本文表已完成重绑定（各臂 out 的 `up log=` 与 boot 时刻逐一对齐核实）。
- NIGHT-A 正以 chunk 512 跑 1M 臂（BEST 因 pprate bug 没被更新）——**该臂数值仍有效**（1M 冷 + revive 形状本身是我们缺的），
  但"at the winning chunk"没兑现，**明日需补一臂 1M @ chunk 8192**。

**Z1 · FUSED=1 冷 PP 定价（qfn NVFP4，同题 79,256 tok 冷入 cached=0，bin-ws.f1，三臂各 boot，引擎 `request done` 行）**

| 臂 | 形状 | prefill_s | tok/s |
|---|---|---|---|
| S1F1 | STAGE=1 FUSED=1 | **52.25** | **1516.8** |
| S1F0 | STAGE=1 FUSED=0 | 120.85 | 655.8 |
| S0F0 | STAGE=0 FUSED=0（现产 H1） | 123.98 | 639.3 |

- **FUSED=1 的冷 PP 红利实锤 = 2.31×**（52.25 vs 120.85，同 STAGE 对照）；STAGE 位 ≈ 无差（120.85 vs 123.98）。
  三臂 `CUDA error|panicked`=0、queue_ms≈1.3 ms、cached=0，题面一致，数字可直接对表。
- **推论**：H1 止血（FUSED=0）在冷 prefill 上付了 2.3× 的速度税——这是今夜生产慢的一个主要来源；
  止血方向仍对（稳定性优先），但代价此前被 §23.3 的 decode-only 口径低估。
- 这与 §23.3"det 口径 FUSED 代价≈零"不矛盾：那条测的是 decode tg，本条测的是 prefill 融合读路径。
- **安全前置不变**：boot3 死因未排除 fused scale 池读（§36），故 FUSED=1 上生产仍需 H2 绿 + 24h 无 Xid31。
  H2（bin-ws.f1, STAGE=1+FUSED=1+LEND_AUDIT=1, chunk 4096）截至 22:5x 已 req48+ 全绿、lend=0、audit 空。
- 若 H2 绿 + 明晨生产 24h 无 Xid：**生产组合建议 = bin-ws.f1 + STAGE=0(或 1) + FUSED=1 + `--prefill-chunk 8192`（q4a3b lane）**，
  qfn 冷 PP 有望 122s→53s 级别恢复。

**遗留**：z0c2048 臂作废待补（预计介于 441-582 之间，单调性成立即可不补）；pprate 正则待修（`{5,}`）；
NIGHT-A 用的 chunk 未按 winner 上测；`--prefill-chunk 8192` 需过一次三门禁（形状票，greedy 会变）再进生产配置。

## 38. H2 判绿 + 夜批收尾（2026-12-07 23:24-23:25 CST）

- **H2 soak = H2-CLEANED**（23:24:32，bin-ws.f1 `9800f1919a1c`，卡 2/5，:8097，
  STAGE=1 + FUSED=1 + LEND_AUDIT=1，boot 22:07:45→23:24 共 ~77 min、reqs=100 全 200）：
  `lend` 行 3 条、audit `hits=0`、日志内 CUDA error/panic=0；**dmesg 自 20:39 boot3 之后零新增 Xid31**。
- 判读：§36.1 的两个"运行期 fused 读悬映射"解释（swap 换表 / arena buffer 运行期释放）在
  **F1 形状 + 有真实 lend** 的组合下未被触发。注意覆盖面：H2 是短 decode 巡检（128 tok/req），
  每 req 都走冷 prefill 但不长驻，**它不等价于"满窗深行长跑"**；boot3 也是 idle rows=1 时死的，
  所以 H2 的形状对 boot3 是有效对照，但不能替代 24 h 生产观察。
- **恢复 FUSED=1 的门**（§36 前置不变，现已过第一道）：H2 绿 ✓ + 生产（当前 FUSED=0）再走 24 h 无 Xid31。
  第二道在计时（起于 21:44 boot），预计 12-08 21:44 前后合闸；届时若生产侧 FUSED=0 无恙，
  而 H2 侧 FUSED=1 无恙，则"0x45 高段 fused 读"与本机硬件都清白，可把 FUSED=1 + `--prefill-chunk 8192`
  的冷 PP 红利（§37：2.31×）推上生产——**仍需三门禁**（FUSED 位非 bitwise 宣称，走 det/acc/IMG）。
- **夜批链收尾**：23:24:05 handback 主动停 F1 dev lane（等满 20 min 的兜底分支，符合设计）；
  23:25:00 PROD-RESTORED health=200，23:25:00 NIGHT-DONE。链外补测臂 `f5/zq4-safe.sh`
  23:25:07 接管车道，跑 1M 冷入 @ chunk 8192（NIGHT-A 的 512 臂探针被 AB_TIMEOUT 在 1061 s 剪断，
  无 done 行；该臂同时留下一个事实：单条 60 万 token 级冷入 @512 需要 >17 min）。

## 39. LATE 链收官：q4a3b 深窗 chunk-8192 定价 + qfn-loop 满窗 NIGHT-B 结案（2026-12-08 00:40 CST）

- **L1 · q4a3b-loop 深窗冷入 @ chunk 8192**（bin-share3.fix，4 卡，STAGE=1+FUSED=1，
  ctx 1M，log `legion-4-20261207-234023.log`）：**609,626 tok / prefill 871.9 s ≈ 699 tok/s**，
  decode tg 14.27，cudaerr=0。对照 §37 阶梯（85,319 tok：512→133-193 / 4096→582 / 8192→635），
  **窗口从 85K 加深到 610K，chunk-8192 的边际不降反升（635→699）**——chunk 红利随深度单调增强，
  与"每 chunk 重扫专家"的形状归因一致（注意力二次项在 q4a3b 35B 的 KV 体量下尚未吃掉红利）。
  512 臂的旧账同步有了下界：NIGHT-A 探针 @1061 s 被剪断且未完 60 万，即 @512 <575 tok/s，
  **8192 对深窗净赚 ≥ +22%**。口径注意：夹具是 ~61 万 tok（unit×25400），不是字面 1M；
  字面 1M 外推 ≈ 1500 s，在 harness 预算内但未单测。
- **L2F · qfn-loop 262K n=1 满窗（NIGHT-B 结案）**（lane-4sh3-p3，4 卡，log
  `legion-4-20261207-235709.log` + `legion-4-20261208-0037*.log`）：**FULLWINDOW-PASS**——
  `all_held_edge=true, edge_position=262144, finish=length, errors=null, ctok=asked=484`。
  冷入 261,660 tok = 1810 s（144.6 tok/s；这是满窗深度含注意力+深 KV 的完整口径，
  与 §37 的 79K 浅窗 1517 tok/s 不同题）；conv-tier 复活后满窗边缘 decode **tg 16.66**、cudaerr=0、OOM=0。
- **L2 校准 sinkhole（新坑，已钉死）**：loop boot 的模板使缓存夹具 tokenize 出 +29 tok，
  `fullwindow.py` 的 CACHED-STALE 分支把"重校准"实现为整次满窗冷 prefill 当探针——
  每次 probe ≈ 30 min，收敛前会烧小时级。解法 = 向 `f5/fw-calib.json` 注入实测 ptok + `--warm 0`
  跳过验证 post（脚本 `f5/zq4-l2fix.sh`）。**教训：对深窗夹具，校准探针必须走浅窗通道，
  不能用被测窗口本身当测尺**。
- **车道竞态事故（记录，无损害）**：`zq4-safe.sh` 的 BOOT-FAIL 恢复分支与 LATE 链接管车道在
  23:29:30/23:30:16 互踩——safe 的 restore 把 LATE 的 bench boot 踢掉并重启了 8090（新层0整形配置
  `--prefill-slots 2 / --prefill-chunk 4096 / hydrate-gate 5000` 就此上线）。两脚本都带
  "restore-on-fail"，同车道必须串行。**L1 首跑 BOOT-FAIL 的真实原因也是这个竞态 +
  `ENV:LEGION_STRIP` 未加内嵌引号导致 `--spec mtp` 漏进引擎撞 `--loop`**（wprod 的 ENV 词是
  eval 进 arm 文件的，值含空格必须 `"ENV:X=\"a b\""`，既有 q4loop.sh 早已这么写）——修后一次过。
- **生产组合建议（更新 §38 版）**：
  - q4a3b lane：`--prefill-chunk 8192 --max-batch-tokens 8192`（§37+§39 双深度坐实；形状票，
    上产前过三门禁 det×3+acc+IMG）。
  - qfn lane：等 FUSED=1 解禁（12-08 21:44 第二道门合闸，H2 已过第一道），届时
    FUSED=1 + chunk 8192 组合一次三门禁、一次 boot 完成。
- **夜批总账至此闭环**：Z0 阶梯 / Z1 fused 定价 / NIGHT-A 下界 / NIGHT-B(L2F) 满窗 /
  H2 soak 全绿，生产 00:40:08 交还 health=200。晨检项不变：8090 速率带、boot-archive、
  journalctl 无新 Xid31、`eval/gate.sh 4 "morning-check"`。

## §40 · 五臂满窗矩阵（edge5，2026-12-08 凌晨，4卡 G0/1/3/4，chunk8192，bin-share3.fix）

单一工装 `eval/edge5.py`：1-tok 冷探（真实 prompt_tokens + 冷 PP wall）→ 同窗 warm 边缘 post（ask≤1536，边缘 tg）。全部同 boot、同夹具、同字节对。

| 臂 | 窗口 | ptok | 冷 PP wall | 冷 PP tok/s | 边缘 tg |
|---|---|---|---|---|---|
| qfn UD (Q4_K_XL) | 262K | 261,489 | 180.84 s | **1446.0** | **32.51** |
| qfn NVFP4 | 262K | 261,489 | 408.68 s | **639.8** | **29.90** |
| qfn NVFP4-loop(t2) | 262K | 261,489 | 594.99 s | **439.5** | **15.98** |
| q4a3b NVFP4 | 262K | 261,459 | 178.15 s | **1467.6** | **44.17** |
| q4a3b NVFP4-loop(t3) | 262K | 261,459 | 416.45 s | **627.8** | **17.91** |
| q4a3b NVFP4-loop(t3) | **1M 满窗** | 1,045,760 | 2411.55 s | **433.6** | **10.63** |

### 逐项判定（用户 5 项目标）

1. **qfn nvfp4 262K vs UD**：边缘 tg 29.90 vs 32.51（**−8%**，收敛良好）；冷 PP 639.8 vs 1446.0（**2.26× 税**）。tg 侧符合"NVFP4 在 sm70 反量化付字节不付算力"预期；PP 侧与 §37 Z1 的 FUSED=0 2.31× 税自洽——残余差距在就地分层读路径，不是量化本身（fused 不解决 prefill 的证据见本文 1011 行附近姊妹线对照）。判定：**tg 达标；PP 待 FUSED=1 上产 + host-tier 读路径把手**。
2. **qfn loop(t2) vs nvfp4**：PP 比 0.687（理论 1/2，实测优于理论——loop 复用段命中前缀缓存摊薄）；tg 比 0.534（理论 ≈1/2 扣 KV/host 税）。判定：**loop 税与 depth=2 机制一致，无异常**。
3. **q4a3b nvfp4 262K vs qfn nvfp4 262K**：PP **+130%**、tg **+48%**，全面快于 qfn。判定：**"更小激活应更快"成立**；此前 PP 慢的观感源于旧车道 max-batch-tokens=4096 形状（未裁决旧账 719 vs 106 s 即此因），非模型。
4. **q4a3b loop(t3) vs nvfp4**：PP 比 0.428（≈1/3 加摊薄）；tg 比 0.405（<1/3，depth=3 的 KV+host 读税重于 t2）。判定：**与循环深度机制吻合**。
5. **q4a3b loop 1M vs qfn loop 262K**：1M 真满窗（1,045,760 tok = 99.73%）**跑通且冷速不退化**（433.6 vs 439.5，−1.3% 噪声带）；边缘 tg 10.63 vs 15.98（−33%，4× 上下文的注意力/KV 流读摊薄）。判定：**1M 满窗可用，深窗速率单调平缓无 cliff**。

### 附注

- 早期 qfn_nvfp4/qfn_ud 两条 169,664-tok 记录（夹具比例修正前）已被同 key 覆盖，以本表为准。
- qfn_loop 首跑 rc=143（boot 后 ~4 min 外部 SIGTERM，疑车道竞争）；队尾重测正常完成。qfn_loop_1m 超时间预算主动跳过（不在 5 项目标内）。
- 形状：生产 H1（FUSED=0/STAGE=0）+ `--prefill-slots 2 --prefill-chunk 8192 --long-micro-per-stage 0`；队列 03:10 自动 restore 生产，health=200。
- 下一步把手（按性价比）：FUSED=1 上产（门已合）→ q4 chunk8192 生产配对 → rider/lend 轮转窗修复（聚合乘算唯一把手）。

### §40.1 · item1 残余 PP 税结案（roof 算术）

以每 token 权重流口径核对：qfn NVF 深窗 prefill ≈144.6 MB/tok（既有实测），UD ≈24-30 MB/tok。
- NVF：639.8 tok/s ⇒ 每 token 1.563 ms ⇒ 有效读带宽 ≈ **92.5 GB/s**
- UD：1446.0 tok/s ⇒ 每 token 0.692 ms ⇒ 有效读带宽 ≈ **35-43 GB/s**（按 24-30 MB 带宽区间）

PP 差距 2.26× < 字节比 4.8-6×，即 **NVF 读路径的带宽效率已是 UD 的 ~2.2×**，贴着 host 读 roof；
残余差距是每 token 字节账（量化密度×激活专家数），不是实现缺陷。翻案仅剩两条：
减少每 token 读量（trim/profile 命中率，配置级）或 fragment-order 重排 pack + 原生 fp4 解码（周级挂账，既有裁决不变）。
**item1 判定升级为：tg −8% 达标 + PP 达当前字节账 roof，结案。**

## §41 · 极限轮：配置级把手全部用尽后的理论最优矩阵（edge5 queue2/3，03:17-04:58）

把手审计（`bin-share3.fix serve --help`）后确认 §40 基线轮仍有三个配置级未压：
① 基线 q4/qfn-loop 臂 `--max-batch-tokens 4096` 把 chunk8192 钳回 4096 步；
② FUSED=1 从未进满窗矩阵（§37 只在 130K 验过）；
③ expert-profile 从未与 262K 冷满窗配对。新增 7 臂（同工装同夹具、同 boot 配对）：

| 臂 | 窗口 | 冷 PP wall | 冷 PP tok/s | 边缘 ctok/wall | 边缘 tg |
|---|---|---|---|---|---|
| qfn_nvfp4_f1 (FUSED=1) | 262K | 408.82 s | 639.6 | 655/21.92 | 29.88 |
| q4_nvfp4_8k | 262K | **156.62 s** | **1669.4** | 685/15.55 | 44.05 |
| qfn_loop_8k | 262K | **510.51 s** | **512.2** | 655/40.99 | 15.98 |
| q4_loop_8k | 262K | **377.97 s** | **691.7** | 685/38.30 | 17.88 |
| q4_loop_1m8k (micro4096) | 1M | 2411.26 s | 433.7 | 1536/144.44 | 10.63 |
| qfn_nvfp4_prof (8k+profile) | 262K | **375.99 s** | **695.5** | 655/21.55 | **30.40** |
| qfn_loop_prof (8k+profile) | 262K | **459.66 s** | **569.1** | 655/41.06 | 15.95 |

### 三条裁决

1. **`--max-batch-tokens 8192`（去夹钳）纯增益**：冷 PP q4_nvfp4 +13.8%、q4_loop +10.2%、qfn_loop +16.5%，**边缘 tg 全部持平**（±0.2%）。大步只修冷 prefill，无 decode 代价。1M 深度下 micro 调度已非矛盾（1m8k vs 1m：2411.26 vs 2411.55，持平）。
2. **FUSED=1 在 262K 满窗零增益**（639.6 vs 639.8 tok/s、29.88 vs 29.90 tg，配对差<0.1%）。§37 "融合算子不解决 prefill"的结论在满窗下坐实：残余 PP 税不在算子层，在**就地分层读路径**（每 token 字节账）。
3. **expert-profile 双向有效**（qfn 系首次配对）：非loop 臂 PP +8.7%/tg +1.7%，loop 臂（对 8k）PP +11.1%/tg 持平。命中率把手在深窗冷入同样成立。

### 五项的最终判定（极限形状 = chunk8192 + max-batch8192 + profile）

| # | 对比 | 冷 PP | 边缘 tg | 判定 |
|---|---|---|---|---|
| 1 | qfn nvfp4 262K vs UD | 695.5 vs 1446.0（**2.08×**，从 2.26× 收窄） | **30.40 vs 32.51（−6.5%）** | tg 收敛至 −6.5%；PP 贴字节账 roof（§40.1），配置级把手已尽 |
| 2 | qfn loop(t2) vs nvfp4 | 569.1/695.5=**0.818** | 15.95/30.40=**0.525** | 优于 depth=2 理论（0.5），复用段吃前缀缓存；结案 |
| 3 | q4a3b nvfp4 vs qfn nvfp4 | **1669.4 vs 695.5（+140%）** | **44.05 vs 30.40（+45%）** | 小模型全面更快；"q4 PP 慢"悬案确证为旧 4096 夹钳形状 |
| 4 | q4a3b loop(t3) vs nvfp4 | 691.7/1669.4=**0.414** | 17.88/44.05=**0.406** | ≈1/3 理论加摊薄；结案 |
| 5 | q4a3b loop 1M vs qfn loop 262K | 433.7 vs 569.1（**−24%**，4× 上下文） | 10.63 vs 15.95（−33%） | 1M 真满窗（99.73%）可用、速率单调平缓无 cliff；结案 |

### 生产动作

- 04:58 队列自动 restore 的生产 boot（pid 3128423）**已带 max-batch 8192 + expert-profile**，与本轮裁决一致；残余项 `--prefill-chunk 4096→8192` 建议下次计划内重启时合入（§40/§41 的 8k 臂两者同开，chunk 单独贡献未拆，预期不劣）。
- 剩余把手全部越出配置级：FUSED 已排除（本轮）；下一步只有 ① rider/lend 轮转窗修复（聚合乘算，二开）、② fragment-order 重排 pack + 原生 fp4 解码（周级、动字节布局）、③ 1011 记录的 host-tier 读路径改造。

## §42 · MTP 极限轮（queue4/5，05:03-05:33）：长上下文草稿增益与两条机制边界

基线轮/极限轮所有臂均 strip 掉 `--spec`。本轮把 MTP 加回深窗满窗形状（`--spec mtp --spec-depth-stop 0`，引擎默认无深度闸；生产历史 65536 是"长上下文无增益"观感来源）：

| 臂 | 冷 PP tok/s | 边缘 tg | Δ vs 极限形状同臂 |
|---|---|---|---|
| qfn_nvfp4_mtp（4096批+MTP） | 706.2 | **31.73** | tg **+6.1%**（29.90→31.73） |
| qfn_nvfp4_final（8k+profile+MTP 全叠） | 706.3 | **31.72** | tg **+6.3%**（29.85→31.72；probe 370.23 s / PP 706.3 t/s） |
| qfn UD（对照，无 MTP 形） | 1446.0 | 32.51 | — |
| q4_nvfp4_mtp | — | — | **引擎 500**：`missing tensor blk.40.hc_attn_down.weight` + residency/profile panic |
| qfn_loop_mtp / q4_loop_mtp | — | — | **boot 硬拒**：`--loop with --spec mtp: the MTP head is numbered past the backbone's layers, which the loop's extra slots move is not supported` |

### 三条裁决

1. **MTP 在 262K 深窗确有增益（+6.1~6.3% tg）**："长上下文 MTP 无增益"是 `--spec-depth-stop 65536` 的配置级误判，非机制结论。全把手叠加后 **qfn NVFP4 边缘 tg 31.72 vs UD 32.46 = −2.3%**（两数同 boot 配对，见 §43 表），item1 的 tg 账基本清零。
2. **loop × MTP = 引擎机制边界**（明确报错，非调参可得）：MTP 头编号在 backbone 之上，loop 的 extra slots 会移动层区间。**items 2/4/5 的理论极限 = 无 MTP 形**，已定档；loop 臂的 tg 比（0.525 / 0.406）即该机制组合的天花板。
3. **q4 MTP 头为旧合并命名**：`hc_attn_down_inject (8192,260)` = down (8192,256) ⊕ inject (8192,4) 按列拼接；引擎期望分离张量（qfn 头形状 320=256+4+64? 见下注）。Q8_0 块沿连续维、列切不跨块 ⇒ **可无损离线拆分重导出**（数值逐位不变）。item3/4 的 +4~6% tg 潜力挂在此件上。

注：qfn 头 `hc_attn_down=(10240,320)`、`hc_attn_inject=(10240,4)`——同为合并/分离两种导出代际；q4 侧还差 down 列数（256 vs 320）是 hidden 差异（2048 vs 2560），拆分时按 (8192,256)+(8192,4) 出件后需实测引擎接受形状。

## §43 · q4 MTP 分列头件验证与 q4+MTP 引擎级结案（queue6/7/8/9，05:40-06:09）

§42 判定的"q4 MTP 头 = 旧合并命名"已按无损列切出件并实测。三条结论：

**1. 分列件本身正确、且被引擎接受**

- 出件：`mtp-Qwen4-35B-A3B-split-Q8_0.gguf`（2,006,806,112 B）。做法 = 只重建张量信息表（`hc_*_down_inject (8192,260)` → `hc_*_down (8192,256)` ⊕ `hc_*_inject (8192,4)`，Q8_0 块沿连续维、列切不跨块），KV 段与数据段逐字节原样拷贝；逐切片校验 PASS。
- boot：不再报 `missing tensor blk.40.hc_attn_down.weight`；GEOMETRY-PASS、health 200。
- 冷 prefill：**157.58 s / 1659.2 tok/s**（split_g 臂 152.62 s / 1713.2），与无 MTP 的 q4_nvfp4_8k（156.62/1669.4）持平 ⇒ 挂 MTP 草案头不伤 PP。

**2. 但 decode 第一步即 500，q4+MTP = 引擎级不兼容（本线程内不可解）**

- panic 点固定：`src/model/qwen4.rs:2392`（`qsa_select_chunked` 里 `inp.pool_cells` 空 → get_rows index 0 越界）。
- 三臂交叉排除变量：① `--qsa-topk-ggml` 探针臂（split_g，绕 own-top_k 分支）同一行 panic；② **8K 浅窗同样 500**（对照：无 MTP 的 q4_nvfp4@8K 正常，tg 58.88）⇒ 非深窗/chunked 专属，是 q4+MTP 通病；③ 进程退出时再炸 `residency/profile.rs:105`（`len is 10496 but the index is 17922`；10496 = 41 层 × 256 专家 = backbone 表尺寸，17922 越出 ⇒ MTP 头的路由被计入专家表索引而表按 backbone 建）。
- 机制读：`chunks_step_scores` 判定走 chunked 打分要求 step token ≥ QSA_SCORE_CHUNK(4096)，但 verify 步的 draft 行索引落在 indexer 池元数据未建形的位置；qfn 头（hidden 2560、320 列 down、含 mixers 的导出代际）走的是另一条建形路径。姊妹 qfn 线 MTP 正常、q4 线头件即使命名正确也在两处索引上穿帮 ⇒ **需要引擎侧修 MTP-head 的 QSA/profile 索引，不是权重件、不是调参**。
- 附带发现：lane 基线 argv 自带 qfn 的 `expert-profile-legion.bin`（49 层表），给 q4 挂错 profile 会在**加载期**即 abort（np 臂实证）——q4 臂必须显式覆盖 profile 路径，已在 boot 脚本固化。

**3. 五项终表（极限形态定档；tg 取 edge5.json 配对边缘值）**

| # | 对比（4卡 G0/1/3/4，chunk8192+max-batch8192+profile，262K） | 冷 PP tok/s | 边缘 tg tok/s | 判定 |
|---|---|---|---|---|
| 1 | qfn nvfp4(final=MTP) vs UD | 706.3 vs 1446.0（**2.05×**） | **31.72 vs 32.46（−2.3%）** | tg 账清零；PP 贴字节账 roof（§40.1），配置级把手用尽 |
| 2 | qfn loop vs qfn nvfp4（同无 MTP 形；loop×MTP 引擎硬拒） | 568.9 vs 695.5 = **0.818** | 15.93 vs 30.35 = **0.525** | 优于 depth=2 理论 0.5；结案 |
| 3 | q4 nvfp4 vs qfn nvfp4 | **1669.4 vs 706.3（+136%）** | **43.99 vs 31.72（+39%）** | 小模型全面更快；q4 的 MTP 增益被引擎级 500 挡住（本节），无 MTP 形即其极限 |
| 4 | q4 loop vs q4 nvfp4（同无 MTP 形） | 691.7/1669.4 = **0.414** | 17.86/43.99 = **0.406** | ≈1/3 理论加摊薄；结案 |
| 5 | q4 loop 1M(真满窗 99.73%) vs qfn loop 262K | 433.7 vs 512.2（**−15%**, 4× 上下文） | 10.63 vs 15.96（−33%） | 1M 可用、无 cliff；结案 |

### 挂账更新

- **q4+MTP**：从"缺正确导出件"改判为"引擎缺陷"（qwen4.rs QSA-chunked × MTP-head 索引、residency/profile.rs 层数×专家表）。修复属引擎二开，判 3-5 天级（与 lend 轮转窗同量级），收益预期 item3 tg +4~6%；暂低于轮转窗票的优先级。
- qfn 线生产形态建议合入：`--spec-depth-stop 0`（深窗 +6.2% tg 免费）、`--prefill-chunk 8192`（§40/§41 与 MTP 无冲突）、expert-profile 保持。

---

## §44 · loop 极限形复核（queue12，06:35-07:37）与五项终表 v2

queue12 给三个 loop 臂统一补挂 `--expert-profile` + `LEGION_MAX_BATCH=8192`（真 loop+极限配置形），
并结案 §41 遗留的"loop 臂命名"疑点。生产在 07:37 自动 restore（health 200）。

**1. 命名疑点结案：`qfn_loop_prof` 一直是真 loop 臂**

- boot.sh 里该臂 EXTRA = `--loop …/default_t2 --loop-depth 2 --expert-profile …`，loop 与 profile 同在；
  §41 曾担心"只见 --expert-profile 未见 --loop"是对脚本片段的误读。
- 两次同形测量：§41 `qfn_loop_prof` 459.66 s / 570.3 / tg 15.95；queue12 `qfn_loop_8kp`
  452.51 s / 579.3 / tg 16.09 —— 差 1.6%，属 boot 内抖动，极限值取新测。

**2. profile 对 loop 臂的边际（同形配对）**

- qfn loop：513.5（8k 无 prof）→ **579.3**（8k+prof）PP **+12.8%**；tg 15.98 → 16.09（+0.7%）。
- q4 loop 262K：693.6 → **694.9** PP +0.2%；tg 17.89 → **17.93**。
- q4 loop 1M：434.9 → **435.2** PP +0.1%；tg 10.63 → **10.64**。
- 读解：qfn loop 的画像红利大（loop 复用层少→画像命中面集中）；q4 loop 几乎吃不到
  （default_t3 的循环段本就近乎全热）。profile 在 loop×非loop 全部线上不为负 ⇒ 保持默认挂载。

**3. UD 把手审计结案（queue11 数据并入）**

- `qfn_ud_prof` 1452.8 / tg 32.46 ≈ `qfn_ud` 1449.6 / 32.51 ⇒ **expert-profile 对 UD 零增益**
  （UD 的 host 专家读账小，画像无处发挥）。
- `qfn_ud_mtp` 1428.3 / 31.86 ⇒ **UD+MTP 微负**（−1.7% tg、−1.5% PP）：UD 的每 token 计算已足够密，
  verify 行数 ×2 的代价盖过草稿收益。
- ⇒ **UD 极限形 = 裸基线**（1449.6 / 32.51），无配置把手可再榨；nvfp4 的 item1 比率
  （PP 0.49×、tg −1.1%）为两栈各自极限之间的终差。

**4. 五项终表 v2（全部取极限形；4卡 G0/1/3/4，chunk8192+max-batch8192+profile）**

| # | 对比 | 冷 PP tok/s | 边缘 tg tok/s | 终判 |
|---|---|---|---|---|
| 1 | qfn nvfp4(final=MTP) vs qfn UD | **708.1 vs 1449.6（2.05×）** | **31.77 vs 32.51（−2.3%）** | nvfp4 速度账收敛于 −2.3%；余量全在 sm70 反量化税（§40.1），非配置可动 |
| 2 | qfn loop vs qfn nvfp4（同无 MTP 形） | 579.3 vs 697.2 = **0.831** | 16.09 vs 30.39 = **0.529** | loop 税 = 每窗多算的共享段摊薄后 ≈ 1/2；优于 depth=2 朴素理论 |
| 3 | q4 nvfp4 vs qfn nvfp4 | **1673.8 vs 708.1（+136%）** | **44.05 vs 31.77（+39%）** | q4 的 MTP 路被引擎级 500 挡死（§43），无 MTP 即其极限 |
| 4 | q4 loop vs q4 nvfp4（同无 MTP 形） | 694.9 vs 1673.8 = **0.415** | 17.93 vs 44.05 = **0.407** | t3 循环形 ≈ 1/3 计算摊薄，与 loop-depth 3 吻合 |
| 5 | q4 loop 1M(真满窗 99.73%) vs qfn loop 262K | 435.2 vs 579.3 = **0.751** | 10.64 vs 16.09 = **0.661** | 4× 上下文仅 −25%/−34%，无 cliff；1M 档可用于生产长尾 |

注（相对 §43 v1 的修正）：item2 分母从"无 prof 的 nvfp4_prof 旧值"统一到 profile 极限形
（0.818→0.831、0.525→0.529）；item5 对比臂从 qfn_loop_8k（无 prof）换成 qfn_loop_8kp，
−15%→**−25%** PP（此前把 profile 增益错记到了非 loop 侧）。其余不变。

### 挂账（不变项略）
- rider/lend 轮转窗（聚合乘算的唯一结构性把手，3-5 天）。
- q4+MTP 引擎修复（qwen4.rs:2392 + profile.rs 表尺寸，3-5 天，item3 tg 预期 +4~6%）。
- fragment-order 重排 pack × QPN（上游 in-place 先例已见 Cat-vLLM #1747，属周级、动权重布局，暂缓）。
