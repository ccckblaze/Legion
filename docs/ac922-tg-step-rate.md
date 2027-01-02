
### 臂序定稿（04:20Z）：现役=no-peer 基线，peer 臂待切
- 复核：现役 argv `/tmp/argv-prod-1231b.nul`（89 项）**不含**
  `--prefill-peer-stage`（03:40Z 更正段把 90 项的 `argv-prod-peer.nul`
  误当成现役，作废）。boot 日志 grep peer=0 与之一致。
- 因此 03:34 的 26K 冷 prompt 基线 = **no-peer 臂**：
  wall=49.7 s、prefill 49.6 s / 5 steps、link 965.9 GB
  （37.3 MB/tok）、link 19.5 GB/s（单卡 C2C 50 GB/s 满标的 39%）。
- with-peer 臂 = `argv-prod-peer.nul` + `start-prod-peer.sh` 已备好；
  A/B 判据：同 26K 夹具 link GB/s 应从 19.5 → 接近双入口，
  wall 应显著下降；boot 日志应出现 `prefill peer staging`
  （lm.rs stage_peers，配对=同 NUMA 岛首对：0↔1、3↔4，GPU2/5 无配对仅 warn）。
- 已启用项不变：--experts cache、heat-pass-cap 1、expert-profile、
  prefill-ring 3、long-dataflow-peer（decode 侧，与 prefill staging 不同机制）。

### Peer 臂 A/B 裁决（04:55Z，boot 2542717，`--prefill-peer-stage`）
- 配对全部同岛：0↔1←2、3↔4←5（boot 日志 `prefill peer staging`，两轮重复打印为 warmup+serve）。
- 同 26K 冷夹具（prompt_tok=25922，max_tokens=8）：
  - no-peer 基线（03:34）：wall=49.7 s、link 965.9 GB=37.3 MB/tok、19.5 GB/s。
  - peer 探针#1：wall=36.4 s、link 1102.1 GB=42.5 MB/tok、25.6 GB/s（probe 窗内）。
  - peer 探针#2：wall=45.0 s、link 893.4 GB=34.5 MB/tok、20.8 GB/s。
  - 并发两发（24883/23845 tok）：wall 36.8/35.1 s、26.1/25.3 GB/s。
- 判读：每 token 专家字节量基本不变（34.5-42.5 vs 37.3 MB/tok）——peer staging 不减少搬运量，
  只是给同岛对增加第二入口、提高并行度；wall 收益 -9%~-27%，link 峰值 19.5→26.1 GB/s，
  仍仅为单卡 NVLink2(50 GB/s) 的 52%、对级双入口(100 GB/s) 的 26%。**等待串行化，非字节带宽饱和**。
- 结论：保留 peer 臂（正向且无副作用），但主杠杆仍是**降低每 token 字节量**
  （prefill 期热专家驻留/不逐换出），即把 decode 的 hit_rate≈0.988 量级推向 prefill。

### 对口径的更正（针对 27 日"链路打满"调研）
- `link` 计数器=**host→GPU 的 NVLink2 bridge（C2C）字节**，满标 50 GB/s/卡；
  不是两岛间 PCIe 4.0 x16（那是 GPU↔GPU SYS 路径，prefill 专家流不走它）。
- "23.1 GB/s ≈ PCIe 25 已打满"不成立：23-26 GB/s = 单卡 C2C 的 46-52%，
  SM 14-19% + 设备读 28 GB/s 同向证明是**喂料等待**而非管道饱和。
- 三点叠加定性修正为：**专家缓存换入换出 × PP 分阶段步数放大 × host 入口等待串行化**；
  "跨岛链路"应替换为"每卡 host 入口利用率低"。
- 重复搬运结论保留成立（prefill 37 MB/tok vs decode 近零流，命中率差 ~80×），
  这仍是机制问题而非硬件极限，与参考矩阵 ~2 万 t/s PP 的可达性一致。

### 下一臂（排队）
- 更正：`fill_per_step` 非 CLI 参数，是环境变量 `LEGION_DEBUG_RAM_FILL_LAYERS`
  （src/residency/experts.rs:2778，默认 RAM_FILL_LAYERS=8，src/residency/experts.rs:6687）：
  RAM 回填线程每步执行的计划层数。调大=每步搬运更激进、等待更少但可能挤占 decode；调小反之。
  这是"回填 per-step 预算"的第一单变量位：在 peer 臂上 A/B `LEGION_DEBUG_RAM_FILL_LAYERS=16`。
- `--expert-split-misses`（需要 miss 分布 JSON）、`--expert-swaps-device`：次优先，待 fill 位裁决后再评估。

### fill16 单变量 A/B（05:05Z，boot 2626472 = peer 臂 + `LEGION_DEBUG_RAM_FILL_LAYERS=16`）
- 单变量：仅 RAM 回填层数 8→16，argv 与 peer 臂一致（含 `--prefill-peer-stage`）。
- 同 26K 冷夹具（prompt_tok=25922，max_tokens=8）四针：
  - no-peer 基线：wall 49.7 s / 19.5 GB/s
  - peer：wall 36.4 / 45.0 s，probe-窗 25.6 / 20.8 GB/s
  - peer+fill16：wall **34.5 / 31.7 s**，probe-窗 30.4 / 10.8 GB/s
- 判读：两针 wall 均优于 peer 臂（-5%~-8% vs peer，-30%~-36% vs no-peer 基线）。
  第二针 link 10.8 GB/s 低是因为该探针 5 steps/71.8 GB/step——回填预算变大后
  更多专家在更早的 step 完成搬运，单步字节下降、探针窗内均值被摊薄；
  因此 wall 才是主判据，link GB/s 在 fill 变化时不可跨臂直接比。
- 待观察：fill16 是否在 decode 侧挤占（回填线程占用更多层→与 decode 争 host 入口）。
  判据 = decode_GBps（基线 1.19-1.25）与 agg（基线 31-59）。

### fill16 观察窗判定（05:35Z，boot 2626472，33 分钟）
- decode 未挤占：dec_GBps 1.43（no-peer 基线 1.19-1.25）；tok_s p50=36.9、agg 峰 71.6、freeze 2/62。
- 裁决：**fill16 保留**，进入下一单变量位 fill32（同夹具双针 + 挤占判据同前）。

### fill32 臂裁决（05:40Z，boot 2714883）
- 同夹具有效针 1 发：wall=34.2 s / 26.8 GB/s（另一针命中前缀缓存，prompt 未失效但 0 步，弃）。
- 对比 fill16 双针 34.5 / 31.7 s：**持平**，回填预算收益在 16 层饱和；32 层无额外收益且回填线程占用更高。
- 定型配置 = **peer + fill16**（`--prefill-peer-stage` + `LEGION_DEBUG_RAM_FILL_LAYERS=16`），
  现役 boot pid 2716553（05:39:29Z），argv=argv-prod-peer.nul，env=env-prod-fill16.nul。
- 累计收益（同 26K 冷夹具 wall）：no-peer/fill8 49.7 s → peer 36.4-45.0 s → peer+fill16 31.7-34.5 s，
  **-31%~-36%**；每 token 专家字节未变，机制=同岛第二入口 + 每步回填层数翻倍，缓解等待串行化。

### 深窗（100K）A/B：`--long-pipeline-micro 3072 → 4096` 判负（07:05Z）
- 夹具：`/tmp/probe-deep.py`，9670 词 ≈ 100K token，随机种子（全冷 prompt），单探针串行、针间 45 s。
- fill16 keeper（boot 2731987，m=3072）：首针 104.5 MB/tok（专家缓存冷启动税），稳态两针 **33.99 / 34.04 MB/tok**，wall 124.3 / 133.5 s。
- mic4096（boot 2748570，m=4096，其余同 keeper）：干净 4 针 **33.8 / 47.6 / 51.7 / 39.3 MB/tok**，wall 130.4 / 156.6 / 189.6 / 150.1 s。
- 判读：静态模型（`docs/ac922-pp-scheduling-static.md` §1/§2）预测 m 放大应使字节 ∝1/m（−25%）；
  实测最优针 33.8 ≈ 基线 34.0，**收益为零**。根因：专家缓存被借出时
  `Worker::long_micro_cap`（#1216，src/engine/lm.rs:14379）按借出后剩余 VRAM 重算 micro 上限，
  `--long-pipeline-micro` 只是**上限**而非实际值 ⇒ m=4096 被借出预算截回 3072 档。
  早高峰真实流量同时抬高后几针（回填带宽争用），使 mic4096 更无优势。
- 裁决：**keeper 维持 peer + fill16（m=3072）**。放大 micro 这条路需先解决借出预算截断，
  属于代码票而非配置票。

### 生产中断事件（07:08Z，非本轮配置所致）
- 07:07:55 切回 keeper 起新 boot：`ggml_cuda_init: failed to initialize CUDA: initialization error`，
  `6 GPUs asked for, 0 found`，进程退出；07:08:29 重试同错。两次 `nvidia-smi` 均正常枚举 8 卡、显存已清空（内置卡各 1 MiB）。
- 同机另有他线程进程持有 GPU fd：pid 543529（legion，占外置 GPU3/4 共 61 GB）、pid 1414359（python3.11）。
  本轮**未 kill 任何他人进程**（dev 车道与外置卡归其它线程）。
- 定性更正（07:12Z，已修复）：**不是硬件/驱动故障**。根因是 `/tmp/env-prod-fill16.nul`
  被一次对二进制 nul 文件误用文本 `grep -v` 写坏（内容只剩警告行 + FILL_LAYERS，
  丢失 `CUDA_VISIBLE_DEVICES` 与 API key）⇒ `env -i` 起进程 `cuInit` 返回 3
  （initialization error）。裸 env 与修复后的 env 对照实验证实：修复后 cuInit=0、6 卡可见，
  keeper 第三次拉起 HEALTH-OK（boot 2780996，07:11:51Z）。
- 教训：nul 分隔的 argv/env 文件一律用字节级工具（python/tr 输出侧重定向）编辑，禁止 grep 直改。

### bump-0102 部署与深窗基线更新（2027-01-02 00:50 本地）
- 上游合入：eel/main@4370ea4f，含 #1530（long-prompt VRAM fit）、#1528（step room from expert cache）、
  #1533（KV-tail keep）、#807/#781。`json_body` 冲突按上游目录形态解决（弃我方单文件，commit b7012fec）。
  首编译失败两处已修：E0761（同名模块文件冲突残留）与安装缺执行位。产物 `bin-0102/legion`。
- 生产切换：boot 2850069 停止 → 新 boot **pid 2985457**（:8090，起 2027-01-01T16:50:34Z），
  日志 `legion-6-20270101-165034-fill16.log`，脚本 `start-prod-0102.sh` + `/tmp/argv-prod-0102.nul`
  （由 argv-prod-0101.nul 字节级等长替换 bin-0101→bin-0102），HEALTH-OK 80 s。keeper 配置不变：
  groups 6 + peer-stage + fill16 + micro 3072 + conv-disk-gib 512（锁定）。
- 冒烟：greedy 正文+reasoning 正常，空文本 part 接受正常。
- 深窗探针（`/tmp/probe-deep.py 2985457 9700 qwen3.8-flash-next-test`，100K 冷 prompt）：
  **wall 100.5 s** 对 上一 keeper（bin-0101）124.3–133.5 s，**−20%**；
  MB/tok **34.03** ≈ 基线 34.0（每 token 字节不变）；链路 35.0 GB/s 对 26.2–28.1；pf_steps 8。
- 判读：#1528/#1530 的收益来自步形让路（同字节更快排空），不是搬运削减——与"字节×遍数×等待"
  模型中"等待"项一致。**新 keeper 基线 = bin-0102：深窗 wall 100.5 s / 34.0 MB/tok**。
  原始结果存 `/tmp/prodbase-0102.txt`；采样器与 `/tmp/{diag0101,delta0101,snap-now}.py` 已指向 2985457。

### 暖路每轮税实测（bin-0102，`/tmp/probe-warm.py`，100K 前缀 + 每轮追加 ~3.1K token，5 轮，日志 `/tmp/warm-0102-1.log`）
- turn0（冷 100K）：wall 98.7 s / pf 96.6 s / 8 步 / 34.1 MB/tok —— 与 keeper 基线一致（100.5 s / 34.0）。
- 暖轮（cached≈97%，尾部 3.1-3.2K token，max_tokens=8）：
  - 单步轮（turn 1/3/4）：wall 9.0-9.6 s，**pf_sec 7.4-7.5 s**（1 步）；
  - 双/三步轮（turn 2/5）：wall 16.9-17.0 s，**pf_sec 14.7-15.5 s**（2-3 步）。
- 判读：暖路成本 ≈ **每 prefill 步 ~7.4 s 的固定税**，与尾部 token 数弱相关（3.1K token 本身按 420 tok/s 只需 ~7 s 的字节量，
  但单步与双步之差恰为一个 7.4 s，说明尾部被截成 2-3 步时成本按步数线性叠加）。
  这解释了"纯 TG 短输出请求 wall time 也高"：8-token 输出的 wall 由 7-15 s 的复活/回填/截断步主导，而非 decode。
- 与 bin-0101 暖路 p50=4.2 s / p90=13.8 s（579 token 尾）对照：尾部放大 5.4× 后单步税 4.2→7.4 s，
  增量方向与"每步 ~2-3 s 的 token 相关项 + ~5 s 的每轮固定项"拟合一致；**固定项（revive 唤醒 + 前缀状态重验）仍是主靶**。
- 步数抖动（同一夹具 1 步 vs 2-3 步交替）提示尾部截断受 `--long-lent-step-cap 16384` 之外的动态预算（借出截断）影响，
  与 mic4096 臂判负的 `long_micro_cap` 截断同源。P0-2（decode 节拍 + prefill 预算交错）仍是正解，但先做 revive 固定项分解更有性价比。

### 每轮税的字节分解（同批 request-done 日志，boot 2985457，id 7-12）
- **hydrate_ms=0 / preempt_ms=0 / queue_ms≤25 ms**：revive 磁盘读、KV 抢占、HTTP 排队全部排除——此前"revive 固定税"假设**不成立**。
- 冷轮（id 7）：prefill_model_gb 3689.9 / 8 步 = **461 GB/步**，link 35.4 GB/s，97.5 s。
- 暖单步轮（id 8/10/11）：prefill_model_gb **148.0-148.2 GB / 1 步**，link ~18.3-18.5 GB/s，pf 7.8-8.4 s。
- 暖双步轮（id 9/12）：**296.6-321.2 GB / 2-3 步**，link ~18.5-18.7 GB/s，pf 15.7-15.8 s。
- 判读：每轮税 = **尾部单步要扫的离散专家字节**（3145 token 尾 × 10 专家/token ≈ 触达全专家集的 ~1/3，148 GB），
  按链路速率摊出来即 7.4 s；双步轮就是两遍这个集合。它不是状态复活、不是排队、不是 KV——**是 prefill 的专家字节，每步一份**。
- 口径修正：boot A 的"暖路 4.2 s 税"与本次 7.4 s 差在尾长（579 vs 3145 token 的离散专家覆盖不同）；
  同一结论：暖轮成本 ∝ 每步触达专家数 × 每专家字节 ÷ 链路速率，与尾部 token 数只在覆盖饱和前相关。
- 因此可行把手排序更新：① **暖轮驻留**——turn 间 20 s 空闲里 fill16 回填 13.7 ms 即完成，但回填只补 16 层；
  48 层全量回填未跑（`IDLE_REFILL_AFTER=5s` 后为何未补满 48 层需核）；若空闲窗能把离散专家补回 VRAM，
  暖轮字节可从 148 GB 掉到个位数 GB（decode hit 98.8% 即证据）——**这可能比 P0-2 更便宜**。
  ② P0-2 交错不减少总字节，只把它摊进 decode 空档（改善并发下的 ITL，不改善单流 wall）。
  ③ 跨岛就近 staging（P2-1）把 18.5 GB/s 提到岛内带宽，是乘数项。
- 机制已核（2027-01-02 第二轮，代码 = b7012fec）：
  - `LEGION_DEBUG_RAM_FILL_LAYERS=16` 是**每步回填层数预算**（`fill_per_step`，src/residency/experts.rs:2816），不是覆盖上限；
    多步可累积补满。默认 `RAM_FILL_LAYERS=8`（:6911）。
  - restore（长 prompt 结束）在后台跑 refill 线程 + host tier 的 `plan_ram_fill`：按热度把该层最热专家规划回借出槽，
    之后每步 `copy_planned` 至多 16 层×48 专家（`3×RAM_FILL_BATCH`，:6216）持续回填——**restore 之后的回填是渐进的，20 s 空闲 ≈ 数十步机会，但只在有步可跑时推进**（fill 线程独立推进批，见下）。
  - 空闲回填门 `refill_pending = lent.is_none() && restoring.is_some()`（src/engine/lm.rs:12034，src/residency/experts.rs:5407-5409）：
    **引擎 idle 5 s 后跑 `refill_experts()` 把 restore 剩余层补满**——这解释了探针 turn1-5 每轮 restore 都发生、
    且 warm 轮 pf_sec 稳定（回填不是没跑，而是每轮 prompt 开始时还没补完）。
  - gap 伪影修正：warm2 探针 gap=15/45 s 两针 wall 0.2 s 是**重复内容命中 prefix/state 缓存**（同种子尾部），
    不是空闲回填收益的直接证据；真实流量每轮内容有变（本 boot 暖轮 cached≈97% 但 pf 7.8-15.8 s），
    不能拿 0.2 s 当结论。有效证据仍是 boot A/B 的"暖轮 pf_sec ≈ 每步 7.4 s × 步数"。
  - 因此把手修正为：**缩短"restore→补满"的收敛时间**（idle refill 已有 5 s 门 + 每步 16 层预算；
    agent 追问间隔 < refill 收敛时间的轮，仍付部分专家流的税）。可选实验：`LEGION_DEBUG_RAM_FILL_LAYERS` 上调
    （32/48）在 dev 侧看冷启动与回填带宽争用；生产侧属观察项。
    另立观察项：暖轮 hit 前的 `refill pending` 时长分布（需 diag 脚本加 `refill_backlog` 计数）。

### §11.11 空闲回填收敛裁决（warm4 小尾臂 + warm3 大尾臂，boot 2985457，2027-01-02 18:05Z 起）

**裁决交接遗留的唯一问题：延长请求间空闲能否压暖轮每步专家流。结论——判负。**

**夹具**：冷 100K 基座（同 §11.9）+ 每轮**唯一**尾部（消除 §11.9 的同种子前缀伪影）。
小尾臂 warm4（尾 3.1K token / 579 词，gap 20/60/180 s），大尾臂 warm3（尾 62K token / 3000 词，gap 20/60/120/180 s）。

| 臂 | gap_s | pf_sec | pf_steps | 每步 GB | link GB/s | refilled-while-idle |
|---|---|---|---|---|---|---|
| warm4 小尾 | 20 | 24.8 | 3 | 152 | 18.8 | 0 |
| warm4 小尾 | 60 | 33.7 | 4 | 142 | 17.2 | 0 |
| warm4 小尾 | 180 | 25.1 | 3 | 153 | 18.8 | 0 |
| warm3 大尾 | 20 | 86.6 | 6 | 364 | 25.2 | 0 |
| warm3 大尾 | 60 | 87.2 | 6 | 373 | 25.9 | 0 |
| warm3 大尾 | 120 | 87.9 | 6 | 365 | 25.6 | 0 |
| warm3 大尾 | 180 | 87.0 | 6 | 366 | 25.8 | 0 |

**三条独立证据**：
1. **平坦性**：小尾臂 20 s→180 s、大尾臂 20 s→180 s 的 pf_sec 与每步字节量均无趋势性下降。
   若是"回填收敛未走完"，180 s（≫ restore 启动 13.8 ms + 每步 16 层预算推进窗）应收敛到接近 decode 的个位 GB/步，实测 0 变化。
2. **兜底门结构性不可达**：`"expert cache refilled while idle"`（src/engine/lm.rs:12071）本 boot 累计 grep=0。
   worker 在 `busy` 判定里把 `refill_pending` 计入非空闲（src/engine/lm.rs:14168-14169：`self.lent || ... experts().is_some_and(|x| x.is_lent() || x.refill_pending())`），
   restore 后的空档引擎继续步进消费、从不 block 进 `recv_idle`（src/engine/lm.rs:12034 的 `!self.lent && refill_pending()` 门）——
   `IDLE_REFILL_AFTER=5 s` 兜底 refill 在本 6 卡 PP 形态**永不触发**。这是机制票（需改门/改 busy 判定），非配置票。
3. **覆盖度数学**：暖轮每步字节 ≈ 每步 token × 34 MB/token（§2 冷轮标定），与尾部是否新内容、与空闲时长无关——
   前缀缓存只免 token 的**重复计算**，不免每步 prefill 对**离散专家全集**的驻留扫描（48 层 × top-k 随机集 > VRAM 驻留窗 fill16）。
   小尾 3.1K → 152 GB/步，大尾 62K → 364 GB/步，差异只在每步 token 数，不在收敛。

**把手重排（替换 §11.9 末段"缩短 refill 收敛"项）**：
- ~~缩短 restore→补满收敛 / 上调 RAM_FILL_LAYERS 催回填~~：**无效**——瓶颈不是收敛速度，是单步工作集 > 驻留窗 + 兜底门不可达。
- ① **prefill 专家亲和分块**（chunk 内路由局部性，把每步触达集从全集压到子集）：正对覆盖度数学，唯一能降"每步字节"的把手，需上游机制票。
  上界存疑：合成词表尾触达全域，真实 agent 尾（代码/工具输出）路由有局部性 ⇒ **先量化真实流量的尾长-专家命中分布**再决定立项。
- ② **P2-1 跨岛就近 staging**：link 17-19 GB/s（暖）/ 25-26 GB/s（大尾）远低于单卡 C2C 50 GB/s 满标（§11 peer 臂口径），
  是纯乘数项（字节不变、时间缩短），且无需改驻留预算——**当前性价比最高的可动把手**。
- ③ **空闲兜底门修复**（新立小票）：让 restore 后 refill_pending 期间引擎可进 recv_idle 或在步间补满，
  使 5 s 兜底路径在本形态可达——本身不减每步全域扫描，但配合 ①/② 能让补上的驻留真正跨轮留存。优先级低于 ①②。
- 观察项关闭：`refill_backlog` 计数不再必要——已证 refill 与暖轮成本无关。

### §11.12 真实流量尾长分布与暖轮税标定（12 个 boot 日志合并，n_warm=1487 / n_cold=110，prompt≥50K）

**真实 agent 尾部远比合成探针短**（`request done` 的 prompt_tokens−cached_tokens）：
- 暖请求尾长 p50=**564 tok** / p90=2532 / max=9478；冷请求尾长 p50=73K。
- 暖轮 pf_sec p50=**3.5 s** / p90=10.9 s——与 boot A 的"4.2 s 税"一致，合成 3.1K 尾探针（7.4 s/步）高估了典型轮。
- 尾长→pf_sec 分桶（2K 宽）：≤2K n=1251 **p50=2.6 s**；2-4K n=199 p50=10.7 s；4-6K n=25 p50=12.7 s；6-8K n=9 p50=15.1 s。
- 解读：≤2K 尾多数一步过（每步全域扫描 ~48-148 GB @ 18.5 GB/s = 2.6-8 s）；2K+ 尾被 `--max-batch-tokens 4096` 截成多步、每步再付一遍全域扫描——**步数是税的乘数**，与 §11.9 每步平坦结论一致。
- 对把手①（亲和分块）的上界估计：若分块把每步触达集从全域压到该步 token 实际路由集，
  小尾（564 tok × 10 专家 = 5.6K 采样，去重后 ≪ 48层×全集）受益最大——暖轮中位 3.5 s 可趋近 decode 级个位数 GB/步；
  但真实路由去重集仍需实测（合成词表尾=全域触达是上界伪影）。冷轮（尾 73K）字节由 token 数主导，受益有限。
- 对把手②（P2-1/链路利用率）：暖轮 link 18.5 GB/s vs 冷轮 25-27 GB/s vs 单卡 C2C 50 满标——暖轮串行化更重（步少、每步同步等全域搬运），链路乘数项对所有尾长等比生效。

### §11.13 ring 深度臂判废与 profile 口径修正（boot 3019725 系，18:21-18:39Z）

**ring8 A/B 臂判废（VRAM 预算冲突）**：`--prefill-ring 8` 启动即
`cudaMalloc failed: out of memory`（device 5/0 连 step compute buffer 都放不下，spill 到 unified 后 CUDA error 终止）。
原因：staging ring 每深度需 3 kind 缓冲（src/residency/policy.rs `auto_keep_carved`：`bufs = ring.max(2)`，
`Staging::with_plan` 要求 need.len()==3×ring），ring8 的每卡 staging 吃掉了 fill16/lend 后仅存的 ~4.3 GB 空闲。
ring6 同理风险高未再试。**ring 深度不是本形态的可行把手**（与冷轮 link 27.9 GB/s 未打满不矛盾——深环需 VRAM 腾挪，腾挪源本身就是 warm 税的一部分）。
- 顺带处置：一次失败 boot 遗留的 gdb 附加会话（inferior 指向已死进程）占用调试面，已 kill；
  现役 boot 3019725 = 正确 argv（/tmp/argv-prod-0102.nul，ring3）+ fill16 env，health 200（b7012fec）。

**profile 口径修正（影响把手①估算）**：`/data/work/expert-profile-legion.bin`（STRP v1，49 层×512 专家）
尾部 table 是**全局排名序号**（每对恰出现 1 次，值 0..25087，sum=314,691,328≈n²/2），**不是路由访问计数**——
按 Poisson 覆盖度模型代入均匀假设：K=1024 token/步即触达 97.6% 集合 ⇒ **亲和分块收益上界≈0**；
真实收益取决于路由偏斜度（代码/工具尾的 hot-set 集中性），现有遥测无法给出。
⇒ 把手①立项前置条件：**per-step distinct-experts 遥测**（上游小票）或离线 logits dump 估真实尾的路由覆盖，
在此之前 §11.12 的"上界存疑"维持存疑，不拿排名表冒充直方图。

**驻留有效性的新证据（修正 §11.11 表述）**：暖轮 152 GB/步 ÷ 冷轮同 token 数外推 ~427 GB/步 = **35.6%**——
fill16 的 16 层驻留确实免掉了约 2/3 全域扫描字节；暖轮税 = **未驻留 32 层的每步流**。
与 §11.11 互补：回填有效但只覆盖 1/3 层；扩驻留层数撞 VRAM 预算（本节 ring 臂同因）。
剩余字节杠杆只剩路由局部性（①，待遥测）与链路/并行乘数（②③）。

### §11.14 并发-decode 交叉 wall 表（历史 boot 离线重放，2027-01-02）

方法：`/tmp/conc3.py`（py3.6 兼容修复版；旧 conc2.py 因 `fromisoformat` 在 py3.6 不存在且旧日志无 `id=` 字段，事件全部被吞——这就是"bug"的根因）。对每个 ≥50K prompt 请求，取 decode 区间 `[T-prefill_seconds, T]`，在 decode 起点采样并发 decode 流数，统计该请求自身的 wall/单流 decode 速率。三个大流量 boot（cap8192 系，warm=cached≥95%）：

**单流 decode 速率 p50（tok/s）与聚合估计（rate×conc）**

| boot | conc=1 | conc=2 | conc=3 | conc=4 | conc=5 | conc=6 |
|---|---|---|---|---|---|---|
| 1230-092228 (n=1986) | 14.6 | 21.2→42 | 24.4→73 | 19.8→79 | 16.9→85 | — |
| 1231-234507 (n=1340) | 40.0 | 34.8→70 | 27.5→82 | — | — | — |
| 1228-181938 (n=2077) | 39.8 | 28.3→57 | 23.0→69 | 18.3→73 | 14.8→74 | 13.2→79 |
| 1229-235311 (n=1347) | 21.8 | 28.2→56 | 23.7→71 | 21.9→88 | 12.6→63 | 16.7→100 |

**核心读数**

1. **聚合上限 ~70-100 tok/s 封顶，与卡数非线性**：1228 boot 从 conc=2 起聚合卡在 57→79（2→6 流只 +39%），单流从 39.8 塌到 13.2（-67%）。这是"每步一采样"的时隙共享指纹，非带宽饱和（decode roof 同期 24-39%）。
2. **单流不是被硬件榨干**：conc=1 时 warm p50 可到 39.8-40.0（1231/1228 boot），证明 V100×6 在暖态撑得起 ~40 tok/s 单流；并发下塌到 13 是**调度串行车位**，不是 roofline。当前生产（§11.13 boot）单流深窗 9-17，低于此历史 best-in-class，说明当前配置还有额外税（候选：fill16 未开、revive 定时器、#592 草稿宽度）。
3. **wall p90 尾巴由冷流决定**：冷流（warm=c）wall p50 130-480s，其在场时同深度 warm 流速率下降 ~25-40%（1228 boot conc=3：w 23.0 vs c 13.8）。冷 prefill 期间的专家换入是暖流减速的主要伴随项。
4. **对调度策略的含义**：聚合曲线在 conc≈3-4 后进入平台（每加一流边际聚合 +≤10 tok/s，单流 -15-20%），意味着**并发超过 3-4 深流对总 wall time 的边际收益趋零、对单请求 p90 是净伤害**。最优区= 2-4 个深 decode 流并转，第 5 流起应排队而非并发——这正是"深度准入"票的量化依据。

**新 boot 基线针（3019725，19:01Z）**：62,178 tok 冷探针 wall 69.7s / pf 67.8s / 6 步 /
2192 GB 专家流 = **35.26 MB/tok**（§11.11 线性模型预测区间内），link 32.4 GB/s（高于历史冷轮均值 25-27，
P2-1 peer-stage 生效方向），无 OOM/回归。暖轮针待早高峰真实尾样本，不注入合成暖流量。

### §11.15 新 boot 基线针与暖轮税尾长曲线（boot 3019725，19:01-19:04Z）

冷针：62K 合成冷请求 pf 82.2 s / 5 步 / **34.9 MB/tok**、link 32.4 GB/s——与 §11.12 冷轮 34 MB/tok
线性模型及历史 boot 完全吻合，boot 3019725 无回归。

暖针（同前缀 62K 二问，cached=62208）：尾仅 **33 token**，pf **0.2 s**、**0 expert GB**、单步。
对照 §11.12 真实流量分桶（尾 564 tok→3.5 s；2-4K→10.7 s），暖轮税对尾长呈**强非线性**：
≈33 tok 尾几乎零税，564 tok 起每 2K 尾多付 ~8-10 s（= 多出的全域扫描遍数 × 每遍 48-148 GB ÷ 链路 18-32 GB/s）。
⇒ 暖轮税不是常数，而是 `f(尾长超一步预算的溢出遍数)`。把手优先级维持：
减每遍字节（路由局部性，待遥测）> 减遍数（一步容量/浅化分块）> 链路乘数（P2-1）。

## §12 挂账票据（只立文档票，未立项代码）

- **T-12.1 per-step distinct-experts 遥测**（把手①前置）：现 STRP profile 是排名表非直方图（§11.13），
  亲和分块的收益上界无法在不执行模型的前提下估计。需要引擎在每个 prompt/decode step 记录
  touched_experts / distinct_experts 两个 counter（低成本，step 级聚合）。收益判据：若暖轮每步 distinct
  专家 ≪ 全域，则路由分块/驻留聚焦有正收益；否则把手①永久出局。上游小票体量。
- **T-12.2 #598 resume-prefix 保护适配**：上游 merge 的 resume 后 prefix-cache 保护，激活条件
  `stages==2/tp_pair` 或 `stages==1+host tier`；我们 6 卡 PP（stages=6, 无 tp_pair）+ `--kv-host-tokens`
  形态不自动命中。需评估把 host tier 判据扩展为 `kv_host_tier_tokens>0`，命中后暖轮免一遍 KV 重验。
  预期吃掉暖轮 3.5-4.2 s 税里"状态重验"那一段。
  → **2027-01-02 已裁决**：选方向 b（自有票组合），a 暂缓跟踪上游；静态审计发现 idle-refill
  触发器结构性失效（本节 §13.2），b-1 升为最小改动首选。决策与规格见 §13。
- **T-12.3 rider/lend 合并窗**：聚合 70-100 封顶、单流 40→13 的时隙共享指纹（§11.14）指向解码步
  采样串行。方向是让多流的 decode step 在同一 engine step 内合并（batch 内 rider 挂主 step），
  把聚合从 +39% 推向乘算。结构性改动，风险高，先等 T-12.2/T-12.4 的浅层收益落地再评估。
- **T-12.4 深度准入（depth admission）**：§11.14 定量依据——深 decode 流 >3-4 时边际聚合 ≤10 tok/s
  且单流 -15~20%、p90 净伤害。草案：引擎侧按 `running_deep_streams` 做准入，超过阈值 K 的新深请求
  排队而非入场；K 由 VRAM/上下文预算推导（可测量最大深窗×数量承载力，见 12-27 用户口径），不做固定值。

### §11.16 夜间整窗看护与早高峰确认（boot 3019725，18:42Z–01:09Z）

整夜看护（delta0101 循环 + 6×45min 阻塞轮询）结论：
- **稳定性**：12.5 h 全程 0 `out of memory`/0 panic，boot 3019725 无中断；fill16+ring3 形态在带真实流量下稳态成立。
- **夜间真实流量质量**（21:20–23:18Z 窗，n=65：56 暖/9 冷）：warm wall p50 **16.5 s**、warm pf p50 **2.67 s**
  （历史 best-in-class 档，对照 §11.12 全库 p50 3.5 s）、单流 decode p50 **39.3 tok/s**、queue p50 7.8 ms。
  冷针 p50 pf 83.5 s 与线性模型吻合。⇒ 新 boot 在轻载下已同时命中冷/暖/decode 三条基线，无回归。
- **早高峰缺样**：08:00–09:09 CST 窗口 n=0（周六），无高峰样本；聚合乘算与深度准入的现场验证顺延到下一个工作日早峰。
- 挂起验证位：工作日早峰用 /tmp/peak0102.py 复跑同窗口口径即可直接对比。

## §13 T-12.2 决策简报与 T-12.4 规格 v0（2027-01-02，无卡静态裁决）

### 13.1 暖轮税三次表述的调和（`1fa345ed` → `89d209f7` → §11.15）

- `1fa345ed`（01:19）称税"revive/resume 主导（~7.4 s/步）"；`89d209f7`（01:22）随后以
  boot 2985457 的 request-done 字段（`hydrate_ms=0 / preempt_ms=0 / queue_ms≤25 ms`，字段由
  `4c7eb035` 发射）**自我否定**：revive 磁盘读、KV 抢占、HTTP 排队全部排除。
- 统一模型（与 §11.15 暖针一致）：**暖轮税 = 尾段每步触达的 distinct 专家字节 ÷ 跨岛链路速率**。
  33-token 尾 0.2 s/0 GB（覆盖未溢出）；3145-token 尾 148 GB/步 ÷ 18.5 GB/s ≈ 7.4-8.4 s；
  564-token 尾 ~3.5 s。税是尾状态量的超线性函数，**不是每轮常数**，revive 线（B 票）维持闭环。

### 13.2 idle-refill 覆盖静态核查（`89d209f7` 待核项，答案：触发器从未开火）

代码事实（bump-0101 @ f7dd1480）：
- 生产 env `LEGION_DEBUG_RAM_FILL_LAYERS=16`、argv 无 `--expert-fill-per-step`
  → `fill_per_step=16`（src/residency/experts.rs:2816 优先级链）。该上限只作用于
  **步后分批拷贝**（src/residency/experts.rs:5963-5966）；`wait=true` 路径为 `usize::MAX` 全量。
- 空闲回填路径：`recv_idle`（src/engine/lm.rs:12054）在**进入空闲时一次性求值**
  `refill = !self.lent && refill_pending()`；`refill_pending()`（src/residency/experts.rs:5407-5409）
  要求 restore 线程**仍在途**。而 restore 线程通常在请求间隙开始前就结束 → 门恒 false。
- 空闲回填若触发，走 `refill_unbacked → refill(None, true)`（src/residency/experts.rs:5416/5427），
  wait=true ⇒ **不受 16 层上限约束**，一次补满。
- 生产实证（boot 3019725，12.5 h 日志，2027-01-02 09:35Z 复核）：
  `expert cache refilled while idle` INFO **0 次**；同期 `expert cache lent` INFO 84 次、
  `expert cache restored, refilling` 12 次、`could not refill` 警告 0 次。
  （早期笔记的 "115 lends" 为大小写混合 grep 的重复计数，以 84 为准。）

**结论**："fill16 为何没补满 48 层"的答案不是层上限，而是**触发器结构性从未开火**——
一次性入口检查 + `restoring.is_some()` 的近零概率窗口。后果与 §13.1 模型闭环：
lend 归还期留下的 unbacked 层，实际回填被推迟到**下一轮首个 step 的 critical path**
（`step_unlent`，src/model/core/exec.rs:6910），这正是暖轮"每步一份专家字节"的入口之一。
待 dev 证伪/证实项：unbacked 层在 step-start 回填的实测占比（对照 turn 间空闲 ≥5 s 的请求对）。

补记（同轮代码复核）：step-start 入口本身也受门控——`refill_at_admit`
（src/residency/experts.rs:4814）= `tails_at_admit && !settle && restoring.is_some()`，
即 slot 线程结束后 admit 处不再接管；注释自述该路径只做 tails 的 VRAM 映射（~8 ms/48 层），
**host→VRAM 的实际拷贝**走步后 `step_unlent`，按 `fill_per_step=16` 层/步分批
（src/residency/experts.rs:5963-5966）。推论：48 层欠账需要 ~3 个步后批才能补完，
暖轮前 1-2 步与回填部分重叠——"每步一份专家字节"里混有**回填未完成度**项，
它是 b-1（空闲窗补满）与 b-2（route 集预热）共同要消除的量。早峰数据可按
`pf 步数 × 16 层覆盖` 反推每步欠账层数。

### 13.3 T-12.2 裁决：选方向 b，方向 a 暂缓

- **a）放宽 #598 `tier_default`/`kv_auto` 门**（PP6 + bounded host tier 亦可 lend）：需先核
  `kv_make_room` 在 PP 下的恢复记账（docs/ac922-598-activation-check.md 遗留条件），体量大、
  与上游设计互斥点深，**暂缓，跟踪上游演进**。
- **b）自有票组合**，按性价比排序：
  - **b-1 idle-refill 触发器修正**（新增，最小改动候选）：把 `recv_idle` 的入口一次性检查改为
    空闲循环内周期复查（unbacked/`leave` 非空即武装 5 s 定时器），使 20 s 级 turn 间隙真正补满。
    bit 中性（只改"何时搬运已存在字节"）；上游小票体量，可回流。判据：生产 INFO 由 0 → >0，
    暖轮 pf p50 2.67-3.5 s → ≤2 s（轻载先验）。
  - **b-2 R1 route-set 预热回填**（设计卡已就位：docs/ac922-r1-resume-prefill-breakdown.md）：
    resume 判定即向 staging 线程下发 unbacked route 集回填，不等首步。依赖 T-12.1 遥测定上界。
  - **b-3 回填 per-step 预算旗标转正**（`--expert-refill-budget`）：随 b-2 一并设计。
- 联动：b-1 落地后重跑 §11.14 交叉表，若 conc=1 单流回到 39-40 档，则 T-12.4 的 K 拐点可能外移。

### 13.4 T-12.4 深度准入规格 v0（自适应承载力口径，无硬编码阈值）

- **准入对象**：`running_deep_streams`（prompt≥50K 且处于 decode 段的流）。
- **准入点**：边际聚合拐点。§11.14 四 boot 交叉表：conc≥3-4 起每加一流边际聚合 ≤10 tok/s
  且单流 -15~20%，第 5 流起对 p90 净伤害 ⇒ 初值 K≈4，随 13.3-b 落地复标定。
- **预算推导**（用户口径：可测量最大深窗大小×数量的承载力，K 由策略自适应）：
  `K = min( ⌊VRAM 深窗驻留预算 / 单流深窗峰值⌋, ⌊链路暖轮字节预算 / 单流平均触达⌋, 拐点上限 )`，
  两项输入分别为窗口预算表（§九/§11.15 线性模型）与 §11.14 拐点。
- **超时保护**：排队请求按 deadline 倒排（最早超时者优先入场），入场判定附加"预计 wall ≤ 超时阈"
  约束；冷 prefill 风暴期（§11.14 读数 3）临时收紧 K-1。
- **与现旗标关系**：不改 `--prefill-slots 2`/`--max-seqs 16` 语义；准入发生在 decode 流入场，
  与 prefill 槽正交。
- **验收**：工作日早峰（下个交易日 00:00-01:00Z，/tmp/peak0102.py 同窗口径）对比开/关臂：
  暖流 wall p90 降、聚合不降、queue p99 不恶化。

### 13.5 行动位

1. **b-1 已落码（debug 门默认关）**：`LEGION_DEBUG_IDLE_REFILL_POLL=1` 武装
   （src/engine/lm.rs `recv_idle`，判据 `refill_due()` = restore 在途 ∨ `leave` 非空；
   kill-switch `LEGION_DEBUG_IDLE_REFILL=0` 一键回退）。待编译+单测，再进 dev 车道
   验证触发与收益（dev 8150 出借中，等待窗口）。
2. 工作日早峰补 §11.16 高峰样本 + §13.4 双臂验收数据。
3. T-12.1 遥测票维持把手①前置位；a) 方向仅跟踪不动代码。
4. b-1 改动面核对结论：候选实现为 `refill_pending()` 判据并入 `leave` 非空态
   （src/residency/experts.rs:5407），覆盖"restore 已结束但层未回填"空窗；门默认值
   `LEGION_DEBUG_TAILS_AT_ADMIT`（src/residency/experts.rs:2835）与 `IDLE_REFILL_AFTER=5s`
   （src/engine/lm.rs:3287）先核实再动，上游回流体量。
5. §13.4 的预算式 K 待 §11.9 窗口预算表数值就位后代入（VRAM 深窗驻留预算 ÷ 单流深窗峰值）。

### 13.6 b-1 单测通过与暖轮税线性复核（2027-01-02 上午，boot 3019725 白天段）

- b-1 原型（`0270e01c`）+ dedup 测试字段修复（`873ea5f8`）在 ac922 车道
  `cargo test --release --features cuda --lib residency::`：**311 passed / 0 failed /
  1 ignored**（rc=0）。车道二进制 `/data/work/legion/bin-idlerefill/legion`（0270e01c 系，
  待切 873ea5f8 重编或直接以现二进制验证——行为差异仅测试代码，可忽略）。
- 暖轮税线性复核（boot 3019725，02:00-02:45Z，n_warm=227，`/tmp/warmtax2.py`）：

  | tail tokens | n | pf p50/p90 (s) | model_gb p50/p90 |
  |---|---|---|---|
  | 0-100 | 72 | 0.48 / 0.77 | 68.9 / 277.7 |
  | 100-300 | 29 | 1.47 / 2.29 | 66.4 / 1353.8 |
  | 300-600 | 34 | 2.57 / 3.22 | 103.3 / 228.6 |
  | 600-1000 | 36 | 4.62 / 5.33 | 177.7 / 491.7 |
  | 1000-2000 | 36 | 4.13 / 11.18 | 255.2 / 583.3 |
  | 2000-4000 | 14 | 10.97 / 13.03 | 301.9 / 2007.2 |
  | 4000-8000 | 6 | 19.00 / 22.11 | 300.0 / 540.2 |

- 结论：pf 秒数对 tail token 数近似**线性**，边际斜率 ≈ 4.5 ms/token（0-100 桶 ~0.5 s 底
  + 每 100 token ~0.45 s），与 §13.1 "尾步数 × distinct 专家字节 ÷ 链路速率" 模型一致
  （每 token ≈ 1 步 × ~110 GB 域扫 ÷ ~24 GB/s 链路 ≈ 4.6 ms）。`prefill_model_gb` 中位在
  tail≥2000 后饱和在 ~300 GB（域已全触达），此后 pf 继续涨说明饱和后每步仍有驻留换入换出成本。
  - 含义：b-1（idle-refill 触发修正）若有效，应把 300-600 与 600-1000 桶的 pf p50 分别压向
    100-300 桶水平（回填在空闲段预支）；验收判据不变（`expert cache refilled while idle`
    计数 0→>0，暖轮 pf p50 3.17→≤2 s）。

### 13.7 b-1 生产切换 runbook（物料已备，等待 ≥15 min 无流量窗）

- 二进制：`ac922:/data/work/legion/bin-idlerefill/legion`（0270e01c 系；873ea5f8 仅测试代码
  差异，行为等价，无需重编）。单测 311 passed / 0 failed（`/data/work/legion/logs/test-idlerefill.log`）。
- argv：沿用 `/tmp/argv-prod-0102.nul`（与当前 boot 3019725 实参逐字节一致，已核对）。
- env：`/tmp/env-prod-idlerefill.nul` = fill16 环境 + `LEGION_DEBUG_IDLE_REFILL_POLL=1`；
  kill-switch 为去掉该行或加 `LEGION_DEBUG_IDLE_REFILL=0`。
- 切换：`bash /data/work/legion/switch-idlerefill.sh`（脚本自带 15 分钟流量门；确认要切加
  `--force`）。流程：kill bin-0102 → 等退出 → setsid 启新 → /health 90×5s 探测。
- 回退：argv/env 不变，二进制换回 `/data/work/legion/bin-0102/legion` 重跑同型脚本即可。
- 验收（切换后 ≥45 min）：① `grep -c "refilled while idle" 新日志` 0→>0；② warm pf p50
  对照 §13.6 表（目标 3.17→≤2 s）；③ decode p50 ≥ 34.8；④ 无 OOM/panic/queue p99 恶化。

### 13.8 b-1 生产带流量验证（2027-01-02，boot 0270e01c+POLL=1，11:10 CST 起，47 min/188 请求）

快速切换 + 带流量观察（用户授权的实验形态）。物料见 §13.7；切换 `switch-idlerefill.sh --force`，
回退 `switch-back.sh`。新 boot git=0270e01c、env 含 `LEGION_DEBUG_IDLE_REFILL_POLL=1`、0 启动错误。

**判据结果**：
- ① `expert cache refilled while idle` **fires=0**（16 次 restore 全程无一次空闲回填）。
- ②③ 性能同档：warm pf_p50 1.65 s、mid(300-1000) 桶 pf_p50 2.77 s（基线 §13.6 2.57-4.62 区间内），
  dec_p50 随缓存暖化 9→27→爬向基线 34（重启冷启动效应，非 b-1 所致）；queue p50 23 ms 正常。
- ④ 无 panic / OOM / CUDA error（err-scan=0）。→ **无回归**。

**负结果的机制根因（静态+动态一致）**：现生产 argv **未启用 `--kv-vmm-keep`**，故
`restore_leaving` 的 `leave` 入参恒空（日志 16/16 条 `restored, refilling ... kv_tail=false`）。
restore 因 `defer = was_lent && leave.is_empty() && !settle && !eager_tails` 为真，尾层交给
后台 `legion-slots` 线程（`restoring=Some`），其 VRAM 映射在同轮后续步或下一请求首步的
`refill(None,true)` 里被 join、层随之 `backed=true`。agent 流量每轮含大量 decode 步，回填全落在
请求处理链内完成——引擎进入 idle 时 `restoring` 已为 `None`、所有层 `backed`，于是
`refill_due()` 三判据（`restoring.is_some()` ∨ `leave` 非空 ∨ 存在 `!backed && !hold` 层）**恒假**。

**结论**：
- 现配置下，暖轮 prefill 税并非"idle 段本可回填却未回填"造成——回填其实已在请求链内完成。
  b-1 修正的 #1194 触发死区，在生产当前形态下**没有可作用的残留态**：无收益，亦无回归。
- 真正的每轮税仍归 §13.1 的链路模型（尾步数 × distinct 专家字节 ÷ 链路速率）+ §11 的 revive
  定时器（1.01 s）与 `--prefix-cache-interval 8192` 粒度。T-12.2 方向 b 的下一候选回到
  b-2（R1 route 预热）或链路 overlap，而非继续调 idle 触发器。
- b-1 判为**条件保留**：仅当未来启用 `--kv-vmm-keep`（`leave` 非空、回填跨到 idle）或出现跨请求
  的大上下文 leave 时，`refill_due()` 才有触发场景；届时以本 §13.8 判据①重验。

**处置**：b-1 已验证惰性无害，但现配置无收益，生产实验开关不宜久挂。回退到稳定 bin-0102 需
下一次无流量窗执行 `switch-back.sh`（本次观察结束即挂起，等待窗口/用户指令）。

### 13.9 T-12.1 tally 路由局部性遥测（设计，`LEGION_DEBUG_TALLY_STATS`，代码 `cd38d72d`）

**目的**：给 PP 根因（§"PP 慢的根因"：prefill 每步从 host 流 ~161 GB 专家、96% 流量、跨岛链路打满、
SM 14-19% 闲置）的**把手①（prefill 按专家亲和性分块）**做先行裁决——判断暖轮每 pass 的 distinct
专家是否远低于该层专家全集。若是，则"同一 chunk 内路由局部"成立，按亲和分块能压缩每步触达的专家集合、
把每 token 的链路字节降下来（把手①有收益）；若 distinct ≈ 全集，则分块无空间，把手①出局，
PP 只能靠热专家 pin / 就近 staging / 链路 overlap 三个把手。

**探针落点**（`src/residency/experts.rs: learn_tally`）：`learn_tally` 仅在 `learn_long` 命中的
**长步（`n > LOG_TOKENS`=256，即 prefill pass）**及 restore/Drop 时触发——正是 T-12.1 的目标人群。
每层 tally 的 `seen`（`n_expert` 宽 f32 host 切片）本就被 heat 更新遍历一遍；在同一趟循环里数出
`distinct`（`x>0` 的专家数）与 `routed`（`Σx`，即 (token,expert) 路由对数），**零额外访存**——
不引入第二次读，符合"遥测不得反噬被测路径"的纪律。

**门控与计数器**：`tally_stats` = `LEGION_DEBUG_TALLY_STATS==1`（默认关，生产不带 env 即零开销）。
四个累加器自 boot 起单调累积：`tally_passes`（长步 pass 数）、`tally_layer_passes`（有路由的
layer×pass 数）、`tally_distinct_sum`（Σ distinct）、`tally_routed_sum`（Σ routed）。

**报表**（每 `TALLY_REPORT_EVERY`=128 个 tally pass 一条 `info!`，标签
`expert cache, tally routing since start`）：
- `distinct_per_tally` = `tally_distinct_sum / tally_layer_passes`：每个 layer-pass 平均触达的专家数。
- `layer_width` = `n_expert`：该层专家全集（tally 行宽即此，非 `n_used`——后者是每步 top-k 槽维）。
- `distinct_fraction` = `distinct_per_tally / n_expert`：**主判据**。暖轮此值。
- `routed_per_tally` = `tally_routed_sum / tally_layer_passes`：每 layer-pass 的路由对数（≈ 该 pass
  的 token 数 × `n_used`，用于交叉验证 pass 规模，非判据）。

**判据阈值（待实测确认，非先验钉死）**：
- `distinct_fraction` 低（暖态 decode 命中 `hit_rate` p50≈0.988 反推每步只需 ~k 个专家，
  若 prefill 每 pass distinct 也在同数量级，即 ≪ `n_expert`）→ 亲和分块有理论空间，推进 b-2/链路 overlap。
- `distinct_fraction` ≈ 1（每 pass 几乎触达全集，因长步 token 多、并集铺满）→ 分块出局，
  此时须转向"同一批 token 内共享已换入专家"的 overlap/pin，而非按 token 分块。

**关键区分**：decode 步（`n ≤ 256`）走 `Layer::read` 的 #391 distinct 记账（既有），
`learn_tally` 只覆盖 prefill 长步——二者不重叠，本遥测专测 prefill 侧的每-pass 专家并集大小，
正对 PP 瓶颈人群。

**与既有票关系**：本票是 T-12.1（专家亲和分块先行判据），为 §13.3 的 b-2（R1 route 预热）与
链路 overlap 方向提供"值不值得做"的门卫数据；不改变任何调度行为，纯只读遥测。

**两条触发路径的判读分离（实测前补记，代码 `cd38d72d` 落地后确认）**：
`learn_tally` 有两个调用点，样本的 `distinct`/`routed` 量级不同，混合平均会失真，须按
`routed_per_tally` 分离：
- **非-lent 每 micro-chunk pass**（`experts.rs:4127`，条件 `n > LOG_TOKENS && lent.is_none()`）：
  一个 prefill pass 一次，`routed ≈ micro(3072) × n_used`，`distinct` = 该 3072-token 块的专家并集
  ——这才是把手①（亲和分块）的直接对象（块内局部性）。
- **restore 整段一次性**（`experts.rs:5738`，`learn_tally(&|_| true)`）：设备处于 lent（staging）态时
  长步 tally 推迟到 restore 统一读，`routed` 是整个 prompt 的累积（可达上一档的 30 倍+），
  `distinct` = 整段 prompt 的专家覆盖——此值接近全集是预期（长 prompt 必然铺满），**不能**用作把手①判据。
- **Drop 收尾**（`experts.rs:6468`）：同理为整段/多段累积，读表时剔除。

**离线判读式**：把手①（分块）看非-lent 簇的 `distinct_per_tally / n_expert`；
把手②④（pin/overlap 的重复搬运倍数）看同一层 `routed_per_tally / distinct_per_tally`
（每专家被路由次数，即"若 pin 住可省下的换入次数"）。生产带流量下多数为暖轮短尾
（tail ~579 token，`>256` 仍计长步但块小），报表会在少数深窗请求上出现大 `routed` 离群行。

## §13.10 T-12.1 窗口实测裁决与 keep-cache A/B 立项（2027-01-02）

**采样环境**：生产 8090 boot=bin-tallyw0102（`02e8b75e`，05:22Z 起），`LEGION_DEBUG_TALLY_STATS=1`，
`RAM_FILL=16`/`IDLE_POLL=1`。非-lent 簇每 micro-chunk pass 触发（`routed≈2560-3200`，
256 token 采样窗 × `n_used=10`，与 `remap_rows` 长步分支语义一致）；restore 整段样本单独标注。

**窗口增量报表（6 条，剔除混合平均失真后）**：

| pass | distinct | distinct_fraction | routed | reuse (routed/distinct) | 备注 |
|---|---|---|---|---|---|
| 16 | 341.7 | 0.667 | 16878.6 | 49.4 | 含 restore 整段样本（离群行，非把手①对象） |
| 32 | 321.8 | 0.629 | 3186.9 | 9.9 | 非-lent 单块 |
| 48 | 321.8 | 0.628 | 2560.0 | 7.96 | 非-lent 单块 |
| 64 | 324.8 | 0.634 | 3128.9 | 9.6 | 非-lent 单块 |
| 80 | 298.5 | 0.583 | 2849.8 | 9.5 | 非-lent 单块 |
| 96 | 315.5 | 0.616 | 2844.4 | 9.0 | 非-lent 单块 |

**裁决一：把手①（prefill 按专家亲和分块）出局**。
非-lent 单块（3072-token micro-chunk 的前 256 token 采样窗）专家并集稳定在 ~300-325/512
（`distinct_fraction` 0.58-0.67），即使累积整段 restore 样本（16878 routed）并集也只 341——
说明路由在 token 维度近似均匀混合，分块无法缩小每步触达集合。§13.9 预设的两个分支中，
实测落在"并集接近铺满、但块内 reuse 仅 8-10"的中间态：分块无增益，
方向转为 pin/overlap（减少重复换入）而非按 token 重排。

**裁决二（新事实）：容量不是约束，whole_lend 借槽策略才是 16 TB 重复搬运的来源**。
- expert cache 实态：`layers=49 slots=24337 gib=62.67`，逐层 slots=[501,506,510,510,512,…]
  ≈ `n_expert`(512)——每层 VRAM 槽位近乎覆盖全部专家，静态容量上"全驻留"可行。
- 但日志显示 prefill 期间 VRAM 被让位给 prompt/KV：`keep less: kept_mib=5273
  by_bytes_mib=8374`、`keep the hottest kept_mib=5273 need_mib=1439`——即每 pass 专家缓存被
  整层借出（whole_lend）、按热度重选保留集，造成跨 pass 的重复换入。链路均值 23.1 GB/s 已打满
  PCIe 4.0 x16 桥（~25 GB/s 理论），与 §13 早期"16.4 TB / 722 s"的估算一致。
- 结论：prefill 的 96% 搬运量是调度策略造成的可避免流量，非模型必需字节；修复点在 keep 集大小。

**下一把手：keep-cache A/B（零代码，CLI 既有参数）**
- `--prefill-keep-cache MIB[,…]`（每 GPU）：现未显式设置，走 auto_keep_holding
  （HOLD_SHARE=1/2 切分）；加大 keep 集直接削减 whole_lend 换出量。
- `--prefill-keep-spread`：分片 keep（非整层），降低单次让位的突发。
- `--prefill-keep-repack 40960`：已默认生效。
- 工作集估算：~341 专家/层 × 槽粒度 ≈ 0.66 × slots ≈ **~7.1 GiB/卡**；
  现 budget=[10788,11570,11570,11564,11564,~10280] MiB，候选臂 6000-8000 MiB/卡起步，
  须给 prompt/KV 留余量（budget 减半即 auto 的 HOLD_SHARE 语义，过量会挤压 prefill 本身）。
- 判据：`experts_streamed_GB`（prefill 累计）、`keep less/hottest` 行频率与量级、PP tok/s、
  暖行 tg p50。对照 boot：`legion-6-20270102-111005-idlerefill.log`（b-1）与更早 fill16 基线。

**判据失效备忘**：`/metrics` 端点未检索到 `experts_streamed` 键名，口径需从 dashboard JSON
确认后固化，避免 A/B 两臂读表不一致。

## §13.11 keep-cache A/B 裁决（2027-01-02，T-12.1 后续，负结果）

**方法**：同一 196,600-token 冷 prompt（固定种子，`/tmp/abcold.py`，max_tokens=1）在两个 boot 各测一条完整冷
prefill；口径 = 请求行 `prefill_seconds` + `/metrics` 差分（键名已确认：
`legion_engine_model_kind_bytes{phase="prefill",kind="staged|experts_host|experts_device"}`）。

- **臂0（现生产，auto keep，无显式 flag）** boot `legion-6-20270102-132226-tallyw.log`：
  prefill 245.4 s，staged 6523 GB，`prefill_link_gb_s`≈27.5，`prefill_model_gb_s`≈29.7。
- **臂1（`--prefill-keep-cache 6000`）** boot `legion-6-20270102-140021-keepcache.log`：
  两条冷样本 248.5 / 233.6 s（均值≈241 s），staged 3311 / 3278 GB（**字节减半**），
  `prefill_link_gb_s`≈13.7。

**结论（负结果，重要）**：搬运字节减半、链路速率减半，但 **prefill 墙钟不变**（±3%，噪声带内）。
即 PP 冷窗耗时与 staged 字节量**解耦**：16 TB 的"重复搬运"叙事对冷窗时长不成立——冷 prompt 每层
每 micro-chunk 反正要把未命中的专家拷进 staging 各遍（distinct≈0.6×512 的并集决定每步必需字节），
keep 掉的那一半 VRAM 槽位换来的命中，被 lend 规划中 MTP 层不再 hold、staging 变窄（ring 3 覆盖下降）等
反向项吃掉。**把手"keep-cache 加大"出局**。

**连带修正**：`prefill_mem_roofline_pct`≈3.2%、link 27.5 GB/s（单岛 PCIe 桥饱和）——冷窗 245 s ≈ 196K token
× 49 层 × micro 步的**计算+同步**主导，而非链路吞吐。此前"链路打满→降搬运即提速"的推断只解释了
字节账，不解释时间账；PP 提速须转向每 micro-chunk 的步率（lend/restore 边界成本、ring 覆盖、
`stage_min_tokens`、路由门控 `route_gate`），而非缓存保留量。

**处置**：生产回切臂0 配置（无显式 keep-cache；同 binary `02e8b75e`，恢复 auto-keep 语义）。
哨兵保持停用。

**下一步（T-12.1 收口后的立票顺序）**：
1. PP 步率剖析：冷窗内 lend 次数与每次 lend/restore 固定开销（`t_lend` 类 debug 行）——若 lend 是每
   micro-chunk 一次而非每 prompt 一次，才是重复成本的正确对象。
2. T-12.2 暖轮税（revive 1.01 s 定时器 + 回填预算 + #598 resume-prefix 适配）。
3. T-12.3 轮转窗（聚合乘算把手）。

## §13.12 keep-cache A/B 根因裁决与 /metrics 口径修正（2027-01-02，生产臂1 数据完备后）

**A/B 原始数据（同一 196,600-token 冷 prompt，max_tokens=1，自造固定输入）**：

| 臂 | wall/prefill_s | staged_GB（增量） | exp_host_GB | link GB/s | model_gb（增量） | roofline % |
|---|---|---|---|---|---|---|
| 0 auto-keep | 245.4 | 6523 | 69.3 | 27.5 | 7245 | 3.23 |
| 1 keep-6000 | 248.5 | 3312 | 40.3 | 13.7 | 7264 | 3.21 |
| 1 keep-6000 复测 | 233.7 | 3278 | 25.6 | — | 7378 | — |

**三条结论**：

1. **`prefill_model_gb`（模型必需读量）两臂相同（~7.25 TB/196K token ≈ 36.8 MB/token）**：
   keep-cache 改变的是这批字节的搬运路径（staging 复制 vs 槽内直读），不改变必需总量。
   墙钟由 `model_gb_s ≈ 29 GB/s/卡` 的步率钉死，roofline 仅 3.2%——**两臂同为步率约束，
   字节减半不解锁墙钟**，因为臂0的链路饱和（27.5 GB/s）本身就发生在同一 29 GB/s 步率上。
2. **lend/restore 不是每 micro-chunk 付的税**：整个 boot 仅 17 次 lend（p50=98 ms，
   首次 872 ms），restore p50=14 ms——冷窗 64 个 pass 只在窗首付一次边界。
   每 pass ~3.5-3.8 s 的节拍来自 **staging 环（--prefill-ring 3）内复制与计算的串行依赖**：
   每层环深 3 之外无法重叠，臂1虽复制字节减半，但每 pass 的计算段（29 GB/s HBM 读
   ≈ 每层逐专家 GEMM 发射）不变，节拍由 max(复制, 计算) 的慢侧决定且两臂同侧。
3. **keep-cache 判负出局（性能维度）**：显式 `--prefill-keep-cache` 使 `kept=false`
   （auto 路径的 MTP hold 与 HOLD_SHARE 逻辑不再生效），且无墙钟收益；生产已回切
   auto-keep（tallyw2，pid 3264380）。**保留价值仅在链路占用减半**（臂1 link 13.7 vs
   臂0 27.5 GB/s），若未来做冷/暖链路配额隔离可重新评估。

**PP 的真把手收敛为每-pass 步率**，候选（下一票）：
- `--prefill-ring` 加深（3→4/6）：更多层的复制与计算重叠；受 staging VRAM 预算钳制。
- `--long-pipeline-micro` 上调（3072→6144）：每 pass 计算段摊薄固定发射开销，
  但每 pass 字节与峰值 staging 需求同涨，需与 `--long-lent-step-cap 16384` 联判。
- 二者均为 CLI 层零代码 A/B，判据仍用本表口径。

**/metrics 口径修正（§13.11 备忘关闭）**：流字节键为
`legion_engine_model_kind_bytes{phase="prefill",kind="staged|experts_host|experts_device|kv_host|dense|kv"}`
（无 `experts_streamed` 顶层键）；面板 `experts_streamed_GB` = prefill 的
`experts_host + staged` 之和（`src/server/stats.rs:557`）。请求级行内字段
`prefill_model_gb / prefill_link_gb_s / prefill_mem_roofline_pct` 足以做两臂对照，
采样器已固化为远端 `/tmp/ppwin.py`（窗口）与 `/tmp/abcold.py`（固定冷窗自造用例）。

## §13.13 ring/micro 配置级 A/B 终审：PP 步率把手在配置层穷尽（2027-01-02）

**实验矩阵**（同 196K 冷窗自造用例，`/tmp/abcold.py 150000`，空闲闸门优先；生产 boot 序列 tallyw→keepcache→tallyw2→ring4→micro6k→回切 tallyw2）：

| 臂 | 配置差异 | wall time 样本 | staged/链路 | 裁决 |
|---|---|---|---|---|
| 基线 tallyw | ring=3, micro=3072, auto-keep | 245.4s | 6523 GB / 27.5 GB/s | 参照 |
| keepcache | +`--prefill-keep-cache 6000` | 248.5 / 233.6s | 3312 GB / 13.7 GB/s（-49%） | 判负（§13.11/12） |
| tallyw2 | 回切基线复测 | 242.0s | ~6.5 TB / ~27 GB/s | 基线复现 OK |
| ring4 | `--prefill-ring 4` | 195.9(疑污染) / 233.8 / 253.9s | — | 无显著增益（±25% 噪声内） |
| micro6k | `--long-pipeline-micro 6144` | 227.9 / 348.6s(污染) | 污染臂 staged 9.3TB>6.6TB | 不可信，待夜间复测 |

**方法论结论**：带流量环境下方差 ±25%，配置级 A/B 对 <10% 的真效应无判别力。离群快样本（195.9s、model_gb_s 37.4）说明无干扰时步率上限更高，进一步支持"每 pass 计算段步率约束"而非带宽/显存约束（roofline 全程 ≤3.2%）。

**终审**：ring 深度与 micro 块尺寸两个纯配置把手均判"无显著增益"；结合 §13.11/12 的 keep-cache 判负与 §13.10 的亲和分块出局，**T-12.1（PP 161 GB/步字节膨胀）在配置层已穷尽**，剩余收益必须走代码级：
1. 每 pass 计算段效率（分组 GEMM 小批量发射密度，micro=3072 切块下 V100 SM 占用不满）；
2. staging 环与计算的重叠结构（lend/restore 边界串行点，对应轮转窗 T-12.3 的 PP 侧变体）；
3. 夜间低峰用加固版切换脚本补 ring4/micro6k 各 1-2 个干净样本终审（argv：`/tmp/argv-ring4.nul`、`/tmp/argv-micro6k.nul`）。

**切换纪律（本轮事故复盘）**：`switch-micro6k.sh` 初版先 kill 旧进程再读 argv 文件，argv 缺失导致无参启动秒退、生产 8090 失去监听约 2 分钟。加固版 `/data/work/legion/switch-micro6k.sh` 已固化校验头：先验 argv 文件存在且 token 数>50，再 kill。后续新切换脚本必须照抄该校验头。

**回切确认**：boot `legion-6-20270102-155252-tallyw2.log`，pid 3319047，argv=ring3/micro3072/auto-keep，无 keep-cache/ring4/micro6k 残留；`/v1/models` 带 key 200 OK。生产回到基线形态继续带流量运行。

## §13.14 --long-dataflow-async：PP 重叠把手，保留生产（2027-01-02）

§13.13 称"配置层穷尽"遗漏了 `--long-dataflow-async`（默认关，文档明示"long prompts over 3-4 GPUs"，我们 6 卡 PP 正命中场景）。其语义：残余交接走 copy stream + event 且不阻塞 host，阶段图运行时即入队下一阶段——正是"PP/TG 预备数据 overlap"的官方实现。声明 same kernels / same bytes / same outputs，零质量风险。

生产 boot `legion-6-20270102-160145-async.log`（ring3/micro3072/auto-keep + async，切换脚本沿用 §13.13 校验头），冷窗四样：**290 / 267 / 230 / 215s**（首样含 boot 暖机+带流污染；staged 每样 6.5-6.7 TB 与基线持平，字节不变、wall 缩短=纯等待压缩，机理吻合）。

对照：基线 245/242，ring4 234/254，micro6k 228/污染。async 后两样 230/215 快于基线中枢 6-11%，处于带流量 ±25% 噪声带内，方向一致但不足以单独宣布显著。

**决定**：生产保留 async（零风险+趋势向好），夜间低峰（23:00-09:00 CST）用 `/tmp/abcold.py` 补 2-3 个干净样本终审；若确认增益，与 ring4 做一轮同噪声带配对复测。argv 固化于 `/tmp/argv-async.nul`，env 沿用 `/tmp/env-prod-tally.nul`。

**补样终审（同 boot，08:52Z）**：第三样 `id=88 cached_tokens=0 queue_ms=18` 为全冷干净样本：**213.9s / model_gb_s=34.4 / model 读 7318 GB**——字节量与基线持平、步率 +14~16%、wall -12%，与 async 的"等待压缩"机理一致；且经代码核实激活链完整（`dataflow_for` 要求 dataflow+n_micro>1+stages>1+lent experts，`mailboxes` 要求全 discrete CUDA，`links` 受 `dataflow_async` 门控——6 卡形态全命中）。async 从"趋势向好"升级为**确认保留**。夜间窗口仅需对 ring4 做一轮配对复测终审配置层最后残留。

## §13.15 async 终审与暖路税复测（2027-01-02，boot 160145-async）

**冷窗终审（loop 补齐后 4 样）**：290 / 267 / 230 / 215s。首样含 boot 暖机与带流污染；第 3 样 `id=88 cached=0 queue_ms=18` 为全冷干净样本 **213.9s / model_gb_s=34.4 / staged 6.59 TB**。对照基线 245/242 与 ring4 233.8/253.9、micro6k 227.9：**字节持平、步率 +14~16%、wall -12%**——与 async"等待压缩"机理一致（`dataflow.rs` 核实：mailbox=2、peer access、`ahead` 深排队全激活）。**终审：async 确认保留**，ring4/micro6k 夜间配对复测降级为可选。

**暖路税复测（同 boot，90 条 warm≥95% 深窗样本）**：prefill_seconds p50=**2.84s**（此前跨 boot 稳定值 3.5-4.2s，§13 层②），p90=12.1s；miss_tail p50=464 token、暖尾回填速率 p50=178 tok/s。decode p50=**25.6**（此前 12-19 档），p90=32.6。**推断**：async 的图排队/早取残余同时压了暖轮回填路径的 host 等待——T-12.2 暖轮税的部分症状被这一个把手吃掉，revive 定时器补丁的优先级下调，但 #598 resume-prefix 适配与轮转窗（T-12.3）仍是独立把手。

**生产态**：8090 = bin-tallyw0102 + ring3/micro3072/auto-keep + async（argv `/tmp/argv-async.nul`，切换脚本 `/data/work/legion/switch-async-ring4.sh` 为夜间 ring4 复测 standby，未启动）。

**补充（08:58Z，聚合口径）**：async boot 请求级 tok/min 聚合峰值 **~137 tok/s**（08:20 五分钟窗，5 并发），busy-min 均值 2612 tok/min（~44）——对照 §12 轮转窗时代"5 流聚合停在 ~68、乘算比 1.7×"，async 的早取/深排队把并发解码的 host 串行点显著松开，聚合乘算方向已有实测改善（与用户"多流可到 170"的观察趋近）。T-12.3 轮转窗修复立项前先复测 async 下的并发交叉表（c1-2 vs c5-8 tg p50），若塌方缓解则降级。

## §13.16 async boot 并发-聚合曲线：乘算性首次复现（2027-01-02）

用 `request done` 日志重建 2s 网格并发交叉表（剔除 cn<64 短窗伪影与 tg<8 饥饿行，97 行有效）：

| 并发 | 聚合 tok/s | 每流 tok/s |
|---|---|---|
| 1 | 12.0 | 12.0 |
| 2 | 34.7 | 17.4 |
| 3 | 59.6 | 19.9 |

对照 A-boot（无 async）历史曲线 27.3/34.8/42.7（5 流仅 1.7×，每流 27→9.4 塌陷）：本 boot 3 流聚合 49.7/59.6 = **2.0-2.4×，且每流不降反升**（12→19.9）。注意口径差异（本表为 decode 活跃窗交叉样本，A 表为满分钟聚合），不能直接比绝对值；但"每流随并发上升"的形状是轮转窗修复前从未出现过的——async 的 mailbox 深排队让解码步与长窗 prefill 步的重叠更充分，串行等待被压缩。T-12.3（聚合乘算）的残余验证并入夜间干净窗口复测。

## §13.17 暖轮税字段级归因（2027-01-02，async boot，102 行）

按 `request done` 新字段（hydrate_ms/preempt_ms，4c7eb035 起在行内）拆暖轮 3.06s（p50）：

- `hydrate_ms` p50=0.0、`preempt_ms` p50=0.0、`queue_ms` p50=22ms——**revive/preempt/排队全部出局**，证实 T-12.2 简报判断（tax = tail 未命中的 distinct-experts 字节 ÷ 链路速率，不是复活路径）。
- 按 miss_tail 分层：tail<1500 token 的 83 行 prefill p50=**2.15s**；tail≥1500 的 19 行 p50=**11.38s**。即暖轮成本 ≈ 每轮 ~2s 步界开销 + 尾部回填（1500 token 量级 @ 链路 25 GB/s ÷ 每 token ~34 MB staging ≈ 2s/GB 口径自洽）。
- async 把手收益定位：把"每轮 2s 步界开销"里的 host 等待压掉一部分（4.2→2.8-3.0s 跨 boot 改善），但**尾部回填字节是物理成本**，归 T-12.3/热专家 pin 方向。

**决策更新**：revive 定时器补丁票关闭（无证据）；#598 resume-prefix 适配维持 park（同 a67320c2 结论）；暖路税残余把手=尾部回填 overlap（staging 环与 decode 步并行度），与 §13.15 的 async 收益同源，夜间干净窗复测时一并量化 conc≥4 段。

## §13.18 车道撞车记录与 bump 线归并决定（2027-01-02）

发现另一线程在同一共享车道（`/data/Projects/LLM/src/legion-wt-idlerefill`）推进 `bump-0102b`（b7012fec：rebase 至上游 4370ea4f，含 #1530 long-prompt step fits VRAM / #1533 KV-tail cache keep，bin-0102 已编译，md5 8f21ae）。本线程的 `build-0102.sh` 构建期间车道 HEAD 被切换，产物版本标记 02e8b75e/21825baf 混杂，**判定作废**，不再触碰共享车道。

当前线状：
- `origin/bump-0101` @ 21825baf = 生产基线 02e8b75e 直系 + 上游最新 06e5a8f5（#810/#813 均为 --tp 路径，对 PP6 形态零影响）+ §13.13-13.17 全部文档。**文档正线在此。**
- 对方 bump-0102b 的 #1530/#1533 与 PP 长窗直接相关，是下一个生产二进制候选；两线需在任一线程空闲时归并（建议以 21825baf 为文档基座 cherry-pick 对方的 baf43928 修复与 e0aebf32 的上游合入点，或反向 rebase 文档提交）。

**生产决定**：保持 `bin-tallyw0102 + async argv`（§13.15 终审确认，运行健康）。夜间仅执行 ring4 配对复测（standby 脚本 `/data/work/legion/switch-async-ring4.sh`，argv `/tmp/argv-async-ring4.nul`）。任何后续 bump 切换必须携带 `--long-dataflow-async`（已固化 `/tmp/argv-async.nul`），切换前与另一线程的动作为准做车道占用检查（`pgrep -f "cargo build.*legion-wt"`）。

**口径修正（09:1xZ 复核）**：§13.15 引用的"干净全冷样本 213.9s"需降级表述——该 boot 内 `/tmp/abcold.py` 与真实生产流量混跑，wall 分布 215-290s 的离散度里含 prompt 差异（150K-197K token）与共享缓存状态；且 `--long-dataflow-async` 在 bump-1225d 时代曾被带流量 A/B 判负一次（fb3）。因此 async 保留的证据强度为：**强方向性证据（步率 +14~16%、字节持平、机理吻合、零质量风险）+ 待夜间严格对照复测终审**，不是终审定论。夜间复测协议：同一 prompt（abcold 固定 seed）× 3 样 × {async 臂, 去 async 臂} 交替。

## §13.19 async 证据链修正：既有双重判负记录与归因错误（2027-01-02，落档后自查）

复核既有文档发现 §13.14/15 对 async 的评估遗漏了两条既有证据：

1. **fb3 电池已判负**（`docs/ac922-flag-battery-fb3.md` + `AC922-next-iterations.md:226`）：dev 深窗形态 +--long-dataflow-async 慢 7-19%；生产 6 卡复核口径为"风暴不动（479≈483s）、单流冷灌 +2%、暖态差异小于工况方差"。
2. **参考侧机理反证**（lapilli `docs/v100.md:331-335,416`，经 `docs/ac922-lapilli-v100-study.md:121` 交叉验证）：Volta 上异步早拷贝与计算争抢同一批 SM/L2，early-copies 等价改动 4K −3.1%、8K −7.8%，对方在 Volta 显式关闭 copy_ahead/pinned_skip。
3. **§13.16 归因错误**：`dataflow_for` 门控表明 dataflow 路径只覆盖长窗 prefill 步（`docs/ac922-pp-scheduling-static.md:74`：把 decode 慢/聚合不乘算归因 dataflow 是错的）。本 boot 的 decode p50 25.6 与并发曲线改善**不能归因 async**，更可能是 boot 流量形态/暖机差异。

**修正后立场**：async 保留降级为"待裁决的开放票"。本 boot 冷样 215-290s 与 fb3 判负不矛盾（不同 boot、混杂流量、无配对），也不构成翻案证据。夜间 A/B 协议收紧：固定 seed 同 prompt × {async, noasync} 交替各 3 样，判据只看**长窗 prefill wall / model_gb_s**（dataflow 作用域内），decode 变化单列为 boot 效应观察项。判负即回退 noasync（脚本与 argv 已备：`switch-noasync.sh` / `/tmp/argv-noasync.nul`）。

**§13.16 补样（09:20Z，boot 90 分钟，192 请求，0 错误）**：c1→c4 网格聚合 12.0/35.7/64.6/82.7（c4 仅 6 样本），每流 12→21.5 升至 c3 后平台化——A-boot 的"每流 27→9.4 塌陷"形态本 boot 未复现。两处保留：① c1 的 12 是深窗 decode 与 prefill 竞争的混合口径，非纯单流上限；② c4+ 样本不足，乘算上限（用户历史观察 170）待夜间与周一高峰复测。decode 小时中位 08h=25 / 09h=26 稳定。

## §13.20 per-stream 并发上升归因：batched-decode 步共享，非 MTP verify 摊薄；prefill 共存即饿死（2027-01-02）

**问题**：§13.16 addendum 记录每流 tg 随并发上升（c1 12 → c3 21.5），当时猜想是"decode 步共享 / MTP verify 多行共步摊薄每流成本"。本轮用生产 history 环形（`/v1/stats/history`，250ms 快照 ×822 条，boot 78min）做差分裁决。

**裁决一：机制是 batched decode 步共享，MTP 猜想出局。**
- 代码：`decode_group`（src/engine/lm.rs:17219）把全部 decoding 序列组进**同一个 Group 的一次前向**——每序列每步 1 行。MoE decode 步的成本主体是权重按步流一遍（带宽受限），行数是次要项，故 N 流 ≈ N token/步，步时增幅远小于 N 倍 → 每流速度随并发上升。这是**设计行为**，与参考矩阵"聚合随卡数线性"同源。
- 数据：按 500ms 区间做 Δgenerated/Δdecode.steps 差分——**ndec=3 时 tok/step=2.99、步率 27.0 步/s、聚合 82 tok/s**；每流 27 与单流上限同量级。A-boot"每流 27→9.4 塌陷"确实是 prefill 污染的混合口径伪影，非引擎行为。
- MTP 出局证据：本 boot `--spec-max-batch 2` 门生效，engine.spec.drafted=71 对照 decode steps=52504（0.14%）——decode 几乎全程无草稿，verify 多行摊薄不可能解释曲线。§13.16 addendum 的"MTP verify 共步"归因**作废**。

**裁决二：prefill 共存窗口内 decode 被整体饿死（比"每流塌陷"更准的刻画）。**
- 差分表（ndec×prefill 存在性）：`ndec=2+pre` 与 `ndec=1+pre` 的区间 Δdecode.steps≈0（步率 0.0/s，聚合生成 ~0），同期纯 decode 区间步率 27/s——共存时 decode 步**完全停摆**而非减速；`frac_step_in_prefill=0` 进一步证明引擎不做 prefill/decode 混步（`step_here` 单步只跑一类形状，与 §13.19 第 3 条"decode 慢不能归因 dataflow"互洽）。
- 后果：暖流 tok_s 是整请求均值（首 token 后累计），prefill 占空比直接稀释日志口径——conc2.py 网格 c1 的 11.2、c2 的 18.6 大头是"饿死间隔"而非"并发减速"。c1-c4 曲线里的"上升"部分同理不可信（深窗 prefill 风暴集中在长寿请求的存活期，高并发格反而多为纯 decode 窗口）。
- 修正后的事实基线：**纯 decode 时并发不伤速度（27×3≈82 聚合）；伤害全部来自 prefill 独占期**。把手从"轮转窗/混步"转向 **prefill 占空与饿死间隔整形**——与 §13.13 ring/micro 判负不矛盾（那组 A/B 的冷样 wall 变化 <8%，但暖流被饿死的总时长同样没变——ring 改的是冷风暴强度，未触及共存仲裁）。
- 待验证（夜间 deccurve.sh 被动采样，纯 decode 窗口 nd×per-stream 曲线）：① 确认 c1 纯 decode ≈ c3 每流；② 解释同一步内离散（同刻 nd=3 各行 13.6/22.1/27.5，疑 tok_s 均值口径被各自历史饿死期污染，或上下文长度差致 attention 成本差——若后者成立，则深窗行间本就不等价，曲线要按 ctx 分层）。

**运营核对（同轮）**：夜间 A/B 物料在 `/data/work/legion/`（非交接索引所写 /tmp/，脚本内部路径自洽）；night_start.sh pid 3365289 正常倒计时，15:04Z 触发；switch-async/noasync 校验头齐备；abcold_fixed.py 含 idle-gate（≤300s）但**不含**饿死间隔剔除，夜间 wall 判据仍受共存仲裁背景噪声影响，解读时以 model_gb_s 为主。

**§13.20 补录（09:5xZ）：饿死的机制面——上游共存仲裁在我们形态下不可用，riders 失效**
- 量化（hist2 环形 848 快照，同 boot 第 125 分钟）：decode 活跃的区间中，与 prefill 共存 185s 内 decode 步合计 **13**（步率 0.07/s）、纯 decode 415s 内 **8284**（20/s）——共存窗口 decode 走步时间占比 **1%**，饿死连段 21 个、最长 47s（前一样本段 292s），全部与 prefill 大步同窗（dprefill>0、dds=0）。
- 上游为此问题的现成旋钮 `--itl-target` / `--ttft-target` / `--decode-floor`（src/cli/serve.rs:1553-1574）help 明确 **"Not with --pipeline-groups above 1"**——我们 pipeline-groups 6，三者全部不可用。
- pipeline 形态唯一内建仲裁是 **riders**（src/engine/lm.rs:15627-15633：big lend + 多 stage 时，decode 行作为长 prompt 大步的首个 micro-chunk 先走，`set_pipeline_riders`→`micro_chunks` src/model/core/exec.rs:5343）。实测该路径**未生效**：共存窗内 decode 步数 ≈ 0 而非 ≈ 每大步 1（62 个大步 vs 13 步）。候选失效分支：`riders` 门（`big` 出借态成立与否随 lend 周期波动、`kv_ring().is_none()` 本 boot 满足——Qwen4Params 未覆盖 swa_window，rings off）；`micro_chunks` 内门（`lead.seqs[..]` 必须单序列、`tokens.len()>micro`、`taper::splits(logits)`）。需 dev 插桩或 `RUST_LOG=debug` 复现裁决，立项 **T-13.20a：riders 在 PP6+长窗形态的生效条件审计**。
- 若 riders 修通：共存窗 decode 步率 0.07/s → 目标 ≥1 步/大步（~0.5-1/s），暖流 wall time 的饿死段直接消除——这是 **TTFT/ITL 双侧收益**的第一把手，优先级高于轮转窗（T-12.3 的"混步"假设亦被本节计数证伪：引擎从不把 decode 行与 prompt 行放进同一次前向，riders 是仅存的穿插机制）。

**§13.20 补录②（10:0xZ）：deccurve 收割——行内离散是 tok_s 口径伪影；纯 decode 每流基本平坦；revive 税直接量化**

- **口径确认**（src/server/stats.rs:89）：slot `tok_s` = `(generated-1)/(age - first_ns)`，即**自首个输出 token 起的生命期均值**，非瞬时速率。慢流值随时间单调爬升（10.7→18.5 / 14.4→27.1）正是该口径签名：请求早期被饿死段的等待被永久摊进均值。同快照 [13.6, 22.1, 27.5] 的行内"离散"不代表稳态每流不等——**它测的是各自的过去**。
- **纯 decode 曲线**（deccurve 全 boot 前 52min，pre=0 窗口；established-only 过滤剔除生命期 <15s 的新流，n=120 行）：
  | nd | rows | per-stream p50 | agg p50 | agg p90 |
  |----|------|---------------|---------|---------|
  | 1 | 10 | 22.5 | 22.5 | — |
  | 2 | 52 | 24.1 | 47.5 | — |
  | 3 | 58 | **23.0** | 70.8 | 97 |
  纯 decode 下每流 p50 在 nd=1/2/3 间平坦（22.5/24.1/23.0）：`decode_group` 合批本身几乎免费，**聚合乘算在无 prefill 干扰时是成立的**。偏置声明：established 过滤要求全部流已过暖机，nd=3 行的"共同纯 decode 窗"天然挑掉被 prefill 打断的组合，agg p50 70.8 是上包络不是均值。
- **推论修正**：此前"并发少时单流 TG 慢"的主体不是步率共享税，而是 ① tok_s 均值口径放大历史饿死感（观测伪影），② revive/prefill 共存窗（真实机制，T-13.20a）。纯 decode 地板 ≈ 23 tok/s/流 × nd，与 §13.20 步率分解（27 步/s 上限、tok/step≈nd）一致。
- **revive 税直接量化**（tseries2.jsonl，292s 完整窗，09:29-09:34Z，boot 第 87-92 分钟）：同 id 相邻 decode 行 dtok=1 的间隔分——
  | 类别 | n tokens | p50 | p90 | max |
  |------|----------|-----|-----|-----|
  | 冷首 token（state=reviving，age<8s） | 287 | **1996 ms** | 7980 ms | 16.7 s |
  | 暖尾（age>120s 非 reviving） | 5640 | 680 ms | 1775 ms | — |
  本 boot 12057 条请求中 **11397（94.5%）走过 reviving 态**——冷窗复活是主流量形态而非边角；每个冷窗进 decode 前先交 p50≈2s、p90≈8s 的复活税（专家回填+状态重验），这正是 §13.16"暖路 4.2s 税"在尾部的下限来源。
- **把手排序更新**：T-13.20a（riders 生效审计）解决共存饿死；revive 税的把手是回填 per-step 预算 + #598 resume-prefix 适配（我们 6 卡 PP + kv-host 形态不自动命中）；纯 decode 地板已接近步率上限（23/流 vs 27 步/s×1），**无 prefill 干扰时并发不塌**——修复目标是把共存窗从 0.07 步/s 拉回 ≥1，而非再动 decode 内部。
- 数据留存：/tmp/deccurve_full.jsonl、/tmp/tseries2.jsonl（ac922）；采样器 /data/work/legion/{deccurve.sh,tseries2.sh} 随 boot 到期。

**§13.20 补录③（10:2xZ）：T-13.20a riders 静态审计——失效面收敛到 3 个可判别假设**

审计范围：src/model/core/exec.rs:5336 `micro_chunks` 与 src/engine/lm.rs:15627 riders 门。6 stage 已由启动日志背书（`kept verify graphs' budget per stage budget_mib=[6 项]`），`--pipeline-groups 6` 走 stages>1 自动分支，`n_stages()>1` 成立；`--prefill-ring 3` 是专家 staging ring 非 KV 环，`kv_ring().is_none()` 成立。故 lm.rs 顶层 riders 门 `big && n_stages>1 && kv_ring().is_none()` 只在 `big` 上波动。失效面收敛为：

- **H1（预算短路，exec.rs:5337-5339）**：`budget_chunks` 在 riders 分支之前执行。gather 非 paged（exec.rs:2780 paged false，KV 走 gathered blocks），`set_gather_budget(keys)`（lm.rs:3670）默认 `budget(ctx_size)` = 单序列满 span（262K+）。共存步 gathered = Σ(decode 行 span≈各自 ctx 深) + lead chunk span。**若 3×深窗 decode + 1×197K lead 合计 > keys，budget_chunks 返回 >1 → `chunks.len()>1` 直接 `return chunks`，riders 分支永不可达**。此时 decode 行与 lead 被切进不同 step，而 decode 所在的小 step 又被排在大 step 之后 → 饿死。判据：探针打印共存步的 `(gathered_total, gather_budget, chunks.len)`。
- **H2（lead 非唯一 prompt 尾）**：`split_last` 要求 lead = groups 末位。groups 顺序 [decode, prompt0, prompt1…]（lm.rs:15072 起）；`--prefill-slots 2` 下两 cold prompt 共存 → lead=prompt1，riders=[decode, prompt0]，门仍过（lead.seqs 单序列）。**仅当 lead chunk 是 verify 行或 `taper::splits(seq.logits)` 为假**（chunk_logits 非 last_only）才失败。判据：`lead.verify`、`seq.logits` 形态。
- **H3（chunk ≤ micro）**：`seq.tokens.len() > micro`。micro = `micro_for(left.min(max_batch), stages)`，left.min=max_batch(32K) → micro 远小于 32K lent chunk，正常成立；仅 `--long-pipeline-micro 3072` 使 micro 大于实际 chunk 时失败。判据：`(lead.tokens.len(), micro)`。

**优先级**：H1 最可能（生产深窗 + 197K lead 的 gathered 天然大）且**唯一可由纯配置侧缓解**——若坐实，把手是给共存步放宽 gather budget 或让 decode 行不进 budget 分组（属上游改动，需提案）。**验证需一次 `RUST_LOG=debug` dev 复现**（探针脚本 `/data/work/legion/riders_probe.sh` 已备，只读抓共存瞬间的 stats 差分；exec.rs 内的 (gathered,budget,len) 三元需带插桩的二进制，等车道）。当前夜间窗口前先以被动采样不触碰生产。

**§13.20 补录④（10:1xZ）：T-13.20a 静态审计修正——gather_budget=0，H1 排除；riders 部分点火，量化吻合**

- **H1 排除（预算短路）**：本 boot 走 host-tier 非 TP 路径（启动日志 `KV cache: a host tier past the device blocks device_tokens=243840 host_tokens=1310720`，位于 load_once 内，src/engine/lm.rs:8863）。全仓 `set_gather_budget` 仅 4 个调用点（lm.rs:3670 TP-fit、3970 TP-slots、4208 managed-TP、tp_node.rs），均不在本路径——exec.rs:1453 构造默认 `gather_budget: 0`，`budget_chunks` 遇 0 直接返回单 chunk（exec.rs:3161），不切开。故共存步**进入 riders 分支**，失效点只能在分支内部门。
- **riders 部分点火（数据吻合）**：本 boot 累计 prefill 789 大步 / 3774 s（4.78 s/步）。若 riders 每大步点火，共存 185s 内 decode 应得 ~38 步；实测 13 步（0.07/s）——**点火率 ~1/3**。剩余 2/3 的失败门收敛到 `micro_chunks` 内部门（exec.rs:5346-5356）：① `seq.tokens.len() > micro`——共享步上限把 lead chunk 压到 `--max-batch-tokens 4096`（lm.rs:15095 `shared_step_cap`），而 `micro_for` 在 `--long-pipeline-micro 3072` 下 want=4096/(per_stage×6) 触底 clamp，尾 chunk（4096 % micro 或 taper 切后）常 ≤ micro → 不点火；② `taper::splits(logits)` 与 `lead.verify` 边界；③ groups 末位须为单 prompt（`--prefill-slots 2` 下两 prompt 共存时 split_last 取末位为 lead，另一 prompt 挤进 riders chunk——门过但 ride 预算 `micro - ndec` 可能被另一 prompt 吃光）。
- **即使全点火的收益上限要钉死**：riders 语义 = 每大步首个 micro-chunk 带一次 decode 行。大步 4.78 s → 每流 0.21 tok/s 上界。**riders 修通只能把饿死段从 0.07 抬到 ~0.21-0.38/s 量级，不能恢复 20 步/s 稳态**——真正的把手仍是缩小共存大步（lead 更短 chunk 让 decode 独立步见缝插针）或让 decode 走独立轮转窗（T-12.3 的原始动机，静态代码确认引擎无混步：decode_group 与 prompt chunk 永不同 Group，exec.rs:5357 的 split_batches 只在 decode-only 批内生效）。
- **裁决需求**：点火率与门 ①②③ 的分布需插桩（debug 计数器），等车道与授权窗口。被动侧已留 `/data/work/legion/riders_probe.sh`（pre>0&&dec>0 快照的 steps 差分，armed pid 3387026，25 min）。
- **口径连带修正**：§13.20 补录③ 中"若 riders 修通共存窗 → ≥1 步/大步（0.5-1/s）"低估了大步时长——按实测 4.78 s/步应为 0.21 步/s；对 TTFT 是止血，对聚合乘算不是解药。聚合的解在轮转窗/独立步穿插。

**§13.20 补录⑤（10:1xZ）：探针 255s 实测——饿死是 gated-bursty，非零吞吐；门②排除；revive 税占冷窗 wall ~45%**

- **riders 探针**（1s 快照，pre≥1 且 dec≥1，255s 窗）：共存聚合 decode 净吞吐 **32.7 tok/s**（非补录③静态口径的 ~0.2/s 上界），但形态极端突发：dt=87s gen=0 → dt=10s 补 63 tok/s；dt=31s gen=0 → dt=18s 补 ~60。**decode 在共存窗内是被门控后批量补发，不是被杀死**——此前"共存=饿死 0.07 步/s"（hist2 差分口径）低估了突发段的贡献，两者合并读：**共存窗内 decode 的有效时间占比 ~1/4，其余时间零步**。
  - 口径注意：rows 间有 pre/dec 集合进出跳变（revive 完成入 decode、prompt 让位），个别大 gap 的突发含 admitted-set 组成变化成分，精确值待插桩。
- **门②排除**（代码级）：`Logits::None.last_only() == true`（src/model/core.rs:733），中间 chunk 的 Logits::None 不否决 riders；非流式无 prompt_logprobs → lead 非 Tail → `taper::splits` 放行。
- **门③维持部分否决**：lead=完整 lent 步（micro 3072 下 13 个 micro-chunks）时 `tokens.len()>micro` 满足；失败分支收缩到 H2 变体（lend 态翻转瞬间 riders 门整体 off）与 `fit_big_step`（单卡大图适配把共享步 lead 压小）两条。
- **revive 税在冷窗 wall 的占比**（探针同期新请求）：revive 入列→首 token p50 4.6s，首 token→完成（~100 tok）p50 5.4s，prefill 段 p50 1.0s——**首 token 前的复活税占整条冷窗请求 wall time 的 ~45%**。与 §13.20 补录② 的 2.0/8.0s 分位一致（那里是 token 间隔口径，这里是 admission 口径）。把手顺位：回填 per-step 预算 + #598 resume-prefix 适配 > riders 平滑；后者解决的是突发毛刺（ITL 尾分位），不是均值。
- **对 D1/乘算目标的含义**：纯 decode 窗已证乘算成立（补录②，agg p90 97 @ nd=3）；共存窗均值 33/s 与纯窗 71/s 的差 = 门控空窗 × 大步带宽竞争。夜间 A/B 之外的下一个可动项是**缩短共存大步本身**（lead chunk 尺寸或 lend 分片），使空窗期 decode 能插入独立步——比 riders 微调度上限（~0.2 步/s）高一个量级，属上游改动需提案，等授权窗口。

### 13.21 b-2（R1：回填不等首步 / 链路 overlap）静态裁决——把手大部分已在上游，剩余为配置与代码级两项

裁决对象：b-2 立项假设「admit 后回填（staging→VRAM copy）等首个 step 结束后才开始，与 compute 不 overlap；应改为 admit 即启动、并与后续步重叠」。本轮以静态代码审计裁决，不改代码。

**结论一：admit 即回填的触发器上游已默认启用（#37 round-28），R1 的"不等首步"部分已是现状**

- `ExpertResidency::refill_at_admit`（src/residency/experts.rs:4893）= `tails_at_admit && !settle && restoring.is_some()`；其中 `tails_at_admit` 来自 `LEGION_DEBUG_TAILS_AT_ADMIT`，语义 `is_none_or(|v| v != "0")`（experts.rs:2857）——**未设置即默认开**。生产未设该变量，故本 boot 触发器处于武装态。
- 调用链：admit 路径 `src/engine/lm.rs:15518` `!self.lent && wait_refill_at_admit()`（`wait_refill_at_admit() = !short_restore`，lm.rs:14922；即短 prompt 恢复豁免，长 prompt 走此路）→ `exec.rs:6911 experts_step_unlent` → `experts.rs step_unlent`。注释明确：slot 线程只做 tails 映射（48 层 ~8 ms），after-step 把 RAM fill 的 copy 交给独立线程，与步并行。
- **残余差距定位**：copy 的"启动"已不等首步，但 fill jobs 的实际提交仍发生在**该 unlent 步的 after-step 阶段**（`step_unlent` 文档语义），即首步执行期间 RAM→VRAM 的 fill 流尚未开跑。R1 若仍要推进，精确表述应为"把 fill 提交从 after-step 提前到 admit 瞬间"，属代码级改动而非开关。

**结论二：「回填 per-step 预算」是现成 CLI，配置级 A/B 无需新造**

- `--expert-fill-per-step <LAYERS>`（src/cli/serve.rs:477）：每次 after-step 调度的 RAM copy 层数；CLI 默认 0 = 走内置上限，优先级为 CLI 值 > `LEGION_DEBUG_RAM_FILL_LAYERS` > `RAM_FILL_LAYERS = 8`（experts.rs:1228/2839-2843/7008）。**上游默认即 8 层/步，48 层回填摊到 ~6 步**，注释给出的动机正是"避免 restore 窗首几个 decode 步被单次大 copy 卡住"——与暖路 3.06s 税假设（§13.17）直接对应。
- 生产 argv 未显式设置该旗标 ⇒ 生效值 = 8。可做的 A/B 是 8 vs 16 vs 0（一次性全量）：8→16 缩短回填总墙钟但加深单步链路占用（与 prefill 跨岛链路争带宽，夜间链路饱和 75.9TB 背景需警惕）；8→0 是上游注释警告的形态。**排期与夜间 A/B 队列合并，不临时改 night 脚本**。
- 邻近把手 `LEGION_DEBUG_REFILL_TAILS_EAGER`（experts.rs:2855，默认关）：让 tails 提前 eager 映射。与 refill_at_admit 语义部分重叠，先不动，等 fill-per-step A/B 出数再评估。

**结论三：暖路 3.06s/轮税的归因维持 §13.17，b-2 的静态面已穷尽**

- 复核确认：hydrate / preempt / queue 三项在 §13.17 已出局；revive 1s 定时器票已关闭；#598 resume-prefix 维持 park（激活条件 `stages==2/tp_pair` 或 `stages==1+host tier`，本形态 6 卡 PP + host tier 组合不命中，见 docs/ac922-598-activation-check.md）。
- 剩余 2s 步界开销 + 尾部回填字节物理成本（25 GB/s 链路 ÷ ~34 MB/token）中，b-2 可作用面仅剩：(a) fill-per-step 配置 A/B（上述，零代码）；(b) fill 提交提前到 admit 的代码级改动（结论一的残余差距，等车道）；(c) 热专家 pin / 岛就近 staging（T-12.3 关联，另行立项）。

**验证状态**：本轮为纯静态审计，未改动生产与 dev；(a) 待下次授权切换窗口，(b)(c) 待编译车道。证据行号基于 bump-0101 基线源码。

**§13.20 补录⑥（10:5xZ）：探针 v3/v4——step 键位修正；共存段测量方法学定稿；当前窗纯 decode 36.8 步/s**

- **v2 键位错误定位**：`/v1/stats` 顶层无 prefill/decode；正确路径 `engine.prefill.{steps,seconds}` / `engine.decode.{steps,seconds}`（v1/v2 取 `d["prefill"]` 恒 null 的根因）。v3 修正后确证：本 boot 现况 decode 步率 `dsteps` 与 `dsec` 1:1（每步 1.0s 口径不成立——`decode.seconds` 是步数累计的镜像，**不可用作分母**；步率必须用 dsteps 差分 ÷ 墙钟）。
- **共存测量方法学（v4 定稿）**：v3 的条件采样（仅 pre>0&&dec>0 时落行）把"进入共存前的纯 decode 步"混进差分——v3 首读的 166 步/大步即此伪影，**不能据此推翻 hist2 的 13 步/185s**。v4（`/data/work/legion/probe4.sh`，全时 1s 采样）按相位配对：仅取相邻两行同相位且 dt≤3s 的差分，把墙钟切成 decode_only / coexist / prefill_only / idle 四类，各相位独立算 dsteps 速率与零步窗占比。补录⑤ 的"32.7 tok/s 净吞吐"同样含此混合污染，读值偏乐观，v4 数据出来后以其为准。
- **v4 首窗（891s，10:4x-10:5xZ）**：decode_only 722s @ **36.8 步/s**（p50 39）；idle 110s；prefill_only 59s（仅 2 大步）；**coexist 0s**——午后低流量，冷窗 prefill 与 decode 几乎不同时在场，共存样本需等晚高峰。纯 decode 36.8 步/s 与补录② 的每流 22.5 tok/s 关系：running≈1 时每步 1 token + MTP 补发摊薄，口径自洽。
- **排程**：v4 长跑 60 min×滚动（无状态冲突，只读 /v1/stats）；晚高峰（12:00Z+）后收割共存相位样本，裁决"共存是否仍 gated-bursty"与 riders 点火率上限的关系；15:04Z 夜间 A/B 不受影响。

### 13.22 受控共存实验（注入法）——共存窗 decode 严格饿死坐实，riders 点火 0 次；补录⑤ 的 gated-bursty 读值判定为混合窗伪影

- **实验设计**（11:47-11:58Z，生产带流量窗口内、用户授权自造用例）：先建 2 条稳定 decode 背景流（短 prompt、700 max_tokens、循环续注 `/data/work/legion/bg_loop.sh`），再注入单条 160K token 冷 prompt（固定词表、seed=77、`/tmp/coexist_inject.py`），v4 全时探针（`/tmp/probe4.jsonl`）按相位配对差分。实验后背景循环已停止，生产恢复原流量。
- **结果**：共存相位 **359 s 内 decode 步数增量 = 0**（两流皆然），同期 prefill 大步推进 20 次（~18 s/步，远慢于 boot 均值 4.78 s/步——深窗冷 prefill + 背景流共存时大步本身也变慢）；prefill 每次推进的瞬间配对采样 decode 均零步（20/20）。**riders 点火率实测 = 0**。
- **裁决**：
  1. **补录⑤ 的"共存净吞吐 32.7 tok/s、gated-bursty"读值作废**——v1 条件采样把进入共存前后的纯 decode 步混入差分，本实验用相位配对法证明共存期内 decode 是**全窗严格 0 步**，非"门控后补发"。补录⑤ 中"decode 有效时间占比 ~1/4"高估，实际 0。
  2. **补录④ 的"点火率 ~1/3"（13 步/185s）在本形态不复现**：该读值来自 hist2 差分（另一 boot、混合流量），其步数同样可能含相位混合；受控实验下 riders 分支 0 次点火，与静态审计一致——失败门收敛在 `micro_chunks` 内部（lead 被 `fit_big_step`/`shared_step_cap` 压小后 `seq.tokens.len() > micro` 不满足，或 lend 翻转瞬间 riders 旗标整体 off）。160K 冷窗 + `--max-batch-tokens 4096` 的 shared_step_cap 形态下，lead chunk ≤ micro 的概率极高，这是 0 点火的最简解释。
  3. **共存 = 调度层完全让位**：引擎当前语义下，冷 prefill 大步与 decode 行永不同步（exec.rs:5357 split_batches 仅 decode-only 批内生效），decode 要等 prefill 队列清空。这解释了历史观测"只有所有 PP 结束 TG 速度才上来"。
- **量化影响**：单条 160K 冷窗 = 359 s 共存 + 前后 prefill_only 段，期间全部 decode 流 wall time 被拉长 ≥359 s；agent 混流下每多一条并发冷窗，其余流的完成时刻线性后退。夜间 A/B（async vs noasync）判据仍是冷窗 prefill wall，与本票正交；**聚合乘算的解依旧是轮转窗/穿插（T-12.3 原始动机），riders 微调度在此形态下连止血都不生效**。
- **把手更新**：(a) 上游改动提案——decode 行与冷 lead 的混步（引擎语义级，需与上游讨论，暂缓提案先留档）；(b) 缩短共存大步：`--long-pipeline-micro` 3072→更小使 lead chunk 数增多、每次占用的连续窗变短，decode 在 chunk 间隙可见缝——**纯配置可 A/B，纳入下次授权切换队列**（与 fill-per-step 8→16 合并）；(c) 冷窗准入整形（夜间脚本已有 idle_wait 纪律，用户侧调度可错峰冷窗）。
- **遗留**：18 s/大步 vs 4.78 s/均值 的差值待拆解（冷字节物理成本 vs 共存争带宽），v4 探针继续滚动采集自然流量样本对比。

**§13.20 补录⑧（11:5xZ）：A/B 臂预备完成（配置级，零编译）——fill16 与 micro2048**

- 两个配置臂均在 ac922 上就绪，复用现二进制 `bin-tallyw0102/legion`（md5 0ec73c50db6c），argv 从 `/tmp/argv-async.nul` 派生：
  - `/data/work/legion/switch-async-fill16.sh` + `/tmp/argv-async-fill16.nul`：`--expert-fill-per-step 16`（默认 8→16，暖路回填税把手，§13.21 结论二）。
  - `/data/work/legion/switch-async-micro2048.sh` + `/tmp/argv-async-micro2048.nul`：`--long-pipeline-micro 3072→2048`（补录⑦ 的共存间隙把手——lead chunk 更短 → decode 独立步更易见缝插针；同时大步内 micro-chunk 数 +50%，验证与 §13.9 微批判负不冲突：那里判负的是 micro 6144 反向放大）。
- 排期纪律：不临时改 `night_ab.sh`。两臂作为夜间 A/B 终审之后的追加队列，需一次授权切换窗口；判据各钉死——fill16 看 revive→首token p50（目标 4.6s→<3.5s）与暖轮 prefill 段 p50（3.5s→<3s）；micro2048 看注入复测的 coexist decode_steps（0→>0 即门开）。

**§13.20 补录⑦（12:2xZ）：v4 nd 曲线证实纯 decode 批步率平坦——聚合乘算的机制根基本确认；缺口全部收敛到 prefill 共存窗**

- 背景流注入（受控 2 decode 流）后 v4 相位法 nd 曲线：nd=1 **36.5 步/s**（2834s 样本）、nd=2 **37.8 步/s**（608s）——步率随并发平坦（+3.5%），即**解码批内每加一条流，该流以近满速 ride 同一步**，聚合 token 乘算的机制与补录② 的 tok 口径（22.5/47.5/70.8 @ nd 1/2/3，p90 97@nd3）互相咬合。此前"聚合不乘算"的观测全部发生在**含 prefill 的混合窗**，非 decode 内部。
- 与补录⑥ 合读：**TG/聚合的唯一结构性缺口 = prefill 共存窗 decode 零步**（受控实验 0 步/359s，riders 0/20 点火）。已排队的解：micro2048 配置臂（大步碎裂造间隙）→ 夜间 async 终审 → fill16 臂（revive 税）→ 轮转窗（代码级，需上游提案）。nd≥3 样本自然流量下难凑，机制已明，不再专门凑样。

**§13.20 补录⑧（12:5xZ）：受控共存读数闭合——prefill 大步实测 11.9s（4096 cell 已是最小共享步），decode 每大步只进 ~1 token；micro2048 预期判负，主把手改指 prefill 每步专家字节**

- **gen 口径闭合**：受控窗（511s 共存，probe4 原始 gen 差分）gen=+79 tok = 冷请求自身 8 tok + 两背景流 ~71 tok ÷ 43 大步 ÷ 2 流 ≈ **0.83 tok/大步/流**——decode 行确实随大步每步前进 1 token（非指标伪影，是每大步一次 ride 的物理上限）。与补录④ riders 上限推算（0.21 步/s @ 4.78s 大步）同族：本窗大步实测 **11.9s**，上限更低（0.084 步/s）。
- **大步不是 160K 一口**：43 步 ≈ 3.7K tok/步 = `--max-batch-tokens 4096` 的共享 cell（lm.rs:15387 `shared_step=true` 时限一格，plan_step 注释"Steps shared with decoding rows keep one grid cell"）。**引擎已按最小共享步切分**，11.9s 是单 cell 的物理耗时：4096 tok × ~34MB/token 专家流 ÷ 跨岛链路 ~20GB/s ≈ 7s 链路 + 计算，链路饱和吻合（boot 累计 22.7GB/s）。
- **推论一（micro2048 预期判负）**：`micro_chunks` 是单步内的图级细分（"one graph of all of them"），不新增步边界；缩小 micro 不改变 11.9s/步与每步 1 token 的 decode ride。night_ab2 的验收 `coexist_decode_steps>0` 按此静态预期会失败——保留实验作为反证，但**主把手改指**：
  1. **降低 prefill 每步专家字节**（34MB/token 的路由换入换出 → 热专家 pin、岛就近 staging、prefill 按专家亲和分块）：11.9s→链路需求降一个量级后大步自动缩短，decode ride 频率同步上升。对应 §13 早前"prefill 16TB 重复搬运"立案。
  2. **在 prefill 步之间插入 decode-only 步**（轮转窗原始动机）：调度层每 N 个 prefill cell 让一个纯 decode 步（20-38 步/s 档），TTFT 代价 = 一个大步时长，聚合收益直接。属上游改动，先以静态设计稿提案。
- **riders 路线终裁**：即使门全开，收益上限 = 每大步 1 ride，已被现状实测（0.83 tok/大步/流）逼近——**riders 不是缺口，大步时长才是**。T-13.20a 插桩票降级为可选。

**§13.20 补录⑨（13:0xZ）：lend 语义裁决——大步期间专家缓存整借给 prompt，decode-only 穿插步需要部分 lend，属上游设计**

- `ExpertResidency::lend()` = `lend_for(usize::MAX, usize::MAX)`（experts.rs:4952）：长 prompt 的 lend 把缓存 VRAM **全量**让给 prompt 大步的 scratch/KV，`whole_lend` 时 `stage_min` 取 i64::MAX（experts.rs:4880，逐步就地读 host 专家）。这解释了为何共存期不存在"decode-only 步"的形态：引擎设计上把 lend 窗的全部 VRAM 押在 prompt 上，decode 行只能 ride 大步（0.83 tok/大步/流）。
- 因此"每 N 个 prefill cell 插一个 decode-only 步"的轮转窗方案，**必要条件是把整借改为配额借**（留 decode 专家驻留的一档 VRAM），影响 lend 的容量核算与 `fit_big_step`/`lent_cap` 全链——确认是上游设计级提案，非配置可达。提案素材：本补录⑧⑨ + 补录⑦乘算证据 + 参考仓 Volta early-copies 对照。
- 现网已开的相关把手（复核 argv）：`--prefill-peer-stage`（idle NVLink peer 代拷，上游背书 AC922 双链路 ~135GB/s）与 `--long-dataflow-peer/async` 均在场；受控窗单步链路需求 ~126GB/11.9s≈10.6GB/s 均值未饱和，说明大步时长还有计算/等待成分，peer-stage 之外仍有步内 overlap 空间（等夜间 A/B 出数后单列）。

**§13.20 补录⑩（13:1xZ）：注入 3-4 流补样——nd=3/4 读数存疑，不采信；13:09Z 已清场保持夜间 A/B 纯净**

- 为补 nd≥3 样本注入 3 条 4K-token 长答流（`/tmp/coexist_inject4.py`），v4 nd 曲线：nd=1 **37.6**（3800s）、nd=2 **37.8**（608s）、nd=3 **29.8**（仅 130s）、nd=4 **63.2**（511s）。
- **读数裁决**：nd=4 的 63.2 步/s 高于纯 decode 步率物理上限（~37-39，步时 ~27ms 不随并发缩短），必为口径污染——最可能 nd 分箱在流进出瞬间的相位错配（slots 计数相同但 admitted 集合不同），或该窗混入 MTP draft 路径的步态；nd=3 样本仅 130s 且同窗有真实流量 prefill 穿插。**两者均不采信**。可靠结论维持补录⑦：nd=1→2 平坦 37 步/s、token 聚合乘算成立。
- **挂账**：nd≥3 的干净补样需要（a）插桩区分 admitted-set 变化，或（b）夜间低流量窗 + 4 条注入流的受控复测。等 async 终审后的授权窗口一并做，白天不再注入。
- 13:09Z 注入流已全部终止（含残留清理），生产回到自然流量（running 0-1），15:04Z 夜间 A/B 条件纯净。

**§13.20 补录⑪（13:4xZ）：whole_experts 核查闭合——TP-pair 专属且架构白名单限 NemoChonk，生产 QFN PP 形态确定不命中，非可开把手**

- 问题：双 rank 各算半个专家的 whole-experts 路径（`Executor::set_whole_experts`）若在生产 6 卡 PP 命中，则补录⑧ 的 11.9s 大步已含双卡并行计算，优化预期要重估；若未命中，评估是否为可开把手。
- **裁决：不命中，且不可开**。调用链全仓唯一入口 `src/engine/lm/tp_pair.rs:72`（`Halves::join`），激活需同时满足：
  1. **`--tp 2` 或 `--tp-pair`**（`prefill_refused`，tp_pair.rs:318："needs --tp 2"）——生产 argv（/tmp/argv-async.nul，92 tok）无任何 `--tp*` 系参数，6 卡为 `--pipeline-groups 6` 纯 PP；
  2. **架构白名单 NemoChonk**（tp_pair.rs:310：`TpPrefill::Experts => ("experts", nemochonk::ARCH, "NemoChonk")`，非该架构直接 "is for NemoChonk only" 拒绝）——生产模型为 QFN（Qwen3.8-Flash-Next），静态即被拒；
  3. `--experts cache` + 非 CPU 设备（生产满足，但前两条已封死）。
- **实证一致**：生产启动日志 `legion-6-20270102-160145-async.log` 中 "tp-prefill experts: long prompts compute half of the experts whole on each GPU"（lm/tp_pair.rs:75 唯一 info 行）零命中；"one rank per GPU" 零命中。
- 连带澄清：`residency.whole_prompts`（mod.rs:483）仅由 `whole_prompts()`（tp_pair.rs:373）在 `--tp-prefill experts` 下置位，`cfg.tp_pair.is_some()` 是其前置（lm.rs:9621），不存在 PP 形态独立开启路径。
- **对补录⑧⑨ 无改写**：11.9s 大步 = 单 rank 就地读 host 专家（`whole_lend` 未置位时的常规路径），链路需求 10.6GB/s 均值、跨岛 PCIe 桥 ~23GB/s 已接近饱和的读数维持原判。whole_experts 的"双卡各半"收益属于 TP-pair（2 卡 NVLink 岛）形态，与本项目 3 卡×2 岛 PP 布局正交，不列入把手清单。

**§13.20 补录⑫（13:4xZ）：自然流量复现共存归零——pre=1 窗 0.071 步/s vs 纯 decode 39.45 步/s，45 个窗内 p50/p90=0；串行化是引擎常态而非注入伪影**

- 用 boot 后 probe4 全时采样（10083 行 / 2.89h，`pre` 标志 = 该秒 prefill 活跃）做自然态差分（脚本 `/tmp/probe4_natural.py`，dt≤3s 相位对齐，与补录⑥⑧ 注入实验独立）：
  - **共存窗**：86 窗、累计 1293s（占墙钟 12.4%），窗内 decode 步合计 **92 步 = 0.071 步/s**；45 个 ≥2s 窗的窗内步率 **p50=p90=0.000**（92 步几乎全部落在 pre 标志翻转的边界秒，非窗内）。
  - **纯 decode 窗**（pre=0 且 dec≥1）：6200s 内 **39.45 步/s**，与 v4 nd=1 曲线（36.5-37.6）同档（本口径含短请求尾窗，略高合理）。
  - 比值 ≈ **1:550**：prefill 活跃期间 decode 批不是变慢，是**全停**。
- 意义：补录⑨ 的 lend 整借结构结论获得自然流量背书——只要有一个 prefill 大步在跑，同引擎所有 decode 行只能 ride（每大步 ~1 token，补录⑧ 0.83 tok/大步/流）。暖路 wall time 的串行化税直接可算：本 boot 12.4% 墙钟 × 全部 decode 流停摆。
- 对把手优先级的改写：轮转窗/partial-lend（结构级）受益面 = 所有与 prefill 重叠的 decode 请求，非仅注入场景；夜间链的 micro2048 反证臂（night_ab2）判据 `coexist_decode_steps>0` 在自然态口径下同样可测（probe4 常驻，无需注入）。

**§13.20 补录⑬（13:5xZ）：修正补录⑨"整借"表述——auto-keep 部分保留已在生产生效（load 日志每卡 kept_mib 4.8-8.1 GiB），共存归零的瓶颈是调度许可而非 VRAM 核算；提案前提随之修订**

- **证据一（生产 load 日志）**：`legion-6-20270102-160145-async.log` 08:02:17 起每卡 INFO "expert cache: long prompts keep the hottest cached experts device=N kept_mib=…"（dev0 8092、dev1-4 5273、dev5 4843 MiB；08:02:53 MTP 头复测略降）。即 `--prefill-keep-cache` 未设时走 **auto-keep**（`lend_keep.is_empty() && !lend_need.is_empty()` → spread=true，experts.rs:2252），lend 时**保留最热专家槽位的 VRAM**，prompt 步只换入未缓存专家（Strata-AC922 miss-only 语义，serve.rs:611 注释）。
- **证据二（调用面）**：引擎实调是 `lend_cache(left_tokens, longest, …)`（lm.rs:15444 → exec.rs:6619 `lend_for(tokens, longest)`），非补录⑨ 引用的 `lend()`=lend_for(MAX,MAX)（4952 只是无参便捷入口）。PP 形态 `lend_spread_upto` 保持 usize::MAX（9010 行仅 tier/whole 分支写入），160K prompt 不会跌出 spread 界。
- **证据三（归零仍在）**：auto-keep 在场时 probe4 自然态共存仍 0.071 步/s（补录⑫）。结合 `lend` 文档注释 "No step may run while it lends; graphs built before it must be rebuilt"（experts.rs:4945）：**kept slots 保住的是 VRAM（decode 热专家不被逐出、restore 后免回填），但 lend 窗内调度器不允许独立 decode 步**——decode 行只能以共享步 ride（补录⑧ 0.83 tok/大步/流）。
- **结论修正**：缺口不在"整借 vs 配额借"（配额机制上游已有且生产在用），而在**调度层对 decode-only 步的许可**：需要的是"lend 窗内每 N 个 prompt cell 放一个纯 decode 步"的边界（graphs/表指向 kept slots 的重建成本是主要工程量）。`--long-lend-keep-mib` 类提案参数与现有 auto-keep/lend_need 重叠，作废；轮转窗设计稿（ac922-layer2-rotation-window-design.md）才是对应票。
- **附带发现（待验）**：NVFP4 scaled 层 **不能 lend tail**（experts.rs:5072-5077：pack 清 ids、staged_over_hole 整段 unmap，kept 行会读洞 fault）→ 生产 `--nvfp4-cache` 下这些层走 whole。auto-keep 的实际粒度与 scaled 层占比、以及"tail-lend 失败是否回退 whole-lend"需 dev 日志级核验，列入夜间后核查项。
- 提案稿 `docs/ac922-partial-lend-proposal.md` §Problem 同步改写（仅留档状态不变）。

**§13.20 补录⑭（13:5xZ）：修正补录⑬——生产全 NVFP4 scaled，lend 运行时 kept slots 归零（whole-lend），decode ride 大步的字节来自 staging 环共享；partial-lend 的真实工程量在 staged-view 镜像而非调度旗标**

- **触发**：细读 `lend_for` 的 mode 决策（experts.rs:5066-5085）：`Lend::Tail` 要求 `!l.scaled()`——注释明言 scaled 层 `pack` 清 ids、staged 视图来自 `staged_over_hole`（整段 slot 区 unmap），kept 行会读洞 fault，故"lends whole, which empties its table and points every expert at the staging mirror"。
- **生产形态代入**：模型为 QFN NVFP4（argv `--nvfp4-cache --nvfp4-stage`，08:02:16 日志 KV host tier 行确认分层 tier 在场）→ 全部路由层 scaled → spread 分支（5048-5065 的 `Lend::Keep` 逐层留整层）对**未 staged 的 MTP 头层**才可能命中，staged 路由层一律 Whole。**结论：补录⑬ "证据一" 的 kept_mib 日志是 load 期 auto-keep 规划意图（unscaled 假设下成立）；运行时 scaled 路径把 keep 计划架空，lend 窗内路由专家 0 驻留。**
- **因果链重写（共存窗）**：lend 整表指向 staging mirror → decode 行 ride 大步时，其 token 的专家读同一大步的 staged 拷贝（每 cell 4096 tok 的路由集合覆盖热专家，故 hit_rate 高、无需独立搬运）——这是 0.83 tok/大步/流的物理来源；**独立 decode 步若要跑，必须每步重拷本层全部路由专家**（`l.scaled()` 分支 pack 尺寸 = (n_expert+1)×bytes，5207-5210），按 61 层 × 每层 top-k 的集合估算远超 11.9s 大步摊到每 decode token 的边际成本——调度器禁步（"no step may run while it lends"）与该物理代价一致，不是纯保守。
- **对提案稿的再修正**：轮转窗/partial-lend 若要成立，先决条件不是调度旗标而是 **staged 视图支持带洞保留**（`staged_over_hole` 变体：heads 段保留映射 + 镜像索引跳过 heads 行），属 CUDA 内存布局级改动；或走 `--nvfp4-stage` 的反面（关 staging 就地读）——那会把 prefill 打回低速就地读（serve.rs:528-534 注释：far below it），判负。两条都重，**轮转窗的优先级评级下调为"结构性长线"，短期聚合把手回到已排期的配置臂与暖路税**。
- **待验（dev 车道，低优先）**：实测 scaled whole-lend 下"独立 decode 步重拷"的成本上界（单步 micro 重放 + 计时），给轮转窗工程票一个价格；不阻塞夜间链。

**§13.20 补录⑮（13:5xZ）：轮转窗价格锚——用生产日志字节几何定价三条路线，hole-tolerant keep 变体仍是唯一能让共存窗聚合乘算的把手（收益 1:550 → 数量级恢复），调度旗标路线判负**

- 生产几何锚（load 日志 08:02:23）：48 层 / 6 stage × 8 层、`experts=Cache`、ctx 262144、kv 1554560 tok × 16896 B/tok（24.46 GiB）。字节几何（request-done 行）：**prefill 53.3 MB/token**（4096-tok 冷窗 218.47 GB，即 staging 全层拷入）；**decode 3.96 GB/token**（暖态 16-tok 段 63.35 GB，MTP 多遍触碰计入触碰量，host 侧净流按 hit_rate 0.988 折后 ~48 MB/token）。
- 三条路线定价（nd=2 背景流、11.9s 大步共存窗）：
  1. **现状 ride**：0.83 tok/大步/流 = **0.07 tok/s/流**（补录⑧⑫ 实测）。
  2. **纯调度旗标插 decode-only 步**（不解决 scaled 层 unmap）：每 decode token 失去 VRAM 驻留，付全额 staging 冷拷 3.96 GB/token ÷ 岛内 host 带宽 ~20 GB/s ≈ **每流 ~5 tok/s**（nd=2 聚合 ~10，仍胜现状 70×，但被每步全层重拷封顶）。
  3. **hole-tolerant keep 变体**（staged 视图保留映射头，decode 复用驻留）：hit 从 0 回到暖态量级 0.6-0.99 → 每 token 净流 40 MB-1.6 GB → **每流 12-25 tok/s**，逼近纯 decode 39.45 步/s 上界（残余差 = kept 配额小于全缓存）。
- **裁决**：路线 2 的旗标改动小但天花板低（5 tok/s/流，且每步 pack (n_expert+1) 尺寸的重拷与 prefill 争同一条链路，可能反噬冷窗 wall）——**判负为独立把手，仅作路线 3 的调度骨架保留**。路线 3 的 CUDA 布局工程量（`Layer::pack`/`staged_over_hole` 变体 + 表镜像跳洞索引 + bit 门）是轮转窗的真正成本；设计稿 §Expected effect 的 1/8~1/2 收益区间按本锚重校准为路线 3 专属。
- 夜间链不受影响：night_ab（async 三臂）与 night_ab2（micro2048 反证）判据均是配置层 A/B，与本票正交；15:04Z 触发已核（night_start pid 3365289，sleep 至 15:04:21Z）。

**§13.22 补录⑯（01-02 16:2xZ）：PP 差距分析三处口径纠偏 + bump 至 fd8bb45c + b-1 验证臂就绪 + 夜间链 noasync 臂 argv 缺陷修复**

- **对"PP 1k = 跨岛 PCIe 打满"分析的裁决（部分合理、三处过期）**：
  1. **链路口径错位**：prefill 的专家流是 host RAM→VRAM staging，走 C2C（本插槽 68.5 GB/s、跨插槽 46-56 GB/s，docs/ac922.md 带宽表）；"23.1 GB/s 已打满"已在 lapilli-v100 研究 M4 节纠正为 C2C 口径 33-43% 饱和度。"两岛间 PCIe 4.0 x16 ~25 GB/s"描述的是 GPU↔GPU 桥，不是这条管子；"peer 形态几乎不过桥"同样不成立——对方 2 卡也从 RAM 流专家过 C2C，差别在遍数（层切分每 stage 每 micro-chunk 重流）不在链路种类。
  2. **M4 非"通路缺失"**：`--cpu-expert-share` 上游已合并（src/residency/cpu_share.rs，#268），POWER9/多卡默认 0；且 T4′ 票（docs/ac922-t4prime-nvfp4-host-kernel.md:56）已裁决 NVFP4 格式被 host 内核全拒（48 层×2 设备）、**prefill 臂判负**。重开 M4 的先决条件是 NVFP4 host 内核票，不是立项 cpu_share。
  3. **"spread keep 已生效"被补录⑭推翻**：生产全 NVFP4 scaled → `Lend::Tail` 门（experts.rs:5081）whole-lend，运行时 kept slots 归零；kept_mib 4822-8092 是 load 期规划意图。M1 对照必须引补录⑭/⑮。
  - 合理部分保留：并行形态是首要差异（研究 §0.2 原文）；深浅窗口径警告正确；暖尾税样本真实（属 §13.17 已立案税，非新发现）。补充一条对结论不利的既有证据：参考仓自身聚合也不乘算（8 路=2 路 1.64×，研究 §0.4），"聚合≈卡数线性"先验在同族最优实现里同样不成立。
- **bump**：上游仅前进 1 提交 fd8bb45c（#808 --spec-draft MTP 优先级修复，GLM-5.3-Flash only，对 PP6 QFN 零影响）；bump-0101 合并为 fa002e6b 并推送 origin。远端 githubfast 镜像 DNS 挂，车道 fetch 改直连 github.com。
- **b-1 验证臂就绪**：legion-wt-idlerefill 车道 merge fa002e6b（HEAD 4a77c898 = b-1 原型 × bump-0101 全量），重编 bin-b1-0103（md5 4b8bd6b7248c…）。臂物料：/tmp/env-b1.nul（生产 env + LEGION_DEBUG_IDLE_REFILL_POLL=1）、/data/work/legion/switch-b1.sh（argv=async 锁定线）、/data/work/legion/night_b1.sh（phase-3 验证：冷种子 150K→idle 150s→同会话小尾追问 ×3，判据 A=boot 日志 'refilled while idle' 命中 ≥1、判据 B=暖轮 prefill_seconds p50 vs 基线 2.84s；等 AB2-DONE 自动衔接，pid 3643302）。
- **夜间链故障与修复**：noasync 臂 argv（/tmp/argv-noasync.nul）尾部双 NUL → mapfile 产空串参数 → 进程秒退（PROC-EXITED，生产 8090 曾失联 ~3 min）。修复：rstrip 尾部 NUL 重写文件 + 批量给 29 个 switch-*.sh 注入 `A=( "${A[@]}" )` 词分裂防护。生产已以 noasync 臂恢复（pid 3629497 HEALTH-OK），SAMPLE=1 已出（16:21:53，177K/173K cached 暖轮 11.8s、decode 8.38——注意该 boot 为冷 boot，暖轮驻留未建立，不可与 async 臂 SAMPLE=2 的 47.5 直接互比）。

**§13.22 补录⑰（01-02 18:0xZ）：async 夜间严格 A/B 终审——噪声带，按 fb3 先例回退；b-1 验证改双臂设计**

- 协议：night_ab.sh，同二进制 bin-tallyw0102、同固定 seed 冷针（abcold 160K），async 3 样（15:04Z boot 起）+ noasync 3 样 + async 复测 3 样（消除 boot 顺序混杂），样本间 sleep600/120。
- 冷墙中位：**async=250s（249/251/235 + 首样 253 剔暖机）vs noasync=244s（245/244/243）**，Δ=+2.5%；|Δ|<8% 判据落噪声带。staged 字节两臂同为 6523 GB、model_gb_s 28-32 同分布——async 未改变每字节成本，与 §13.19 "归因错误"的静态复核一致（dataflow 路径只覆盖长窗 prefill 步）。
- **裁决**：`--long-dataflow-async` **回退**（fb3 先例：带流量判负一次 + 夜间严格对照不复现）。生产基线回到 noasync argv（/tmp/argv-noasync.nul，90 参数，锁定线守住）。§13.14/13.15 的 "+14-16% 步率" 读数作废为 boot 混杂伪影。
- 暖轮旁证：async2 boot SAMPLE=2 行（162K prompt，cached 161714，尾 768）prefill 4.54s / decode 35.8——与 §13.17 税带一致，无 async 依赖。
- b-1 验证臂（bin-b1-0103 = b-1 原型 × bump fa002e6b）改**双臂设计**：同二进制同 argv（noasync 基线），唯一变量 `LEGION_DEBUG_IDLE_REFILL_POLL`；判据 A=ON 臂 'refilled while idle' ≥1 且 OFF 臂=0，判据 B=FOLLOW 暖轮 prefill_seconds p50 ON ≤ OFF×0.85。等待 AB2-DONE 自动衔接（/data/work/legion/nb1.sh，pid 3721414 系）。
