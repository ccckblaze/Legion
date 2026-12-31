# Dashboard 修复同步到生产（待批准，勿自动执行）

本地分支 `dash-ui-1225`（fork ccckblaze/Legion）新增提交 `dd408226`：
"dashboard: spread a step over the seconds it ran, so slow steps draw a plateau"

修复内容（纯前端，无 Rust 改动）：
1. PP/TG 折线尖峰+空洞 → 慢步按自身 phase 秒数向后平摊，绘图成真实速率平台；已出点原位修订。
2. 图例去掉 "· left / · right"。
3. GPU 卡片区 LINKS 段默认展开（NVLink/PCIe 带宽曲线不再被折叠藏起）。

## 生产（192.168.168.171）同步步骤

前置：确认 `/data/Projects/LLM/src/legion-src-dashpolish` 在 `dash-web-polish` HEAD `090e1fb8` 且工作区干净。

```
cd /data/Projects/LLM/src/legion-src-dashpolish
git fetch fork dash-ui-1225          # fork = ssh://git@github.com/ccckblaze/Legion.git
git cherry-pick dd408226             # 只动 web/js + tests，无冲突预期
bash /data/work/legion/build-1227b.sh   # 重编译（web 资产内嵌，必须 rebuild）
```

换流：新二进制以 1227b 同参数启动在备用端口，冒烟（/health、一条短请求、打开 dashboard 目测 PP/TG 平台与 LINKS 展开）通过后按既有流程切 8090。

注意：cherry-pick 基线 `f54ea5f5` 若已在 dashpolish 谱系中（生产 1227b 即含 f54ea5f5），三文件改动可干净落位；若提示 web/js/dashdata.js 冲突，以 fork 版为准（本分支是该文件唯一编辑线）。

验证数据面：`node --test tests/web_dashboard.test.mjs`（47 项）；全量 web 测试 150 项已绿。

## 生产同步结果（12-27 夜间，实际落地为 bin-1227i）

- 1227h（49f985bf 基 + cherry-pick dd408226 + 重建 wall-bar 拆分 6c858e67）曾短暂上产（20:25，pid 3943955，HEALTH-OK 75s）。argv 冒烟通过、面板资产内嵌字段齐全，但随后发现：**上游 c53984a5 原始提交本身就没把 `hydrate_ms`/`preempt_ms` 加进 request-done 的 tracing 宏**——计时器累加、结构体字段、前端解析、测试全在，唯独发射行缺失。前端对缺字段是安全降级（三段墙条），所以不炸，但 revive/preempt 分段永远为空。
- 修复 `dd0eb96`（+2 行：`hydrate_ms = seq.hydrate_ms, preempt_ms = seq.preempt_ms`）→ **bin-1227i**，生产 argv 冒烟通过（clap 全收，仅因隔离无 GPU 退出 rc=1）→ 切产。
- 现产：**bin-1227i @ dd0eb96c**，log `legion-6-20261227-210839-legion.log`，短请求 0.48 s，request-done 行确认带 `hydrate_ms=/preempt_ms=`。
- 教训（切产纪律补条）：面板/日志字段类改动，验收不能只看二进制 embed 计数与前端解析——必须 grep `log_done` 的 tracing 宏确认字段真的在发射，或跑一条真实请求看日志行。
- 附注：本次夜间有一次多余的自重启切产（1227i→1227i，oldpid 检测在日志里可见），原因是轮询会话取消后状态误读重复执行了 switch。代价约 75 s 冷启动。改进：切产前先 `ss -tlnp | grep :8090` + `tr '\0' '\n' < /proc/PID/cmdline | head -1` 对比目标 bin，已一致则跳过。
- watcher 已修：`prod-tally` 与 `bytecurve-watch` v2 不再钉死单一日志路径，动态解析 :8090 owner 进程的 fd/1 目标；bytecurve 每小时采样 decode GB/token（判"字节膨胀是回归还是暖机暂态"的 4h+ 样本线）。

## 生产同步执行记录 4（12-29 上午，bin-1229d + lent-step-cap A/B 裁决）

- 面板修复 `9c0ccc4`（dash 请求表按 id 排序 + 速度轴抗尖峰，纯 web 资产）入服务器仓 `legion-src-dashpolish`；管道传补丁 + 5 文件 SHA 对拍（`git am` 在服务器 git 2.27 对新增文件 hunk 有已知怪癖，绕行 = `git apply` 排除 docs 文件 + 单独传文件）。Rust diff=0，A/B 单变量成立（d2717860..9c0ccc4 = 2 docs + 1 前端）。
- **bin-1229d**（版本串 `9c0ccc4c`，sha 30f8afa3…）：`/data/work/legion/bin-1229d/legion`。面板验收口径：`curl :8090/assets/js/dashdata.js | grep -c finishedByRequest` = 1（rust_embed 编译期嵌入，必须换二进制才带面板修复）。本地 `node --test tests/web_dashboard.test.mjs` 56/56。
- **A/B 受控风暴（abcap-storm-v3，seqcold→4×并发冷→24 暖探针）**，dec≥2 并发窗口径冻结统计（freeze-analyze.py v2）：
  - cap=16384（A16v3）：饿死 tot=427s/764s（55.9%）、≥3s 段 55.6%、top5=[22,20,20,20,20]s；暖探针长尾 wall=216.7/180.4/142.9s。
  - cap=8192（B8192v3）：饿死 tot=269s/645s（41.6%）、≥3s 段 39.8%、top5=[14,12,12,12,12]s；暖探针全程 ≤14.2s。
  - 冷窗 makespan：并发 4 冷 A=229-231s vs B=304-316s（cap 减半 ⇒ 单步设备时间减半、冷窗总墙钟变长——预期权衡）；seqcold 48.3 vs 107.4s 差异归因为大步撞帽吞吐差，非异常。
  - **裁决：8192 保留**。判据①②（≥3s 冻结占比 55.6%→39.8%、单段上界 22s→14s）方向明确；暖尾改善直接命中 wall time 目标；判据③④（boot 聚合、真实流量）待 12h+ 复采确认。
- **切换事故与修复**：switch-cap2.sh 首跑（10:03）TERM 旧进程后只等显存读数 <900MiB，但旧进程退场慢、新进程抢跑，KV host tier 分配 OOM 退出（free_gib 仅 3.8 vs 正常 13.9）。修复 v3：TERM 后**死等旧 pid 消失**（seq 90×2s）再走显存门。10:33 重跑成功：pid 546831 @ bin-1229d cap=8192，log `legion-6-20261229-103332-cap8192-final.log`，HEALTH 通过。
- 教训补条：切产脚本的等待门必须以**旧进程退出**为第一条件，显存读数只作二次保险；`pgrep`/`pkill` 模式会匹配发起命令自身的 bash -c 而行自杀（拆分引号模式规避）。

## 生产同步执行记录 5（12-29 午间，bump 上游 + bin-1229e）

- 上游 `eel/main` 增量 7 条全部合入服务器仓 `legion-src-dashpolish`（merge commit `d3532035`，`git merge --no-ff eel/main`，diff --check 无冲突）。要点：
  - **`e3d3df17 #697`：MTP head 长提示期间保留 cached experts**——lend 不再吃光 MTP 头层的槽位（自动 keep 对每 GPU 二次规划、staged 层保留 ≥50% cached 字节则头保槽）。直接命中 12-28 悬案"boot B 字节膨胀 ×2.3 / mtp_mib 53→76"的机制候选：深窗下 MTP 头专家被 lend 驱逐后每 token 重取即表现为字节/遍数膨胀。待 E 臂 4h+ bytecurve 与 decode GB/token 复采裁决。
  - `1698751d #1492`：POWER9 CPU 端 IQ1_S 正确性（8150 dev 车道 IQ3_S 同族内核路径受益）。
  - `ee6b63de #1490`：ring saves 在共享主机内存 GPU 上只取空闲量（新文件 ring_room.rs，与 --prefix-states-vram 交互，风险面低）。
  - 其余为 GB10/DGX Spark/L40S 平台项，不影响 AC922。
- **bin-1229e**：服务器增量编译 12m51s（共享 `tgt-1227b` 命中，验证了 worktree+共享 target 的提速路线），sha e8f003b5…，版本串 `d3532035`。冒烟 3 条深窗（bin-1229e-run @ :8099）：boot 聚合 decode 17.66 tok/s、无 <5 桶。
- **切产**：`switch-cap2.sh 8192`（就地升级 v3 门：TERM 后死等旧 pid 消失再走显存门，见日志 `OLD-GONE after 38s`）12-29 11:05 执行，OLD-GONE 38s → GPUs-free 2s → HEALTH-OK 81s。现产 **bin-1229e @ d3532035、cap=8192**，pid 559349，log `legion-6-20261229-110506-1229e-cap8192.log`；旧 1229d boot（pid 546831）留作回滚副本于 `bin-1229d/`。
- 观察挂起：`freeze-sampler.py E1229e-real`（8h 窗）+ bytecurve 每小时 decode GB/token——判 #697 是否压回字节膨胀（目标 <12 GB/token 暖态口径，见 12-28 分析）；W1 判据②③在本 boot 真实流量上复采。

## E 臂早期读数（12-29 11:21Z，bin-1229e boot 15 min，样本偏小、方向明确）

- **深窗 decode GB/token = 4.6-5.3**（7 条 pt≥100K 行；对比 12-28 膨胀期 22.4 / 旧基线 9.73）：12-28 分析①"每 token 流字节 ×2.3"的最大嫌疑闭环——#697 长提示期间保住 MTP 头专家槽位后，`draft.experts_streamed` 归零路径消失，字节回归低于旧基线。
- **boot 聚合深窗 decode = 51.5 tok/s**（n=7 全落 25+ 桶，<15 桶归零；判据③ 18→51 提前达标，判据② <5/<15 桶直接归零）；真实流量对照 12-28 同期 boot（16.36 / <15=58.0%）。
- **暖路每轮 prefill 税 med 2.96→0.82 s、p90 9.78→1.42 s**（warm-resume n=22，未命中 ≤3K 口径；hydrate med 0 ms）：12-28 分析②的"3.5-4.2 s 固定税"同被 #697+cap8192 组合压下——lend 不再驱逐 MTP 头 ⇒ 复活/重验链缩短。
- 冷窗读入 med 745 tok/s（vs 同法 12-28 口径 390）；MTP acceptance 0.832 / mean_accepted_length 1.84 / spec-k 2 门正常。
- 注意：boot 仅 15 min 且暖机偏置存在；8h freeze sampler + bytecurve 到点后复采，若 GB/tok 回到 >12 或聚合跌破 30 需重开本裁决。回滚副本 = bin-1229d（cap8192 同参）。

## E 臂 90 分钟复采（12-29 11:37 本地，bin-1229e boot ~92 min，真实流量口径补记）

- **boot 聚合 decode = 39.4 tok/s**（59 条完成，24643 tok / decode 时长和；12-28 A boot 同法 = **11.9**，判据③目标线 18 超额 2.2×）。
- **decode 时间分布**：<5 tok/s 桶 3.2 %、5-15 桶 15.3 %，合计 **18.5 %** vs A boot 的 **69.3 %**（判据②方向大幅成立）；25+ 桶占 81.4 %。per-req 均速 p10/p50/p90 = 5.0 / 11.8 / 50.1——p10 尾巴是完成时整窗均速含排队段，非 decode 稳态（稳态见下）。
- **暖路（cache≥95 %）逐条**：n=28，decode 中位 **48.7 tok/s**（12-28 A 期暖行 18.6 → 2.6×）、GB/tok med **4.96**（膨胀期 22.4 / 旧基线 9.73，判据线 <12 余量充分）、暖路 prefill 税 med **0.70 s**、hydrate 近零、revive 排队空（/metrics 200 可读，revive_queue_len 无堆积项）。
- 慢流归因：boot 期 5 条 <15 均为**冷窗**（pt 91K-195K 冷读，8.7-14.6 tok/s 整窗均速 = prefill 秒数主导，设计内）；1 条 9.3 暖流发生在 11:0x 并发 16 峰值段——并发峰值的瞬时让步与稳态回归并存。
- 工程备忘：`freeze-analyze.py` 在 `/data/work/legion/`（非 logs/），且其窗口需与 boot 后并发窗对齐（本 boot 的 dec≥2 窗集中在 11:05-11:25，11:30 后进入单流暖态）。
- 观察卫生（11:45 补）：本 boot `stage graph: paged_attn (node 39): CUDA launch failed (2)` ×9 + 一次 capture refused（CUDA 901，图转非 replay 路径）——同型错误 12-28 期 boot 即有 2 条、1229-final boot 4 条，属既有 paged_attn 图捕获回退而非 1229e 回归；回退后暖 decode 稳态 37-40 tok/s（roof 29-31 pct）无掉速，服务持续完成请求（id 45），判**非致命、观察项**。彻底消因需 dev 复现 graph capture 路径，与面板修复同性质，留作独立票。
- bytecurve 03:39Z 窗口（boot 94 min）全窗 p50 **6.80 GB/tok**（膨胀期同法 20.4）、warmsec p50 8.05 s；err=8 即上述回退，已计入非致命口径。

- 8h freeze（至 ~19:07）与 bytecurve 继续；夜间长窗再复采一次，判据维持"聚合 <30 或 GB/tok >12 持续"则重开裁决。

## 生产同步执行记录 7（12-29 傍晚，bump 上游 #748 → bin-1229f）

- **上游增量**：`d3532035..1cdee3bd` = 2 条——**#748（#1491）"keep one-user chat speed on a server that has served others"** + #749 NemoChonk pixtral 视觉塔（QFN 无关）。
- **#748 与本线挂账直接相关**：其描述的形态——"服务器服务过多个用户后，单个会话越来越慢：draft 深度集变更会把**所有保留的 one-user verify 图**重设（包括早前聊天的），后续聊天停留在过少的草稿"——正对应用户 12-28 诟病的"**并发较少时单流 TG 很慢**"与 12-29 生产日志的 `stage graph capture refused` 族（keep-graph 重建路径）。此前我们把低并发单流慢归因于暖税+轮转窗；若 #748 命中，则其中**uptime 相关的退化分量**由上游修复接管。验证判据（切产后 6h+）：同深度桶暖流 decode_tok_s 不再随 boot 龄单调下滑；`verify_kept` 侧重建频率下降。
- 本地 merge `f59b407b`（零冲突，两侧同内容）；服务器 merge `340f8026` 编译中（build-1229f.sh，共享 tgt-1227b 增量）。
- **面板全卡槽可见性——核验已在产兑现**：`GET /v1/stats` `gpus` = 引擎 6 卡（0,1,2,5,6,7）+ `host_gpus` = 外置 3/4（snapshot.rs:365 "rides in host_gpus only, dimmed on the web"）；现源码树已无 `PANEL_NVML_SKIP_UUID`（0 命中，早前修复已并入上游并删除该旋钮）。**该挂账关闭**。
- 切产待编译 DONE 后走 switch-cap 流程（BIN 指 bin-1229f，cap=8192 不变），结果回填本节。
- **切产完成（12-29 17:43 CST）**：build-1229f 12m42s rc=0（共享 tgt-1227b 增量）；switch-cap3（BIN→bin-1229f）TERM-old 559349 → OLD-GONE 38s → GPUs-free 2s → **HEALTH-OK 78s**，新 pid 706188，log `legion-6-20261229-174337-cap8192.log`，/health git=340f8026。freeze 采样器换臂 `F1229f-real`（8h，至 ~01:45），E 臂采样器退役。

## E 臂终窗读数（12-29 17:50 CST，bin-1229e boot 6.6h 全窗，#748 立项依据的正式结算）

按小时分解（warm = cached≥95%）：

| UTC 时 | 11-12 | 12-13 | 13-14 | 14-15 | 15-16 | 16-17 | 17-(cut) |
|---|---|---|---|---|---|---|---|
| warm GB/tok avg | 7.61 | 7.11 | **19.31** | 16.31 | 17.53 | 20.00 | **23.72** |
| boot 该时聚合 decode | 40.4 | 22.1 | 16.4 | 19.0 | 17.1 | 18.1 | **12.7** |

- **每 token 字节与聚合速度均随 uptime 单调恶化**——11:21 早期读数（4.6-5.3 GB/tok、51.5 tok/s）不是稳态而是 boot 起点；6h 后回到膨胀期水平（22.4 同量级）。全窗 slow-share 39.5 %、暖路 med 19.31。
- ~~裁决修正（12-29 17:50 初稿）：字节膨胀 = uptime 累积退化、#748 形态~~ **该归因已被 F 臂初读推翻（12-29 19:55 修正，见下）**：E 臂小时曲线 7.6→23.7 GB/tok 实为**白天流量爬升曲线**而非时间累积——GB/tok 与聚合速度是**负载相关**（深窗混流下 lend/refill 频度抬升每 token 字节），非 uptime 相关。
- **F 臂判据（明晨结算）**：同法小时分解，若 warm GB/tok 在 4-6h 后仍 ≤10 且聚合不再单调下滑 → #748 命中、悬案终闭；若小时曲线仍上翘 → 膨胀另有 uptime 源（候选：expert cache swap 累积、conv-tier held_bytes 逼近 cap 98 %），届时按新证据重开。E 臂 held_bytes=549.6/549.8 GiB（98 %）作为并发线索一并记录。
- 排除项（E 臂专家缓存对照）：swaps/hr 62→175190 但 **per-step 仅 0.030→0.047、hit_rate 0.99825→0.98193（仍 ≥98 %）**——expert swap 累积不是 uptime 退化的载体，膨胀路径不在 residency 侧，与 #748 的 verify-graph/depth 侧吻合；该证据支持 F 臂判据①归因。
- freeze 长窗饿死量子（dec≥2 窗 20927 s）：starved tot 17.7 % / ≥3s 16.4 %、top5 全 14.0 s（cap8192 顶格）——W1 判据①目标线 ≤25 % **达成**；残余饿死量子=单个撞帽步，轮转窗本体（层 2）仍是下一把手。

## F 臂初读与归因修正（12-29 19:55 CST，bin-1229f boot 2.1h，白天高峰负载，同法口径）

- **读数**：boot n=395、**agg decode 11.8 tok/s**、slow-share(<15) 57.1 %；小时 warm GB/tok avg 09Z=22.95(n=20) / 10Z=31.60(n=163) / 11Z=26.05(n=167)；bytecurve boot 口径 p50 31.4→27.3。健康：0 panic、1 条 paged_attn 图回退（既有非致命族）、hit_rate 0.997-0.999、revive_aborts/upload_fails 全零、conv held 511.7/512 GiB。
- **负载对照**：两臂各取 boot 后同 2h 窗——E 臂 warm-n=96、dec-hist 众数桶 1、pre-min 30.7 / run-min 179.4；F 臂 warm-n=350、众数桶 3-4、pre-min 63.2 / run-min 504.2——**F 臂并发密度约 2.8-3×**。E 臂 7.6→23.7 的小时抬升段（05Z 起）正对应午后流量爬升，非 boot 龄效应。
- **归因修正**：字节成本 = **负载相关稳态**（深窗混流下专家 refilled/swap 频度随并发上升：F 臂 swaps 随步数线性 0.03→0.047/步、E 臂同位 0.047）；"uptime 累积退化"假设不成立。#748（kept verify-graph 重设修复）**未被跨 boot 对照否证也未被证实**——对照基线本身不齐。
- **判据改写（替换 17:50 版）**：#748 效应裁决改走**同负载时段对照**：今晚 03:00-06:00Z（低流量时段）F 臂小时 warm GB/tok 若 ≤8（E 臂同钟点段 03-05Z 为 7.1-7.6 但含 boot 暖机偏置，明晚 1229f 同段可自对照）且白天高峰段聚合不再低于 E 臂同期 12.7-13.7 → 支持 #748；否则重开，候选源改为 (a) 高并发下 lend/refill 结构成本（→层 2 轮转窗/C 票）、(b) conv-tier held 99.9 % 顶格（新线索，E/F 两臂均 549.6-511.7/549.8 GiB 封顶，eviction 行为需查）。
- **对"生产符合预期吗"的量化回答**：稳定性面**符合**（切产 2h 无 panic/无数据错误/服务连续完成 395 请求）；性能面**未达预期**——高峰负载下暖流聚合 11.8 tok/s、GB/tok 26-31 与膨胀期同量级，说明 #697 的早期红利只在低负载兑现，**并发密度↑时字节成本↑的结构问题仍在**，即层 2 轮转窗 + C 票（反向 staging 预取）仍是主把手，且新增 held_bytes 顶格线索待查。

## 生产同步执行记录 8（12-29 20:10 CST，用户质疑"F 臂 wall time 退步？"的对照裁决）

**配置排除**：F(pid 706188) 实际 argv 与 E 臂 argv 文件逐参数 diff = **87 项全同**（脚本核对，仅 BIN 版本差 d3532035→340f8026）。排除配置漂移。

**负载混淆钉死**：F 臂 2.3h 完成 408 条 vs E 臂 6.6h 943 条——**F 窗负载密度 ≈E 的 3×**（run 行/分钟 504 vs 179）；freeze dec 直方图众数带 E=1-2、F=4。混流口径（同 prompt 带宽、不控并发）net-wall（剔 queue_ms）：100-170K E 24.9 → F 28.1（+13 %）、170-230K E 24.7 → F 34.5（+40 %）、p90 翻倍——该差值大头是负载结构（冷窗 n=12 vs E 末期低速段、深窗占比高），不能直接记在版本头上。

**同并发带对照**（dec-at-completion 分带，warm=cached≥95 %，脚本 `fair-compare.py`/`conc-band-compare.py` 已落 `/data/work/legion/`）：

| 并发带 | E warm-dec med | F warm-dec med | Δ | E pre-tax | F pre-tax |
|---|---|---|---|---|---|
| 1.5-2.5 | 25.1 | 23.7 | -5.6 % | 3.43 | 2.78 |
| 2.5-4.0 | 23.8 | 20.5 | **-13.9 %** | 3.63 | 2.57 |
| 4.0-7.0 | 19.8 | 18.2 | -8.1 % | 6.29 | 3.40 |

- 对齐并发后 F 仍有 **~8-14 % 暖流中位差**，且 F 尾速 max=26.5（E 同期 46+）——低并发高速尾暂时没出现，但 F 带 dec~1 样本仅 n=3，未构成"单流上限被压"的结论。
- 反向证据：F 的 pre-tax（暖路每轮 prefill 段）中位 2.57-3.40 s **优于** E 同期 3.43-6.29 s——#748 想修的"复活/重验链"方向没有恶化，暖路固定税继续收缩。
- **判读**：mix-shift 是主成分；残余 8-14 % 落在 decode 稳态（bytecurve p50 27-33 GB/tok vs E 早期 6.8，但 E 早期是低负载暖机窗，同为不可直比口径），**不足以在 2.3h 样本上给 #748 定回归罪**。#748 的正面判据（同深度桶暖速不随 uptime 下滑）要到 6h 点才有分辨力——自动复采已挂 23:45 CST（boot+6h，`/tmp/f-check.out`）。
- **决断规则（预登记）**：23:45 复采若 F 小时曲线仍单调上翘（GB/tok avg 逐时升）或同带暖中位与 E 差扩大过 15 % → 回滚 bin-1229e（同 argv 已留）并把 `co_init.rs verify_kept` 重建路径列为 #748 回归嫌疑向上游出票；若斜率平坦 → 维持 1229f，混流壁差归因负载结构，继续层 2 主线。

## 生产同步执行记录 9（12-29 23:35 CST，#748 裁决结算：维持 1229f）

**用户指令缩短观察窗口，以 boot+5h46m 既有数据结算**（预登记规则原挂 23:45 复采，数据形态已可判）。

- **主判据**：F 臂小时 warm GB/tok 曲线 09Z→15Z = 27.05 / 32.55 / 26.77 / 31.09 / 31.81 / 26.73 / 26.86——**平台振荡、非单调上翘**，命中记录 8 预登记规则的"平坦 → 维持 1229f"分支。boot 累计 bytecurve p50 尾段回落（29.29→27.90），聚合尾段回升 9.4→14.8。同带暖中位差未再扩大过 15 %（记录 8 表基线 -5.6~-13.9 %）。
- **健康**：panic 0、err 维持 1 条已知 paged_attn 图回退；14:39-15:09 出现 hydrate 尖峰（hyd_sum 14051→28418 ms、hyd_max 14255 ms），属冷风暴尾，同期 warm p50 未受影响（28.7→29.0），不单独立项。
- **conv held 顶格线索闭环**：日志证实 conv tier trim 正常——12:59:54-13:00:43 连续 trim（单次驱逐 29954 条，511.9→478.2 GiB），14:54 再 trim 1317 条回 510.6 GiB，hydrate upload 正常（149-161 ms/256 blocks）。512 GiB 封顶是 `ttl-min 0` + LRU trim 的设计行为，**非 eviction 故障**，从 #748 嫌疑表排除。
- **#748 结论**：维持 bin-1229f，回滚不触发。注明：平坦曲线只否证"uptime 累积回归"，#748 的**正面收益证明**留待明晨 03-06Z 低峰段自对照（手动 `python3 /data/work/legion/f-hourly.py <log>` 复采即可，不设常驻收集器；收集器 pid 765419 已终止）。E 臂午后上翘已归因负载爬升（记录 7），与本裁决一致。
- **主线回归**：层 2 轮转窗（聚合乘算唯一把手）+ C 票（TG→PP 反向 staging 预取）为下阶段主体；暖路 3.5 s 固定税（revive 补丁已在案 + 上游 #598 resume-prefix 适配评估）并行推进。

## 生产同步执行记录 10（12-29 23:55 CST，bump 上游 9 提交 → bin-1229g，切产带流量）

- **上游增量**：`1cdee3bd..74867a53` = 9 提交。与 QFN 生产相关：#746（borrow VRAM + `--decode-floor`）、#759（`--spec-block-window` 分布保持）、#760（单 NaN 行只终止该请求不炸服务器——稳定性正向）、#764/#768/#776 视觉件（QFN 走 pixtral 塔已含）。本地 merge `f150e7af`（零冲突，ggml 子模块指针无差 a05c9922），bundle 转运服务器（服务器无上游直连），共享 tgt-1227b 增量编译 13m04s rc=0。
- **`--decode-floor` 适用性钉死（重要前提）**：`slo.rs check()` 对 `--pipeline-groups > 1` 直接拒载（分组流水下一步不对应单流 ITL）。生产 groups=6 ⇒ **#746 的 decode-floor 半件不可用**，与 §二 SLO 旗标的结论一致且扩展到新旗标；#746 的 borrow-VRAM 半件面向 `--tp` 形态，我们 PP+lend 形态不适用。**冷风暴饿死的调度把手仍是自研层 2 主线**（W1 cap8192 已在产）。
- **切产**：switch-1229g.sh（BIN→bin-1229g，argv 逐字不变，cap8192 保留）。结果回填本节。
- **观察判据（G 臂）**：① 版本串 =f150f7af；② panic 0、ERROR 增量仅已知族；③ bytecurve 小时曲线延续记录 9 平台形态（26-32 振荡非单调）；④ #760 生效面 = 若再现 NaN 行应只见单请求 500 而非连接级异常。明晨 03-06Z 低峰段跑 `f-hourly.py` 做 #748 正面收益自对照（记录 9 遗留项，本 bump 一并覆盖该窗口的连续性注意：G 臂 boot 晚于该窗口，#748 自对照以 F 臂剩余 boot 或在 G 臂 03-06Z+ uptime>6h 后复采）。

## 生产同步执行记录 10（12-29 23:55 CST，再 bump 上游 → bin-1229g 切产，用户"推进下一步"）

- **上游增量**：`74867a53..` 之前区间 `1cdee3bd..74867a53` = 9 提交，核心相关件 **#746/#1409（borrow VRAM for long prompts' copies + `--decode-floor`）**、#759（spec-block-window 保分布）、#760（NaN 行杀请求不杀服务器）、#764（NemoChonk 大图提速）。ggml 子模块指针无差（a05c9922 不变，未动 CUDA 内核）。
- **本地 merge** `f150e7af`（dash-1229g = 记录 9 tip a8833a5e × eel/main，零冲突）→ bundle 转运服务器仓 fast-forward 同 tip → build-1229g.sh 增量编译 **12m54s rc=0**（共享 tgt-1227b 命中）。
- **切产（23:53 CST 带流量，用户凌晨调试授权内）**：TERM-old 706188 → 38s 退 → GPUs-free 2s → 新 pid 875128 **HEALTH-OK 78s**，log `legion-6-20261229-235311-cap8192.log`，/health git=f150e7af；冒烟 1 条 chat 正常完成；panic 0、ERROR 0。bytecurve-watch-v3 每样本自动跟随现产 log，明晨样本即 G 臂口径（无需重启监视）。回滚路径：`switch-1229g.sh` 的 BIN 改回 `bin-1229f`（或 `switch-1229f.sh` 原样可用）。
- **#746 适用性裁决（切产前源码核对，记入设计文档 §二 附录）**：`slo.rs check()` 明确 `--decode-floor` 与 `--itl-target`/`--ttft-target` 同族，**`--pipeline-groups > 1` 时拒载**——生产 groups 6 形态**无法直接启用**。两条路：(a) groups=1 对照臂（失流水并行，仅测量）；(b) 上游适配 PP 形态（需出票，发前需用户确认）。#746 的另一半"borrow VRAM for long prompts' copies"（Gemma --tp 形态的 copy attention 借历史显存，134K prompt 274→449 tok/s）**不在 SLO 门槛内**，对 QFN PP 是否生效待 G 臂日志观察（`image_room`/`slot_backing` 路径）——G 臂的净增价值预期主要在 #759/#760 稳定性与默认路径微调，非 decode-floor。
- **与层 2 主线的关系**：§十七/§18.1 已证步序类机制（W2 轮转、SLO 步预算）在 groups>1 形态全被门槛拒载——**层 2 轮转窗 + P1（Finish 相位 state 拷贝/快照遮蔽）仍是自有把手主体**，上游 SLO 族只能作 groups=1 形态的对照参照。P1 真身复核（f150e7af 源码）：`lm.rs:16805` close 路径 `copies` 批 = join 重排 + `save_end` 快照，随后同步 `exec.copy_states(&copies)` + `saved.settle()`——`clock.lap(Phase::Finish)` 已在 copies 组装后、copy_states 前打点，**debug 计时小件比 §十 预想更省**：只差把 copies 条数/字节与 settle 耗时分项。
- **G 臂观察挂账**：明晨 03-06Z 低峰段 `python3 /data/work/legion/f-hourly.py legion-6-20261229-235311-cap8192.log`（脚本改名无关，读参数 log）对照 E 臂同段 7.1-7.6 GB/tok 基线，一并结算 #748 正面收益 + #746..776 增量净效。

## 记录 11（中期，2026-12-30 01:30 CST）— G 臂 bin-1229g 观察 + P1/C 票落地

### G 臂 boot（23:53 CST 切产，pid 875128，git f150e7af）
- 健康：panic 0 / err 0；HEALTH-OK 78s；/health git=f150e7af。
- 小时曲线（agg tok/s）：15Z 5.9（冷尾）→ 16Z 10.4 → 17Z 13.2，随晚峰负载爬升，无塌方。
- 暖路口径（boot 后 30-80min，ct≥8，n=160）：tg p50=15.9 / p90=24.3；
  暖路 prefill 税 p50=5.06s / p90=12.86s（与 F 臂 4.2/13.8 同档，无回归）。
- **暖 GB/tok p50=14.3k（E 臂 22.4k 字节膨胀回归在 G 形态消失）**；
  bytecurve-watch v3 已自动跟随 G-log（16:09Z 首样本 p50=26.15 为 boot 暖机值）。
- MTP：/v1/stats by_position [[51,46],[3,2]] → 接受率 ~0.90 健康；refit mtp_mib=346（正常）。
- freeze G1229g-real（4715s 窗）：starved 36.5% vs F 臂 34.7%——同档；
  证实星死非版本项，是层 2 结构项（W2 已判负，不回头）。
- 03:15Z g-lowpeak（876618）与低峰后 g-post（914506）双定时器在位，
  结算 warm GB/tok ≤8-10 判据后转正式记录。

### P1 状态拷贝计时（bit 中性，随下个 bump 窗口带产）
- `Executor::states_copy_bytes`（src/model/core/exec.rs）+ finish_step 分项 debug 行
  （src/engine/lm.rs）：copies/saved_copies/states_mib/copy_us/settle_us。
- debug 关时零开销；错误路径语义不变（Err 照旧短路）。
- 验证：本地 macOS check 两文件零报错（其余 30 错为 Linux-only API 既有环境差）；
  服务器 Linux release cargo check 0 error（7m05s，tgt-1227b）。
- 提交：本地 dash-1229g 55748139 / 服务器 9c414631。

### C 票设计稿（PP↔TG staging 预取）
- docs/ac922-c-stage-prefetch-design.md：窗头提前一步定型 → copy stream 预取缺失块 →
  budget 记账；分 B1（revive-only，低风险先行）/B2（decode 全量）；门禁 same bits。
- 提交：本地 099b0efa / 服务器 acbc57f3。

### MTP issue 草稿（未提交，待用户确认）
- docs/ac922-mtp-draft-cost-issue-draft.md（本地 5337cc27）：dev draft 段单价异常 +
  生产接受率/mtp_mib 复核正常，问题独立。发前必须用户确认。

### 纪律备忘
- warm30 采样器因 ssh heredoc 未落盘（已知坑，改用 scp+setsid 修复于 g-post）。
- g-lowpeak 前不切产；今日无生产切换动作。

## 记录 12（2026-12-30 08:40 CST）— bump-1230：上游 26 提交 + PR #765 面板收编合并完成，bin-1230 编译过

### 合并
- 上游 eel/main 74867a53→ac2d4844（26 提交）合入 dash-1229g，合并提交本地=服务器=`7e61a038`（双仓 tree 一致 `66116cf1…`）。
- 含 PR #765 面板线收编（web 面板 5 文件全取上游，我方特性已在上游内）、#1521 DFlash random/#766、#1486 NVFP4 experts/#777、#763 control token、restart 处理（history.rs 取上游）、revive-clock bank 修复（preempt.rs 取上游）。
- 冲突处置与失误修复：lm.rs/serve.rs 曾被整文件 --theirs 覆盖丢自研，已按 ours diff 重放——lm.rs 复活 bank（hydrate_ms 记账）+ admit Revive 冲突选 ours；serve.rs 5 块（admin-key 文档/sanitized_launch_args args_os 版/redact_args camel+URL 全套取 ours，redact_tests 取上游版=与旧版一致）。
- 全量 ours 行集审计：43 个 src 文件，仅 history.rs 24 行（上游 tests 覆盖，接受）与 serve.rs 5 行（有意丢弃的旧版 redact）缺失；admit_skip/dedup_inflight/long_micro/states_copy_bytes 接线双仓 grep 归位。
- web：node --check 全绿，上游 web 测试 71/71。

### bin-1230
- 服务器 build-1230.sh 编译 rc=0，12m53s（08:06→08:19），`--version` = `0.1.0 (7e61a038, cuda on)`，`--admit-skip/--long-micro-*/--dedup-inflight` 在位。产物 /data/work/legion/bin-1230/legion。

### 生产基线（正式更新前留档，用户要求）
- /data/work/legion/logs/pre-bump-stats-1230.json（boot 29975s，pid 875128，bin-1229g）。
- 当时 2 流 decode（139K/210K prompt）：单流 23.6-24.8 tok/s，聚合 73.8；decode 6.73 GB/token、6.40 ms/step；expert hit 98.2%；spec by_position [[187,166],[3,2]]（acc 88.8%）正常；latency itl p50 36.2ms / ttft p50 5.51s；prefill 空转（decoding-only 时段）。

### 状态与下一步
- 未切产（无授权 + g-lowpeak 03:15Z 红线在位：876618 采集器、914506 g-post 正常）。
- 待用户授权后：备用端口冒烟→切产；或按用户指示继续无卡项（C 票编码挂账）。

### 补记（08:45 CST）— C 票口径修正与等待状态
- 生产 argv 核实已启用 `--paged-piece-shadow`（piece 双缓冲、copy 走 side lane）：
  C 票 §2 的"步内同步填充"前提对分层 prefill 不成立，净增益收窄为跨窗提前下发与
  revive 路（B1）。已写进 docs/ac922-c-stage-prefetch-design.md §7（本地 8a5808d9 /
  服务器 7b9a9c66）。实施前先用 P1 分段量化 staging 占比，<5% 则降为观察票。
- 上游复核：eel/main = ac2d4844，与本地合并基线一致，0 落后，无二次 bump 必要。
- 双仓 tree 一致 a54ce4cc；bin-1230（1f3778c8e3ff…，383MB，version 7e61a038）就位；
  P1 调试行已确认编入（strings 命中 "step-end state copies"）。
- 切换预案 /data/work/legion/switch-1230.sh 已备好（md5 630d0959…），脚本内置红线
  闸门：无 g-lowpeak.done 直接 REFUSED 退出，防误切毁自对照窗。
- 生产基线（切换前，boot 8.3h）：聚合 tg 73.8、decode 6.73 GB/tok、pp 420 tok/s、
  itl p50 36.2ms、ttft p50 5.5-6.6s、expert hit 0.982、3 decode 流无排队。
- 当前等待：g-lowpeak（03:15Z 触发）+ g-post 自动收尾；切产仍需用户另行授权。

### 切换 delta 清单（bin-1229g f150e7af → bin-1230 7e61a038，切后归因基线）

f150e7af 是 40581f20 的祖先，生产 bin 已含全部我方引擎改动（admit-skip/dedup/
long 族/F1+F3/P1 除外）。delta = 上游 26 提交 + P1 + 面板收编，其中**改变运行时
行为**的只有：

- `ea1df6f8` #1498 repetition_penalty 连 prompt 一起计（HF/vLLM 语义对齐）：仅影响
  显式传 repetition_penalty≠1 的请求；presence/frequency 不变。
- `ac2d4844` #1500 聊天文本不得作为 control token：解析侧正确性修复，防注入。
- `6c03ecf2` #1486 NVFP4 expert cache 按 size 生效：生产已给 --nvfp4-cache，
  该提交明确"给了 staging flag 时仍由原 flag 决定"→ 对我们无行为变化。
- #1494/#1495 draft trees / DFlash RNG：生产走 --spec mtp，不触碰。
- P1 states_copy_bytes + step-end debug 行：bit 中性（仅 debug 档多打一行）。
- 其余全部为 dash/cli-secret-masking/文档：显示面。

结论：切 bin-1230 是"面板+修复"级切换，引擎性能路径与 G 臂一致，
切后 4h 数据可直接与 G 臂自对照，无需另立基线。

## 记录 13 — bin-1230 切产（2026-12-30 09:22 CST / 01:22Z，用户授权）

- 旧 boot G（bin-1229g pid 875128，uptime 8.5h）TERM 后 4s 退出；bin-1230 以
  cap8192/同 env 拉起：pid 1088505，log
  /data/work/legion/logs/legion-6-20261230-092228-cap8192-b1230.log，health 84s。
- 第一次拉起失败教训：launch 脚本必须传 /tmp/env-prod-1229d.nul 的 env
  （env=None 丢 CUDA 库路径 → "6 GPUs asked for, 0 found"）。launch1230b.py 已修。
- 采集器处置：旧 g-lowpeak/g-post 已杀（放弃 G 臂 03-06Z 窗；决策依据：切换前
  f-hourly 显示 20-23Z 凌晨低峰 GB/tok 已收敛 13.6-13.7，E 期 22.4k 膨胀大头为
  高峰流量画像成分，低峰自对照边际价值下降）。新 h-lowpeak 重锚 bin-1230，
  11:15 CST 触发写 h-lowpeak.out/done。bytecurve 自动跟随新 log。
- 切后即时读数（uptime 14-19min，带流量）：聚合 tg 93.7-95.9（切前同时段 73.8），
  decode 6.59-6.63 GB/tok（切前 6.73），expert hit 0.977-0.983，无排队；
  4 流并发时单流 1.9-6.5（聚合不乘算的并发塌缩症状仍在，=层 2 结构项）。
- 门禁：serve redact 单测 6/6 通过（--bins redact，rc=0）；P1 debug 行受
  DEBUG 级门控（生产 INFO 零开销，符合设计，量化走 dashboard host-time 相位）。
- 切后 delta 归因基线见上一条"切换 delta 清单"。

## 记录 14 · bin-1230 切后结算（暖税裁决 + 低峰自对照）（2026-12-30 CST）

### 暖税 G/H 对比裁决：无回归，差异纯为 tail 组成效应（已定案）

- 工具修正：taxwin.py 的 utcnow 过滤在生产负载空窗时把窗口截空（G 臂 n=0、
  H last-40m n=0），改为"日志内最大时间戳−窗口"锚定后 G last-2h n=230、
  H last-40m n=93 正常出数。
- 表面值：G last-2h tax p50 3.67 / p90 11.32；H tax p50 4.86 / p90 11.11。
- 同深度分桶（prompt−cached 尾 token 数）单位税 s/tok p50：
  | tail 桶 | G n / tax/tok | H n / tax/tok |
  |---|---|---|
  | 0-300    | 78 / 0.0087 | 31 / 0.0084 |
  | 300-999  | 69 / 0.0061 | 29 / 0.0061 |
  | 1000-3000| 63 / 0.0054 | 28 / 0.0054 |
  | ≥3000    | 20 / 0.0034 |  5 / 0.0033 |
  四档全部重合（≤4%），tax p50 差距完全由样本 tail 组成偏移解释。
  **结论：bin-1230 相对 bin-1229g 暖路每 token 重验证成本无变化，无回归。**
- hydrate 分流（G last-2h）：hydr=0 n=228 tax p50 3.55；hydr>0 仅 n=2。
  H boot 全量 hydr>0 占比同样 <2%。revive 定时器税在稳态暖路已消失
  （F1+F3+上游修复链保持生效），暖税本体确认为**尾 token 重验证流量**，
  与 prefill 有效速率 ~30-48 GB/s（对 decode ~530-630 GB/s）的带宽效率
  落差同源。该结论把"降税"把手从 revive 修补转向尾 prefill 路径本身
  （即 #598 resume-prefix 类机制的 QFN 适配评估，挂账不变）。
- H boot 附带读数（02:06Z，uptime 44min，3 流 decode）：聚合 tg 83.4、
  decode 6.68 GB/tok、step 12.17ms、hit 0.980、run/pref/wait 3/0/0、
  全 log 零 panic/ERROR/CUDA error。日志含 host tier + staging 行，
  --paged-piece-shadow 已确认在位。

### 低峰自对照（h-lowpeak，待 03:15Z 触发后补记）

- 采集器：sleep 6660 已布防（pid 1089538，09:24 CST 起），11:15 CST 对
  bin-1230 log 跑 f-hourly，写 h-lowpeak.out / h-lowpeak.done。
- 判据：E 基线低峰 warm GB/tok 7.1-7.6；G 臂低峰 13.6-13.7；
  H 臂若 ≤13.6 且无膨胀趋势 → 字节膨胀项关闭；若 ≥18 → 重开 #592 嫌疑票。

（低峰数值补记见下。）

### 记录 14 补记（11:20-11:25 CST，低峰快照与三票结算）

- **触发链事故**：h-lowpeak 的 `sleep 6660` 挂在交互 ssh 会话里，会话退出使 sleep 存活到点
  但后续采集命令未执行（done 缺失）。11:19 CST 手动补采等价快照落 out/done，h-post 随即自动收口。
  教训：布防必须 `setsid nohup … </dev/null` 脱离会话，hpost.sh 即按此拉起并验证在位。
- **低峰暖路字节判定（本窗核心票）**：bin-1230 低峰（03:15-03:20Z）decode GB/tok =
  **6.72**，优于 E 基线 7.1-7.6，远优于 G 臂低峰 13.6（E 期 22.4k 高峰膨胀读数至此完全归因
  为流量画像成分而非引擎回归——三臂低峰自对照闭环）。step ms 12.2-14.1、expert hit
  0.981、聚合 tg 71.6-83.4 随并发浮动，无排队。
- **bytecurve 收敛轨迹**（bin-1230 log，全口径 GB/tok p50）：boot 01:39Z 27.35 →
  03:09Z 20.48 单调下降并趋稳，warmsec p50 21.6-23.2，err=0，hyd_max 199.4s 为冷复活
  单条离群（与 hydr 分流一致），无新增 hydration 税。
- **稳定性**：boot 后 118 分钟 WARN/ERROR/panic=0，queue 正常，生产形态维持。
- **暖税结算口径**（并入记录 14 主体）：尾 token 分桶 tax/tok 四档 G/H 全等
  （0.0087/0.0061/0.0054/0.0034 vs 0.0084/0.0061/0.0054/0.0033 s），H 表面 +1.2s
  为流量尾长构成差异；剩余把手 = 重验证带宽效率 ~8.6× 缺口（R1/#598 方向 b 票）。

### 记录 15（12:20-12:50 CST，tok/step=1 根因裁决 + D1 备妥 + R1 拆解）
- **§12（设计文档）**：`decode.steps` 语义定案——whole step 每步计 1（exec.rs:4997），
  pipe 轮次每行出列计 1（exec/pipe.rs:668 `steps += run.exited`）。tok/step=1.00 为真实
  服务序（读法 A），非口径伪影。聚合不乘算机制 = **出列串行化**：每轮 1 piece 入、稳态
  1 行出 ⇒ 聚合上限 ≡ 1/轮时（57-80 tok/s）与 c 无关；加行只拉长每行出列周期。
- **上游勘误**：serving.md:52 原文为 4×V100 min-group **1** 在 C=3 更快（95 vs 79）；
  早前"1→2 得 95"为方向误读。6 级形态（生产）与上游 4 级不同，D1 依据改为本节串行化
  模型（假设实验+判据+回退线），不引上游数字。
- **S1 修正**：MTP 门（spec.steps=18/drafted=29 vs decode 41.2 万步）为 `--spec-max-batch 2`
  设计行为（≥2 行解码即停草稿；qwen4exp 离散多卡形态闸门保持 default_mtp_gated）；
  draft phase 全程 83.8s/3.19h（0.73%）成本可忽略，**不立项**。连带：pipe 形态 MTP
  永不生效，MTP 价值只在 whole-step 段兑现。
- **D1 备妥（待单次授权重启）**：`/tmp/argv-prod-mg2.nul`（仅 min-group 1→2，其余 88 参数
  一致）；`/data/work/legion/launch1230d1.py`（sed 自 1230b，log 名 cap8192-mg2，py_compile
  OK，health 90s 轮询 + 失败回显尾 20 行）。切换流程：kill 1088505 → d1 launch →
  uptime≥60min 后 concH/strate 分层复测。判据：tok/step 离开 1.00（c4→2/c5→3）或回落
  whole step；回退线：c2 聚合不升反降 / prefill 尾化 → 回滚 1230b。
- **R1 拆解**（`docs/ac922-r1-resume-prefill-breakdown.md`）：conv-tier 状态 hydrate 已异步
  （producer 预发读盘+SHA；批量 copy per-stage fan；budget 256/1024 同墙钟）——无缺口。
  真实缺口 = **专家 refill 无 resume 触发点**：refill_experts 仅 idle 路径（lm.rs:11757）与
  lend 归还后（13937）调用；resume 深窗的 unbacked 专家槽等尾步现流（C2C 1.4-1.5 GB/s），
  即尾段 46 vs 396 GB/s 单价差候选。修复卡：revive 计划定型处向 hydrate staging 线程下发
  `refill_unbacked_for(route_set)`，新开 `--expert-refill-budget`，same-bits 口径，估 1-2 天。
- **生产现状**（3.19h boot）：0 告警；run3/dec2/pref1/wait0；decode 41.2 万步/5700s，
  GB/tok 6.78；与 12:16 speccap 快照一致。

### 记录 16（14:31-15:40Z / 22:31-23:40 CST，D1 已切产 + 60min 分层终判 + PP/TG 互斥新发现）

- **D1 执行**：22:31:08 CST 按单次授权切换 `--pipeline-min-group 2`（bin-1230 同版,
  pid 1376144，其余 88 参数与 1230b 全同）。上线核验全绿（6 卡/65 env/0 panic）。
- **60min 分层终判**（23:31 CST，ppxg-mg2.jsonl 2358 行，§十口径）：

  | dec | tok/step | agg tok/s | mg1 基线(§十一) |
  |---|---|---|---|
  | 1 | 1.96 | 35.7 | 56.8（tok/step 1.00）|
  | 2 | 2.10 | 64.6 | 57.8（1.00）|
  | 3 | 2.94 | 79.8 | 77.8（1.00）|
  | 4 | 2.02 | 88.4 | —（组2×2 整除）|
  | 5 | 2.51 | 100.3 | —（组3+2）|

  **主判据命中**：tok/step 全面离开 1.00，聚合随并发单调爬升（64.6→100.3），
  出列串行化上限被打破。整体 gen/steps=2.41-2.46。
- **暖税非劣化**：taxwin H-all n=183 tax p50 3.45（G 窗 3.67），last-40m 3.59——
  持平；但 warm-tg p50 24.2→21.8（-10%），GB/tail-token 0.37→0.52。**归因**：
  boot 内 23:12-23:23 冷风暴窗出现 3 次 `stage graph paged_attn CUDA launch
  failed (2)` + 1 次 capture refused（graph 降级为 eager replay），历史 boot
  全为 0；错误未扩散（此后 15 分钟无新增），conv 计数器全零。降级损失与 -10%
  候选损失源。但 mg2long 分段（0-2500s vs 2500-5400s，错误点在 2499/3034/3138s）显示
  错误后段 tg p50 21.7→22.5、queue p90 1049→79 ms、wall p50 34.5→19.9 s——后段全面更优，
  故 capture 降级非 warm-tg 退化的主因（退化主要是 H/G 时段流量构成差）。mg1 两 boot 该
  错误为 0、mg2 出现 3 次，仍**另立 graph-capture 内存观察票**。D1 判定：**保留 mg2**。
- **PP/TG 互斥新发现**（proadv.py 200s 细分采样，dec×pf 桶）：
  - prefill 在场时 decode 聚合塌到 0.1-0.3 tok/s（dec=2 pf=1 段 70s：TGagg 0.3、
    PP 551）；pf=0 段 TGagg 58.6-77.5、dev 带宽 240 GB/s。**两组数据证实用户观察**：
    ① PP 期间 GPU 近乎轮流（双并发 pf=2 时 PP 聚合 509 < 单并发 585，无乘算）；
    ② PP 与 TG 不 overlap——stage 引擎把 decode 步完全让给 prefill 批。
  - 23:07 快照全 boot 归因：PP 1216.6s（58.8% 墙钟,470 tok/s），TG 795.6s
    （38.5%，聚合 96.2），draft 0.63%，residual 2.1%。step_phases exec 1636.7s
    为绝对主体。**长请求 wall time 的主要构成 = PP 份额 + 互斥等待**，
    TG 本身不慢（itl p50 36ms）。
- **D1 结论**：min-group 2 保留为生产默认。下一步把手（优先级）：
  ① PP/TG overlap（prefill 分片让 decode 步穿插，即"互斥塌速"票）——
  对 wall time 贡献最大（PP 占 59%）；② PP 内部并发乘算（双 prefill 509<585,
  stage 级 prefill 分组是否同样受出列串行化约束，需 pipe.rs prefill 侧同型分析）；
  ③ R1 专家 refill 先行回填（暖税 3.5s 的构成里 resume 现流部分）。

### 记录 16 补（15:52-16:30Z / 23:52-00:30 CST，D1 终判收口：mg2 保留）

- **uptime 80min 复核**：分层表与 60min 窗一致（c2 2.11/62.4、c3 2.95/79.9、c4 2.02/89.1、
  c5 2.51/100.3；gen/steps=2.42）；09:22 boot 无样本、无新 CUDA 错误（冻结在 3+1 条）。
- **mg2long 分段**（同 boot 前/后 2500s）：queue p90 1049→79 ms、wall p50 34.5→19.9 s、
  tax p50 24.1→17.6 s、tg p50 21.7→22.5——冷风暴散去后全面改善。
  BASE_1230B 对照段无效（`legion-6-20261230-092205-*.log` 仅 350B=秒挂 boot，
  当日有效 1230b 数据在 `092228` 文件，mg2long 的 BASE 路径需修正，遗留）。
- **终判**：D1 主判据（tok/step 离开 1.00、聚合随并发爬升）命中且稳定；暖税 taxwin
  tax 非劣化（3.45 vs G 3.67）；queue p90 达标（79ms<5s）；唯一告警 = 23:12-23:23
  冷风暴窗 3×paged_attn CUDA launch failed(2)+1×capture refused（16GB 卡图捕获显存
  短缺，同 12-26 E3 症状），此后 30 分钟无扩散。**判定：min-group 2 保留为生产形态**；
  graph-capture 显存压力立观察票（若明日复发→考虑 `--keep-vram-free` 或 capture 预算）。
- **下一票（PP/TG overlap）静态入口**：`step_piped`（lm.rs:11621 起）与
  `riders`（lm.rs:14833：big 步才有骑手；非 big 时 prompt alone）⇒ 互斥发生在
  plan 层的 chunk 组装，非 stage 硬件层；proadv 的 pf 桶 dev 21-27 GB/s vs
  纯 decode 240 GB/s 证明 prefill 期间 GPU 大面积闲置是调度留白而非物理约束。

### 记录 16 再补（16:10-16:35Z / 00:10-00:35 CST，R2 机制静态拆解完成）

- **互斥的代码根因**（非 bug，是两层设计的叠加，QFN 生产形态命中最劣组合）：
  1. `pipe.rs:144`：`can = prefilling.is_empty() && !self.lent && can_pipe()`——
     任何 prefill 在场，整个轮转管道退出，回退同步 `step()`；
  2. `lm.rs:14618/14833`：prompt 剩余 ≥2048（默认 `long_prompts.min_tokens`）→ big 步；
     riders 把 decode 行编为 lead 大步的**第一个** micro-chunk——每大步 decode 只推进 1 行，
     步长 ~2-3 s（lead=micro_for(32768,6)=3072×~11 micro-chunks）⇒ proadv 实测
     pf 窗 TGagg 0.1-0.3 的理论值 = c×1/(大步时长) ≈ 0.3-1.0，吻合；
  3. lend 全程（`lm.rs:11297` 归还前不重启轮转）⇒ 冷 150K prompt 一次 lent 大步
     期间 decode 近似冻结（id=196 tok_s 2.49 实例）。
  4. `--itl-target` 系 SLO 与 `--pipeline-groups>1` 互斥（E2 已判负）⇒ 配置层无解，
     确认结构性把手。
- **可调面清点（上游既有旗标，零代码）**：`--long-micro-per-stage`（默认 2.0；调小→
  大步切更短→decode 推进频率↑、冷 wall↓）；`--long-pipeline-micro`（现 3072；调小
  →micro-chunk 与单轮时延↓，rider 占比↑）；`--prefill-round-robin`（多 prompt 公平，
  输出位级不保证同，E 系已验 slots 档）；`--long-lent-step-cap`（现 8192）。
  **R2-A 候选 = `--long-micro-per-stage` 1.0 A/B**（mg2 同 boot 内只动此值），
  预期：pf 窗 TGagg 0.3→1+、冷 wall 变化 ≤5%；执行需切换授权。
- **R2-B（代码票，待立项）**：非 big 步时 prefill 与 decode 混排进轮转（`can` 条件放宽
  + 混排步的时延模型），属结构改动，收益上限=pf 窗 decode 完全不停。
- **观测延续**：ppxg 采样守护（pid 1413283）已挂——旧采样器 00:43 自停后无缝续采至
  08:22，字段扩至含 pfs/ptok/itl/ttft，支持夜间 wall-time 归因与 c≥6 峰值分层复测。

### 记录 16 续（00:15 CST，R2-A 定量模型与备用件设计）

- **rider 节奏推导**（exec.rs:4077 注释：riders 组"作为第一个 micro-chunk 先行"）：
  big 步 = lent 态的 8192-token 步（`--long-lent-step-cap 8192`），micro=
  micro_for(8192,6)=clamp(683→2048)=2048 ⇒ 每步 4 micro-chunks；decode 行只在
  首 micro-chunk 各推进 1 token ⇒ 行速率 = 1/(步时长)。冷路单流 iso=1180 tok/s
  （12-26 复测）⇒ 8192 步 ≈ 7 s ⇒ **预测 0.14 tok/s/行**；proadv pf 窗
  2-3 行实测 TGagg 0.1-0.3 ⇒ 吻合。E4 风暴暖行 0.57-1.2 对应更小步的形态。
- **R2-A 假设**：PP 聚合速率由 roof（≈550-600 共享 / 1180 iso）决定、与步大小无关
  （E4/E5 已证并行不乘算）；步长只影响（a）decode 推进频率（∝1/步长）与（b）
  每步 fill/drain +3 轮（上游注释：64K 两段 vs 单段 +9%）。⇒ **`--long-lent-step-cap
  4096` 应把 pf 窗 decode 抬 ~2×，冷 wall 代价 ≤9%**。判据：pf 窗 TGagg ≥0.6、
  冷 request-done 的 prefill_seconds 分布退化 ≤10%、无 CUDA capture 新错。
  （注意与 E3 判负区分：E3 动的是 `--long-batch-tokens`（非 lent 路径）且彼 boot
  图捕获降级放大损失；lent_step_cap 只切 lent 大步。）
- **备用件（就绪待授权）**：由 `/tmp/argv-prod-mg2.nul` 单点替换 8192→4096 生成
  `/tmp/argv-prod-r2a.nul`；launch 变体 `/data/work/legion/launch1230r2a.py`
  （sed 自 launch1230d1.py，日志名 cap8192-r2a，health 轮询+失败回显）。
  **执行需用户单次授权**（重启）。若授权不可得，则等明早自然无流量窗或流量空闲时提出。

### 记录 16 再补 2（00:25 CST，interf.py 干扰-速率回归：R2 收益上限定量）

- 工具：`/data/work/legion/interf.py`（md5 7b6cd595，本地 tmp/interf_remote.py），
  行级重叠口径 f = (请求 decode 窗 ∩ 他请求 prefill 窗)/decode 窗，本 boot 286 行：

  | f 桶 | n | tg p50 | 均值 |
  |---|---|---|---|
  | 0-0.1 | 132 | 27.2 | dwin 10s |
  | 0.1-0.2 | 22 | 23.0 | |
  | 0.2-0.4 | 63 | 19.4 | dwin 67s |
  | 0.4-0.6 | 30 | 15.2 | |
  | 0.6-0.8 | 12 | 11.8 | dwin 195s |
  | 0.8-1.0 | 27 | 23.8（反常，疑交错短干扰被平均化，待复核）| |

- **收益上限**：暖路（pfs≤20）2h 实际 decode-sec 10893s，全清零干扰理论 6501s
  （@28 基准）⇒ **≈4392 decode-s 损失 = 暖墙钟的 ~32%**；冷请求（pfs>20）15 条损失
  1509s。R2-A（步长 8192→4096）理论上收回一半 = 暖路总墙钟 -15% 量级。
- 判定链更新：R2-A 判据补一条——interf 复跑 f 0.2-0.8 各桶 tg p50 抬升 ≥20%。
  备用件就绪（见上节），等授权。

## 记录 17（12-31 00:40 CST，interf 反常桶归因 + mg2long 对齐对照 + R2-A 备用件就绪 + bump-1231 车道）

- **interf f0.8-1 反常桶已归因**（`/data/work/legion/interfdiag.py`，md5 5c8b9984）：
  全行口径下 f0.8-1 桶 27 行里 dwin p50 仅 41s（vs f0.6-0.8 的 159s）——大 f 桶混入
  一批**短 decode 窗**行：其墙钟被 prefill 尾段主导、tg 字段按整窗平均反被抬高，
  属分母效应而非干扰不存在。限定稳态（dwin>15s）后该桶 tg p50 = **12.0**（n=20），
  再限暖深窗（pfs≤20）= **14.6**（n=16），单调性恢复：f0→27.2、0.1-0.2→24.0、
  0.2-0.4→19.4、0.4-0.6→15.2、0.6-0.8→10.9、0.8-1→14.6*（*小样本+长窗残余）。
  收益上限口径修正为暖路稳态 decode-s 损失 **4391s/2h ≈ 暖墙钟 32%**（与记录 16 再补 2 一致）。
- **mg2long 对齐对照修正**（`/data/work/legion/mg2long_fix.py`，md5 5e25d87b，BASE 参数化）：
  旧 BASE 指错 boot（092205 空文件）。改以 092228=1230b(mg1) 有效 boot、按 boot 相对偏移对齐分段：
  | boot | 段 | n | tax p50 | tg p50 | queue p90 | wall p50 |
  |---|---|---|---|---|---|---|
  | MG2 | 0-45min | 124 | 22.11 | 21.4 | 937ms | 26.1 |
  | MG2 | 45-90min | 134 | 16.50 | 24.1 | 76ms | 19.9 |
  | MG1 | 0-45min | 94 | 15.47 | 23.0 | 863ms | 23.2 |
  | MG1 | 45-90min | 97 | 14.17 | 25.6 | 28ms | 18.7 |
  同偏移段 MG2 相对 MG1：tg -1.5~-1.7、tax +0.9~+2.3、wall +1.2~+2.6s——但两 boot 流量构成
  不可比（MG1 后段 n=1716 为日间高峰），且 MG2 首段含冷风暴；**维持记录 16 结论**：mg2 保留的
  主判据（tok/step 爬升、聚合分层）成立，暖 tg 差异不构成回退依据，R2-A A/B 才是下一步定量裁决。
- **R2-A 备用件就绪**：`/tmp/argv-prod-r2a.nul`（88 段，仅 seg3 值 8192→4096，diff 核对过，
  md5 d4f33268）；`/data/work/legion/launch1230r2a.py`（AUSE 指向 r2a nul，日志名 cap4096-r2a，
  py_compile OK）。切换需用户**单次授权**；当前生产在途请求非零，不满足空闲纪律。
- **F1 在产确认**：bin-1230 `--version` = 7e61a038；源码 `conv_tier.rs:2770`（rolling 16-word
  schedule 注释）与 `state_cached` 缓存路径均在位；本 boot CUDA error 计数冻结
  （launch failed 3 + capture refused 1，无新增）。
- **bump-1231 车道**：worktree `/data/Projects/LLM/src/legion-wt-bump1231`，merge eel/main
  （7e61a038..0f3f2fbe 共 8 提交：#1528 kv-host-tokens×tp2 + QSA raw keys 入 RAM、#1529 无
  max_tokens 用余上下文、#1504 MTP draft-temperature（带回 mtp_draw.rs，经核实为上游主线文件、
  与我们此前删除线无冲突——merge 干净无冲突标记）、#1513/#1518/#1520/#1486）。
  子模块 ggml a05c992 经母仓对象库 fetch 检出。编译中（build-1231.log，tgt-1231）。
  面板分支 cc/dash-ui-1225（远端 HEAD 5f6b60ba）已是本分支祖先，无需再合。

## 记录 18（12-31 01:10 CST，bump-1231 上线 + 采集链重建 + R2 互斥再现场证据）

- **bump-1231 已切生产**（空闲授权窗口）：00:47:29 stats 命中 run=0/wait=0，
  `launch1230e.py`（BIN=bin-1231、argv 仍 /tmp/argv-prod-mg2.nul=单变量 bump）。
  首启失败：TERM 旧 pid 1376144 后其 VRAM 未即时释放，新进程 conv-tier restore 撞
  stage1 0.7GiB 显存缺口退出（非 bump 回归）；00:50:19 二次 kick 成功接管。
  验证：health git=9d9e958d、6 卡 boot、KV host tier 行在位（#1528 路径活着）、
  冒烟出 token、20min 内 42 条 request done、capture/launch 错误 2 条且与 mg2 boot
  同型同节点（node_43 paged_attn，冷风暴窗）——维持"观察票"不升级。
- **日志**：`/data/work/legion/logs/legion-6-20261231-005019-mg2-1231.log`（cur-log 指针已更新）。
- **采集链**：ppxgmg2.py 硬编码死 pid 的教训 → `ppxg1231.py`（key 读 /tmp/prod-api-key.txt，
  md5 db69b6ea，pid 1444310，输出 ppxg-1231.jsonl，7.2h 自停）；proadv pid 1443428
  （3600s→proadv-bump.jsonl，已续 round2）。
- **R2 互斥再现场证据（bump 后仍 cap8192）**：proadv round2 pf=2 在场窗口 dpfs≈345s、
  proadvs≈0.1/s——双并发 prefill 的 lent 大步把 decode 每步推进压到 ~0，与 §3 机制预测一致
  （pf=0 段 proadvs 回到 22-28/s）。这是 R2-A 切换后应直接改善的量：pf 窗 proadvs ≥1/s。
- **早期性能读数（270s 窗，样本小仅方向性）**：GB/token 4.71（mg2 全窗 10.39）、
  tok/step 1.62（mg2 1.25）、聚合 18.7（低并发段 conc≈1.2 且 pf 占 67% 时间）——
  #1504 mtp_draw 若生效应显现在 GB/token；需 ≥2h 暖样本再判 bump 是否中性/正向。

## 记录 19（12-31 01:4x CST，D1 同步完成 + PP≈550 下限的预算拆解与官方差集）

- **D1**：记录 18 已 scp→服务器 legion-src-dashpolish commit（199d77b4，md5 81bf0d49 双侧一致）。
- **PP 550 定性闭环（三 boot 同型，非 bump 回归）**：solo-cold prefill 恒
  545-606 tok/s 且严格线性（61K→112s / 113K→206s / 174K→313s）。机制核算（bump boot
  日志实测参数：6×PP、micro=3072、kept_mib≈8015/卡、cache 49 层 62.7GiB、
  stage 权重仅 0.71GiB/卡）：
  - 每卡 lend keep ≈ 8015MiB ÷ 22KiB/专家 ≈ **374 专家/层**（512×top8=4096 候选中
    ~9.2% 命中）→ 每 3072-token pass 仍需 host→VRAM 重流 ~91% 专家字节
    = **~30.6 MB/token**（与 ppbytes 实测 33.3 吻合，decode 6.7 的 4.6×）。
  - 19.5 GB/s 聚合 ÷ 6 卡 ≈ 3.25 GB/s/卡 ≪ NVLink 单卡 ~64 GB/s：**字节成本 × 每
    chunk 全量重流** 钳速，链路远未饱和——550 = 该形态的工程下限，非硬件上限。
  - 官方 Q4_K_XL 4 卡曲线（8K 4370→123K 7997 越大越快）的对照前提不同：其每卡权重
    ~7GB 常驻（cache 小），长 prompt 无需 lend 大缓存；我们 NVFP4+cache 62.7GiB 形态
    lend 即驱逐，走的是 staging 重流路。`docs/tuning-multi-gpu-prefill.md` 同样钉死
    "每 micro-chunk 重流本 stage 全部专家（~19GB@64GB/s）"为 PP 形态固有成本。
- **与官方命令差集（4x-Q4_K_XL run 文档 + 6 卡适配）**：我们有
  `--long-dataflow --long-dataflow-peer --hc-fuse --qsa-* --ple-ops --long-pipeline-micro
  3072`；缺 `--prefill-peer-stage`（文档级 gap：run 命令行未含，代码注释称 AC922 双链路
  135 vs 70 GB/s、same outputs；且其实现走 peer::pairs **TP 配对语义**，6×PP 下预期
  warn"no other stage GPU on this GPU's node"→空转）、缺 `--long-micro-even`（+2-3%，
  greedy bytes 变）、缺 `--nvfp4-ada-prefetch`（sm_89-only，V100 不适用）。
  `--long-dataflow-async` 文档明言"3-4 GPU 以上长 prompt 用它"——**我们有 6 卡却未开，
  待核**（需查其是否只在 lend 路径生效）。
- **候选杠杆排序（按改动风险）**：
  N0 `--long-dataflow-async`：文档推荐形态、same outputs，纯 argv，零代码。先核实其对
    PP-6 生效路径 → 备品 R2-B。
  N1 `--prefill-keep-cache 12288`（auto 预算之上强制多保热专家）：命中 9.2%→~14%，
    PP 流减 ~30%；文档明示 greedy outputs 会变（与 0 不同但同为有效缓存尺寸）。
    需 dev 三门禁 → deepprobe。**首选实验件**。
  N2 NVFP4 权重 `--experts copy`（decode 期 gather-then-compute）：runbook §372 曾测
    tg 无改善（fetch=copy 时代数据）——低优先。
  N3 自研"双岛 staging 预取"（record 15 C 票）：peer::pairs 语义确认不适用 PP 后，
    真机会有（GPU0-2 node0 / 3-5 node8 双岛内 NVLink 全连）——需代码工程，维持 3-5 天票。
- **下一步（无卡）**：读 long_dataflow_async 在 PP 的执行路径；核 `prefill_keep_cache`
  与 auto plan 的交互（显式值是否覆盖 measured keep）；N1/N0 备品按 R2-A 流程制作。
- **记录 19 补充（01:4x-02:0x，量化收口 + 审计工具定位）**：
  - proadv-bump2 分层复测：pf=0 / pf=1 / pf=2 窗口 prefill 流字节恒
    **32.4-33.2 MB/冷token**（6 卡聚合，= 5.4-5.5 MB/卡/token）——pf 并发不改变
    单位字节，纯"每 chunk 全量重流"形态确认。
  - keep 预算跨 boot 恒定：1229e/1230/1230b/1231 四 boot `kept_mib` 全部
    8015（dev1-4）/8780-9468（dev0/st5），need_mib=710/1440——auto plan 稳定，
    非 bump 变量。
  - **超额流字节之谜**：按 slots 均摊 8 层/卡（62.7GiB/6，2.33 MiB/专家），
    keep 8GiB → miss 23%，理论流字 ≤2.4GiB/卡/chunk(3072)=0.79MB/token；
    实测 5.4——**≥2× 超额**。候选解释：whole_lend 全量 pack（`Lend::Whole` 默认，
    每 chunk 拷全部 512 而非 miss 集）、ring/stage_pieces 重复计、decode 交错计
    入 pexp。裁决工具现成：`--lend-audit 1|2`（experts.rs:3371）+
    `LEGION_DEBUG_WHOLE_KEEP=0`（A/B 同输出）——**下个 dev 车道窗口跑**。
  - 旗标核实：`route_gate` 去重仅 n≤gate 且 pieces=0 的短步生效，3072-chunk
    不去重（代码确认）；`lend_need` 无 CLI 入口（serve.rs:1417 恒空）→ 预算只能
    经 `--prefill-keep-cache`（lend_keep 显式值，走 else 分支绕 auto carve）或
    旗标组合间接调。`--prefill-peer-stage` 走 peer::pairs（TP 配对语义），
    6×PP 无 pair 节点 → 预期空转，N3 真机会有前提成立。
  - N1 风险注记：显式 keep 抬过 auto 值会压缩 prompt compute room
    （fits: left+pads≥new+need），过度则 step buffer 溢到 host 反噬 PP——
    N1 取值需 dev 先跑 lend-audit 定量后再定，不建议直接切产。

## 记录 20（12-31 02:1x CST，scaled 全量重流定锤：超额字节之谜闭合，N1 判废 / N2 升级 / N0 风险注记）

- **代码级定锤（--nvfp4-stage 开启时，prompt 路每 chunk 全量重流，keep 不抵扣）**：
  - `src/residency/experts.rs:920`（`Layer::pack`）：scaled 层直接 `[0;3]` 早退并
    清空 `stage_ids`——"its buffer mirrors the tiered id space"，packed miss-拷贝
    路径对 scaled 层不存在。
  - `src/residency/experts.rs:4952`（lend 模式选择）：注释明言 "A scaled cache
    cannot lend its tail ... It lends whole, which empties its table and points
    every expert at the staging mirror"——tail-lend 分支显式排除 scaled
    （`!l.scaled()`），因为 `staged_over_hole` 留空 keep 区、kept 行会读到洞触发
    fault。→ scaled 层的每次 lend 都是整表清空。
  - `src/residency/experts.rs:5088`（staging 定容）：scaled 分支按
    `(n_expert+1)×expert_bytes` 全员定容，注释 "the direct copies fill all of
    it"——直拷填满整缓冲，与 miss 集无关。
  - `src/residency/experts.rs:5262`（`lent_whole` 记账）：kept 字节统计过滤
    `!l.scaled()`——scaled 层的 keep 连"抵扣记账"资格都没有。
- **超额字节之谜闭合（修订记录 19 补的第 3 条）**：按 2.56 MiB/专家（cache
  62.7GiB ÷ 49 层 ÷ 512 专家），每卡 8 层全量 = **10.5 GiB/chunk**，3072-token
  chunk 聚合全拷下限 = 6×10.5GiB/3072 ≈ **21 MB/冷token**；实测 33.5 = 1.6×
  下限，残差可由 decode 交错计入 pexp、(n_expert+1) 定容与 restore 重入解释。
  记录 19 补按"22KiB/专家、miss 23%、0.79 MB/token 理论值"推出的"≥2× 超额"
  系口径错误：scaled 形态本征就是全量重流，**无超额**，也无需 lend-audit A/B
  裁决（该实验设计针对 packed 路径，对 scaled 不成立）。
- **杠杆判定更新**：
  - **N1（--prefill-keep-cache 加大）判废**：keep 命中对 scaled prompt 路零抵扣
    （上述四处代码证据）；加大 keep 只挤占 prompt compute room（policy.rs fits
    谓词反噬 PP），无任何流字节收益。从备品计划移除。
  - **N2（--no-nvfp4-stage，保留 --nvfp4-cache）升级为字节侧唯一把手**：按
    `docs/ac922-nvfp4-residency.md`，stage 关 = scaled 不 lend、prompt
    in-place 读 tiered link——免掉 21 MB/token 的整表拷贝，代价是 compute 期
    权重直读 host（延迟换带宽）。bit-safe（设计文档 default trade 分支）。
    风险：失去 staging 后 lend/restore 节奏变化，decode 路 hit 语义不变（decode
    走另一条 pexp）。备品 R2-C。
  - **N0（--long-dataflow-async）维持最优先，加风险注记**：生效链已核——
    `dataflow_for`（`src/model/core/exec/dataflow.rs:208`）要求
    `dataflow && n_micro>1 && !remote && stages>1 && experts.is_lent()`，我们
    6×PP+lend 满足；async 再要求 `mailboxes()`（dataflow.rs:772）在每 stage
    buffer 里塞 MAILBOX=2 个 residual 缓冲（3072×hidden×4B ≈ 每级 ~50-100MB）
    + `links()` 在发送级再塞 1 个 out 缓冲。**若 VRAM 余量不足，静默退化为
    同步 hand-off**（debug 日志 "no dataflow mailbox"/"no async dataflow
    hand-off"，当前 INFO 级不可见）——R2-B 切换后必须开 debug 或以 PP 是否
    移动来判定 mailbox 实际分配成功。
- **限速结构定稿（PP≈550 钳速的完整因果）**：550 tok/s × 33.5 MB/tok =
  19.5 GB/s 聚合 host→VRAM（3.25 GB/s/卡）≪ PCIe 4.0 x16 每卡 16 GB/s
  （利用率 20%）——**不是链路饱和，是"全量字节 × 每 chunk 同步串行"**。
  N0/C 票攻串行（overlap，理论上限把 3.25→接近 16 GB/s/卡即 PP 4-5×，实际
  受 compute 交错折扣）；N2 攻字节（21→0 MB/tok 拷贝项，in-place 读把成本
  移进 compute 期）。两者正交，可叠加验证。
- **备品状态（不切换，待授权+空闲窗）**：R2-B = 1231 基 + `--long-dataflow-async`
  （`/tmp/argv-prod-r2b.nul` + `launch1230e2r2b.py`）；R2-C = 1231 基 +
  `--no-nvfp4-stage`（`/tmp/argv-prod-r2c.nul` + `launch1230e2r2c.py`）。
  判据共用：solo-cold PP（pf=0 窗口）550→? 与 MB/冷token（ppbytes 口径）；
  R2-C 另看 tg 是否因 in-place 读劣化（decode 不受影响则看 prompt 尾步）。

### 记录 20 补（02:2x，N2 判废的字节账 + 唯一字节把手改为 micro 摊销）

- **N2（--no-nvfp4-stage）判废，R2-C 不制作**。上条"N2 升级为字节侧唯一把手"
  口径修正：in-place 的原始字节量按 chunk 批读摊销后与 staging 同阶
  （512 专家×8 层×2.56MiB / chunk ≈ 每卡 3.4 MB/token 聚合 ≈20 MB/tok，
  与全镜像 21.4 相当——top-8×3072 token 几乎触遍全表），**省不了字节**；
  差在交付方式：staged = 每 lend 一次 bulk 异步拷贝（copy stream，可与
  compute overlap），in-place = 计算中同步 demand-page（access-counter
  换入换出、访存停顿不可遮蔽）。runbook 原文 "which runs far below it"
  即此意。--nvfp4-stage 开是正确侧，本生产形态无回退空间。
- **全镜像理论值与实测差 1.56× 的首次对账**（待晨间分层裁决，ppbytes 用例
  现成）：单 chunk prompt（2047）理论 64.3GiB×1lend/2047 = **32.1 MB/tok**，
  实测 33.2 ✓ 吻合；双 chunk（3072+614 尾）= 2 lend → 36.6，实测 ≈33 量级 ✓；
  8191（2×3072+2047 尾 = 3 lend）理论 24.1，实测 32.4 —— 差额最可能来自混流
  窗口内 rider decode 字节计入 pexp（dexp 2.6 MB/tok × 并发解码流），非拷贝
  路径异常。**尾 chunk 全额重流是结构浪费**：614-token 尾巴也付整轮 64.3 GiB。
- **唯一字节把手 = 摊销分母**：`--long-pipeline-micro 6144` 把每 lend 摊到
  2× token，理论 21.4→10.7 MB/tok（solo ≥6144 用例）。代价三条：① micro 尾
  效应翻倍（<6144 的 prompt 整份重流）；② greedy 输出随 chunk 切分变（非
  bit-safe，须三门禁）；③ pinned/step buffer ×2 与 host RAM 水位需核。
  实验设计：R2-B（async）先行——async 只动时序不动字节，两票正交可分离归因；
  若 R2-B 后 solo 仍钳在 1 lend/3072 的节奏上，再上 micro=6144 臂（R2-D，
  暂不制作，需先跑三门禁）。
- **判据不变量**：R2-B 冒烟时 grep log `dataflow` debug 行需临时开
  `RUST_LOG=debug`（或按 PP 是否移动判定）——"no dataflow mailbox"/"no async
  dataflow hand-off" 静默退化风险（记录 20 上条）。

### 记录 20 再补（02:3x，R2-B 备品就绪 + 1231 boot 52min proadv 复测）

- **R2-B 备品制作并校验完毕（未切换）**：`/tmp/argv-prod-r2b.nul`（89 段，基
  mg2 生产 argv，`--long-dataflow-peer` 后插 `--long-dataflow-async`，
  cap 维持 8192）；`/data/work/legion/launch1230e2r2b.py` 由 launch1230e2.py
  sed 生成，py_compile 通过。上游 help 原文核对：help 明言 "Same kernels and
  bytes, same outputs. Works with or without --long-dataflow-peer"——N0 为
  bit-safe 纯 argv 票成立。切换判据：① solo-cold PP 550→?；② 日志需见
  dataflow 生效证据（mailbox/links 分配失败的 debug 行在 INFO 级不可见，
  以 PP 是否移动 + 无新退化为准）。VRAM 余量预核：16GB 卡 free ≈1.5GiB/卡
  ≥ mailbox 需求（2×~100MB/级 + links ~100MB），分配失败风险低但保留 ② 观察。
- **1231 boot 复测（boot 后 52 min，1554 行 proadv）**：MB/冷token 总
  **33.18**；pf=0 **33.16** / pf=1 **33.19** / pf=2 **33.38**——五十二分钟窗
  与 4h+ 长窗同值，**暖机暂态假说彻底否定**：字节率是形态常数（scaled 全量
  重流），与 boot 时长、pf 并发均无关。记录 18 "GB/token ×2.3 需长样本复核"
  就此收口：00ea76ed 与 661cee42 的差是 #592 草稿宽度定价（bytes/token 侧）
  与本票无关，另线程已接。
- **错误计数基线（切换前快照）**：revive_abort=0 / upload_fail=0 / Xid=0 /
  FAULT_PTE=0；OOM 行=3 为历史 boot 日志累计 grep，非本 boot 事件——R2-B 切换
  后以同口径增量为准。

## 记录 21（12-31 02:5x CST，长 lend 的 refill 等待冻结定位：R1 立为 wall time 首选代码票）

- **R2-B 备品完成**（不切换，等授权+空闲窗）：`/tmp/argv-prod-r2b.nul`（1231 基
  88→89 段，`--long-dataflow-peer` 后插 `--long-dataflow-async`）、
  `/data/work/legion/launch1230e2r2b.py`（BIN=bin-1231，py_compile 过）。
  `--help` 官方口径实锤：*"Same kernels and bytes, same outputs. Works with or
  without --long-dataflow-peer"*、"use it for long prompts over 3-4 GPUs"——
  bit-safe、文档推荐形态，与我们 6×PP 匹配。风险注记（mailbox 分配失败静默
  退化）见记录 20 上条：切换冒烟需临时 `RUST_LOG=debug` 或以 PP 是否移动判定。
- **新发现（本 boot 实测+代码对合）：长 lend 结束后 refill 的 admit 等待 =
  引擎全冻结 ~12-14 s/次 × 44 次/h（pf-stall 的 27% + 全局 wall time 主税之一）**：
  - 机制：`src/engine/lm.rs:14656` `short_gated = lent && !long && short_gate`
    → 长 prompt 的 lend 不打 short 门 → `restore_cache`（lm.rs:14114）
    `short_restore=false` → `wait_refill_at_admit()`（lm.rs:14138）恒 true →
    下一 step（**decode 或 prefill 都算**）先 `experts_step_unlent()` 等后台
    refill 线程把 ~48 GiB keep 字节的 VMM 重映射+回拷做完才放行。
  - `restore_cache` 日志的 ms=14.2 是**同步部分（毫秒，unmap/排队）**；冻结
    12-14 s 是后台 refill 时长（48 GiB ÷ ~4 GB/s 聚合），两者数值巧合勿混淆。
  - #1369 已给短 lend 开了免等待路："steps run on with every lent expert
    read from host memory, and an after-step takes the refill in once its
    thread is done: the same expert matmuls on the same weights, so the same
    outputs"——**输出 bit 相同的口径上游已背书（短路）**。
  - 实测（proadv-bump2 121min 窗 + 44 对 lend/restore，时区域已修正）：
    after-restore-16s 窗 651 s 聚合 decode **17.7 tok/s** vs 其他 47.5
    （**2.7×劣化**）；pf-stall 814 s 中 218 s 直接落在该窗内，706 s 在窗外
    （窗外部分含 chunk 计账颗粒，待细判）。
- **R1 修订（从"代码票待排"升为 wall time 首选）**：把 #1369 的免等待语义
  扩展到长 restore——即 `short_gated` 条件去掉 `!long`（或以新旗标门控），
  长 lend 归还后 steps 先以 host-read 专家继续、after-step 收编 refill。
  理论收益：每 3072-chunk 周期回收 ~12-14 s 冻结；decode 在窗内从 0→host-read
  速率（介于 17.7-47.5 之间）；wall time 直接受益。风险：① refill 期 host-read
  的 decode 变慢但**不停**（对 wall time/超时是净胜）；② 长路的同输出论证需
  代码审计（`staged_over_hole` 与 refill 中 slot 的映射态——短路已趟过同形
  问题）；③ 三门禁必跑。实施顺序建议：先出 patch 草稿 + 本地编译过，GPU
  验证等 dev 车道归还。
- **优先级重排（wall time 视角）**：R2-B（async，argv，重叠 chunk 间 residual）
  → R1（免 refill 冻结，代码，单票回收 ~10-13 min/h）→ 记录 20 的 micro 摊销
  臂（R2-D，非 bit-safe，最后）。N0 与 R1 正交：一个动 chunk 间时序，一个动
  lend 归还后的冻结窗。

## 记录 22（12-31 03:2x CST，记录 21 千倍单位勘误 + 真正机制定锤：lent 步整体独占饿死 decode，R2-A 升为首票）

> 记录 21 已同步双仓，不改写历史，本条以勘误+定锤形式覆盖其结论。

- **勘误（记录 21 的核心机制不成立）**：`restore_cache` 日志行的 `ms=` 字段单位是
  **毫秒**——restore 同步部分实测仅 **~14 ms**，不是 14.2 s。"refill 等待把下一
  admit 冻结 12-14 s × 44 次/h"是对该字段的千倍误读；后台 refill 是异步线程，
  不构成 admit 阻塞源。`freeze_probe.py`（3 min 窗）与 `refillblock.py` 复核同结论：
  lend/restore 配对之后**没有**全引擎冻结窗。记录 21 的 R1 立票依据作废。
- **真正机制（starve.py 全量重算，121 min 窗，proadv-bump2 + 1231 log 对齐）**：
  - `--long-lent-step-cap 8192` 下，**单个 lent 步 8192 token 整体独占引擎
    p50 2.8 s / p90 14.1 s / max 14.8 s**（p90 即满 cap 步：8192 tok ÷ ~581 tok/s）；
    pfstep 仅在步完成时一次性回填前进，步内 decode 行（gtok/dcs）**零推进**。
  - 窗内 co-running decode 被饿死合计 **1339 s = 29.2% span**；pf 活跃占 42% span。
    这就是暖路单流 tg 从 27 档塌到 9-12 档的直接来源——与 serve.rs:1786
    `--long-lent-step-cap` help 原文一致："*Smaller lent steps shorten the gaps the
    co-running decodes pay per token, at the price of more lend/restore pairs*"。
  - 旁证（conc 聚合曲线，本 boot）：c1 23.5 / c2 54.9 / c3 72.9 / c4 89 tok/s——
    低并发近线性，说明每流塌陷主因是**步粒度饿死**而非带宽；高并发侧塌缩仍是
    层 2 轮转窗老账，两票正交。
- **把手重排（wall time 目标，替代记录 21 排序）**：
  1. **R2-A（`--long-lent-step-cap 4096`，argv，首选）**：饿死窗 14.1→~7 s 直接减半；
     代价 lend/restore 对 ×2——记录 21 的"refill 冻结"既已证伪，该代价的主体
     （每次归还的等待）不存在，R2-A 的净收益比原估计更大。备品：
     `/tmp/argv-prod-r2a.nul`（88→88 段，仅 cap 值替换）+ `/data/work/legion/launch1230r2a.py`。
     非 bit-safe（lent 边界变 → lend/restore 配对点变），观察项：MB/冷token 33.2 是否
     漂移、solo-cold PP、饿死 span 29.2%→目标 ≤15%。需授权+空闲窗切换。
  2. **R2-B（`--long-dataflow-async`，bit-safe，备品就绪）**：治 chunk 内 residual
     串行，与 R2-A 正交，可作第二臂叠加验证。
  3. micro 6144（唯一字节把手，非 bit-safe，最后）。
  4. **R1 重新定义**：旧"免 refill 冻结"作废；候选改为 lent 步内对 decode 让位的
     调度粒度（chunked 步内插入 decode），属代码票，等 R2-A 实测数据后再决定是否立项。
- **R2-A 切换判据（写死，切换后按此收数）**：① starve 口径饿死 span 29.2%→≤15%；
  ② MB/冷token 相对 33.2 漂移 ≤3%（lend 对 ×2 的摊销检验）；③ solo-cold PP 无回归
  （参考 mg2 口径）；④ 错误计数增量全零（revive_abort/upload_fail/Xid/FAULT_PTE/OOM）。
  任一破线 → 回滚 mg2 原 argv（备品 `/tmp/argv-prod-cur1231.nul` 保留）。
- **切换前基线快照（1231 boot，pid 1441042）**：revive_abort=0 / upload_fail=0 /
  Xid=0 / FAULT_PTE=0 / 本 boot OOM=0；采集器 ppxg（自停 ~08:10 CST）与
  proadv（自停 ~06:55 CST）日志路径不变，切换后新 boot 重挂。

## 记录 23（12-31 03:3x CST，R2-A 生产实测 = 证伪：cap 4096 反而恶化冷风暴墙钟，R2-A 判废、R2-B 复位首票）

> 本条推翻记录 22 的"R2-A 首选"排序。R2-A 已按预注册判据实跑并回滚，生产现回到基线
> cap 8192（bin-1231，pid 1497859，boot 02:56:38Z，健康，revive_abort/upload_fail/Xid/
> FAULT_PTE/OOM 全 0）。记录 22 不改写，以本条覆盖其结论。

- **A/B 设计（消除 tier 预热混杂）**：同机紧邻两轮跑 `abcap-storm-v3.sh` 同构夹具
  （seqcold 1×40822 + 4 路并发 cold 512 tail + 24 轮 warm 探针），
  臂序 r2a(cap4096) → cur1231(cap8192 基线)，同一 boot 形态、同 salt 命名空间。
  基线臂 `launch1230e2.py` 修正回 `argv-prod-cur1231.nul`（曾被 sed 误指向 r2a），
  env 核对 ENV-IDENTICAL、argv 仅 cap 一处差异（预检已过）。
- **实测（cold4 + warm，tier 均已热 → 真信号；seqcold 因 r2a boot 仅 76s 未预热不可比）**：
  - **cold4 并发冷窗 wall**：cap4096 = 415 / 415 / 416 / 416 s vs cap8192 = 282 / 282 /
    283 / 283 s —— **cap 减半慢 47%**。
  - **warm 探针**：cap4096 p50=1.0 / p90=26.2 / max=402.7 s vs cap8192 p50=1.0 /
    p90=7.0 / max=268.8 s —— 尾劣化 **3.7×**（p50 同为 1.0：暖路命中态本身快，差异全在冷窗排队穿透）。
  - proadv 口径（r2a 风暴窗）：pf_active%=**69.3**（prefill 近连续占满引擎），
    starve/act%=79.2；bump2 自然窗对照 pf_active=31.2。lent 步 p50 度量受采样与 decode
    穿插污染，不作判据（见下机理修正）。
- **机理修正（记录 22 "饿死窗 14.1→7s 减半"预期落空的根因）**：记录 20 已定锤 scaled
  whole-lend——**每次 lend 重流整窗专家字节，字节量由 prompt 窗宽决定、与 lent-step-cap 无关**
  （`experts.rs:4952` lends whole / `:5088` direct copies fill all of it）。`--long-lent-step-cap`
  只切分 prefill 的 token 提交边界，不切分 lend 的字节量。故 cap 8192→4096：
  ① lend/restore 配对数 ×2 = 纯固定开销 ×2（每次配对的 unmap/remap/host 握手）；
  ② 整窗 prefill 的**总引擎占用不变**（字节 ÷ 带宽恒定），只是切成更多小段；
  ③ pf_active 实测 69% 近连续 → decode 在段间**根本没被调度进去**，"短步让 decode 喘息"
    的前提（引擎会在步间空出可插入点）不成立。净效果 = 配对开销叠加、无遮蔽收益 → 更慢。
  - MB/coldtok 复测背书字节率形态常数：r2a **34.04** / bump2 自然窗 34.44 / 记录 20 长窗 33.2
    三值同阶——**cap 不改字节总量**（记录 22 观察项①的"漂移≤3%"：r2a 34.38 vs 基线 ≈33.2 为
    +3.6%，破线，与"配对翻倍、摊销未改善"一致）。
- **R2-A 判废（写死）**：`--long-lent-step-cap 4096` 对本形态（scaled whole-lend + 近连续
  pf_active）无正向，已回滚，不再上生产。记录 22 备品 `/tmp/argv-prod-r2a.nul`、
  `launch1230r2a.py` 保留作反例归档。cap **增大**方向（16384）亦不试：字节量不变、
  配对更少但单步独占更长，pf_active 连续下 decode 同样插不进——cap 维度整体对墙钟无效。
- **首票复位 → R2-B（`--long-dataflow-async`，bit-safe）**：与 R2-A 失败模式正交——async
  不动 lend 配对数、不改字节，只在 chunk 间用 copy/compute 双缓冲重叠 residual 传输
  （上游 help："Same kernels and bytes, same outputs"）。理论遮蔽对象正是 R2-A 暴露的
  "近连续 pf_active 里的同步传输段"。备品就绪：`/tmp/argv-prod-r2b.nul`（1231 基 +async）、
  `/data/work/legion/launch1230e2r2b.py`。**下一步**：申请空闲窗切 R2-B，判据——
  ① cold4 wall ≤ 基线 282s（不得劣化）；② solo-cold PP 550→? 抬升即中；
  ③ pf_active% 从 69% 下降（重叠生效证据）；④ 错误增量全零。任一破线回滚基线。
- **R1 方向收敛**：记录 22 的"lent 步内给 decode 让位调度粒度"候选，因 R2-A 证明
  "短步不会自动让 decode 插进去"（调度器在 pf 活跃期本就不切 decode），R1 需先回答
  "为何 pf_active 期 decode 不被插入"——属引擎调度票，非 argv/ lend 边界可解，
  待查 serve.rs 调度门后再议（可能与层 2 轮转窗同源）。

### 记录 23 附录（03:4x CST，A/B 混杂坦白 + 跨 cap 趋势独立背书 + cap16384 新线索）

- **混杂坦白（记录 23 cold4 绝对值不可全信）**：两轮共用 `--conv-disk
  /data/cache/conv-tier-dev2`（`--conv-disk-ttl-min 0` 永不过期），
  基线臂 cur1231（03:11 起）**在 r2a 臂（02:32 起）之后跑**，故 cur1231 的 seqcold=52s /
  cold4=282s 可能吃到 r2a 先把 FILL 公共后缀区专家激活写热磁盘 tier 的红利——
  cur1231 的**绝对冷时偏乐观**。seqcold 317 vs 52 的 6× 差无法由 cap 单独解释（cap 只切
  token 提交边界、不改总字节），正是该混杂的量级证据，**不能据此单独判 R2-A**。
- **独立背书（跨 cap 趋势，跨 boot、非混杂链）**：Dec-29 同夹具
  `abcap3-A16`（cap **16384**）cold4 = 229/230/230/231 vs `abcap3-B8192`（cap **8192**）
  = 304/304/315/316——**大 cap 反而快 28%**（更少 lend/restore 配对 = 更低固定开销）。
  合本轮 cap4096=415（最慢），三点单调：cap 越小 cold4 越慢（4096→415 / 8192→~300 /
  16384→~229）。故 R2-A（cap↓）**方向判废成立**（不是靠被污染的 cur1231 对照，而是靠
  cap 单调链 + 配对开销机理），但"cap4096 比 cap8192 慢 47%"的**具体倍率被混杂夸大**，
  保守口径记为"cap↓ 对冷吞吐净负"。
- **新线索 → cap↑ 是吞吐把手、但需验暖尾**：cap16384 把 4 路冷窗从 ~300→~229（聚合
  PP↑），符合"配对减半省固定开销"。但 help 原文警告大 cap 加长单步引擎独占 →
  co-running decode 每 token 的间隙变大。**待测**：cap16384 下 warm 探针 p90/max（本轮
  cap4096 暖尾 p90=26 是最差，cap8192=7 最好——反直觉，暗示小 cap 的配对 hitch 才是
  暖尾杀手，大 cap 暖尾未必差）。若 cap16384 能保 cold4≈229 且 warm p90≤7，则
  **R2-A' = `--long-lent-step-cap 16384` 是正解**，与原判废的小 cap 相反。
- **R1 事实修正（基线自然窗 proadv-1231rb，337s/169 行）**：真实流量下 pf-active 仅
  **9.5%**（非风暴的 69%）；co-run（pf&dec 同行）16 行里 decode **推进 11 / 饿死 5**
  （=69% 推进率）。即**调度器在自然负载下确实穿插 decode**，饿死主要发生在 pf 近连续
  的冷风暴期。R1 命题收窄为："冷风暴期如何让 decode 有喘息"——但 R2-A 已证明加边界
  （小 cap）不给喘息（反而多配对更糟），故 R1 非 lend 边界可解，指向**引擎在 pf 活跃期
  的 decode 抢占门**（serve.rs / Worker 调度，与层 2 轮转窗同源），属代码票，暂缓到
  R2-B/cap16384 数据齐后立项。
- **生产现状（无卡可推进，等空闲窗+授权）**：pid 1497859 / bin-1231 / cap 8192 基线，
  健康，revive_abort/upload_fail/Xid/FAULT_PTE/OOM 全 0；有 4 外部连接 + dec=2 活跃流量
  → 按纪律不擅切 R2-B/cap16384。下一步 GPU 票需空闲窗：优先 **cap16384（R2-A'）**
  备品需制作（`argv-prod` 基 + cap 值替换 + launch 脚本），与 R2-B（async）分两臂。

## 记录 24（12-31 03:5x CST，cap 维度闭环：冷热权衡旋钮而非把手，cap16384 暖尾 16× 崩 = R2-A' 亦判废，R2-B 唯一存活 argv 票）

- **三臂全分布（cold4 + warm，A16/B8192 为 Dec-29 独立 boot、r2a 本轮）**：

  | 臂 | cap | cold4 中位 | warm p50 | warm p90 | warm p95 | warm max |
  |----|-----|-----------|----------|----------|----------|----------|
  | A16 | 16384 | **231s** | 1.2 | **142.9** | 180.4 | 216.7 |
  | B8192 | 8192 | 316s | 1.1 | **8.9** | 14.2 | 290.1 |
  | r2a | 4096 | 416s | 1.0 | 26.2 | 299.8 | 402.7 |

- **cold4 单调（cap↑ 冷吞吐↑）**：4096→416 / 8192→316 / 16384→231s，与大 cap 更少
  lend/restore 配对 = 更低固定开销一致。但 **warm p90 反向爆炸**：cap16384 的暖尾 p90=
  142.9s，是 cap8192（8.9s）的 **16×**——精确命中 `serve.rs:1786` help 警告的
  "larger cap lengthens the monopoly a single lent step holds over the engine → co-running
  decodes pay bigger gaps"。大 cap 单步独占最长 → 暖路 decode 被长步饿死。
- **结论（cap 维度对 wall time 目标整体判废）**：生产 385/421=**91% 是 ≥100K cached 暖流量**
  （本 boot 口径），暖尾 p90 才是 wall time 主战场。cap8192 暖尾最优（p90=8.9）、冷窗居中
  （316）——**当前基线已在这条权衡曲线的高暖占比最优点附近**。cap↓（R2-A）两头皆输、
  cap↑（R2-A'）以暖尾 16× 崩换冷窗 28% 提速 → **对生产实际流量是净负**。两向都判废，
  `--long-lent-step-cap` 不是 wall time 把手，是冷热权衡旋钮，且已停在正确档位。
- **诚实注记（版本混杂）**：A16/B8192 是 bump 前的版本，warm p90 反差的绝对值受版本影响，
  但 16× 量级 + 与 help 机理的完美吻合，足以作强信号结论"cap↑ 崩暖尾"。若需 current-bin
  确认，跑 cap16384 storm 即可——但这是 GPU 票，且既然判废就不必为反例上生产。
- **R2-B（`--long-dataflow-async`）复位为唯一存活 argv 票**：与 cap 维度正交——不动 lend
  配对数、不改字节、不动单步独占长度，只在 chunk 间双缓冲重叠 residual 传输。理论上
  **既不伤暖尾（不加长单步）又能缩冷窗**（遮蔽 chunk 间传输），是唯一可能同时改善两端的
  argv。备品：`/tmp/argv-prod-r2b.nul` + `/data/work/legion/launch1230e2r2b.py`（py_compile 过）。
- **D1 全链闭环小结**：R2-A 生产切换→实测 cold4 416 劣于基线→回滚 cap8192 基线（pid
  1497859，错误计数全 0）→ 记录 22/23/23附录/24 四段双仓落盘（本地 HEAD `914d561e`+24，
  服务器同步，md5 一致）。R2-A/R2-A' 双双判废，把手收敛到 R2-B（GPU，待授权+空闲窗）。
- **挂账状态刷新**：① R2-B 切换需授权+空闲（生产现 4 连接 + dec=2 活跃 → 不切）；
  ② R1 已收窄为"pf 活跃期引擎 decode 抢占门"代码票（非 argv、非 lend 边界可解），
    待 R2-B 数据后立项；③ F2 拍板 / SLRU（另线程）/ MTP issue（发前确认）/ 仪表板跳动
    （另线程）不变。

## 记录 25（12-31 04:1x CST，自然负载干净口径：暖单流已近满速、聚合乘算成立、唯一慢性杀手 = prefill 步内 decode 冻结 81%；旧"12 档塌陷"证伪为测量伪影）

- **口径事故先勘**：ppxg 的 `tgs[]` 直接取 stats 的 `r.tok_s`（**自请求出生起的历史均速**，
  长 prefill 段计入分母）→ dec=4-7 时中位 0.1-0.3 tok/s 全是分母伪影；proadv 的 `itl=30ms`
  是**引擎级瞬时值**但仅在全 decode 期采样。两套都非"暖流瞬时速度"的正确读数。
  本轮改用**累计量差分**（Δgtok/Δt、Δdcstep/Δt，2s 窗）重建，基线 boot（1497859，
  proadv-1231rb 414 行，剔风暴段后 828s 纯自然窗）：
- **自然负载三真值**：
  1. **暖单流 decode ≈ 满速**：pf=0 时单流 **35.9 tok/s**（p50）、dec=2 co-run 每流
     36.4 / 聚合 72.9——**乘算成立**（2 流 = 2×单流），itl 30ms 口径（33 tok/s）同阶。
     此前"tg 12-18 档塌陷"是 `tok_s` 历史均速伪影 + 风暴窗混合读数，**不存在慢性 12 档**。
  2. **聚合 p50=38.9 / p90=74.8**（dec 1-2 常态）：与 36×并发 一致，无第三因子压制。
  3. **唯一慢性杀手 = prefill 步对 decode 的整体冻结**：pf=1 co-run 窗内 decode 步
     （dcstep）**84% 完全冻结**（pf=0 对照仅 12%），纯自然窗复核 81.2%；pf-active
     时间占比 31% → **全局 ≈25% 墙钟 decode 在白白等待 prefill 步**。
- **机制定位（代码侧已核概念，具体门待审）**：`lm.rs:2589` "Give each step's prompt budget
  to the prefilling prompts round-robin" + 长 prompt 的 lent 步以 8192-token 独占提交
  （记录 22 的步长事实仍成立，只是其"饿死主因"表述在本记录被限定为**仅存在于 pf 活跃的
  31% 时间**内）——即 prefill 与 decode **不同步**：prefill 步不夹带 decode token。
  R1 的正确命题 = **prefill 步内夹带 decode batch**（或步间插入 decode 相位），
  而非 lend 边界/配对数（cap 维度已由记录 24 闭环为权衡旋钮）。
- **对把手排序的最终修正**：
  - R2-B（async）**动机重估**：它重叠的是 chunk 间传输，若 pf 步内 decode 冻结源于
    "步本身不给 decode 名额"而非"步间传输段"，R2-B 对暖流无增益——切换判据③改为
    直接看 **co-run 冻结率 84%→?**（比 PP 移动更本质的读数）。
  - **R1 升为唯一真把手**（代码票）：证据链 = 本记录三真值。理论上限：把 pf 窗内 decode
    推进从 16% 提到与 pf=0 同速 → 暖流 wall time 均值收益 ≈ 25%×(1-0.16/1) ≈ **两成**，
    且高并发（agent 追问 + 新长文并存）时收益乘并发。
  - 立项前代码审计点：① 步预算分配处（max_batch_tokens=4096 是否已含 decode 名额）；
    ② `long-alone-tokens 32768` 的 "alone" 判定（有 decode 时走什么路径）；
    ③ `prompt-step-grid`（lm.rs:9824 日志提示网格单元）是否已提供细粒度混排而生产未开。
    下一步（无卡）：审这三处源码 + grep 上游 issue/近期 commit 查"prefill/decode mixing"
    是否已在路上——上游若在做，就等 bump 复用而非自研。

## 记录 26（12-31 04:3x CST，R1 三点审计闭合：dataflow 步不可中断是上游明说的设计权衡；cap 曲线 = 冷窗时长单调降 × 冻结强度单调升；上游无同类票在做）

- **审计点② alone/batch 链（LongPrompts 字段原文）**：`batch_tokens`（共跑步预算，生产
  `--long-batch-tokens 32768`）/ `alone_tokens`（无 decode 时 `--long-alone-tokens 32768`）/
  `lent_step_cap`（`--long-lent-step-cap 8192`，help 原文定义为 "*the long prompt's steps
  taken while other sequences decode*" 的 hard ceiling）。即共跑 lent 步 = min(8192, 32768) =
  **8192 ≈ 14 s 不可中断独占**，与记录 25 实测吻合。
- **审计点③ 混排机制查证**：上游**有** co-run 缩步族（`prompt_shared_cell` /
  `grid::shared_step_cap`："A step shared with decoding rows or other prompts takes at most
  this many tokens"；`alone_tokens` help："With decoding sequences the step stays at
  `batch_tokens`"）——但这些作用于**普通 prefill 步**；`--pipeline-auto` help 白纸黑字：
  "*steps that cannot end early, with --deterministic, **--long-dataflow** or states saved
  inside them, take at most 16384 tokens*"——**dataflow 步主动放弃 micro-chunk 间中断权**，
  换来每 micro-chunk 专家近一遍读（PP 提速的来源）。我们的 84% 共跑冻结 = 该设计权衡的另一面。
- **cap 曲线完整拼图（记录 23/24 的机理解释）**：数据流形态下每 lent 步有 fill/drain +
  lend/restore 配对固定开销 → **冷窗总时长随 cap 增大单调缩短**（416→316→231s）；
  步不可中断 → **decode 冻结强度随 cap 增大单调恶化**（warm p90 26→8.9→142.9s）。
  cap 两端皆输的原因现在清楚：沿此曲线滑动只是冷热互换，总墙钟与暖尾不可能同时赢。
- **上游排期核查（决定自研 vs 等票）**：bin-1231(9d9e958d) 距 eel/main(32faa77f) 仅 2 提交
  （#1514 Spark verify 33-511 行 / #784 Inkling drafter），`git log --grep` 全量核查
  **无任何 prefill-decode mixing / dataflow 中断性改进在做**。R1 = 我们的净新增代码票。
- **R1 设计草案（立项评审用，两条路线）**：
  - **R1-a（轻）decode 骑 dataflow launch-ahead 缝**：`--long-dataflow-async` 已有
    "queue a stage's next micro-chunk while its graph still runs（stages that read nothing
    back）"——copy stream + event 之间存在 host 空闲相位。在该相位插 decode batch（decode
    行读 resident 专家、不碰 staging 区），理论零额外 lend 开销。需审：decode 图与 dataflow
    图的 compute buffer 共存、`staged_over_hole` 映射态、MTP verify 行同插否。bit 影响 =
    batch 形状变 → 需三门禁。
  - **R1-b（重）micro-chunk 边界让位**：dataflow 步内每 micro-chunk（3072）完成后，若有
    decode 待跑则先跑一步 decode 再接下一 micro-chunk——放弃"不可早退"的部分收益换回喘息。
    fill/drain 不重复（步不断），成本 ≈ 每 micro-chunk 一次 decode 批（~15ms）→ PP −3-5%、
    decode 冻结 84%→~0%。改动面比 R1-a 小但破坏 dataflow 的 launch-ahead 流水。
  - 收益上限（记录 25 口径）：自然负载 pf-active 31% × 冻结 84% ≈ **25% 墙钟 decode 零产出**
    ——R1 兑现一半即暖流 wall time ~12%+，高并发时乘性。
  - 顺序：R2-B 生产切换（bit-safe，验 async 自身收益 + 为 R1-a 提供 launch-ahead 相位观测）
    → R1-a 原型 → 三门禁 → dev 双机 A/B → 生产。
- **无卡推进项（本记录后）**：bump bin-1232（2 提交增量，AC922 CPU 上 nice 编译，备好
  下次授权窗的"最新版+R2-B"合体臂）；cap16384 备品与 R2-B 备品均就绪待窗。

## 记录 27（12-31 05:0x CST，exec 层 riders/dataflow 交叉审计：头车只在步首、dataflow+lent 下早退权被上游代码双重禁用、cut_copy 已是现成的微块边界动作——R1-a 落点从"造机制"收敛为"三个既有件接线"）

- **riders 已存在且生产形态下已激活**（`src/engine/lm.rs:14763`）：
  `let riders = big && self.exec.n_stages() > 1 && self.exec.kv_ring().is_none();`
  我们 6 卡 PP（pipeline-groups 6）、无 kv_ring、`--long-lent-step-cap` 路径 ⇒ lent big 步
  自动开 riders。`micro_chunks()`（exec.rs:5073）把组序按 `split_last` 拆成
  **[riders 一个微块, lead prompt 的 N 个微块]**——即 decode 行确实跑在每个 lent 步的
  **第一步**（骑头车），但**仅此一次**：步内后续 micro-chunk（8192/3072 ⇒ 2-3 个）
  decode 无席位，这正是记录 25 实测"每 lent 步冻 ~14 s、但每步首有产出"的形态来源。
  - 注意 riders 预算：`ride = micro − decoding×n_tok`（lm.rs:14781）——riders 微块与 lead
    共享 micro 上限，decode 行多时头车位被挤；且 `groups.split_last()` 要求 lead 是**单一
    prompt 序列**（`let [seq] = &lead.seqs[..]`），多 prompt 共跑（我们的冷风暴正是 3-4 条
    同窗）时 riders 路径**不触发**——多冷窗并行反而让 decode 连步首头车都没有。
    这给"冷风暴 tg 塌到 1.3-4.5"补了一层机制解释：单冷窗 riders 保步首、多冷窗全冻。
- **早退权双重禁用（R1 的代码学根因）**：`takes_prompt_cuts()`（exec.rs:4072）
  `!(self.dataflow && experts.is_lent())` ⇒ 生产 `--long-dataflow` + lend 缓存恒 False，
  连带 `prompt_steps_stop()` False，`set_prompt_stop` 失效（lm.rs:14806 auto_stops 恒 false）。
  注释原文理由："no rounds to copy the states at a cut between"——**但该理由已被上游自己
  推翻了一半**：`cut_copies()`/`cut_copy()`（exec/capture.rs:182/230）明确支持
  "in rounds **or in a dataflow step**"，在微块边界把状态从 rec 池拷到 saved 池，
  每图仍是分离步的图（bit 不变）。缺口只剩：dataflow 步内无 round 屏障，cut 时机由
  host 主循环的 `next_work` 状态机决定，而 decode 批不是该状态机的合法动作。
- **R1-a 落点收敛**（相对记录 26 的"launch-ahead 相位插 decode"草案，现在有精确锚点）：
  1. 头车扩展到**每个微块边界**：`micro_chunks` 拆 [riders, lead...] 后，可在 lead 微块间
     再插 riders 微块（`budget_chunks` 已有按预算切组的能力）；`dataflow_for` 的
     `n_micro` 随之含插入位。风险点：`Progress.ahead`/mailbox 以 micro 序号对齐
     `f.shapes[m]`，插入组会移动序号——需让 riders 微块**不占** mailbox 槽（它们读
     resident 专家、residual 走同一 hand_off 链，`parts.n_hidden==0` 的 stage 判定要重查）。
  2. 最小可行版：只在**第二个微块后**插一次 decode（步中点喘息），不动多冷窗路径——
     改动集中在 `micro_chunks()` + `flow_loop` 的 copies 对齐，~100-200 行，先解单冷窗。
  3. 多冷窗 riders 失效（`let [seq]`/`let [g]` 约束）是独立第二票：lead 允许多序列同组
     微块化（taper 已支持 Tail logits），或按冷窗轮转 lead 席位。
- **bit 口径**：cut_copy 注释背书"every graph is the one the separate steps ran"——
  微块间插 decode 批不改 prompt 图形状（decode 本就是独立组），预计**仅调度序变**、
  每图输入输出不变 ⇒ 三门禁预期过；`GroupShape` 若含 batch 组成哈希需重核。
- **状态**：bin-1232（32faa77f，submodule 同 1231 pin a05c9922）编译中（03:42 起，
  tgt-1227b 增量复用，ionice）；生产 1497859 健康未动。R1-a 原型等 dev 卡道；
  R2-B 切换臂（launch1230e2r2b.py + bin-1231）就绪待授权窗。

## 记录 28（12-31 05:2x CST，早退三重禁用补全 + dataflow 内 stage_ahead 预取先例 + 回滚基线自然窗复现冻结）

- **早退禁用修正为三重**（记录 27 说"双重"，本轮看 rounds 侧后补全）：
  ① lm 层 `--pipeline-auto` 未开（生产 argv 无此旗）⇒ `set_prompt_stop` 根本不被调用；
  ② `prompt_steps_stop()`/`takes_prompt_cuts()`（exec.rs:4072）在 dataflow+lent 恒 False；
  ③ rounds 路径的 `stop` filter（exec.rs:4427）要求 `groups == [g] && g.seqs == [s]`
  ——**带 riders 的步（groups≥2）连 rounds 早退也不适用**，且 filter 还要求
  `captures.is_empty() && cut_copies.is_empty()`。dataflow 循环内则完全无 `stopped()` 检查。
  即上游"步可早退"族（#1467 pipe_auto / prompt_stop）只对**无 rider 的 rounds 独 prompt 步**开放，
  与生产形态（dataflow + lent + riders）互斥——R1 的空白面比记录 26 判断的更大、也更清晰。
- **stage_ahead 先例**（dataflow.rs flow_launch 尾部）："The next micro-chunk's first staging
  copies run behind this one's last layers"——每 micro-chunk 图 launch 后立刻为下一个
  micro-chunk 下发专家 staging 拷贝。用户提的"PP 阶段提前筹备 TG 数据"在**专家搬运方向**
  上游已做；缺口只在 decode 组没有微块间席位（R1-a），不在搬运 overlap。
- **回滚基线（bin-1231 cap8192）自然窗 pfd 初检复现机制**：40 分钟窗
  pf_active=21.3%、**co-run 冻结 92.2%**（记录 25 为 31.8%/84%，同量级）、
  MB/cold-tok 32.07（<33.3 线内）、lent 步长 p50=7.0 p90=22.1 max=88.2 s。
  冻结率比记录 25 更高、pf 占比更低——说明该窗流量偏暖、冷步少而每步全冻，
  与"头车只在步首"一致：步内其余时长 decode 零产出。
- **bin-1232 就绪**：32faa77f / ggml a05c9922 / cuda on，rc=0（19 min 增量）；
  R1-a 原型将开分支 r1a-1232 于 worktree /data/Projects/LLM/src/legion-wt-bump1232。
- **R1-a 设计修正（吸收记录 27 第 1 点的对齐风险）**：与其在 lead 微块间插独立
  decode 微块（移动 micro 序号、破坏 mailbox 对齐），**首选把 decode 组复制进每个
  lead 微块的 groups 里**（micros[m] = [lead_m] → [lead_m, decode_m]）：
  shapes 的 tokens() 本就按组求和，cut_copies 遇多组 micro 自动跳过（安全），
  deferred/hidden 行按组收集（decode 行 logits 走同一回读链），
  mailbox 尺寸按 shape 最大 token 数算（decode 行 ~16 token 可忽略）。
  每 stage 的图 cache 按 GroupShape 哈希——插入位形状一致（decode 行数不变时）可复用。
  bit 口径：decode 行图与其独立步相同（序列历史独立、lend 集步级不变）⇒ 预期仅
  共图顺序变；`--deterministic` 门禁 + 三门禁验证。

## 记录 29（12-31 05:4x CST，回填税证伪：restore 后 16 s 窗 decode 40.1 tok/s > 全程 30.1——暖路损失全部在 lent 步内，R1-a 是唯一结构性把手；bin-1232 编译完成）

- **bin-1232 就绪**：rc=0（03:42→04:01，tgt-1227b 增量复用 + ionice，未扰生产），
  `legion 0.1.0 (32faa77f, ggml a05c9922, cuda on)`。版本谱系：生产在跑 bin-1231=9d9e958d
  （pid 1497859 健康，uptime 连续复核），bin-1232=上游 main 头，备用臂待授权窗。
- **taxwin epoch 域修复**：boot_wall 应为 18:56:38（前值误用旧 boot），boot_ref=1798656998。
  修复后 proadv-1231rb 全程 2860 s、lends=30/rests=30 对齐。
- **新事实（推翻"回填税"归因）**：after-restore 16 s 窗（refill 进行中）decode **40.1 tok/s**
  （126 行/253 s，窗内仍有 27 tok/s 残余 prefill），对照 other 30.1 tok/s——
  **专家回填不饿死 decode，反而更快**（resident 集刚扩充 + 该窗多为 pf=0 纯 decode 相位，
  与记录 25 满速 35.9-36 口径吻合）。3.5-4.2 s 暖路段损失的归属收窄为：
  revive 前置（F1 修复已在工作树，1.01 s 哈希税）+ **lent 步内冻结**（pfd starve 92.2%，
  本 boot 复核与记录 25 的 84% 同阶、略高）。
- **把手排序更新**：回填 per-step 预算票对 decode 无价值（降级）；cap 维度已闭环（记录 24）；
  **R1-a（微块边界插 decode 组）成为唯一结构性把手**，判据即记录 25/29 口径：
  starve/act 92→≤30、after-restore 与 lent 窗 decode 速率差收敛。
- **R1-a 规格双仓落盘**：`docs/r1a-prototype-spec.md`（md5 aab35f97，本地/服务器一致）。
  核心裁决：① 不重编号 Progress——decode 组作为独立 micro 插入 `f.micros`，
  mailbox 按 shape 最大 token 预留天然兼容；② `stage_ahead` 预取需改为 lead 序号
  （看下一个 lead 而非相邻形状，否则 riders 形状挤掉 lead staging）；③ flow_loop
  无早退通道（rounds 侧 `stopped()` 不存在对应物）——第一版不做步内早退，只做边界插组；
  ④ bit 口径预期不变（lead 图与 decode 图各自同形，仅共图顺序变），`--deterministic` 门禁验证。
- **下一步（无卡）**：在 legion-wt-bump1232 上起草 R1-a 补丁 + `cargo check`（CPU-only，
  nice/ionice），让 dev 卡道归还时直接进运行验证；晨间 08:00 proadv 自停后做全窗终版 pfd 快照。

## 记录 30（12-31 06:1x CST，合并版：R1-a 插组在 token 因果上证伪；dataflow 早退排空税可算（∝micro）；micro 尺寸是第二维度；把手重排）

*（本节由四个重叠草稿合并：R1-a1 插组证伪、语义级步末采样、chunks-alive 重排、drain 成本算式。）*

- **R1-a（微块间插 decode 组）判废——因果上限**：`step()` 的 `StepOutput` 每序列一份，
  引擎在**步末** `finish_step` 采样推进历史；flow_loop 内 host 只收 hidden rows 进 sinks，
  无采样回路。第 2 个 riders 微块的输入 = 第 1 个 riders 的 pick——步内不存在。
  插组只会重复算同一批 token 的 logits 或喂陈旧 token 污染 KV。
  **现有 riders 只骑步首一次不是缺陷而是因果上限**。
  附带发现：`lend_experts` 的 `drop_mixed` 只清 prompt/verify 混合图，decode 图
  `stage.decode` 在 lend 中保留——步首头车复用现成 decode 图，成本≈0。
- **92% 冻结的真实解剖**：starve 组成 = lend 决策相位（`can_lend`→`lend_experts` 的
  VRAM 腾挪+预算窗，lm.rs:13931）+ **步本体**（riders 已保步首，token 步末成簇出，
  itl 25.6 ms / after-restore 40.1 tok/s 与此一致）。且 lend 期间 decode 跑在**降级缓存**
  上（resident 子集，miss→host swap；`is_lent()` 免重借 6138）——历史"tg 12-18 档"中
  冻结之外的另一半损失。lean_lend 保留 decode 热点集的审计另开票。
- **真·让位 = dataflow 步早退（R1-b）**：命中谓词 → stage0 停发新微块、走排空、
  `prompt_ran` 记账（rounds 侧 exec.rs:4989 公式照抄 dataflow 出口）→ lm.rs:14382
  `take_prompt_ran` 消费链现成 → 步末正常出词 → 跑纯 decode 步 → 下一 lent 步续 prefill。
  代码三闸门现状：① `prompt_stop` filter 要求 `captures.is_empty() &&
  cut_copies.is_empty()`（生产 prefix-cache-states 16 恒非空，但 capture.rs:179 `between`
  已证明状态拷贝可挂微块边界，续步 plan 天然重算 captures）；② `takes_prompt_cuts` 的
  dataflow&&lent 禁令**可不动**（那是折叠机制非早退）；③ flow_loop 无 stopped() 对应物
  ——新增每（stage0, m）边界原子检查，`next_work` 按 n_micro 收缩自动停发，~30-60 行。
- **排空税算式（本 boot 校准）**：排空 ≈ n_stages × stage_time(micro)。cap 8192 /
  micro 3072 / 6 stage / lent p50 7.0 s ⇒ 每微块每 stage ~0.9 s ⇒ 中段早退多付
  **~4.5-5 s**——micro=3072 时早退不划算，这是"不可中断"设计的另一半理由
  （前一半状态拷贝已由 cut_copies 解决）。**排空 ∝ micro、与 cap 无关**：
  micro→1024/512 则排空 1.5/0.75 s。**micro 是记录 24 未扫的第二维度**（argv-only、
  bit-safe）：代价 = staging 摊销变差（`stage_ahead` 以微块为粒度）+ 微块数×6 的 fill 尾。
- **R1-a v2 设计（替换插组）**：① 触发 = engine 见 decode 行待采样且步预算 > X，
  复用 `set_prompt_stop` 的 Arc<AtomicU64> 形制，新语义"decode 已等待 ≥ deadline"
  （prompt_stop 现语义是请求到达即停，同一通道不同谓词）；② 动作 = flow_loop stage0
  停发 + prompt_ran 记账；③ 门 = 只查 `dataflow && !captures_pending_between` 与
  mailbox 在飞数；④ **前置 GPU 实验（先于代码）**：micro ∈ {512, 1024, 3072} ×
  cap=8192 风暴 A/B，判据 cold4 时长 + pfd starve/act；若 micro 降对 cold 损失 ≤10%，
  v2 排空税被实测封底，再进代码票。
- **状态**：无卡项完成（bin-1232 就绪=32faa77f、规格 v2 改写、本节合并）。
  GPU 队列（均待授权窗/dev 卡道）：① micro-A/B（可与 R2-B 合窗加臂）；② R2-B async
  切换（备品齐，判据=冻结率/cold4≤282s/错误全零）；③ R1-b 原型实施。
  proadv 自停 ~08:00 后做全窗终版 pfd 快照。

## 记录 31（12-31 06:5x CST，R1-a2 前置审计四项闭合：captures 每步重问自愈、长 lend 全表让出坐实降级税、device argmax 通道现成、micro-A/B 备品就绪）

- **续步 captures 自愈成立**（记录 30 留验项①）：`ask_captures` 在**每步计划时**调用
  （lm.rs:14207 `let (mut asked, spaced) = self.ask_captures(prefilling, &plan.chunks, lone)`），
  捕获位置=slot+token offset 随 plan 重算 ⇒ R1-b/R1-a2 的续步无需额外补发逻辑；
  `ask_inside_saves`（captures.rs:263 区域）本就服务"长 chunk 步内边界保存"，与早退续步兼容。
- **lend 期 decode 降级坐实**（记录 30 留验项②）：`lean_lend`（#1369）只用于**短 prompt** 的
  lend（lm.rs:2733 注释 + `short_image_tokens` help）；长 prompt 的 `lend_for` 走全表路径
  （exec.rs:6131 起），且 `is_lent()` 期间免重借（6138）——lent 窗内 decode 行确实跑在
  降级 resident 子集上。**R1-b 让位收益上限 = 冻结部分全收，降级部分另票**
  （把手候选：长 lend 也走 lean / lend 时保留 decode 热点集——`set_lean_lend` 钩子已存在，
  改动集中在 lend_cache 的 lean 谓词，需另立审计）。
- **R1-a2 采样钩子利好**：`Logits::Greedy`/`Pick`（exec.rs:660-676）= **设备端 argmax**，
  行回传已是 pick 标量——riders 微块若用这两型 logits，`flow_done` 里拿到的就是新 token，
  host 写回 Seq 极轻；temp>0 时语义变（设备 argmax≠采样器），生产 agent 流量 temp=0 为主，
  第一版可限定"全 riders 皆贪心才插采样板"，否则退回步末采样（=现状）。
  MTP：draft 重做留步外的裁决不变（规格 6135287f ③）。
- **micro-A/B 备品就绪**（纯 argv，待授权窗）：`/tmp/argv-prod-mic512.nul` /
  `argv-prod-mic1024.nul`（相对 cur1231 仅 index 48 `--long-pipeline-micro` 3072→512/1024，
  argc=88 一致，字节级 diff 已验）。实验设计（记录 30 v2 前置）：arm ∈ {3072 基线, 1024, 512}
  各跑 abcap 风暴 + 自然窗；判据 ①cold4 墙钟（staging 摊销损失上限 ≤10%）
  ②pfd starve/act（早退排空 ∝ micro，为 R1-a2/b 封底）③lent 计数与 restore ms 无回退。
- **生产**：pid 1497859 连续健康（uptime 单调、panic/oom grep=0、itl 25.6ms）；
  proadv-1231rb 在写（08:00 自停后做全窗终版 pfd 快照并入记录 32）。
- **GPU 队列（均需授权窗，按依赖序）**：① micro-A/B（备品齐，纯 argv，可 R2-B 同窗）
  ② R2-B async 切换（备品齐，兼采 async ahead 相位=R1-a2 drain 成本实测）
  ③ R1-a2 原型（dev 卡道，等①②数据定排空税后再写码）。

## 记录 32（12-31 04:4x CST，有效微块尺寸勘误：生产实跑 2048×4 而非 3072×2-3（micro_per_stage=2.0 自适应压至 MIN_MICRO 地板）；drain 标定随之重算；micro-A/B 臂设计核对有效）

- **勘误（记录 30/31 沿用 3072 假设）**：`LongPrompts::micro_for`（lm.rs:2783）
  `want = ceil(tokens / (micro_per_stage × stages))`，默认 `micro_per_stage = 2.0`
  （lm.rs:2612，CLI `--long-micro-per-stage` 未在生产 argv 出现）。
  生产 lent 步：`micro_for(min(8192, budget)=8192, 6) = ceil(8192/12)=683 →
  next_mult_256=768 → clamp(MIN_MICRO.min(3072)=2048, 3072) = **2048**`。
  即 `--long-pipeline-micro 3072` 只是上限，**每 lent 步实为 4 个 2048 微块**。
  步组装处 lm.rs:14785-14790 `set_pipeline_micro(self.capped(micro_for(...)))`
  覆盖 lend_cache 的 `capped(long.micro)` 旧值——后写生效，路径确认。
- **drain 重标定**：步墙钟 p50 7.0 s / 4 微块 ⇒ 微块端到端 1.75 s，每 stage 份额
  ≈0.29 s。dataflow 早退排空 ≈ 在飞 stage-微块 ≤5 个 ≈ **1.5-2 s**（记录 30 用 3072
  假设估 4.5-5 s，偏高 ~2.5×）。R1-a2/R1-b 的让位税相应下调，经济性变好：
  每解冻 5 s 级 decode 流付 1.5-2 s——正负号翻正。
  注意 cap4096 冷窗 +47% 的实测（记录 22）意味着**每步固定成本 ≈ 4-5 s 级**
  （fill 尾 + host 串行段 + mailbox 排空），与单微块 drain 不是同一量——
  早退发生在步中间时只付 drain+截断 staging 摊销，不付新步的 fill。
- **micro-A/B 臂核对**（mic512/mic1024 nul 文件仍有效）：`--long-pipeline-micro 512`
  时 `micro_for` clamp 地板 = 512（`MIN_MICRO.min(self.micro)`），自适应不再抬回 2048；
  但 want = 8192/12 = 683 > 512 → clamp 到 512 ——成立。
  对照臂 = 现生产 3072（有效 2048）；**新增第四臂**：`--long-micro-per-stage 8`
  （want=171→256→地板 2048，等价现行为，排除 per-stage 干扰的安慰剂）不必做——
  改为记录：**基线有效 micro 是 2048 不是 3072**，A/B 表以 {512, 1024, 2048=现状, 4096?}
  为准（4096 需同时抬 `--long-pipeline-micro`，微块数=2）。判据不变
  （cold4 墙钟 + pfd starve/act + after-restore 窗速率差）。
- **R1-a2 接口草图（exec 侧）**：`flow_done` 已知 micro 序号 m 与 shapes[m]；riders 微块
  = `shapes[m]` 仅含 decode 组（`!lead.verify`、rows 少）。采样回路复用
  `Logits::Greedy/Pick` 的**设备 argmax**通道（exec.rs:662 "no vocabulary-sized row to
  copy back"）——riders 微块的输出本就是小整数，host 读回成本低；
  新缺口 = engine 侧 `Seq` 推进钩子（argmax→token→`fed` 历史）要在步中点执行，
  `finish_step` 现有逻辑需拆出 per-seq 的"提交一 token"子程序。改动点清单已在规格 §追加。
- **状态**：生产 1497859 健康（04:24 CST，uptime 5195 s，dec=1，itl 25.6，错误 grep=0）；
  proadv 在写至 08:00 自停；bin-1232/mic 臂/规格全部就绪待 dev 卡道。

## 记录 33（12-31 05:0x CST，bin-1232 CPU 单测基线全绿；记录 32 的 micro= 日志疑点闭环：INFO 仅在 VRAM 收紧时打印，0 命中=正常）

- **testbuild-1232 rc=0**（04:41:17，`cargo test --release --features cuda --no-run -j6`，
  worktree `/data/Projects/LLM/src/legion-wt-bump1232`，tgt-1227b 复用；6 warnings 无错误）。
- **CPU 单测基线（全绿，bin-1232 谱系 32faa77f）**：
  - lib 全量：`legion-0723d4444a02a4cd` **3968 passed / 0 failed / 352 ignored**（424.7 s，
    4320 总数；ignored 均为 needs-a-GPU 臂）。log：`/data/work/legion/logs/libtest-1232.txt`。
  - `residency`：10/0/10 — **`riders_ahead_of_a_long_chunk_are_bit_identical` 通过**（记录 27 的
    riders 位一致口径在 CPU 夹具下成立）。
  - `pipeline_groups`：1/0（`pipeline_groups_answer_the_same`，#415 组流水位一致）。
  - `engine::lm::captures::tests`：6/0（含 `without_captures_every_point_ends_the_chunk`、
    `points_the_step_cannot_split_at_cut` — R1-b 早退语义的现状锚点）。
  - `tp_pair/tp_node::tests::two_pairs`：9/0（含 `sequences_beside_a_long_prompt_run_alike_on_both_ranks`）。
- **记录 32 疑点闭环（`micro=` INFO 0 命中）**：该 info! 行在 `long_micro_cap` 内、且只在
  `lent_micro_cap` 返回 >0 时到达——`cap >= micro`（VRAM 容得下整块 micro）时函数走
  `return (0, 0)` 静默早退（lm.rs@9d9e958d:14236-14237 语义）。生产日志有 298 条
  `expert cache lent to a long prompt` 而封顶行 0 条 ⇒ **每次 lend 均未触发 VRAM 收紧，
  long_cap=0，`capped()`=恒等**（`fn capped` lm.rs:14267）。步组装处 `big` 分支
  `set_pipeline_micro(self.capped(self.long.micro_for(...)))`（lm.rs:14904 区）⇒
  **生产有效 micro = micro_for(8192,6) = 2048、每 lent 步 4 微块**——记录 32 结论成立且
  现有日志证据一致（0 命中是"无额外收紧"的证据而非观测缺失）。
- **HEAD 增量核对**：`git diff 9d9e958d..32faa77f -- src/engine/lm.rs` 在
  MIN_MICRO/micro_per_stage/micro_for/封顶 INFO 区域**零差异** ⇒ bin-1232 与生产 bin-1231
  在有效 micro 上行为一致，记录 32 的"bin-1232 上可验"项以静态 diff 方式关闭（无需日志验证）。
- **A/B 臂地板门复核**：`MIN_LENT_MICRO=512`（lm.rs:2641）、`LENT_MICRO_MARGIN=64 MiB`（:2645）。
  mic512 臂：`--long-pipeline-micro 512` → `micro_for` clamp 区间退化为 [512,512]，want 683→768
  被钳至 512 ——成立；mic1024 同理 [1024,1024]。若臂上出现 VRAM 收紧（`micro-chunks capped`
  INFO 首次可见），该样本的 cold4 数据要按 cap 生效窗剔除。
- **状态**：生产 1497859 未动（cap8192 回滚基线）；proadv 在写至 ~08:45；GPU 队列首位仍是
  micro-A/B（argv-only，需授权窗）；R1-b 代码票等 A/B 数据封底。

- **基线扩展（05:0x 追加，集成测试二进制两批全绿）**：
  - `inttest-1232.txt`：empty_step×2 / engine×2 / spec_mtp×2 = **28 passed / 0 failed**
    （spec_mtp 双 feature 变体各 11，9.7/18.1 s）。
  - `inttest-1232b.txt`（KV 形态系，与生产 `--kv-host-tokens` 直接相关）：
    kv_host_tier / kv_on_demand / kv_overflow 全过，kv_quality×2 ignored(needs-GPU)，
    kv_types **2/0（154.7 s）**；末行 rc=127 系第二个哈希笔误（文件不存在），非失败。
  - 合计 CPU 基线：lib 3968/0 + 定向与集成臂 ~60/0，bin-1232 谱系在纯 CPU 口径无回归。

- **记录 34 早期快照（05:1x CST，proadv 在写、窗未闭合，仅部分窗数字，终版以 ~08:45 全窗为准）**：
  - `flk.py` 对数口径（bin-1231 新 boot，cap8192 回滚基线，rows 2940，span 5874 s）：
    **单流 decode p50 = 40.3 tok/s**（n=1716 样本窗）、**双流 p50 = 73.2**（n=362）
    ——双流聚合≈单流 1.8×，乘算初步可见；此 boot 暖路单流明显高于昨日 12-18 档
    （记录 29 taxwin3 同 boot 后段：40.1 after-restore vs 30.1 other，回填税证伪再次成立）。
  - `snap1231b.py`：全窗 tg_agg=26.95、pp_rate=427-507；**pf_active 1166 s 中 starve 672 s
    （57.6%）**，tail600 窗 starve=100%——冷 lend 窗内 decode 冻结仍是 R1-b 的直接目标量。
  - log 事件计数：`expert cache restored` 41 窗、`micro-chunks capped` 0（静默早退口径，记录 33）。

- **记录 34 终版（08:22 CST 全窗，proadv 自然结束，rows=8980，span=17998 s ≈ 5.0 h）**：
  - `flk.py`（67 个 restored 窗，对数口径）：**单流 decode p50 = 40.8 tok/s**（n=3689）、
    **双流 p50 = 72.9**（n=435）——双流聚合 ≈ 单流 1.79×，乘算稳定复现（早期窗 40.3/73.2 一致）。
    restored 窗内单流同为 40.8（n=3680）：回填窗对已暖流无速度惩罚，记录 29 结论再次成立。
  - `taxwin3.py`（16 s 窗，rests=67）：**after-restore 36.8 tok/s vs other 16.5**——比值 2.2×，
    "回填税"方向仍是证伪（after 窗更快，因它们多与低并发暖流重合；other 含冷 lend 压制段）。
  - `pfd.py`（最长 pfstep 单调段口径）：pf_active% = **13.6**、**starve/act = 32.1%（n=700）**、
    lent p50 = 14.0 s / p90 = 40.1 s / max = 3952 s、**31.71 MB/coldtok**。
  - `snap1231c.py`（全窗口径）：tg_agg = 17.52、tg_per_flow = 45.01、pp_rate = 441.4；
    pf_active_s = 2444、starve_s = 1618、**starve_pct = 66.2**；tail1800 starve=46.1%、
    tail600 starve=7.3%（收尾段并发低）。
  - **口径注记（下一轮钉死）**：starve 两脚本差异大——`pfd.py` 只在"最长 pfstep 单调段"内计
    （32.1%），`snap1231c.py` 全窗计（66.2%）。R1-b 判据（§2 阶梯 3）应固定取**全窗口径**并把
    "starve = pf_active 且 dec==0 的采样对"写成文档定义，避免 A/B 两臂各用各的尺。
  - **R1-b 立项输入确认**：全窗 tg_per_flow 45.0 而 tg_agg 17.5、pf_active 2444 s（13.6% 墙钟）
    中 starve 1618 s——冷 lend 窗内 decode 冻结仍是首要把手；40.8 单流 vs 9.4-12 的昨日档差
    由本 boot 低并发（平均并发 ~0.39 flow）造成，非速度回归。micro-A/B 与 R1-b 卡道验证转入
    GPU 队列（需授权窗）。

- **F2 拍板（记录 34 附带，正式挂账关闭）**：F2（同 boot 自有写免哈希）**裁定维持挂账、
  不推**。依据：① B 票（滚动表+字面展开）达标后 F2 只剩边际收益
  （docs/ac922-revive-fix-prod-validation-1226.md §F2）；② 当前生产 boot（9d9e958d，
  08:41 CST 采样）conv_tier 全窗 `revive_aborts=0 / upload_fails=0 / states_bad=0 /
  states_stale=0`——F2 针对的"自有写再哈希浪费"场景未在健康口径中形成可观测损失。
  **复活触发条件（任一命中即重开 F2 评估）**：某 boot `states_stale > 0` 或
  `revive_aborts > 0`，或暖路 revive→first-token 实测 > 100 ms（记录 30 后基线 ~0）。

## 记录 35（12-31 09:2x-09:4x CST，R1-b dev 卡道冒烟套件落位：只写不跑，全链自检通过）

- **套件清单**（全在 `/data/work/legion/`，授权窗一到即可 `setsid nohup bash r1b-card-smoke.sh 500 ...` 单臂起）：
  - `build-r1b-argv2.py <stop>`：从生产 88 参 argv（`/tmp/argv-prod-mic512.nul`）生成
    `/tmp/argv-r1b-500.nul`（90 参：+`--flow-stop-ms 500`、`--host 127.0.0.1`、`--port 8159`、
    `--conv-disk /data/cache/conv-tier-r1b-smoke`）与对照臂 `/tmp/argv-r1b-0.nul`（88 参、无 flag）。
  - `build-env-r1b.py` → `/tmp/env-r1b.nul`（47 条 = 生产 env，CUDA 集合 0,1,2,5,6,7 不变，
    `RUST_LOG=legion::model::core::exec::dataflow=debug` 定向早切日志，panel off）。
  - `launch1231-r1b.py`（BIN=bin-1232b-r1b/legion，health 轮询 :8159，pid/log 落 /tmp/r1b-*）；
    `r1b-busy.sh`（>1 GiB 占用即拒——当前 8 卡全忙 BUSY-REFUSED 正确触发）；
    `r1b-card-smoke.sh`（busy 门 → argv 重建 → 启动 → proadv-r1b 采样 420 s + salted c0-3×40860
    冷窗 + 12 轮暖流 → `dataflow step ended early` 计数）；`proadv-r1b.py`（stats :8159）。
  - `r1b-read.py`（A/B 读数：tg_agg/tg_per_flow/pp_rate/starve_pct 全窗口径）——对记录 34
    proadv 全窗复算 **与 snap1231c 逐位一致**（tg_agg 17.52、starve 66.2、span 17998 s），口径自检过。
- **两个设计裁定**：① tier 隔离用**专属空目录** `conv-tier-r1b-smoke`（初版误指向 GSQ 车道在用的
  conv-tier-dev2p——lane.sh 注释钉死共享 tier 会互相作废 revive；salted 夹具全冷窗起步，空 tier 无污染）；
  ② lane.env 会 re-export LEGION_BIN/MODEL/EXTRA 覆盖外值，故**不走 legion-lane.sh**，
  沿用 launch*.py+argv.nul 单变量通道（与 mic512/mic1024 臂同型）。
- **授权后的执行序**（记录在案待窗）：D-a 臂500 冒烟（早切计数 >0 且 bit 对照 = 输出 sha 与臂0一致）→
  生产 A/B（starve 66.2→≤30、tg_agg 17.5→≥25 判据，r1b-read.py 同尺）。当前无授权：GPU 队列
  首位仍是 micro-A/B（argv-only 同套件可直接换 argv 复用），R1-b 卡道冒烟排队其后。
- **生产快照（只读）**：pid 1497859 uptime 23796 s（02:56:38 CST boot），prod-watch 5 min 连续
  SNAP-OK，health git=9d9e958d 不变。
