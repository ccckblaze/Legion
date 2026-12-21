# 挂账台账（2026-12-14 晚，当前线程全量）

## 12-21 刷新（本线程，panic 归因完成后）

### 已落地待批
- **换产 bin-1221**：三门禁全绿（见 f0bd07b），当前生产仍是 bin-1220。等用户批准；
  注意 5464b8c→10e1f5a 之后还有面板补丁（10e1f5a），换产时可一并带 tools。
- **外置板崩溃面缓解**：面板 `PANEL_NVML_SKIP_UUID` 白名单已备好（10e1f5a），生产
  collector 重启时带 `PANEL_NVML_SKIP_UUID=GPU-<3号>,GPU-<4号>` 即可不再 open
  /dev/nvidia3/4；另 llama-emma.service 的 CUDA_VISIBLE_DEVICES=3 已建议外部线改
  （doc b0021d4），未改前 fallback 一旦被 touch 会在外置卡做 CUDA init。
- **DS41 冒烟重派（挂起）**：14:18 panic 发生在 bin-1221 + 扩展板卡 open 路径上
  （非 bin-1220 生产问题、非 cache 超额形态问题）。纪律：生产连续稳定 ≥30 min
  （看护日志 watch-20261221-1500.log 出数）后，向用户申请 GPU3/4 使用许可再跑；
  脚本 /data/work/ds41-smoke.sh 已是修正形态（host 专家 + ngram direct，:8094）。

### 无卡可推进（不打扰生产）
- v-tq4 dev 验证（用户：dev 完成即可，不上生产）——但 dev 载体 GPU3 属外置板，
  受 panic 纪律约束，同样待许可；无卡部分=读码/口径文档。
- 层2 轮转窗（lend/micro_for）主票：设计文档就绪（action-path 层2 段），实现可在
  worktree 先写（编译=无卡），上机验证需 dev 卡。
- conv-tier scan 漏计 state 项的容量记账补丁：立项方案 §5 前置条件，改动局限在
  Rust 侧记账函数，可先写码+单测。


## 已落地、待生产静默窗执行
1. **promote bin-6323.new**（63.22 hydrate-hold + 上游 #414-#417 + P2 冷层 loop 分账 +
   decode-band 遥测 + TUI 排队年龄）。脚本 `eval/promote6322.sh` 已指向 bin-6323.new
   （lane.env 加 LEGION_HYDRATE_HOLD_MS=30000 → wprod restart → gate.sh 4 → boot 归档）。
   判据：#417 hc_mv1 在 qfn 单流 det 档应有 tg 增益（作者 2xV100 +7.9%）；深窗 revive 无回归。

## 等用卡窗口（dev 2 卡起步即可）
2. **promote 后基线复测**：单流 8K/128K tg、C2@123K 聚合、revive wall——对照
   `AC922-bench-catalog.md` 的 bin-coinit 基线，确认 #417/#1375 的净效应，再谈 6 卡。
3. **6 卡最佳实践重排**：bin-coinit 的 6 卡 lane 在 bump 后需重取基线（历史：6 卡
   tg 不比 4 卡高，层数切分变富；新 mixer 可能改变这一形状的平衡）。

## 挂账不排（有触发条件）
4. **tier-TQ（V-only）**：方案在 `docs`（coldtier 线），代码在旁支未并入
   （9cc102e 系）。触发 = 深窗 host-wait 实测仍 >20% 且轮转窗修复后。
5. **K+V=tq4（P4 档）**：触发 = 业务真要 >2 并发满窗。
6. **NVFP4 fragment-order 内核重写**：12-12 第二更正判"现役 mv 道读形已近最优"，
   开火条件 = 步级测量证明装载扇区是 decode 一阶项（现证据反对）。
7. **SpecPrefill / 同刻去重**：冷 prefill 计算本身，周级。
8. ~~revive-1.01s 生产窗复测~~ **已结案**：bin-coinit boot 145118 复算，
   revive-queue.py tax band 0.9-1.1s = 0/32 —— 1.01s 哈希定时器税已死，F1+F3 随
   coinit 上线生效；hydrate 组 queue p50=2005ms 属深窗准入排队（resident budget），
   非复活定时器，归层 2 轮转窗票管辖，不另立案。

## 已结案（不再跟进）
- **loop 全线**（用户裁定：质量证伪 + 性能净亏；见 ac922-loop-migrate.md §6）。
- **P0 LoRA joined**：bit 安全成立、速度税噪声级，价值并入解锁性（无后续刀）。
- **graph-key phys 去重**：判为 boot/VRAM 票，非每步算力，不排。
- **§63.22 判别性验证**：两臂 4x124K 全 cached 复活、零 give-up（doc §5b）。
- **monitoring 实时排队时长**：双轨闭环——web 面板的 in-flight live rows 已带逐请求
  age（/v1/stats live 表，queued 行有状态与年龄），TUI 头部补了队列最老年龄
  （b938c3e，merge_stats 取 max → EngineSnap → 两行头部）。判据 = 风暴期直接读
  "N queued · oldest X s"，不再只有计数。
- **/data 冷层清扫**：202 个一次性 conv-tier 删除，磁盘 100%→36%（3.7 TiB 空闲）；
  生产 tier s88six 保留，扫后 blobs_mismatch=0、revive_aborts=0、486 GiB 正常驻留。
- **3 个 lib-test 预存失败**：环境依赖，非本树引入，与 tier 树同款。

## 上游观察（第三轮，未合并，12-14 深夜）

origin/main 已到 3909dc6（0c6a2f8 之后两笔）：
- **#418 `--spec-draft-vocab-list builtin`**（202df6e）：Qwen4 MTP 草案头只给 24,000/248,320
  行打分的窄词表副本（Basalt 列表，MIT，随仓 data/draft-vocab/qwen4-mtp.txt）。DGX Spark
  单流 +6-8%（draft pass 2.0->0.8ms），4/16 并发持平，prefill 不变，代价 26 MiB VRAM。
  深窗无增益（自适应深度 2-3 草稿即停，8 草稿反而 -18-24%）。适用面核对：qfn/q4a3b 词汇表
  正是 248,320（builtin 白名单命中）。promote 定档后可作为纯配置臂测短窗带 tg；非 bitwise
  （草案分布变 => 文本可变），走三门禁。
- **#423 prompt_logprobs**（3909dc6）：/v1/completions 逐位打分，teacher-forced 质量检查
  现成工具——可替代我们 divprobe 的手工链路。
裁决（用户既定纪律）：非作者主线的不追 bump，确认方向不冲突即可；两笔记入此观察，
待 6 卡基线落定后按需取用（#418 优先，配置级）。

## 待办（非卡类，排期明确）
- **/data/Projects/LLM 代码归位迁移**：用户既定"完成工作后统一迁"。当前 /data/work 下
  legion 旧树（44G，生产 lane 持有）、legion-src-tier（活跃）、merge-trial（历史）等
  11 个目录 + 多个 target。迁移前置 = promote 落定 + 6 卡基线取完（lane.env/wprod/
  systemd-less 脚本全部路径硬编码 /data/work/legion，迁移=一次全链路径重写+重启窗）。
- **6 卡切换已备**：eval/cut6323.sh（门控：sha 身份、GPU2 空闲、5 分钟静默、hydrate-hold
  对齐、watcher 退位、回滚已测）+ eval/lane.env.six + s88six ladder 夹具齐；只等 GPU2
  （用户 tts llama-server pid 271967，~11.4 GiB）。

## dead-cold 基线（promote 判据，bin-coinit 时代）

- boot 145118（bin-coinit）: deep=480, dead-cold=5 (1.0%), walls 271/821/635/579/464 s, revived 中位 28.9 s
- boot 110236（bin-coinit）: deep=374, dead-cold=4 (1.1%), walls 247/547/209/130 s, revived 中位 20.9 s
- 工具：eval/deadcold.sh <bootlog>（deep>50K 行的 cached=0 计数与 wall 分布）

promote（bin-6323 = 63.22 hold + #414-#417 + P2 遥测）后判据：
1. dead-cold 占比下降（目标 <0.3%，行不死=hold 生效）；
2. 单流 det tg 上行（#417 hc_mv1 在 V100 1-3 列：作者 +7.9%，同哈希）；
3. hydrate_held>0 且 hydrate_silenced==0 出现在 /health。

## /data 冷层大清理（12-14 晚）

/data 曾三度触顶（100%，余 43G）：/data/cache 203 个目录里 202 个是 bench 时代的一次性
conv-tier（可再生数据，删除只损失复活命中）。保留生产持有的 conv-tier-s88six（清理后
486 GiB，名义配额 512 GiB），其余全删；/data 回到 36%（余 3.7 TiB）。
生产引擎复核：blobs_ok 24937 / mismatch 0 / revive_aborts 0，写盘恢复。
此前还删了 s88six 以外最大的三个过期档（prod-nvf.loop-20261211、s85c、q4loop，约 605 GiB）。

教训（待办）：bench 脚本应统一写 /data/cache/bench/<run>，且 harness 收尾删自己的 tier；
本次起 eval 夹具默认这样放（新 fixture 生效，旧目录不清不算违约）。
