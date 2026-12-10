# AC922 深风暴下的 agent 链地板：warm 行 15.5 s 首 token 等待的拆解（2026-12-10 生产 boot 11:16，bump1210 + ws90）

**结论先行**：09:41 崩溃 boot 与 11:16 修复 boot 的"暖行 tg 8.9-19、聚合 ~31 不乘算"里，
decode 侧其实正常（rider 行在风暴中仍 17-19 tok/s，ws90 的 gap 轮在工作）；
**真正的残余账在 prefill 步的粒度**：一条 210K 冷行以 8192-token 微块独走时，
每步 7.7 s（NVFP4 pp ~1060 tok/s × 8192 ÷ 竞争 ~2.2×），同窗任何 warm 行的
重验（只有几百个新 token）也要等 1-2 个步边界 ⇒ 每回合固定 +15.5 s，风暴期 admission 排队 6-110 s。

## 账目（日志 `logs/legion-4-20261210-111609.log`，UTC 04:33-04:51 窗）

- 冷行 prompt=210560 cached=0：prefill_seconds=442.1（04:33:13 起跑，04:40:35 出首 token），
  全程 `chunk_tokens=[..., 8192]`、`step_ms≈7.6-7.9`、model_gb/步 ≈ 610-665 GB（link 73-78 GB/s 未顶满）。
- agent 链 warm 行 n=157（cached>99%，缺 69-317 token）：
  - 静默时段：prefill_seconds 地板仍 ~15 s？— **不是**。风暴前 04:35-04:39 每行 15.02-15.69 s，
    与冷行 8192 大步同窗（step 387/388 = [46,8192]/[23,8192]）：warm 行自己的计算 ≈0.3 s，
    等的是步边界。两拍一窗即 15.5 s。
  - 排队账：queue_ms 6.1-6.7 s（静默，resident-window-budget pop 等）→ 风暴 98.2/100.5/110.5/111.7 s。
- decode 侧排除：`veto_lend=0 veto_shape=0`；04:47:16 起轮转窗成形（formed=1，max_decoding=4）；
  风暴内完成的行 decode_tok_s = 8.9/18.3/19.1/18.3 —— rider 病已由 ws90 压住，
  剩余低值（8.9）属于与冷大步共享步槽的那条。
- 纠正旧口径：`docs/ac922-rider-lane-plan.md` §0 判死的"每步一采样"确实是病根史，
  但 210K+ 档"聚合不乘算"现在钉死为 **单条冷 prefill 的步粒度独占 + admission 串行**，
  与 lend/轮转窗无关（veto_prefilling 账吻合：形成账在 04:44-04:47 全是 veto_prefilling=1..3）。

## 候选把手（按侵入度）

1. **混合负载下的 pp 让步**：warm 行在编时把冷行微块上限从 8192 收到 2048-4096
   （`--max-batch-tokens`/micro 族）。反面教材：`exec.rs:3043` "每块必读全部路由专家" ⇒
   缩块会放大冷行自身的墙钟（W1 的 512 教训），要按"有 warm 等待者才缩"的条件形态做。
   改 batch 形状 ⇒ 三门禁。
2. **admission 的 pop 地板**：静默时段 6.1-6.7 s 的 pop 等待与 revive 1.01 s 定时器同族
   （`docs/ac922-revive-queue-1s.md`，dev ladder 还挂着）——一并裁决。
3. **风暴整形已有旗标未扫参**：`--prefill-slots 2`（现产）对 210K 档是否应=1、
   `--admit-prefix-wait-ms 60000` 的 yielding 对异会话冷行是否该关掉——dev 配对臂。

## 与 tier-TQ 的关系

本票不动字节账。warm 重验的 host→VRAM KV 读回 + 风暴期刷盘是 tier-TQ V-only 的靶区
（−24% 搬运），两者正交；若 T 臂过门，本票的步粒度实验放在 T 定档之后做，避免双变量。

## 验证队列（dev 卡 2/5，T 臂收官后）

- 夹具：1×210K 冷 + 4×226K warm 链回合（每回合 +300 tok）同窗；
  读数：warm 行 prefill_seconds 分布、admission queue_ms、冷行 prefill 总墙钟。
- 臂 A：现产（8192/ps2/admit60s）；臂 B：`--max-batch-tokens 4096`；臂 C：B+`--prefill-slots 1`。
- 判据：warm 首 token p50 ≤ 8 s 且冷行墙钟劣化 ≤ 15%；改形状 ⇒ quant_quality+divprobe+NIAH。
