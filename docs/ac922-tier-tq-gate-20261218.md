# tier-TQ（V-only·conv-tier 磁盘档）质量门结论（2026-12-18，GPU3 双臂配对）

## 实验设置
- 双臂同机同 bin（bin-tqlt sha256=be5b601f4a4e，tier-tq 树 @8f3d8a1），GPU3 单卡 lane :8097，
  ctx 131072、kv_vram 95680、MTP draft 开、prefill-slots 1。夹具/脚本 /data/work/tqgate3.sh，
  结果树 /data/work/legion/f5/tqgate3/{R,T}，chain 日志 chain.log。
- R = --conv-disk-codec off；T = --conv-disk-codec v-tq4（Hadamard+Lloyd-Max tq4 落盘，
  复活入 VRAM 前解回 q8_0；K 侧与 host mirror 不动）。其余参数逐字相同。

## 门清单结果（全部通过）
1. **det 三跑**：双臂各自 det_same=true、acc 6/6；且**双臂 sha 组逐字节相同**
   （e523274d…、cd6edae3…、b8127a16…、c69f819b…、bdedced3…、5309bdcf…）。
2. **needledeep2 @65536**：双臂 3/3（f=0.25/0.50/0.75），答案串跨臂一致。
3. **tqcell prime→park→live**：park（47538 tok 驱逐落盘）R 532s / T 533s；
   live 复读序列哈希 ≡ prime（24daac676d89 / 599bf4bf59d4 / d5d207e7e11d / 4cf6d5005935），
   **跨臂同样一致** —— 冷层 tq4 往返在输出端无损（本夹具口径）。
4. **盘上体积**：du R=13523 MiB → T=7270 MiB（**−46.2%**）。构成：
   常规 blob 5367→4576 个、单块 1409024→1200128 B（−14.8%，V 分量压缩比）；
   大 state blob 56→18 个（单个 118038536 B 不变）。差值账：1058×1.34MiB + 38×112.5MiB ≈ −5.4 GiB。
   blob 计数差异（大 state 落盘减少）记录为观察项，不影响验收（读路径两侧同源）。

## 判定
- **通过**。tier-TQ 磁盘档可在生产灰度：lane.env 追加 `--conv-disk-codec v-tq4`，重启生效。
- 回滚 = 去 flag 重启；T 臂盘上文件旧臂可读（magic 分流，互不污染）。
- 收益口径：conv-tier 字节 −46%（盘容量+刷盘带宽+复活读流量同比例受益，
  对应挂账"深窗 tg +2~4% / restore wall −25%"的字节侧；tg 需生产灰度后配对量尺裁决）。

## 边界声明（诚实记账）
- **不作全局 bitwise 不变宣称**：跨臂同 sha 仅覆盖本夹具触发路径（det/needle 小窗走热路径、
  tqcell 覆盖冷 revive 复读）；深窗(>131K)注意力数值路径不在 GPU3 单卡 lane 内，未测。
- host mirror（--kv-host-codec）与 K 侧（P4 kv-tq4 档）未启用、未测，维持挂账。
- 262K/1M 深窗的 size 比例可能不同（大 state blob 占比升高会稀释 −46%），生产灰度后以 du 实录。
- 上游对比：本实现与 836-share-bufs / MFlashKV 路线无冲突（codec 边界在 conv_tier 读写侧）。
