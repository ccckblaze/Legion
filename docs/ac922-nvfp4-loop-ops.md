
## §45 · Bump-1240 上线与生产崩溃结案（2026-12-08）

**崩溃根因（指纹定罪）**：生产 `bin-ws.new`（Dec 5 22:52，head fc41c74 线）**早于 F1 修复**
（`4ddaa160` residency(f1): the tail of a scaled block, Dec 7）。最近两次生产死亡
（07:36 boot 死于 08:01，pid 3746387）特征完全吻合 §27 的 pre-F1 Tail 洞化路径：
boot 内 4×`expert cache lent` + 21× hydrate，Xid31 IMA
`FAULT_PTE VIRT_READ @0x43_d4000000` @ PCI:0004:04:00（dev1），rows=1 短 decode。
⇒ **崩溃 = 旧二进制缺 F1**，不是环境/驱动问题。

**bump-1240 编译**（worktree `/data/work/legion-src-b240`，HEAD 49229bb）：
- 配方 = build-nvmirror 同款：gcc-toolset-12、`CUDACXX=cuda-12.4/bin/nvcc`、
  `CMAKE_CUDA_ARCHITECTURES=70`、`-mcpu=power9`、`RUSTFLAGS=-C target-cpu=pwr9`。
- 坑1：新 worktree 缺子模块 ⇒ build.rs 报 `third_party/ggml is empty`，
  从 legion-src-q4 cp -a ggml+stb 解决（670576c 含我们的 Volta mmq-volta 线）。
- 坑2：裸 shell 无 CUDACXX ⇒ cmake 找不到 nvcc。
- 结果：`Finished in 12m 18s`，EXIT=0，无 CUDA 侧编译错误（#1240 topk_wide radix/shuffle 在 sm70 可编）。
- 安装：`/data/work/legion/bin-b240`，sha `3d3849c4…`，head 49229bb。

**最小复现验证（lend-ladder，8097 bench 通道）**：5 档 11K→259K 全部 `rc=0
lend=0→(boot 计 4 次 lend) cudaerr=0 health=200`；最深 259,682 tok 满窗不崩。
旧 bin 同夹具在浅档即死。⇒ **F1 修复有效，崩溃案结**（真实流量复核进行中）。

**tokenization 裁决（上游 #1225）**：`tokenizer.rs` qwen4 分支采纳 `ignore_merges=true`
——与上游行为对齐，但 **q4 模型的 token 流改变**，q4 系全部基线（五项 3/4/5）需重测；
qfn 不受影响。质量门（det×3+NIAH+acc 哨兵）在 q4 定档前必走。

**待办**：五项 bench queue13 复测（含 #1235 q4+MTP 解锁臂、#1240 q4-1M PP 复测、
STAGE=1 深窗臂）；生产真实流量 60 min 无 Xid 后正式定档 bin-b240。
