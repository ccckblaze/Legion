# AC922 跨岛 peer 缺陷：#262 修复在 4 卡 0,1|3,4 几何上的不完全性（白盒解剖）

> 状态：已定位（源码级）。上游 issue #266 的回帖素材。定档迁移（`--spec-depth-stop` 红利）当前被此缺陷阻塞。
> 实测判决见 runbook §431.7/§431.8（2026-11-29）：NOMM 臂（无 MTP）走 conv-tier 热复用快填仍崩 ⇒ 与 MTP 无关。

## 1. 症状

- 二进制：bin-gate / bin-e1v 血统（`51ea5b8` 合入上游 `0e85cd9` = PR #262，含 #248 lent-step-buffer 语义）。
- 形状：4 卡 layer-split（物理 GPU 0,1,3,4；`--pipeline-groups 4`；`--long-dataflow-peer` 开）。
- 触发：261872-token 级深窗（131K 单流不触发）；lend 发生后 30-46 s。
- 报错：`batch step failed: cudaMemcpy: invalid argument` ×N，整窗崩。
- 对照：**retry4 血统（`a4c6c9e`，不含 #262/#248 面）同形状从未崩**；姊妹/V1 期 2 卡（单岛）过测。

## 2. 拓扑事实（本机，`nvidia-smi topo -m`）

```
        GPU0 GPU1 GPU3 GPU4
GPU0     X    NV2  SYS  SYS
GPU1    NV2    X   SYS  SYS      0,1 = NUMA0 岛（NVLink2 全互连）
GPU3    SYS  SYS   X    NV2      3,4 = NUMA8 岛（NVLink2 全互连）
GPU4    SYS  SYS  NV2   X        岛间 = SYS（PCIe + UPI，cuDeviceCanAccessPeer = 0）
```

4 卡 stage→GPU 映射下，stage 链的邻接对为 `(GPU0,GPU1) ✓P2P`、**(GPU1,GPU3) ✗跨岛**、`(GPU3,GPU4) ✓P2P`。

## 3. 故障链（代码级）

1. `0e85cd9` 的 `share_lent_steps`（`src/residency/cuda/spill.rs`）把 stage 邻接 GPU 对注册进 `LENT_PEERS`，但逐对做 `can_reach(p,d)`（driver 视角 `cuDeviceCanAccessPeer`）过滤——**跨岛对 (1,3) 被静默过滤**，不授予任何 access。
2. `lent_map` / `spill_map` 的 `cuMemSetAccess` 只列 `lent_access_ids(device, mask)`：**全部是 `CU_MEM_LOCATION_TYPE_DEVICE`，从不包含 HOST**。
3. 拷贝侧（`src/model/core/exec/dataflow.rs`，mailbox 建立处）：`enable_peers` 对跨岛对失败时按注释降级——"The hand-off copies still work, through host memory"。**这是 host 中继，不是跳过**：它要对邻 stage 的 step buffer 做 `cudaMemcpy`，而该 buffer 是对端的 **mapped VRAM**（`cuMemMap` 产物，#248 语义），access 表里没有 host 条目 → host 不可达 → `cudaMemcpy: invalid argument`。
4. 为什么只在深窗触发：只有长 prompt 的 step buffers 才会 map 到 lent slots 的 VRAM（#248 起）；浅窗 step buffer 不走 `lent_map` 路径。
5. 为什么 2 卡过测：单岛内所有邻接对 `can_reach=1`，hand-off 全程 GPU-to-GPU，host 中继路径从未执行——mapped 内存缺 host 授权这一点不被暴露。
6. 为什么 retry4 不崩：该血统没有 #248 的 lent-mapped step buffer，`cudaMalloc` 内存被 `cudaDeviceEnablePeerAccess` + host 双面天然可达。

**一句话**：#262 修的是"peer 直写不覆盖 mapped 内存"，但它只在 P2P 可达对内授予 access；P2P 不可达对退回 host 中继时，mapped 内存同样不覆盖 host——修复缺了另一半。

## 4. 修复形态

- **F1（最小，推荐先做）**：`share_lent_steps` 对 `can_reach=0` 的邻接对，在双方 `LENT_PEERS` 之外追加一个 HOST_NUMA 授权位；`lent_access_ids` 据此在该 device 的 access 表中加入 `CU_MEM_LOCATION_TYPE_HOST_NUMA`（id = 该 GPU 的 NUMA node，topo 表可读：岛0→0，岛1→8）。代价：host 中继 mapped VRAM 走 ATS/PCIe，比 device-direct 慢；先换正确性。
- **F2（更彻底）**：pair 级降级——`set_dataflow_peer`/mailbox 建立时逐对查 `can_reach`，对不可达对回退**非 mapped** 的 step buffer 分配（`cudaMalloc` 原路），peer 语义按对生效而非全局。改动面更大，涉及 `lent_type` 选择器。
- 两者都不动数值路径：step buffer 是传输介质，字节不变，`det` 门即可验收。

## 5. 验收门（本机）

1. 单测：`spill/tests.rs` 增跨岛对断言（access 表含 HOST_NUMA 或非 mapped 回退，按 F1/F2 形态）。
2. 4 卡 boot：262K C2 fill ×2（PRODC2 形状）零 `cudaMemcpy`。
3. 判别：gate 臂（`--spec mtp --spec-depth-stop 65536`）+ 262K C2 贴 paired 新尺 N0 带（~10.6/窗中位）。
4. qualgate：det 三跑 6 prompt + acc 6/6 + 8K 哨兵 tg 带内（91-95 应保留）。

## 6. 与定档的关系

- 定档（runbook §431.6）= retry4 + 深度 gate。gate 两 commit 已干净变基到 retry4（分支 `gate-r4`，本地 `c447702`；服务器 `/data/work/legion-src` 同分支，构建中，产物 `bin-gate-r4`）。
- **`gate-r4` 血统不含 #262/#248**，预期 262K C2 不崩——它走的是 retry4 的非 mapped step buffer 路。若 `bin-gate-r4` 实测通过，定档可绕开本缺陷直接收短窗红利（91-95 tg），本文件转为 #266 回帖与未来 rebase 上车的护栏文档。
- 若 `bin-gate-r4` 也崩（说明崩溃面比 #262 血统更宽），F1 补丁即为解锁件。
