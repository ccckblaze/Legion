# AC922 2026-12-21 五次内核 panic 归因（供硬件线接手）

签名统一：Oops: Kernel access of bad area, Tainted P/OE, nvidia 550.54.15。
kdump 存档：/data/crash/127.0.0.1-2026-12-21-{11:56:13,12:10:41,12:18:46,12:24:40,14:18:33}

| 时间 | uptime | Comm | 当时活动 | 归因 |
|---|---|---|---|---|
| 11:56 | 79190s | tokio-rt-worker | 6卡生产已跑22h（boot -6） | 生产期驱动路径，非我方新代码触发 |
| 12:10 | 387s | legion | DS41 冒烟 cache 形态（306 GiB 锁页超额，已改 host 形态） | 我方触发（超额已修） |
| 12:18 | 31s | nvidia-persistenced | boot 后 NUMA probing（0030:0d/13 新 NIM 32G 枚举）| **纯驱动/硬件枚举崩溃，无任何我方进程** |
| 12:24 | 30s | nvidia-persistenced | 同上 | **同上** |
| 14:18 | 324s | nv_open_q | DS41 冒烟 GPU3 读 safetensors 91s 后 | 我方触发（外置板卡 CUDA 初始化路径） |

## 当前 boot（14:25，6卡生产 0,1,2,5,6,7）仍在同路径发作

14:40:07 dmesg WARNING（非致命）：
`unexpected DMA address compression (0x800201517750000, 0x800081517750000)`
`at nvidia/nv-dma.c:405 nv_dma_nvlink_addr_compress [nvidia]`
调用链：uvm_api_register_gpu -> rm_gpu_ops_init_fault_info -> nv_dma_map_alloc -> nvlink_addr_compress 拒绝。
触发进程：CMakeDetermineC（其它会话在编译，同样只是碰了卡）。

## 解读

- 驱动假定 NVLink 直连地址压缩，对新外置扩展板（0030 岛，GPU3/4 NIM 32G，与内岛无 C2C）的 DMA 地址判定不一致；轻则 WARNING，重则 Oops 直接 panic。12:18/12:24 两次 boot 期 persistenced 自发崩溃证明**无负载也会引爆**，冒烟/编译只是提高触发频率的把手，不是根因。
- 11:56 那次发生在 22h 生产末期，与 DIMM 故障时间窗重叠（用户已处理硬件），不能全归拓扑，保留观察。

## 纪律建议（在硬件线解决前）

1. GPU3/4（0030 岛）暂不跑我方 CUDA 负载（DS41 冒烟、dev 车道暂停）。
2. monitoring 面板 perf_panel.py 的 NVML/nvidia-smi 探测会打开 /dev/nvidia3/4（fd 级 F 权限，当前存活）——若后续 panic 再伴随面板活动，考虑 NVML_VISIBLE_DEVICES 白名单重启面板。
3. 生产 6 卡形态（0,1,2,5,6,7）14:26 起连续稳定，30 轮 health 全 ok、11 请求 0 error；继续观察。

## 附：panic 摘取命令

dmesg 摘录见各 /data/crash/*/vmcore-dmesg.txt 的 "Oops" 段；
journalctl -b <boot> -k 可回看每次 boot 的 NVRM/EEH 序列。

## 补充证据（14:45 复核）

- 11:56 崩前 6 s（11:55:10）内核已报 `NVRM: can't translate address in nv_get_kern_phys_address()` / `nv_alloc_system_pages: failed to look up physical address`——生产 22h 单跑也是驱动 DMA 路径先坏，非我方代码。
- boot 0 复核：`fuser /dev/nvidia3 /dev/nvidia4` 显示生产 bin-1220（5785）与 monitoring 面板 perf_panel.py（6771）均持有两卡 fd（NVML 全卡枚举所致，F 权限）。14:40 的同路径 WARNING 由无关编译进程触发——只要外置卡在枚举中，所有 GPU 进程都在暴露面上。
- 外部服务风险：`llama-emma.service`（tts-avatar fallback，keeper timer 每分钟按需拉起）写死 `CUDA_VISIBLE_DEVICES=3`，新枚举下 3 号=外置 NIM 32G。一旦 fallback 被 touch，llama.cpp 将在外置卡做完整 CUDA init。建议硬件线解决前把该 unit 的可见卡改为内岛空闲卡或停用 timer。

## 修正（15:05，kallsyms + 双签名比对后）

五次 panic 实为**两类不同签名**，上文归因以本节为准：

### A 类（3 次）：页分配器读损坏内存 —— 与故障 DIMM 时间窗吻合
- 11:56（生产 22h 单跑，tokio）、12:10（legion）、14:18（nv_open_q，DS41 冒烟线程）
- 三次故障指令**完全相同**：`Faulting instruction address: 0xc0000000004d9944`
  = `free_pages+0x44`（/proc/kallsyms：`free_pages @ c0000000004d9900`）
- 数据地址同值：`0xc00c000000000034`（vmemmap 区 struct page 指针被损坏成垃圾）
- 语义：内核释放页时发现 page 元数据结构坏掉——**典型的内存位翻转/坏 DIMM 后果**，
  与用户当日确认的 DIMM 故障（及 min_free_kbytes 调整、多次意外重启）同一时间窗。
- 11:56 崩前 6s `NVRM: can't translate address in nv_get_kern_phys_address()`
  是同一损坏的早期显形。
- **推论修正**：DS41 冒烟不是 A 类根因，只是被随机砸中的进程；12:10 那次此前归因
  "306 GiB 锁页超额"也应按 A 类重新理解（超额是压力放大器而非内核 bug 触发器）。

### B 类（2 次）：nvidia 驱动 boot 期信号量死锁
- 12:18 / 12:24，boot 后 31/30 s，Comm=nvidia-persistenced
- 栈：`os_acquire_semaphore [nvidia] -> down -> schedule_timeout`，故障点
  `__switch_to+0x2e0`（内核态切换时读坏 task 结构）——同样指向内存损坏，
  但也可能是驱动 550.54.15 在新枚举下的初始化死锁+watchdog 路径。
- 两次连续 boot 自发复现，无任何应用负载。

### 综合判断（供硬件线）
A/B 两类的数据地址都呈"结构体内固定偏移读到垃圾"模式，**优先假设 = 故障 DIMM
仍在位或已复发**（用户报告 DIMM 异常当天）。建议：先 memtester 全量跑一轮，再谈
驱动/拓扑问题。外置板 nv_dma WARNING（14:40 见过一次）是独立的低优先级观察项。

### 我方纪律（不变）
- GPU3/4 使用申请照旧（外置板 + 硬件不稳期）。
- DS41 冒烟重派前，等硬件线确认 DIMM 更换/memtester 通过；否则冒烟再崩也无法
  区分是我们的问题还是内存。

## 拓扑修正（15:35，用户指出后实测）

"3/4 无 C2C、跨岛必崩"的说法**只对了一半**，实测 NVLink 状态：

- `nvidia-smi topo -m`：GPU3<->GPU4 = **NV2**（同扩展板内两卡 NVLink 互联）；
  GPU0/1/2 内岛三角 NV2；GPU5/6/7 扩展岛三角 NV2；**跨岛一律 SYS**。
- `nvidia-smi nvlink -s`：GPU3 link4/5 active（25.78 GB/s×2）、GPU4 link0/1 active
  ——**板内双向都有活链**；GPU4 的 link2/3 inactive 只是桥位空接，正常。
- NVML `p2p_can_access(3,4)=OK`（只读探测，未建 CUDA 上下文）。
- 14:40 的 `nv_dma_nvlink_addr_compress` WARNING 恰恰证明驱动把 3/4 当 NVLink
  直连对处理——该路径在板内对上仍有异常显形，需实测裁决，不代表 P2P 不可用。

### 修正后的纪律
1. **2 卡 dev = GPU3+GPU4 用 `--tp 2` 合法**（NV2 P2P 在位），且 32G×2 是
   qfn 生产档（4×16G=64G）的同容量替代——dev 车道按此规划。
2. 禁止的是**跨岛 P2P**（3/4 与 0/1/2、与 5/6/7 之间 SYS 路径 + 历史 panic），
   即任何 `--tp` 组不得混内岛卡与外置卡。
3. 首次 3+4 双卡 P2P 冒烟仍按 panic 纪律申请：A 类（DIMM）定罪未完成前，崩了
   难分责任；建议硬件线 memtester 出结果后放行，或用户明确点名放行。
