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
