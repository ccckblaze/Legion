# GPU3（外置板 32GB V100）驱动死锁导致整机重启 —— 根因记录（2026-12-17）

## 现象
2026-12-17 晚四次非计划重启（19:59 / 20:05 / 20:21 / 20:36 boot，末次 21:22 恢复）。
每次掉电前 1-3 分钟，内核出现同一 WARNING，随后主机挂死，由 BMC watchdog 执行
PowerControl 断电重启（BMC 日志 `SOFTWARE_PGOOD to 0` 确认；`kernel.panic_on_warn=0`，
即挂死来自驱动内部死锁而非内核 panic）。

## 崩溃栈（三次一致）
```
WARNING: CPU: xx PID: <legion> at
 /var/lib/dkms/nvidia/550.54.15/build/nvidia/nv-dma.c:405
 nv_dma_nvlink_addr_compress.isra.2+0xac/0x170 [nvidia]
 -> nv_dma_map_alloc -> _nv040002rm -> ... -> rm_ioctl -> nvidia_ioctl
Comm: tokio-rt-worker / legion 进程
```

## 触发条件（全部三次都在 DSV4.1 冒烟期间）
- GPU3 = Tesla V100-SXM2-32GB，位于外置 4-GPU 扩展板（当前只插这一张），
  与两岛 6 卡之间**没有 NVLink**（设计如此，非故障）：`nvidia-smi nvlink -s`
  显示 GPU3 六条链路全部 inActive。
- 冒烟启动即做 400 GiB 级别 safetensors 冷加载：海量 host 锁页
  （cudaHostRegister）+ 对 GPU3 的 DMA 映射。
- 550.54.15 驱动的 nvlink 地址压缩路径对"无活动 nvlink 链路"的 GPU3 仍被进入，
  触发 nv-dma.c:405 断言并死锁。

## 判定
- 与 bump1217b、生产 6 卡、内存计划、并发压力无关：生产 boot（无 GPU3 负载）
  `journalctl -k | grep nv_dma_nvlink` 计数为 0。
- 生产 6 卡 NVLink 全部 25 GB/s 正常，重启后一次拉起即 health 200。

## 规避（生效中）
- **不要在 GPU3 上跑任何触碰 host 锁页 DMA 的重载**（大模型冷加载、
  expert host-tier 等）。DSV4.1 冒烟搁置。
- 待验证的解法方向（任一成立即可恢复 GPU3 dev 用途）：
  1. Legion/ggml 侧为无 NVLink 的设备跳过 pinned 注册或走
     `cudaHostAllocDefault` 非锁页路径（dev lane env 开关）。
  2. 驱动参数试验（ppc64le 550 线内可选项有限；POWER9 ppc64le 驱动止于 550.x，
     升级不可行）。
  3. 冒烟模型改用 RAM 预算更小的加载形态先试水（风险仍在，不推荐先试）。

## 遗留问题
- 21:13 崩溃时 dsv 冒烟已跑到 safetensors 加载早期；重启后 GPU3 仅剩
  avatar demo（7.3 GiB），无残留。
