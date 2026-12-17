# GPU3（外置板 32GB V100）整机死锁重启 —— 根因记录（2026-12-17，修正版）

## 现象
2026-12-17 晚四次非计划掉电重启（boot 19:59 / 20:05 / 20:21 / 21:22 侧），每次掉电前
1-3 分钟内核出现同一 WARNING（nv-dma.c:405），随后主机挂死，BMC watchdog
（`SOFTWARE_PGOOD to 0`）执行断电。`kernel.panic_on_warn=0`。

## 修正后的结论（pstore + 驱动源码取证）
WARN 本身**不是死因**。完整链条：

1. **WARN 是无害误报**：550.54.15 的 `nv_dma_nvlink_addr_compress`（nv-dma.c:405）对
   `dma_dev->nvlink==false` 的设备做 PCIe/NVLink DMA 等价性检查。
   `nv_compress_nvlink_addr`（nv-linux.h:1874）把 bits[45:46]→[43:44]、[49:50]→[45:46]，
   对 **node8 RAM（物理基址 0x200000000000，bit49 置位）的任意地址都会改变** → GPU3
   映射任何 node8 内存必触发误报 WARN。已验证告警地址对
   `(0x8002014a5920000, 0x8000814a5920000)` 即 bit49→bit45 移位。
   SXM 岛卡（0-2、4-6）`nvlink=true` → 压缩路径早退、不检查 → 生产永不触发。
   旁证：12-16 python 冒烟触发同样 WARN 后存活 10-34 小时。
2. **node0 规避 WAR 对 GPU3 无效**：nv.c:3717 只在 `nvl->npu` 非空时把驱动分配钉到
   node0；GPU3 在无 NPU 桥的扩展域（00000030:12），`npu=NULL` → 驱动分配跟随进程
   membind 策略（`--numa auto` 把进程钉到 CPUs 88-175 / node8）。
3. **真正的死因**：pstore（`/sys/fs/pstore/dmesg-nvram-1`）显示 WARN 后 19 s、同 PID
   （DSV smoke）**Oops: `free_pages+0x44` ← `nv_alloc_system_pages+0x340`**，被释放的
   vaddr 是垃圾值（0xc00c000000000034）。对应 nv-vm.c 的失败回滚路径：node8 空闲不足 →
   `NV_ALLOC_PAGES_NODE` 失败 / 页查找失败 → `goto failed` 释放
   `page_table[0]->virt_addr` 时该字段**未初始化或与已 free 的子页重复** →
   buddy 分配器元数据破坏 → Oops → 内核挂死 → watchdog 断电。
4. **触发条件**：DeepSeek-V4.1 NVFP4（429 GB checkpoint）的 host 驻留 + 钉住量在
   membind=node8（总 261 GB、boot 时空闲 ~180-235 GB）下顶到分配失败。三次崩溃
   （PID 6937/6239/13866）全在 smoke 启动秒级后 = 预留即失败即死。

## 判定
- 与 bump 版本、生产 6 卡、内存计划、并发压力无关：生产 boot（无 GPU3 负载）
  `journalctl -k | grep -c nv_dma_nvlink` = 0。
- 非 nvlink 链路死锁：GPU3 与两岛无 NVLink 是设计（外置板），WARN 只是地址压缩误报。
- 生产 6 卡一次拉起即 health 200。

## 调用侧修复（用户裁定：保 P2P、不升驱动）
让 GPU3 lane 的 **host 钉住总量始终远小于 node8 空闲**，杜绝驱动分配失败：

1. DSV 冒烟改用 `--experts host --no-expert-arena`：专家留在 checkpoint 的 mmap 页缓存，
   GPU 经 PCIe DMA 就地读，**零 pinned arena**（429 GB 的钉住需求整体消失；POWER9 上
   页缓存可回收，不构成 OOM 源）。
2. `--ctx-size`/`--max-seqs` 维持小档（65536/4），KV host tier 仅几 GB；起前检查
   `numactl -H` node8 free ≥ 120 GB 才启动。
3. 运行期 `journalctl -k` 出现 nv-dma WARN 属预期（无害），**不**作为 kill 条件；
   仅当出现 `NVRM: VM: nv_alloc_system_pages: failed to allocate memory`
   （NV_DBG_MEMINFO，需开 nv-reg 调试级）或 node8 free < 20 GB 才中断。
4. 备选（挂账）：DKMS 微补丁让等价性检查 npu-aware（`npu==NULL` 跳过压缩检查）——
   驱动路线，本轮不做。

## 遗留
- 驱动回滚路径的未初始化/double-free 是 550.54.15 ppc64le 侧缺陷，POWER9 驱动线止于
  550.x，无法升级解决；调用侧避开分配失败即安全。
- 21:13 崩溃时 dsv 冒烟在 safetensors 加载早期；重启后 GPU3 仅 avatar demo（7.3 GiB）。

## 冒烟实测（22:4x，本修正版记录的补充）
-  形态在 GPU3 上直接失败：加载器要 391 GB 的普通 CPU
  buffer（），node8 总 261 GB、
  生产 lane 还占其中 ~80 GB，**任何形态都装不下**（干净的用户态失败，无驱动参与、机器无恙）。
- 结论：DSV4.1-Flash 在本机的 host 驻留量是硬的 391 GB，GPU3 单卡 lane **搁置**，
  直到有界 host tier（#37，，当前门限 x86_64+qwen4exp）或
  SSD 专家 tier（GLM/集成 GPU 门限）扩到 deepseek41+独显，或跨节点 split arena。
-  已加容量护栏：node8 free < 392 GiB + 20 GiB 直接拒绝启动。
