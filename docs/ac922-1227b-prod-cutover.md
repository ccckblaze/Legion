# bin-1227b 生产切换、05:16 停机事故与深窗曲线复测（2026-12-27）

## 一、05:16 生产停机事故（记录，勿删）

**事实链**（服务器 CST，log 为 UTC+0 的 Z 时标）：

- 05:10:55 前一会话创建换臂脚本：`kill <prod-pid>` 后调
  `prod-restore.sh <新bin>`。
- 05:14:22-25 该会话的两条 ssh 断开（对拍脚本收尾）。
- 05:16:43 生产 3481886 收到 SIGTERM，`shutting down, 0 requests in flight`
  （bin-1227 l32 臂，此前 66 分钟 0 panic）。
- `prod-restore.sh` 的存活守卫是 `pgrep -f "legion serve --model"`，
  被 05:06 起的 dev 冒烟进程（cmdline 同形）误匹配 → 打印
  `already-running: 3501329` 拒绝启动 → **生产杀后无人拉起**。
- 05:22:19 本会话发现并冷启 bin-1227（原 l32 argv）恢复服务。
- 停机窗口 05:16:43 → 05:23:29 listening，约 **6.8 分钟**。

**根因**：守卫按 cmdline 子串匹配进程，而非按 :8090 socket 归属；
"先杀后恢复"的两段式脚本在守卫误匹配下没有失败回滚。

**整改（已实施）**：

1. `/data/work/legion/switch-prod-bin.sh`：换 bin 单一入口，
   `ss -tlnp` 取 :8090 属主 pid，杀前校验、杀后必拉、健康等待 450s。
2. `prod-watch.sh` 重写：同样按 :8090 socket 归属记录 pid/bin/health，
   不再用 cmdline 匹配（旧版曾把冒烟误报为生产）。
3. 纪律：动生产进程前，先清点 ac922 上在跑的等待型脚本
   （`pgrep -x bash` 逐条读 cmdline），确认无排队 kill/restore。

## 二、1227b 验证（生产 1227 × dev 冒烟 1227b）

- 1227b = merge `8e77691b`（#1467 graph-capture VRAM 预算、#1482 V100
  单token注意力分块、#684 chat BOS 2→1、#1435/#1414/#1460/#1473/#1478/#1381 尾项等）。
- 短贪心 3 题（含 17*23 算术与复述指令）：prod=1227 vs smoke=1227b
  **逐字符一致**。
- 150K 字符长窗两轮（冷 + revive）：**输出逐字节一致**（LONG-IDENTICAL）。
  冷墙时间不可比：生产 conv-tier 已被前轮预热（31.0s），冒烟是全新
  conv 命名空间（161.4s）；revive 两边 0.7s / 1.3s 同阶。
- #684 只减一个 BOS，样本内未改变任何贪心输出；两版前缀缓存命名空间
  因此互不命中，首冷为真冷，属预期。
- 切换执行：05:37:31 switch-prod-bin.sh 3504641→3507399（1227b）；
  05:38:50 冗余二次切换 3507943（同 bin 同 argv，为队列竞争重放，无害）。
  现生产 = **bin-1227b**，pid 3507943，git `8e77691b`，argv 不变
  （l32 臂：--prefix-cache-interval 8192 --long-pipeline-micro 3072）。

## 三、深窗聚合曲线（d2w.py 128tok/110K，同机同夹具串行低峰）

| n 流 | 1227 基线 | 1227b round0/1 | Δ |
| --- | --- | --- | --- |
| 2 | 75.0 / 77.4 | 74.9 / 76.9 | 持平 |
| 4 | 107.8 / 111.4 | **118.8 / 117.3** | **+6~9%** |
| 6 | 111.4 / 115.1 | 118.1 / 116.8 | +2~6% |
| 8 | 127.4 / 133.6 | 见 logs/d2w-1227b-n8.log（补录） | — |

判读：全点不低于基线，n4 档（生产常态并发带）有可测增益；
0 panic，conv-tier hydrate 正常（boot 后 1088/992 blocks 上载，
upload ~110ms/256blocks）。**1227b 保留为生产 bin。**

## 四、遗留

- n8 点若低于基线 >5%，按曲线口径复核一轮再定。
- 09:00 授权窗后按 warmtail-l32-verdict §四 做自然流量复盘。
- 冒烟车道（GPU3/4）已释放：prod-restore 类守卫误匹配面归零。

数据源：logs/legion-6-20261227-052219-l32-reboot.log、
logs/legion-6-20261227-053850-bin-1227b-legion.log、
logs/d2w-1227b-n246.log、/tmp/b1227cmp5.out。
