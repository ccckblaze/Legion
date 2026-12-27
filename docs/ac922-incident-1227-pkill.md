# 生产事故复盘：alone32k boot 被 pkill -f 误杀（2026-12-27 19:18 CST）

## 现象
- 生产 pid 3891693（bin-1227e + --long-alone-tokens 32768，18:23 起）在 19:18:27 最后一条
  正常 request-done 后消失；日志无 panic/无收尾行；无 dmesg OOM；主机未重启。

## 根因（确定）
- 我为清理失败的冒烟车道执行了
  `pkill -f "bin-1227e/legion serve"`。
- 该模式同时匹配生产进程（cmdline 前缀完全一致）→ 生产被 SIGKILL。
- 它还匹配了承载命令的 ssh 远端 bash 自身 → ssh 退出码 255，`echo clean` 未回显，
  我当时误判为"整条命令未执行"，实为 python 段已执行、pkill 已生效。
- 这正是纪律清单里已记录过的 `pkill -f` 自匹配陷阱，再犯一次，且这次把生产杀了。

## 影响
- 8090 中断约 8 分钟（19:18-19:26），19:26 用 switch-prod-bin.sh + /tmp/argv-prod.nul
  原参数恢复（新 pid 3915525），health 75 s，无数据损失（conv-tier 完好，
  revive_aborts/upload_fails 均为 0 判据继续成立）。

## 纠正措施（自本次起生效）
1. 禁止任何按 cmdline 模式杀进程的写法出现在与生产共存的会话里。
2. 车道/清理操作一律用显式 pid（启动时写 pidfile），或
   `ss -tlnp sport = :<lane-port>` 解析 pid 后 kill。
3. ssh 复合命令失败（255）时不得假设"未执行"，必须逐项核对副作用再重试。

## 顺带裁决（同窗口完成）
- alone32k tally 验收通过（详见 ac922-admit-shaping-design.md 生产验证节）：
  boot 后段 warm queue p50=15 ms；冷窗 102K/154K 交错无独占；tg p50 25。
- decode GB/token 1.5h 样本 p50=13.6（早晨 B boot 22.4 的 61%%），支持暖机暂态假说；
  4h+ 复测由 bytecurve-watch.py 继续。
