# 事故记录：ab-watch 遗留监视器把生产打下线（2026-12-26 06:11-06:29 CST）

## 时间线（CST）

- 00:16 夜间授权窗内启动 `ab-watch.sh`（C1 OFF 配对无人值守件），进入等空闲循环。
- 06:05 重新拉起（前一轮 wait_idle 超时退出未察觉）。
- 06:11 生产连续 6 次空闲（0 running / 0 waiting，夜间尾），满足切换条件。
- 06:11:49 `boot OFF` 调用命中脚本 bug：函数签名要求 `(BIN, tag)` 两参，
  调用只传了 `OFF` 作 BIN、tag 为空——`env -i "${ENVS[@]}" "OFF" ...` 把
  "OFF" 当可执行文件，`env: 'OFF': No such file or directory`。
  此时旧 shadowprod 进程已被 kill：**生产 8090 下线**。
- 06:21 循环按 BOOT-FAIL 退出，无自愈。
- 06:27 从会话侧发现（stats 拒连 + 日志空），用保留的 `/tmp/oldenv.ab`
  + 原 argv（a3b892b3 + --paged-piece-shadow，CVD=0,1,2,5,6,7 已核对）
  重新拉起 ON 臂：`/data/work/legion/prod-restore-on.sh`，pid 3132559。
- 06:28:53 listening，warmup 全过；06:29 起对外恢复。中断约 17 分钟。

## 处置

- `ab-watch.sh` 改名 `ab-watch.sh.bug-disabled` 停用。C1 的 OFF 配对已有
  终局裁决（6606d942：log-based pairing 完成，flag 定 ON），该 A/B 臂本就
  无剩余价值，不再修复重跑。
- 教训入纪律：
  1. 夜间授权窗遗留的无人值守切换件，**授权窗结束必须检查并解除**；
  2. 任何打生产的脚本在 dev 车道先空跑一遍参数解析（本次 bug 一次即现形）;
  3. kill 与 boot 之间要有原子性保护（先起新再杀旧，或 kill 后 boot 失败立即回滚拉起）。

## 恢复后基线

新 boot（legion-6-20261226-062733.log，同二进制同 argv）expert refit
slots=23226、6×~14.4 GB 占位，与 00:02 boot 一致。
