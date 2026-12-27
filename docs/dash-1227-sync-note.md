# Dashboard 修复同步到生产（待批准，勿自动执行）

本地分支 `dash-ui-1225`（fork ccckblaze/Legion）新增提交 `dd408226`：
"dashboard: spread a step over the seconds it ran, so slow steps draw a plateau"

修复内容（纯前端，无 Rust 改动）：
1. PP/TG 折线尖峰+空洞 → 慢步按自身 phase 秒数向后平摊，绘图成真实速率平台；已出点原位修订。
2. 图例去掉 "· left / · right"。
3. GPU 卡片区 LINKS 段默认展开（NVLink/PCIe 带宽曲线不再被折叠藏起）。

## 生产（192.168.168.171）同步步骤

前置：确认 `/data/Projects/LLM/src/legion-src-dashpolish` 在 `dash-web-polish` HEAD `090e1fb8` 且工作区干净。

```
cd /data/Projects/LLM/src/legion-src-dashpolish
git fetch fork dash-ui-1225          # fork = ssh://git@github.com/ccckblaze/Legion.git
git cherry-pick dd408226             # 只动 web/js + tests，无冲突预期
bash /data/work/legion/build-1227b.sh   # 重编译（web 资产内嵌，必须 rebuild）
```

换流：新二进制以 1227b 同参数启动在备用端口，冒烟（/health、一条短请求、打开 dashboard 目测 PP/TG 平台与 LINKS 展开）通过后按既有流程切 8090。

注意：cherry-pick 基线 `f54ea5f5` 若已在 dashpolish 谱系中（生产 1227b 即含 f54ea5f5），三文件改动可干净落位；若提示 web/js/dashdata.js 冲突，以 fork 版为准（本分支是该文件唯一编辑线）。

验证数据面：`node --test tests/web_dashboard.test.mjs`（47 项）；全量 web 测试 150 项已绿。

## 生产同步结果（12-27 夜间，实际落地为 bin-1227i）

- 1227h（49f985bf 基 + cherry-pick dd408226 + 重建 wall-bar 拆分 6c858e67）曾短暂上产（20:25，pid 3943955，HEALTH-OK 75s）。argv 冒烟通过、面板资产内嵌字段齐全，但随后发现：**上游 c53984a5 原始提交本身就没把 `hydrate_ms`/`preempt_ms` 加进 request-done 的 tracing 宏**——计时器累加、结构体字段、前端解析、测试全在，唯独发射行缺失。前端对缺字段是安全降级（三段墙条），所以不炸，但 revive/preempt 分段永远为空。
- 修复 `dd0eb96`（+2 行：`hydrate_ms = seq.hydrate_ms, preempt_ms = seq.preempt_ms`）→ **bin-1227i**，生产 argv 冒烟通过（clap 全收，仅因隔离无 GPU 退出 rc=1）→ 切产。
- 现产：**bin-1227i @ dd0eb96c**，log `legion-6-20261227-210839-legion.log`，短请求 0.48 s，request-done 行确认带 `hydrate_ms=/preempt_ms=`。
- 教训（切产纪律补条）：面板/日志字段类改动，验收不能只看二进制 embed 计数与前端解析——必须 grep `log_done` 的 tracing 宏确认字段真的在发射，或跑一条真实请求看日志行。
- 附注：本次夜间有一次多余的自重启切产（1227i→1227i，oldpid 检测在日志里可见），原因是轮询会话取消后状态误读重复执行了 switch。代价约 75 s 冷启动。改进：切产前先 `ss -tlnp | grep :8090` + `tr '\0' '\n' < /proc/PID/cmdline | head -1` 对比目标 bin，已一致则跳过。
- watcher 已修：`prod-tally` 与 `bytecurve-watch` v2 不再钉死单一日志路径，动态解析 :8090 owner 进程的 fd/1 目标；bytecurve 每小时采样 decode GB/token（判"字节膨胀是回归还是暖机暂态"的 4h+ 样本线）。
