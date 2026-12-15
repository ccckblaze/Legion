# /data/Projects/LLM 迁移计划（完工后执行，2026-12-16 记账）

范围 = ac922 上本项目全部代码与部署树：

- `/data/work/legion`：部署树（bin-lightadmit、bin-tqlt、bin-tqco、bin-tq、lane.env、
  legion-lane.sh、eval/、f5/、logs/、docs 副本）。迁移后保持绝对路径引用不变的方式 =
  整树 `mv` 后建软链 `/data/work/legion -> /data/Projects/LLM/legion`（脚本内 D=/data/work/legion 硬编码点多，软链代价最低）。
- `/data/work/legion-src`、`/data/work/legion-src-light`、worktree
  `/data/work/legion-wt-lighttq`（注意 light-tq 的 ggml submodule .gitdir 手写修复，移动后需重验）。
- `/data/cache/conv-tier-s88six`（515G 数据，不属"代码"，留在 nvme VG）。

触发条件：tier-TQ 质量门 + 性能配对 + 灰度定档全部销账，且用户确认无在测臂。
先决检查：无进程持有旧路径（/proc/*/fd 扫描）、cron/哨兵脚本内路径同步更新、
`systemd`/手工重启文档（§64.2 grey rollout）改路径口径。
