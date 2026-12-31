
## 2026-12-31 23:45 CST — cap16384 回归修复（单次授权）

- 动机：§十四 argv 回归——1231 peer 切换丢失 `--long-lent-step-cap 16384`，饿死量子回退 32.8K。
- 动作：SIGTERM 2233394（36 s 干净退出，无流量窗 23:37-23:38 两次采样 reqs=0）→
  bin-1231 + `/tmp/argv-prod-1231b.nul`（现役 argv 原位插入 cap，其余零差异）→
  pid 2261620 @ :8090，日志 `legion-6-20261231-234507-cap16384-r2.log`。
- 插曲：首启脚本未剥 argv 首位路径报 `unrecognized subcommand`（40 s 内失败，无副作用）；修正后正常。
- 冒烟：health ok（git 9d9e958d）；chat 24 tok 正常 reasoning，finish_reason=length 属夹具上限。
- 回退线：若暖税/TGagg 无改善或 capture refused >10 次 → 回 1231peer argv。
