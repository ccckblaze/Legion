# 官方 dashboard 二进制 v2（bin-official-dash2，2026-12-22 16:56）

## 内容
- 基线：3bdf65c3（= 生产 bin-official a13874bf，tree 8d529773 + waiting_oldest_ms 编译修复）。
- cherry-pick 上游 ccckblaze/Legion pr-dash-panel 两提交（纯前端，web/ 与 PR head 逐字节一致，src/ 零差异）：
  - 75842339（上游 6183a069）：完成列表每页 10 行 + 分页器移到 Finished 标题行。
  - ffa60af3（上游 ece76898）：去关闭按钮、clean resume、admin key 进设置页、Reset 改完整重启。
- release 构建经 rust_embed 将 web/ 内嵌（webui.rs；debug 才读盘）。验证：新二进制含探针
  `dv-rfin-nav`(2) / `RECENT_PAGE`(4) / `s-admin-key`(2) / `Newer finished requests`(1)；旧 bin-official 全为 0。
- 前端测试：node --test tests/web_dashboard.test.mjs（PR head 同内容树）27/27 绿，含两条新提交对应断言。

## 产物
- /data/work/legion/bin-official-dash2  sha256 32ba0c15c26f43776febeb910f2a8622058c1ed482137fd8966d81d7c79dddd1
- 构建日志 /data/work/legion/build-official-dash2.log（22m13s，仅 2 dead_code warning）。

## 状态
- 未上生产：生产仍是 bin-official(3bdf65c3) pid 845770 :8090，健康（切换授权为单次，已用掉）。
- dev 冒烟待卡：GPU3/4 外置板被另一线程 :8093 车道占用；内岛 6 卡生产占用。
- 上线方式 = lane.env LEGION_BIN 指到 bin-official-dash2 并 restart，回滚 = 改回 bin-official。
