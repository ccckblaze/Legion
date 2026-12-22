# pr-dash-panel 跟进（2026-12-22）

## 上游状态
- 分支 `ccckblaze/Legion@pr-dash-panel`，跟进时顶部两提交：
  - `6183a069` dashboard: 完成列表每页 10 行，分页器移到 Finished 标题行（web/js/dashboard.js、style.css、tests/web_dashboard.test.mjs，纯前端）。
  - `ece76898` dashboard: 去掉关闭按钮、clean resume、admin key 进设置页、Reset 改完整重启（web/ 5 文件，纯前端）。
- 官方树 `official-dash-build-1222` cherry-pick 为 `75842339`/`ffa60af3`，`git diff HEAD FETCH_HEAD -- src/` 为空：两条改动全部落在 web/ 前端，Rust 侧零接触；web/ 与 PR head 逐字节一致。

## 面板分发机制（决定是否需要重编）
- `src/server/routes/webui.rs`：rust_embed `#[folder="web/"]`，release 构建内嵌 web/，debug 构建读磁盘。
- 结论：**生产用 release 二进制，前端更新必须重编**。已验证探针：新二进制含 `dv-rfin-nav`/`RECENT_PAGE`/`s-admin-key`/`Newer finished requests`，旧 `bin-official`（sha a13874bf）全为 0。

## 验证
- 前端测试套件 `tests/web_dashboard.test.mjs`：27/27 绿（PR head 与 cherry-pick 后同内容）。
- 重编产物：`/data/work/legion/bin-official-dash2`，sha `32ba0c15c26f43776febeb910f2a8622058c1ed482137fd8966d81d7c79dddd1`，commit `ffa60af3`(+docs `8fb24133`)，release 22m13s，无 error（2 个 dead_code warning 与旧版一致）。
- dev 冒烟：GPU3/4 被 8093 验证车道（pid 827666，另一线程资产）占用，待空闲后在 :8096 车道跑 health/chat//assets/dashboard.js 探针 + 一请求端到端。

## 生产切换
- 当前生产 = 旧 `bin-official`（3bdf65c3+docs 树，pid 845770，:8090），稳定（done=38、avg_wall 3.8s、0 error、hit_rate 0.999、conv tier restore 正常）。
- 切到 `bin-official-dash2` 仅换面板前端（两提交），Rust 行为逐字节等价（src 零 diff）——风险面 = 内嵌资源替换。需用户授权后执行：cp bin-official-dash2 → bin-official + `legion-lane.sh 6 restart`。

## 面板功能变化摘要（用户可见）
- Finished 列表分页（每页 10 行）+ 标题行分页器；
- 无关闭按钮、resume 干净重连；admin key 移入设置页（对应此前"admin key 怎么填"：设置页填入，与 API key 同值）；Reset 按钮改为完整重启。
