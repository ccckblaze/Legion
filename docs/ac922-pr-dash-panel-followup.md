# pr-dash-panel 跟进（2026-12-22 17:4x）

## 上游增量判定
基线 8d529773（+3bdf65c3 编译修复）之上，ccckblaze/pr-dash-panel 新增两提交，纯前端（web/ + tests/）：
- 6183a069 完成列表每页 10 行、分页器移到 Finished 标题行（dashboard.js/style.css/test.mjs）
- ece76898 去关闭按钮、clean resume、admin key 进设置、Reset 改完整重启（web/ 5 文件）
src/ 与 PR head 逐字节一致（diff 空）；即官方树已含 PR 全部后端状态。

## 落地与验证
- 两提交 cherry-pick 至 official-dash-build-1222（75842339/ffa60af3），干净无冲突。
- 前端测试套件 tests/web_dashboard.test.mjs 27/27 绿（于 PR 同内容树运行；官方树 web/ 与 PR head 相同，结论直接适用；AC922 无 node，构建机亦无）。
- Release 构建内嵌验证：webui.rs 用 rust_embed（folder=web/），release 内嵌、debug 读盘
  => 前端改动必须重编。bin-official-dash2（tgt-official-dash2，22m13s，仅 2 dead_code warning，
  sha 32ba0c15...）内嵌探针：dashboard.js `dv-rfin-nav`/`RECENT_PAGE`/"Newer finished requests"、
  settings.js `s-admin-key` 全命中；在役 bin-official（3bdf65c3, a13874bf...）同探针全 0。
- 后端路由核对：新前端仅调用 /v1/models、/v1/chat/completions、/v1/stats/stream、/v1/logs/stream，
  官方树 server 路由全具备；"Reset 完整重启"为纯客户端 dashdata.restart()，不触服务端。
- CLI 面零差异：bin-official-dash2 与在役 bin-official 的 `serve --help` 逐行 diff 仅二进制名一行；
  版本串 ffa60af3（含两 cherry-pick），ggml a05c9922 同。切换无需改任何启动参数。
- 上游顶点复核（17:5x）：gh/pr-dash-panel 此后无新提交，ece76898 仍是顶点。

## 状态
- 生产 = bin-official 3bdf65c3 官方形态，pid 845770，:8090，切换后 30 分钟观察绿
  （done=38 avg_wall 3.8s 0 error；hit_rate 0.999；conv tier restore on）。
- bin-official-dash2 待 dev GPU3/4 冒烟（看护 dev-smoke-dash2.sh 轮询空窗中；
  GPU3/4 被另线程 :8093 车道压制）。冒烟绿后，上生产需另行申请授权（单次授权纪律）。
- 回滚位：bin-official a13874bf 原样保留；lane.env.bak-officialswitch-1222-1607。
