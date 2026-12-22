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

## Bump 18:4x（上游冷层采纳）
- merge origin/main a0a158a3 -> 22550580：含 conv-tier 分段LRU(31e51193)+级联防护(5395417d)+
   stranded sweep 先于容量选择、spec depth 邻居回退(37008d9e)、Muse Glimmer NVFP4 直载(a0a158a3)。
- SLRU 正是我方诊断的"冷风暴把驻留工作集先淘汰"的放大效应解药（作者自述同因），
  我方"SLRU 迁移暂缓"票由上游吸收，官方树直接受益。
- bin-official-dash2 重编（13m12s 增量，sha a79bc267...）：SLRU trim 日志串/前端内嵌/muse 探针全命中，
  旧生产 bin 无 SLRU 串；manifest hits 字段 serde(default)，512G 盘上旧清单直接兼容。
- CLI 面与在役 bin-official 零差异 => lane.env 不需改；切生产仅需换 BIN + restart（待授权）。

## bump-1222b（18:2x）：上游冷层 SLRU + Muse Glimmer 并入官方树
- merge origin/main a0a158a3 → 22550580：5395417d/31e51193/343d40ba（conv-tier 分段 LRU：
  foreign→probationary→protected(75% 上限)、sidecar 分区闸、级联扫除 stranded 链、
  hits serde(default) 不 bump manifest）、37008d9e（spec 深度探测邻域回退）、a0a158a3（Muse NVFP4 直载）。
- 重编 13m12s，bin-official-dash2 = 22550580（sha a79bc267...）。探针：面板前端标记全在
  （dv-rfin-nav 2 / RECENT_PAGE 4 / s-admin-key 2）；SLRU trim 日志行 states_first/protect_over/
  held_gib 全命中，在役 bin-official 同探针为 0；muse 字串 90 处；serve --help 与在役版零旗标差异。
- 生产观察留档：17:29-17:31 官方形态(3bdf65c3) 出现 8 行 ggml_gallocr cudaMalloc OOM
  （CUDA1-5 各 ~435/260 MiB，深窗 220K 批量时段），引擎重试后自愈：0 request failed、0 panic，
  hit_rate 随即回 0.986，后续 done 正常。判瞬态显存紧，非缺陷；若复发或伴随失败需重估官方形态
  的 kv/graph 预算（我们二开的 decode-wall/reserve 调优已按档案回退）。

## dev 冒烟（20:0x，GPU3/4 lane2，bin-official-dash2 = 22550580）— 绿
- 前端：/assets/js/dashboard.js 命中 dv-rfin-nav/RECENT_PAGE、settings.js 命中 s-admin-key、index.html 正常。
- NVFP4：lane.env-official 模板补 --nvfp4-cache --nvfp4-stage 后 expert cache layers=49 slots=9945
  gib=25.95（2 卡外置板形态，与 6 卡生产 layers=49 slots=23223 同层数，槽数随 VRAM 预算缩放，合理）；
  首次不带旗标的 boot 复现了 layers=1 slots=512 塌缩（即 12-22 生产切换时的已知坑，已在模板修复）。
- chat 冒烟：MTP 路径 41 token 正常返回，0 panic/error。车道已停、卡已释放。
- 生产在役仍是 bin-official 3bdf65c3；换 bin-official-dash2（获 SLRU 冷层+面板更新）需另行授权切换。
