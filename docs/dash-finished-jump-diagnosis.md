# Requests View 数据跳动 · 诊断（2026-12-28，只诊断不修复）

结论：**数据面健康，跳动来自 Requests View 中 Finished 表的排序语义 + 小环 + 全量重渲染**。
不是断流、不是旧 JS、不是服务端乱序。

## 排除项（实测背书）
- 生产 pid 215745 稳定；`/v1/stats/history` ring 781 快照 `time_ms` 严格单调、乱序 0。
- SSE 无断流：服务器 loopback 130 s→260 事件 max_gap 0.5 s；用户 Mac 直连 65 s→130 事件 max_gap 0.57 s。
- 资产无旧 JS：no-cache，服务端 MD5 与本地树逐位一致（dashdata.js `6a9efc7a8c86`、dashboard.js `327eaca915f1`、adminstream.js `7cbb1880ba83`）。
- 离线重放生产 ring：599 行，同秒行值摆动 = 0。
- 服务端回放严格有序：`/v1/logs/stream` 走 `logs::ring().since(seq, rank)`（`src/server/routes/stats.rs:103`）。
- dash-ui-1225 已全量并入（merge `35d10c3a`，`HEAD..f54ea5f5` = 0），非漏合。

## 根因（按贡献排序）
1. **Finished 表按"完成时刻"排序，不是 id/到达顺序**（用户所见"id 一直变、split 跳到不同条目、不是新进的历史顺序"）。
   `web/js/dashboard.js:974` `const all = dash.finished().reverse();`，而 `dash.finished()` 是
   `request done` 行的日志到达序（`web/js/dashdata.js:542` `recent` 注释：oldest first）。
   并发下完成顺序 ≠ id 顺序：长冷 prefill 晚完成，小 id 晚出现。
   实测生产 75 s 窗口 57 条 done，到达 id 序列（截断）：
   `238 214 239 240 242 241 244 243 245 234 246 249 250 251 248 252 255 254 … 265 247 266 269 267 253 … 283 271 284 285 279 286 …`
   逆序位置：214@2、234@10、247@29、253@33、271@46、279@50。reverse() 后表头=最新完成 → 视觉 id 非单调。
2. **小环 + 高完成率 + 500 ms 全量重渲染**：完成率 57/75 s ≈ 0.76 条/s；`RECENT_KEEP = 24`
   （`web/js/dashdata.js:41`）、`RECENT_PAGE = 10`（`web/js/dashboard.js:879`）→ 可视 10 行每 ~1.3 s
   整体下移一行，约 32 s 整表换血。`finishedPage` 在非首页时还会因 pages 变化被 clamp 二次位移
   （`web/js/dashboard.js:975`）。
3. **行无 key、卡片整体替换 → 500 ms DOM 全重建**：`recentRows()`（`web/js/dashboard.js:894`）不产生
   key，`setCard()` 是 `replaceWith`（`web/js/dashboard.js:296`），当前无 keyed 复用器。表现为闪烁、
   悬停/tooltip 丢失，放大"跳"的观感。

## 修复方向（交另一线程）
- Finished 表按 id 降序、`time_ms` 兜底（无 id 的旧引擎行落底）→ 行邻居稳定，符合"新进历史顺序"直觉。
- 悬停冻结：在常驻的 `view`（`web/js/dashboard.js:49` `document.querySelector("#dashboard")`，卡片才是
  replaceWith 重建的）上做事件委托，命中 `.dv-done` 期间冻结该页数据快照，离开释放。
- `RECENT_KEEP` 放大（如 60）配分页，降低整窗位移频率。
- 若要进一步消闪烁：引入 keyed 行复用（当前架构无 reconciler）。
- 文案需同步：`web/js/dashboard.js:1626` 现写"as the engine logged them"（完成序），改排序后须一致。
