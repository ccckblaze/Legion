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
