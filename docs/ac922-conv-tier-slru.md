# conv-tier SLRU 驱逐策略落地（自 loop-ops §63.1 拆出；loop 文档随 loop 引擎删除）

## 63.1 conv-tier 驱逐策略：slru 二开落地（2026-12-18，`slru-tier` 分支，基 `14456808`）

**病根（07-30 生产 boot 取证）**：`trim()` 按 `last_used_ms` 排序驱逐，但全仓无人
在命中时刷新时钟（`touch()` 零调用者），实际语义 = 写入序 FIFO。冷风暴的 scan/flush
突发把活跃会话的前缀块整体挤出去：同一轮里 prefix-lost 行 pf 391-436 s，kept 行
8-10 s（40-47×放大），重算吃掉 74-82% 的 prefill 墙钟。另见 4657 个 state sidecar
（113 MiB/个）占满 512 G 配额后只剩 41 个 block 的位置——驱逐把"最不该死的链"杀了。

**机制（对齐 sushi `slruPickVictim`，字节口径）**：新增 `--conv-disk-policy fifo|slru`
（默认 fifo = 现行为 bitwise 不变）与 `--conv-disk-state-pct N`（默认 100 = off）。
slru 臂五点：

1. **读路径喂时钟**：`HydrateTask::plan()` 每完成一次真实 walk 就 `touch(chains[..m])`，
   `hits += 1`（封顶 3）——命中即证据，不看写入序。
2. **second-sighting 保护**：`hits >= 2` 入 protected 段，驱逐先清 probationary（单次
   过路件），大冷扫不再掩埋工作集。
3. **75% 份额上限**：protected 字节 ≥ 目录 75% 时限制解除，防"全保护"把硬墙变软。
4. **state 分区先死**：`(state_bytes >= cap * state_pct/100)` 时同一时钟序内 sidecar
   排在块前——sidecar 是链尾附属，块才是 walk 的依赖。
5. **孤儿级联**：块被驱逐后其 children（BFS）同批驱逐，不再留"prev 已死"的僵尸链占额。

**记账**：`BlockEntry`/`StateEntry` 增 `hits`（`#[serde(default)]`，不 bump FORMAT，
降级安全）。`trim_slru` 的 `unlink_*` 修复一处自死锁：同一语句内 `*bytes.lock() =
bytes.lock()...` 对非重入 Mutex 双取（守卫存活至语句末）——改为先绑守卫再算差值。

**验证**：服务器 `legion-src-slru`，`cargo test --release --lib conv_tier` **19/19 全绿**
（fifo 回归 17 + slru 新案 2：state 分区/级联、second-sighting 护窗）。

**实验夹具**：`eval/s104slru.sh`（s95tail v2 安全模型：预解析三臂二进制、/v1/stats +
done 行静默门、EXIT trap 恢复生产；lane.env 副本注入 LEGION_BIN）。三臂 = base
（bin-bump1217b）/ slruoff（bin-slru + fifo，回归）/ slru（bin-slru + slru + state-pct），
每臂全新 conv 目录 × 2 boot × 2 风暴（s93storm 6×262K + 暖探针）。判据：light-row
resume_ratio ↑（现 ~0.99 但风暴内塌）、风暴 wall/agg 不劣、queue p90 不涨、probe_mins
谷值抬升；三门禁 det/quant+divprobe+NIAH（slru 改变驱逐时序，非 bitwise 宣称）。

