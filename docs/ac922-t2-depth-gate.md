# T2：--spec-depth-stop 深窗草案闸门 A/B（GPU3,4 dev 车道，12-24/25，判负结案）

上游 #60.10l 声称深上下文停用 MTP 草案可提升 decode ~+39%。本轮将该机制
（cherry-pick 至 dash-web-polish：70a5c978 / 1333dbe5 / 1036f1fb，默认关）在
QFN NVFP4 + PP2 + spec-k 2 生产同构参数下做配对 A/B 验证。

## 协议

- 臂 off：现生产 argv（无旗标）；臂 on：同 argv + `--spec-depth-stop 32768`
  （prompt 超 32K 即停草案）。每臂独立 boot，冷 fill 一条深会话后同会话 warm probe ×3（间隔 ~90s），取 tg_med 中位。
- R1：prompt 136429 tok（conv 500K char）；R2：prompt 245534 tok（conv 900K char）。
- 数据源：/data/work/legion/dgate.out、dgate2.out（run 脚本 dgate-run.sh / dgate2-run.sh）。

## 结果

| 轮 | 窗口 | off tg_med (r1/r2/r3) | on tg_med (r1/r2/r3) | on−off |
|----|------|----------------------|---------------------|--------|
| R1 | 136K | 40.24 / 45.48 / 48.38 | 32.48 / 35.96 / 37.56 | −19.3 / −20.9 / −22.4 % |
| R2 | 245K | 35.44 / 40.91 / 43.58 | 31.33 / 35.48 / 36.42 | −11.6 / −13.3 / −16.4 % |

冷 fill 段两臂无差（136K：14.34 vs 14.28；245K：12.95 vs 13.46），差异集中在 warm decode 段——方向与幅度稳定为**负收益**，窗口越深罚金略收敛但从未转正。

## 机制生效证据（排除"旗标没干活"）

on 臂 probe 期间 `mtp_accepted_length` 全程冻结在 1.9008（无新接受事件），
off 臂同段 2.175→2.226 持续增长——深窗草案确实被闸门截停，off 臂草案在深窗
仍持续产生接受。spec-k 2 下接受长度 ~2.2 意味着每步净增 ~1.2 token，草案在
本形态的深窗是明确净收益，停掉它即失去该增益并回付串行步成本。

## 判定

**T2 判负结案。** `--spec-depth-stop` 不适用于 QFN NVFP4 + PP2 + spec-k 2 高
接受率形态；上游 +39% 结论在我们工况不成立（其前提应为低接受率/宽草案形态）。
cherry-pick 的三笔保留在分支（旗标默认关、零行为变更），不上生产、不再跟进。
生产候选配置维持既有 b8192/l32 + prefix-cache-states 16 不变。
