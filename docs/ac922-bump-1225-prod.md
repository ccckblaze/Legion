# bump-1225 上生产实录（2026-12-24）

## 变更
- 基线 00ea76ed(bin-main-1224) -> 68b523ab(bin-bump-1225)：origin/main 全量 7 提交
  (#1443/#1453/#1456/#1468/#1469 + merge)，00ea76ed 为祖先，含 #598 returning-chats-cache。
- argv/env 与旧进程逐字一致（/proc/environ 透传），prod-switch-1225.sh 一键。

## GPU3/4 冒烟（b1225-smoke，:8137）
- boot 正常、短请求质量正常（中文技术问答通过）、65K 深窗处理中无 panic、
  conv-tier 独立盘路径正常。上游旗标变更：--conv-disk-hydrate-gate-ms/
  --conv-disk-policy 已移除（本仓无），冒烟脚本剔除后通过。

## 生产实测（切后 15 分钟，74 条完成请求）
- 暖路复活税：147K/205K 窗 prefill p50 ~0.6-2.5s（旧 boot 深窗暖路 p50 4.2s）-> #598 生效。
- 单流 tg：p50=18.9 / p90=32.5（旧 boot p50=12.2）。
- 乘算验证（reburst 96K 同前缀）：C1 agg=7.8 tg_med=12.0 -> C4 agg=29.6 tg_med=13.9，
  墙钟 49.5s -> 51.9s 完成 4x 请求：聚合 3.8x。轮转窗在缓存命中+无冷风暴交错时正常乘算。
- 层2遗留（冷风暴期 lend 串行化）仍按 ac922-decode-window-anatomy.md 刀口2
  （lend 态 micro_for 采样率下界）另行推进，dev GPU3/4 做微基准。

## 编译加速（同日落地）
- ccache 3.7.7 + PATH shim（/data/cache/shim/nvcc|c++|g++ -> ccache）：nvcc .cu
  direct-hit 实测热复用 0.05s（vs 1-2min/ TU）。数值中性（同源码同旗标字节回放）。
- 注入方式：source /data/work/legion/ccache-env.sh（CUDAHOSTCXX 指 shim/c++）。
  build.rs 用 cc crate 显式 nvcc 路径 + CUDAHOSTCXX，shim 前置 PATH 覆盖 CUDA bin 需
  在 ccache-env.sh 中最后追加（已验证生效）。mold 2.40.4 已装（链接提速，暂未接）。
