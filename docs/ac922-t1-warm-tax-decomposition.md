# T1：生产暖路每轮固定税分解（12-24 boot，只读回归，1673 条暖深窗请求）

口径：cached≥95% 且 prompt≥50K 的 request-done 行，tail = prompt − cached。
线性拟合（中位数分层，非最小二乘单线）：

- **prefill_seconds ≈ 2.0 s + 0.0036 s × tail**
  - 分层固定段：tail<100 → 0.44s；100-500 → 0.96s；500-2000 → 2.11s；2000+ → 2.05s
    （固定段随 tail 增大先升后平：0.5-2K 段还叠了回填/重验的排队分量）。
  - **斜率裁决**：0.0036 s/token 比同 boot 冷 prefill 本体（214.5s/111397 = 0.0019 s/token）
    **慢 1.9×**。尾 prefill 不是"少算点 token"，是每 token 单价更高的路径
    （resume 后小步 + 每步专家回填/验证），与 4.2s 税的构成一致：
    tail p50=466 → 2.0 + 1.7 ≈ **3.7 s**。
- **decode 段边际 ≈ 0.0678 s/token（14.8 tok/s marginal），固定段≈0**（小 comp 桶负值
  = 批内共享步摊掉，无每请求 decode 起步税）。

## 含义

1. 暖路把手的靶心是**尾 prefill 的每 token 单价**（回填/验证随步付），不是唤醒常数：
   fill_per_step=8（上游默认）下每步回填层数固定，小尾批把回填成本摊在更少 token 上。
2. b8192/l32 批形旗标在此无的放矢：466-token 尾本就一步装下（≤4096），批形只影响多请求
   同批（fb5 的 c=8 收益确实来自这里）。
3. 2.0s 固定段含 revive 校验残余（F1+F3 已入树后从 ~1s 降下的余额）+ 状态上传/重验，
   属层 2/回填预算票；**建议立票 R1**：deep-window resume 尾段用"预热回填先行、步内免等"
   （即 host→VRAM 预取在 resume 判定后即发，不等首步），对治 3.6ms/tok 斜率。
4. 生产数值路径：本 boot 暖请求 wall p50=25s / p90=105s，纯 decode 15 tok/s 边际与
   车道暖波（17-19）一致——暖路无异常，税集中在尾 prefill 与并发摊薄。

数据源：/data/work/legion/logs/legion-6-20261224-125243.log（15:52 快照）。
