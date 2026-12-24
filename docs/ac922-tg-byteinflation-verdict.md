# TG 瓶颈①裁决：深窗每 token 字节膨胀 = 暖机暂态，非回归（12-25 生产验收）

背景：12-25 晨间诊断将 boot B（00ea76ed，仅 49 min 样本）的 22.40 GB/token
对比 boot A（661cee42）的 9.73 GB/token（×2.3），列为 TG 腰斩最大嫌疑，疑点指向
#592 草稿宽度定价。本节用同 boot 14.1h 暖态的边际采样裁决。

## 方法

生产 bin-bump-1225b（PID 1881838，6 卡，QFN NVFP4 PP6 spec-k2，
argv 含 --prefix-cache-interval 8192 / --prefix-cache-states 与 b8192 批形）上
/v1/stats 双采样求边际（累计均值会混入冷 boot 段，边际才是当前单价）：
窗口 240 s，decode 活跃段 66.0 s，dtok=5403。

## 边际读数（暖态 14h+）

- decode_device = **4.324 GB/token**（vs boot B 首 49min 的 22.40，−81%；亦低于 boot A 的 9.73）
- decode_link = 0.027 GB/token（2.21 GB/s，C2C 远未饱和）
- decode_experts_streamed = 0.009 GB/token（专家缓存暖透，hit 753.8M/miss 23.8M ≈ 97%）
- decode_kv_host = 0.018 GB/token（1.51 GB/s，host KV 读影子内可忽略）
- draft_device = 0.501 GB/token，tokens/step = 1.744（MTP 接受净赚，佐证 T2 判负）
- 窗内聚合 tg = 81.9 tok/s（burst 段），无冷 fill、无 hydrate 事件

## 判定

①不成立为回归：字节膨胀主体是 boot 前 1 小时级的暖机暂态（专家 profile 学习期
回填风暴 + 前缀索引重建），14h 暖态下单价已收敛到比 boot A 更低的水位。
#592 草稿宽度 A/B 裁决实验取消。生产 TG 现状由 ②暖路尾 prefill 税（T1 已立案 R1）
与 ③轮转窗并发不乘算（层 2 主票）解释，无新增字节回归项。

附注：conv-tier held 511.56/512.00 GiB = 99.91% 满额——LRU 满态运行，与近期
"冷请求撞驱逐"观察一致，是否调整额度/换 SLRU 由另线程评估，本票不动配置。
