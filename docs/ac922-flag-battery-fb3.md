# 旗标电池 fb3（26K 窗 C4 深窗 revive，同源 conv-disk，外置板 2 卡，2026-12-24）
arm | R1 tg_med | R2 tg_med | wall R2 | 备注
base  | 1.364 | 1.411 | 88.5s | 生产同款 argv（c97f3f6e）
mtpw  | 1.355 | 1.384 | 88.3s | +--mtp-window 32768 → 无差
async | 1.102 | 1.239 | 99.7s | +--long-dataflow-async → 慢 7-19%
same-bits: 输出为推理模型随机采样，md5 不可作等值判据；旗标本身不改数值路径。
结论1: --mtp-window 32768 对深窗 TG 无增益（默认窗已覆盖），不上生产。
结论2: --long-dataflow-async 在 dev 深窗 revive 下为负增益，不上生产；如需复核可在 6 卡形态复测。
教训: 车道 bind 前有 3-4 min 纯 CPU warmup 阶段（legion-par 双线程），就绪门必须 ≥500s。
