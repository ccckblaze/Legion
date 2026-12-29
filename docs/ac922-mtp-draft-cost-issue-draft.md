# MTP issue 草稿（待用户确认后提交上游，勿自行发帖）

## 标题
MTP draft pass costs more per step than the target's verify batch (V100, PP)

## 现象
dev A/B（docs/ac922-mtp-spec-ab.md，12-25，GPU3+4 PP2）：
- draft 段 20.6 ms/步 > verify 11.3 ms/步：单头一层草稿贵过主干批验证不合常理。
- 4 流并发下 `--spec mtp`（shared Q8_0, k=2）聚合 3.9 vs `--spec none` 4.7：净亏 -17%。
- 单流短样本 mtp +4-5%（噪声档），acc 0.873、tok/step 2.048。

## 生产侧复核（G 臂 bin-1229g / f150e7af，12-30 00:35 起）
- `/v1/stats` spec：by_position [[51,46],[3,2]] → 接受率 ~0.90，健康。
- refit `mtp_mib=346`：E 期 53→76 的字节膨胀疑点在 G 形态不复现（#592 定价无回归）。
- 即：接受率与显存定价都正常，dev 观察到的 draft 段单价异常仍是独立问题。

## 嫌疑
draft 图未走批量/多 pass 形态（每流独立小 batch 发射），并发步槽成本摊给全体流。

## 请求
上游确认 V100 PP 形态下 draft 图是否有批量化路径开关；若无，是否值得把 draft 与 verify 合入同图。

## 备注
- 生产不能盲切 `--spec none`（PP6 下 acc 的账仍是净赚，见 dev 文档结论 3）。
- 本文件仅为草稿；提交 GitHub issue 前必须经用户确认。
