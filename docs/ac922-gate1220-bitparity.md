# bump-1221 三门禁·bit-parity 对照臂记录（2026-12-21）

## 版本谱系澄清
- 生产 :8090 = bin-1220，health 实报 git=7bab9b3（与 lane-dev-1220p 对照臂同码）。
- bin-1221 = /data/work/legion/bin-1221/legion（12-20 13:36 戳，health 报 git=0c5a50d，含 480cab5 lm.rs merge fix）。
- 真实增量 = 10 个上游 commit（#1194/#1375 等）+ 480cab5；docs 提交不影响数值。

## gate1220.sh 五步结果（GPU3/4 外置板 2 卡道，:8092/:8093）
1. step1 det on bin-1221（:8092）：3 样本 hash 一致 = 919447e7af01。
2. step2 车道切 bin-1220（:8093，HEALTH-OK，argv 与生产形态 verbatim）。
3. step3 det on bin-1220：3 样本同 hash 919447e7af01 → **DET-PARITY PASS**。
4. step4 divprobe b1220（64K/131K × L8/32/128/512 八格）→ PROBE-DONE。
5. step5 compare：8/8 格 hash 与 b1221 全 SAME → **PROBE-COMPARE PASS (8/8 bitwise)**。

## NIAH 锚点（b1221 臂，f5/b1221-needle.out，12-21 07:27）
- needledeep2 262144 窗三深度 f=0.25/0.50/0.75：**3/3 ok**，ptok=255521（dev 0.023%），mean≈11.8K tok/s。

## 结论
- bin-1221 相对生产 bin-1220 在 det/divprobe/NIAH 三口径全部逐位一致，可安全替换生产。
- 换生产动作 = argv 不变、仅换二进制（bin-1220 → bin-1221），需用户批准窗口。

## 产物
- /data/work/legion-1221/{det.out,det-1220.out,probe.out,probe-1220.out,gate1220-run.log}
- 车道已 stop，GPU3/4 已释放（0 MiB）。
