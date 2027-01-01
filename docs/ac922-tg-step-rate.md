
### 臂序定稿（04:20Z）：现役=no-peer 基线，peer 臂待切
- 复核：现役 argv `/tmp/argv-prod-1231b.nul`（89 项）**不含**
  `--prefill-peer-stage`（03:40Z 更正段把 90 项的 `argv-prod-peer.nul`
  误当成现役，作废）。boot 日志 grep peer=0 与之一致。
- 因此 03:34 的 26K 冷 prompt 基线 = **no-peer 臂**：
  wall=49.7 s、prefill 49.6 s / 5 steps、link 965.9 GB
  （37.3 MB/tok）、link 19.5 GB/s（单卡 C2C 50 GB/s 满标的 39%）。
- with-peer 臂 = `argv-prod-peer.nul` + `start-prod-peer.sh` 已备好；
  A/B 判据：同 26K 夹具 link GB/s 应从 19.5 → 接近双入口，
  wall 应显著下降；boot 日志应出现 `prefill peer staging`
  （lm.rs stage_peers，配对=同 NUMA 岛首对：0↔1、3↔4，GPU2/5 无配对仅 warn）。
- 已启用项不变：--experts cache、heat-pass-cap 1、expert-profile、
  prefill-ring 3、long-dataflow-peer（decode 侧，与 prefill staging 不同机制）。
