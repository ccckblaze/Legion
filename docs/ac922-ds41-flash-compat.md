# DeepSeek-V4.1-Flash-1214-NVFP4 适配文档（AC922 / Legion，2026-12-21）

## 1. 模型概况

- 权重目录：`/data/models/LLM/DeepSeek-V4.1-Flash-1214-NVFP4/`（48 shard safetensors，约 70 GiB）
- 架构：`DeepseekV41ForCausalLM`（Legion 内已有 `deepseek41` 架构线，即生产 QFN 之外的 DSV4 系）。
- 量化：MIXED_PRECISION —— MoE 专家 NVFP4（expert_dtype=fp4, scale_fmt=ue8m0），
  其余 fp8；engram 嵌入表 mxfp4（ue8m0 scale），层 [1, 14]。
- 关键几何：40 层，hidden 5120，64 头 / **1 个 KV 头（MLA latent，hd 512+64 rope）**，
  384 路由专家取 6 + 1 共享，moe_intermediate 2304；
  YARN 扩展（rope_scaling.yarn，compress_rope_theta 160000）；
  QSA 稀疏注意力：index_topk 512、candidate_topk_blocks 2048、
  index 源层 [2,8,14,20,24,28,32,36]、kv 源层 [2,8,14,20]；
  MTP：3 个 next-n 层（dspark_target_layer_ids [37,38,39]，128 专家取 3）；
  **engram：两张 3.84 亿行 × 1600 万 vocab 的稀疏嵌入表（层 1/14 处）**——
  这是与 QFN/Q4 最大的结构差异，显存放不下，需 host/盘分层。

## 2. 适配结论（已验证项）

- gguf check 通过；YARN 门通过（见 `23f8c3f` / `f03e487` 记录）。
- host 预算裁决：**expert arena 306 GiB**，仅限专用 boot（不与 6 卡生产共存）——`23f8c3f`。
- 结论：Legion 现有 deepseek41 + NVFP4 + QSA + MTP 管线全部命中，无新内核缺口；
  新增点仅为 engram 稀疏表的驻留策略（已在 deepseek41 线实现）。

## 3. dev 冒烟配方（GPU3/4 外置板）

- 外置板两卡同岛 NVLink2 可用；但 GPU3 曾发生 NVLink 训练掉线（link retrain），
  掉线期**双卡 TP/P2P 必崩**，只能用单卡形态：`--gpus 1 --device cuda --CUDA_VISIBLE_DEVICES=3`。
- engram + 40 层 fp8 主干在单张 32G 上装不下全部权重：
  用 `--experts cache`（host arena 306 GiB 预算）+ `--weights-fp16 load off`。
- 启动脚本：`/data/work/legion/lane-dev.env` 派生的 dev32 单卡臂
  （端口 :8094，避免与 :8093 muse 车道、:8090 生产冲突）。

## 4. 已确证记录（源自 bump-1221 worktree 提交，12-21）

- `f03e487`：checkpoint 审计通过（gguf check ok，YaRN 门通过）。
- `23f8c3f`：host 预算裁决（expert arena 306 GiB，专用 boot only）；bin-1221 gguf check 复跑绿。
- 运行时冒烟（单卡功能臂）：**未做**，待 gate1220 三门禁跑完释放外置板后进行。

## 5. 后续（挂账）

- 待外置板 NVLink 恢复（retrain 成功后）跑双卡 TP=2 臂，量 tg/PP 对比 QFN-NVFP4。
- 若进生产：需 306 GiB expert arena 专用 boot 窗口，与现有 QFN 生产形态互斥，先出预算申请。
- 运行时验证清单（dev 完成后回填本节）：载入 / 中文+算术冒烟 / QSA+MLA NaN 检查 / MTP 接受率 / 长窗 needle。
- YARN 长窗（1M）NIAH 走 bench-catalog 口径。

## 事故记录（2026-12-21 12:09，重要纪律）
- 12:09 在 GPU3 启动 DS41 冒烟用了 `--experts cache`（默认锁页 arena 306 GiB）。
  当时 6 卡生产刚随第一次 DIMM 重启拉起（node8 free ~167 GiB），306 GiB 锁页申请
  与生产争内存；12:1x 服务器二次重启，free 总量由 469→424 GiB 继续掉。
- **裁定：DS41 在与生产共存期间禁止 `--experts cache`（arena 路径）。**
  共存冒烟只允许 `--experts host`（页缓存直读，无锁页）+ 小 ctx；
  满 arena 形态仅在用户批准的独占 boot 窗口验证。
- 该违规由看护会话断连期间进程残留放大——启动任何占卡/占内存臂前必须先量
  `free`/node free，脚本内加水位闸门（低于 60 GiB 拒启）。
