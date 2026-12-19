# NemoChonk-Nano-95B-A7B-Preview 兼容性评估（2026-12-19）

模型：/data/models/LLM/NemoChonk-Nano-95B-A7B-Preview/（Mistral 5 Nano Preview，
NVIDIA Nemotron Coalition 联合训练）。95.2B 总参 / 6.7B 激活，1M 上下文，
4-shard safetensors 共 63.28 GB，params.json + tekken.json（无 config.json，
非标准 HF 布局，vLLM-only 发布）。

## 架构清单（params.json 实测）

| 组件 | 参数 | Legion 现状 |
| --- | --- | --- |
| 注意力 | DSA 稀疏（topk 2048，4 indexer heads，fp8 indexer，fp8 KV） | 有同族原语：glm_dsa / lightning-indexer.cu（DSV4.1 系） |
| 线性注意力 | "GDP" hybrid：conv kernel 4、mamba2 output gate、3 householder、softplus decay | gated-delta-net(.cu/-mma.cu) + DSV4_HC ops 部分同构；householder-3 需核 |
| 残差 | wide_residual：3 条并行残差流 + retention（init 0.999, max_forget 0.1）读写门 | 无对应 op，新件 |
| MoE | 512 路由专家 top-10 + 1 shared，latent 768（深压 MoE），shortcut_moe，squared_relu FFN，mxfp4 打包（PackMxfp4RoutedExperts），sigmoid-renorm + load-balancing bias | nvfp4/mxfp4 装载线可参照；latent-MoE 与 DSV4.1 同构度高 |
| MTP | depth 3，带独立 DSA indexer | --spec mtp 线已有，草案 DSA 需接 |
| 量化 | 主干 fp8_e4m3 block(1x32) + ue8m0 scale；act fp8 dynamic | dense_fp8 loader 有 block-fp8 先例 |
| 分词 | n4-v6 vocab 262144，tekken（byte-level BPE .json） | 需 tekken→GGUF vocab 桥（vocab.rs 扩展） |
| 视觉 | 30 层 ViT + patch_merge（image_token 10/12/13） | vision.rs 有桥先例，可后置 |
| RoPE | head_dim 256，nope 段（match_nope） | qwen4exp 同型，可复用 |

## 混合层模式

`M-M-M*EMEMEM*EMEMEMEM*...EMEM-M-`（72 层，M=GDP 线性注意力，E=DSA 全注意力+MoE；
DSA sharing 每 7-9 层 full 一次）——注意力类型逐层不同，loader 需按 pattern 建图。

## 工作量分解（自底向上）

1. **P0 转换+冒烟（3-4 天）**：params.json→GGUF 元数据映射器（新 src/hf/nemotron5.rs），
   tekken→vocab 桥，主干 fp8 block + mxfp4 专家装载，纯 dense 前向出 token。
2. **P1 GDP 线性层（2-3 天）**：householder-3 + mamba2-gate 状态递推；优先看
   gated-delta-net 是否可直接参数化覆盖，否则 sm70 新核。
3. **P2 DSA 复用（1-2 天）**：indexer topk2048/fp8 与本仓 qsa 线对齐，fp8 KV 冷层记账。
4. **P3 wide_residual（1-2 天）**：ggml 新 op 三流读写（host 侧先跑通，kernel 后置）。
5. **P4 MTP-3+DSA 草案（2 天）**、P5 vision（按需）。

## AC922 适配预判

- 63.28 GB 权重：UD 类 host-tier 流式专家工况与 qfn 相同（RAM 533 GB 充足），
  512 专家 latent-768 单专家 ≈4.7 MB（mxfp4），host 读友好。
- 6.7B 激活 vs qfn 3B：专家乘积段约 ×2.2，深窗 tg 预期低于 qfn 是**算术必然**，
  定档前须按 bench-catalog 口径单列基线。
- 1M 上下文 + fp8 KV：满窗 KV ≈ 262K×4 B/token 级……以 q4a3b 1M 窗实测外推，
  冷层预算需先出实测再谈 resident-window 定档。
- 风险点：GDP householder 无 sm70 先例（P1 为唯一全新 kernel 票）；tekken 分词
  与本仓 chat 模板桥接需 divprobe 门禁。

## 结论

非"换个权重"级别，是**新架构族兼容**（预计 9-13 个工作日到 P2 可用）。
建议顺序：lighttq/tier-TQ 验收结案 → dev 冒烟链让位给 P0 转换层 → P1 单独立项。
