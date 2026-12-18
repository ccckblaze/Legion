# Looped-Qwen 引擎线结案：机制证伪，代码已删（2026-12-18，light-admit 谱系）

## 结论

Qwen4 looped-core sidecar（`--loop` / `--loop-depth` / `--loop-share-weights`，
`Looped-Qwen3.8-Flash-Next` 与 `Looped-Qwen4-35B-A3B` 两个 adapter）经实测证伪：
**不提升模型质量，纯付出墙钟税**（每 token 多跑 T-1 遍核心层，展开层数 40->72，
decode 直接 -38~-42%；loop-aware 驻留与 mixer 融合等补偿机制的上游收益，
在本机 NVFP4/AC922 工况下不能覆盖该算术税）。按用户裁决删除全部适配代码。

## 谱系（为什么在 light-admit 上重做）

生产运行的是 light-admit 谱系（tip `ab7bd8a`，bin-bump1217b），含 `--prefill-light`
等 AC922 二开。删除补丁最初做在 bump-1218 谱系（`c1aef80`，base `bb9a903`），
缺 light-admit 的 206 个提交，切生产 boot 失败（`unexpected argument '--prefill-light'`）
并已回滚。本补丁以 `git cherry-pick -x c1aef80` 落在 `ab7bd8a` 上
（branch loop-removal-la，commit `1c19c07`），冲突按 light-admit 现码裁决。

## 删除面

- CLI：`--loop` / `--loop-depth` / `--loop-share-weights` 三参数（cli/serve.rs）。
- 配置面：`LmConfig` / `OpenOptions` / `Builder` 的 loop 字段（engine/lm.rs, hf/mod.rs）。
- 模块：`src/hf/loopq4.rs`（safetensors 折叠 + GGUF 原位改写）、
  `src/model/qwen4/loopq4.rs`（Q4Loop 槽位编号/entry/mixer 内核）整文件删除。
- 布局：`layout::loop_split` / `Layout::loop_share` / `loop_share_note`
  （engine/lm/layout.rs），`--stage-dev` 保留为通用的多 stage 共卡入口。
- 权重别名：`Model::loop_share` 表与 `w()` 的 alias 重定向、`loop_sig()`（model/core.rs）。
- 专家驻留：`ResidencyConfig::slot_owner` 与 `ExpertResidency` 全套 owner 间接层
  （residency/experts.rs），`lay/lay_mut` 回归 2 参直取。
- forward：qwen4 的 anchor/entry/mixer 三个 hook（model/qwen4.rs）。
- eval/：loop 实验通道整体删除（build-loop / loop-check / loop-smoke / loop4diag /
  q4loop / q4loop-2c / s91loopm / s98loop6 / s99loopm / looppm.py 及仅跑该通道的
  night-q4b / phase2 / phase3 / phase5），tools/ac922 的 q4loop_fixture / q4loop_synth，
  tests/data/q4loop 夹具。
- docs：ac922-loop-line-audit / ac922-nvfp4-loop-ops / ac922-q4-loop-adapter。

## light-admit 特有的收口

- `engine/lm/conv_tier.rs` 的 `Signature.looped` 字段：磁盘格式保留（旧 looped boot 的
  条目继续被判 foreign，安全方向不变），调用点 `loop_sig()` 改记空串；字段与
  `loop_only_diff` 的注释改为历史口径。

## 保留面（手术边界）

- `Arch::loop_aux / loop_aux2 / is_looped` trait 默认实现（恒 false）与
  exec 侧 aux 通道管道保留，减小改动面；无调用方可触发非默认值。
- GLM 的 `--glm-loop`（glm_moe_dsa 系列）与 inkling2_loop 无关，未动。
- `lora_pair` 通用机制保留（loop adapter 的 LoRA 折叠只是其一个使用方）。

## 模型件

两个 Looped-* adapter 下载件在本机已不存在（全盘检索无匹配），无需清理。

## 验证

- GPU3 dev 冒烟（18:00 boot，:8097，生产同款 argv，独立 conv-tier）：
  boot 行无 loop 参数报错，/v1/models 正常，单请求 262K 档输出正常，日志 0 panic/error。
