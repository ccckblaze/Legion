# 上游合并验证记录（origin/main@6128da9 → bump 树，2026-12-14）

## 树与序列

- 工作树 `/data/work/legion-merge-trial`（detached），最终合并头 `1e66557`：
  `848126f`（tier @ loop-mtp）× `origin/main@6128da9` 的 merge commit，冲突裁决见下；
   amend 一步把 submodule pin 从 `670576c` 升到上游要求的 `a05c992`（ggml 0.27.0）。
- 二进制 `/data/work/legion/bin-bump.new`，sha256 前缀 `1164b1d4`，自述
  `legion 0.1.0 (1e66557, ggml a05c992, cuda on)`。构建脚本 `/tmp/build-bump.sh`
  （pwr9 CFLAGS/CXXFLAGS + RUSTFLAGS=-C target-cpu=pwr9 + arch=70），日志
  `build-bump3.log`，release 11m54s，无 error。

## 冲突裁决

- `serve.rs` 2 处、`lm.rs` 3 处：均双侧保留。`lm.rs` 第三处 unstaged_deep cap 与
  `grid::shared_step_cap` 取复合 min，语义已核。
- `src/spec/depth.rs`：取 origin/main 版为底，**丢弃我们两个本地提交**——
  - `4e4173e`（#1252 verify-shape first-sample 定价 cherry-pick）：上游 `e18703b`（#1366，
    steady-step 定价 + per-position acceptance）与 `6136fa2`（#1361，--meta-co-init 下同款）
    已实现同语义的更强版本（ Calibration/first_floor 结构 + 按用户链定价 #1371）。硬合会双计。
  - `42ec441`（choose_depth pick 采样脚手架）：当年 60.10u 判负后的只读观测，上游重构后越界
    且不可移植，弃。

## 单测（lib 全量，同机对照）

| 树 | 头 | passed | failed |
|---|---|---|---|
| bump（合并后） | 1e66557 + ggml a05c992 | 2908 | 4 |
| tier（合并前基线） | 848126f + ggml 670576c | 2863 | 4 |

- 两棵树失败**同名同因**（`split_cache_work…` dec_tokens 50≠100、
  `cpu_ops_are_ggml_ops`/`conv_blocks_carry_packed_pool_keys` ggml panic
  "tensor has no memory yet"、`qwen4_pre_is_qwen35` ignore_merges 断言）⇒
  **存量环境性失败，非本次合并引入**。ggml pin 升级到上游要求值后症状不变，排除 pin 落后因素。
  不属本票修复范围，留档待上游/独立票处理。
- 关键过滤器全绿：conv_tier 16/16、engine::lm 367/367（+8 ignored）、spec::depth 41/41。
- +45 净增通过数为上游新增测试（#1371/#1361/#1385/#1392 等）。

## 待办

- 4 卡压测窗（`eval/h6322b_window.sh`，WB_BIN=bin-bump.new）：一窗同验 bump 回归 +
  §63.22 池短判别（arm60000 holding 复活成功 vs arm0 given-up 退化）。
- 过 → 回填 `docs/ac922-hydrate-hold-6322.md` §4 → `eval/promote6322.sh` 上生产。

## argv/env 兼容性（上产前核查，14:0x）

- 生产在跑进程（bin-coinit）argv 106 项逐条对 bump 二进制的 serve --help：零缺失。
- lane.env 的引擎 env 在合并树全部有消费点：LEGION_NVFP4_CACHE（serve.rs:478 clap env 绑定）、
  LEGION_DEBUG_LEND_HANDOFF / DEBUG_STEP_TIMING / DECODE_WALL_*（各 1 处）、
  新增 LEGION_HYDRATE_HOLD_MS（lm.rs:12360，默认 30000）。
- LEGION_KV_HOST/KV_VRAM/LONG_MICRO/MAX_BATCH/PIPE_MIN_GROUP/PREFIX_STATES/API_KEY/MODEL* 
  为 lane.sh 壳变量转旗标，不经引擎 env，不需源码消费点。

## 测试修正

- qwen4_pre_is_qwen35 已在两棵树更新为 #1225 现判（regex 同 qwen35、ignore_merges=true）：
  merge 树随 8f8bcb7，tier 树 a0709bb。tokenizer 族 8/8 绿。
