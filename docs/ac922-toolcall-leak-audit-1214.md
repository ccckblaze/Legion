# AC922 / Codex 工具调用文本泄漏审计（2026-12-14）

**问题**：Codex 客户端的推理摘要与正文里出现成对尖括号 XML 风格的工具调用标记（自由格式
freeform 协议文法），用户报告"tool_call 在 codex 中被明文打印"。本文钉死归属：**Legion 无责**。

## 1. 后端身份判定（决定性）

`~/.codex/config.toml` 的 `token-router` = `http://127.0.0.1:8080/v1`，`wire_api = "responses"`。
8080 由 `Kiri.app` daemon（pid 51738）做端口转发，真实网关在 VM 内，响应头同时带
`X-Sub2api-Request-Id` 与 `X-Tokenrouter-Request-Id`。

该网关只暴露两个模型（`GET /v1/models`，HTTP 200）：

| 模型 slug | `owned_by` | 响应指纹 | 后端判定 |
|---|---|---|---|
| `qwen3.8-flash` | `alibaba` | `id` 前缀 `chatcmpl-` + UUID、含 `created`、**无** `timings` | DashScope 直连（阿里云） |
| `qwen3.8-flash-test` | `tokenrouter` | 响应额外带 `timings` 字段 | 我方 AC922 Legion |

`timings` 是 Legion 的自定义回传字段，DashScope 不会有；因此 **Codex 默认模型
`qwen3.8-flash` 从来不经过我们的 Legion**。泄漏轮 `turn_context.model` 与
`token_usage_record.model` 全为 `qwen3.8-flash`（`supports_reasoning_summaries = false`，
泄漏仍进 reasoning 通道）。跨 7 个 rollout 复核：仅 2 个出现过 `qwen3.8-flash-test`，
泄漏事件本身仍落在 `qwen3.8-flash` 轮次。

## 2. 时间线交叉验证（排除 Legion 的关键证据）

受害线程 `01a26fb9`（DH 英语陪练）泄漏 turn `01a27033`，标记所在记录时间戳
2026-12-13T20:42:07Z（上海 12-14 04:42:07）。同刻 ac922 侧日志：

- `legion-4-20261214-041308.log` 在 **20:26:24Z 打出 `shutting down`**；
- `legion-4-20261214-044614.log` 在 **20:46:14Z 才 `legion starting`**（c8b7865）。

即 20:26–20:46Z 生产 lane 处于停机空档，Legion 进程不存在，**物理上不可能产生该响应**。

## 3. 泄漏标记形态

- 块为成对尖括号标记，**不带 `antml:` 命名空间前缀**（全量扫描该段文本 `antml:` 计数 = 0）。
  这说明它不是任何后端原样吐出的厂商内部标记，而是模型自行复述的协议文法。
- 位置分布（排除两条正在做本审计的线程造成的自污染后）：只在
  `response_item/reasoning` 的 summary 文本、`item_completed/Reasoning.summary_text`、
  少量 `message/assistant` 正文；**结构化 `function_call` 项本身格式合法**。
- 泄漏块之后同一响应里通常紧跟合法的 `function_call` 项（如 20:42:08Z 一条
  `exec_command`），即调用照常执行，只是模型额外多吐了一份文本副本 —— 症状是
  显示层污染，不是功能失效。

## 4. 文法来源：不是 Codex 注入的

在该 rollout 前 400 条记录（含 system/developer 角色）中检索自由格式协议的定义文本
（"To call a function" / 该 XML 骨架 / `antml`）**全部无匹配**。Codex 只通过
`tools` 字段声明 `exec_command` 等结构化工具；`model-catalog.local.json` 里的
`apply_patch_tool_type = "freeform"` 只作用于 `apply_patch` 一个工具。

结论：这套尖括号文法来自**上游模型自身的词表/训练格式**（`qwen3.8-flash` 在长上下文压缩期
把结构化工具调用按自有格式复述成正文），不是任何代理层写进 prompt 的模板。

## 5. 规模统计

全量扫描 `~/.codex/sessions` + `archived_sessions`（108 个 rollout 文件），排除两条
正在做本审计的线程自身、以及"引用了标记文本的记账/交接消息"后：

- **7 次泄漏事件，落在 5 个 rollout 文件 / 4 个话题线程**（SP2025-GWM、ML-electrolyte-poc、
  LLM、DH 英语陪练），时间跨度 **12-08 → 12-14**。
  （原始计数为 14，因每次事件同时写进 `item_completed/Reasoning` 与
  `response_item/reasoning` 两条记录，属同一事件的双重记账。）
- **按 turn 归属模型**：7/7 全部为 `qwen3.8-flash`；`qwen3.8-flash-test`（我方 Legion 后端）
  **0 次**。这两个 slug 在部分线程里同时出现过，因此该归因是同池对比后的结果，而非"只有一个模型"。

## 6. 归属裁决

| 侧 | 判定 | 依据 |
|---|---|---|
| Legion（我方） | **无责** | §1 后端非 Legion；§2 泄漏时进程未运行；§6 说明 freeform 支持早已具备 |
| token-router / Kiri 网关 | 无改写嫌疑 | 透传，且泄漏形态为模型自有文法而非网关注入 |
| 上游模型 `qwen3.8-flash` | **主责** | 结构化工具调用被复述成文本，长上下文/压缩边界期高发 |
| Codex 客户端 | 次责（显示） | 未过滤推理摘要通道中的协议样文本，用户可见 |
| hermes-codex-bridge | 已兜底 | `bridge/hermes/templates.py:444` `LEAK_TAGS` + `looks_like_tool_leak()`，接线于 `observer.py:270/409/611`，仅覆盖桥→微信出口 |

## 7. 可行动项

1. **走 Legion 后端**：把 Codex 模型切 `qwen3.8-flash-test`（我方 `--served-model-name`），
   Legion 的 `/v1/responses` 已产出结构化 `custom_tool_call` / `custom_tool_call_output`
   项（`src/api/openai/responses.rs`），并具备 `--undeclared-tool-calls`，不依赖上游文本协议。
2. **不要按旧挂账给 Legion 立案**：见 §8。
3. **上游侧**（非我方可控）：向 `qwen3.8-flash` 提供方反馈"结构化工具调用被复述为正文"，
   附形态与时间戳；压缩边界（262144@90%）为高发触发条件。
4. **保持桥侧过滤**，并按"部分泄漏"补强：现有 `looks_like_tool_leak()` 是整块丢弃，
   对"正文尾部粘连一段协议块"（本次实测形态）应改为切分保留前段有效文本，而非整条丢。

## 8. 旧挂账结案（runbook §433）

`AC922-bringup-runbook.md:13840` 记的"Legion Responses 面缺 freeform/custom 支持"
（2026-11-30，当时全仓检索命中 0）**已过期**：上游 `4a0b8a26`（2026-12-03
"server: freeform custom tools on /v1/responses"）已合入，且该提交
`git merge-base --is-ancestor` 判定**已包含在当前生产二进制 `bin-coinit`（c8b7865）内**。
本次审计已在 §6 确认泄漏与该能力无关，不再据此立案。
