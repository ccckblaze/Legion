# Freeform (`custom`) tools on `/v1/responses`

## Why

Codex-class agents talk `/v1/responses` and declare patch-style tools as
OpenAI *custom* (freeform) tools: `{"type":"custom","name":"apply_patch",
"format":{"type":"text"}}`. Their calls carry a raw text payload (`input`),
not a JSON `arguments` object. Before this change `/v1/responses` rejected
such requests outright ("only tools of type `function` are supported",
`src/server/convert.rs`), so those clients had to be bridged through
`/v1/chat/completions`, losing the responses-native tool items.

## What the endpoint now accepts

| Wire item | Direction | Fields | Engine mapping |
|---|---|---|---|
| tool `{"type":"custom"}` | request | `name` required, `description` optional, `format` ignored | internal `Tool` with `parameters = {"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}`, `strict: false` |
| `custom_tool_call` | input replay | `call_id`, `name`, `input` (string; a non-string value is stringified) | assistant `tool_calls[].arguments = {"input": <text>}` |
| `custom_tool_call_output` | input replay | `call_id`, `output` (`input` accepted as an alias) | `role: tool` message |
| `custom_tool_call` | response item | `id` (`ctc_`), `call_id`, `name`, `input`, `status` | emitted when the call's `name` was declared `custom` |
| `response.custom_tool_call_input.delta` / `.done` | SSE | `item_id`, `output_index`, `delta` / `input` | replaces the two `function_call_arguments` events for custom calls |

Everything else about a call is the normal tool path: the parser does not
care about the tool kind (name matching via the declared list, plus
`--undeclared-tool-calls call` for the drift case), and greedy decoding is
unchanged — this is an envelope/mapping change, not a numeric one.

The single-property object is not decoration. This model's chat template
refuses to replay a call whose `arguments` is a plain string (`raise_exception`
on "passed as a JSON string"), and its call grammar wraps every value in a
named parameter block, so the freeform payload must ride a documented string
property end to end: declared as `input`, parsed back as `{"input": raw}` (the
string type stops the parser from JSON-coercing the body), folded into the
wire `input` on the way out, re-wrapped on the way in.

## Mapping rules

- **Input side** (`src/server/convert.rs`): a `custom` tool renders into the
  chat template as a function with one string property. A `custom_tool_call`
  becomes `ToolCall { arguments: {"input": <raw text>} }`, which the template
  replays into exactly the call shape the model produced.
- **Output side** (`src/server/routes/responses.rs`): `Base` records the
  declared custom names; `call_item` routes a finished `ToolCall` to
  `OutputItem::CustomToolCall` iff its name is in that set. `freeform_input`
  unwraps the single `input` property (and a bare JSON string scalar),
  otherwise the arguments text passes through verbatim.
- Function tools, `/v1/chat/completions` and `/v1/messages` are untouched.

## Verification

Unit tests (no CUDA needed): `src/server/convert/freeform_tests.rs` covers
declaration, both replay arms, the `input` alias, structured-input
stringification and the still-rejected third kinds; `mod tests` in
`src/server/routes/responses.rs` covers `Base::is_custom`, `call_item`
routing, the wire serialization of the item and `freeform_input`.

```sh
cargo test --release --lib -- freeform_tests routes::responses convert::
```

Adoption note: after a lane restart with this binary, Codex can point
`wire = "openai_responses"` directly at `/v1/responses` (no chat bridge).
The quality gates for a model-serving binary swap still apply (det + acc
unchanged by construction here, but the boot-archive discipline stands).

## Measured (AC922, 2026-12-03, 2-card lane `bin-ff` on :8096)

Unit tests ran CUDA-free (a `--features cuda` tree fails `enable_language(CUDA)`
under the test profile; the API layer does not need it):
**29 passed / 0 failed**, `freeform_tests` + `routes::responses` + `convert::`.

| Arm | Fixture | Result |
|---|---|---|
| declare + call | custom `apply_patch`, `tool_choice=required` | `custom_tool_call` with `id=ctc_…`, `input` = the raw patch text, no `arguments` field |
| SSE | same | `response.custom_tool_call_input.delta` / `.done` only; no `function_call_arguments` events |
| replay | call + `custom_tool_call_output` + next user turn | `completed`, model resumes — this is the turn the chat template used to refuse |
| Codex shape | lark-`format` custom tool + `defer_loading` + `include` | accepted, `input='echo hi'` |
| Codex replay | the whole `output` array back, `reasoning` items included | accepted, `completed` |
| drift | model reaches for an undeclared tool | routed to the tool channel (`function_call`), assistant text carries no call markup |

Numeric neutrality, the reason this may ride a production restart: one 5-case
greedy harness (plain en / plain zh / code / declared function tool / long
deterministic list), hashing the assembled text plus the call payloads. Identical
across two runs in one `bin-ff` boot **and** across a separate `bin-hol` boot:
`511aae3221f0e22c…`. The freeform commits touch request/response mapping only.

Known asymmetry, recorded rather than fixed: a drifted call for a tool that was
*never* declared lands on the `function_call` channel, because the kind is keyed
on the declared list. Its arguments carry whatever parameter name the model
copied from the replayed history, so the loop still closes; a client that insists
on `custom_tool_call` for every call would need the operator to declare the tool.
