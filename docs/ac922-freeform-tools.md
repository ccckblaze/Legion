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

Repeatability: the same harness was run again after a second, separate
`bin-ff` boot. Three boots total — two `bin-ff`, one `bin-hol` — one digest.

## Pointing a client at it

`wire = "openai_responses"` is what makes a client use `/v1/responses` instead of
the chat bridge; before these commits that combination failed at tool declaration
and the bridge existed to hide it. In `~/.codex/config.toml`:

```toml
[model_providers.legion]
name = "Legion on AC922"
base_url = "http://127.0.0.1:8090/v1"   # or the VLAN address of the box
env_key = "LEGION_API_KEY"
wire = "openai_responses"

[profiles.legion]
model = "qwen3.8-flash-next-test"
model_provider = "legion"
```

Then `export LEGION_API_KEY=sk-lm-…` and `codex --profile legion`. A remote Mac
reaches the box through the existing tunnel; nothing new has to be exposed, the
lane already listens on `0.0.0.0:8090` behind the key.

One-call check that the envelope is live on a given port:

```sh
curl -s -H "authorization: Bearer $LEGION_API_KEY" -H content-type:application/json \
  -d '{"model":"qwen3.8-flash-next-test","tool_choice":"required","max_output_tokens":96,
       "input":"Call the exec tool to run `uname -r`. No prose.",
       "tools":[{"type":"custom","name":"exec","format":{"type":"text"}}]}' \
  http://127.0.0.1:8090/v1/responses | python3 -c 'import json,sys; d=json.load(sys.stdin);
  o=d.get("output"); print("REJECTED "+json.dumps(d.get("error",d))[:160] if o is None else
  ([i["type"] for i in o], [i.get("input") for i in o if i["type"]=="custom_tool_call"]))'
```

On the freeform binary it prints `['reasoning', 'message', 'custom_tool_call']` and
the raw command text — measured on the 2-card lane, `['uname -r']`. A pre-freeform
binary answers 400 with
``{"error":{"message":"only tools of type `function` are supported","param":"tools[0]"}}``,
which is the whole of the old failure and the reason the chat bridge exists.

## Promoted

2026-12-03 01:12 CST the 4-card production lane (`0,1,3,4`, :8090) restarted onto
`/data/work/legion/bin-ff` (`cd8706fffcfc…`), with `bin-hol` left in place as the
rollback target and `lane.env` carrying a dated override. The standing gate came
back green on that boot:

| Check | Result |
|---|---|
| provenance | running exe digest == the `LEGION_BIN` in `lane.env` |
| determinism | 3/3 runs `det_same`, six fixtures per run, identical shas |
| accuracy | 6/6 on each det pass |
| vision | 3/3 correct, one digest (the mmproj rides the same binary) |
| drift | `drifted.no_leak` PASS, `declared.still_works` PASS |
| cold tier | 19,603 blocks / 91 states, 0 missing, 0 foreign, 0 stranded |
| log hygiene | `warnerr=0`, boot archived as `20261202T171708-4c-…` |
| envelope | `custom_tool_call` with `input='uname -r'` on :8090 |

The neutrality digest `511aae3221f0e22c…` reproduced a fourth and fifth time inside
this production boot, so it now spans two binaries, four boots, five runs. Rollback
is `bash /data/work/ff-promote.sh rollback` (drops the override, restarts onto
`bin-hol`, and expects the check above to print REJECTED).
