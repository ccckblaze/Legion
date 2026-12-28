# QFN GSQ-RCO IQ3_S — 2xV100-32GB dev lane (GPU 3,4)

Lane added on request so the GSQ-RCO ablated GGUF can be driven outside the
6-GPU production box. Everything here is dev-only: GPUs 3/4 never join the
production islands, and the two cards have NVLink between themselves (no C2C
to the inner island, no P2P across islands — that combination panics).

## Identity

- Model: `/data/models/LLM/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf`
  (2 shards, 83.9 GB total; `general.architecture=qwen4exp`, 48 layers,
  512 experts x top-10, ctx 262144, head 24/2, head_dim 256, SSM +
  hyper_connection + indexer — same architecture and same code path as
  production QFN).
- Binary: `/data/work/legion/bin-1229c/legion` (upstream `main` build).
- Launcher: `/data/work/legion/gsq-lane.sh start|stop`.
- Endpoint: `http://<host>:8150/v1/chat/completions`, bound `0.0.0.0`.
- Keys: API key and admin key are the same value
  `sk-lm-dev1229:QfnGsqRcoAbl0001`. `--admin-key` was added to the launcher on
  2026-12-29 so `/v1/stats`, `/v1/stats/stream`, `/v1/stats/history` and the
  web UI answer remote callers; without it those routes are localhost-only.
  Verified after restart: with key 200, without key 401, remote 200.
- Cold-start to HEALTH: ~60 s.
- Log: `/data/work/legion/logs/gsq-lane-ml<N>-<MMDD-HHMMSS>.log`.
- Conv disk: `/data/work/legion/convgdq` (`--conv-disk-gib 64`).

## argv

Baseline is the production QFN argv minus the NVFP4-only flags, plus
`--moe-low-bit`:

```
--pipeline-groups 2 --gpus 2 --experts cache --max-seqs 8
--ctx-size 131072 --kv-cache-tokens 131072 --kv-host-tokens 655360
--qsa-attn-chain --qsa-scores-tc --ple-ops
--weights-fp16 load --weights-fp16-gates --hc-fuse
--long-dataflow --long-dataflow-peer --expert-heat-pass-cap 1 --expert-peer-fetch
--paged-piece-shadow --prefill-staging true
--long-batch-tokens 16384 --long-pipeline-micro 3072
--long-lent-step-cap 16384 --long-alone-tokens 32768
--prefix-cache-states 8 --prefix-cache-interval 8192
--spec mtp --spec-draft mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
--spec-k 2 --spec-max-rows 63 --spec-max-batch 2
--prefill-slots 2 --default-max-tokens 32768
--cache-type-k q8_0 --cache-type-v q8_0 --max-batch-tokens 4096
--moe-low-bit
--expert-profile /data/work/expert-profile-legion.bin
```

Dropped relative to production: `--nvfp4-cache`, `--nvfp4-stage` (NVFP4 path
only). Env switches in the launcher: `MOELOW=1|0` (default 1) toggles
`--moe-low-bit`, `KVMOD` injects extra KV flags for one-off arms.

## `--moe-low-bit` A/B (the reason it is on by default)

Same salt per arm, conv-disk cleared between arms, cold window 6224 prompt
tokens + 128 generated.

| arm | single-stream wall | 4 concurrent wall | aggregate decode tok/s |
|---|---|---|---|
| `--moe-low-bit` on | 6.5 s | 17.9 s | 28.6 |
| off | 11.9 s (+83 %) | 38.6 s (+116 %) | 13.26 |

On is the shipped configuration for this lane.

## Smoke results

- Greedy Chinese reply: correct.
- `stream:true` emits chunks.
- Deep window 48388 tokens: wall 21.2 s (~2.3K tok/s prefill).
- Expert cache: 47.7 GiB / 24659 slots, all 512 experts resident per layer,
  `hit_rate` 0.99994. IQ3_S fits the whole expert table in VRAM, unlike the
  NVFP4 path which streams.
- Warm replay (cached=15360): single-stream decode 69.8-70.2 tok/s.

## Usage note — thinking is on by default

With thinking enabled and a small `max_tokens`, `message.content` comes back
empty because the budget is consumed by `reasoning_content`. Two ways to
disable thinking, both verified:

- `"chat_template_kwargs": {"enable_thinking": false}` -> clean `content`,
  empty `reasoning_content` (preferred).
- `"thinking": {"type": "disabled"}` -> still emits `reasoning_content`.

The same applies to `/v1/responses`: a small `max_output_tokens` truncates inside
the thinking section and the response comes back `status: incomplete`,
`incomplete_details.reason: max_output_tokens`, empty text (verified 2026-12-29).
`reasoning_effort` is not implemented on this route (the field is parsed and
ignored). Budget for the thinking block (a few hundred tokens for a short
question), or send `"chat_template_kwargs": {"enable_thinking": false}` in the
chat call and an equivalent instruction for Responses input.

```bash
curl -s http://<host>:8150/v1/chat/completions \
  -H "Authorization: Bearer sk-lm-dev1229:QfnGsqRcoAbl0001" \
  -H "Content-Type: application/json" \
  -d '{"model":"qfn-gsq","messages":[{"role":"user","content":"hello"}],
       "max_tokens":64,"temperature":0,
       "chat_template_kwargs":{"enable_thinking":false}}'
```
