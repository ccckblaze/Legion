# DeepSeek-V4.1-Flash NVFP4 load smoke — 2026-12-16

## What the loader now does (branch f62053a + patch, bin-dsv41.new
## sha 336c37e13adf9ce105db5cad0a1e35063d48328bc8a0e5a2d027030fb8669fe7, 15:48)

- Routed experts: the `Dtype::U8` + `<src>.weight_scale` entry in `experts()`
  ([`src/hf/deepseek41.rs`]) folds every NVFP4 32-block into an MXFP4 E8M0
  ([`fold_nvfp4`]), hard error on any block outside the audited lossless case.
  Verified on 29.49 M sampled groups across shards 3/5/7 (unequal/nonpow2/zero/
  window/gs_bad all zero), unit-tested (`nvfp4_scale_fold_table`,
  `nvfp4_fold_keeps_every_value`), remote `cargo test --lib deepseek41`: 49/49.
- Engram tables: `engram_table()` takes the U8 arm as native MXFP4
  (`repack_mxfp4`, no fold — hf_quant_config says `engram_embed_quant: mxfp4`,
  head_dim 256, E8M0 per 32). The wkv projection rides `linear()`'s existing
  32x32 block-FP8 arm.
- Engram row reads: `Recipe::Computed` tables now read windowed by rows.
  `Synthetic` carries an `Mxfp4Table{codes, scales, dim}` per table name
  (`src/gguf/synth.rs`); `model/deepseek41/check.rs::read` takes the row-window
  arm for a positioned whole-row read (`repack_mxfp4` over just those rows)
  instead of the whole-table compute per read. Without it the check died on
  `reading row 5702652: failed to fill whole buffer`.

## Fold probe bugfix (this round)

`src/hf/deepseek41.rs::experts()` probed the NVFP4 arm as
`"{src}.weight.weight_scale"` (a double `.weight`); the checkpoint names are
`{src}.weight_scale`. Fixed to `b.has(&format!("{}.weight_scale", srcs[0]))`.
After this, `gguf check` folds every routed expert and the sweep gate passes:
`nvfp4_fold_sweep_real_checkpoint` — 46080 experts (384E x 40L x 3) fold
cleanly, 275400 MiB of MXFP4, 569 s (`/data/work/legion/logs/dsv41-sweep.log`,
SWEEP-RC=0).

## gguf check status (bin 336c37e1, --samples 64)

- Engram (2): tables read, 3072 rows of 64 tokens hashed/dequantized, all
  finite, max |x| 6 — **no Engram problems**. The row-window reads work.
- missing / wrong shape / block-scale refusals for names: empty.
- Two lists keep `ok()` false, both of them runtime gates the safetensors
  checkpoint trips as shipped (the module doc's own "not yet" line):
  - `experts the fused expert op does not take (40)`: every layer's MXFP4
    expert stack. No MXFP4 expert kernel exists in `moe_ffn`/CUDA on this
    branch or on upstream main (checked 4985ba5..a889d28).
  - `dense FP8 weights with block scales, which no matmul takes yet (330)`:
    the 32x32-scaled dense E4M3 weights (attn/shared/dense FFN). The parse
    refuses them (`block_fp8`). Upstream main grew `src/model/fp8_block.rs` +
    `src/cuda/fp8_block.cu`, but that is the **expert** matmul of 128x128
    tiles for the MTP head — not this dense path.
- Verdict: the **data/loader verification line is complete and green** (fold
  parity, sweep, row reads). `serve --model <safetensors>` is gated by the
  two runtime gaps above; a no-GPU "parse refuses" smoke would fail by
  design, so it is out. Next paths: (a) unsloth UD GGUF cross-check fixture
  (Route B), or (b) open the dense 32x32 arm on the `fp8_block.cu` pattern
  and decide the MXFP4 expert execution (dequant-on-load to a kernel-taken
  type vs a new MXFP4 GEMV — sm_70 has no FP4 MMA either way, so it is a
  bandwidth-vs-compute question, not a type problem).

## Density note (settles the "no second pack copy" argument)

`block_nvfp4` = 4 B E4M3 + 32 B codes = 36 B per 64 values; `block_mxfp4` =
17 B per 32 = 34 B per 64. The fold's output is ~5.9 % *smaller* than the
input, and the MXFP4 GGML tensor is what the fused host op and the slot tier
already read — no separate re-quantized file, no extra RAM copy (the earlier
"65+65 GiB" estimate double-counted; only the transient per-tensor Vec applies).

## Memory shape at load (host, 533 GiB / 311 GiB available)

- Expert stacks: chunked — the `Computed` closures run per
  `{w1,w3,w2}_stack` and free between (~7.3 GiB peak).
- Engram layer 1: one whole-tensor Vec of 25.3 GiB, then layer 14's 25.4 GiB
  (the two never overlap within one tensor either; `rows` is 384 M, not 768 M).
  Peak ≈ 33 GiB transient. Acceptable once per boot; the chunked companion
  route stays open if it ever hurts.

## Smoke procedure (no GPU, pure loader path)

`bin-dsv41.new serve --model <checkpoint dir>` boot, read the parse line,
stop before the first step; any fold failure must name the tensor, group and
both scale bytes. (Serve smoke itself waits for shard 48, 12:2x at 47/48.)

## Gates after load

det three-run (non-bitwise vs released GGUF: different producer), quant_quality,
divprobe, NIAH needledeep2. 1K-token segments may not endorse.
