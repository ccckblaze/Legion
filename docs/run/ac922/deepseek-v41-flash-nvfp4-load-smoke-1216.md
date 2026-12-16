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
  bandwidth-vs-compute question, not a type problem). **Superseded by
  "Route C" below: both gaps are closed at the loader, no new kernel.**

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

## Route C (19:50): the checkpoint loads as BF16 dense + NVFP4 experts

bin `13a1c15b`, `gguf check <checkpoint> --samples 64` → **`ok`, CHECK-RC=0**:
`types: bf16 395, f32 609, i32 1, i64 3, mxfp4 2, nvfp4 120`, 1010 tensors
checked, and every refusal list (missing / wrong shape / experts the fused op
does not take / block-scale dense / Engram problems / CUDA-untaken / unread)
empty. The two gaps the 15:48 round left open are closed inside the loader.

### Two corrections to the record above

1. **The fold was exact all along.** `weight_scale_2` is
   `1.22070312e-4` = **2^-13**, a power of two, and in model-00003 the two E4M3
   sub-scale bytes of every 32-block are equal in **184320/184320** pairs.
   `nvfp4_scale_to_e8m0` already folds `scale * scale2` into one E8M0 byte, so
   the MXFP4 fold loses nothing — the "scale2 != 1, therefore no fold" reading
   in the 15:48 note was wrong.
2. **That was never the blocker.** No expert op reads `MXFP4`: `grep MXFP4` is
   empty in `src/model/moe_ffn.rs`, `src/cuda/moe_gemm.cu` and
   `src/model/core/expert_mv.rs`; the type appears only in the loader, its
   tests and the check. Those experts can be *described* and never *run*.

### What the loader does now

- **Routed experts → the NVFP4 stack** (`experts()` hands the NVFP4 arm to
  `nemotron_h::stack_nvfp4`): codes repacked into ggml's NVFP4 blocks exactly
  as the converter does, and, because `weight_scale_2` is not 1, the
  per-expert scalars emitted as the F32 `<w>.scale` the fused pool is built
  from. That is the same shape the released Flash-Next GGUFs ship and the
  CUDA fused op already takes in production, so nothing new has to be written.
  Density is unchanged (36 B per 64 values = 0.5625 B/value), so slot sizes,
  cache budgets and the direct whole-block copies all hold. `fold_nvfp4` stays
  for the audit tests; the loader no longer calls it.
- **Dense FP8 → BF16 at load** (`dequant_dense_fp8`) instead of opening a new
  32x32 block-FP8 dense matmul: an E4M3 value carries at most 4 significant
  bits and the block scale is a power of two, so every product is a BF16 value
  — exact, not a requantization. 330 dense weights (attn, shared expert, dense
  FFN) now reach the matmuls that exist. Cost is host bytes: ~6.6 GB of codes
  becomes ~13 GB of BF16, converted row-parallel (`QUANT_THREADS`).
  `block_fp8` remains only as the refusal for a GGUF that still ships the
  block-scaled `I8` form.
- `check.rs` describes the pool the op is handed: for a scaled NVFP4 stack the
  fused `[n_expert, 3]` F32 pool (the tiered side builds it at load from the
  three F32 `[n_expert]` vectors in the file), and those vectors count as read
  with the experts.

### Crash on the way (root cause, fixed)

`gguf check` aborted 3 s in: `ggml.c:1825: GGML_ASSERT(obj_new) failed`.
`check_experts` built its descriptors in `Context::new(3, 0)` — room for three
tensor objects — and the fused pool is a fourth, so `ggml_new_object` returned
NULL. Now `Context::new(4, 0)`. Not a data problem.

### Gates after load (re-opened)

Serve smoke is a **capacity** question now, not a code question: the experts
alone are ~305 GB of NVFP4 host arena plus ~13 GB of BF16 dense, so booting it
takes the machine's RAM, which the running production lane holds. It needs a
production handoff window (4+ cards, other port, and the RAM the lane frees).
Then: det three-run (non-bitwise vs the released GGUF: different producer),
quant_quality, divprobe, NIAH needledeep2. 1K-token segments may not endorse.
