# DeepSeek-V4.1-Flash-1214-NVFP4: safetensors compatibility audit (2026-12-16)

Target: `LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4` (48 shards, 399.51 GiB,
ModelScope mirror). Question: can Legion's `deepseek41` loader take this
checkpoint, and at what cost on AC922 (4/6x V100, sm_70)?

## Checkpoint layout (parsed from shard 3/7 headers)

| Group | Tensors | Format | vs our expectations |
| --- | --- | --- | --- |
| Routed experts (40 layers x 384 E x w1/w2/w3) | `layers.L.ffn.experts.E.w{1,2,3}.weight` | U8 = two E2M1 nibbles per byte, `[rows, k/2]` | codes unchanged from MXFP4 |
| | `.weight_scale` | F8_E4M3, one per 16 values: `[rows, k/16]` | NVFP4 1x16, not MXFP4 1x32 |
| | `.weight_scale_2` | F32 scalar (per tensor) | NVFP4 second-level scale |
| | `.input_scale` | F32 = 1.0 | W4A16, activations stay fp16/fp32 |
| Attention / shared / dense | `qkv_proj`, `o_proj`, `gate`, dense FFN | F8_E4M3 + F8_E8M0 per 32x32 | matches `deepseek41.rs::linear()` as-is |
| Engram (layers 1, 14) | `engram.embed` + `.scale`, `q_weight`, `k_weight`, `wkv` + `.scale` | in shards 47/48 (not yet landed) | dtype TBD; ours assumes MXFP4 rows + E8M0 |
| MTP/dspark | separate 7.9 GB draft weights (unsloth GGUF has them) | n/a | `--spec-draft-head-type auto` |

## Scale-fold verification: NVFP4 -> MXFP4 is lossless here

MXFP4 (our I8+per-32 E8M0 path) can represent this NVFP4 set exactly iff, per
32-value block: the two adjacent 16-block E4M3 scales are equal, and their
value times `weight_scale_2` is an exact power of two inside the E8M0 window
[2^-126, 2^127]. Measured on shards 00003/00005/00007 with
`/tmp/dsv41_nvfp4_check.py` (8->32 tensors sampled per shape, all rows, stride-2
pairing on the `[rows, k/16]` scale):

```
groups=29,491,200  unequal=0  nonpow2=0  zero_scale=0  window_fail=0  gs_bad=0
verdict=LOSSLESS_FOLD_OK
```

So the E2M1 nibble stream can be **copied unchanged** and the scales
regenerated as E8M0 per 32 (no requantization, no error). Byte cost: codes
`k/2` B + scales `k/32` B = 0.53125 B/value, marginally **smaller** than NVFP4's
0.5625 B/value; versus our existing MXFP4 checkpoint arithmetic the expert set
is ~284.8 GiB (NVFP4 as shipped) / ~269.0 GiB after fold is not applicable —
both encodings land within ~1% of each other; RAM 533 GiB covers host-tier
streaming either way, vision tower is not loaded.

## Loader plan (decision: route A)

**Route A — native safetensors, add an NVFP4 branch to `src/hf/deepseek41.rs`:**

1. Expert arm: accept `(U8, F8_E4M3 [rows,k/16], F32 scalar)` in
   `mxfp4_rows()` alongside the current `(U8, F8_E8M0 [rows,k/32])`. Per 32
   block: read the two E4M3 scale bytes, assert equality + power-of-two +
   window (same predicate as the audit script; a violation is a hard error, not
   a silent requant), emit `E8M0(byte_exp + log2(gs))`. This is the same
   fold idea as `src/hf/nemotron_h.rs::stack_nvfp4` / `src/hf/nvfp4.rs`
   (`repack_nvfp4`), but targeting the MXFP4 ggml type instead of a Blackwell
   A4 stack — sm_70 has no FP4 MMA, and our fused `nvfp4_a4` path is sm120.
2. Engram arm: decide when shards 47/48 land — if `engram.embed` ships NVFP4,
   reuse the fold from (1); if it ships MXFP4/F8E4M3+E8M0, `engram_table()`
   may already accept it.
3. `src/model/deepseek41.rs` (runtime) untouched: it sees MXFP4 rows only.

**Route B — unsloth UD GGUF first** (Q8_0 479 G / UD-Q4_K_XL shards, dspark,
mmproj ready): fastest text-path bring-up, but GGUF quantization is lossy
relative to the fp4 codes and it does not exercise the NVFP4 fold we need for
production weights. Keep B as a cross-check fixture only.

## Speed honesty (sm_70)

No native FP4 MMA: dequant-on-load, fp16 matmul. NVFP4 buys capacity
(RAM/host-tier bytes), not decode tg — the Q4A3B ledger applies verbatim. Do
not expect a tg delta vs the MXFP4 checkpoint; expect a ~1% byte delta and a
boot-time fold pass (single linear sweep over 285 GiB of scale bytes,
minutes, amortizable into warm-up).

## Gates (non-bitwise change of source, same numeric target)

The fold is bit-exact by construction (asserted above), so once loaded the
kernel path is identical to MXFP4. Validation: per-tensor fold-parity unit
test (synthetic NVFP4 pair scales -> expected E8M0), det three-run on a real
serve once weights finish downloading, quant_quality + divprobe + NIAH as
model-change discipline. 1K-token segments may not endorse this.

## Status

- [x] Layout parsed; 1x16-vs-1x32 discrepancy confirmed as the only expert-side delta
- [x] Lossless fold verified on 29.49 M sampled groups (3 shards)
- [ ] Shards 47/48 (engram dtypes) — download at 33/400 GiB as of 10:59
- [ ] `mxfp4_rows()` NVFP4 arm (coding task, small)
- [ ] Fold-parity unit test
- [ ] Serve smoke once complete
