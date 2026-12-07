# Cat-vLLM PR #1747 (fragment-order NVFP4 MoE) - cross-check notes, 2026-12-07

## Provenance

- 1Cat-vLLM `main` (local refs clone `refs/1Cat-vLLM`), PR #1747 merged 12-06
  (`b6a8328e7a`, +31.8K lines / 51 files). README evidence: AC922-class
  4x16GB/4x32GB V100 on POWER9, TP4, windows <=28K, C1-C8, "sub-6 ms" per
  DFlash2-7 speculative round (8 tokens), NOT a per-token floor.
- Kernels: `csrc/sm70_turbomind/ops/skinny_moe_qpn_sm70.cu` (MIT, taken from
  `dnv2003/v100-skinny` = our `refs/v100-skinny`, grouped-MoE + MXFP4 scale
  mode added by contributors). Permute:
  `vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py`
  (`qpn_prepack`, `process_weights_after_loading`).

## Verified facts (read from source, 10:1x local)

- Header: "Weights are prepacked once at load into mma.m8n8k4 fragment order
  ([tile N/32][group K/16][lane 32] x 8B codes, one scale byte per lane and
  scale group)". `qpn_prepack` is a **pure permutation**: same total bytes
  (codes 256 B + scales 32 B per 512 values = 0.5625 B/value, identical to
  `block_nvfp4`'s 36 B/64 values), codes and scales emitted as two flat
  contiguous buffers. Lane column map:
  `col = ((lane>>2)&3)*8 + (lane&3) + ((lane&16)>0)*4`.
- Scale modes in this file: `SCALE_NVFP4_FP8_16` and `SCALE_MXFP4_E8M0_32`
  (**correction** to the side-session brief: not "FP8_BLOCK_128"). MXFP4 path
  additionally folds e4m3 scales to E8M0 (`rebase_e8m0_for_fp16`); the NVFP4
  path keeps fp8-e4m3 bytes and needs no fold.
- Difference vs our land-point-1 note: they keep **separate code/scale
  buffers**, not a 288 B interleaved stride. Either is fine for us; separate
  buffers simplify our `SLOT_COPY_DIRECT`-style whole-slot ingest (two memcpys).

## What this changes in our ledger

1. **Land-point 1 has a live upstream precedent** (in-place prepack at load,
   no second pack file). Our earlier "fragment-order = weekly bet, no
   surviving example" is upgraded to "port with a reference implementation":
   kernel + python permute are MIT and on-disk here.
2. **Scope stays honest**: #1747 proves the *compute* side on Volta
   (expert-product at full VRAM residency). It does not address our
   *delivery* side (host-tier expert streaming, `lend` rider window, deep
   prefill gather OOM on CUDA3). Sister-line's serve failure (unpermuted
   pack, scattered 8B lane reads) is exactly what prepacking fixes; their
   "must not present kernel gains as serving speedup" caveat still applies
   until we measure the window split on our box.

## Decisions (this thread, 2026-12-07)

- Route 1 (口径对照): done here; this file is the deliverable.
- Route 2 (reopen QPN/permute eval): accepted **with gate** - first run our
  own window decomposition (Legion `host time per step` + decode_model_gb_s
  already in boot logs) to confirm the 61% expert-product share on THIS box;
  only then a dev prototype of the load-time prepack into Legion's NVFP4 host
  arena, bit-parity + divprobe + NIAH chain. No upgrade if the gate fails.
- Route 3 (DFlash2-7 form: block=8/7 drafts/draft-KV fp16): config-shape
  reference only, for the no-loop control arms; Legion's looped core still
  refuses spec-verify, so this waits on the slot-remap line. Deferred.
- Route 4 (Volta QSA multi-row scoring, `qsa_indexer`): read only after the
  layer-2 rotation-window fix, when we need >2 rows per window. Deferred.
- Route 5: no action, agreed.

Not GPU work; no interference with the phase3 chain running on 0/1/3/4.
