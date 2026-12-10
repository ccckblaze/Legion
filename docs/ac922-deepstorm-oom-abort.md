# Deep-storm SIGABRT: CUDA VMM pool growth on an exhausted card (2026-12-10)

## TL;DR

Four crashes (b245 x3 on Dec-9, bin-bump1210 on Dec-10 09:47) share one signature: a deep
cold-prefill storm drives a ggml graph/pool allocation of 0.8-1.7 GiB on a card whose
runtime free VRAM is below the request; the CUDA backend pool's `alloc()`
(`third_party/ggml/src/ggml-cuda/ggml-cuda.cu:627`, `cuMemCreate` under `CU_CHECK`) fails
hard, `ggml_cuda_error` -> `GGML_ABORT` -> SIGABRT with no Rust panic text. VRAM budget
defect, not a regression introduced by the Dec-10 bump.

## Timeline (Dec-10, CST)

- 02:02:13 boot of bin-bump1210 on cards 0,1,3,4 (:8090).
- 02:02:57 memory plan: CUDA1/2/3 `free_mib` 1371/1367/1369, `compute_mib` 122; CUDA0
  `free_mib` 2029. Expert cache took the prompt-step room
  (`expert cache takes the prompt steps' compute room`, i.e.
  `--expert-cache-fill-prompt-room`, default ON for V100/AC922).
- 08:13:17 first pressure signal, survived: `ggml_gallocr_reserve_n_impl` fails for a
  346,594,304-byte buffer on CUDA3 -> soft reject (`formed=0`, rows=1 decode continues).
- 09:47:02 `expert cache restored, refilling` + two queued admissions land in the log:
  `prompt=223024 queue_ms=141397` and `prompt=79456`.
- 09:47:08 reserve fails twice (843,631,360 B on CUDA3), then a direct pool growth
  `cuMemCreate` aborts (`CUDA error: out of memory`, ggml-cuda.cu:627 -> :109).
- 09:47:10 systemd-coredump: pid 566582 (bin-bump1210) dumped core, signal 6,
  `COREFILE=none` (core-size limits). 09:47:22 LANE-ALARM.
- 10:51 rollback boot of bin-unstgfit (memory plan identical -> same exposure).

## Why the boot-time reserve does not protect

`--expert-cache-reserve-mib` defaults to `CACHE_RESERVE = 1 GiB`
(`src/residency/mod.rs:257`) and is measured against the **measured decode-step** compute
buffer (122 MiB on CUDA1-3), not against prompt-step shapes: a 223K cold admission needs an
843 MiB buffer on its stage. Meanwhile `free_mib=1369` at boot is optimistic: the ggml-cuda
VMM pool grows monotonically (`alloc()` never shrinks `pool_size`), so hours of shape churn
ratchets real free down; at 09:47 the request exceeded what was left, and unlike
`ggml_gallocr_reserve` (returns false) the pool growth has **no soft path** - `CU_CHECK`
aborts the process.

Cross-check: the three b245 crashes (Dec-9 02:17/02:24/02:33, q4a3b 1M test lane, 261K
prompts) end with the same `CUDA error: out of memory` + `ggml-cuda.cu:109` and the same
"refilling + admission waited" precursor. Same defect, older binary.

## Unresolved side observation

Each crash log tail contains a gdb attach/detach block (`[New LWP ...]`,
`No symbol "frame"`, `[Inferior 1 (process N) detached]`) written into the boot log itself.
No script in /data/work or lane.sh invokes gdb; the engine has no built-in crash handler.
Most likely an external session attached at death time. The block appears *after* the CUDA
error lines in the Dec-10 log, so the abort precedes the attach - the attach is a
bystander, not the killer.

## Mitigation (dev-validated on cards 2,5 this boot)

1. **Immediate, config-only**: `--expert-cache-reserve-mib 2048`. Costs ~1 GiB of expert
   cache per card, buys +1024 MiB `free_mib` per card (measured on the 2-card dev shape:
   2345/2449 vs ~1345/1449 baseline). Expert-cache content changes => not a
   bitwise-preserving knob; run det x3 + acc + needledeep before production.
2. **Upstream fix to watch**: author branch `836-share-bufs` (eelgaev, Dec-6, not yet in
   main) - "a lane that fails to grow drops both shared prompt buffers" + "cap the kept
   prompt graphs when the shared buffers go". Reduces the prompt-graph buffer ratchet, but
   does not remove the hard `CU_CHECK` abort in `alloc()`.
3. **Structural (legion fork, second-dev candidate)**: give the VMM pool growth a soft
   failure path (return null on `cuMemCreate` OOM; callers already survive a false from
   `ggml_gallocr_reserve`), turning this crash class into a rejected window instead of an
   abort.

## Repro recipe

`eval/coldstorm.py` scaled above the resident-window budget with >=1 prompt >=220K on the
4-card shape (or the 261K arms of the q4a3b lane) against a boot with the default reserve;
watch `nvidia-smi` free on the last stage's card before the storm. The crash needs the
ratchet (hours of mixed-shape traffic), so a fresh boot may not reproduce - the reserve
knob's plan diff is the cheaper proof.

## Update (12:47, live storm under the fixed boot)

- 3x210K + 1x227K deep streams arrived concurrently (user's agent fan-out). The boot held:
  zero `cudaMalloc failed`/`CUDA error` lines. The reserve knob did what it is for.
- Expert-cache `hit_rate` went to 0.0 during the storm on THIS boot - and the identical
  collapse is in the pre-crash boot's 09:41-09:46 window at FULL cache size, minutes before
  its OOM. So the collapse is the pre-existing multi-row deep-window disease (lend/refill +
  rider steps), not the knob. Aggregate during storm measured ~31 tok/s over 4 deep streams
  = no compounding (one stream alone: 28-31). This is the layer-2 rotation-window target,
  unchanged by the crash fix.
