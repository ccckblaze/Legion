# NVFP4 phase 4: the fused expert op (the 916 tok/s route)

Status: P0, P1 and P2 landed 2026-12-04 (see their sections); P3 numerics and the P4 arms open.
The header used to read "design only, no code yet" - kept here so the drift is visible. Owner thread: the AC922 Strata-Legion line
(runbook §460). Prerequisite: phase 3 closed (`docs/ac922-nvfp4-residency.md`), lane reset done
(2026-12-04, six cards clean), and the R1b replay confirming the pre-reset fault was lane state
and not code (queued, needs a production pause).

## 1. The number to beat

Same machine, same fixture (`eval/prefillsteps.py 32768 65536`), two cards, production quiet:

| lane | experts | 32K | 65K | path |
| --- | --- | --- | --- | --- |
| U2 | UD Q4_K_XL | 35.53 s / **916 tok/s** | 71.60 s / **910** | `moe_gemm` fused op |
| R1 | NVFP4 | 72.98 s / 446 | 148.23 s / 440 | ggml `mul_mat_id` + scale pool |

The packs hold the same bytes per weight (NVFP4 = 36 B per 64 values = 4.5 bpw = Q4_K's number),
and the NVFP4 lane is neither link- nor VRAM-bound at these steps (`prefill_link_gb_s` 30 vs the
UD lane's 70). The whole gap is which op computes the expert products. Phase 1-3 moved the
fallback chain around; only this op closes the gap.

## 2. What keeps NVFP4 out of the op today

Two independent gates, both found and line-pinned:

* the op's own type list: `supported_as`'s `ok_type` (`src/model/moe_ffn.rs:235`) accepts Q4_K,
  Q5_K, Q6_K, Q5_1, Q8_0, IQ2_XXS, IQ2_S, IQ1_M, Q2_0 (plus GLM's Maya list). NVFP4 is absent,
  and the `kquant`/`k_ok` rules assume 256-value or 32-value blocks.
* the builder says it out loud: the tiered branch gates the fused path for a scaled stack
  (`src/model/core.rs:5501` for the matvec subpaths, `src/model/core.rs:5518` for the fused op),
  because the products it builds never consult `.scale`.

The scale pool itself already exists and is row-aligned with the weights: `n_slots + n_expert`
F32 rows per kind, written beside every table upload (`src/residency/experts.rs:2134`,
`upload_scale` at `src/residency/experts.rs:481`, `scaled()` at `src/residency/experts.rs:474`).
That is the plumbing phase 4 has to reach, not invent.

## 3. Layout facts the kernel can rely on

* `GGML_TYPE_NVFP4 = 40`, `QK_NVFP4 = 64`, `QK_NVFP4_SUB = 16`:
  `block_nvfp4 { uint8_t d[4]; uint8_t qs[32]; }` - four UE4M3 scales, then 32 bytes of packed
  E2M1 values, 36 B per 64 values. A row of `n_embd = 4096` is 64 blocks = 2,304 B, so the
  op's `nb1`/`nb2` stride addressing works unchanged.
  On this pack (`qwen-nvfp4-gptq-dense`, model facts pinned below) the rows are: gate/up
  `k = 2560` -> 160 blocks x 36 B = 5,760 B, down `k = 640` -> 40 blocks = 1,440 B, per-expert
  strides 3,686,400 B / 921,600 B - all 16-byte aligned, so the `nb1`/`nb2` addressing holds;
  but *inside* a row blocks are 36 B apart, so a block start is only 4-byte aligned and the
  piece must read `u32` words, never a `uint4` at the block head.
* One NVFP4 block spans **exactly one K step** (`BK = 64`, `src/cuda/moe_gemm.cu:160`), and one
  32-value `part()` piece spans exactly two sub-blocks: `d[2v]` for values 32v..32v+15 and
  `d[2v+1]` for 32v+16..32v+31. No sub-block ever straddles a piece, and the Volta tile's k = 4
  (`mma.m8n8k4`) never straddles a sub-block either - the scale index is a shift, not a search.
* E2M1 values are `{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}` (2 significant bits) and UE4M3 has 4, so
  their product needs 6 bits of mantissa: **exact in F16**. The dequant to half2 is lossless; the
  only rounding is the activation's, and the op already takes that rounding for every type it
  supports (`xh` = x in FP16, `src/cuda/moe_gemm.cu:84`).
* Two ggml helpers carry a factor that must not be guessed: `kvalues_fp4` is the **doubled** E2M1
  grid (the table's `±12` is really ±6), and `ggml_cuda_ue4m3_to_fp32` returns the scale byte
  decoded and halved. The true value is `E2M1(nibble) x raw(byte)`, which is what the P0 piece
  computes directly from the nibble table, not through either helper.

### Pack facts (from the tensor infos on shard `-00002`, 2026-12-04)

* `n_embd = 2560`, `n_ff = 640`, 512 experts, 48 layers. Each expert FFN matrix has a companion
  **per-expert scalar** tensor: `blk.N.ffn_{gate,up,down}_exps.scale`, F32[512] - 144 of them in
  total. The fused op therefore needs **three** scale pointers, one applied per matmul, not one.

## 4. The change

### P0 - spike, kernel only, no numerics claims

Add `T_NVFP4 = 40` to the type ids and one `Piece<T_NVFP4>` next to `Piece<T_Q4_K>`
(`src/cuda/moe_gemm.cu:378`): `fetch` one `uint4` pair of nibbles plus the 4-byte scale word,
`prepare` select the sub-block byte, `part` emit two half2 words. Instantiate the existing
`gemm_kernel<TM, BN, WM, WN, T_NVFP4, GU/DOWN, M16>` shapes so `legion_moe_gemm` can return a
function for the type (`-1` today). Correctness check for the spike only: a GGUF whose experts are
NVFP4 forced through the op with the pool pointer pointed at ones, compared against the same
weights dequantized on the host. Nothing is gated on this arm; it prices the decode.

**P0 landed (commit `9fa77e6d`, 2026-12-04) and what it proved.** The piece went in beside
`Piece<T_Q4_K>`, the epilogue takes `up_scale/gate_scale/down_scale` (null = today's bits),
`launch_typed` gained the case, and `supported_as` still refuses NVFP4 - the arm is unreachable
by construction, so the production lane's bytes are untouched until P2's flag. Two facts were
settled before any kernel ran:

* **Nibble order, bit-reproducible on the CPU.** The piece's index arithmetic (byte `8s+j`:
  low nibble = value `16s+j`, high nibble = value `16s+8+j`; `part(i)` from word
  `(i>>2)*2+(i&1)` at shift `(i&2 ? 4 : 0)`, scale `d[i>>2]`) was replayed in Python against
  ggml's `dequantize_row_nvfp4` reference over 256,000 random blocks: **bitwise equal**. The
  kernel does not need to rediscover this.
* **The F16 claim is not just arithmetic.** All 16x256 E2M1 x UE4M3 products were enumerated and
  are exactly representable in F16, so `part()`'s half2 emission is lossless as §3 asserts.

The sm80 raw/frag paths gate on a whitelist (`if constexpr`), so `T_NVFP4` falls out of them as
`false`/`-1` without template-instantiation risk - the Volta tile is the only instantiation.

Compile-verified on the box (`bin-nvfuse.new`, sha256 `292edbe7…`, `RC=0` at 2026-12-04 14:08,
15m08s, tree `9fa77e6`); runtime untested by design until the P0 kernel smoke, which needs a card.

### P1 - kernel, finished

* The expert's scalars: `legion_moe_args` carries **three** `const float *` -
  `gate_scale`, `up_scale`, `down_scale` (`null` = 1.0f, today's behaviour; the epilogue shape
  landed with P0) - each indexed by the same slot the tile's weight row uses and multiplied in
  the epilogue of its own matmul, where the routing weight `w` is already applied: no extra pass,
  no extra rounding step. The pack's own `.scale` tensors (§3, pack facts) are the source; the
  Rust side has to hand over three pointers, which is P2's plumbing, not a kernel change.
* Alignment, settled: a row of `n_embd = 4096` is 64 blocks x 36 B = 2,304 B, so expert stride and
  row start stay 16-byte aligned whenever `n_embd % 256 == 0` (add that to `supported_as`). Inside a
  row the blocks are 36 B apart, so a block start is `0, 4, 8, 12 mod 16` in turn: the piece's
  16 nibble bytes must be taken as four `u32` loads, not one `uint4` (a `uint4` at a 4-mod-16 offset
  is illegal, and ggml's own NVFP4 tiles use the same 4-byte granularity). Still one 16 B and two
  4 B loads per 32-value piece, coalesced across the warp.
* Decode cost, which decides whether the parity claim holds: E2M1 is 16 values, so a `__constant__`
  or shared LUT of 16 halves plus a half2 multiply by the sub-block's UE4M3 scale gives the four
  values of `part(i)` - roughly two ops per value. Q4_K's path spends a permute, a subtract and an
  FMA per value (`KScale::put`, `src/cuda/moe_gemm.cu:355`), so the FP4 decode should be no dearer
  than the type already at 916 tok/s, and it is exact: E2M1 x UE4M3 needs 6 mantissa bits, F16 has 11.
* Keep `q8` (the int8 GEMM family) off for NVFP4 in this phase: it would need the 16-value scale
  groups folded into Q8 rows, which is a second tile chain and buys nothing on sm_70, where
  `use_mma16()` is false anyway (`src/cuda/moe_gemm.cu:1477`).

### P2 - Rust plumbing

* `ExpertRefs` gains the pool tensor (`table: None` already carries the slot map),
  `supported_as` learns the type plus a `k_ok` rule for 64-value blocks, and `core.rs:5518`'s
  `!t.scaled()` becomes `(!t.scaled() && !nvfp4_fused()) || (t.scaled() && nvfp4_fused())` behind
  one flag, so the current `mul_mat_id` shape stays reachable as the A/B control.
* The staged/streamed split keeps its meaning: with a scaled cache, staging stays off
  (`stages_entry` is gated by `scaled()`), so the op reads cached slots from VRAM and the rest over
  the link. That is exactly the trade the residency doc recorded, unchanged.

### P2 landed (commits `540d29bb..57908644`, 2026-12-04)

* `ExpertRefs` gained one field - `scale: Option<Tensor>`, the fused pool - and every other
  construction site passes `None`; the tiered branch fills it from
  `residency::experts::Tiered::scale_fused()`.
* Residency allocates the pool **only under `LEGION_NVFP4_FUSED=1`**: an off lane's VRAM plan,
  slot counts and bytes are exactly today's (the pool's ~6 KiB would otherwise be slots).
  One F32 `[n_slots | n_expert, 3]` tensor, kind order = `KINDS` = up, gate, down, written by
  the same `upload_scale` passes as the per-kind pools, so ids, weights and scalars move
  together through every table change.
* The node carries it as its last source (the nine are exactly enough with the table absent -
  `supported_as` requires it absent for a scaled stack); its bit rides `P_SHEXP`'s word as
  `SCALE_POOL = 8`, because the ffi `op_params` array is sixteen slots and index 16 was the
  first compile the box ever gave this phase (`NVP2` log 14:44: `index out of bounds`).
  The lesson is recorded rather than hidden: a new per-node flag goes into a shared word here,
  not a new slot.
* The epilogues' three pointers are filled in `cuda::args`: null without the bit (every other
  type keeps its bits), the pool's three row-blocks with it.
* The tiered branch's `ok` dropped its blunt `!t.scaled()`: with the flag off the pool is
  absent and `supported_as` turns the type away as before - one gate, not two.

### P3 - numerics

The digest moves: F16-activation products sum in a different order and precision than the current
dequant-then-`mul_mat_id` path. Expected size: bounded by what the op already accepts for Q4_K, and
measurable against the pack's own F32 reference. The gates run as for every numeric change -
`tq_parity`-style unit test of the decode (E2M1 x UE4M3 against ggml's `GGML_FP4*`/`GGML_E4M3`
helpers), det x3, KL/PPL against the current NVFP4 lane, NIAH at depth, the acc drift sentinel in
qualgate, and a cold digest that repeats across boots. A 1K-token pass does not endorse this.

### P4 - arms and acceptance

| arm | shape | reads |
| --- | --- | --- |
| R5a | fused NVFP4, streamed, 2-card fixture | 32K/65K prefill tok/s vs R1's 446/440 and U2's 916/910 |
| R5b | R5a + the pool scalar at non-unit values | digest, det, KL, NIAH |
| R5c | 4-card production shape, `LEGION_NVFP4_FUSED=0` vs `=1` | tg, PP, aggregate at 2x full window |

Pass = R5a within ~15 % of U2 at both depths with a stable digest; a pass that lands near R1 is a
fail and gets recorded as one. Fail = the op's decode is the cost, in which case the remaining
form is the fragment-order pack the QPN2 record already priced.

### R5a first attempt (2026-12-04 22:36-22:48 CST, dev cards 2/5): runs, but the number is void

Shape: `bin-shapestat` (the only binary on the box with P2 in it; `bin-hgate` and `bin-nvfuse.new`
both predate P2 and carry no `LEGION_NVFP4_FUSED`), pack
`/data/models/LLM/legion-models/Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf` (95.7 GiB across three
shards), `LEGION_NVFP4_CACHE=1 LEGION_NVFP4_FUSED=1`, own tier directory (a quantization change
re-signs every entry, so it never shares one with the UD lane).

What the boot settled, before any timing claim:

| bootfact | UD lane (production) | NVFP4 lane | reading |
| --- | --- | --- | --- |
| `expert_host_mib` | 76000 | **67350** | the pack's −11.4 % RAM, as predicted |
| `weights_mib` (CUDA0/1) | 1925 / 2640 | **2232 / 2923** | the NVFP4 checkpoint's dense part is ~300 MiB/card heavier |
| `expert_cache_mib` | 3899 / 4122 | **3599 / 3846** | and it pays for that out of the expert cache |

The engine served to the first token with no fault and no trap, so P0's Volta tile does get walked
under a real call shape and survives - that is the smoke's actual pass condition, and it is met.

**The two fixture numbers (32K 161 tok/s, 65K 160) are void and must not be quoted against the
446/440 and 916/910 anchors.** The lane was not quiet: the production boot completed **39 requests**
inside the fixture window (14:37-14:49, one every 15-20 s), and this op streams the expert corpus
from the host, so it competes for exactly the bandwidth a live agent load consumes. R5a's own row
says "production quiet"; the attempt read "production busy" and checked anyway on the strength of a
quiet 5-minute lookback. Rule for this table: **an arm whose fixture runs over ten minutes has to
take the lane for the whole window (stop the process, do not re-listen on its port); a quiet
lookback only licenses a short arm.**

A second shape note, which R5c resolves rather than this one: cards 2 and 5 sit on different nodes
(node0 and node8), so the boot logs `expert peer fetch: no other stage GPU on this GPU's node`
twice and `--expert-peer-fetch` - adopted on the strength of same-node C2C pairs - idles here. Every
absolute prefill rate this 2-card dev lane prints is therefore systematically pessimistic; the
anchor comparison belongs on the 4-card production shape, and this lane is for "does it run, and does
the plan hold".

## 5. Lineage note (do not build this from the PR branch)

The upstream-PR branch (`Legion`/`conv-tier-pr`, server `legion-src-ct`) and the AC922 production line
(`legion-src-tier`/`bump-20261202d`, which is what `build-p9.sh` makes `bin-hgate` from) diverged at
upstream `0d7ee416` - 414 commits one way, 26 the other. Phase 4 belongs to the production line; a
binary built from the PR branch is not comparable with production and `bin-ctmirror` was discarded
for exactly that reason (runbook §460.5).

## 6. Budget and discipline

P0/P1/P2 need one card pair and no production pause for the compile and the smoke; the fixture arms
(R5a-c) need the lane quiet, and staged geometry (`LEGION_NVFP4_STAGE=1`) never runs beside live
production - the 2026-12-04 incident (runbook §460) put that in the rules. Rollback is one flag off.
