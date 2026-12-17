# YaRN context extension - the reference stacks, our checkpoints, and Legion's two guards

A read-only survey of the RoPE-scaling code in `LLM/refs`, checked against what our checkpoints declare and
against Legion's own rope path. It ends in two loader guards that close a silent-wrong-rotation path; nothing
here changes a number for a checkpoint we run today.

## Conclusion

- **DeepSeek-V4.1-Flash's YaRN is already in Legion and matches the references.** Only the DSA indexer (the
  compressing layers) rotates with YaRN at `theta = 160000`; the main MLA rope stays native and there is no
  attention scale. That is DeepSeek's own layout, and it is what the three reference stacks do.
- **`Qwen3.8-Flash-Next` and `Qwen4-35B-A3B` declare `default`** - trained at the window we run them at, with
  nothing to extend. Adding YaRN inside a trained window only degrades them.
- **The rope operator is not the missing piece** (checked 2026-12-17): the Qwen path already calls ggml's
  `rope_multi` with the whole YaRN parameter list (`core.rs:5469`) and hands it the trivial shape, and the
  vendored `ggml-cuda/rope.cu` computes `ggml_rope_yarn_corr_dims` (`:628`) and the ramp from those parameters.
  What cannot carry a ramp are the fused fast paths (`norm_rope` and `kv_append`, which accept only the trivial
  shape), and nothing on the Qwen path reads a declaration. So honouring one is plumbing, not a kernel.
- **Two gaps, both future-extension capability, neither blocking today:** (1) nothing reads a declared scaling
  on the Qwen GGUF path, so a YaRN file there loaded at native frequencies - closed 2026-12-17 by refusing at
  load (`model/qwen35/rope_scale.rs`); (2) there is no runtime override and no `trained x factor` admission
  ceiling.
- **Two guards landed 2026-12-16.** A YaRN checkpoint that spells its config `rope_parameters`, or that names a
  scaling type other than `yarn`, now fails loudly instead of loading at plain frequencies.

## The math, in HF `_compute_yarn_parameters` terms

For rotary dimension `i` of a `d`-wide rotation (DSV4.1: `qk_rope_head_dim` = 64; qwen4exp: head_dim 256 x
`partial_rotary_factor` 0.25 = 64), base `theta`, factor `F`, trained window `N0`, `beta_fast` = 32,
`beta_slow` = 1:

```
corr(r) = d * ln(N0 / (2*pi*r)) / (2 * ln theta)     # dimension whose wavelength holds r turns in N0
low     = clamp(floor(corr(beta_fast)), 0, d-1)       # truncate = true (HF default)
high    = clamp(ceil (corr(beta_slow)), 0, d-1)
ramp(i) = clamp((i - low) / (high - low), 0, 1)       # denominator floored at 1e-3
f_i     = (1 / theta^(2i/d)) * (ramp/F + (1 - ramp))  # i in [0, d/2)
mscale  = attention_factor, HF default 0.1*ln F + 1;  multiplied into cos/sin, q and k alike
```

`i <= low` keeps absolute resolution (pure extrapolation), `i >= high` divides positions by `F` (pure
interpolation), the band between blends linearly. **The usable ceiling is `floor(N0 * F)`**: past it positions
wrap, so it belongs on the admission side, not in the kernel.

Half a YaRN is a wrong answer. The ramp and the attention scale are two separate multipliers, and the ramp
alone matches the reference only where the scale is exactly 1.0 - which is where both mscale terms are equal,
as in every config we own. `llama.cpp` folds the scale into the operator instead (`ext_factor != 0` makes
`mscale *= 1 + 0.1*ln(1/freq_scale)`), which is numerically the HF default.

### Numbers for our shapes

| Table | theta | F | N0 | low -> high | f_i / f_native at i=25 |
|---|---|---|---|---|---|
| DSV4.1 main MLA | 1e4 | - (native) | - | - | 1.0 |
| DSV4.1 indexer | 1.6e5 | 16 | 65536 | **15 -> 25** | 0.0625 (= 1/16, fully interpolated) |
| qwen pack-YaRN (spare profile) | 1e7 | 4 | 262144 | 14 -> 22 | mscale 1.1386 |

## What our checkpoints declare (probed 2026-12-16 21:2x, `config.json` / `gguf inspect`)

| Model | Window | YaRN | Notes |
|---|---|---|---|
| `DeepSeek-V4.1-Flash-1214-NVFP4` | 1048576 | `yarn`, factor 16, trained 65536 | theta 10000; `compress_rope_freq_base` 160000; 65536 x 16 = the 1M window |
| `Qwen4-35B-A3B-NVFP4` | 1048576 | `default` | trained at 1M; `partial_rotary_factor` 0.25 |
| `Qwen3.8-Flash-Next-NVFP4` (production) | 262144 | none declared | `qwen4exp`, theta 1e7, `rope.dimension_count` 64; prod runs `--ctx-size 262144` |

So no model in the fleet needs a user-facing extension switch: DSV4.1 carries YaRN inside the file, and the two
Qwen models are trained at the window we run them at.

## The reference stacks

| Repo | Entry point | Semantics | The part worth knowing |
|---|---|---|---|
| `refs/llama.cpp-v100` | `ggml_rope_yarn_corr_dims` (`ggml.c:4632`), `rope_yarn` (`ops.cpp:6256`) | scale lives in the rope operator's parameters | `freq_scale = 1/F`; the mscale reaches cos/sin only when `ext_factor != 0`; `n_ctx_orig_yarn` comes from a GGUF key. `src/llama-context.cpp:439-478` is the three-level fallback (context params, else the trained type in the file, else none) plus the DeepSeek case where `yarn_log_multiplier` carries `mscale_all_dim`. The two stacks disagree for a config declaring no mscale: HF gives 1.0, this branch gives `0.1*ln F + 1` = 1.277 at F=16. DeepSeek's own configs declare `mscale == mscale_all_dim == 1`, where they agree. |
| `refs/sushi` (dsv41 / qwen4) | `src/mrope.zig:280 Yarn` (f64), `trunk_kernels.zig:computeYarnFreqs` | HF semantics, `truncate` configurable | **Device and host share one `Yarn.invFreq`**, so the plain and interpolated tables never drift apart; mscale multiplies only the scaled family's cos/sin rows (`QkAngleSlot.mscale`); `--il-factor 2|4` reshapes at config-parse time (it clears a pinned `attention_factor` so the mscale is recomputed for the new F), `1/off/native` returns to native, and `contextWindow = floor(N0*F)` is a hard admission ceiling. |
| `refs/strata-ac922-dpv4.1-F-1017` | `ds4_model.cu:1898-1899` | DeepSeek's own `precompute_freqs_cis`, **no mscale** | `freqs_win = rope_freqs(rd, 0, rope_theta, ...)` native main table; `freqs_comp = rope_freqs(rd, orig_ctx, comp_theta, ...)` YaRN on the indexer only. |
| `refs/Strata` (mainline) | `--rope-scaling none|linear|yarn`, `--rope-scale`, `--yarn-orig-ctx`, `--yarn-ext-factor`, `--yarn-attn-factor`, `--yarn-beta-fast/slow` | the llama.cpp flag family | file keys are the default, flags override; setup derives F from target/native context. |
| `refs/Strata` `src/kernels/rope_parity.cpp` | parity assertions on a scaled table | - | At position 0 every angle is 0, so the attention scale stands naked in `cos_tab[0]`; far out the first pair must look like extrapolation and the last like interpolation; the table path and the native kernel path must answer to one and the same scaling, so a KV cache never mixes two rotations. |
| `refs/1Cat-vLLM` `tests/config/test_dflash_yarn_guard.py` | config guard | - | An extended target forces its draft to inherit the same YaRN. |

Some of these repos spell "yarn" as "il" / "ln" / "et". That is text sanitization, not a new algorithm - the
formulas above are the same ones.

## Legion today

- **Converter**: `src/hf/deepseek41.rs` reads `rope_parameters` then `rope_scaling`, accepts only `yarn`, and
  writes `rope.scaling.{type,factor,original_context_length,yarn_beta_fast,yarn_beta_slow}` plus
  `attention.compress_rope_freq_base`.
- **Graph**: `src/model/deepseek41.rs:315` gives the compressing layers `Rope::yarn(n_rot, cbase, F, orig, bf, bs)`
  and `:324` gives everything else `Rope::plain`; `:432` keeps the main rope plain. Asserted in
  `src/model/deepseek41/tests.rs:62`.
- **Ramp**: `src/model/deepseek41/ops.rs:80` (`Rope::yarn`) and `:131` (`freq`), which match sushi's f64
  reference and Strata's intermediates, floor/ceil, clamps and the 1e-3 denominator guard included. Tested for
  both bands (`src/model/deepseek41/ops/tests.rs:195`) and held across the CPU and CUDA paths at positions 1 /
  70000 / 1000000 (`src/model/deepseek41/ops/tests.rs:719-730`, tol 1e-4).
- **Attention scale**: absent. There is no `attn_factor` in the DSV4.1 rope path at all.
- **Qwen family**: `src/hf/qwen4.rs:72-84` takes theta, `partial_rotary_factor` and `mrope_section` and never
  reads the scaling type; `src/model/core.rs:5452` (`rope_params`) hardcodes `freq_scale = 1.0`,
  `ext_factor = 0.0`, `attn_factor = 1.0`, and `src/model/core/norm_rope.rs:112` (`Rope::fits`) accepts only
  that trivial shape. Pack-YaRN on a Qwen is therefore not "untested", it is not representable.
- **Drafts**: an EAGLE-3 draft that declares YaRN is refused at config parse (asserted in
  `src/spec/eagle3/config.rs:466-467`); DFlash ignores `rope_scaling` (`src/spec/dflash/model.rs`). So an
  extended target with a draft would be refused rather than mis-scaled - a problem only if we get there.

## Guards landed 2026-12-16

Both close the "silently the wrong rotation" direction. Neither touches a checkpoint that declares YaRN with
the default mscales, which is every checkpoint we own, so production is unaffected.

1. **`src/hf/deepseek41.rs` read `rope_scaling` only.** Every other arch here reads `rope_parameters` first and
   falls back (`hf/qwen35.rs:93`, `hf/qwen4.rs:73`, `hf/glm_dsa.rs:131`), because current `transformers` writes
   the newer name - a YaRN checkpoint under the new spelling would have loaded as **plain RoPE at a million
   positions**. The pair is now read in the same order, and `attention_factor(rs, factor)` (the HF rule: the
   declared factor, else the ratio of the two mscale terms) is refused unless it is 1.0, since the engine applies
   the ramp with no scale. Test: `hf/deepseek41/tests.rs::the_yarn_attention_scale_follows_the_reference`.
2. **`src/model/deepseek41.rs:311` fell back to plain RoPE for *any* declared scaling type.** A file naming
   `linear` or `llama-3` kept the trained frequencies under an extended context. Now only `yarn` extends and
   anything else is `ModelError::Unsupported`, the same discipline `hf/glm_dsa.rs:131-138` applies to a rope type
   it does not implement. Test: `model/deepseek41/tests.rs::other_rope_scaling_is_refused`.

## The Qwen guard landed 2026-12-17

Both 12-16 guards are DeepSeek-only, and the Qwen family had the same hole with nothing written against it. A
`qwen35` / `qwen35moe` / `qwen4exp` GGUF carries its rope metadata as `rope.dimension_count`,
`rope.dimension_sections` and `rope.freq_base` (`model/qwen35/mod.rs:47-58`) and nothing read a `rope.scaling.*`
key, so a pack-YaRN Qwen export loaded at **native frequencies across the window it was extended to** - the exact
failure the 12-16 guards close for DeepSeek. `model/qwen35/rope_scale.rs` now refuses it by name in `parse_next`,
the one function both `qwen35::parse` and `qwen4exp`'s `model/qwen4.rs:304` funnel through, so the whole family is
covered by one call: a declared `rope.scaling.type` other than `none`, a `factor` above 1, or the legacy
`yarn_log_multiplier` is `ModelError::Unsupported`. `none`, a factor of 1 and no keys at all stay native, which is
what every file we own asks for - probed 12-17 06:1x, the production `Qwen3.8-Flash-Next-NVFP4` GGUF carries only
those three rope keys and zero `rope.scaling` keys, as does `Qwen4-35B-A3B-GGUF`, so the guard loads every file we
run exactly as it did before it.

The HF side keeps the hole on purpose for now: `hf/qwen4.rs:73-84` reads `rope_parameters` only for `rope_theta`,
`partial_rotary_factor` and `mrope_section`, so an HF -> GGUF export of an extended Qwen needs the
`hf/deepseek41.rs` shape (read the pair, refuse what the loader cannot honour) before one is ever converted.

## If we ever extend a window (in dependency order)

1. **Feed the ramp to the rope op we already call** (rewritten 2026-12-17, cheaper than first surveyed): give
   `Hparams` the declared scaling (ext factor, attention factor, both betas, and `n_ctx_orig` as the trained
   window) and pass it at `core.rs:5469` instead of the constants. No table injection point is needed - ggml
   derives the corr band from those arguments on both the host and the device, so sushi's shared-f64-table lesson
   is satisfied by one evaluation of the factors, not of 32 frequencies. What it does cost is the fused path:
   `norm_rope::Rope::fits` (`:112`) and `RopeC::of` (`:579`, which hardcodes `freq_scale` and `attn_factor` to 1)
   reject a non-trivial shape, so a scaled Qwen runs its rope through ggml and pays the launches the fusion saved.
   That regression is why DSV4.1 carries its own ramp kernel (`model/deepseek41/ops.rs:80`); a scaled Qwen window
   wants the same treatment once the numbers say it pays.
2. **A CLI override family** (Strata's shape): `--rope-scaling none|linear|yarn`, `--rope-scale F`,
   `--rope-orig-ctx N0`, `--rope-attn-factor` (0 = the HF default `0.1*ln F + 1`), `--rope-beta-fast/slow`, with
   GGUF keys as the default and flags overriding; `none` returns to native.
3. **Admission ceiling**: `window = min(declared max_ctx, floor(N0 * F))`, refused by name at admission, so an
   over-ceiling request never produces silently wrapped positions.
4. **Salt the caches**: the effective rope-scaling fingerprint (type + factor + orig + betas) must enter the
   conv-tier / prefix-cache key. DSV4.1's K cache stores *rotated* rope dimensions, so reviving across a boot
   that changed the scaling is silent position contamination - the same family as the digest-foreign case, with
   sushi's `LoopKey{depth, digest}` as the working precedent.
5. **Write the fixtures before the implementation**: table alignment against the formulas above at f32 precision
   (DSV4.1 indexer: low 15 / high 25, `i = 0` stays 1.0, `i >= 25` is exactly native/16; qwen: low 14 / high 22,
   mscale 1.1386), plus the parity assertions from `rope_parity.cpp` that a missing mscale would fail; then a
   behaviour gate - `--rope-scaling none` bitwise against current production, and NIAH at both `N0` and `N0 * F`
   under the needledeep2 discipline (retrieve *and* answer).

## Deliberately not doing

- YaRN on the DSV4.1 or q4a3b main rope: all three references keep the main table native, so extending it is a
  bug.
- YaRN inside qfn's trained 262K: the checkpoint says `default`; interpolating inside a trained window only
  costs accuracy.
- The full `mscale_all_dim` variant space: neither model we own exercises it. Revisit on a checkpoint that
  declares `mscale_all_dim != mscale`.

## Verification (2026-12-16 22:25-22:5x, dev card only)

`bin-dsv41-yarn.new` sha `9d6ca2c707b3c496` (`--features cuda`, sm_70, pwr9), `CUDA_VISIBLE_DEVICES=3`, the six
production cards untouched:

- `cargo build --release --features cuda` - rc 0.
- `legion gguf check /data/models/LLM/DeepSeek-V4.1-Flash-1214-NVFP4 --samples 64` - `ok`, rc 0.
- `cargo test --release --features cuda --lib deepseek41` - **52 passed, 0 failed, 6 ignored** (50 before the
  two guards).
- `cargo fmt --check` - 47 diffs, the tree's pre-existing baseline, **zero** in the touched files.

Tooling note for the next edit: `rustfmt` here must run at `--edition 2024` with
`--config skip_children=true`. An `--edition 2021` run both failed to parse the let-chains in
`src/model/deepseek41.rs` and followed `mod` into `hf/deepseek41/hash.rs`, reordering an import under the wrong
style.

## The Qwen guard verified 2026-12-17

`/data/work/legion/build-yarn.sh` on the dev card, log `/data/work/legion/logs/yarn-guard-1217.log`
(2026-12-16 23:07-23:12 UTC = 07:07-07:12 CST):

- `cargo build --release --features cuda` - rc 0.
- `cargo test --release --features cuda --lib rope_scale` - **6 passed, 0 failed** (`model/qwen35/rope_scale/tests.rs`).
- `cargo test --release --features cuda --lib qwen35` - **26 passed, 0 failed** (the family band, guard included).
- `rustfmt --edition 2024 --config skip_children=true --check` on the two new files - rc 0.

Build-script lesson (the first attempt of this band failed at link, not compile): the prebuilt ggml archives in
`/data/work/legion-light-target` were made by gcc-toolset-12 and need its `libstdc++_nonshared.a`, so
`source /opt/rh/gcc-toolset-12/enable` plus **prepended** `PATH` exports are required - a script that *overwrites*
`PATH` loses the toolset's binutils and system g++ 8.5 cannot resolve `std::__throw_bad_array_new_length`.
Runtime still binds `/lib64/libstdc++.so.6` by design; only the link step needs the toolset.

---

Reference snapshot: `llama.cpp-v100`, `sushi` @ 12-11, `strata-ac922-dpv4.1-F-1017`, `Strata` mainline,
`1Cat-vLLM`. Legion at `949728f3` plus these guards.
