# Vision GPU tower acceptance (bump1217, 2026-12-17)

Gate: `tests/vision_cosine.rs` (external, `--ignored`; needs a GPU and the
Strata-era reference dumps). Reference format `SVE1`: 20-byte header
(magic, u32 x4; field3=25 merge, field4=n_rows=350, field5=0x0a00 offset,
field6... actually bytes 16..20 = n_embd 2560 per `read_reference`), then
f32 little-endian rows. Reference dir `/data/models/LLM/vision-test/`,
`invoice.bin -> emb1.bin` (the nine variants md5-collapse to one file plus
emb-bf16/emb-faoff; emb1 == emb-t32 == the winning variant).

Run (dev GPU3, light tree `5c3fa89` which contains production `86083d0`
with `src/vision/` byte-identical to the deployed bin-bump1217):

    CUDA_VISIBLE_DEVICES=3 LEGION_TEST_MMPROJ=/data/models/LLM/vision-test/mmproj-BF16.gguf \
    LEGION_TEST_VISION_IMAGES=/data/models/LLM/vision-test LEGION_TEST_GPU=0 \
    cargo test --release --features cuda --test vision_cosine -- --ignored --nocapture

Result (50 s):

    invoice.png: 800x448 px, 350 rows of 2560
      CPU-vs-ref  min 0.995587  mean 0.999953
      GPU-vs-ref  min 0.999956  mean 0.999999
      GPU-vs-CPU  min 0.994684  mean 0.999950
    test result: ok

Verdict: the old Strata-line rejection (BF16+FA 11.2% cosine on large
images) does not carry over. Legion's ggml-merger GPU tower tracks the
llama.cpp-derived reference at min row cosine 0.99996 and the in-tree CPU
oracle at 0.9947; both above the 0.99 gate. GPU path is where serve
actually encodes (`serve.rs:2346 vision_cpu:false` is hardcoded), so this
is the relevant path. `--mmproj` accepted on production.

Notes:
- CPU-vs-ref (0.9956) sits slightly under GPU-vs-ref (0.99996): the
  reference dump matches the GPU-style accumulation closer; the CPU tower
  remains the oracle for GPU-vs-CPU agreement, which also passes.
- emb variants bf16/faoff differ from the winning md5 cluster but are
  variants of the same image (same 11:34 timestamp group); they were kept
  as corroborating evidence only, the gate binds to `invoice.bin`.
