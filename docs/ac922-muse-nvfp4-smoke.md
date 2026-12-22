# Muse Glimmer 1.5 NVFP4 direct-load smoke (2026-12-22)

- bin: bin-1227 (4d31df7b, merge upstream eel/1428-muse-nvfp4 c2859d8c), sha256 6b5bcefe2a20b5cb31af07d6de855ef5ae2efd22eb6fc9a9120eff243e1890a7
- lane: GPU3/4 external board, port 8141, ctx 32768, gpus 2, experts cache
- boot: safetensors direct load OK; warmup prompt 4096 tok 9.28 s; listening ~26 s after start
- e2e: 160 tok prompt greedy OK; decode ~34-55 tok/s single stream, prefill_model_gb_s 11-120
- determinism: same prompt, cache_bust isolated, two runs byte-identical (sha b5bb3365d98d) => DET-GREEN
- caveat: vision tower not loaded (upstream #1429); text-only path validated
