#!/bin/bash
set -u
BIN=/data/work/legion/bin-1221/legion
MD=/data/models/LLM/DeepSeek-V4.1-Flash-1214-NVFP4
echo "== bin identity =="
ls -la "$BIN"; stat -c '%y' "$BIN"
$BIN --version 2>/dev/null | head -1
echo "== gguf check (CPU) =="
$BIN gguf check "$MD" > /data/work/legion-1221/ds41-check.out 2>&1
RC=$?
echo "RC=$RC lines=$(wc -l < /data/work/legion-1221/ds41-check.out)"
tail -40 /data/work/legion-1221/ds41-check.out
echo "== shard inventory =="
ls -la "$MD" | head -8
ls "$MD" | grep -c safetensors
python3 - <<'PY'
import json
c=json.load(open("/data/models/LLM/DeepSeek-V4.1-Flash-1214-NVFP4/config.json"))
tc=c.get("text_config",c)
keys=["model_type","num_hidden_layers","hidden_size","num_attention_heads","num_key_value_heads","moe_intermediate_size","n_routed_experts","num_experts_per_tok","n_shared_experts","first_k_dense_replace","kv_lora_rank","qk_rope_head_dim","v_head_dim","max_position_embeddings","vocab_size"]
for k in keys: print(k,"=",tc.get(k, c.get(k)))
qc=c.get("quantization_config",{})
print("quant:",{k:qc.get(k) for k in ["quant_method","expert_dtype","group_size","moe_quant_algo","weight_block_size","scale_fmt","activation_scheme"]})
rs=c.get("rope_scaling") or tc.get("rope_scaling") or {}
print("rope_scaling:",rs)
print("ignore_sample:",(qc.get("ignore") or [])[:8], "n=",len(qc.get("ignore") or []))
PY
PYRC=$?
echo "PYRC=$PYRC"
