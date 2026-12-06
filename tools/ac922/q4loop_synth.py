#!/usr/bin/env python3
"""A small, committed `Looped-Qwen4-35B-A3B` bundle and the numbers the Rust test checks.

`q4loop_fixture.py` runs the published checkpoints (which are not in the repository), so it is a
one-off cross-check. This script makes a bundle of the *same contract* at test sizes -- the real
key names, the real manifest fields, the real dtypes (BF16 matrices, F32 vectors), small dims --
and everything the adapter has to reproduce from it:

  tests/data/q4loop/synth/loop_adapter_mlx.json        the manifest
  tests/data/q4loop/synth/loop_adapter_mlx.safetensors the sidecar's weights
  tests/data/q4loop/synth/folded.{json,f32}            `hf::loopq4::folded`'s tensors, expected
  tests/data/q4loop/synth/chain.{json,f32}             the reference chain, entry by entry

`folded` is the loader's contract (the `+1`, the `tanh`, the transpose into ggml order); `chain`
is the graph's contract (per-stream norms and RMS matches, two GEMMs for the entry's low rank).
Both are read by `src/model/qwen4/loopq4.rs`'s unit tests.

usage: q4loop_synth.py [-o tests/data/q4loop/synth] [--seed N]
"""

import argparse
import json
import os
import struct

import numpy as np

# The contract of the published bundle, at test sizes: hidden 8 x 4 streams, a 16-layer core
# entered for 3 passes, mixers before four of its layers, both low ranks 4.
HC, HIDDEN, RANK = 4, 8, 4
CORE_START, CORE_END = 4, 12
MIXERS = [5, 7, 9, 11]
PASSES = 3
EPS = 1e-6
NT = 2
D = HC * HIDDEN

FORMAT = "mlx_serve_looped_qwen4_v4"


def write_st(path, tensors):
    """`{name: (dtype, shape, np array)}` as a safetensors file (no dependency)."""
    head, off, blobs = {}, 0, []
    for k, (dt, shape, a) in tensors.items():
        b = a.astype({"BF16": np.uint16, "F32": "<f4"}[dt]).tobytes()
        head[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    hb = json.dumps(head, separators=(",", ":")).encode()
    pad = (-len(hb)) % 8
    hb += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


def bf16(a):
    """The float32 bits rounded to bfloat16 (round-to-nearest-even), as the stored codes.

    numpy has no `bfloat16`; the published bundle's matrices are BF16, so the fixture has to
    round them the way the runtime's own widening does, and keep the value it sees (`ref`) equal
    to the value the file holds.
    """
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + (u & 0xFFFF) + 0x7FFF
    return (r >> 16).astype(np.uint16)


def unf16(codes):
    """BF16 codes widened back to float32, which is what the loader hands the graph."""
    return (np.asarray(codes, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(
        np.shape(codes))


# The alesha_v3 flavour (`Looped-Qwen3.8-Flash-Next`): every core layer is a mixer, the gates
# are stored raw and used raw (`delta_rms_match` false), `s_hat` scales by the anchor's RMS
# instead of matching it, the adapters are nonzero (the core's on the extra passes only, the
# coda's on every pass), and the bundle carries DFlash2's bridge tensors that the target skips.
LORA_RANK = 4
NPHYS3 = 14
CODA_LORAS = 2
# (bundle site, checkpoint projection, [in, out]) of one layer, as `hf::loopq4::LORA_SITES`
# maps it. The self-attention sites only on the fixture's QSA layers (odd ones).
LORA_GDN = [
    ("linear_attn.in_proj_qkv", "attn_qkv", (16, 48)),
    ("linear_attn.in_proj_z", "attn_gate", (16, 32)),
    ("linear_attn.in_proj_a", "ssm_alpha", (16, 6)),
    ("linear_attn.in_proj_b", "ssm_beta", (16, 6)),
    ("linear_attn.out_proj", "ssm_out", (32, 16)),
]
LORA_QSA = [
    ("self_attn.q_proj", "attn_q", (16, 12)),
    ("self_attn.k_proj", "attn_k", (16, 4)),
    ("self_attn.v_proj", "attn_v", (16, 4)),
    ("self_attn.o_proj", "attn_output", (12, 16)),
]
LORA_MLP = [
    ("mlp.shared_expert.gate_proj", "ffn_gate_shexp", (16, 40)),
    ("mlp.shared_expert.up_proj", "ffn_up_shexp", (16, 40)),
    ("mlp.shared_expert.down_proj", "ffn_down_shexp", (40, 16)),
    ("mlp.gate.lora_proj", "ffn_gate_inp", (16, 24)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="tests/data/q4loop/synth")
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--flavour", choices=("v1", "alesha_v3"), default="v1")
    args = ap.parse_args()
    if args.flavour == "alesha_v3":
        return main_alesha(args)
    os.makedirs(args.out, exist_ok=True)
    R = np.random.default_rng(args.seed)

    # The sidecar: BF16 matrices in MLX's `[in, out]` order, F32 `[hc, hidden]` vectors.
    w, order = {}, []

    def mat(name, rows, cols, scale=0.2):
        a = R.standard_normal((rows, cols)).astype(np.float32) * scale
        c = bf16(a)
        w[name] = ("BF16", (rows, cols), c)
        order.append(name)
        return unf16(c)

    def vec(name, scale=0.4):
        a = R.standard_normal((HC, HIDDEN)).astype(np.float32) * scale
        w[name] = ("F32", (HC, HIDDEN), a)
        order.append(name)
        return a

    ref = {}

    def wref(name, a):
        """The value the runtime sees: a matrix after the BF16 round trip, a vector as stored."""
        ref[name] = a
        return a

    wref("workspace_entry.entry_a_t", mat("workspace_entry.entry_a_t", 2 * D, RANK))
    wref("workspace_entry.entry_b_t", mat("workspace_entry.entry_b_t", RANK, D))
    ns_w = wref("workspace_entry.norm_s.weight", vec("workspace_entry.norm_s.weight"))
    na_w = wref("workspace_entry.norm_a.weight", vec("workspace_entry.norm_a.weight"))
    for p in range(1, PASSES):
        # `gs_tanh` is stored ALREADY folded (the sushi bundle has no raw `gs`), unlike `gm` and
        # `gamma`, which are stored raw with an optional `_tanh` twin in the mlx bundle.
        gs = np.tanh(R.standard_normal((HC, HIDDEN)).astype(np.float32))
        w["pass.%d.workspace_entry.gs_tanh" % p] = ("F32", (HC, HIDDEN), gs)
        order.append("pass.%d.workspace_entry.gs_tanh" % p)
        ref["pass.%d.workspace_entry.gs_tanh" % p] = gs
        ref["pass.%d.workspace_entry.gm" % p] = wref("pass.%d.workspace_entry.gm" % p,
                                                     vec("pass.%d.workspace_entry.gm" % p))
    for m in MIXERS:
        ref["mixer.%d.norm.weight" % m] = wref("mixer.%d.norm.weight" % m, vec("mixer.%d.norm.weight" % m))
        ref["mixer.%d.mix_a_t" % m] = wref("mixer.%d.mix_a_t" % m, mat("mixer.%d.mix_a_t" % m, D, RANK))
        ref["mixer.%d.mix_b_t" % m] = wref("mixer.%d.mix_b_t" % m, mat("mixer.%d.mix_b_t" % m, RANK, D))
        for p in range(1, PASSES):
            ref["pass.%d.mixer.%d.one_plus_dkappa" % (p, m)] = wref(
                "pass.%d.mixer.%d.one_plus_dkappa" % (p, m), vec("pass.%d.mixer.%d.one_plus_dkappa" % (p, m), 1.0))
            ref["pass.%d.mixer.%d.gamma" % (p, m)] = wref("pass.%d.mixer.%d.gamma" % (p, m),
                                                           vec("pass.%d.mixer.%d.gamma" % (p, m)))

    manifest = {
        "format": FORMAT,
        "core_start": CORE_START,
        "core_end": CORE_END,
        "num_passes": PASSES,
        "mixer_layers": MIXERS,
        "mixer_source": "core_exit",
        "s_hat_mode": "rms_match",
        "delta_rms_match": True,
        "loop_cd_omega": 0.0,
        "hc_count": HC,
        "hidden_size": HIDDEN,
        "entry_rank": RANK,
        "mixer_rank": RANK,
        "tensor_count": len(w),
        "sha256": "%064x" % (args.seed,),
    }

    # --- the loader's contract: every folded tensor, as `hf::loopq4::folded` names it ---------
    def slot(pass_, ip):
        return ip if pass_ == 0 else CORE_END + (pass_ - 1) * (CORE_END - CORE_START) + (ip - CORE_START)

    def ggml(_, name, shape, values):
        """One matrix tensor of the synthetic GGUF: the bundle's `[rows, cols]` as ggml's
        `[cols, rows]`-in-memory (ne = [rows, cols]), which is `transposed`'s job.`"""
        folded[name] = {"shape": shape, "values": np.ascontiguousarray(values.T, dtype="<f4").ravel()}

    folded = {}
    for pass_ in range(1, PASSES):
        head = slot(pass_, CORE_START)
        p = "blk.%d.loop_" % head
        folded[p + "norm_s"] = {"shape": [D], "values": (ns_w + 1.0).ravel().astype("<f4")}
        folded[p + "norm_a"] = {"shape": [D], "values": (na_w + 1.0).ravel().astype("<f4")}
        ggml("entry_a", p + "entry_a1", [D, RANK], ref["workspace_entry.entry_a_t"][:D])
        ggml("entry_a", p + "entry_a2", [D, RANK], ref["workspace_entry.entry_a_t"][D:])
        ggml("entry_b", p + "entry_b", [RANK, D], ref["workspace_entry.entry_b_t"])
        folded[p + "gs"] = {"shape": [D], "values": ref["pass.%d.workspace_entry.gs_tanh" % pass_].ravel().astype("<f4")}
        folded[p + "gm"] = {"shape": [D], "values": np.tanh(ref["pass.%d.workspace_entry.gm" % pass_]).ravel().astype("<f4")}
        for m in MIXERS:
            q = "blk.%d.loop_mix" % slot(pass_, m)
            folded[q + "_norm"] = {"shape": [D], "values": (ref["mixer.%d.norm.weight" % m] + 1.0).ravel().astype("<f4")}
            ggml("mix_a", q + "_a", [D, RANK], ref["mixer.%d.mix_a_t" % m])
            ggml("mix_b", q + "_b", [RANK, D], ref["mixer.%d.mix_b_t" % m])
            folded[q + "_dk"] = {
                "shape": [D],
                "values": (1.0 + np.tanh(ref["pass.%d.mixer.%d.one_plus_dkappa" % (pass_, m)] - 1.0)).ravel().astype("<f4"),
            }
            folded[q + "_gamma"] = {
                "shape": [D],
                "values": np.tanh(ref["pass.%d.mixer.%d.gamma" % (pass_, m)]).ravel().astype("<f4"),
            }

    # --- the graph's contract: the reference chain ---------------------------------------------
    def rms_norm(x4, g):  # [..., hc, hidden]
        ms = np.mean(x4 * x4, axis=-1, keepdims=True)
        return x4 * (1.0 / np.sqrt(ms + EPS)) * (1.0 + g)

    def rms_match(src, refv):
        s = np.sqrt(np.mean(src * src, axis=-1, keepdims=True) + EPS)
        r = np.sqrt(np.mean(refv * refv, axis=-1, keepdims=True) + EPS)
        return src * (r / s)

    # The stages the graph builds one node each, recorded so a failing number names the stage
    # that made it rather than the whole expression. `dpre` is the low-rank product before the
    # match: an orientation error in either GEMM shows there and nowhere else.
    mid = {}

    def entry(p, anchor, s_prev):
        af = anchor.reshape(NT, HC, HIDDEN)
        sf = s_prev.reshape(NT, HC, HIDDEN)
        ns = rms_norm(sf, ref["workspace_entry.norm_s.weight"])
        na = rms_norm(af, ref["workspace_entry.norm_a.weight"])
        s_hat = rms_match(ns, af)
        cat = np.concatenate([ns.reshape(NT, D), na.reshape(NT, D)], -1)
        dpre = ((cat @ ref["workspace_entry.entry_a_t"]) @ ref["workspace_entry.entry_b_t"]).reshape(NT, D)
        delta = rms_match(dpre.reshape(NT, HC, HIDDEN), af)
        for k, v in (("ns", ns), ("na", na), ("shat", s_hat), ("dpre", dpre), ("dmatch", delta)):
            mid["%s_p%d" % (k, p)] = np.ascontiguousarray(v.reshape(NT, D), dtype=np.float32)
        return (af + ref["pass.%d.workspace_entry.gs_tanh" % p] * (s_hat - af)
                + np.tanh(ref["pass.%d.workspace_entry.gm" % p]) * delta).reshape(NT, D)

    def mixer(p, m, h, m_src):
        x4 = h.reshape(NT, HC, HIDDEN)
        u = rms_norm(m_src.reshape(NT, HC, HIDDEN), ref["mixer.%d.norm.weight" % m]).reshape(NT, D)
        mdpre = ((u @ ref["mixer.%d.mix_a_t" % m]) @ ref["mixer.%d.mix_b_t" % m]).reshape(NT, D)
        d4 = rms_match(mdpre.reshape(NT, HC, HIDDEN), x4)
        for k, v in (("mu", u), ("mdpre", mdpre), ("mdmatch", d4)):
            mid["%s_p%d_L%d" % (k, p, m)] = np.ascontiguousarray(v.reshape(NT, D), dtype=np.float32)
        return ((1.0 + np.tanh(ref["pass.%d.mixer.%d.one_plus_dkappa" % (p, m)] - 1.0)) * x4
                + np.tanh(ref["pass.%d.mixer.%d.gamma" % (p, m)]) * d4).reshape(NT, D)

    anchor = (R.standard_normal((NT, D)) * 2.0).astype(np.float32)
    s0 = (R.standard_normal((NT, D)) * 2.0).astype(np.float32)
    chain, names = {"anchor": anchor, "s_0": s0}, ["anchor", "s_0"]
    s_prev = s0
    for p in range(1, PASSES):
        x = chain.setdefault("entry_p%d" % p, entry(p, anchor, s_prev).astype(np.float32))
        names.append("entry_p%d" % p)
        h = x
        for m in MIXERS:
            h = mixer(p, m, h, s_prev).astype(np.float32)
            chain["mix_p%d_L%d" % (p, m)] = h
            names.append("mix_p%d_L%d" % (p, m))
        chain["core_exit_p%d" % p] = h
        names.append("core_exit_p%d" % p)
        s_prev = h
    for k in sorted(mid):
        chain[k] = mid[k]
        names.append(k)

    with open(os.path.join(args.out, "loop_adapter_mlx.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
        f.write("\n")
    write_st(os.path.join(args.out, "loop_adapter_mlx.safetensors"), w)

    def dump(tag, keys, get):
        blob = b"".join(get(k).astype("<f4").ravel().tobytes() for k in keys)
        with open(os.path.join(args.out, tag + ".json"), "w") as f:
            json.dump({"seed": args.seed, "nt": NT, "dim": D, "meta": manifest,
                       "arrays": [[k, list(np.shape(get(k)))] for k in keys],
                       "names": keys}, f, indent=1, sort_keys=True)
            f.write("\n")
        with open(os.path.join(args.out, tag + ".f32"), "wb") as f:
            f.write(blob)
        print("%-8s %2d arrays, %6.1f KiB" % (tag, len(keys), len(blob) / 1024))

    dump("chain", names, lambda k: chain[k])
    dump("folded", sorted(folded), lambda k: np.reshape(folded[k]["values"], folded[k]["shape"]))
    with open(os.path.join(args.out, "folded.json")) as f:
        fd = json.load(f)
    fd["shapes"] = {k: folded[k]["shape"] for k in sorted(folded)}
    with open(os.path.join(args.out, "folded.json"), "w") as f:
        json.dump(fd, f, indent=1, sort_keys=True)
        f.write("\n")
    print("bundle  %d tensors, hc %d x hidden %d, core [%d, %d), passes %d" %
          (len(w), HC, HIDDEN, CORE_START, CORE_END, PASSES))


def main_alesha(args):
    """The v3 bundle, its folded contract and its chain, at the same test sizes."""
    os.makedirs(args.out, exist_ok=True)
    R = np.random.default_rng(args.seed)
    mixers = list(range(CORE_START, CORE_END))
    passes = 2
    shift = (passes - 1) * (CORE_END - CORE_START)

    w, order, ref = {}, [], {}

    def mat(name, rows, cols, scale=0.2):
        a = R.standard_normal((rows, cols)).astype(np.float32) * scale
        c = bf16(a)
        w[name] = ("BF16", (rows, cols), c)
        order.append(name)
        ref[name] = unf16(c)
        return ref[name]

    def vec(name, scale=0.4):
        a = R.standard_normal((HC, HIDDEN)).astype(np.float32) * scale
        w[name] = ("F32", (HC, HIDDEN), a)
        order.append(name)
        ref[name] = a
        return a

    def loras(prefix, lids, qsa_lids=()):
        """One layer's `a_t` [in, rank] and `b_eff_t` [rank, out], as the exporter writes them."""
        for lid in lids:
            sites = LORA_GDN + LORA_MLP + (LORA_QSA if lid in qsa_lids else [])
            for site, _, (n_in, n_out) in sites:
                base = f"{prefix}layers.{lid}.{site}"
                mat(base + ".a_t", n_in, LORA_RANK)
                mat(base + ".b_eff_t", LORA_RANK, n_out)

    mat("workspace_entry.entry_a_t", 2 * D, RANK)
    mat("workspace_entry.entry_b_t", RANK, D)
    vec("workspace_entry.norm_s.weight")
    vec("workspace_entry.norm_a.weight")
    gs = np.tanh(R.standard_normal((HC, HIDDEN)).astype(np.float32))
    w["pass.1.workspace_entry.gs_tanh"] = ("F32", (HC, HIDDEN), gs)
    ref["pass.1.workspace_entry.gs_tanh"] = gs
    vec("pass.1.workspace_entry.gm")
    for m in mixers:
        vec(f"mixer.{m}.norm.weight")
        mat(f"mixer.{m}.mix_a_t", D, RANK)
        mat(f"mixer.{m}.mix_b_t", RANK, D)
        vec(f"pass.1.mixer.{m}.one_plus_dkappa", 1.0)  # stored as 1 + dkappa, used raw
        vec(f"pass.1.mixer.{m}.gamma")
    loras("pass.1.", mixers, qsa_lids=[5, 7, 9, 11])
    loras("coda.", list(range(CORE_END, CORE_END + CODA_LORAS)), qsa_lids=[13])
    # DFlash2's bridge: the target never reads it, and the load says so rather than refusing.
    w["dflash_bridges.layer_5.norm.weight"] = ("F32", (HIDDEN,),
                                              R.standard_normal((HIDDEN,)).astype(np.float32))
    mat("dflash_bridges.layer_5.proj_a", 8, HIDDEN)
    mat("dflash_bridges.layer_5.proj_b", HIDDEN, 8)

    manifest = {
        "format": "mlx_serve_looped_qwen4_exp_v1",
        "source_schema": "alesha_v3",
        "core_start": CORE_START,
        "core_end": CORE_END,
        "num_passes": passes,
        "max_trained_passes": 9,
        "mixer_layers": mixers,
        "mixer_source": "core_exit",
        "s_hat_mode": "mul_ref_rms",
        "delta_rms_match": False,
        "coda_lora_layers": CODA_LORAS,
        "gate_lora_rank": LORA_RANK,
        "loop_cd_omega": 0.0,
        "loop_cd_ref": "first",
        "hc_count": HC,
        "hidden_size": HIDDEN,
        "entry_rank": RANK,
        "mixer_rank": RANK,
        "tensor_count": len(w),
        "sha256": "%064x" % (args.seed + 3,),
    }

    def slot(pass_, ip):
        return ip if pass_ == 0 else CORE_END + (pass_ - 1) * (CORE_END - CORE_START) + (ip - CORE_START)

    folded = {}

    def ggml(name, shape, values):
        folded[name] = {"shape": shape, "values": np.ascontiguousarray(values.T, dtype="<f4").ravel()}

    def put(name, shape, values):
        folded[name] = {"shape": shape, "values": np.ascontiguousarray(values, dtype="<f4").ravel()}

    head = slot(1, CORE_START)
    p = f"blk.{head}.loop_"
    put(p + "norm_s", [D], ref["workspace_entry.norm_s.weight"] + 1.0)
    put(p + "norm_a", [D], ref["workspace_entry.norm_a.weight"] + 1.0)
    ggml(p + "entry_a1", [D, RANK], ref["workspace_entry.entry_a_t"][:D])
    ggml(p + "entry_a2", [D, RANK], ref["workspace_entry.entry_a_t"][D:])
    ggml(p + "entry_b", [RANK, D], ref["workspace_entry.entry_b_t"])
    put(p + "gs", [D], ref["pass.1.workspace_entry.gs_tanh"])
    put(p + "gm", [D], ref["pass.1.workspace_entry.gm"])  # raw: no tanh without a matched delta
    for m in mixers:
        q = f"blk.{slot(1, m)}.loop_mix"
        put(q + "_norm", [D], ref[f"mixer.{m}.norm.weight"] + 1.0)
        ggml(q + "_a", [D, RANK], ref[f"mixer.{m}.mix_a_t"])
        ggml(q + "_b", [RANK, D], ref[f"mixer.{m}.mix_b_t"])
        put(q + "_dk", [D], ref[f"pass.1.mixer.{m}.one_plus_dkappa"])  # already 1 + dkappa
        put(q + "_gamma", [D], ref[f"pass.1.mixer.{m}.gamma"])         # raw
    for prefix, lids, lift in [("pass.1.", mixers, 0),
                               ("coda.", list(range(CORE_END, CORE_END + CODA_LORAS)), shift)]:
        for lid in lids:
            sl = slot(1, lid) if lift == 0 else lid + lift
            sites = LORA_GDN + LORA_MLP + (LORA_QSA if lid in (5, 7, 9, 11, 13) else [])
            for site, proj, (n_in, n_out) in sites:
                base = f"{prefix}layers.{lid}.{site}"
                ggml(f"blk.{sl}.{proj}.weight.lora_a", [n_in, LORA_RANK], ref[base + ".a_t"])
                ggml(f"blk.{sl}.{proj}.weight.lora_b", [LORA_RANK, n_out], ref[base + ".b_eff_t"])

    def rms_norm(x4, g):
        ms = np.mean(x4 * x4, axis=-1, keepdims=True)
        return x4 * (1.0 / np.sqrt(ms + EPS)) * (1.0 + g)

    def rms_of(x4):
        return np.sqrt(np.mean(x4 * x4, axis=-1, keepdims=True) + EPS)

    mid = {}

    def entry(p_, anchor, s_prev):
        af = anchor.reshape(NT, HC, HIDDEN)
        sf = s_prev.reshape(NT, HC, HIDDEN)
        ns = rms_norm(sf, ref["workspace_entry.norm_s.weight"])
        na = rms_norm(af, ref["workspace_entry.norm_a.weight"])
        s_hat = ns * rms_of(af)  # mul_ref_rms
        cat = np.concatenate([ns.reshape(NT, D), na.reshape(NT, D)], -1)
        delta = ((cat @ ref["workspace_entry.entry_a_t"]) @ ref["workspace_entry.entry_b_t"]).reshape(NT, HC, HIDDEN)
        for k, v in (("ns", ns), ("na", na), ("shat", s_hat), ("dpre", delta), ("dmatch", delta)):
            mid[f"{k}_p{p_}"] = np.ascontiguousarray(v.reshape(NT, D), dtype=np.float32)
        return (af + ref["pass.1.workspace_entry.gs_tanh"] * (s_hat - af)
                + ref["pass.1.workspace_entry.gm"] * delta).reshape(NT, D)

    def mixer(p_, m, h, m_src):
        x4 = h.reshape(NT, HC, HIDDEN)
        u = rms_norm(m_src.reshape(NT, HC, HIDDEN), ref[f"mixer.{m}.norm.weight"]).reshape(NT, D)
        d4 = ((u @ ref[f"mixer.{m}.mix_a_t"]) @ ref[f"mixer.{m}.mix_b_t"]).reshape(NT, HC, HIDDEN)
        for k, v in (("mu", u), ("mdpre", d4), ("mdmatch", d4)):
            mid[f"{k}_p{p_}_L{m}"] = np.ascontiguousarray(v.reshape(NT, D), dtype=np.float32)
        return (ref[f"pass.1.mixer.{m}.one_plus_dkappa"] * x4
                + ref[f"pass.1.mixer.{m}.gamma"] * d4).reshape(NT, D)

    anchor = (R.standard_normal((NT, D)) * 2.0).astype(np.float32)
    s0 = (R.standard_normal((NT, D)) * 2.0).astype(np.float32)
    chain, names = {"anchor": anchor, "s_0": s0}, ["anchor", "s_0"]
    x = entry(1, anchor, s0).astype(np.float32)
    chain["entry_p1"] = x
    names.append("entry_p1")
    h = x
    for m in mixers:
        h = mixer(1, m, h, s0).astype(np.float32)
        chain[f"mix_p1_L{m}"] = h
        names.append(f"mix_p1_L{m}")
    chain["core_exit_p1"] = h
    names.append("core_exit_p1")
    for k in sorted(mid):
        chain[k] = mid[k]
        names.append(k)

    # The LoRA pair's orientation, pinned on one site: `x @ a_t @ b_eff_t`, ggml's `mul_mat(b,
    # mul_mat(a, x))` of the folded siblings must reproduce it.
    lx = (R.standard_normal((NT, 16)) * 0.5).astype(np.float32)
    ly = (lx @ ref["pass.1.layers.4.linear_attn.in_proj_qkv.a_t"]
             @ ref["pass.1.layers.4.linear_attn.in_proj_qkv.b_eff_t"]).astype(np.float32)
    chain["lora_x"] = lx
    chain["lora_y"] = ly
    names += ["lora_x", "lora_y"]

    with open(os.path.join(args.out, "loop_adapter_mlx.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
        f.write("\n")
    write_st(os.path.join(args.out, "loop_adapter_mlx.safetensors"), w)

    def dump(tag, keys, get):
        blob = b"".join(get(k).astype("<f4").ravel().tobytes() for k in keys)
        with open(os.path.join(args.out, tag + ".json"), "w") as f:
            json.dump({"seed": args.seed, "nt": NT, "dim": D, "meta": manifest,
                       "arrays": [[k, list(np.shape(get(k)))] for k in keys],
                       "names": keys}, f, indent=1, sort_keys=True)
            f.write("\n")
        with open(os.path.join(args.out, tag + ".f32"), "wb") as f:
            f.write(blob)
        print("%-8s %2d arrays, %6.1f KiB" % (tag, len(keys), len(blob) / 1024))

    dump("chain", names, lambda k: chain[k])
    dump("folded", sorted(folded), lambda k: np.reshape(folded[k]["values"], folded[k]["shape"]))
    with open(os.path.join(args.out, "folded.json")) as f:
        fd = json.load(f)
    fd["shapes"] = {k: folded[k]["shape"] for k in sorted(folded)}
    with open(os.path.join(args.out, "folded.json"), "w") as f:
        json.dump(fd, f, indent=1, sort_keys=True)
        f.write("\n")
    print("alesha bundle %d tensors, core [%d, %d), passes %d, coda loras %d"
          % (len(w), CORE_START, CORE_END, passes, CODA_LORAS))


if __name__ == "__main__":
    main()
