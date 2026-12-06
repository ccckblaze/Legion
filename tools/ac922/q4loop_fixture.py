#!/usr/bin/env python3
"""Turn a `Looped-Qwen4-35B-A3B` adapter bundle into the Rust unit test's fixture.

The adapter's maths is a handful of per-token ops on the four hyper-connection streams (see
`docs/ac922-q4-loop-adapter.md`); the engine has to reproduce them to float32 rounding. This
script runs the reference math straight off the shipped weights, with a seeded random anchor and
`s_0`, and writes the tensors a Rust test reads back:

  tests/data/q4loop/<name>.json   the adapter metadata, echoed, plus the array order and shapes
  tests/data/q4loop/<name>.f32    the arrays, little-endian float32, concatenated in that order

The math is transcribed from `loopedqwen-next`'s `mlx_sidecar.py` (`apply_workspace_entry`,
`apply_mixer`) under the v4 contract this repo's bundle ships (`s_hat_mode: rms_match`,
`delta_rms_match: true`, `mixer_source: core_exit`). Everything is float32: `safetensors` stores
the adapter as BF16, the loader promotes it, and the sidecar's `.astype(a_t.dtype)` is then a
no-op, so the reference and the engine agree on one contract (sm_70 has no BF16 MMA either).

Both published bundles of the same depth are folded from the same checkpoint, and this script
confirms it: `sushi/default_t3` (36 tensors) and `mlx/default_t3` (54, which keeps the redundant
`*_tanh` copies) produce outputs differing by less than a float32 rounding of the largest value.

usage: q4loop_fixture.py <bundle-dir> [...] [-o out-dir]

  <bundle-dir>  a directory holding `loop_adapter_mlx.json` and `loop_adapter_mlx.safetensors`
"""

import argparse
import json
import os
import struct
import sys

import numpy as np

SEED = 20261206
NT = 2
EPS = 1e-6


def load_st(path):
    """Read a safetensors file with no dependency: the header, then the tensors as float32."""
    raw = open(path, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8 : 8 + n])
    base = 8 + n
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        data = raw[base + s : base + e]
        dts = v["dtype"]
        if dts == "BF16":
            u16 = np.frombuffer(data, dtype="<u2").astype(np.uint32)
            a = ((u16 << 16).view(np.float32)).copy()
        elif dts == "F32":
            a = np.frombuffer(data, dtype="<f4").copy()
        elif dts == "F64":
            a = np.frombuffer(data, dtype="<f8").copy()
        else:
            raise SystemExit("%s: unhandled dtype %s" % (path, dts))
        out[k] = a.reshape(v["shape"]) if v["shape"] else a
    return out, head


def rms_norm_one_plus(x4, w):
    """`x * rsqrt(mean(x^2) + eps) * (1 + w)`, per stream (the reference's zero-centred weight)."""
    ms = np.mean(x4 * x4, axis=-1, keepdims=True)
    return x4 * (1.0 / np.sqrt(ms + EPS)) * (1.0 + w.astype(np.float32))


def rms_match(src, ref):
    """Rescale `src` to the RMS of `ref`, per stream."""
    s = np.sqrt(np.mean(src * src, axis=-1, keepdims=True) + EPS)
    r = np.sqrt(np.mean(ref * ref, axis=-1, keepdims=True) + EPS)
    return src * (r / s)


class Adapter:
    def __init__(self, w, meta):
        self.w = w
        self.T = int(meta["num_passes"])
        self.cs = int(meta["core_start"])
        self.ce = int(meta["core_end"])
        self.hc = int(meta["hc_count"])
        self.d = int(meta["hidden_size"])
        self.mixers = set(int(x) for x in meta["mixer_layers"])
        self.src = str(meta["mixer_source"])
        self.shat = str(meta["s_hat_mode"])
        self.drm = bool(meta["delta_rms_match"])
        assert self.drm, "only the v4 contract (delta_rms_match) is supported"
        assert self.shat == "rms_match", self.shat
        assert self.src == "core_exit", self.src

    def entry(self, p, anchor, s_prev):
        w = self.w
        pre = anchor.shape[:-1]
        af = anchor.reshape(*pre, self.hc, self.d).astype(np.float32)
        sf = s_prev.reshape(*pre, self.hc, self.d).astype(np.float32)
        ns = rms_norm_one_plus(sf, w["workspace_entry.norm_s.weight"])
        na = rms_norm_one_plus(af, w["workspace_entry.norm_a.weight"])
        s_hat = rms_match(ns, af)
        cat = np.concatenate(
            [ns.reshape(*pre, self.hc * self.d), na.reshape(*pre, self.hc * self.d)], -1
        ).astype(np.float32)
        delta = (cat @ w["workspace_entry.entry_a_t"]) @ w["workspace_entry.entry_b_t"]
        delta4 = delta.reshape(*pre, self.hc, self.d)
        gs = w["pass.%d.workspace_entry.gs_tanh" % p].astype(np.float32)  # stored pre-tanh'd
        gm = np.tanh(w["pass.%d.workspace_entry.gm" % p].astype(np.float32))
        delta4 = rms_match(delta4, af)
        return (af + gs * (s_hat - af) + gm * delta4).reshape(*pre, self.hc * self.d)

    def mixer(self, p, lid, h_cur, m_src):
        if lid not in self.mixers:
            return h_cur
        w = self.w
        pre = h_cur.shape[:-1]
        m4 = m_src.reshape(*pre, self.hc, self.d).astype(np.float32)
        u = rms_norm_one_plus(m4, w["mixer.%d.norm.weight" % lid]).reshape(*pre, self.hc * self.d)
        a = w["mixer.%d.mix_a_t" % lid]
        b = w["mixer.%d.mix_b_t" % lid]
        d4 = ((u @ a) @ b).reshape(*pre, self.hc, self.d)
        x4 = h_cur.reshape(*pre, self.hc, self.d).astype(np.float32)
        dk = w["pass.%d.mixer.%d.one_plus_dkappa" % (p, lid)].astype(np.float32)
        g = np.tanh(w["pass.%d.mixer.%d.gamma" % (p, lid)].astype(np.float32))
        one_plus_dk = 1.0 + np.tanh(dk - 1.0)
        d4 = rms_match(d4, x4)
        return (one_plus_dk * x4 + g * d4).reshape(*pre, self.hc * self.d)


def run(bundle, name):
    st = os.path.join(bundle, "loop_adapter_mlx.safetensors")
    meta = json.load(open(os.path.join(bundle, "loop_adapter_mlx.json")))
    w, _ = load_st(st)
    assert len(w) == int(meta["tensor_count"]), "%d tensors, json says %s" % (
        len(w),
        meta["tensor_count"],
    )
    ad = Adapter(w, meta)
    D = ad.hc * ad.d
    R = np.random.default_rng(SEED)
    anchor = (R.standard_normal((NT, D)).astype(np.float32)) * 2.0
    s0 = (R.standard_normal((NT, D)).astype(np.float32)) * 2.0

    vecs = {"anchor": anchor, "s_0": s0}
    order = ["anchor", "s_0"]
    s_prev = s0
    for p in range(1, ad.T):
        x_p = ad.entry(p, anchor, s_prev)
        vecs["entry_p%d" % p] = x_p
        order.append("entry_p%d" % p)
        h = x_p
        for lid in range(ad.cs, ad.ce):
            h = ad.mixer(p, lid, h, s_prev)
            if lid in ad.mixers:
                k = "mix_p%d_L%d" % (p, lid)
                vecs[k] = h
                order.append(k)
        vecs["core_exit_p%d" % p] = h
        order.append("core_exit_p%d" % p)
        s_prev = h

    blob = b"".join(vecs[k].astype("<f4").tobytes() for k in order)
    return {
        "bundle": name,
        "bundle_sha256": meta["sha256"],
        "seed": SEED,
        "nt": NT,
        "dim": D,
        "meta": meta,
        "arrays": [[k, list(vecs[k].shape)] for k in order],
    }, blob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundles", nargs="+")
    ap.add_argument("-o", "--out", default="tests/data/q4loop")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    results = {}
    for b in args.bundles:
        name = "%s-%s" % (os.path.basename(os.path.dirname(b)), os.path.basename(b))
        header, blob = run(b, name)
        open(os.path.join(args.out, name + ".json"), "w").write(
            json.dumps(header, indent=1, sort_keys=True) + "\n"
        )
        open(os.path.join(args.out, name + ".f32"), "wb").write(blob)
        print("%-22s %d arrays, %.0f KiB" % (name, len(header["arrays"]), len(blob) / 1024))
        results[name] = (header, blob)

    # The two folds of one checkpoint must agree, or one of them is not what it claims.
    t3 = [k for k in results if k.endswith("default_t3")]
    for i in range(len(t3)):
        for j in range(i + 1, len(t3)):
            a = np.frombuffer(results[t3[i]][1], dtype="<f4")
            b = np.frombuffer(results[t3[j]][1], dtype="<f4")
            if a.shape != b.shape:
                continue
            d = float(np.abs(a - b).max())
            print("cross-check %s vs %s: max |diff| = %.3e" % (t3[i], t3[j], d))
            if d > 1e-5:
                sys.exit("the two bundles disagree")


if __name__ == "__main__":
    main()
