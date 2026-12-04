#!/usr/bin/python3
"""Attribute the prefill gap: production argv -> the 4-card record shape, then add one thing back at a time.

docs/run/ac922/qwen38-flash-next-ud-q4-k-xl-4x.md reports 6,316 / 8,050 tok/s at 32K / 123K lone
prefill for these weights on a 4-card AC922; our lane reads 2,559 / 2,822 for the same model on the
same box (r8 T2048).  The record command is leaner than the lane by every piece of machinery we
adopted for concurrency and cold-tier revive:

  --conv-disk / --conv-disk-gib / --conv-disk-ttl-min / --conv-state-cache-mib / --conv-disk-hydrate-gate-ms
  --resident-window-budget      --prefix-cache-states 0 (we run 24)   --max-batch-tokens (we cap 8192)
  --expert-heat-pass-cap 1      --expert-profile                      --long-micro-per-stage 0
  --prefill-slots 2             --mmproj                              --expert-peer-fetch
  --long-dataflow-peer          --admit-prefix-wait-ms 60000          --spec-depth-stop 65536

Arms add exactly one group back onto the record shape, so a PP change names one mechanism:

  A0  record shape as written (micro 3072, states 0, no cold tier, no caps, prefill-slots default)
  A1  A0 + mmproj                          the vision tower's VRAM and its first-stage load
  A2  A0 + conv-tier machinery             blob writes and hydrate state during prefill
  A3  A0 + max-batch-tokens 8192           the step's token cap
  A4  A0 + resident-window-budget          admission queueing during a storm
  A5  A0 + expert-heat-pass-cap + expert-profile + expert-peer-fetch + long-micro-per-stage 0
  A6  production argv (control: it should land where the lane does, ~2,800)

`--print` writes the argv instead of exec'ing it, which is how this file was checked.
"""
import argparse, os, shlex, sys

PROD_ARGV = "/data/work/legion/bootlog/legion-20261205-022918-PROD4-PRE-R8.argv"
MM = "/data/models/LLM/vision-test/mmproj-BF16.gguf"

# everything the lane adds on top of the record command, grouped by mechanism
GROUPS = {
    "mmproj":   ["--mmproj", MM],
    "convtier": ["--conv-disk", "/data/cache/conv-tier-r8b", "--conv-disk-gib", "512",
                 "--conv-disk-ttl-min", "0", "--conv-state-cache-mib", "2048",
                 "--conv-disk-hydrate-gate-ms", "5000"],
    "maxbatch": ["--max-batch-tokens", "8192"],
    "resident": ["--resident-window-budget", "1310720", "--admit-prefix-wait-ms", "60000"],
    "experts":  ["--expert-heat-pass-cap", "1", "--expert-peer-fetch", "--long-micro-per-stage", "0",
                 "--expert-profile", "/data/work/profiles/r8b.bin"],
    "shaping":  ["--prefill-slots", "2", "--spec-depth-stop", "65536", "--long-dataflow-peer",
                 "--prefix-cache-states", "24"],
    "states":   ["--prefix-cache-states", "24"],
}
ARM_GROUPS = {"A0": [], "A1": ["mmproj"], "A2": ["convtier"], "A3": ["maxbatch"],
              "A4": ["resident"], "A5": ["experts"], "A6": None,
              "A7": ["shaping"], "A8": ["states"]}
# flags of the production argv that are not in a group but must go for the record shape
STRIP = ["--conv-disk", "--conv-disk-gib", "--conv-disk-ttl-min", "--conv-state-cache-mib",
         "--conv-disk-hydrate-gate-ms", "--resident-window-budget", "--admit-prefix-wait-ms",
         "--expert-heat-pass-cap", "--expert-profile", "--long-micro-per-stage", "--prefill-slots",
         "--max-batch-tokens", "--mmproj", "--expert-peer-fetch", "--long-dataflow-peer",
         "--spec-depth-stop", "--log-file"]


def read_argv(path):
    with open(path, "rb") as f:
        data = f.read()
    if b"\0" in data:
        return [x.decode(errors="replace") for x in data.split(b"\0") if x]
    return [x.strip() for x in data.decode(errors="replace").splitlines() if x.strip()]


def record_shape(toks):
    """the production argv with the record run's values: states 0, micro 3072, nothing stripped"""
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t in STRIP:
            i += 2 if (i + 1 < len(toks) and not toks[i + 1].startswith("--")) else 1
            continue
        if t in ("--prefix-cache-states", "--long-pipeline-micro", "--port"):
            nxt = toks[i + 1] if i + 1 < len(toks) else "0"
            if t == "--prefix-cache-states":
                out += [t, "0"]
            elif t == "--long-pipeline-micro":
                out += [t, "3072"]
            else:
                out += [t, "8097"]
            i += 2
            continue
        out.append(t)
        i += 1
    if "--port" not in out:
        out[1:1] = ["--port", "8097"]
    return out


def build(arm):
    toks = read_argv(PROD_ARGV)
    if ARM_GROUPS[arm] is None:
        out = [t for t in toks]
        if "--port" in out:
            out[out.index("--port") + 1] = "8097"
        else:
            out[1:1] = ["--port", "8097"]
        return out
    out = record_shape(toks)
    extra = []
    for g in ARM_GROUPS[arm]:
        extra += GROUPS[g]
    # record_shape forces `--prefix-cache-states 0`; a group that re-adds the flag must
    # change that occurrence in place, or the later `0` would win the parse.
    if "--prefix-cache-states" in extra:
        k = extra.index("--prefix-cache-states")
        val = extra[k + 1]
        del extra[k:k + 2]
        out[out.index("--prefix-cache-states") + 1] = val
    if extra:
        j = out.index("--model-name") if "--model-name" in out else 2
        out[j:j] = extra
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="A0", choices=sorted(ARM_GROUPS))
    p.add_argument("--print", action="store_true", dest="do_print")
    a = p.parse_args()
    argv = build(a.arm)
    if a.do_print:
        print("\n".join(argv))
        sys.exit(0)
    os.makedirs("/data/cache/conv-tier-r8b", exist_ok=True)
    if not os.path.exists("/data/work/profiles/r8b.bin"):
        os.system("cp /data/work/expert-profile-legion.bin /data/work/profiles/r8b.bin")
    os.execv(argv[0], argv)
