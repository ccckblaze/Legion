#!/usr/bin/env python3.11
"""prodbase.py <argv-file-with-NUL-separated-words> - turn the production lane's real argv into an
arm delta that legion-lane.sh can carry without colliding with itself.

The lane's serve line emits a fixed set of flags BEFORE "${ARGS[@]}" (legion-lane.sh:305-313). The
last-wins dedupe in start() runs over FLAGS+EXTRA only, so a base that repeats one of those reaches
clap twice and the boot dies on "the argument '--experts <EXPERTS>' cannot be used multiple times"
(measured 2026-12-12 00:33 on the s87 chain). Dropping them is lossless: the development lane
sources the same lane.env, so lane.sh emits the same values.

Everything else - the whole --prefill-slots / --mtp-window / --spec-depth-stop / capacity line that
production accumulated - is carried through verbatim, which is the point: an arm measured against a
shape that is not production's answers nothing.
"""
import sys

ARITY = {  # 1 = takes a value, 0 = boolean; anything absent is kept with its own arity unknown
    "--model": 1, "--host": 1, "--port": 1, "--device": 1, "--gpus": 1, "--experts": 1,
    "--max-seqs": 1, "--ctx-size": 1, "--weights-fp16": 1, "--expert-heat-pass-cap": 1,
    "--model-name": 1, "--served-model-name": 1, "--api-key": 1, "--tokenizer-path": 1,
    "--lora": 1, "--lora-scaled": 1, "--mmproj": 1, "--chat-template": 1, "--instruct": 0,
    # The pipeline geometry belongs to the lane, not to the boot being copied: keeping a captured
    # "--pipeline-groups 4" would pin the card count into an arm that may boot on 2 or 6 cards.
    "--pipeline-groups": 1, "--pipeline-min-group": 1,
    "--qsa-attn-chain": 0, "--qsa-scores-tc": 0, "--ple-ops": 0, "--weights-fp16-gates": 0,
    "--hc-fuse": 0, "--long-dataflow": 0, "--long-dataflow-peer": 0,
}


def words(path):
    raw = open(path, "rb").read()
    if b"\0" in raw:
        return [w.decode("utf8", "replace") for w in raw.split(b"\0") if w]
    out = []
    for line in raw.decode("utf8", "replace").splitlines():
        out.extend(line.split())
    return out


def main():
    w = words(sys.argv[1])
    if w and not w[0].startswith("-"):      # argv[0] = the binary, then "serve"
        w = w[1:]
    if w and w[0] == "serve":
        w = w[1:]
    out, i = [], 0
    while i < len(w):
        t = w[i]
        if t in ARITY:
            i += 1 + ARITY[t]
            continue
        if t.startswith("sk-"):     # never carry a credential into a log or an argv
            i += 1
            continue
        out.append(t)
        i += 1
    sys.stdout.write(" ".join(out) + "\n")


main()
