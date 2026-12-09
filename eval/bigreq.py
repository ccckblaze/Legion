#!/usr/bin/env python3.11
"""bigreq.py - one request of a chosen prompt size: the liveness probe for admission changes.

A hold, a queue or a scheduler veto that never clears looks like nothing at all from the outside:
the HTTP handler accepts the request, the engine never runs it, the client waits. `/health` reports
`running=0 waiting=0` and the process looks idle-but-alive. The only honest judgement of an admission
change is that a request of the size it touches *comes back*, so this fixture measures the wall of one
request at a given token count, and the ladder (short, mid, full window) says which band a change ate.

usage: bigreq.py <prompt_tokens> [gen_tokens]
env: BT (timeout s, 600), BP (port, 8099), BM (model), LB_API_KEY (bearer), CPT (chars/token)
"""
import json
import os
import sys
import time
import urllib.request

# Measured on this tokenizer by coldstorm.py's calibration: chars per token, not a round number.
CHARS_PER_TOKEN = float(os.environ.get("CPT", "3.0775"))
WORDS = (
    "ledger tide anchor harbour granite meridian cassette beacon quarry estuary "
    "barometer causeway ferryway slate pylon reservoir culvert"
).split()


def body(tokens: int) -> str:
    chars = int(tokens * CHARS_PER_TOKEN)
    return " ".join(WORDS[i % len(WORDS)] for i in range(chars // 7))[:chars]


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    tokens = int(sys.argv[1])
    gen = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    port = os.environ.get("BP", "8099")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(
            {
                "model": os.environ.get("BM", "qwen3.8-flash-next-test"),
                "messages": [{"role": "user", "content": body(tokens)}],
                "max_tokens": gen,
                "temperature": 0,
            }
        ).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["LB_API_KEY"],
        },
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=float(os.environ.get("BT", "600"))) as x:
            d = json.loads(x.read().decode())
        print(
            "OK   tok=%-7d body=%4dKB wall=%6.1fs usage=%s"
            % (tokens, len(body(tokens)) // 1024, time.time() - t0, d.get("usage")),
            flush=True,
        )
        return 0
    except Exception as e:  # noqa: BLE001 - the point is to name whatever did not come back
        print(
            "FAIL tok=%-7d body=%4dKB wall=%6.1fs %s: %s"
            % (
                tokens,
                len(body(tokens)) // 1024,
                time.time() - t0,
                type(e).__name__,
                str(e)[:110],
            ),
            flush=True,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
