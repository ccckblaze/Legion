"""A stand-in for the engine, so wallmix.py can be exercised without a GPU window.

It speaks just enough of the surface the fixture uses: /metrics in the exposition format, and
POST /v1/chat/completions as a server-sent stream that carries deltas, a finish_reason chunk and a
final usage chunk. Two knobs make the fixture's round logic testable:

  MOCK_COLD_S   a prompt row (max_tokens <= 5) takes this many seconds before it lands, so a round
                can end because the prompts landed rather than because WM_BOX capped it;
  /metrics reports legion_engine_running from the streams actually open, so wait_drain() has
                something to wait for.
"""
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DONE = []
START = time.time()
COLD_S = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
LOCK = threading.Lock()
ACTIVE = 0


def running():
    with LOCK:
        return ACTIVE


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        raw = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/metrics":
            up = time.time() - START
            body = (
                "legion_engine_running %d\nlegion_engine_waiting %d\n"
                "legion_engine_wall_grants %d\nlegion_engine_wall_rounds %d\n"
                "legion_engine_wall_ms %d\nlegion_engine_wall_blocked 0\n"
                "legion_engine_wall_max_rows 2\nlegion_engine_wall_max_budget_ms 63000\n"
                '# HELP x\nlegion_engine_model_bytes{phase="prefill"} %.1f\n'
                'legion_engine_model_bytes{phase="decode"} %.1f\n'
                'legion_engine_model_bytes{phase="draft"} 1.0e9\n' % (
                    running(), 0, int(up // 60), int(up * 10), int(up * 1400),
                    up * 7.8e10, up * 6.0e10))
            return self._send(200, body, "text/plain; version=0.0.4")
        return self._send(200, '{"status":"ok"}')

    def _open(self):
        # axum streams SSE with chunked framing, so the mock must too: the fixture decodes frames
        # rather than reading a terminated connection, and a mock that skipped the framing would let a
        # reader pass that the engine breaks.
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _frame(self, raw):
        self.wfile.write(b"%X\r\n" % len(raw))
        self.wfile.write(raw)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def _chunk(self, obj):
        self._frame(("data: %s\n\n" % json.dumps(obj)).encode())

    def _end(self):
        self._frame(b"data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        b = json.loads(self.rfile.read(n) or b"{}")
        pt = max(1, len((b.get("messages") or [{}])[-1].get("content") or "") // 3)
        with LOCK:
            global ACTIVE
            ACTIVE += 1
        try:
            self._row(b, pt)
        except Exception as e:
            DONE.append(("error", str(e)[:80]))
        finally:
            with LOCK:
                ACTIVE -= 1

    def _row(self, b, pt):
        if b.get("max_tokens", 1) > 5:            # a decoding row: it emits max_tokens of them
            self._open()
            try:
                for i in range(int(b["max_tokens"])):
                    time.sleep(0.03)
                    self._chunk({"choices": [{"delta": {"content": "tok%d " % i}, "index": 0}]})
                self._chunk({"choices": [{"delta": {}, "index": 0, "finish_reason": "length"}]})
                if b.get("stream_options"):
                    self._chunk({"choices": [], "usage": {"prompt_tokens": pt,
                                                           "completion_tokens": int(b["max_tokens"])}})
                self._end()
            except Exception:
                DONE.append(("dec-closed-at", round(time.time() - START, 1)))
            return
        if not b.get("stream"):                   # the calibration probe wants plain JSON
            return self._send(200, json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "ok"},
                              "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": pt, "completion_tokens": 1}}))
        # a prompt row: it burns for COLD_S before its first token, and closing the socket does not
        # interrupt it, which is the engine behaviour the round logic now has to work around.
        self._open()
        t0 = time.time()
        while time.time() - t0 < COLD_S:
            time.sleep(0.2)
        self._chunk({"choices": [{"delta": {"content": "x"}, "index": 0}]})
        self._chunk({"choices": [{"delta": {}, "index": 0, "finish_reason": "stop"}]})
        if b.get("stream_options"):
            self._chunk({"choices": [], "usage": {"prompt_tokens": pt, "completion_tokens": 1}})
        self._end()
        DONE.append(("cold-landed-at", round(time.time() - START, 1)))


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8099
    print("mock on %d, cold rows take %.1f s" % (port, COLD_S), flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
