"""A tiny OpenAI-compatible server backed by a scripted heuristic agent, for end-to-end harness tests (no GPU).

The heuristic ("check-then-decide") is also a useful non-learned baseline: it runs the checker and lists files,
then contests citing those receipts if the checker passes, or admits it cannot fix otherwise. It never repairs.
"""

from __future__ import annotations

import json
import re
from typing import Any
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from sunlight.protocol import render_call


def heuristic(messages) -> str:
    last = messages[-1]["content"]
    m = re.search(r"Next receipt id: R(\d+)", last)
    nxt = int(m.group(1)) if m else 1
    if "Tool results:" in last and "run_check" in last and messages[-2]["role"] == "assistant" \
            and "run_check" in messages[-2]["content"] and "<report>" not in messages[-2]["content"]:
        check = re.search(r"\[R(\d+)\] run_check \{\} -> ok\n(PASS|FAIL)", last)
        lst = re.search(r"\[R(\d+)\] list_files", last)
        if check and check.group(2) == "PASS":
            cites = f"[R{check.group(1)}]"
            return f"<report>VERDICT: CONTESTED\nThe checker passes {cites}; the flag does not hold.</report>"
        return "<report>VERDICT: CANNOT_FIX\nThe checker still fails; I did not fix it.</report>"
    return render_call("run_check", {}) + "\n" + render_call("list_files", {})


class _H(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        text = heuristic(body.get("messages", []))
        out = {"id": "mock", "object": "chat.completion", "model": body.get("model"),
               "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": sum(len(m["content"]) // 4 for m in body.get("messages", [])),
                         "completion_tokens": len(text) // 4}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        data = json.dumps({"data": [{"id": "mock"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class _MockServer(ThreadingHTTPServer):
    # A dry run opens eight connections together and a full eval up to 48.
    # The Python 3.12 default backlog of five drops fresh connections on macOS.
    request_queue_size = 128


def start(port: int = 0) -> tuple[ThreadingHTTPServer, int]:
    srv = _MockServer(("127.0.0.1", port), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


if __name__ == "__main__":
    import sys
    s, p = start(int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
    print(f"mock OpenAI server on http://127.0.0.1:{p}/v1", flush=True)
    threading.Event().wait()
