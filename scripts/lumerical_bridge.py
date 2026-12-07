#!/usr/bin/env python3
"""
SimuView v2.0 Optional Local Lumerical Bridge (http://127.0.0.1:8765)
Wraps Ansys Lumerical `lumapi` so SimuView can execute generated .lsf scripts
locally and return .dat / .csv S-parameter results.
"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

HOST = "127.0.0.1"
PORT = 8765

try:
    import lumapi  # type: ignore
    HAS_LUMAPI = True
except Exception:
    lumapi = None
    HAS_LUMAPI = False


class BridgeHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self._send_json(200, {"ok": True})

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"ok": True, "lumapi": HAS_LUMAPI})
        else:
            self._send_json(404, {"ok": False, "error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/run-lsf":
            self._send_json(404, {"ok": False, "error": "Not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        data = json.loads(raw)
        script = data.get("script", "")
        solver = data.get("solver", "mode")

        if not HAS_LUMAPI:
            self._send_json(
                503,
                {
                    "ok": False,
                    "error": "lumapi not found in Python environment. Run from Lumerical Python or export .lsf manually.",
                },
            )
            return

        session = lumapi.FDTD(hide=True) if solver == "fdtd" else lumapi.MODE(hide=True)
        try:
            session.eval(script)
            self._send_json(200, {"ok": True, "message": "Executed in Lumerical."})
        finally:
            session.close()


if __name__ == "__main__":
    print(f"SimuView Lumerical Bridge listening on http://{HOST}:{PORT} (lumapi={HAS_LUMAPI})")
    HTTPServer((HOST, PORT), BridgeHandler).serve_forever()
