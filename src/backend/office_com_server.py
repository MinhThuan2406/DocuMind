"""Lightweight Windows HTTP bridge exposing local Microsoft Office COM -> PDF for Docker.

Run on the Windows host (where Microsoft Word, Excel, and PowerPoint are installed):
    python src/backend/office_com_server.py
"""

from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from backend.parsing.pre_processing.office_com import _SUPPORTED_EXTS, convert_local_com  # noqa: E402


class _OfficeCOMHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[office-com] {self.address_string()} - {fmt % args}", flush=True)

    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/health":
            self._send_json(200, {"status": "ok", "platform": sys.platform})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path.rstrip("/") != "/convert":
            self._send_json(404, {"error": "Not found"})
            return

        qs = urllib.parse.parse_qs(parsed.query)
        raw_name = (qs.get("filename") or ["document.docx"])[0]
        safe_name = Path(raw_name).name or "document.docx"
        ext = Path(safe_name).suffix.lower()
        if ext not in _SUPPORTED_EXTS:
            self._send_json(400, {"error": f"Unsupported file extension: {ext!r}"})
            return

        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            self._send_json(400, {"error": "Empty request body"})
            return
        data = self.rfile.read(length)

        try:
            with tempfile.TemporaryDirectory(prefix="office_com_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                src = tmp_root / safe_name
                dst = tmp_root / f"{src.stem}.pdf"
                src.write_bytes(data)
                convert_local_com(src, dst)
                pdf_bytes = dst.read_bytes()
                sidecar = dst.with_suffix(".word_comments.json")
                sidecar_b64 = base64.b64encode(sidecar.read_bytes()).decode("ascii") if sidecar.is_file() else ""
        except Exception as exc:
            traceback.print_exc()
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/pdf")
        self.send_header("Content-Length", str(len(pdf_bytes)))
        if sidecar_b64:
            self.send_header("X-Word-Comments-B64", sidecar_b64)
        self.end_headers()
        self.wfile.write(pdf_bytes)


def main() -> None:
    if sys.platform != "win32":
        raise SystemExit("office_com_server.py must run on Windows with Microsoft Office installed.")
    host = os.getenv("OFFICE_COM_HOST", "0.0.0.0")
    port = int(os.getenv("OFFICE_COM_PORT", "8001"))
    server = ThreadingHTTPServer((host, port), _OfficeCOMHandler)
    print(f"[office-com] Listening on http://{host}:{port} (GET /health, POST /convert?filename=...)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[office-com] Shutting down...", flush=True)
        server.server_close()


if __name__ == "__main__":
    main()
