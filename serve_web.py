"""Local static dev server for `web/` mirroring Cloudflare Pages `_headers`.

Serves `web/` with Cross-Origin-Opener-Policy & Cross-Origin-Embedder-Policy
headers by default so `SharedArrayBuffer` (multi-threaded WASM SIMD) is enabled,
matching Cloudflare Pages (`web/_headers`). Pass `--no-coop` to verify the
single-threaded WASM fallback on plain static servers.

Usage:
    .venv/bin/python serve_web.py
    .venv/bin/python serve_web.py --port 8081 --no-coop
"""

from __future__ import annotations

import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent / "web"


class CoopCoepHandler(SimpleHTTPRequestHandler):
    enable_coop: bool = True

    def end_headers(self) -> None:
        if self.enable_coop:
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve PS-4 browser OCR demo locally.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--no-coop",
        action="store_true",
        help="Omit COOP/COEP headers to test single-threaded WASM fallback.",
    )
    args = parser.parse_args()

    handler_cls = type(
        "ConfiguredHandler",
        (CoopCoepHandler,),
        {"enable_coop": not args.no_coop},
    )
    handler = functools.partial(handler_cls, directory=str(WEB_DIR))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    mode = "COOP/COEP ON (multi-threaded WASM)" if not args.no_coop else "COOP/COEP OFF (1-thread fallback)"
    print(f"Serving {WEB_DIR} at http://{args.host}:{args.port} [{mode}]")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
