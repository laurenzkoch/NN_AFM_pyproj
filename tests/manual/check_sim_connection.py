"""Serve a minimal endpoint for testing simulation-worker connectivity."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer


class ConnectionCheckHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/health":
            self.send_error(404, "Unknown endpoint")
            return

        body = b'{"service":"NN_AFM","status":"ok"}'

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")

    with HTTPServer(
        (args.host, args.port),
        ConnectionCheckHandler,
    ) as server:
        print(
            f"Connection check listening on {args.host}:{args.port}; "
            "endpoint=/health; stop with Ctrl+C.",
            flush=True,
        )

        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
