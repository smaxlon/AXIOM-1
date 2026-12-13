"""Serve one local training event stream or export it to an offline dashboard."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read_events(run_dir: Path, filename: str = "events.jsonl") -> list:
    path = run_dir / filename
    if not path.exists():
        return []
    raw = path.read_bytes()
    # A concurrent reader may see the final write before its newline.
    complete_lines = raw.split(b"\n")[:-1]
    return [json.loads(line) for line in complete_lines if line]


def dashboard(events: list | None = None) -> bytes:
    payload = json.dumps(events, allow_nan=False).replace("<", r"\u003c")
    return (ROOT / "training.template.html").read_text(encoding="utf-8").replace(
        "__EVENTS__", payload
    ).encode("utf-8")


def serve(run_dir: Path, port: int) -> None:
    page = dashboard()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/training.html"):
                self.respond(page, "text/html")
            elif self.path == "/events":
                self.respond(json.dumps(read_events(run_dir)).encode("utf-8"), "application/json")
            elif self.path in ("/architecture.html", "/lab.html", "/benchmark.html") and (ROOT / self.path[1:]).exists():
                self.respond((ROOT / self.path[1:]).read_bytes(), "text/html")
            else:
                self.send_error(404)

        def respond(self, content: bytes, content_type: str):
            self.send_response(200)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"AXIOM-1 dashboard: http://127.0.0.1:{port}/ | {run_dir}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export:
        events = read_events(args.run)
        if not events:
            parser.error("No recorded events to export")
        args.export.write_bytes(dashboard(events))
    else:
        serve(args.run.resolve(), args.port)
