"""Serve live read-only benchmark progress, or export the finished analysis."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from serve_training import read_events


ROOT = Path(__file__).resolve().parent


def build_page(results=None):
    payload = json.dumps(results, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return (ROOT / "benchmark.template.html").read_text(encoding="utf-8").replace("__RESULTS__", payload)


def serve(folder, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/benchmark.html"):
                self.respond(build_page().encode("utf-8"), "text/html")
            elif self.path == "/progress.json":
                self.respond(json.dumps(read_events(folder, "progress.jsonl")).encode("utf-8"), "application/json")
            elif self.path == "/results.json" and (folder / "results.json").exists():
                self.respond((folder / "results.json").read_bytes(), "application/json")
            elif self.path in ("/lab.html", "/architecture.html", "/training.html"):
                self.respond((ROOT / self.path[1:]).read_bytes(), "text/html")
            else:
                self.send_error(404)

        def respond(self, content, media):
            self.send_response(200)
            self.send_header("Content-Type", media + "; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as http:
        print(f"AXIOM-1 benchmark: http://127.0.0.1:{port}/ | {folder}", flush=True)
        http.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export:
        results = json.loads((args.run / "results.json").read_bytes())
        args.export.write_text(build_page(results), encoding="utf-8")
    else:
        serve(args.run.resolve(), args.port)
