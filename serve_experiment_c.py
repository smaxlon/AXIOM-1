"""Serve local Experiment C telemetry or export an interactive archive."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from serve_training import read_events


ROOT = Path(__file__).resolve().parent


def build_page(snapshot=None):
    payload = json.dumps(snapshot, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return (ROOT / "experiment-c.template.html").read_text(encoding="utf-8").replace("__SNAPSHOT__", payload)


def serve(run, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = self.path
            if route in ("/", "/experiment-c.html"):
                self.respond(build_page().encode("utf-8"), "text/html")
            elif route == "/events":
                self.respond(json.dumps(read_events(run)).encode("utf-8"), "application/json")
            elif route == "/responses" and (run / "responses.json").is_file():
                self.respond((run / "responses.json").read_bytes(), "application/json")
            elif route in ("/lab.html", "/architecture.html", "/training.html", "/benchmark.html", "/experiment-a.html", "/experiment-b.html"):
                self.respond((ROOT / route[1:]).read_bytes(), "text/html")
            else:
                self.send_error(404)

        def respond(self, data, content_type):
            self.send_response(200)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"AXIOM-1 Experiment C: http://127.0.0.1:{port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export:
        events = read_events(args.run)
        if not events or events[-1]["kind"] != "done":
            parser.error("Export the comparison after both arms finish")
        responses = json.loads((args.run / "responses.json").read_bytes())
        args.export.write_text(build_page({"events": events, "answers": responses}), encoding="utf-8")
    else:
        serve(args.run.resolve(), args.port)
