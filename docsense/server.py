"""Local web interface."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .answer import answer

PAGE = Path(__file__).with_name("page.html")


def make_server(index, port=3000, model=None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                return self.reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
            if url.path == "/api/ask":
                question = parse_qs(url.query).get("q", [""])[0][:500]
                try:
                    result, status = answer(index, question, model), 200
                except OSError as error:  # the local model is not running
                    result, status = {"error": f"model unavailable: {error}"}, 502
                return self.reply(status, "application/json", json.dumps(result).encode())
            self.reply(404, "text/plain", b"not found")

        def reply(self, status, content_type, body):
            self.send_response(status)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
