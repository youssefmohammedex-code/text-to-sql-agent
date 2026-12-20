"""A stand-in Ollama server that gives every chat the same reply, to check the Docker image without a model.

    python tests/fake_ollama.py 11434
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPLY = "```sql\nSELECT COUNT(*) AS customers FROM customers\n```"


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/api/chat":
            self.send_error(404)
            return
        body = json.dumps({"model": request["model"], "done": True,
                           "message": {"role": "assistant", "content": REPLY}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", int(sys.argv[1])), Handler).serve_forever()
