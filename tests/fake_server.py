"""Tiny native-process fixture: authenticated HTTP/SSE and deliberate credential echoes."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        authorized = self.headers.get('Authorization') == 'Bearer ' + os.environ['BENCH_API_KEY']
        self.send_response(200 if authorized else 401)
        self.end_headers()
        self.wfile.write(b'{"data":[{"id":"test-model"}]}')

    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        authorized = self.headers.get('Authorization') == 'Bearer ' + os.environ['BENCH_API_KEY']
        self.send_response(200 if authorized else 401)
        self.end_headers()
        event = {'choices': [{'delta': {'content': 'hello'}}],
                 'usage': {'prompt_tokens': 8, 'completion_tokens': 3}}
        self.wfile.write(('data: ' + json.dumps(event) + '\n\ndata: [DONE]\n\n').encode())


if __name__ == '__main__':
    Path('server.pid').write_text(str(os.getpid()))
    print(os.environ['BENCH_API_KEY'], flush=True)
    print(os.environ['BENCH_API_KEY'], file=sys.stderr, flush=True)
    ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1])), Handler).serve_forever()
