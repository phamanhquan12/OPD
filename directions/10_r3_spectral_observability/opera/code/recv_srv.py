#!/usr/bin/env python3
"""OPERA P4 — hub pod trên hgx046.

GET  : phục vụ file dưới --root (bootstrap workspace cho pod hgx45/47)
PUT  : nhận artefact (ckpt/out_p4) từ pod train, ghi vào --root/incoming
       — bảo hiểm node hgx45/47 có thể bị thu hồi bất cứ lúc nào.
Chỉ lắng nghe trong mạng pod nội bộ cluster; workspace không chứa bí mật.
"""
import argparse
import http.server
import os
import socketserver
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.expanduser("~/projects/opera"))
ap.add_argument("--port", type=int, default=8899)
_args = ap.parse_args()
ROOT = _args.root
INC = os.path.join(ROOT, "incoming")


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def do_PUT(self):
        n = int(self.headers.get("Content-Length", 0))
        rel = os.path.normpath(self.path.lstrip("/"))
        if rel.startswith(".."):
            self.send_response(403)
            self.end_headers()
            return
        dst = os.path.join(INC, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        left, ch = n, 1 << 20
        with open(dst + ".part", "wb") as f:
            while left > 0:
                c = self.rfile.read(min(ch, left))
                if not c:
                    break
                f.write(c)
                left -= len(c)
        os.replace(dst + ".part", dst)
        self.send_response(201)
        self.end_headers()
        sys.stderr.write(f"[recv] {rel} {n >> 20} MB\n")
        sys.stderr.flush()

    def log_message(self, *a):
        pass


socketserver.ThreadingTCPServer.allow_reuse_address = True
with socketserver.ThreadingTCPServer(("0.0.0.0", 8899), H) as s:
    s.serve_forever()
