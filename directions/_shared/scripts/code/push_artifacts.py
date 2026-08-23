#!/usr/bin/env python
"""
OPERA P4 — đẩy artefact từ pod (hgx45/47) về hub trên hgx046 qua HTTP PUT.

Node hgx45/47 có thể bị thu hồi bất cứ lúc nào (hostPath node-local), nên:
  - CSV/JSON của run (out_p4/<tag>*) upload mỗi vòng;
  - mỗi ckpt/<tag>/step_* đóng tar.gz upload MỘT lần (marker /tmp/.up_<tag>_<step>);
    bỏ qua dir mới ghi <180s (đang save/encode) trừ khi --interval 0 (one-shot
    cuối run: ép upload tất cả, kể cả dir mới nhất).

Dùng: chạy nền với --interval 600 trong lúc train; gọi lại --interval 0 sau khi
train xong để chốt sổ.
"""

import argparse
import glob
import io
import os
import tarfile
import time
import urllib.request


def put(hub, rel, data):
    req = urllib.request.Request(f"{hub}/{rel}", data=data, method="PUT")
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.status


def upload_round(ws, tag, hub, force):
    for f in sorted(glob.glob(os.path.join(ws, "out_p4", f"{tag}*"))):
        try:
            with open(f, "rb") as fh:
                put(hub, f"out_p4/{os.path.basename(f)}", fh.read())
        except Exception as e:
            print(f"[push] FAIL {f}: {e}", flush=True)
    for d in sorted(glob.glob(os.path.join(ws, "ckpt", tag, "step_*"))):
        if not os.path.isdir(d):
            continue
        b = os.path.basename(d)
        mark = f"/tmp/.up_{tag}_{b}"
        if os.path.exists(mark):
            continue
        if not force and time.time() - os.path.getmtime(d) < 180:
            continue
        try:
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                tar.add(d, arcname=b)
            put(hub, f"ckpt/{tag}/{b}.tgz", buf.getvalue())
            open(mark, "w").close()
            print(f"[push] ckpt {tag}/{b} ({buf.tell() >> 20} MB)", flush=True)
        except Exception as e:
            print(f"[push] FAIL ckpt {b}: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--hub", required=True, help="http://<ip>:8899")
    ap.add_argument("--interval", type=int, default=600,
                    help="0 = one-shot ép upload tất cả rồi thoát")
    args = ap.parse_args()
    hub = args.hub.rstrip("/")
    if args.interval == 0:
        upload_round(args.ws, args.tag, hub, force=True)
        print("[push] final round done", flush=True)
        return
    while True:
        time.sleep(args.interval)
        upload_round(args.ws, args.tag, hub, force=False)


if __name__ == "__main__":
    main()
