#!/usr/bin/env python
"""
OPERA P4 — GET/PUT file với hub qua HTTP (image pod không có curl/wget).

  python fetch.py get   <hub> <rel>   <dest>      # tải 1 file
  python fetch.py untar <hub> <rel>   <destdir>   # tải .tgz và giải nén
  python fetch.py put   <hub> <local> <rel>       # đẩy 1 file lên hub (PUT)
"""

import os
import sys
import tarfile
import urllib.request


def dl(url, dest):
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    with urllib.request.urlopen(url, timeout=3600) as r, \
            open(dest + ".part", "wb") as f:
        while True:
            c = r.read(1 << 22)
            if not c:
                break
            f.write(c)
    os.replace(dest + ".part", dest)


def main():
    mode, hub = sys.argv[1], sys.argv[2].rstrip("/")
    if mode == "get":
        rel, dest = sys.argv[3], sys.argv[4]
        dl(f"{hub}/{rel}", dest)
        print(f"[fetch] {rel} -> {dest} ({os.path.getsize(dest) >> 20} MB)",
              flush=True)
    elif mode == "untar":
        rel, destdir = sys.argv[3], sys.argv[4]
        os.makedirs(destdir, exist_ok=True)
        tmp = os.path.join(destdir, ".dl.tgz")
        dl(f"{hub}/{rel}", tmp)
        with tarfile.open(tmp) as tar:
            try:
                tar.extractall(destdir, filter="fully_trusted")
            except TypeError:
                tar.extractall(destdir)
        os.remove(tmp)
        print(f"[fetch] untar {rel} -> {destdir}", flush=True)
    elif mode == "put":
        local, rel = sys.argv[3], sys.argv[4]
        with open(local, "rb") as f:
            data = f.read()
        req = urllib.request.Request(f"{hub}/{rel}", data=data, method="PUT")
        urllib.request.urlopen(req, timeout=3600).read()
        print(f"[fetch] PUT {local} -> {rel} ({len(data) >> 20} MB)", flush=True)
    else:
        raise SystemExit("mode phải là get/untar/put")


if __name__ == "__main__":
    main()
