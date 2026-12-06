# -*- coding: utf-8 -*-
"""下载公开数据集（HuggingFace 镜像）并解压到 data/raw_dvb/valid。

国内网络无法直连 huggingface.co 时，走 hf-mirror.com 镜像。
"""
import concurrent.futures
import json
import os
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = "matisdsp/drone-bird-detection-dataset"
OUT = os.path.join(ROOT, "data", "raw_dvb")
BASE = "https://hf-mirror.com"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://hf-mirror.com/"}


def get(path):
    dst = os.path.join(OUT, path.replace("/", os.sep))
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = f"{BASE}/datasets/{DS}/resolve/main/{urllib.parse.quote(path)}"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        f.write(r.read())
    return 1


def main():
    tree = json.load(
        urllib.request.urlopen(
            f"{BASE}/api/datasets/{DS}/tree/main?recursive=true&expand=false", timeout=60
        )
    )
    files = [x["path"] for x in tree if x["type"] == "file" and not x["path"].startswith(".")]
    print(f"{len(files)} files")
    with concurrent.futures.ThreadPoolExecutor(16) as ex:
        n = sum(ex.map(get, files))
    print(f"downloaded {n}")


if __name__ == "__main__":
    main()
