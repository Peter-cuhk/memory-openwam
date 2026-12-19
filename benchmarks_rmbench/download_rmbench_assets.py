#!/usr/bin/env python3
"""Download RMBench simulator assets (embodiments/**, objects/**) from the HF dataset
``TianxingChen/RMBench`` through hf-mirror.com, into <RMBench>/assets/.

Equivalent to RMBench's ``assets/_download.py`` (snapshot_download with
allow_patterns=["embodiments/**", "objects/**"]) but works on this cluster:
huggingface.co is blocked and hf-mirror's recursive/paginated tree API returns "next"
links to huggingface.co, so we walk the tree one directory at a time (non-recursive)
and rewrite any pagination link back to hf-mirror.

Stdlib only; honours HTTPS_PROXY. Unset ALL_PROXY/all_proxy (socks5h) before running.
Re-runnable: files whose size already matches are skipped.

Speed: hf-mirror via the proxy is ~0.1-0.6 MB/s here, while the ModelScope mirror
``keithyc/RMBench_sim`` (assets/ subset, same bytes) is ~45 MB/s when fetched WITHOUT the
proxy. So the file list comes from HF (authoritative), and each file is fetched from
ModelScope when it has the same path+size there, else from hf-mirror.

Usage:
  env -u ALL_PROXY -u all_proxy python3 download_rmbench_assets.py \
      --dest /mnt/cpfs/workspace/RMBench/assets [--workers 8]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

REPO = "TianxingChen/RMBench"
MIRROR = "https://hf-mirror.com"
MS_TREE = ("https://www.modelscope.cn/api/v1/datasets/keithyc/RMBench_sim/repo/tree"
           "?Revision=master&Root=/&Recursive=true&PageNumber=1&PageSize=2000")
MS_FILE = "https://www.modelscope.cn/api/v1/datasets/keithyc/RMBench_sim/repo?Revision=master&FilePath="
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # ModelScope: no proxy
MS_SIZES: dict[str, int] = {}
ROOTS = ("embodiments", "objects")


def _get(url: str, timeout: float = 120.0, direct: bool = False) -> tuple[bytes, dict]:
    last = None
    opener = _DIRECT if direct else urllib.request.build_opener()
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "rmbench-asset-fetch/1.0"})
            with opener.open(req, timeout=timeout) as resp:
                return resp.read(), dict(resp.headers)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"GET failed after retries: {url}: {last}")


def list_dir(path: str) -> list[dict]:
    url = f"{MIRROR}/api/datasets/{REPO}/tree/main/{urllib.parse.quote(path)}"
    out: list[dict] = []
    while url:
        body, headers = _get(url)
        out.extend(json.loads(body))
        link = headers.get("Link") or headers.get("link") or ""
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1).replace("https://huggingface.co", MIRROR) if m else ""
    return out


def walk(root: str) -> list[dict]:
    files, stack = [], [root]
    while stack:
        d = stack.pop()
        for item in list_dir(d):
            if item["type"] == "directory":
                stack.append(item["path"])
            else:
                files.append(item)
    return files


def download(item: dict, dest: str) -> tuple[str, int, str]:
    rel = item["path"]
    size = int(item.get("size") or 0)
    target = os.path.join(dest, rel)
    if os.path.isfile(target) and os.path.getsize(target) == size:
        return rel, size, "skip"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if MS_SIZES.get("assets/" + rel) == size:
        data, _ = _get(MS_FILE + urllib.parse.quote("assets/" + rel), timeout=600, direct=True)
        src = "ms"
    else:
        url = f"{MIRROR}/datasets/{REPO}/resolve/main/{urllib.parse.quote(rel)}"
        data, _ = _get(url, timeout=1800)
        src = "hf"
    if size and len(data) != size:
        raise RuntimeError(f"size mismatch for {rel}: got {len(data)} expected {size}")
    tmp = target + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, target)
    return rel, len(data), src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    for var in ("ALL_PROXY", "all_proxy"):
        os.environ.pop(var, None)

    try:
        body, _ = _get(MS_TREE, direct=True)
        for f in json.loads(body)["Data"]["Files"]:
            if f.get("Type") != "tree":
                MS_SIZES[f["Path"]] = int(f.get("Size") or 0)
        print(f"[list] modelscope mirror: {len(MS_SIZES)} files", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[list] modelscope listing failed ({exc}); using hf-mirror only", flush=True)

    files: list[dict] = []
    for root in ROOTS:
        found = walk(root)
        print(f"[list] {root}: {len(found)} files, {sum(int(f.get('size') or 0) for f in found)/2**20:.1f} MiB", flush=True)
        files.extend(found)
    with open(os.path.join(args.dest, "_hf_file_list.json"), "w") as f:
        json.dump([[x["path"], x.get("size"), (x.get("lfs") or {}).get("oid")] for x in files], f, indent=0)

    done = skipped = 0
    nbytes = 0
    t0 = time.time()
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(download, it, args.dest) for it in files]
        for fut in cf.as_completed(futs):
            rel, n, status = fut.result()
            done += 1
            skipped += status == "skip"
            nbytes += n if status != "skip" else 0
            if status == "hf":
                print(f"[hf] {rel} {n/2**20:.1f} MiB", flush=True)
            if done % 50 == 0 or done == len(files):
                print(f"[dl] {done}/{len(files)} (skipped {skipped}) {nbytes/2**20:.0f} MiB in {time.time()-t0:.0f}s", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
