"""Verify the RMBench download against the hub: LFS files by sha256, small files by git blob sha1.

    env -u ALL_PROXY -u all_proxy OpenWAM/.venv/bin/python scripts/verify_rmbench.py [dest] [--delete-bad]

Writes <dest>/verify_report.json. Bad files are listed (and removed with --delete-bad so a re-run of
download_rmbench.py fetches them again).
"""
import concurrent.futures as cf
import hashlib
import json
import os
import sys

import requests

MIRROR = "https://hf-mirror.com"
REPO = "TianxingChen/RMBench"
args = [a for a in sys.argv[1:] if not a.startswith("--")]
DEST = args[0] if args else "/mnt/cpfs/shared/datasets/rmbench/v1"
DELETE_BAD = "--delete-bad" in sys.argv
TASKS = ["battery_try", "blocks_ranking_try", "cover_blocks", "press_button", "put_back_block", "rearrange_blocks",
         "swap_T", "swap_blocks", "classify_blocks", "observe_and_pickup", "place_block_mat", "storage_blocks"]


def check(entry):
    path = os.path.join(DEST, entry["path"])
    if not os.path.isfile(path):
        return entry["path"], "missing"
    if os.path.getsize(path) != int(entry["size"]):
        return entry["path"], "size"
    lfs = entry.get("lfs")
    if lfs:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(16 << 20), b""):
                h.update(chunk)
        ok = h.hexdigest() == lfs["oid"]
    else:
        with open(path, "rb") as f:
            data = f.read()
        ok = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == entry["oid"]
    return entry["path"], "ok" if ok else "hash"


def main():
    entries = []
    for t in TASKS:
        r = requests.get(f"{MIRROR}/api/datasets/{REPO}/tree/main/data/{t}/demo_clean?recursive=true", timeout=120)
        r.raise_for_status()
        entries += [x for x in r.json() if x["type"] == "file"]
    results = {}
    with cf.ThreadPoolExecutor(16) as ex:
        for i, (p, st) in enumerate(ex.map(check, entries)):
            results[p] = st
            if st != "ok":
                print("BAD", st, p, flush=True)
                if DELETE_BAD and st in ("size", "hash"):
                    os.remove(os.path.join(DEST, p))
            if i % 200 == 0:
                print(f"[{i + 1}/{len(entries)}]", flush=True)
    bad = {p: s for p, s in results.items() if s != "ok"}
    report = {"repo": REPO, "files": len(results), "ok": len(results) - len(bad), "bad": bad}
    with open(os.path.join(DEST, "verify_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "bad"}), "bad:", len(bad), flush=True)


if __name__ == "__main__":
    main()
