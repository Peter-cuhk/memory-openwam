"""Download RMBench demo_clean (TianxingChen/RMBench) via hf-mirror into shared/datasets/rmbench/v1.

hf-mirror's paginated tree API points "next" links at huggingface.co (unreachable here), so we list
each task's demo_clean directory (<1000 entries) ourselves and fetch files with a thread pool.
Resumable: files already present with the published size are skipped. Uses the HTTP proxy in env
(unset ALL_PROXY: requests without PySocks cannot use socks5h).

    env -u ALL_PROXY -u all_proxy OpenWAM/.venv/bin/python scripts/download_rmbench.py [dest]
"""
import concurrent.futures as cf
import json
import os
import sys
import time

import requests

MIRROR = "https://hf-mirror.com"
REPO = "TianxingChen/RMBench"
DEST = sys.argv[1] if len(sys.argv) > 1 else "/mnt/cpfs/shared/datasets/rmbench/v1"
# The 8 MemoryWAM training tasks first, then the other 4.
TASKS = ["battery_try", "blocks_ranking_try", "cover_blocks", "press_button", "put_back_block", "rearrange_blocks",
         "swap_T", "swap_blocks", "classify_blocks", "observe_and_pickup", "place_block_mat", "storage_blocks"]
S = requests.Session()


def get_json(url):
    for i in range(10):
        try:
            r = S.get(url, timeout=120)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            print("list retry", i, url, repr(e)[:200], flush=True)
            time.sleep(5 * (i + 1))
    raise RuntimeError(url)


def fetch(path, size):
    out = os.path.join(DEST, path)
    if os.path.isfile(out) and os.path.getsize(out) == size:
        return path, size, "skip"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".part"
    url = f"{MIRROR}/datasets/{REPO}/resolve/main/{path}"
    for i in range(10):
        try:
            with S.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(8 << 20):
                        f.write(chunk)
            got = os.path.getsize(tmp)
            if got != size:
                raise IOError(f"size {got} != {size}")
            os.replace(tmp, out)
            return path, size, "ok"
        except Exception as e:  # noqa: BLE001
            print("dl retry", i, path, repr(e)[:200], flush=True)
            time.sleep(5 * (i + 1))
    return path, size, "FAIL"


def main():
    files = []
    for t in TASKS:
        d = get_json(f"{MIRROR}/api/datasets/{REPO}/tree/main/data/{t}/demo_clean?recursive=true")
        fs = [(x["path"], int(x["size"])) for x in d if x["type"] == "file"]
        print(f"{t}: {len(fs)} files {sum(s for _, s in fs) / 2**30:.2f} GiB", flush=True)
        files += fs
    os.makedirs(DEST, exist_ok=True)
    with open(os.path.join(DEST, "file_list.json"), "w") as f:
        json.dump(files, f)
    total = sum(s for _, s in files)
    print(f"TOTAL {len(files)} files {total / 2**30:.2f} GiB", flush=True)
    done, t0, fails = 0, time.time(), []
    with cf.ThreadPoolExecutor(int(os.environ.get("DL_THREADS", "32"))) as ex:
        for i, (p, s, st) in enumerate(ex.map(lambda a: fetch(*a), files)):
            done += s
            if st == "FAIL":
                fails.append(p)
            if i % 50 == 0 or st == "FAIL":
                el = time.time() - t0
                print(f"[{i + 1}/{len(files)}] {done / 2**30:.1f}/{total / 2**30:.1f} GiB "
                      f"{done / 2**20 / max(el, 1):.0f} MiB/s {st} {p}", flush=True)
    print("FAILED", fails, flush=True)
    print("DONE" if not fails else "INCOMPLETE", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
