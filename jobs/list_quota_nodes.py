# /// script
# dependencies = [
#   "alibabacloud-credentials==1.0.9",
#   "alibabacloud-tea-openapi==0.4.5",
#   "alibabacloud-paistudio20220112==2.5.0",
#   "python-dotenv==1.2.2",
# ]
# ///
"""Read-only: GPUs per node of a PAI quota (total / used / free), to place 8-PPU jobs on partially used nodes
instead of splitting an idle 16-PPU node (user rule 2026-09-26). Usage: uv run list_quota_nodes.py [quota_id]"""
import os, sys
from dotenv import load_dotenv
load_dotenv("/mnt/cpfs/workspace/env/aliyun.env", override=True)
from alibabacloud_credentials.client import Client as CredClient
from alibabacloud_tea_openapi.models import Config
from alibabacloud_paistudio20220112.client import Client
from alibabacloud_paistudio20220112 import models as m
args = [a for a in sys.argv[1:] if not a.startswith("--") and not a.isdigit()]
quota = args[0] if args else "quota17z1v62yqp0"
c = Client(Config(credential=CredClient(), region_id="cn-wulanchabu", endpoint="pai.cn-wulanchabu.aliyuncs.com"))
nodes, page = [], 1
while True:
    r = c.list_nodes(m.ListNodesRequest(quota_id=quota, page_number=page, page_size=100, verbose=True))
    batch = r.body.nodes or []
    nodes += batch
    if len(batch) < 100: break
    page += 1
if os.environ.get("DUMP_ONE"):
    import json; print(json.dumps(nodes[0].to_map(), ensure_ascii=False, indent=1)[:3000]); sys.exit(0)
rows = []
for n in nodes:
    d = n.to_map()
    tot = int(d.get("GPU") or 0); used = int(d.get("RequestGPU") or 0)
    rows.append((tot - used, d.get("NodeName"), tot, used, d.get("NodeStatus"), f"workloads={d.get('WorkloadNum')}"))
# --pick N: print the node an N-PPU single-node job should go to (user rule 2026-09-26): the partially used node
# with the fewest free GPUs that still fits N (best fit), never splitting an idle 16-PPU node unless no partial node
# fits -- then an idle node is returned (pair a second N-PPU job onto it later). Prints nothing if nothing fits.
if "--pick" in sys.argv:
    need = int(sys.argv[sys.argv.index("--pick") + 1])
    # Jobs pinned in the last 20 min may not show in the node usage yet: effective free = min(reported free,
    # free-before-the-first-recent-pin - 8 per recent pin), read from pai_yaml/pinned_nodes.txt
    # ("node epoch name free_before"). A just-pinned idle node thus counts as a half-used node with 8 left,
    # so the next 8-PPU job pairs onto it instead of splitting another idle node.
    import time
    pins = {}
    log = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pai_yaml", "pinned_nodes.txt")
    if os.path.exists(log):
        for line in open(log):
            f = line.split()
            if len(f) >= 3 and time.time() - float(f[1]) < 1200:  # every recent pin counts, even --node ones ("NA")
                pins.setdefault(f[0], []).append((float(f[1]), int(f[3]) if len(f) >= 4 and f[3].isdigit() else None))
    eff = []
    for free, name, tot, used, st, extra in rows:
        if name in pins:
            known = [fb for _, fb in sorted(pins[name], key=lambda x: x[0]) if fb is not None]
            first_before = known[0] if known else free  # no recorded value: assume the report predates the pins
            free = min(free, first_before - 8 * len(pins[name]))
            used = tot - free
        eff.append((free, name, tot, used, st, extra))
    ok = [r for r in eff if str(r[4]) == "Ready" and r[0] >= need]
    partial = sorted([r for r in ok if r[3] > 0], key=lambda r: (r[0], r[1]))
    idle = sorted([r for r in ok if r[3] == 0], key=lambda r: r[1])
    pick = (partial or idle or [None])[0]
    if pick: print(pick[1], "partial" if partial else "idle", f"free={pick[0]}")
    sys.exit(0)
print(f"quota {quota}: {len(rows)} nodes")
print("free  total used  status      node")
for free, name, tot, used, st, mt in sorted(rows, key=lambda x: (-x[0], x[1] or "")):
    print(f"{free:4d} {tot:5d} {used:4d}  {str(st):10s}  {name}  {mt or ''}")
