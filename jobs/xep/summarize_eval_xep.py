"""Summarize LIBERO-Recovery xep evals: success per run / arm / suite (+ paired-vs-none per scene)."""
import json, sys, collections
from pathlib import Path

root = Path("/mnt/cpfs/workspace/memory-openwam/outputs/eval_xep")
runs = sys.argv[1:] or sorted(p.name for p in root.iterdir() if p.is_dir())
for run in runs:
    per_arm = {}
    for arm_dir in sorted((root / run).iterdir()):
        if not arm_dir.is_dir() or arm_dir.name == "logs":
            continue
        recs = [json.loads(l) for f in arm_dir.glob("results_shard*.jsonl") for l in f.read_text().splitlines() if l.strip()]
        recs = [r for r in recs if r.get("success") is not None]
        per_arm[arm_dir.name] = {r["tag"]: r for r in recs}
        by = collections.defaultdict(lambda: [0, 0])
        for r in recs:
            for k in ("all", r["suite"]):
                by[k][0] += int(r["success"]); by[k][1] += 1
        print(f"{run:40s} {arm_dir.name:9s} " + "  ".join(f"{k} {a}/{n} ({100*a/max(n,1):.1f}%)" for k, (a, n) in sorted(by.items())))
    if "paired" in per_arm and "none" in per_arm:
        common = set(per_arm["paired"]) & set(per_arm["none"])
        both = sum(per_arm["paired"][t]["success"] and per_arm["none"][t]["success"] for t in common)
        only_p = sum(per_arm["paired"][t]["success"] and not per_arm["none"][t]["success"] for t in common)
        only_n = sum(per_arm["none"][t]["success"] and not per_arm["paired"][t]["success"] for t in common)
        print(f"{'':40s} paired vs none on {len(common)} common scenes: both {both}, only paired {only_p}, only none {only_n}")
