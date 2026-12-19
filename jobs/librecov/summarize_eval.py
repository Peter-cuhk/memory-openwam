#!/usr/bin/env python3
"""Success table for librecov evals: python3 summarize_eval.py <eval_run> [<eval_run> ...]"""
import collections, glob, json, math, sys
ROOT = "/mnt/cpfs/workspace/memory-openwam/outputs/eval_librecov"
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (100 * (c - h) / d, 100 * (c + h) / d)
for run in sys.argv[1:]:
    R = [json.loads(l) for f in sorted(glob.glob(f"{ROOT}/{run}/*.jsonl")) for l in open(f)]
    done = len(glob.glob(f"{ROOT}/{run}/DONE_*")); shards = len(glob.glob(f"{ROOT}/{run}/client_*.log"))
    by = collections.defaultdict(lambda: [0, 0])
    for r in R:
        for key in ((r["arm"], r["suite"]), (r["arm"], "ALL")):
            by[key][0] += r["success"]; by[key][1] += 1
    print(f"== {run}  ({done}/{shards} shards done, {len(R)} episodes)")
    for (arm, suite), (k, n) in sorted(by.items()):
        lo, hi = wilson(k, n)
        print(f"   {arm:10s} {suite:8s} {k:4d}/{n:<4d} = {100 * k / n:5.1f}%   95% CI [{lo:.1f}, {hi:.1f}]")
