#!/usr/bin/env python3
"""Paired comparison of librecov eval arms on the (scene, seed) episodes that EVERY compared arm finished.

Works on partial runs (shards stopped early): only episodes present in all arms count. Reports success within
800 steps and within 400 steps (success and steps <= 400), plus discordant-pair counts and an exact two-sided
sign test for the key pairs.

    python3 paired_eval.py
"""
import collections
import glob
import json
import math

ROOT = "/mnt/cpfs/workspace/memory-openwam/outputs/eval_librecov"
ARMS = {
    "official (no recovery training)": ("official_libero_zeroshot_max800", "nohistory"),
    "① no-memory, step 3400": ("nomem_v2_step3400_max800", "nohistory"),
    "② memory 6800, no history": ("mem_v2_step6800_max800", "nohistory"),
    "③ memory 6800, + failure history": ("mem_v2_step6800_max800", "history"),
    "②' memory 3500, no history": ("mem_v2_step3500_max800", "nohistory"),
    "③' memory 3500, + failure history": ("mem_v2_step3500_max800", "history"),
}
PAIRS = [
    ("③ memory 6800, + failure history", "② memory 6800, no history"),
    ("③' memory 3500, + failure history", "②' memory 3500, no history"),
    ("② memory 6800, no history", "① no-memory, step 3400"),
    ("③ memory 6800, + failure history", "① no-memory, step 3400"),
    ("① no-memory, step 3400", "official (no recovery training)"),
]


def load(run, arm):
    out = {}
    for f in glob.glob(f"{ROOT}/{run}/{arm}_shard*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            out[(r["scene"], r["seed"])] = r
    return out


def sign_test(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def ok(r, budget):
    return r["success"] and r["steps"] <= budget


def main():
    data = {name: load(*spec) for name, spec in ARMS.items()}
    for name, d in data.items():
        print(f"{name:36s} finished episodes: {len(d)}")
    main_arms = list(ARMS)[:4]
    common = set.intersection(*(set(data[a]) for a in main_arms))
    suites = collections.Counter(data[main_arms[0]][k]["suite"] for k in common)
    print(f"\n== final checkpoints: {len(common)} episodes finished by all four arms {dict(suites)} (PARTIAL: runs stopped early)")
    for a in main_arms:
        n = len(common)
        s8 = sum(ok(data[a][k], 800) for k in common)
        s4 = sum(ok(data[a][k], 400) for k in common)
        print(f"   {a:36s} <=800 steps {s8:3d}/{n} = {100 * s8 / n:5.1f}%   <=400 steps {s4:3d}/{n} = {100 * s4 / n:5.1f}%")
    print("\n== pairs (each on the episodes both arms finished)")
    for x, y in PAIRS:
        keys = set(data[x]) & set(data[y])
        if not keys:
            continue
        for budget in (800, 400):
            b = sum(ok(data[x][k], budget) and not ok(data[y][k], budget) for k in keys)
            c = sum(ok(data[y][k], budget) and not ok(data[x][k], budget) for k in keys)
            sx = sum(ok(data[x][k], budget) for k in keys)
            sy = sum(ok(data[y][k], budget) for k in keys)
            print(f"   [{budget}] {x}  vs  {y}: n={len(keys)}  {100 * sx / len(keys):.1f}% vs {100 * sy / len(keys):.1f}%  "
                  f"(only-first {b}, only-second {c}, sign-test p={sign_test(b, c):.3f})")


if __name__ == "__main__":
    main()
