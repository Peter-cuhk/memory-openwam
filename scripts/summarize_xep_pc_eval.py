"""Summarize cross-episode push_cube evals (docs/11): success (all 3 pushes in the target zone) and per-push accuracy.

Reads outputs/eval_xep_pc/<run>/<cond>/rollout.log: the GMP rollout's final "Success rate" line, and the judge lines
"current_trial_num: k object_y: y" (one per push; target y = 0.15, zone +-0.05 m in x and y -- here only y is logged,
x stays ~constant). Prints per (run, cond): success, first-push-in-zone rate, mean |y - 0.15| of push 1.
"""
import re
import sys
from pathlib import Path

ROOT = Path("/mnt/cpfs/workspace/memory-openwam/outputs/eval_xep_pc")
TARGET_Y, TOL = 0.15, 0.05


def summarize(log: Path):
    txt = log.read_text(errors="ignore")
    m = re.findall(r"Success rate: ([0-9.]+)", txt)
    pushes = {}
    for k, y in re.findall(r"current_trial_num: (\d+) object_y:\s*(-?[0-9.]+)", txt):
        pushes.setdefault(int(k), []).append(float(y))
    first = pushes.get(1, [])
    return (float(m[-1]) if m else None, len(first),
            sum(abs(y - TARGET_Y) < TOL for y in first) / len(first) if first else None,
            sum(abs(y - TARGET_Y) for y in first) / len(first) if first else None)


def main():
    runs = sys.argv[1:] or sorted(p.name for p in ROOT.iterdir() if p.is_dir())
    print(f"{'run':34s} {'cond':10s} {'success':>8s} {'n_push1':>8s} {'push1_in_zone':>13s} {'push1_|dy|':>10s}")
    for r in runs:
        for cond in ("matched", "none", "mismatched"):
            log = ROOT / r / cond / "rollout.log"
            if not log.is_file():
                continue
            s, n, z, d = summarize(log)
            fmt = lambda v, f: "-" if v is None else format(v, f)
            print(f"{r:34s} {cond:10s} {fmt(s, '8.2f')} {n:8d} {fmt(z, '13.2f')} {fmt(d, '10.3f')}")


if __name__ == "__main__":
    main()
