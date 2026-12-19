"""Success, per-friction-bin success and late-push landing error of a sharded eval: eval_summary.py <run_base>..."""
import sys, glob, zarr, numpy as np
sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM/benchmarks/memmimic')
from analyze_push_cube import episode_rows
E = '/mnt/cpfs/workspace/memory-openwam/outputs/eval'
bins = [0.005, 0.007, 0.009, 0.011, 0.013, 0.0151]
for run in sys.argv[1:]:
    rows = []
    for d in sorted(glob.glob(f'{E}/{run}_s[0-9]*')) or [f'{E}/{run}']:
        r = zarr.open(f'{d}/rollout/episode_data.zarr', 'r')
        rows += episode_rows(r, sorted(int(k.split('_')[1]) for k in r.keys() if k.startswith('episode_')))
    fb = ' '.join(f'{sum(x["success"] for x in rows if lo <= x["friction"] < hi)}/{sum(1 for x in rows if lo <= x["friction"] < hi)}' for lo, hi in zip(bins[:-1], bins[1:]))
    late = [abs(l - 0.15) for x in rows for _, l in x['pushes'][3:6]]
    print(f'{run}: {sum(x["success"] for x in rows)}/{len(rows)} | by friction {fb} | pushes 4-6 |landing err| {np.mean(late):.3f} m, inside tol {np.mean(np.array(late) <= 0.05):.2f}')
