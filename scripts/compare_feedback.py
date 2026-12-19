"""Per-push speed error vs the expert at the same friction, and the feedback response (speed change vs landing error)."""
import sys, zarr, numpy as np
sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM/benchmarks/memmimic')
from analyze_push_cube import episode_rows
D = episode_rows(zarr.open('/mnt/cpfs/shared/datasets/memmimic/v1/push_cube/episode_data.zarr', 'r'), range(500))
fD = np.array([x['friction'] for x in D])
def nn(f): return D[int(np.argmin(np.abs(fD - f)))]
def fb(rows):
    X, Y = [], []
    for x in rows:
        p = x['pushes']
        for k in range(1, min(5, len(p) - 1)): X.append(p[k][1] - 0.15); Y.append(p[k + 1][0] - p[k][0])
    X, Y = np.array(X), np.array(Y)
    short = X < -0.05; long_ = X > 0.05
    return np.polyfit(X, Y, 1)[0], Y[short].mean(), Y[long_].mean(), short.sum(), long_.sum()
print('expert feedback slope %.3f | short->%+.4f long->%+.4f (n %d/%d)' % fb(D))
for run in sys.argv[1:]:
    r = zarr.open(f'/mnt/cpfs/workspace/memory-openwam/outputs/eval/{run}/rollout/episode_data.zarr', 'r')
    R = episode_rows(r, sorted(int(k.split('_')[1]) for k in r.keys() if k.startswith('episode_')))
    dv = [[x['pushes'][k][0] - nn(x['friction'])['pushes'][k][0] for x in R if len(x['pushes']) > k] for k in range(6)]
    print(f'{run}: success {sum(x["success"] for x in R)}/{len(R)} | speed err per push (mean, |mean|): ' +
          ' '.join(f'{np.mean(d):+.3f}/{np.mean(np.abs(d)):.3f}' for d in dv))
    print('   feedback slope %.3f | short->%+.4f long->%+.4f (n %d/%d)' % fb(R))
    bins = [0.005, 0.007, 0.009, 0.011, 0.013, 0.0151]
    print('   success by friction bin:', ' '.join(f'{sum(x["success"] for x in R if lo<=x["friction"]<hi)}/{sum(1 for x in R if lo<=x["friction"]<hi)}' for lo, hi in zip(bins[:-1], bins[1:])))
