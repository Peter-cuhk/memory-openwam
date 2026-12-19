"""Audit a push_cube rollout against the expert's binary-search program, conditioned on the policy's OWN history.

Expert (mujoco-env PushCube.get_vel_sequence + PushCubeAgent): push 1 = level 7 (0.341); push k>=2 moves
+-{4,2,1} levels (k=2,3,4) toward the side where the previous landing missed (cube short -> faster);
once a landing is within stop_trying_tolerance (0.02 m) of the target, or after push 4, the speed is kept.
For each policy push we compute what that program would do given the policy's own previous speed/landing,
and split errors into: wrong direction, wrong step size, off-level (between levels) execution.
"""
import sys, zarr, numpy as np
sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM/benchmarks/memmimic')
from analyze_push_cube import episode_rows
LV = np.array([0.247, 0.26043, 0.27386, 0.28729, 0.30071, 0.31414, 0.32757, 0.341, 0.35443, 0.36786, 0.38129, 0.39471, 0.40814, 0.42157, 0.435])
STEP = {2: 4, 3: 2, 4: 1}
def lvl(v): return float((v - LV[0]) / (LV[1] - LV[0]))
for path in sys.argv[1:]:
    root = zarr.open(path, 'r')
    R = episode_rows(root, sorted(int(k.split('_')[1]) for k in root.keys() if k.startswith('episode_')))
    stats = {k: dict(n=0, ok=0, dir_wrong=0, step_wrong=0, offlevel=[], err=[]) for k in range(1, 7)}
    for x in R:
        p = x['pushes'][:6]
        locked = False; prev_ideal = None
        for k, (v, land) in enumerate(p, start=1):
            s = stats[k]; s['n'] += 1
            L = lvl(v); s['offlevel'].append(abs(L - round(L)))
            if k == 1:
                ideal = 7.0
            else:
                pv, pl = p[k - 2]
                prevL = round(lvl(pv))
                if locked or abs(pl - 0.15) < 0.02 or k > 4:
                    ideal = prevL; locked = locked or abs(pl - 0.15) < 0.02
                else:
                    ideal = prevL + (STEP[k] if pl < 0.15 else -STEP[k])
                ideal = float(np.clip(ideal, 0, 14))
                moved = round(L) - prevL; want = ideal - prevL
                if want != 0 and moved != 0 and np.sign(moved) != np.sign(want): s['dir_wrong'] += 1
                elif abs(moved) != abs(want): s['step_wrong'] += 1
            s['err'].append(L - ideal)
            if round(L) == ideal: s['ok'] += 1
    succ = sum(x['success'] for x in R)
    print(f'{path.split("/")[-3]}: success {succ}/{len(R)}')
    for k, s in stats.items():
        if s['n'] == 0: continue
        e = np.array(s['err'])
        print(f'  push {k}: on-program level {s["ok"]}/{s["n"]} | dir wrong {s["dir_wrong"]} | step size wrong {s["step_wrong"]} | '
              f'level err mean {e.mean():+.2f} |.| {np.abs(e).mean():.2f} | off-grid {np.mean(s["offlevel"]):.2f} lvl')
