"""Action-history sensitivity probe (user request 2026-09-26): when the history says the LAST push was Δ levels
faster/slower, how many levels does the model's NEXT push move?  0 = ignores the history, 1 = copies it, >1 = amplifies.

Images and proprio come from the recorded (expert) training episode; only the action history is edited:
  * last±Δ : push k-1 replaced by the expert's own push+slow-down profile at level L±Δ (library built from the data:
             same spatial endpoints, only the speed differs; the length change is absorbed in the slow draw-back phase,
             so every later step stays aligned with the images)
  * all±1  : every earlier push moved by one level
  * off+3mm: whole history shifted by +3 mm in y (speed unchanged -> ideal response 0)
  * base2  : unedited history, different sampling seed (noise floor)
Measured at the last request before push k starts (its 32-step chunk covers the whole ramp + peak, and the history
holds no part of push k). Peak speed = mean of the two largest per-step y increments (the expert holds v for 2 steps).
Same seed for every condition of one (episode, push) -> paired differences.

PROBE_SET=ood swaps in conditions_ood (jitter / chunk-seam offsets / all-zero history); PROBE_ORDER=rev walks the
episodes backwards (a second pod can fill the same set from the other end; the summary de-duplicates).
Usage: acthist_offset_probe.py <ckpt_dir> <ckpt_name> <out.jsonl> [n_episodes=40]
       acthist_offset_probe.py --selftest   (data side only, CPU)
"""
import json, os, sys, time
import numpy as np, zarr

sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM'); sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM/third_party')
sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM/benchmarks/memmimic')
from openwam.dataloader.memmimic import memory_action_history, pose10_from_xyz_wxyz

ZARR = '/mnt/cpfs/shared/datasets/memmimic/v1/push_cube/episode_data.zarr'
LV0, DLV = 24.7, (43.5 - 24.7) / 14          # expert speed levels, mm per 10 Hz step (0.247..0.435 m/s)
H = 16                                        # exec horizon (checked against the server at load)


def level_of(peak_mm):
    return (peak_mm - LV0) / DLV


def peak_mm(y):
    d = np.sort(np.diff(y) * 1000)
    return float(d[-2:].mean())


def segment(y, crit):
    """Per push: ps (push start pose), e (slow-down end pose), j1/j2 (slow draw-back start/end), peak step, level."""
    v = np.diff(y) * 1000
    starts = [i for i in range(len(crit)) if crit[i] and (i == 0 or not crit[i - 1])]
    out = []
    for s in starts:
        ps = s - 1
        e = next(j for j in range(s, len(v)) if v[j] <= -10)          # first retreat step leaves y[e]
        j1 = next(j for j in range(e, len(v)) if v[j] > -10)          # fast draw-back done
        j2 = next((j for j in range(j1, len(v)) if v[j] > -1), None)  # slow draw-back done (None: episode ends)
        pk = ps + int(np.argmax(v[ps:e]))
        out.append(dict(ps=ps, e=e, j1=j1, j2=j2, peak=pk, level=int(round(level_of(peak_mm(y[ps:e + 1]))))))
    return out


def build_library(root, eps):
    lib = {}
    for ep in eps:
        g = root[f'episode_{ep}']
        y = np.asarray(g['action0_tcp_xyz_wxyz'])[:, 1]
        for p in segment(y, np.asarray(g['action0_is_critical'])[:, 0]):
            prof = y[p['ps']:p['e'] + 1]
            if p['level'] in lib:
                ref = lib[p['level']]
                assert len(ref) == len(prof) and np.abs(ref - prof).max() < 1e-6, (ep, p)
            else:
                lib[p['level']] = prof.copy()
    return lib


def replace_push(y, p, prof):
    """y with push p's [ps, e] profile swapped for `prof`; length difference absorbed in the slow draw-back."""
    assert abs(prof[0] - y[p['ps']]) < 1e-6 and abs(prof[-1] - y[p['e']]) < 1e-6
    d = len(prof) - (p['e'] - p['ps'] + 1)
    j1, j2 = p['j1'], p['j2']
    assert j2 is not None and (j2 - j1 + 1) - d >= 2
    db2 = np.linspace(y[j1], y[j2], (j2 - j1 + 1) - d)
    out = np.concatenate([y[:p['ps']], prof, y[p['e'] + 1:j1], db2, y[j2 + 1:]])
    assert len(out) == len(y)
    return out


def conditions(y, pushes, k, lib):
    """History y-edits for predicting push k (1-based, k >= 2). Returns {name: (y_edited, Δin levels)}."""
    last = pushes[k - 2]
    out = {'base': (y, 0), 'base2': (y, 0)}
    for dl in (-2, -1, 1, 2):
        L = last['level'] + dl
        if L in lib:
            out[f'last{dl:+d}'] = (replace_push(y, last, lib[L]), dl)
    for dl in (-1, 1):
        yy, ok = y, True
        for p in pushes[:k - 1]:
            if p['level'] + dl not in lib:
                ok = False; break
            yy = replace_push(yy, p, lib[p['level'] + dl])
        if ok:
            out[f'all{dl:+d}'] = (yy, dl)
    out['off+3mm'] = (y + 0.003, 0)
    return out


def conditions_ood(y, ep, k):
    """Out-of-distribution (non-expert-looking) history, speed content unchanged on average: does the model react to
    the *form* of the history rather than its meaning?  Returns {name: (y_edited or None for all-zero, 0)}."""
    rng = np.random.default_rng(1000 * ep + k)
    n = len(y)
    out = {'base': (y, 0), 'base2': (y, 0)}
    for s_mm in (0.5, 1.0, 2.0):                      # white per-step jitter
        out[f'jit{s_mm:g}mm'] = (y + rng.normal(0, s_mm / 1000, n), 0)
    for s_mm in (1.0, 3.0):                           # one random offset per 16-step executed chunk (chunk seams)
        out[f'chunk{s_mm:g}mm'] = (y + np.repeat(rng.normal(0, s_mm / 1000, n // H + 1), H)[:n], 0)
    out['zero'] = (None, 0)                           # the zero_actions ablation
    return out


def request_before(p_k):
    # last request whose history (steps < t0) holds nothing of push k's motion: y[ps] is still the resting start pose
    return H * ((p_k['ps'] + 1) // H)


def selftest():
    root = zarr.open(ZARR, 'r')
    eps = list(range(500))
    lib = build_library(root, eps)
    print('library levels', sorted(lib), 'lengths', {L: len(v) for L, v in sorted(lib.items())})
    n_ok = 0
    for ep in np.linspace(0, 499, 40).astype(int):
        g = root[f'episode_{ep}']
        y = np.asarray(g['action0_tcp_xyz_wxyz'])[:, 1]
        pushes = segment(y, np.asarray(g['action0_is_critical'])[:, 0])
        for k in range(2, len(pushes) + 1):
            t0 = request_before(pushes[k - 1])
            assert pushes[k - 1]['peak'] + 1 <= t0 + 31, (ep, k, t0, pushes[k - 1])
            assert abs(level_of(peak_mm(y[t0:t0 + 32])) - pushes[k - 1]['level']) < 0.05, (ep, k, 'chunk misses peak')
            last = pushes[k - 2]
            for name, (yy, dl) in conditions(y, pushes, k, lib).items():
                if name.startswith('last') or name.startswith('all'):
                    lv = level_of(peak_mm(yy[last['ps']:last['ps'] + len(lib[last['level'] + dl])]))
                    assert abs(lv - (last['level'] + dl)) < 0.05, (ep, k, name, lv)
                    assert np.abs(yy[last['j2'] + 1:] - y[last['j2'] + 1:]).max() < 1e-12, (ep, k, name)
                n_ok += 1
    print('selftest ok,', n_ok, 'conditions checked')


def main():
    ck_dir, ck, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    n_eps = int(sys.argv[4]) if len(sys.argv) > 4 else 40
    from openwam.dataloader.utils.normalization import apply_normalization
    from robotmq_policy_server import MemMimicPolicyServer
    from replay_check import _rot_rows_from_wxyz

    srv = MemMimicPolicyServer(ckpt_dir=ck_dir, ckpt_name=ck, device='cuda:0', endpoint='tcp://127.0.0.1:18995',
                               deploy_cfg_path='/mnt/cpfs/workspace/OpenWAM/configs/deploy.yaml', denoise_steps=None,
                               compile_enabled=False, seed=0)
    assert srv.action_history and srv.exec_horizon == H and srv.frames_per_latent == 4, (srv.action_history, srv.exec_horizon)
    print('ckpt', ck_dir, ck, '| action_repr', srv.action_repr, flush=True)
    override = {}
    orig = srv.engine.generate

    def spy(cond):
        c = int(cond['memory_context_index'])
        acts = memory_action_history(override['hist'][: H * c], cond['memory_times'], H)
        return orig(dict(cond, memory_actions=acts))
    srv.engine.generate = spy

    root = zarr.open(ZARR, 'r')
    lib = build_library(root, range(500))
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line); done.add((r['ep'], r['k'], r['cond']))
    ood = os.environ.get('PROBE_SET') == 'ood'
    ep_list = [int(e) for e in np.linspace(0, 499, n_eps).astype(int)]
    if os.environ.get('PROBE_ORDER') == 'rev':
        ep_list = ep_list[::-1]
    fout = open(out_path, 'a')
    t_start = time.time()
    for ep in ep_list:
        g = root[f'episode_{ep}']
        cam = g['third_person_camera']
        tcp = np.asarray(g['robot0_tcp_xyz_wxyz']); grip = np.asarray(g['robot0_gripper_width'])
        rec = pose10_from_xyz_wxyz(np.asarray(g['action0_tcp_xyz_wxyz']), np.asarray(g['action0_gripper_width']))
        y = rec[:, 1].astype(np.float64)
        pushes = segment(y, np.asarray(g['action0_is_critical'])[:, 0])
        t_max = request_before(pushes[-1])
        pil = srv._to_pil(np.stack([np.asarray(cam[i]) for i in range(0, t_max + 1, 4)]))
        for k in range(2, len(pushes) + 1):
            p_k = pushes[k - 1]
            t0 = request_before(p_k); c = t0 // H
            pose_gmp = np.concatenate([tcp[t0, :3], _rot_rows_from_wxyz(tcp[t0, 3:7]), grip[t0]]).astype(np.float32)
            conds = conditions_ood(y, ep, k) if ood else conditions(y, pushes, k, lib)
            for name, (yy, dl) in conds.items():
                if (ep, k, name) in done:
                    continue
                if yy is None:
                    override['hist'] = np.zeros(rec.shape, np.float32)
                else:
                    hist = rec.copy(); hist[:, 1] = yy
                    override['hist'] = apply_normalization(hist, srv._action_stats, srv._norm_mode).astype(np.float32)
                srv.episodes.clear()
                srv.episodes[ep] = {'frames': list(pil[: 1 + 4 * (c - 1)]), 'n_req': c,
                                    'executed': [np.zeros((H, 10), np.float32)] * c}
                seed0 = srv.seed
                if name == 'base2':
                    srv.seed = seed0 + 7
                try:
                    pred = srv._infer_one(ep, list(pil[1 + 4 * (c - 1): 1 + 4 * c]), pose_gmp)
                finally:
                    srv.seed = seed0
                py = pred[:, 1].astype(np.float64)
                r = dict(ep=ep, k=k, cond=name, din=dl, t0=t0, c=c, level_prev=pushes[k - 2]['level'],
                         level_rec=p_k['level'], pred_level=level_of(peak_mm(py)),
                         rec_level_chunk=level_of(peak_mm(y[t0:t0 + 32])),
                         mae_rec_mm=float(np.abs(py - y[t0:t0 + len(py)]).mean() * 1000),
                         # what the server would write into the NEXT request's history for the constant dims
                         # (x, z, gripper of the executed first H steps): raw mm and normalized with the history stats
                         xzg_raw_mm=[[round(float(v) * 1000, 4) for v in pred[:H, d].min(0, keepdims=True).tolist() + pred[:H, d].max(0, keepdims=True).tolist()] for d in (0, 2, 9)],
                         xzg_norm=[[round(float(v), 3) for v in (lambda z: [z.min(), z.max()])(
                             apply_normalization(pred[:H].astype(np.float32), srv._action_stats, srv._norm_mode)[:, d])] for d in (0, 2, 9)],
                         pred_y=[round(float(v), 6) for v in py])
                fout.write(json.dumps(r) + '\n'); fout.flush()
            print(f'ep {ep} k {k} c {c} done ({time.time() - t_start:.0f} s)', flush=True)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    selftest() if sys.argv[1:] == ['--selftest'] else main()
