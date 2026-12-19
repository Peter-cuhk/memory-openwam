"""F's own-history replay, decomposed (2026-09-26, follow-up of acthist_offset_probe.py).

Delta models normalize the action history with the `state` stats, whose x / z / gripper ranges are 0.88 mm / 2.95 mm /
0.033 mm (never widened as constant dims). The model's own gripper output jitters by ~±2 mm, so in its own history that
dim is clipped to ±1 every step, while in training (recorded commands) it is a constant 0.363.
Replay training episodes through the deploy path (MemMimicPolicyServer._infer_one: images/proprio recorded, history
built from the model's OWN executed chunks) and swap parts of the history for the recorded one:
  own      : as deployed
  fix_xzg  : own history, but x / z / gripper dims replaced by the recorded (training-like) values
  fix_y    : own history, but y replaced by the recorded y
  recorded : the whole history recorded (= acthist_deploy_check FEED_RECORDED=1)
Per request: y MAE of the predicted chunk vs the recorded commands, and history deviation per dim group.
Per push k >= 2: predicted push level at the last request before the push (vs the expert level).
Same seeds across modes -> paired.

Usage: acthist_gripfix_replay.py <ckpt_dir> <ckpt_name> <out.jsonl> <episodes comma-separated> [modes comma-separated]
"""
import json, os, sys, time
import numpy as np, zarr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acthist_offset_probe import ZARR, H, segment, request_before, level_of, peak_mm  # noqa: E402  (also sets sys.path)
from openwam.dataloader.memmimic import memory_action_history, pose10_from_xyz_wxyz  # noqa: E402

XZG = [0, 2, 9]


def main():
    ck_dir, ck, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    eps = [int(e) for e in sys.argv[4].split(',')]
    modes = sys.argv[5].split(',') if len(sys.argv) > 5 else ['own', 'fix_xzg', 'fix_y', 'recorded']
    from openwam.dataloader.utils.normalization import apply_normalization
    from robotmq_policy_server import MemMimicPolicyServer, gmp10_to_openwam10
    from replay_check import _rot_rows_from_wxyz

    srv = MemMimicPolicyServer(ckpt_dir=ck_dir, ckpt_name=ck, device='cuda:0', endpoint='tcp://127.0.0.1:18996',
                               deploy_cfg_path='/mnt/cpfs/workspace/OpenWAM/configs/deploy.yaml', denoise_steps=None,
                               compile_enabled=False, seed=0)
    assert srv.action_history and srv.exec_horizon == H
    print('ckpt', ck_dir, ck, '| action_repr', srv.action_repr, '| modes', modes, flush=True)
    state = {}
    orig = srv.engine.generate

    def spy(cond):
        c = int(cond['memory_context_index'])
        own = np.asarray(cond['memory_actions'], np.float32)
        ref = memory_action_history(state['rec_norm'][: H * c], cond['memory_times'], H)
        if c > 0:
            d = np.abs(own[1:] - ref[1:])
            state['dev'] = dict(y=float(d[:, :, 1].mean()), x=float(d[:, :, 0].mean()), z=float(d[:, :, 2].mean()),
                                grip=float(d[:, :, 9].mean()), rot=float(d[:, :, 3:9].mean()))
        m = state['mode']
        acts = own.copy()
        if m == 'fix_xzg':
            acts[:, :, XZG] = ref[:, :, XZG]
        elif m == 'fix_y':
            acts[:, :, 1] = ref[:, :, 1]
        elif m == 'recorded':
            acts = ref
        return orig(dict(cond, memory_actions=acts))
    srv.engine.generate = spy

    root = zarr.open(ZARR, 'r')
    fout = open(out_path, 'a')
    t_start = time.time()
    for ep in eps:
        g = root[f'episode_{ep}']
        cam = g['third_person_camera']
        tcp = np.asarray(g['robot0_tcp_xyz_wxyz']); grip = np.asarray(g['robot0_gripper_width'])
        rec = pose10_from_xyz_wxyz(np.asarray(g['action0_tcp_xyz_wxyz']), np.asarray(g['action0_gripper_width']))
        y = rec[:, 1].astype(np.float64)
        pushes = segment(y, np.asarray(g['action0_is_critical'])[:, 0])
        push_at = {request_before(p): (k + 1, p['level']) for k, p in enumerate(pushes) if k >= 1}
        state['rec_norm'] = apply_normalization(rec, srv._action_stats, srv._norm_mode).astype(np.float32)
        t_end = min(len(tcp) - 33, request_before(pushes[-1]) + H)
        for mode in modes:
            state['mode'] = mode
            srv.episodes.clear()
            maes = []
            for t in range(0, t_end + 1, H):
                ids = [0] if t == 0 else [t - 12, t - 8, t - 4, t]
                frames = srv._to_pil(np.stack([np.asarray(cam[i]) for i in ids]))
                pose_gmp = np.concatenate([tcp[t, :3], _rot_rows_from_wxyz(tcp[t, 3:7]), grip[t]]).astype(np.float32)
                state['dev'] = None
                pred = gmp10_to_openwam10(srv._infer_one(ep, frames, pose_gmp))
                py = pred[:, 1].astype(np.float64)
                mae = float(np.abs(py - y[t:t + len(py)]).mean() * 1000)
                maes.append(mae)
                r = dict(ep=ep, mode=mode, t=t, mae_mm=mae, dev=state['dev'])
                if t in push_at:
                    k, lv = push_at[t]
                    r.update(k=k, level_rec=lv, pred_level=level_of(peak_mm(py)))
                fout.write(json.dumps(r) + '\n'); fout.flush()
            print(f'ep {ep} {mode:8s} mean y MAE {np.mean(maes):.2f} mm ({time.time() - t_start:.0f} s)', flush=True)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
