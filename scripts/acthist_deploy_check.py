"""Delta + action-history deploy-path check (user request 2026-09-26: is the delta/absolute conversion wrong?).

Replays training episodes through MemMimicPolicyServer._infer_one (same path as the live eval: to_absolute,
executed-chunk bookkeeping, memory_action_history) and compares, per request:
  * memory_actions the server feeds (built from its OWN executed predictions)  vs  the reader's (recorded commands)
  * predicted chunk vs recorded commands (y MAE)
Usage: acthist_deploy_check.py <ckpt_dir> <ckpt_name> [episodes...]
"""
import sys, numpy as np, zarr
sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM'); sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM/third_party')
sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM/benchmarks/memmimic')
from openwam.dataloader.memmimic import memory_action_history, pose10_from_xyz_wxyz
from openwam.dataloader.utils.normalization import apply_normalization
from robotmq_policy_server import MemMimicPolicyServer, gmp10_to_openwam10
from replay_check import _rot_rows_from_wxyz
import os
CK_DIR, CK = sys.argv[1], sys.argv[2]
EPS = [int(e) for e in sys.argv[3:]] or [0, 416, 82]
# FEED_RECORDED=1: replace the history the server built from its own predictions by the reader's (recorded commands)
# -> separates "model is less fit" from "model is hypersensitive to small history errors".
FEED_RECORDED = os.environ.get("FEED_RECORDED") == "1"
srv = MemMimicPolicyServer(ckpt_dir=CK_DIR, ckpt_name=CK, device='cuda:0', endpoint='tcp://127.0.0.1:18994',
                           deploy_cfg_path='/mnt/cpfs/workspace/OpenWAM/configs/deploy.yaml', denoise_steps=None, compile_enabled=False, seed=0)
print('action_repr', srv.action_repr, '| action_history', srv.action_history)
captured = {}
orig = srv.engine.generate
def spy(cond):
    captured['acts'] = None if cond.get('memory_actions') is None else np.asarray(cond['memory_actions'])
    captured['times'] = list(cond.get('memory_times', []))
    if FEED_RECORDED and captured['acts'] is not None and captured.get('rec_norm') is not None:
        c = int(cond['memory_context_index'])
        cond = dict(cond, memory_actions=memory_action_history(captured['rec_norm'][: H * c], captured['times'], H))
    return orig(cond)
srv.engine.generate = spy
root = zarr.open('/mnt/cpfs/shared/datasets/memmimic/v1/push_cube/episode_data.zarr', 'r')
H = srv.exec_horizon
yr = srv._action_stats['max'][1] - srv._action_stats['min'][1] if srv.action_history else None
for e in EPS:
    g = root[f'episode_{e}']; cam = g['third_person_camera']
    tcp = np.asarray(g['robot0_tcp_xyz_wxyz']); grip = np.asarray(g['robot0_gripper_width'])
    rec = pose10_from_xyz_wxyz(np.asarray(g['action0_tcp_xyz_wxyz']), np.asarray(g['action0_gripper_width']))
    srv.episodes.clear()
    captured['rec_norm'] = apply_normalization(rec, srv._action_stats, srv._norm_mode) if srv.action_history else None
    hist_err, pred_err = [], []
    for t in range(0, min(len(tcp) - 33, 16 * 36), H):
        ids = [0] if t == 0 else [t - 12, t - 8, t - 4, t]
        frames = srv._to_pil(np.stack([np.asarray(cam[i]) for i in ids]))
        pose_gmp = np.concatenate([tcp[t, :3], _rot_rows_from_wxyz(tcp[t, 3:7]), grip[t]]).astype(np.float32)
        pred = gmp10_to_openwam10(srv._infer_one(e, frames, pose_gmp))
        pred_err.append(np.abs(pred[:, 1] - rec[t:t + 32, 1]).mean())
        if srv.action_history and captured['acts'] is not None and t > 0:
            ref = memory_action_history(apply_normalization(rec[:t], srv._action_stats, srv._norm_mode), captured['times'], H)
            d = np.abs(captured['acts'] - ref)[:, :, 1]  # y, normalized
            hist_err.append((d.mean(), d[1:].mean() if len(d) > 1 else 0.0, np.abs(captured['acts'][:, :, 1]).mean()))
    msg = f'ep {e}{" [history := recorded]" if FEED_RECORDED else ""}: predicted-vs-recorded y MAE {np.mean(pred_err)*1000:.1f} mm'
    if hist_err:
        h = np.array(hist_err)
        msg += (f' | fed-vs-reader history y |diff| {h[:,0].mean():.4f} norm ({h[:,0].mean()*yr/2*1000:.1f} mm), '
                f'max over requests {h[:,0].max():.4f}; mean |history y| {h[:,2].mean():.3f}')
    print(msg, flush=True)
