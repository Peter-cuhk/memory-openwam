"""Replay the moment a rollout 'forgets' (push 5 speed reverts to push-1 speed) through the policy.
Rollout zarr stores only the rendered stride-4 frames: camera[j] <-> control step 4*(j+1) (chunk-relative -13,-9,-5,-1)."""
import sys, argparse, numpy as np, zarr
sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM'); sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM/third_party')
sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM/benchmarks/memmimic')
from memory_swap_probe import push_starts
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt-dir'); ap.add_argument('--ckpt-name'); ap.add_argument('--rollout')
ap.add_argument('--episodes', type=int, nargs='+'); ap.add_argument('--pushes', type=int, nargs='+', default=[2, 3, 4, 5, 6])
a = ap.parse_args()
from openwam.dataloader.memmimic import pose10_from_xyz_wxyz
from openwam.deploy.memory_buffer import memory_times_for
from robotmq_policy_server import MemMimicPolicyServer
srv = MemMimicPolicyServer(ckpt_dir=a.ckpt_dir, ckpt_name=a.ckpt_name, device='cuda:0', endpoint='tcp://127.0.0.1:18997',
                           deploy_cfg_path='/mnt/cpfs/workspace/OpenWAM/configs/deploy.yaml', denoise_steps=None, compile_enabled=False, seed=0)
F, H = srv.frames_per_latent, srv.exec_horizon
R = zarr.open(a.rollout, 'r')
def gen(mem, cur, proprio):
    c = (len(mem) - 1) // F
    out = srv.engine.generate({"prompt": srv.prompt, "first_frame_image": [cur], "proprio": proprio, "seed": 1234,
        "memory_video": list(mem[: c * F + 1]), "memory_times": memory_times_for(c, srv.max_latents), "memory_context_index": c})
    return float(np.gradient(np.asarray(out["actions"])[:, 1], 0.1).max())
for e in a.episodes:
    g = R[f'episode_{e}']; tcp = np.asarray(g['robot0_tcp_xyz_wxyz']); grip = np.asarray(g['robot0_gripper_width'])
    cam = g['third_person_camera']; ps = push_starts(tcp[:, 1])
    frames = srv._to_pil(np.concatenate([np.asarray(cam[0:1]), np.asarray(cam[:])]))  # s_0 := first rendered frame, then s_{4(j+1)}
    for k in a.pushes:
        if k > len(ps): continue
        s, actual = ps[k - 1]
        # replan boundaries in the rollout are every 16 steps from 0: latest boundary <= push start
        t = (s // H) * H; n = t // 4 + 1  # frames s_0..s_t
        hist = frames[:n]; cur = hist[-1]
        pro = pose10_from_xyz_wxyz(tcp[t:t+1], grip[t:t+1])[0].astype(np.float32)
        p_asis = gen(hist, cur, pro)
        p_shift = gen([hist[0]] + hist[1 + F:], cur, pro)  # drop the first latent (rollout starts pushing ~1 latent late)
        p_anchor = gen([cur], cur, pro)
        print(f"ep {e} push {k} start {s} c={t//H}: executed {actual:.3f} | replay as-is {p_asis:.3f} | shifted -1 latent {p_shift:.3f} | no history {p_anchor:.3f}", flush=True)
