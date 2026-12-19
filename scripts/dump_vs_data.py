"""Diff the live server inputs of the push-1 request against the training data at the same policy step,
and swap input components to find which one shifts the predicted push speed."""
import sys, glob, numpy as np, zarr
sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM'); sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM/third_party')
sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM/benchmarks/memmimic')
from PIL import Image
DUMP, CKPT_DIR, CKPT = sys.argv[1], sys.argv[2], sys.argv[3]
from openwam.dataloader.memmimic import pose10_from_xyz_wxyz
from openwam.deploy.memory_buffer import memory_times_for
from robotmq_policy_server import MemMimicPolicyServer
srv = MemMimicPolicyServer(ckpt_dir=CKPT_DIR, ckpt_name=CKPT, device='cuda:0', endpoint='tcp://127.0.0.1:18996',
                           deploy_cfg_path='/mnt/cpfs/workspace/OpenWAM/configs/deploy.yaml', denoise_steps=None, compile_enabled=False, seed=0)
d = zarr.open('/mnt/cpfs/shared/datasets/memmimic/v1/push_cube/episode_data.zarr', 'r')
def peak(a): return float(np.gradient(np.asarray(a)[:, 1], 0.1).max())
def gen(frames, proprio, seed=1234):
    c = (len(frames) - 1) // 4
    out = srv.engine.generate({"prompt": srv.prompt, "first_frame_image": [frames[-1]], "proprio": proprio, "seed": seed,
        "memory_video": list(frames), "memory_times": memory_times_for(c, srv.max_latents), "memory_context_index": c})
    return peak(out["actions"])
for req in (2, 3):
    for f in sorted(glob.glob(f'{DUMP}/ep*_req{req:02d}.npz')):
        z = np.load(f)
        c = int(z['context_index']); t = 16 * c
        dfr, dpro = [], []
        g = d['episode_0']
        data_frames = [Image.fromarray(np.asarray(g['third_person_camera'][i])).resize((srv.width, srv.height), Image.BILINEAR) for i in range(0, t + 1, 4)]
        data_pro = pose10_from_xyz_wxyz(np.asarray(g['robot0_tcp_xyz_wxyz'][t:t+1]), np.asarray(g['robot0_gripper_width'][t:t+1]))[0]
        live_frames = [Image.fromarray(x) for x in z['frames']]
        live_pro = z['proprio']
        fd = np.mean([np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)).mean() for a, b in zip(live_frames, data_frames)])
        print(f'{f.split("/")[-1]} c={c}: live pred (logged) {peak(z["actions"]):.4f} | frame absdiff live-vs-data {fd:.2f} | '
              f'proprio live {np.round(live_pro[:3], 4)} data {np.round(data_pro[:3], 4)} (dy {live_pro[1]-data_pro[1]:+.4f})')
        print(f'    regen: live frames+live proprio {gen(live_frames, live_pro):.4f} | data+data {gen(data_frames, data_pro):.4f} | '
              f'live frames+data proprio {gen(live_frames, data_pro):.4f} | data frames+live proprio {gen(data_frames, live_pro):.4f}'
              f' | data ep0 gt {peak(pose10_from_xyz_wxyz(np.asarray(g["action0_tcp_xyz_wxyz"][t:t+32]), np.asarray(g["action0_gripper_width"][t:t+32]))):.4f}')
