"""Push-1 prediction distribution over seeds: live (dumped) inputs vs training-data inputs."""
import sys, glob, numpy as np, zarr
sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM'); sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM/third_party')
sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM/benchmarks/memmimic')
from PIL import Image
DUMP, CKPT_DIR, CKPT = sys.argv[1], sys.argv[2], sys.argv[3]
from openwam.dataloader.memmimic import pose10_from_xyz_wxyz
from openwam.deploy.memory_buffer import memory_times_for
from robotmq_policy_server import MemMimicPolicyServer
srv = MemMimicPolicyServer(ckpt_dir=CKPT_DIR, ckpt_name=CKPT, device='cuda:0', endpoint='tcp://127.0.0.1:18995',
                           deploy_cfg_path='/mnt/cpfs/workspace/OpenWAM/configs/deploy.yaml', denoise_steps=None, compile_enabled=False, seed=0)
d = zarr.open('/mnt/cpfs/shared/datasets/memmimic/v1/push_cube/episode_data.zarr', 'r')
def prof(a): return np.gradient(np.asarray(a)[:, 1], 0.1)
def gen(frames, proprio, seed):
    out = srv.engine.generate({"prompt": srv.prompt, "first_frame_image": [frames[-1]], "proprio": proprio, "seed": seed,
        "memory_video": list(frames), "memory_times": memory_times_for(1, srv.max_latents), "memory_context_index": 1})
    return prof(out["actions"])
z = np.load(f'{DUMP}/ep0_req02.npz')
live = ([Image.fromarray(x) for x in z['frames']], z['proprio'])
g = d['episode_0']
data = ([Image.fromarray(np.asarray(g['third_person_camera'][i])).resize((srv.width, srv.height), Image.BILINEAR) for i in range(0, 17, 4)],
        pose10_from_xyz_wxyz(np.asarray(g['robot0_tcp_xyz_wxyz'][16:17]), np.asarray(g['robot0_gripper_width'][16:17]))[0])
gt = prof(pose10_from_xyz_wxyz(np.asarray(g['action0_tcp_xyz_wxyz'][16:48]), np.asarray(g['action0_gripper_width'][16:48])))
print('expert velocity profile steps 0..16:', np.round(gt[:17], 3))
for name, (fr, pr) in (('live', live), ('data', data)):
    P = np.stack([gen(fr, pr, 1000 + 17 * s) for s in range(20)])
    pk = P.max(1)
    print(f'{name}: peak mean {pk.mean():.4f} std {pk.std():.4f} min {pk.min():.4f} max {pk.max():.4f} | mean profile 0..16: {np.round(P.mean(0)[:17], 3)}')
