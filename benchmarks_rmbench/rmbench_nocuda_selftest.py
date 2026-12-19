"""Self-test for hosts without CUDA: build an RMBench env, render once, replay a demo through qpos (see rmbench_nocuda_patch.py).
Run with RMBENCH_NO_CUDA=1 after sourcing rmbench_env.sh: python rmbench_nocuda_selftest.py [task]."""
import sys, time
sys.path.insert(0, '/mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench')
from pathlib import Path
import numpy as np, h5py
from rmbench_smoke import build_args, load_eval_module


def main():
    root = Path('/mnt/cpfs/workspace/RMBench')
    task = sys.argv[1] if len(sys.argv) > 1 else 'put_back_block'
    d = Path('/mnt/cpfs/shared/datasets/rmbench/v1/data') / task / 'demo_clean'
    seed = [int(s) for s in (d / 'seed.txt').read_text().split()][0]
    vec = np.asarray(h5py.File(d / 'data' / 'episode0.hdf5', 'r')['joint_action/vector'])
    mod = load_eval_module(root)
    args = build_args(mod, root, task); args['eval_mode'] = True
    t0 = time.time(); env = mod.class_decorator(task); env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
    print('setup ok', round(time.time() - t0, 1), 's step_lim', env.step_lim, flush=True)
    t0 = time.time(); obs = env.get_obs(); rgb = obs['observation']['head_camera']['rgb']
    print('get_obs', round(time.time() - t0, 1), 's', rgb.shape, float(rgb.mean()), flush=True)
    t0 = time.time()
    for t in range(1, vec.shape[0]):
        env.take_action(vec[t], action_type='qpos')
        if env.eval_success:
            break
    print('qpos replay success', env.eval_success, 'steps', env.take_action_cnt, round(time.time() - t0, 1), 's', flush=True)
    env.close_env()


if __name__ == '__main__':
    main()
