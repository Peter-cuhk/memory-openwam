"""Experiment A: action-history attribution (2026-09-27, user request).

Why does F-noise ignore its action history while K2n depends on it?  On recorded (expert) training windows, for one
checkpoint, three measurements:

1. signal size   per memory slot s: ||MLP(actions_s)||_2 / ||gist||_2 (gist = the learned gist token the history term
                 is added to; all 8 gists of a slot get the same offset) and / mean ||frame token_s|| (the slot's
                 patch-embedded image tokens).  The anchor slot (t = 0) always has an all-zero history, so its term is
                 the constant MLP(0); reported separately.
2. sensitivity   training-style single forward: noisy future video latents + noisy actions at the same sigma (default
                 0.5 and 1.0; 1.0 = pure noise = the first deploy denoising step, where nothing about the future leaks
                 in), fixed noise.  a = predicted clean action chunk x0 = x_t - sigma * v  (32 x 10 active dims).
                 Input gradients w.r.t. memory_actions (history) and memory_latents (history images) via K random
                 output probes u:  ||J||_F^2 ~= E ||J^T u||^2,  ||J x||^2 ~= E <J^T u, x>^2  (Hutchinson, u ~ N(0, I)).
                   S_F   = ||J||_F * ||x|| / ||a||   (the requested "relative sensitivity"; grows with input size)
                   S_dir = ||J x|| / ||a||           (first-order relative change of a when x is scaled by 1 +- eps:
                                                     dimension-fair, and <J^T u, x> summed = first-order effect of
                                                     zeroing x)
                 once for the whole chunk (u over all 32 x 10) and once for y only (u on dim 1, the push axis).
                 Finite differences at the same sigma / noise: ||a(history = 0) - a|| vs ||a(other noise) - a||.
                 Full deploy sampling (engine.generate, deploy.yaml, 10 steps) as in the OOD probe: absolute y chunk
                 with the recorded history vs zeroed history (same seed) vs another seed.
3. weights       action-history MLP: Frobenius norm / max|w| per layer vs a default-initialized layer of the same
                 shape (layer 2 was zero-initialized), per-input-column norms of layer 0 (which inputs it amplifies),
                 top singular values of layer 2, ||MLP(0)||; gist gate values.  -> <out>_weights.json (+ log).

Windows: the last request before push k (k = 2..6), memory slots c >= 2, spread over the friction range (episode
attrs sliding_friction) with k cycling 2..6 -> every 5 consecutive windows cover pushes 2-6 at similar friction.
History = recorded expert commands normalized exactly as in training (dataset reader of the checkpoint's config:
delta models use the state stats, absolute models the action stats), so no --history-fixed-dims.

Usage: acthist_attribution_probe.py <ckpt_dir> <ckpt_name> <out.jsonl> [N=50]
       acthist_attribution_probe.py --selftest [N]          (CPU: windows, dataset samples, weight stats)
       acthist_attribution_probe.py --summary NAME=path.jsonl [NAME=path.jsonl ...]
       acthist_attribution_probe.py --mlp [N]               (CPU, weights only: history-embedding variation, y share)
Env:   PROBE_SIGMAS=0.5,1.0   PROBE_K=6 (probes per sigma and per output set)   PROBE_GEN=1 (full deploy sampling)
       PROBE_DEVICE=cuda:0   PROBE_DENOISE_STEPS (smoke tests only)
"""
import json, math, os, sys, time
import numpy as np, zarr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acthist_offset_probe import ZARR, H, segment, request_before, level_of, peak_mm  # noqa: E402  (also sets sys.path)

CKPTS = {  # the three checkpoints of experiment A (used by --selftest)
    'Fnoise': ('/mnt/cpfs/workspace/memory-openwam/outputs/push_cube/push_cube_gate0_delta_acthist_hnoise_fp32_ft8ep/'
               '2026-09-27_03-41-07/training', 'checkpoint_step_2144.safetensors'),
    'K2n': ('/mnt/cpfs/workspace/memory-openwam/outputs/push_cube/push_cube_delta_acthist_hnoise_fp32_16ep/'
            '2026-09-27_03-51-31/training', 'checkpoint_step_4288.safetensors'),
    'D16': ('/mnt/cpfs/workspace/memory-openwam/outputs/push_cube/push_cube_gate0_acthist_fp32_ft16ep/'
            '2026-09-27_03-37-56/training', 'checkpoint_step_4288.safetensors'),
}
NUM_FRAMES = 33
ACT = 10          # active (unified 0-9) action dims
Y = 1             # push axis


# ------------------------------------------------------------------------------------------------ windows
def select_windows(root, n):
    """n (ep, k, t0) at the last request before push k, c = t0 / H >= 2, spread over friction, k cycling 2..6."""
    info = {}
    for ep in range(500):
        g = root[f'episode_{ep}']
        y = np.asarray(g['action0_tcp_xyz_wxyz'])[:, 1]
        pushes = segment(y, np.asarray(g['action0_is_critical'])[:, 0])
        T = y.shape[0]
        ok = {}
        for k in range(2, min(6, len(pushes)) + 1):
            t0 = request_before(pushes[k - 1])
            if t0 // H >= 2 and t0 + NUM_FRAMES <= T:
                ok[k] = t0
        info[ep] = (float(g.attrs['episode_config']['sliding_friction']), ok, pushes, T)
    order = sorted(info, key=lambda e: info[e][0])            # by friction
    used, out = set(), []
    for j in range(n):
        k = 2 + j % 5
        target = (j + 0.5) / n * len(order)
        cands = sorted((abs(i - target), e) for i, e in enumerate(order) if e not in used and k in info[e][1])
        if not cands:
            continue
        e = cands[0][1]
        used.add(e)
        fr, ok, pushes, _ = info[e]
        c = int(ok[k]) // H
        w = dict(ep=int(e), k=k, t0=int(ok[k]), c=c, friction=fr,
                 level_prev=int(pushes[k - 2]['level']), level_rec=int(pushes[k - 1]['level']))
        # swap partner: another episode also right before push k at the same c (history of the same phase and
        # length), whose previous push speed differs most; its history is read at t0 = 16 c
        rank = {x: i for i, x in enumerate(order)}
        pc = [x for x in order if x != e and info[x][1].get(k, -1) == 16 * c]
        if not pc:  # fall back: nearest c, read at the same t0 (needs 16 c + 33 steps)
            pc = [x for x in order if x != e and k in info[x][1] and 16 * c + NUM_FRAMES <= info[x][3]]
            pc = [x for x in pc if abs(info[x][1][k] // H - c) == min(abs(info[y][1][k] // H - c) for y in pc)]
        p = max(pc, key=lambda x: (abs(info[x][2][k - 2]['level'] - w['level_prev']), abs(rank[x] - rank[e])))
        w.update(p_ep=int(p), p_c_own=int(info[p][1][k]) // H, p_friction=info[p][0],
                 p_level_prev=int(info[p][2][k - 2]['level']), p_level_rec=int(info[p][2][k - 1]['level']))
        out.append(w)
    return out


def build_dataset(cfg):
    from openwam.dataloader.memmimic import MemMimicDataset
    ds = MemMimicDataset.from_config(cfg.dataloader, split='train')
    index = {(int(e), int(o)): i for i, (e, o) in enumerate(ds._index)}
    return ds, index


# ------------------------------------------------------------------------------------------------ weights
def weight_stats(mem_state):
    """mem_state: {'action_history_mlp.0.weight': tensor, ...} (fp32 CPU) -> dict of plain numbers."""
    import torch
    from torch import nn
    out = {}
    W1, b1 = mem_state['action_history_mlp.0.weight'], mem_state['action_history_mlp.0.bias']
    W2, b2 = mem_state['action_history_mlp.2.weight'], mem_state['action_history_mlp.2.bias']
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    for name, W, b in (('layer0', W1, b1), ('layer2', W2, b2)):
        ref = nn.Linear(W.shape[1], W.shape[0])           # default (kaiming-uniform) init of the same shape
        out[name] = dict(shape=list(W.shape), w_fro=float(W.norm()), w_max=float(W.abs().max()),
                         w_rms=float(W.pow(2).mean().sqrt()), b_norm=float(b.norm()), b_max=float(b.abs().max()),
                         ref_default_init_w_fro=float(ref.weight.norm()), ref_default_init_w_max=float(ref.weight.abs().max()),
                         ref_default_init_b_norm=float(ref.bias.norm()),
                         w_fro_over_default=float(W.norm() / ref.weight.norm()))
    out['layer2']['init'] = 'zeros (weight and bias)'
    out['layer0']['init'] = 'default kaiming-uniform (unknown seed)'
    s = torch.linalg.svdvals(W2.double())
    out['layer2']['top_singular'] = [round(float(v), 5) for v in s[:8]]
    out['layer2']['stable_rank'] = float((s ** 2).sum() / s[0] ** 2)
    # layer-0 column norms per input kind: features = flatten(steps, [a(10), 10*delta(10)])
    cn = W1.norm(dim=0).view(16, 2, ACT)                   # (step, abs/delta, dim)
    exp_col = math.sqrt(W1.shape[0] / (3 * W1.shape[1]))   # expected column norm under default init
    out['layer0']['col_norm_expected_default'] = exp_col
    out['layer0']['col_norm_abs_by_dim'] = [round(float(v), 4) for v in cn[:, 0].mean(0)]
    out['layer0']['col_norm_delta_by_dim'] = [round(float(v), 4) for v in cn[:, 1].mean(0)]
    out['layer0']['col_norm_delta_y_by_step'] = [round(float(v), 4) for v in cn[:, 1, Y]]
    with torch.no_grad():
        h0 = torch.nn.functional.silu(b1)
        out['mlp_of_zero_norm'] = float((W2 @ h0 + b2).norm())
    torch.set_grad_enabled(True)
    g = mem_state['gist_gate']
    out['gist_gate'] = dict(mean=float(g.mean()), min=float(g.min()), max=float(g.max()),
                            values=[round(float(v), 3) for v in g])
    gt = mem_state['gist_tokens'][0]
    out['gist_token_norms'] = [round(float(v), 4) for v in gt.norm(dim=-1)]
    return out


def weight_stats_from_file(path):
    import torch
    from safetensors import safe_open
    st = {}
    with safe_open(path, 'pt') as f:
        for k in f.keys():
            if k.startswith('memory.'):
                st[k[len('memory.'):]] = f.get_tensor(k).float()
    return weight_stats(st)


# ------------------------------------------------------------------------------------------------ model side
def one_step(arch, inputs, lat, acts, sigma, noise_v, noise_a):
    """Training-style forward at one sigma for both streams -> predicted clean actions (32, ACT) float32."""
    import torch
    dt, dev = arch.dtype, arch.device
    f = dict(inputs)
    actions = f.pop('actions').float()
    for key in ('max_timestep_boundary', 'min_timestep_boundary', 'action_is_pad', 'video_is_pad', 'action_step_weight',
                'use_gradient_checkpointing', 'use_gradient_checkpointing_offload'):
        f.pop(key, None)
    proprio = f.pop('proprio', None)
    pmask = f.pop('proprio_mask', None)
    if pmask is not None:
        f['_proprio_sample_mask'] = pmask
    lv = (1 - sigma) * f['input_latents'] + sigma * noise_v
    if f.get('first_frame_latents') is not None:
        lv = lv.clone()
        lv[:, :, 0:1] = f['first_frame_latents']
    f['latents'] = lv.to(dt)
    f['memory_latents'] = lat
    f['memory_actions'] = acts
    noisy_a = (1 - sigma) * actions + sigma * noise_a
    t = torch.full((1,), sigma * 1000.0, dtype=dt, device=dev)
    _, a_pred = arch(noisy_a.to(dt), t, proprio=proprio, use_gradient_checkpointing=False,
                     use_gradient_checkpointing_offload=False, **f, timestep=t)
    x0 = noisy_a - sigma * a_pred.float()
    return x0[0, :, :ACT]


def signal_size(arch, lat, acts, times):
    import torch
    mem = arch.memory
    dit = arch.video_backbone.dit
    with torch.no_grad():
        emb = mem.action_embedding(acts).float()[0]                          # (S, dim)
        emb0 = mem.action_embedding(torch.zeros_like(acts[:, :1])).float()[0, 0]   # MLP(0), the anchor's constant
        var = (emb - emb0).norm(dim=-1).cpu()                                # history-dependent part per slot
        gist = mem.gist_tokens.float()[0]                                    # (8, dim)
        g_norm = float(gist.norm(dim=-1).mean())
        tok = dit.patchify(lat.to(dtype=arch.dtype, device=arch.device)).float()[0]   # (dim, S, h, w)
        f_norm = tok.norm(dim=0).mean(dim=(-1, -2))                          # (S,)
        e_norm = emb.norm(dim=-1).cpu()
        with_hist = (emb.to(gist.device)[:, None] + gist[None]).norm(dim=-1).mean(-1).cpu()
    r_g = (e_norm / g_norm).tolist()
    r_f = (e_norm / f_norm.cpu()).tolist()
    v_g = (var / g_norm).tolist()
    v_f = (var / f_norm.cpu()).tolist()
    real = [i for i, t in enumerate(times) if t > 0]
    anc = [i for i, t in enumerate(times) if t == 0]
    return dict(gist_norm=g_norm, emb_norm=[round(v, 4) for v in e_norm.tolist()],
                frame_tok_norm=[round(v, 4) for v in f_norm.tolist()],
                ratio_gist=[round(v, 5) for v in r_g], ratio_frame=[round(v, 5) for v in r_f],
                gist_plus_hist_norm=[round(v, 4) for v in with_hist.tolist()],
                ratio_gist_mean=float(np.mean([r_g[i] for i in real])), ratio_frame_mean=float(np.mean([r_f[i] for i in real])),
                ratio_gist_last=float(r_g[real[-1]]), ratio_frame_last=float(r_f[real[-1]]),
                mlp0_norm=float(emb0.norm()), var_norm=[round(v, 4) for v in var.tolist()],
                var_ratio_gist_mean=float(np.mean([v_g[i] for i in real])), var_ratio_frame_mean=float(np.mean([v_f[i] for i in real])),
                var_ratio_gist_last=float(v_g[real[-1]]), var_ratio_frame_last=float(v_f[real[-1]]),
                ratio_gist_anchor=float(r_g[anc[0]]) if anc else None, ratio_frame_anchor=float(r_f[anc[0]]) if anc else None)


def sensitivity(arch, inputs, times, sigma, seed, K, partner):
    import torch
    dev = arch.device
    gen = torch.Generator().manual_seed(seed)
    noise_v = torch.randn(inputs['input_latents'].shape, generator=gen).to(dev, arch.dtype)
    noise_a = torch.randn(inputs['actions'].shape, generator=gen).to(dev, torch.float32)
    x_act = inputs['memory_actions'].detach().float().clone().requires_grad_(True)
    x_lat = inputs['memory_latents'].detach().float().clone().requires_grad_(True)
    real = torch.tensor([t > 0 for t in times], device=dev)
    a = one_step(arch, inputs, x_lat, x_act, sigma, noise_v, noise_a)
    a_d = a.detach()
    res = dict(sigma=sigma, a_norm=float(a_d.norm()), a_norm_y=float(a_d[:, Y].norm()))
    xa_norm = float(x_act.detach().norm()); xl_norm = float(x_lat.detach().norm())
    res.update(x_act_norm=xa_norm, x_lat_norm=xl_norm)
    for tag in ('all', 'y'):
        F2a = F2l = D2a = D2l = 0.0
        slot_a = torch.zeros(len(times), device=dev); slot_l = torch.zeros(len(times), device=dev)
        for i in range(K):
            u = torch.randn(a.shape, generator=gen).to(dev)
            if tag == 'y':
                u = u * 0; u[:, Y] = torch.randn(a.shape[0], generator=gen).to(dev)
            ga, gl = torch.autograd.grad((a * u).sum(), [x_act, x_lat], retain_graph=True)
            ga, gl = ga.float(), gl.float()
            F2a += float(ga[:, real].pow(2).sum()); F2l += float(gl.pow(2).sum())   # anchor history is always 0
            D2a += float((ga * x_act.detach()).sum()) ** 2; D2l += float((gl * x_lat.detach()).sum()) ** 2
            slot_a += ga[0].pow(2).sum(dim=(-1, -2)); slot_l += gl[0].pow(2).sum(dim=(0, -1, -2))
        an = res['a_norm'] if tag == 'all' else res['a_norm_y']
        Ja, Jl = math.sqrt(F2a / K), math.sqrt(F2l / K)
        Jxa, Jxl = math.sqrt(D2a / K), math.sqrt(D2l / K)
        res[tag] = dict(J_act_F=Ja, J_lat_F=Jl, Jx_act=Jxa, Jx_lat=Jxl,
                        S_act_F=Ja * xa_norm / an, S_lat_F=Jl * xl_norm / an, S_act_dir=Jxa / an, S_lat_dir=Jxl / an,
                        ratio_F=(Ja * xa_norm) / max(Jl * xl_norm, 1e-30), ratio_dir=Jxa / max(Jxl, 1e-30),
                        slot_J_act=[round(math.sqrt(float(v) / K), 6) for v in slot_a],
                        slot_J_lat=[round(math.sqrt(float(v) / K), 6) for v in slot_l],
                        J_act_anchor=math.sqrt(float(slot_a[~real].sum()) / K) if (~real).any() else None)
    del a
    # finite differences at the same sigma
    with torch.no_grad():
        a_zero = one_step(arch, inputs, x_lat.detach(), torch.zeros_like(x_act), sigma, noise_v, noise_a)
        gen2 = torch.Generator().manual_seed(seed + 7)
        nv2 = torch.randn(inputs['input_latents'].shape, generator=gen2).to(dev, arch.dtype)
        na2 = torch.randn(inputs['actions'].shape, generator=gen2).to(dev, torch.float32)
        a_seed = one_step(arch, inputs, x_lat.detach(), x_act.detach(), sigma, nv2, na2)
        # cross-episode swaps (both in distribution): partner's history commands only / partner's history images only
        a_sh = one_step(arch, inputs, x_lat.detach(), partner['memory_actions'].float(), sigma, noise_v, noise_a)
        a_si = one_step(arch, inputs, partner['memory_latents'].float(), x_act.detach(), sigma, noise_v, noise_a)
    fd = {}
    for name, a2 in (('zero_hist', a_zero), ('seed', a_seed), ('swap_hist', a_sh), ('swap_img', a_si)):
        fd[f'd_{name}'] = float((a2 - a_d).norm())
        fd[f'd_{name}_y'] = float((a2 - a_d)[:, Y].norm())
    for name in ('zero_hist', 'swap_hist', 'swap_img'):
        fd[f'{name}_over_seed'] = fd[f'd_{name}'] / max(fd['d_seed'], 1e-30)
        fd[f'{name}_over_seed_y'] = fd[f'd_{name}_y'] / max(fd['d_seed_y'], 1e-30)
    fd['zero_over_seed'], fd['zero_over_seed_y'] = fd['zero_hist_over_seed'], fd['zero_hist_over_seed_y']
    fd['swap_hist_over_img'] = fd['d_swap_hist'] / max(fd['d_swap_img'], 1e-30)
    fd['swap_hist_over_img_y'] = fd['d_swap_hist_y'] / max(fd['d_swap_img_y'], 1e-30)
    res['fd'] = fd
    return res


def full_generate(engine, arch, sample_mem, first_frame, proprio_raw, seed, action_repr, partner_mem):
    """Deploy sampler: base / zero history / other seed -> absolute y (m) of the 32-step chunk."""
    from openwam.dataloader.memmimic import delta_to_pose10
    out = {}
    for name, acts, img, sd in (('base', sample_mem['memory_actions'], sample_mem, seed),
                                ('zero', np.zeros_like(sample_mem['memory_actions']), sample_mem, seed),
                                ('seed2', sample_mem['memory_actions'], sample_mem, seed + 7),
                                ('swap_hist', partner_mem['memory_actions'], sample_mem, seed),
                                ('swap_img', sample_mem['memory_actions'], partner_mem, seed)):
        cond = dict(prompt=sample_mem['prompt'], first_frame_image=[first_frame], proprio=proprio_raw, seed=int(sd),
                    memory_times=sample_mem['memory_times'], memory_context_index=sample_mem['memory_context_index'],
                    memory_actions=acts)
        if img.get('memory_latents') is not None:
            cond['memory_latents'] = img['memory_latents']
        else:
            cond['memory_video'] = img['memory_video']
        a = np.asarray(engine.generate(cond)['actions'], dtype=np.float32)
        if action_repr == 'delta':
            a = delta_to_pose10(a, proprio_raw)
        out[name] = a
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    import torch
    if os.environ.get('PROBE_DEVICE', 'cuda:0') == 'cpu':   # CPU smoke test on a host whose CUDA init aborts
        torch.cuda.is_available = lambda: False
        torch.cuda.device_count = lambda: 0

        def _no_cuda(*a, **k):
            raise RuntimeError('CUDA touched in CPU smoke mode')
        torch.cuda._lazy_init = _no_cuda
    from omegaconf import OmegaConf
    from openwam.dataloader.memmimic import pose10_from_xyz_wxyz
    from openwam.deploy.engine import JointInferenceEngine
    from openwam.deploy.model_loader import load_from_checkpoint_dir
    from openwam.deploy.server import merge_deploy_cfg

    ck_dir, ck, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 50
    sigmas = [float(s) for s in os.environ.get('PROBE_SIGMAS', '0.5,1.0').split(',')]
    K = int(os.environ.get('PROBE_K', '6'))
    do_gen = os.environ.get('PROBE_GEN', '1') == '1'
    dev = os.environ.get('PROBE_DEVICE', 'cuda:0')
    t_load = time.time()
    cfg, arch = load_from_checkpoint_dir(ck_dir, device=dev, ckpt_name=ck)
    arch.requires_grad_(False)
    arch.eval()
    action_repr = str(OmegaConf.select(cfg, 'dataloader.action_repr', default='absolute'))
    deploy_cfg = OmegaConf.load('/mnt/cpfs/workspace/OpenWAM/configs/deploy.yaml')
    OmegaConf.update(deploy_cfg, 'optimization.compile.enabled', False, merge=False)
    OmegaConf.update(deploy_cfg, 'optimization.decode_video', False, merge=False)
    if os.environ.get('PROBE_DENOISE_STEPS'):   # smoke tests only; default = deploy.yaml (10)
        OmegaConf.update(deploy_cfg, 'inference.denoise_steps', int(os.environ['PROBE_DENOISE_STEPS']), merge=False)
    engine = JointInferenceEngine(cfg=merge_deploy_cfg(cfg, deploy_cfg), architecture=arch)
    mp = next(arch.memory.parameters())
    print(f'ckpt {ck_dir} {ck} | action_repr {action_repr} | memory module on {mp.device} {mp.dtype} | '
          f'model {arch.dtype} | sigmas {sigmas} K {K} gen {do_gen} | load {time.time() - t_load:.0f} s', flush=True)

    # 3. weights (once)
    w_path = out_path.replace('.jsonl', '') + '_weights.json'
    ws = weight_stats({k: v.detach().float().cpu() for k, v in arch.memory.state_dict().items()})
    json.dump(ws, open(w_path, 'w'), indent=1)
    print('weights:', json.dumps({k: ws[k] for k in ('layer0', 'layer2')}, default=str)[:1500], flush=True)
    print('MLP(0) norm', ws['mlp_of_zero_norm'], '| gist gate', ws['gist_gate']['mean'], flush=True)

    root = zarr.open(ZARR, 'r')
    windows = select_windows(root, n)
    ds, index = build_dataset(cfg)
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line); done.add((r['ep'], r['k']))
    fout = open(out_path, 'a')
    t_start = time.time()
    for w in windows:
        if (w['ep'], w['k']) in done:
            continue
        t_w = time.time()
        sample = ds[index[(w['ep'], w['t0'])]]
        assert sample['memory_context_index'] == w['c'], (w, sample['memory_context_index'])
        times = [int(t) for t in sample['memory_times']]
        first_frame = sample['video'][0]
        mem_side = dict(prompt=sample['prompt'], memory_times=times, memory_context_index=int(w['c']),
                        memory_actions=sample['memory_actions'].numpy().astype(np.float32),
                        memory_latents=sample.get('memory_latents'), memory_video=sample.get('memory_video'))
        inputs = arch.prepare_inputs([sample])
        ps = ds[index[(w['p_ep'], 16 * w['c'])]]
        assert [int(t) for t in ps['memory_times']] == times
        p_mem = dict(memory_actions=ps['memory_actions'].numpy().astype(np.float32),
                     memory_latents=ps.get('memory_latents'), memory_video=ps.get('memory_video'))
        if ps.get('memory_latents') is not None:
            p_lat = ps['memory_latents'][:, times].unsqueeze(0).to(inputs['memory_latents'].device, inputs['memory_latents'].dtype)
        else:
            p_lat = arch.prepare_memory_inputs([dict(ps, memory_actions=ps['memory_actions'])])['memory_latents']
        partner = dict(memory_actions=ps['memory_actions'].unsqueeze(0).to(inputs['memory_actions'].device),
                       memory_latents=p_lat)
        seed = 1000 * w['ep'] + w['k']
        rec = dict(w, n_slots=len(times), times=times, action_repr=action_repr, seed=seed)
        rec['signal'] = signal_size(arch, inputs['memory_latents'], inputs['memory_actions'], times)
        rec['grad'] = {}
        for sg in sigmas:
            rec['grad'][f'{sg:g}'] = sensitivity(arch, inputs, times, sg, seed + int(sg * 100), K, partner)
        if do_gen:
            g = root[f'episode_{w["ep"]}']
            t0 = w['t0']
            proprio_raw = pose10_from_xyz_wxyz(np.asarray(g['robot0_tcp_xyz_wxyz'][t0:t0 + 1]),
                                               np.asarray(g['robot0_gripper_width'][t0:t0 + 1]))[0]
            y_rec = np.asarray(g['action0_tcp_xyz_wxyz'][t0:t0 + NUM_FRAMES - 1])[:, 1].astype(np.float64)
            outs = full_generate(engine, arch, mem_side, first_frame, proprio_raw, seed, action_repr, p_mem)
            yb = outs['base'][:, Y].astype(np.float64)
            gen = dict(pred_y_base=[round(float(v), 6) for v in yb],
                       level_base=level_of(peak_mm(yb)), level_rec_chunk=level_of(peak_mm(y_rec)),
                       mae_rec_mm=float(np.abs(yb - y_rec).mean() * 1000))
            for c in ('zero', 'seed2', 'swap_hist', 'swap_img'):
                yc = outs[c][:, Y].astype(np.float64)
                gen[f'level_{c}'] = level_of(peak_mm(yc))
                gen[f'dlevel_{c}'] = gen[f'level_{c}'] - gen['level_base']
                gen[f'dy_l2_mm_{c}'] = float(np.linalg.norm(yc - yb) * 1000)
                gen[f'dy_mean_abs_mm_{c}'] = float(np.abs(yc - yb).mean() * 1000)
                gen[f'dxyz_l2_mm_{c}'] = float(np.linalg.norm(outs[c][:, :3] - outs['base'][:, :3]) * 1000)
            # fraction of the partner's (expert) push-k level difference the prediction moves by
            dl = w['p_level_rec'] - w['level_rec']
            for c in ('swap_hist', 'swap_img'):
                gen[f'transfer_{c}'] = gen[f'dlevel_{c}'] / dl if dl != 0 else None
            rec['gen'] = gen
        rec['sec'] = round(time.time() - t_w, 1)
        fout.write(json.dumps(rec) + '\n'); fout.flush()
        gs = rec['grad'][f'{sigmas[0]:g}']
        print(f'ep {w["ep"]} k {w["k"]} c {w["c"]} fr {w["friction"]:.4f} | hist/gist {rec["signal"]["ratio_gist_mean"]:.4f} '
              f'hist/frame {rec["signal"]["ratio_frame_mean"]:.4f} | σ{sigmas[0]:g} S_dir act {gs["all"]["S_act_dir"]:.4f} '
              f'lat {gs["all"]["S_lat_dir"]:.4f} | fd zero/seed {gs["fd"]["zero_over_seed"]:.3f}'
              + f' swapH/seed {gs["fd"]["swap_hist_over_seed"]:.3f} swapI/seed {gs["fd"]["swap_img_over_seed"]:.3f}'
              + (f' | gen dy zero {rec["gen"]["dy_l2_mm_zero"]:.2f} seed {rec["gen"]["dy_l2_mm_seed2"]:.2f} '
                 f'swapH {rec["gen"]["dy_l2_mm_swap_hist"]:.2f} swapI {rec["gen"]["dy_l2_mm_swap_img"]:.2f} mm, '
                 f'dlv swapH {rec["gen"]["dlevel_swap_hist"]:+.2f} swapI {rec["gen"]["dlevel_swap_img"]:+.2f} '
                 f'(partner {w["p_level_rec"] - w["level_rec"]:+d})' if do_gen else '')
              + f' | {rec["sec"]} s ({time.time() - t_start:.0f} s total)', flush=True)
    print('ALL DONE', flush=True)
    summary([('this', out_path)])


# ------------------------------------------------------------------------------------------------ summary
def _ms(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return 'nan'
    return f'{v.mean():.4g} ± {v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0:.2g}'


def _med(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    return f'{np.median(v):.4g}' if len(v) else 'nan'


def summary(named):
    rows = {name: [json.loads(l) for l in open(p)] for name, p in named}
    print('\n## 1. history-signal size (mean ± s.e. over windows; per window = mean over real slots)')
    print('| ckpt | n | ‖MLP(h)‖/‖gist‖ | same, newest slot | anchor ‖MLP(0)‖/‖gist‖ | ‖MLP(h)‖/‖frame tok‖ | anchor / frame | '
          '‖MLP(h)−MLP(0)‖/‖gist‖ | ‖MLP(h)−MLP(0)‖/‖frame tok‖ | ‖gist‖ | ‖MLP(0)‖ |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for name, rs in rows.items():
        s = [r['signal'] for r in rs]
        print(f'| {name} | {len(rs)} | {_ms([x["ratio_gist_mean"] for x in s])} | {_ms([x["ratio_gist_last"] for x in s])} | '
              f'{_ms([x["ratio_gist_anchor"] for x in s])} | {_ms([x["ratio_frame_mean"] for x in s])} | '
              f'{_ms([x["ratio_frame_anchor"] for x in s])} | {_ms([x.get("var_ratio_gist_mean") for x in s])} | '
              f'{_ms([x.get("var_ratio_frame_mean") for x in s])} | {_ms([x["gist_norm"] for x in s])} | '
              f'{_ms([x.get("mlp0_norm") for x in s])} |')
    sig = sorted({k for rs in rows.values() for r in rs for k in r['grad']}, key=float)
    for sg in sig:
        for tag in ('all', 'y'):
            print(f'\n## 2. sensitivity, sigma = {sg}, outputs = {"whole chunk (32x10)" if tag == "all" else "y only"} '
                  f'(mean ± s.e.; median in brackets)')
            print('| ckpt | S_F hist | S_F img | S_F hist/img | S_dir hist | S_dir img | S_dir hist/img |')
            print('|---|---|---|---|---|---|---|')
            for name, rs in rows.items():
                g = [r['grad'][sg][tag] for r in rs if sg in r['grad']]
                print(f'| {name} | {_ms([x["S_act_F"] for x in g])} | {_ms([x["S_lat_F"] for x in g])} | '
                      f'{_ms([x["ratio_F"] for x in g])} [{_med([x["ratio_F"] for x in g])}] | {_ms([x["S_act_dir"] for x in g])} | '
                      f'{_ms([x["S_lat_dir"] for x in g])} | {_ms([x["ratio_dir"] for x in g])} [{_med([x["ratio_dir"] for x in g])}] |')
            sfx = '' if tag == 'all' else '_y'
            print(f'\n  finite differences at the same sigma / noise, ‖Δa‖ / ‖Δa‖ of a reseed (median in brackets):')
            print('| ckpt | zero history | swap history (partner ep.) | swap images (partner ep.) | swap hist / swap img | ‖Δa‖ reseed |')
            print('|---|---|---|---|---|---|')
            for name, rs in rows.items():
                fds = [r['grad'][sg]['fd'] for r in rs if sg in r['grad']]
                col = lambda key: f'{_ms([x.get(key) for x in fds])} [{_med([x.get(key) for x in fds])}]'
                print(f'| {name} | {col("zero_hist_over_seed" + sfx)} | {col("swap_hist_over_seed" + sfx)} | '
                      f'{col("swap_img_over_seed" + sfx)} | {col("swap_hist_over_img" + sfx)} | {col("d_seed" + sfx)} |')
    if any('gen' in r for rs in rows.values() for r in rs):
        print('\n## 2b. full deploy sampling (10 steps): recorded history vs zeroed history (same seed) vs other seed')
        print('| ckpt | n | ‖Δy‖ mm zero-hist | ‖Δy‖ mm swap-hist | ‖Δy‖ mm swap-img | ‖Δy‖ mm reseed | |Δlevel| zero | '
              '|Δlevel| swap-hist | |Δlevel| swap-img | |Δlevel| reseed | base level err vs expert | chunk MAE vs expert mm |')
        print('|---|---|---|---|---|---|---|---|---|---|---|---|')
        for name, rs in rows.items():
            gs = [r['gen'] for r in rs if 'gen' in r]
            m = lambda key, f=lambda v: v: _ms([f(x[key]) for x in gs if x.get(key) is not None])
            print(f'| {name} | {len(gs)} | {m("dy_l2_mm_zero")} | {m("dy_l2_mm_swap_hist")} | {m("dy_l2_mm_swap_img")} | '
                  f'{m("dy_l2_mm_seed2")} | {m("dlevel_zero", abs)} | {m("dlevel_swap_hist", abs)} | {m("dlevel_swap_img", abs)} | '
                  f'{m("dlevel_seed2", abs)} | {_ms([x["level_base"] - x["level_rec_chunk"] for x in gs])} | {m("mae_rec_mm")} |')
        print('\n  transfer = Δlevel(pred, swap) / (partner expert level − own expert level) of push k; 0 = ignores, 1 = follows')
        print('  (push 2: every episode\'s history before push 2 is the same fixed first push, so swap-hist is a no-op there)')
        print('| ckpt | pushes | n | history identical to partner\'s | transfer swap-hist | transfer swap-img |')
        print('|---|---|---|---|---|---|')
        for name, rs in rows.items():
            for lab, ks in (('k = 2', (2,)), ('k = 3..6', (3, 4, 5, 6))):
                rk = [r for r in rs if r['k'] in ks and 'gen' in r and r['gen'].get('transfer_swap_hist') is not None]
                same = sum(r['grad'][sig[0]]['fd']['d_swap_hist'] == 0 for r in rk)
                gs = [r['gen'] for r in rk]
                print(f'| {name} | {lab} | {len(gs)} | {same} | {_ms([x["transfer_swap_hist"] for x in gs])} '
                      f'[{_med([x["transfer_swap_hist"] for x in gs])}] | {_ms([x["transfer_swap_img"] for x in gs])} '
                      f'[{_med([x["transfer_swap_img"] for x in gs])}] |')
    print('\n## by push k (sigma = %s, whole chunk, medians): S_dir hist/img, FD swap-hist/swap-img, gen ‖Δy‖ zero/reseed' % sig[0])
    for name, rs in rows.items():
        parts = []
        for k in range(2, 7):
            rk = [r for r in rs if r['k'] == k]
            if not rk:
                continue
            g = [r['grad'][sig[0]]['all']['ratio_dir'] for r in rk]
            fd = [r['grad'][sig[0]]['fd'].get('swap_hist_over_img', float('nan')) for r in rk]
            gz = [r['gen']['dy_l2_mm_zero'] / max(r['gen']['dy_l2_mm_seed2'], 1e-9) for r in rk if 'gen' in r]
            parts.append(f'k{k} (n={len(rk)}): {_med(g)} / {_med(fd)} / {_med(gz)}')
        print(f'- {name}: ' + '; '.join(parts))


# ------------------------------------------------------------------------------------------------ selftest
def selftest(n):
    from omegaconf import OmegaConf
    root = zarr.open(ZARR, 'r')
    t = time.time()
    ws = select_windows(root, n)
    print(f'{len(ws)} windows ({time.time() - t:.0f} s):')
    for w in ws:
        print('  ', w)
    print('k counts', {k: sum(w['k'] == k for w in ws) for k in range(2, 7)}, '| c range', min(w['c'] for w in ws),
          max(w['c'] for w in ws), '| friction range %.4f..%.4f' % (ws[0]['friction'], ws[-1]['friction']))
    for name, (d, ck) in CKPTS.items():
        cfg = OmegaConf.load(os.path.join(d, 'config.yaml'))
        ds, index = build_dataset(cfg)
        st_ck = np.load(os.path.join(d, 'normalization_stats.npy'), allow_pickle=True).item()
        for blk in ('action', 'state'):
            for key in ('min', 'max'):
                assert np.allclose(st_ck[blk][key], ds._action_stats[key] if blk == 'action' else ds._state_stats[key]), (name, blk, key)
        for w in ws[:2]:
            s = ds[index[(w['ep'], w['t0'])]]
            ma = s['memory_actions'].numpy()
            assert s['memory_context_index'] == w['c'] and ma.shape == (len(s['memory_times']), H, ACT)
            assert s['memory_times'][0] == 0 and np.all(ma[0] == 0)
            print(f'{name}: ep {w["ep"]} k {w["k"]} c {w["c"]} times {s["memory_times"]} memory_actions {ma.shape} '
                  f'|real slots| mean {np.abs(ma[1:]).mean():.3f} y range {ma[1:, :, Y].min():.3f}..{ma[1:, :, Y].max():.3f} '
                  f'latents {tuple(s["memory_latents"].shape) if s.get("memory_latents") is not None else None} '
                  f'action {tuple(s["action"].shape)} repr {cfg.dataloader.action_repr}')
        wsd = weight_stats_from_file(os.path.join(d, ck))
        print(f'{name} weights: L0 fro {wsd["layer0"]["w_fro"]:.3f} (default {wsd["layer0"]["ref_default_init_w_fro"]:.3f}) '
              f'L2 fro {wsd["layer2"]["w_fro"]:.3f} max {wsd["layer2"]["w_max"]:.4f} b {wsd["layer2"]["b_norm"]:.3f} '
              f'(default-init fro {wsd["layer2"]["ref_default_init_w_fro"]:.3f}) top sv {wsd["layer2"]["top_singular"][:4]} '
              f'stable rank {wsd["layer2"]["stable_rank"]:.2f} | MLP(0) {wsd["mlp_of_zero_norm"]:.3f} | gate mean '
              f'{wsd["gist_gate"]["mean"]:.3f} | gist norms {wsd["gist_token_norms"][:3]}')
        print('   L0 col norm abs by dim  ', wsd['layer0']['col_norm_abs_by_dim'], 'expected', round(wsd['layer0']['col_norm_expected_default'], 4))
        print('   L0 col norm delta by dim', wsd['layer0']['col_norm_delta_by_dim'])
    print('selftest ok')


def mlp_cpu(n):
    """CPU, weights only: how much of the history embedding varies with the history, and how much of that is the
    y (push-axis) motion.  For each ckpt, the action-history MLP of its safetensors on the n windows' recorded
    histories (real slots):  var = ||e - mean e|| / ||gist||  (variation across slots and windows);
    y share = ||MLP(h) - MLP(h with y held at its slot mean)|| / ||e - mean e||  (y held constant -> no y speed)."""
    import torch
    from omegaconf import OmegaConf
    from safetensors import safe_open
    root = zarr.open(ZARR, 'r')
    ws = select_windows(root, n)
    for name, (d, ck) in CKPTS.items():
        with safe_open(os.path.join(d, ck), 'pt') as f:
            st = {k[len('memory.'):]: f.get_tensor(k).float() for k in f.keys() if k.startswith('memory.')}
        W1, b1, W2, b2 = (st[f'action_history_mlp.{k}'] for k in ('0.weight', '0.bias', '2.weight', '2.bias'))

        def mlp(a):  # (S, 16, 10) -> (S, dim), same features as MemoryTokens.action_embedding
            delta = torch.diff(a, dim=1, prepend=a[:, :1])
            x = torch.cat([a, 10.0 * delta], dim=-1).flatten(1)
            return torch.nn.functional.silu(x @ W1.T + b1) @ W2.T + b2
        cfg = OmegaConf.load(os.path.join(d, 'config.yaml'))
        ds, index = build_dataset(cfg)
        E, EY = [], []
        for w in ws:
            s_ = ds[index[(w['ep'], w['t0'])]]
            a = s_['memory_actions'][1:].float()          # real slots
            ay = a.clone(); ay[:, :, Y] = a[:, :, Y].mean(dim=1, keepdim=True)
            with torch.no_grad():
                E.append(mlp(a)); EY.append(mlp(ay))
        E, EY = torch.cat(E), torch.cat(EY)
        g = st['gist_tokens'][0].norm(dim=-1).mean()
        dev = (E - E.mean(0)).norm(dim=-1)
        yshare = (E - EY).norm(dim=-1)
        print(f'{name}: {E.shape[0]} slots | ||e|| / ||gist|| {float(E.norm(dim=-1).mean() / g):.3f} | '
              f'||e - mean e|| / ||gist|| {float(dev.mean() / g):.3f} | ||MLP(h) - MLP(h, y frozen)|| / ||gist|| '
              f'{float(yshare.mean() / g):.3f} | y share of the variation {float(yshare.mean() / dev.mean()):.3f}')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--selftest']:
        selftest(int(sys.argv[2]) if len(sys.argv) > 2 else 50)
    elif sys.argv[1:2] == ['--mlp']:
        mlp_cpu(int(sys.argv[2]) if len(sys.argv) > 2 else 50)
    elif sys.argv[1:2] == ['--summary']:
        summary([tuple(a.split('=', 1)) for a in sys.argv[2:]])
    else:
        main()
