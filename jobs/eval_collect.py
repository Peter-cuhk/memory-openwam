"""Sum a sharded push_cube eval: python eval_collect.py <run_base> -> 'run_base: K/N' (needs every shard's EVAL_DONE)."""
import glob, sys, zarr
sys.path.insert(0, '/mnt/cpfs/workspace/OpenWAM/benchmarks/memmimic')
from analyze_push_cube import episode_rows
run = sys.argv[1]
E = '/mnt/cpfs/workspace/memory-openwam/outputs/eval'
shards = sorted(glob.glob(f'{E}/{run}_s[0-9]*'))
k = n = 0
for d in shards:
    r = zarr.open(f'{d}/rollout/episode_data.zarr', 'r')
    rows = episode_rows(r, sorted(int(x.split('_')[1]) for x in r.keys() if x.startswith('episode_')))
    k += sum(x['success'] for x in rows); n += len(rows)
print(f'{run}: {k}/{n} from {len(shards)} shards')
