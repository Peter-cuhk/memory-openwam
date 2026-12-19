"""Summarize acthist_gripfix_replay.py: per mode, y MAE vs the recorded commands, push-level error, history deviation.
Usage: acthist_gripfix_summary.py <out.jsonl> [more.jsonl ...]   (compares the modes present in the files)
"""
import json, sys
from collections import defaultdict
import numpy as np

rows = [json.loads(l) for p in sys.argv[1:] for l in open(p)]
modes = [m for m in ['own', 'fix_xzg', 'fix_y', 'recorded'] if any(r['mode'] == m for r in rows)]
eps = sorted({r['ep'] for r in rows})
# only episodes finished in every mode, so the modes are compared on the same requests
done = [e for e in eps if all(any(r['ep'] == e and r['mode'] == m for r in rows) for m in modes)]
last_t = {e: max(r['t'] for r in rows if r['ep'] == e and r['mode'] == modes[0]) for e in done}
done = [e for e in done if all(max(r['t'] for r in rows if r['ep'] == e and r['mode'] == m) == last_t[e] for m in modes)]
print(f'episodes complete in all modes: {done}')
print(f'{"mode":>9} {"y MAE mm":>9} {"MAE push-start":>14} {"level err":>9} {"|level err|":>11} {"hist dev (normalized, mean |own - recorded|)":>48}')
for m in modes:
    rs = [r for r in rows if r['mode'] == m and r['ep'] in done]
    if not rs:
        continue
    mae = np.mean([r['mae_mm'] for r in rs])
    ps = [r for r in rs if 'k' in r]
    mae_p = np.mean([r['mae_mm'] for r in ps]) if ps else float('nan')
    lerr = np.mean([abs(r['pred_level'] - r['level_rec']) for r in ps]) if ps else float('nan')
    lsgn = np.mean([r['pred_level'] - r['level_rec'] for r in ps]) if ps else float('nan')
    dev = defaultdict(list)
    for r in rs:
        if r['dev']:
            for kk, v in r['dev'].items():
                dev[kk].append(v)
    dv = '  '.join(f'{kk} {np.mean(v):.3f}' for kk, v in dev.items())
    print(f'{m:>9} {mae:9.2f} {mae_p:14.2f} {lsgn:+9.2f} {lerr:11.2f}   {dv}')
print('(hist dev is of the history the server BUILT from its own outputs, before the mode swaps parts of it)')
print('signed push-level error (pred - expert, levels) per push k:')
for m in modes:
    rs = [r for r in rows if r['mode'] == m and r['ep'] in done and 'k' in r]
    print(f'{m:>9} ' + '  '.join(f'k{k}: {np.mean([r["pred_level"] - r["level_rec"] for r in rs if r["k"] == k]):+.2f}'
                                 for k in sorted({r['k'] for r in rs})))
