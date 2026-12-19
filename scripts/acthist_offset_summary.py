"""Summarize acthist_offset_probe.py output: how many levels the next push moves per level of history edit.
Usage: acthist_offset_summary.py <D.jsonl> [<F.jsonl> ...]
"""
import json, sys
from collections import defaultdict
import numpy as np


def load(path):
    rows = defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        rows[(r['ep'], r['k'])][r['cond']] = r
    return rows


def slope(pairs):
    x = np.array([p[0] for p in pairs], float); y = np.array([p[1] for p in pairs], float)
    if len(x) < 3 or (x ** 2).sum() == 0:
        return float('nan'), float('nan'), len(x)
    b = (x * y).sum() / (x ** 2).sum()
    res = y - b * x
    se = np.sqrt((res ** 2).sum() / max(len(x) - 1, 1) / (x ** 2).sum())
    return b, se, len(x)


def summarize(path):
    rows = load(path)
    name = path.split('/')[-1].replace('.jsonl', '')
    print(f'=== {name}: {len(rows)} (episode, push) pairs')
    by_k = defaultdict(lambda: defaultdict(list))
    for (ep, k), cs in rows.items():
        if 'base' not in cs:
            continue
        b = cs['base']; p0 = b['pred_level']; yb = np.array(b['pred_y'])
        for key in (k, 'all'):
            d = by_k[key]
            d['err'].append(p0 - b['level_rec'])
            for c, r in cs.items():
                if c == 'base':
                    continue
                dout = r['pred_level'] - p0
                if c.startswith('last'):
                    d['last'].append((r['din'], dout))
                elif c.startswith('all'):
                    d['allp'].append((r['din'], dout))
                elif c == 'off+3mm':
                    d['off'].append(dout)
                    d['off_mm'].append(float((np.array(r['pred_y']) - yb).mean() * 1000))
                elif c == 'base2':
                    d['noise'].append(dout)
    print(f'{"push":>5} {"n":>4} {"base err":>13} {"seed noise":>10} {"slope last±":>15} {"slope all±1":>15} '
          f'{"off+3mm: Δlv":>13} {"Δy mm":>7}')
    for key in [2, 3, 4, 5, 6, 'all']:
        if key not in by_k:
            continue
        d = by_k[key]
        e = np.array(d['err']); nz = np.array(d['noise'])
        bl, sl, _ = slope(d['last']); ba, sa, _ = slope(d['allp'])
        print(f'{str(key):>5} {len(e):>4} {e.mean():+6.2f}±{np.abs(e).mean():4.2f} {nz.std() if len(nz) else float("nan"):10.2f} '
              f'{bl:+7.2f}±{sl:4.2f}   {ba:+7.2f}±{sa:4.2f}   {np.mean(d["off"]) if d["off"] else float("nan"):+10.2f} '
              f'{np.mean(d["off_mm"]) if d["off_mm"] else float("nan"):+7.2f}')
    d = by_k['all']
    print('  per Δin (last push only): ' + ', '.join(
        f'{dl:+d}: {np.mean([o for i, o in d["last"] if i == dl]):+.2f}' for dl in (-2, -1, 1, 2)
        if any(i == dl for i, _ in d['last'])))
    print('  (levels; base err = mean signed / mean |pred - expert| of push k; slope 0 = ignores history, 1 = copies, >1 = amplifies)')
    # every condition vs base: push-speed change and whole-chunk change (the latter also catches timing shifts)
    per = defaultdict(lambda: defaultdict(list))
    for (ep, k), cs in rows.items():
        if 'base' not in cs:
            continue
        b = cs['base']; yb = np.array(b['pred_y'])
        for c, r in cs.items():
            per[c]['dlv'].append(r['pred_level'] - b['pred_level'])
            per[c]['dy'].append(float(np.abs(np.array(r['pred_y']) - yb).mean() * 1000))
            if 'mae_rec_mm' in r:
                per[c]['mae'].append(r['mae_rec_mm'])
    print(f'  {"cond":>9} {"n":>4} {"Δlevel mean":>11} {"|Δlevel|":>9} {"|Δy| vs base mm":>15} {"chunk MAE vs expert mm":>22}')
    for c in sorted(per, key=lambda c: (c != 'base', c)):
        d = per[c]
        mae = f'{np.mean(d["mae"]):.2f}' if d['mae'] else '-'
        print(f'  {c:>9} {len(d["dlv"]):>4} {np.mean(d["dlv"]):+11.2f} {np.mean(np.abs(d["dlv"])):9.2f} {np.mean(d["dy"]):15.2f} {mae:>22}')


if __name__ == '__main__':
    for p in sys.argv[1:]:
        summarize(p)
