"""16-agent summary table and paired tests for the v4 scale experiment."""

import glob
import json
import os
import sys

import numpy as np


def load(path):
    with open(path) as handle:
        return {json.loads(line)['episode']: json.loads(line) for line in handle if line.strip()}


def summarize(rows):
    vals = list(rows.values())
    ov = [float(np.mean(r['overlap_ratio_history'])) for r in vals]
    tr = [float(r['travel_dist']) for r in vals]
    d90 = [r['dist_to_0_90'] for r in vals if isinstance(r['dist_to_0_90'], (int, float))]
    ex = [float(r.get('explored_rate', 0.0)) for r in vals]
    su = [1.0 if r['success_rate'] else 0.0 for r in vals]
    steps = [len(r['overlap_ratio_history']) for r in vals]
    return dict(n=len(vals), ov=float(np.mean(ov)), tr=float(np.mean(tr)),
                d90=float(np.mean(d90)) if d90 else float('nan'), n90=len(d90),
                ex=float(np.mean(ex)), su=float(np.mean(su)), steps=float(np.mean(steps)))


def paired(a, b):
    eps = sorted(set(a) & set(b))
    da = np.array([np.mean(a[e]['overlap_ratio_history']) for e in eps])
    db = np.array([np.mean(b[e]['overlap_ratio_history']) for e in eps])
    ta = np.array([a[e]['travel_dist'] for e in eps], dtype=float)
    tb = np.array([b[e]['travel_dist'] for e in eps], dtype=float)
    m90 = [e for e in eps if isinstance(a[e]['dist_to_0_90'], (int, float))
           and isinstance(b[e]['dist_to_0_90'], (int, float))]
    da90 = np.array([a[e]['dist_to_0_90'] for e in m90], dtype=float)
    db90 = np.array([b[e]['dist_to_0_90'] for e in m90], dtype=float)
    out = {}
    for key, x, y in (('overlap', db - da, None), ('travel', tb - ta, None), ('dist90', db90 - da90, None)):
        delta = x if y is None else y
        n = len(delta)
        if n < 2:
            out[key] = (float('nan'), float('nan'), n, 0)
            continue
        se = float(np.std(delta, ddof=1) / np.sqrt(n))
        try:
            from scipy import stats
            _, p = stats.ttest_rel(delta, np.zeros(n))
        except Exception:
            p = float('nan')
        out[key] = (float(np.mean(delta)), float(p), n, int((delta < 0).sum()))
    return out


def main(root):
    tags = ['n16_off90', 'n16_full90', 'n16_off127', 'n16_full127']
    print('%-14s %7s %8s %8s %6s %7s %7s' % ('config', 'overlap', 'travel', 'd90', 'succ', 'expl', 'steps'))
    data = {}
    for t in tags:
        path = os.path.join(root, t + '.jsonl')
        if not os.path.exists(path):
            print('%-14s MISSING' % t)
            continue
        data[t] = load(path)
        s = summarize(data[t])
        print('%-14s %6.2f%% %8.2f %8.2f %5.0f%% %7.4f %7.1f' % (
            t, 100 * s['ov'], s['tr'], s['d90'], 100 * s['su'], s['ex'], s['steps']))

    for base, treat in (('n16_off90', 'n16_full90'), ('n16_off127', 'n16_full127')):
        if base in data and treat in data:
            print('\n== paired %s -> %s ==' % (base, treat))
            res = paired(data[base], data[treat])
            for k, (m, p, n, better) in res.items():
                print('  %-8s delta=%+.4f  p=%.4g  improved %d/%d' % (k, m, p, better, n))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results/overlap_coord/n16')
