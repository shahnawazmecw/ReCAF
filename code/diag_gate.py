"""Why does the trust gate switch off healthy sources on clean data? (clean streams only, light on memory)

For each source: share of windows gated off, split into health-gate vs CUSUM-alarm causes, and the mean
agreement with the confident leave-one-out consensus per consensus class (validation vs test).
Also compares the overall baseline a0 with the class-conditional baseline a0c (calibrate(class_cond=True)).

Usage: python diag_gate.py <seed> [temporal_k]
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from common import CLASSES, SOURCES, WORK
from exp_main import Data, K, S, mf1
from recaf import ReCAF


def main(seed=0, temporal_k=5):
    D = Data(temporal_k)
    tr, va, te = D.sp == 'train', D.sp == 'val', D.sp == 'test'
    Xc = D.flat(D.frames)
    del D.frames
    src = pickle.load(open(os.path.join(WORK, f'main_srcmodels_seed{seed}_t{temporal_k}.pkl'), 'rb'))

    def evidence(mask):
        E = np.zeros((S, mask.sum(), K))
        for i, s in enumerate(SOURCES):
            u = D.present[i, mask]
            if u.any():
                E[i, u] = src[s].evidence(Xc[s][mask][u])
        return E, D.present[:, mask]

    Ev, Uv = evidence(va)
    Et, Ut = evidence(te)
    href = [Xc[s][tr & D.present[i]] for i, s in enumerate(SOURCES)]
    g = json.load(open(os.path.join(WORK, f'results_main_meta_seed{seed}_t{temporal_k}.json')))['settings']
    gk = dict(kappa=g['kappa'], h=g['h'], health_min=g['health_min'])
    out = []
    for cc in (False, True):
        r = ReCAF(K, novel_credit=g['novel_credit'], conf_u=g['conf_u']).calibrate(Ev, Uv, class_cond=cc)
        r.set_health_reference(href)
        if cc:
            print('a0c (rows: source, cols: consensus class)')
            print(pd.DataFrame(r.a0c, index=SOURCES, columns=CLASSES).round(2).to_string())
        print('a0', dict(zip(SOURCES, r.a0.round(3))))
        for split, E, U, m, y in (('val', Ev, Uv, va, D.y[va]), ('test', Et, Ut, te, D.y[te])):
            H = r.health([Xc[s][m] for s in SOURCES], U)
            tr_ = []
            for fuse in ('evidence', 'product'):
                P, _, G, fl = r.run_gated(E, U, H, None, fuse=fuse, trace=tr_ if fuse == 'product' else None, **gk)
                out.append(dict(class_cond=cc, split=split, fuse=fuse, macro_f1=mf1(y, P.argmax(1)),
                                **{f'off_{s}': float(fl[i][U[i]].mean()) for i, s in enumerate(SOURCES)},
                                **{f'healthoff_{s}': float((H[i] < g['health_min'])[U[i]].mean())
                                   for i, s in enumerate(SOURCES)}))
            T = pd.DataFrame(tr_, columns=['t', 's', 'c', 'g', 'C', 'H'])
            T['source'] = T['s'].map(dict(enumerate(SOURCES)))
            T['cons'] = T['c'].map(dict(enumerate(CLASSES)))
            print(f'\n[{split}, class_cond={cc}] mean agreement by consensus class (n in brackets)')
            a = T.pivot_table(index='source', columns='cons', values='g', aggfunc='mean').round(2)
            n = T.pivot_table(index='source', columns='cons', values='g', aggfunc='size')
            print((a.astype(str) + ' (' + n.fillna(0).astype(int).astype(str) + ')').to_string())
    O = pd.DataFrame(out)
    print('\n' + O.round(3).to_string())
    O.to_csv(os.path.join(WORK, f'diag_gate_seed{seed}_t{temporal_k}.csv'), index=False)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 5)
