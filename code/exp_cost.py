"""Cost-aware sequential acquisition and latency for the headline ReCAF variant (clean test stream).

Uses the per-source models saved by exp_main and the settings chosen on validation by exp_v3 (v5 files).
Sources are queried in increasing mean-cost order (raw telemetry bytes per window) and querying stops once the
fused uncertainty u(t) < tau; tau = 0 queries every present source. Also measures per-window latency of
the evidential detectors and of the ReCAF fusion layer.

Usage: python exp_cost.py <seed> [temporal_k]
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

from common import SOURCES, WORK
from exp_main import Data, K, S, mf1
from exp_recaf import BYTES_PER_ROW, rows_per_window
from recaf import ReCAF, learn_class_weights

TAUS = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]


def main(seed=0, temporal_k=5):
    D = Data(temporal_k)
    tr, va, te = D.sp == 'train', D.sp == 'val', D.sp == 'test'
    Xc = D.flat(D.frames)
    rows = rows_per_window({s: D.frames[s].reindex(D.idx) for s in SOURCES})
    cost = np.stack([rows[s] * BYTES_PER_ROW[s] for s in SOURCES]) / 1024.0  # KiB of raw records per window
    del D.frames
    src = pickle.load(open(os.path.join(WORK, f'main_srcmodels_seed{seed}_t{temporal_k}.pkl'), 'rb'))
    ch = pd.read_csv(os.path.join(WORK, f'v5_chosen_seed{seed}_t{temporal_k}.csv')).set_index('variant')
    head = ch.index[ch['headline']][0]
    g = ch.loc[head]
    assert head.startswith('ReCAF_v2'), head  # evidence-sum fusion with class weights

    def evidence(mask, timed=False):
        E = np.zeros((S, mask.sum(), K)); t_src = {}
        for i, s in enumerate(SOURCES):
            u = D.present[i, mask]
            t0 = time.perf_counter()
            if u.any():
                E[i, u] = src[s].evidence(Xc[s][mask][u])
            t_src[s] = (time.perf_counter() - t0) / max(u.sum(), 1) * 1e3
        return E, D.present[:, mask], t_src

    Ev, Uv, _ = evidence(va)
    Et, Ut, t_src = evidence(te, timed=True)
    W = learn_class_weights(Ev, Uv, D.y[va], seed=seed)
    r = ReCAF(K, novel_credit=g['novel_credit'], conf_u=g['conf_u']).calibrate(Ev, Uv)
    r.set_health_reference([Xc[s][tr & D.present[i]] for i, s in enumerate(SOURCES)],
                           frozen_q=99.5 if head.endswith('_fq') else None)
    t0 = time.perf_counter()
    H = r.health([Xc[s][te] for s in SOURCES], Ut)
    P, _, G, _ = r.run_gated(Et, Ut, H, W, kappa=g['kappa'], h=g['h'], health_min=g['health_min'])
    t_fuse = (time.perf_counter() - t0) / te.sum() * 1e3
    y = D.y[te]
    Ct = cost[:, te] * Ut
    full = Ct.sum(0).mean()
    rows_out = []
    for tau in TAUS:
        Ps, spent, nq = ReCAF.sequential(Et * W[:, None, :], Ut, G, Ct, tau)
        rows_out.append(dict(seed=seed, tau=tau, macro_f1=mf1(y, Ps.argmax(1)), acc=float((Ps.argmax(1) == y).mean()),
                             kib_per_window=float(spent.mean()), cost_share=float(spent.mean() / full),
                             sources_queried=float(nq.mean())))
    R = pd.DataFrame(rows_out)
    R.to_csv(os.path.join(WORK, f'cost_seed{seed}_t{temporal_k}.csv'), index=False)
    lat = dict(seed=seed, fusion_ms=t_fuse, gated_f1=mf1(y, P.argmax(1)), mean_cost_kib=full,
               **{f'detector_ms_{s}': v for s, v in t_src.items()},
               **{f'cost_kib_{s}': float(Ct[i][Ut[i]].mean()) for i, s in enumerate(SOURCES)})
    pd.DataFrame([lat]).to_csv(os.path.join(WORK, f'latency_seed{seed}_t{temporal_k}.csv'), index=False)
    print(R.round(4).to_string(index=False))
    print(lat)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 5)
