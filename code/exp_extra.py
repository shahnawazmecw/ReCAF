"""Extended robustness test on fault types that were NOT used for tuning (test split only).

Scenarios (corruption of the second half of the test stream, as in exp_main):
  intermittent:<src>  replay in alternating 10-min blocks (on/off),
  drift:<src>         Gaussian noise whose std grows linearly from 0 to 3 x training std,
  dropout:<src>       the source stops reporting (windows marked absent),
  fault3:<src>        replay on the three OTHER sources (the attacker controls a majority).
ReCAF keeps the settings chosen on the validation scenarios by exp_v3 (v5 files); nothing is re-tuned.
All other methods use the models trained by exp_main.

Usage: python exp_extra.py <seed> [temporal_k]
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from common import SOURCES, WORK
from evidential import opinion
from exp_main import Data, K, S, build_kanlstm, build_tcn, mf1  # noqa: F401  (builders needed for unpickling)
from exp_recaf import baselines, stack_feats
from recaf import ReCAF, learn_class_weights


def main(seed=0, temporal_k=5):
    t0 = time.time()
    D = Data(temporal_k)
    sp, y = D.sp, D.y
    tr, va, te = sp == 'train', sp == 'val', sp == 'test'
    Xc = D.flat(D.frames)
    src, paper = pickle.load(open(os.path.join(WORK, f'main_models_seed{seed}_t{temporal_k}.pkl'), 'rb'))
    ch = pd.read_csv(os.path.join(WORK, f'v5_chosen_seed{seed}_t{temporal_k}.csv')).set_index('variant')
    head = ch.index[ch['headline']][0]; g = ch.loc[head]

    def evidence(X, mask, present):
        E = np.zeros((S, mask.sum(), K))
        for i, s in enumerate(SOURCES):
            u = present[i, mask]
            if u.any():
                E[i, u] = src[s].evidence(X[s][mask][u])
        return E, present[:, mask]

    Ev, Uv = evidence(Xc, va, D.present)
    yv, yt = y[va], y[te]
    Pv = np.stack([opinion(Ev[s])[2] for s in range(S)])
    rel = np.array([accuracy_score(yv[Uv[s]], Pv[s][Uv[s]].argmax(1)) for s in range(S)])
    stack = LogisticRegression(max_iter=3000); rng = np.random.default_rng(seed); Zs, ys = [], []
    for _ in range(4):
        Zs.append(stack_feats(Pv, Uv & (rng.random((S, 1)) > 0.3))); ys.append(yv)
    stack.fit(np.vstack(Zs), np.concatenate(ys))
    W = learn_class_weights(Ev, Uv, yv, seed=seed)
    rec = ReCAF(K, novel_credit=g['novel_credit'], conf_u=g['conf_u']).calibrate(Ev, Uv)
    rec.set_health_reference([Xc[s][tr & D.present[i]] for i, s in enumerate(SOURCES)],
                             frozen_q=99.5 if head.endswith('_fq') else None)

    # ---------------- scenario construction on the raw per-minute tables
    mins = D.idx[te]
    seg = np.zeros(te.sum(), bool); seg[te.sum() // 2:] = True
    normal_rows = {s: D.frames[s].reindex(D.idx[tr & D.present[i] & (y == 0)]).values for i, s in enumerate(SOURCES)}
    sd = {s: np.nan_to_num(np.nanstd(normal_rows[s], 0)) for s in SOURCES}
    rng = np.random.default_rng(seed + 300)

    def hit_rows(s, pattern):
        i = SOURCES.index(s)
        m = seg & D.present[i, te]
        if pattern == 'intermittent':
            m &= ((mins - mins[seg][0]) // 10) % 2 == 0
        return mins[m], m

    def replay(frames, s, pattern='all'):
        hit, m = hit_rows(s, pattern)
        F = frames[s].copy(); rows = F.index.isin(hit)
        F.loc[rows] = normal_rows[s][rng.integers(0, len(normal_rows[s]), rows.sum())]
        out = dict(frames); out[s] = F
        return out, m

    def scenarios():
        for s in SOURCES:
            fr, m = replay(D.frames, s, 'intermittent')
            yield f'intermittent:{s}', fr, [SOURCES.index(s)], m, D.present
        for s in SOURCES:
            hit, m = hit_rows(s, 'all')
            F = D.frames[s].astype(np.float64); rows = F.index.isin(hit)
            ramp = np.linspace(0, 1, rows.sum())[:, None]
            F.loc[rows] = F.loc[rows].values + rng.normal(0, 3, (rows.sum(), F.shape[1])) * sd[s] * ramp
            out = dict(D.frames); out[s] = F
            yield f'drift:{s}', out, [SOURCES.index(s)], m, D.present
        for s in SOURCES:
            i = SOURCES.index(s)
            hit, m = hit_rows(s, 'all')
            out = dict(D.frames); out[s] = D.frames[s].drop(index=hit, errors='ignore')
            P = D.present.copy(); P[i, np.where(te)[0][m]] = False
            yield f'dropout:{s}', out, [], np.zeros_like(m), P
        for s in SOURCES:
            fr, mm, fs = D.frames, np.zeros(te.sum(), bool), []
            for o in SOURCES:
                if o != s:
                    fr, m = replay(fr, o); mm |= m; fs.append(SOURCES.index(o))
            yield f'fault3:not-{s}', fr, fs, mm, D.present

    rows, flags = [], []
    for tag, fr, fs, fm, P in scenarios():
        X = D.flat(fr, Xc, sorted({SOURCES.index(s) for s in SOURCES if fr[s] is not D.frames[s]}))
        E, U = evidence(X, te, P)
        Pp = np.stack([opinion(E[s])[2] for s in range(S)])
        preds = {k: v.argmax(1) for k, v in baselines(Pp, U, rel, stack).items()}
        preds['CBF_evidence_sum'] = (E * U[:, :, None]).sum(0).argmax(1)
        H = rec.health([X[s][te] for s in SOURCES], U)
        P2, _, G, fl = rec.run_gated(E, U, H, W, kappa=g['kappa'], h=g['h'], health_min=g['health_min'])
        preds['ReCAF'] = P2.argmax(1)
        for f_i in fs:
            flags.append(dict(seed=seed, scenario=tag, source=SOURCES[f_i], flag_recall=float(fl[f_i][fm & U[f_i]].mean())))
        for (name, variant), mdl in paper.items():
            if name.startswith(('B2', 'B5')):
                inp = D.seq(fr, ['network'] if variant == 'net' else SOURCES)[te]
            else:
                inp = X['network'][te] if variant == 'net' else np.hstack([X[s][te] for s in SOURCES] + [P.T[te].astype(np.float32)])
            preds[f'{name}/{variant}'] = mdl.predict(inp)
        for name, p in preds.items():
            rows.append(dict(seed=seed, scenario=tag, method=name, macro_f1=mf1(yt, p), acc=accuracy_score(yt, p),
                             weighted_f1=f1_score(yt, p, average='weighted')))
        r_ = {r['method']: r['macro_f1'] for r in rows if r['scenario'] == tag}
        bp = max((v, k) for k, v in r_.items() if k.startswith('B'))
        print(f'  {tag:24s} ReCAF {r_["ReCAF"]:.4f} | best paper {bp[1]} {bp[0]:.4f} | product {r_["late_product"]:.4f}', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(WORK, f'results_extra_seed{seed}_t{temporal_k}.csv'), index=False)
    pd.DataFrame(flags).to_csv(os.path.join(WORK, f'results_extra_flags_seed{seed}_t{temporal_k}.csv'), index=False)
    print(f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 5)
