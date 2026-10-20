"""ReCAF v3/v4: gated log-linear (product) pooling and calibrated health checks, compared with v2 on the same scenarios as exp_main.

Reuses the per-source evidential models saved by exp_main (no retraining) and regenerates the identical
fault scenarios (same rng seeds). Variants are tuned on the validation scenarios only; the variant used as
the headline method is the one with the best validation mean. Comparison-paper rows are taken from the
exp_main results file, so all methods are scored on the same test windows.

Usage: python exp_v3.py <seed> [temporal_k]
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from common import SOURCES, WORK
from exp_main import Data, K, S, mf1
from recaf import ReCAF, learn_class_weights


def main(seed=0, temporal_k=5):
    t_start = time.time()
    D = Data(temporal_k)
    sp, y = D.sp, D.y
    tr, va, te = sp == 'train', sp == 'val', sp == 'test'
    Xc = D.flat(D.frames)
    src_models = pickle.load(open(os.path.join(WORK, f'main_srcmodels_seed{seed}_t{temporal_k}.pkl'), 'rb'))

    def evidence(X, mask):
        E = np.zeros((S, mask.sum(), K))
        for i, s in enumerate(SOURCES):
            u = D.present[i, mask]
            if u.any():
                E[i, u] = src_models[s].evidence(X[s][mask][u])
        return E, D.present[:, mask]

    Ev, Uv = evidence(Xc, va)
    yv, yt = y[va], y[te]
    W = learn_class_weights(Ev, Uv, yv, seed=seed)
    href_tr = [Xc[s][tr & D.present[i]] for i, s in enumerate(SOURCES)]

    def scen(split, rs, mask):
        out = []
        for tag, fr, fs, fm in D.scenarios(split, rs):
            X = Xc if tag == 'clean' else D.flat(fr, Xc, fs)
            E, U = evidence(X, mask)
            out.append((tag, E, U, [X[s][mask] for s in SOURCES], fs, fm))
        return out

    val_sc = scen('val', seed + 50, va)
    print(f'  validation scenarios ready: {time.time() - t_start:.0f}s', flush=True)
    variants = {  # name: (fuse, use W, frozen-check percentile (None = fixed 0.5), class-conditional baseline)
        'ReCAF_v2': ('evidence', True, None, False),
        'ReCAF_v2_fq': ('evidence', True, 99.5, False),
        'ReCAF_v3_fq': ('product', False, 99.5, False),
        'ReCAF_v3_fq_cc': ('product', False, 99.5, True),
    }
    # h = 1 excluded: on development seed 1 it let a stuck source capture the consensus (healthy sources gated)
    grid = [dict(kappa=k, h=h, novel_credit=nc, conf_u=cu, health_min=hm)
            for k in (0.1, 0.2, 0.3, 0.4) for h in (2.0, 4.0, 8.0) for nc in (0.5, 0.8) for cu in (0.3, 0.5)
            for hm in (0.3, 0.6)]
    chosen, tune = {}, []
    # input health does not depend on the tuned settings: compute it once per scenario and reference
    hchk = {fq: ReCAF(K).set_health_reference(href_tr, frozen_q=fq) for fq in {v[2] for v in variants.values()}}
    print('  frozen-check onset per source:', {fq: dict(zip(SOURCES, np.round(c.frozen0, 3))) for fq, c in hchk.items()},
          flush=True)
    Hv = {hr: [c.health(Xs, U) for _, _, U, Xs, _, _ in val_sc] for hr, c in hchk.items()}
    val_sc = [(tag, E, U, None, fs, fm) for tag, E, U, Xs, fs, fm in val_sc]  # raw inputs no longer needed
    for name, (fuse, use_w, hr, cc) in variants.items():
        if name in chosen:
            continue
        best = None
        for g in grid:
            r = ReCAF(K, novel_credit=g['novel_credit'], conf_u=g['conf_u']).calibrate(Ev, Uv, class_cond=cc)
            f = [mf1(yv, r.run_gated(E, U, Hv[hr][j], W if use_w else None, kappa=g['kappa'], h=g['h'],
                                     health_min=g['health_min'], fuse=fuse)[0].argmax(1))
                 for j, (tag, E, U, Xs, _, _) in enumerate(val_sc)]
            # robust score: mean of the average and the worst validation scenario (a setting that fails
            # badly on one fault type must not win on average)
            row = dict(variant=name, **g, val_clean=f[0], val_mean=float(np.mean(f)), val_worst=float(np.min(f)),
                       val_score=float((np.mean(f) + np.min(f)) / 2))
            tune.append(row)
            if best is None or (row['val_score'], row['val_mean']) > (best['val_score'], best['val_mean']):
                best = row
        chosen[name] = best
        print(f'  {name}: val clean {best["val_clean"]:.4f}, val mean {best["val_mean"]:.4f}, '
              f'val worst {best["val_worst"]:.4f}, score {best["val_score"]:.4f}  '
              f'{ {k: best[k] for k in ("kappa", "h", "novel_credit", "conf_u", "health_min")} }', flush=True)
    pd.DataFrame(tune).to_csv(os.path.join(WORK, f'v5_tuning_seed{seed}_t{temporal_k}.csv'), index=False)
    head = max(chosen, key=lambda n: (chosen[n]['val_score'], chosen[n]['val_mean']))
    print(f'  headline variant (validation robust score): {head}', flush=True)
    del val_sc

    rows, flags_out = [], []
    for tag, E, U, Xs, fs, fm in scen('test', seed + 100, te):
        for name, (fuse, use_w, hr, cc) in variants.items():
            g = chosen[name]
            r = ReCAF(K, novel_credit=g['novel_credit'], conf_u=g['conf_u']).calibrate(Ev, Uv, class_cond=cc)
            r.set_health_reference(href_tr, frozen_q=hr)
            gk = dict(kappa=g['kappa'], h=g['h'], health_min=g['health_min'], fuse=fuse)
            H = r.health(Xs, U)
            P, _, G, fl = r.run_gated(E, U, H, W if use_w else None, **gk)
            p = P.argmax(1)
            rows.append(dict(seed=seed, scenario=tag, method=name, macro_f1=mf1(yt, p), acc=accuracy_score(yt, p),
                             weighted_f1=f1_score(yt, p, average='weighted')))
            if name == 'ReCAF_v3_fq':  # ablation: same gate settings, gate switched off
                p0 = r.run_gated(E, U, H, None, kappa=1e9, h=1e9, health_min=-1, fuse=fuse)[0].argmax(1)
                rows.append(dict(seed=seed, scenario=tag, method='ReCAF_v3_noGate', macro_f1=mf1(yt, p0),
                                 acc=accuracy_score(yt, p0), weighted_f1=f1_score(yt, p0, average='weighted')))
            for f_i in range(S):
                fault = fm if f_i in fs else np.zeros_like(fm)
                flags_out.append(dict(scenario=tag, variant=name, source=SOURCES[f_i], faulty=f_i in fs,
                                      flag_recall=float(fl[f_i][fault].mean()) if fault.any() else np.nan,
                                      flag_false_alarm=float(fl[f_i][~fault & U[f_i]].mean())))
        r_ = {r['method']: r['macro_f1'] for r in rows if r['scenario'] == tag}
        print(f'  {tag:30s} ' + ' | '.join(f'{k} {v:.4f}' for k, v in r_.items()), flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(WORK, f'results_v5_seed{seed}_t{temporal_k}.csv'), index=False)
    pd.DataFrame(flags_out).to_csv(os.path.join(WORK, f'results_v5_flags_seed{seed}_t{temporal_k}.csv'), index=False)
    pd.DataFrame([{**v, "variant": k} for k, v in chosen.items()]).assign(headline=lambda d: d.variant == head) \
        .to_csv(os.path.join(WORK, f'v5_chosen_seed{seed}_t{temporal_k}.csv'), index=False)
    M = pd.read_csv(os.path.join(WORK, f'results_main_seed{seed}_t{temporal_k}.csv'))
    M = M[~M['method'].str.startswith('ReCAF')]
    A = pd.concat([M, R])
    A['group'] = A['scenario'].str.split(':').str[0]
    piv = A.pivot_table(index='method', columns='group', values='macro_f1', aggfunc='mean')
    piv['worst'] = A.groupby('method')['macro_f1'].min()
    print(piv.sort_values('fault1', ascending=False).round(4).to_string())
    print(f'total {time.time() - t_start:.0f}s')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 5)
