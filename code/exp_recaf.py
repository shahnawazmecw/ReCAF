"""Step 3: ReCAF vs fusion baselines on TON_IoT (clean, injected source faults, and cost curve).

All fusion rules use the same per-source boosted-evidential detectors, so differences come from the
fusion rule only. Usage: python exp_recaf.py [seed]
"""
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from common import CLASSES, SOURCES, WORK, assemble
from evidential import BoostedEvidentialSource, opinion
from recaf import ReCAF, fused_opinion

K = len(CLASSES)
S = len(SOURCES)
# raw bytes per telemetry record (total CSV bytes / total rows, Processed_datasets)
BYTES_PER_ROW = {'network': 3372475448 / 22339021, 'windows': 62373344 / 64342,
                 'linux': 331635321 / 5855329, 'iot': 175106697 / 3606134}


def rows_per_window(X):
    f = X['network']; w = X['windows']; l = X['linux']; i = X['iot']
    return {'network': f['n_flows'].fillna(0).values,
            'windows': w[[c for c in w.columns if c.endswith(':n')]].fillna(0).sum(1).values,
            'linux': l[[c for c in l.columns if c.endswith(':n_rows')]].fillna(0).sum(1).values,
            'iot': i[[c for c in i.columns if c.endswith(':n_rows')]].fillna(0).sum(1).values}


def macro_f1(y, p):
    return f1_score(y, p, average='macro', labels=np.unique(y))


def ece(y, P, bins=15):
    conf = P.max(1); pred = P.argmax(1); acc = pred == y
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e


def ds_combine(Ps, rel, use):
    m = None
    for P, r, u in zip(Ps, rel, use):
        r = r * u  # absent source -> total ignorance
        ms, ts = r[:, None] * P, 1 - r
        if m is None:
            m, th = ms, ts
            continue
        new = m * ms + m * ts[:, None] + th[:, None] * ms
        newth = th * ts
        z = new.sum(1) + newth
        m, th = new / z[:, None], newth / z
    return m + th[:, None] / K


def baselines(Pp, use, rel_static, stack):
    """Fusion of projected probabilities Pp (S, N, K) with the classic rules."""
    w = use[:, :, None].astype(float)
    cnt = np.maximum(w.sum(0), 1)
    mean = (Pp * w).sum(0) / cnt
    logp = (np.log(np.clip(Pp, 1e-6, 1)) * w).sum(0)
    votes = np.zeros(mean.shape)
    for s in range(S):
        votes[np.arange(Pp.shape[1]), Pp[s].argmax(1)] += use[s]
    ds = ds_combine(list(Pp), [np.full(Pp.shape[1], r) for r in rel_static], list(use.astype(float)))
    out = {'late_mean': mean, 'late_product': np.exp(logp - logp.max(1, keepdims=True)), 'majority_vote': votes + 1e-3 * mean,
           'DS_discounted': ds, 'stacking_LR': stack.predict_proba(stack_feats(Pp, use))}
    return {k: v / v.sum(1, keepdims=True) for k, v in out.items()}


def stack_feats(Pp, use):
    Z = np.where(use[:, :, None], Pp, 1.0 / K)
    return np.hstack([np.hstack([Z[s], use[s][:, None]]) for s in range(S)])


def inject(Xs, seg, kind, rng, Xtr_normal):
    """Corrupt the rows `seg` (boolean) of a source's raw feature matrix."""
    X = Xs.copy()
    idx = np.where(seg)[0]
    if kind == 'stuck':          # frozen sensor: repeats the first corrupted reading
        X[idx] = X[idx[0]]
    elif kind == 'noise':        # noisy / miscalibrated sensor
        sd = np.nanstd(Xtr_normal, 0); sd[~np.isfinite(sd)] = 0
        X[idx] = X[idx] + rng.normal(0, 3, size=X[idx].shape) * sd
    elif kind == 'replay':       # tampered telemetry replaying normal behaviour (masks an attack)
        X[idx] = Xtr_normal[rng.integers(0, len(Xtr_normal), len(idx))]
    return X


def main(seed=0):
    t_all = time.time()
    lab, X, present = assemble()
    lab = lab.sort_index()
    y_all = lab['y'].map({c: i for i, c in enumerate(CLASSES)}).values
    sp = lab['split'].values
    Xm = {s: X[s].loc[lab.index].values for s in SOURCES}
    use_all = np.stack([present[s].loc[lab.index].values for s in SOURCES])
    rows = rows_per_window({s: X[s].loc[lab.index] for s in SOURCES})
    cost_all = np.stack([rows[s] * BYTES_PER_ROW[s] for s in SOURCES]) / 1024.0  # KiB per window

    # ---- per-source detectors (cached per seed)
    cache = os.path.join(WORK, f'models_seed{seed}.pkl')
    if os.path.exists(cache):
        models = pickle.load(open(cache, 'rb'))
    else:
        models = {}
        for s in SOURCES:
            tr = (sp == 'train') & present[s].loc[lab.index].values
            t0 = time.time()
            models[s] = BoostedEvidentialSource(K, seed=seed).fit(Xm[s][tr], y_all[tr])
            print(f'  trained {s} in {time.time() - t0:.0f}s', flush=True)
        pickle.dump(models, open(cache, 'wb'))

    def evidence_for(split, Xover=None):
        m = sp == split
        E = np.zeros((S, m.sum(), K))
        for i, s in enumerate(SOURCES):
            Xi = (Xover or {}).get(s, Xm[s])[m]
            u = use_all[i, m]
            if u.any():
                E[i, u] = models[s].evidence(Xi[u])
        return E, use_all[:, m]

    Ev, Uv = evidence_for('val')
    Et, Ut = evidence_for('test')  # clean test evidence (cost curve)
    yv, yt = y_all[sp == 'val'], y_all[sp == 'test']
    Pv = np.stack([opinion(Ev[s])[2] for s in range(S)])
    rel_static = np.array([accuracy_score(yv[Uv[s]], Pv[s][Uv[s]].argmax(1)) for s in range(S)])

    stack = LogisticRegression(max_iter=3000)
    rng = np.random.default_rng(seed)
    Zs, ys = [], []
    for _ in range(4):  # random source drop-out while fitting the stacker
        keep = Uv & (rng.random((S, 1)) > 0.3)
        Zs.append(stack_feats(Pv, keep)); ys.append(yv)
    stack.fit(np.vstack(Zs), np.concatenate(ys))

    health_ref = [Xm[s][(sp == 'train') & use_all[i]] for i, s in enumerate(SOURCES)]

    def scenarios(split, rng_seed):
        """Clean stream plus 12 injected-fault streams (4 sources x stuck/noise/replay, second half of the stream)."""
        m = sp == split
        E0, U0 = evidence_for(split)
        Xs = {s: Xm[s][m] for s in SOURCES}
        out = [('clean', E0, U0, Xs, None, None)]
        n = m.sum(); seg = np.zeros(n, bool); seg[n // 2:] = True
        rng = np.random.default_rng(rng_seed)
        for i, s in enumerate(SOURCES):
            tr_norm = (sp == 'train') & use_all[i] & (y_all == 0)
            for kind in ['stuck', 'noise', 'replay']:
                Xc = dict(Xs)
                Xc[s] = inject(Xs[s], seg & U0[i], kind, rng, Xm[s][tr_norm])
                Ec = E0.copy()
                Ec[i, U0[i]] = models[s].evidence(Xc[s][U0[i]])
                out.append((f'fault:{s}:{kind}', Ec, U0, Xc, i, seg & U0[i]))
        return out

    # ---- choose ReCAF settings on the VALIDATION fault scenarios only (the test split is never used for tuning)
    val_sc = scenarios('val', seed + 50)
    grid = [dict(kappa=k, h=h, novel_credit=nc, conf_u=cu) for k in (0.1, 0.2, 0.3, 0.4, 0.5) for h in (1.0, 2.0, 3.0, 5.0)
            for nc in (0.5, 0.8, 0.95) for cu in (0.3, 0.5)]
    tune = []
    for g in grid:
        r = ReCAF(K, novel_credit=g['novel_credit'], conf_u=g['conf_u']).calibrate(Ev, Uv).set_health_reference(health_ref)
        f1s = []
        for tag, E, U, Xs, fs, sg in val_sc:
            P = r.run(E, U, r.health([Xs[s] for s in SOURCES], U), online=True, kappa=g['kappa'], h=g['h'])[0]
            f1s.append(macro_f1(yv, P.argmax(1)))
        tune.append(dict(**g, val_clean=f1s[0], val_fault_mean=float(np.mean(f1s[1:])), val_all_mean=float(np.mean(f1s))))
    T = pd.DataFrame(tune).sort_values(['val_all_mean', 'val_clean'], ascending=False)
    T.to_csv(os.path.join(WORK, f'tuning_val_seed{seed}.csv'), index=False)
    best = T.iloc[0].to_dict()
    print('selected on validation:', {k: best[k] for k in ('kappa', 'h', 'novel_credit', 'conf_u')},
          '| val clean %.4f, val fault-mean %.4f' % (best['val_clean'], best['val_fault_mean']), flush=True)
    rec = ReCAF(K, novel_credit=best['novel_credit'], conf_u=best['conf_u']).calibrate(Ev, Uv).set_health_reference(health_ref)
    run_kw = dict(kappa=best['kappa'], h=best['h'])
    print('val agreement a0:', dict(zip(SOURCES, rec.a0.round(3))), '| static rel:', dict(zip(SOURCES, rel_static.round(3))))

    def evaluate(E, U, Xtest, y, tag, fault_src=None, seg=None):
        Pp = np.stack([opinion(E[s])[2] for s in range(S)])
        res = baselines(Pp, U, rel_static, stack)
        res['CBF_no_reliability'] = fused_opinion(E, np.ones(U.shape), U)[0]
        H = rec.health([Xtest[s] for s in SOURCES], U)
        res['ReCAF_health_only'] = rec.run(E, U, H, online=False)[0]
        P_on, U_on, R_on, flags = rec.run(E, U, H, online=True, **run_kw)
        res['ReCAF_online'] = P_on
        out = []
        for name, P in res.items():
            out.append(dict(scenario=tag, method=name, macro_f1=round(macro_f1(y, P.argmax(1)), 4),
                            acc=round(accuracy_score(y, P.argmax(1)), 4), ece=round(ece(y, P), 4)))
        info = {}
        if fault_src is not None:
            f = flags[fault_src]
            info = dict(flag_recall=round(float(f[seg].mean()), 3),
                        flag_false_alarm=round(float(f[~seg & U[fault_src]].mean()), 3),
                        mean_r_faulty_in_segment=round(float(R_on[fault_src, seg].mean()), 3),
                        mean_r_faulty_outside=round(float(R_on[fault_src, ~seg & U[fault_src]].mean()), 3))
        return out, info, (P_on, R_on)

    # ---- single evaluation on the TEST split: clean + 12 injected-fault scenarios
    results, fault_info = [], []
    for tag, E, U, Xs, fs, sg in scenarios('test', seed + 100):
        r, info, (P_on, R_on) = evaluate(E, U, Xs, yt, tag, fault_src=fs, seg=sg)
        results += r
        if tag == 'clean':
            R_clean = R_on
        else:
            fault_info.append(dict(source=SOURCES[fs], fault=tag.split(':')[2], **info))
            print(f'  {tag:22s} ReCAF_online F1={r[-1]["macro_f1"]:.4f}  best-baseline F1={max(x["macro_f1"] for x in r[:-3]):.4f}  {info}', flush=True)

    # ---- cost-aware sequential acquisition on the clean stream
    Ct = cost_all[:, sp == 'test']
    curve = []
    for tau in [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.01]:
        P, spent, nq = ReCAF.sequential(Et, Ut, R_clean, Ct, tau)
        curve.append(dict(tau=tau, macro_f1=round(macro_f1(yt, P.argmax(1)), 4), mean_KiB=round(float(spent.mean()), 2),
                          mean_sources=round(float(nq.mean()), 2)))
    full_cost = float((Ct * Ut).sum(0).mean())

    R = pd.DataFrame(results)
    R.to_csv(os.path.join(WORK, f'results_recaf_seed{seed}.csv'), index=False)
    pd.DataFrame(fault_info).to_csv(os.path.join(WORK, f'results_fault_flags_seed{seed}.csv'), index=False)
    json.dump(dict(curve=curve, full_cost_KiB=full_cost, rel_static=rel_static.tolist(), a0=rec.a0.tolist()),
              open(os.path.join(WORK, f'results_cost_seed{seed}.json'), 'w'), indent=1)
    pd.set_option('display.width', 220)
    R['group'] = R['scenario'].str.replace(r':(stuck|noise|replay)$', '', regex=True)
    print('\nclean test:'); print(R[R.scenario == 'clean'][['method', 'macro_f1', 'acc', 'ece']].to_string(index=False))
    print('\nmean macro-F1 over the 12 fault scenarios:')
    print(R[R.scenario != 'clean'].groupby('method')['macro_f1'].agg(['mean', 'min']).round(4).sort_values('mean', ascending=False).to_string())
    print(f'\ncost curve (all sources = {full_cost:.1f} KiB/window):')
    print(pd.DataFrame(curve).to_string(index=False))
    print(f'total {time.time() - t_all:.0f}s')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
