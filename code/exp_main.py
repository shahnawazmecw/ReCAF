"""Main experiment: ReCAF v2 vs classic fusion rules vs re-implemented comparison papers (B1-B6).

All methods see identical data in every scenario. Faults are injected into the raw per-minute source
tables; all inputs (flat features incl. temporal context, sequences) are rebuilt from the corrupted
tables, so every model faces the same corruption.

Scenarios (validation and test): clean; 12 single-source faults (4 sources x stuck/noise/replay);
6 coordinated two-source replay attacks. Corruption covers the second half of the stream.
ReCAF hyper-parameters and class weights are chosen on the validation scenarios only.

Usage: python exp_main.py <seed> [temporal_k]
"""
import itertools
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from common import CLASSES, SOURCES, WORK, assemble, load_sources, temporal
from evidential import BoostedEvidentialSource, opinion
from exp_recaf import BYTES_PER_ROW, baselines, inject, stack_feats
from paper_baselines import (GaoLocalGlobal, JamshidiSelfAdaptive, KANLSTMNet, RidoyHybrid, SeqModel, TCNNet,
                             YangAutoML, quantise)
from recaf import ReCAF, learn_class_weights

K, S, L_SEQ = len(CLASSES), len(SOURCES), 8


def save_pickle(obj, path):
    """Atomic save: a crash during pickling cannot leave a truncated cache behind."""
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def build_kanlstm(d, k):  # module-level so trained models can be pickled
    return KANLSTMNet(d, k)


def build_tcn(d, k):
    return TCNNet(d, k)


def mf1(y, p):
    return f1_score(y, p, average='macro', labels=np.unique(y))


class Data:
    def __init__(self, temporal_k):
        self.tk = temporal_k
        lab, _, present = assemble()
        self.lab = lab.sort_index()
        self.idx = self.lab.index.values
        self.y = self.lab['y'].map({c: i for i, c in enumerate(CLASSES)}).values
        self.sp = self.lab['split'].values
        self.frames = load_sources()
        self.present = np.stack([self.frames[s].reindex(self.idx).notna().any(axis=1).values for s in SOURCES])

    def flat(self, frames, base=None, only=None):
        """Flat per-window features. With `base` (clean features) and `only` (indices of corrupted sources)
        just the corrupted sources are rebuilt; the others share the clean arrays (saves memory)."""
        out = dict(base) if base is not None else {}
        for s in (SOURCES if only is None else [SOURCES[i] for i in only]):
            F = temporal(frames[s], self.tk) if self.tk else frames[s]
            out[s] = F.reindex(self.idx).values.astype(np.float32)
        return out

    def seq(self, frames, sources):
        parts = []
        for s in sources:
            F = frames[s]
            full = F.reindex(np.arange(F.index.min(), F.index.max() + 1))
            parts.append(np.stack([full.reindex(self.idx - j).values for j in range(L_SEQ - 1, -1, -1)], axis=1))
        return np.concatenate(parts, axis=2).astype(np.float32)

    def scenarios(self, split, rng_seed):
        """Yield (tag, frames, faulty_source_indices, fault mask over the split's windows)."""
        m = self.sp == split
        mins = self.idx[m]
        seg = np.zeros(m.sum(), bool); seg[m.sum() // 2:] = True
        rng = np.random.default_rng(rng_seed)
        yield 'clean', self.frames, [], np.zeros(m.sum(), bool)
        normal_rows = {}
        for i, s in enumerate(SOURCES):
            tr_norm = self.idx[(self.sp == 'train') & self.present[i] & (self.y == 0)]
            normal_rows[s] = self.frames[s].reindex(tr_norm).values
        def corrupt(frames, s, kind):
            i = SOURCES.index(s)
            hit = mins[seg & self.present[i, m]]
            F = frames[s].copy()
            rows = F.index.isin(hit)
            F.loc[rows] = inject(F.loc[rows].values, np.ones(rows.sum(), bool), kind, rng, normal_rows[s])
            out = dict(frames); out[s] = F
            return out, seg & self.present[i, m]
        for s in SOURCES:
            for kind in ['stuck', 'noise', 'replay']:
                fr, fm = corrupt(self.frames, s, kind)
                yield f'fault1:{s}:{kind}', fr, [SOURCES.index(s)], fm
        for a, b in itertools.combinations(SOURCES, 2):
            fr, fa = corrupt(self.frames, a, 'replay')
            fr, fb = corrupt(fr, b, 'replay')
            yield f'fault2:{a}+{b}:replay', fr, [SOURCES.index(a), SOURCES.index(b)], fa | fb


def main(seed=0, temporal_k=5):
    t_start = time.time()
    D = Data(temporal_k)
    sp, y = D.sp, D.y
    tr, va, te = sp == 'train', sp == 'val', sp == 'test'
    smoke = bool(os.environ.get('SMOKE'))  # quick end-to-end check: 10% of training windows, tiny grid
    if smoke:
        tr = tr & (np.random.default_rng(0).random(len(tr)) < 0.1)
    Xc = D.flat(D.frames)

    # ------------------------------------------------ ReCAF per-source evidential detectors
    cache = os.path.join(WORK, f'main_models_seed{seed}_t{temporal_k}{"_smoke" if smoke else ""}.pkl')
    src_cache = os.path.join(WORK, f'main_srcmodels_seed{seed}_t{temporal_k}{"_smoke" if smoke else ""}.pkl')
    if os.path.exists(cache):
        src_models, paper = pickle.load(open(cache, 'rb'))
    else:
        if os.path.exists(src_cache):
            src_models = pickle.load(open(src_cache, 'rb'))
        else:
            src_part = src_cache.replace('.pkl', '_partial.pkl')  # checkpoint after every source
            src_models = pickle.load(open(src_part, 'rb')) if os.path.exists(src_part) else {}
            for i, s in enumerate(SOURCES):
                if s in src_models:
                    continue
                t0 = time.time()
                m = tr & D.present[i]
                src_models[s] = BoostedEvidentialSource(K, seed=seed).fit(Xc[s][m], y[m])
                save_pickle(src_models, src_part)
                print(f'  source model {s}: {time.time() - t0:.0f}s', flush=True)
            save_pickle(src_models, src_cache)
            os.remove(src_part)
        # ------------------------------------------------ comparison papers, two input variants each
        def flat_in(X, variant):
            if variant == 'net':
                return X['network']
            return np.hstack([X[s] for s in SOURCES] + [D.present.T.astype(np.float32)])
        part_cache = cache.replace('.pkl', '_papers_partial.pkl')  # checkpoint after every model
        paper = pickle.load(open(part_cache, 'rb')) if os.path.exists(part_cache) else {}
        if paper:
            print(f'  resumed {len(paper)} comparison models from checkpoint', flush=True)
        seq_c = {'net': D.seq(D.frames, ['network']), 'all': D.seq(D.frames, SOURCES)}
        for variant in ('net', 'all'):
            Xf = flat_in(Xc, variant)
            for name, cls in [('B1_Gao2026', GaoLocalGlobal), ('B3_Ridoy2026', RidoyHybrid), ('B4_Yang2025', YangAutoML),
                              ('B6_Jamshidi2025', JamshidiSelfAdaptive)]:
                if (name, variant) in paper:
                    continue
                t0 = time.time()
                paper[(name, variant)] = cls().fit(Xf[tr], y[tr], Xf[va], y[va], K, seed=seed)
                save_pickle(paper, part_cache)
                print(f'  {name}/{variant}: {time.time() - t0:.0f}s', flush=True)
            Xs = seq_c[variant]
            for name, builder in [('B2_Alotaibi2027', build_kanlstm), ('B5_Akhi2026', build_tcn)]:
                if (name, variant) in paper:
                    continue
                t0 = time.time()
                mdl = SeqModel(builder).fit(Xs[tr], y[tr], Xs[va], y[va], K, seed=seed)
                if name.startswith('B5'):
                    mdl = quantise(mdl)
                paper[(name, variant)] = mdl
                save_pickle(paper, part_cache)
                print(f'  {name}/{variant}: {time.time() - t0:.0f}s', flush=True)
        save_pickle((src_models, paper), cache)
        os.remove(part_cache)

    def evidence(X, mask):
        E = np.zeros((S, mask.sum(), K))
        for i, s in enumerate(SOURCES):
            u = D.present[i, mask]
            if u.any():
                E[i, u] = src_models[s].evidence(X[s][mask][u])
        return E, D.present[:, mask]

    # ------------------------------------------------ validation: fusion weights, stacker, gate tuning
    Ev, Uv = evidence(Xc, va)
    yv, yt = y[va], y[te]
    Pv = np.stack([opinion(Ev[s])[2] for s in range(S)])
    rel_static = np.array([accuracy_score(yv[Uv[s]], Pv[s][Uv[s]].argmax(1)) for s in range(S)])
    from sklearn.linear_model import LogisticRegression
    stack = LogisticRegression(max_iter=3000)
    rng = np.random.default_rng(seed)
    Zs, ys = [], []
    for _ in range(4):
        Zs.append(stack_feats(Pv, Uv & (rng.random((S, 1)) > 0.3))); ys.append(yv)
    stack.fit(np.vstack(Zs), np.concatenate(ys))
    W = learn_class_weights(Ev, Uv, yv, seed=seed)
    href = [Xc[s][tr & D.present[i]] for i, s in enumerate(SOURCES)]

    val_sc = []
    for tag, fr, fs, fm in D.scenarios('val', seed + 50):
        X = Xc if tag == 'clean' else D.flat(fr, Xc, fs)
        E, U = evidence(X, va)
        val_sc.append((tag, E, U, {s: X[s][va] for s in SOURCES}))
    grid = [dict(kappa=k, h=h, novel_credit=nc, conf_u=cu, health_min=hm)
            for k in (0.1, 0.2, 0.3, 0.4) for h in (1.0, 2.0, 4.0, 8.0) for nc in (0.5, 0.8) for cu in (0.3, 0.5) for hm in (0.3, 0.6)]
    if smoke:
        grid = grid[:2]
    tune = []
    for g in grid:
        r = ReCAF(K, novel_credit=g['novel_credit'], conf_u=g['conf_u']).calibrate(Ev, Uv).set_health_reference(href)
        f = [mf1(yv, r.run_gated(E, U, r.health([Xs[s] for s in SOURCES], U), W, kappa=g['kappa'], h=g['h'],
                                 health_min=g['health_min'])[0].argmax(1)) for tag, E, U, Xs in val_sc]
        tune.append(dict(**g, val_clean=f[0], val_mean=float(np.mean(f))))
    T = pd.DataFrame(tune).sort_values(['val_mean', 'val_clean'], ascending=False)
    T.to_csv(os.path.join(WORK, f'main_tuning_seed{seed}_t{temporal_k}.csv'), index=False)
    g = T.iloc[0].to_dict()
    rec = ReCAF(K, novel_credit=g['novel_credit'], conf_u=g['conf_u']).calibrate(Ev, Uv).set_health_reference(href)
    gk = dict(kappa=g['kappa'], h=g['h'], health_min=g['health_min'])
    print('ReCAF v2 settings (validation):', {k: g[k] for k in ('kappa', 'h', 'novel_credit', 'conf_u', 'health_min')},
          f"val clean {g['val_clean']:.4f}, val mean {g['val_mean']:.4f}", flush=True)

    # ------------------------------------------------ test: every method on every scenario
    rows, flags_out = [], []
    lat = {}
    for tag, fr, fs, fm in D.scenarios('test', seed + 100):
        X = Xc if tag == 'clean' else D.flat(fr, Xc, fs)
        t0 = time.perf_counter(); E, U = evidence(X, te); t_ev = time.perf_counter() - t0
        Xs = {s: X[s][te] for s in SOURCES}
        Pp = np.stack([opinion(E[s])[2] for s in range(S)])
        preds = {k: v.argmax(1) for k, v in baselines(Pp, U, rel_static, stack).items()}
        preds['CBF_evidence_sum'] = (E * U[:, :, None]).sum(0).argmax(1)
        H = rec.health([Xs[s] for s in SOURCES], U)
        t0 = time.perf_counter()
        P2, _, G, fl = rec.run_gated(E, U, H, W, **gk)
        t_fu = time.perf_counter() - t0
        preds['ReCAF_v2'] = P2.argmax(1)
        preds['ReCAF_v2_noWeights'] = rec.run_gated(E, U, H, None, **gk)[0].argmax(1)
        preds['ReCAF_v2_noGate'] = (E * W[:, None, :] * U[:, :, None]).sum(0).argmax(1)
        if tag == 'clean':
            lat['ReCAF_v2'] = (t_ev + t_fu) / te.sum() * 1e3
        for f_i in fs:
            flags_out.append(dict(scenario=tag, source=SOURCES[f_i], flag_recall=float(fl[f_i][fm].mean()),
                                  flag_false_alarm=float(fl[f_i][~fm & U[f_i]].mean()) if (~fm & U[f_i]).any() else np.nan))
        for (name, variant), mdl in paper.items():
            if name.startswith(('B2', 'B5')):
                inp = D.seq(fr, ['network'] if variant == 'net' else SOURCES)[te]
            else:
                inp = X['network'][te] if variant == 'net' else np.hstack([X[s][te] for s in SOURCES] + [D.present.T[te].astype(np.float32)])
            t0 = time.perf_counter(); p = mdl.predict(inp)
            if tag == 'clean':
                lat[f'{name}/{variant}'] = (time.perf_counter() - t0) / te.sum() * 1e3
            preds[f'{name}/{variant}'] = p
        for name, p in preds.items():
            rows.append(dict(seed=seed, scenario=tag, method=name, macro_f1=mf1(yt, p), acc=accuracy_score(yt, p),
                             weighted_f1=f1_score(yt, p, average='weighted')))
        r_ = {r['method']: r['macro_f1'] for r in rows if r['scenario'] == tag}
        best_paper = max((v, k) for k, v in r_.items() if k.startswith('B'))
        print(f'  {tag:30s} ReCAF_v2 {r_["ReCAF_v2"]:.4f} | best paper {best_paper[1]} {best_paper[0]:.4f} | '
              f'product {r_["late_product"]:.4f}', flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(WORK, f'results_main_seed{seed}_t{temporal_k}{"_smoke" if smoke else ""}.csv'), index=False)
    pd.DataFrame(flags_out).to_csv(os.path.join(WORK, f'results_main_flags_seed{seed}_t{temporal_k}.csv'), index=False)
    json.dump(dict(latency_ms_per_window=lat, W=W.tolist(), settings=g), open(os.path.join(WORK, f'results_main_meta_seed{seed}_t{temporal_k}.json'), 'w'), indent=1)
    R['group'] = R['scenario'].str.split(':').str[0]
    piv = R.pivot_table(index='method', columns='group', values='macro_f1', aggfunc='mean')
    piv['worst'] = R.groupby('method')['macro_f1'].min()
    pd.set_option('display.width', 200)
    print(piv.sort_values('fault1', ascending=False).round(4).to_string())
    print(f'total {time.time() - t_start:.0f}s')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 5)
