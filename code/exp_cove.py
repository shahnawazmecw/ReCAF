"""COVE experiment: coherence-verified evidential fusion vs decision-level trust (ReCAF), robust fusion rules
(TMC, median, credibility-weighted), classic rules and the six re-implemented detectors.

Reuses the per-source evidential detectors and the comparison models trained by exp_main (same seed), and the
ReCAF settings chosen by exp_v3 (v5 files). The 19 main scenarios are regenerated with the same random seeds as
exp_main, so the corruption is identical. COVE settings are chosen on the 19 validation scenarios only, with the
robust criterion (mean + worst)/2. Additional test-only scenarios (never used for tuning):
  intermittent / drift / dropout / fault3 (independent replay on three sources)  - as in exp_extra
  recorded:<s>      replay of a contiguous recorded benign segment (realistic replay attacker)
  coh2:<a>+<b>      two sources replay the SAME recorded minutes (jointly coherent, |F| = |H|)
  coh3:not-<s>      three sources replay the same recorded minutes (coherent majority, |F| > |H|)
  mimic:<s>         adaptive attacker with white-box access to the coherence critics: for every window it
                    replays, among 64 random benign records, the one the critics find most coherent with
                    the live sources.

Usage: python exp_cove.py <seed> [temporal_k]
"""
import itertools
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from coherence import (CoherenceGraph, cove_gate, credibility_fuse, fuse, identify, median_fuse, pair_cusum,
                       tmc_fuse)
from common import SOURCES, WORK
from evidential import opinion
from exp_main import Data, K, S, build_kanlstm, build_tcn, mf1  # noqa: F401  (builders needed for unpickling)
from exp_recaf import baselines, stack_feats
from recaf import ReCAF, learn_class_weights

# c: reference level of the rank statistic (CUSUM increment c - r); combine: 'fallback' uses the decision-level
# (ReCAF) gate only when the faulty set is not identifiable, 'and' always requires both gates.
GRID = [dict(c=c, h=h, health_min=hm, mode=md, fallback=fb, combine=cb)
        for c in (0.55, 0.6, 0.65) for h in (2.0, 4.0, 8.0) for hm in (0.3, 0.6)
        for md in ('product', 'evidence') for fb in ('recaf', 'none') for cb in ('fallback', 'and')
        if fb == 'none' and cb == 'fallback']  # pure signal-level coherence gate (reported as the SLC baseline)


def main(seed=0, temporal_k=5):
    t0 = time.time()
    D = Data(temporal_k)
    sp, y = D.sp, D.y
    tr, va, te = sp == 'train', sp == 'val', sp == 'test'
    Xc = D.flat(D.frames)
    src, paper = pickle.load(open(os.path.join(WORK, f'main_models_seed{seed}_t{temporal_k}.pkl'), 'rb'))
    ch = pd.read_csv(os.path.join(WORK, f'v5_chosen_seed{seed}_t{temporal_k}.csv')).set_index('variant')
    g2 = ch.loc['ReCAF_v2']

    def evidence(X, mask, present):
        E = np.zeros((S, mask.sum(), K))
        for i, s in enumerate(SOURCES):
            u = present[i, mask]
            if u.any():
                E[i, u] = src[s].evidence(X[s][mask][u])
        return E, present[:, mask]

    # ------------------------------------------------ fusion components fitted on the clean validation stream
    Ev, Uv = evidence(Xc, va, D.present)
    yv, yt = y[va], y[te]
    Pv = np.stack([opinion(Ev[s])[2] for s in range(S)])
    rel = np.array([accuracy_score(yv[Uv[s]], Pv[s][Uv[s]].argmax(1)) for s in range(S)])
    stack = LogisticRegression(max_iter=3000); rng0 = np.random.default_rng(seed); Zs_, ys_ = [], []
    for _ in range(4):
        Zs_.append(stack_feats(Pv, Uv & (rng0.random((S, 1)) > 0.3))); ys_.append(yv)
    stack.fit(np.vstack(Zs_), np.concatenate(ys_))
    W = learn_class_weights(Ev, Uv, yv, seed=seed)
    href = [Xc[s][tr & D.present[i]] for i, s in enumerate(SOURCES)]
    rec = ReCAF(K, novel_credit=g2['novel_credit'], conf_u=g2['conf_u']).calibrate(Ev, Uv).set_health_reference(href)
    hq = ReCAF(K).set_health_reference(href, frozen_q=99.5)   # COVE: calibrated frozen-share onset
    gk2 = dict(kappa=g2['kappa'], h=g2['h'], health_min=g2['health_min'])

    # ------------------------------------------------ coherence critics (self-supervised, no labels)
    t1 = time.time()
    cg = CoherenceGraph(S, seed=seed).fit_embed([Xc[s] for s in SOURCES], tr[None, :] & D.present)
    Zc = cg.embed([Xc[s] for s in SOURCES])
    cg.fit(Zc, D.present, D.idx, fit_mask=tr, cal_mask=va)
    print(f'  coherence critics trained: {time.time() - t1:.0f}s', flush=True)

    def prepare(fr, P, mask, changed):
        X = Xc if not changed else D.flat(fr, Xc, changed)
        E, U = evidence(X, mask, P)
        Z = list(Zc)
        if changed:
            Znew = cg.embed([X[SOURCES[i]] for i in changed], changed)
            for j, i in enumerate(changed):
                Z[i] = Znew[j]
        L = cg.ranks([z[mask] for z in Z], U, seed=seed)
        Xs = [X[s][mask] for s in SOURCES]
        H2 = rec.health(Xs, U)
        Hq = hq.health(Xs, U)
        G2 = rec.run_gated(E, U, H2, W, **gk2)
        return dict(X=X, E=E, U=U, L=L, H2=H2, Hq=Hq, v2=G2)

    def run_cove(c, g, cache=None):
        key = (g['c'], g['h'])
        if cache is not None and key in cache:
            keep, ident, integ = cache[key]
        else:
            Cs, A = pair_cusum(c['L'] - g['c'], 0.0, g['h'])
            keep, ident, integ = identify(c['U'], A, Cs, cg.pairs)
            if cache is not None:
                cache[key] = (keep, ident, integ)
        fb = c['v2'][2].astype(bool) if g['fallback'] == 'recaf' else None
        if g['combine'] == 'and':
            keep, ident = keep & c['v2'][2].astype(bool), np.ones_like(ident)
        G = cove_gate(c['U'], keep, ident, c['Hq'], g['health_min'], fb)
        P = fuse(c['E'], G, W if g['mode'] == 'evidence' else None, g['mode'])
        return P, G, ident, integ

    # ------------------------------------------------ tuning on the validation scenarios
    val = []
    for tag, fr, fs, fm in D.scenarios('val', seed + 50):
        val.append((tag, prepare(fr, D.present, va, fs if tag != 'clean' else []), {}))
    tune = []
    for g in GRID:
        f = [mf1(yv, run_cove(c, g, cache)[0].argmax(1)) for tag, c, cache in val]
        tune.append(dict(**g, val_clean=f[0], val_mean=float(np.mean(f)), val_worst=float(np.min(f)),
                         val_score=float((np.mean(f) + np.min(f)) / 2)))
    T = pd.DataFrame(tune).sort_values(['val_score', 'val_mean'], ascending=False)
    T.to_csv(os.path.join(WORK, f'cove_tuning_seed{seed}_t{temporal_k}.csv'), index=False)
    gc = T.iloc[0].to_dict()
    print('  mean rank per pair, clean val:', np.round(np.nanmean(val[0][1]['L'], 1), 3), flush=True)
    print('  COVE settings (validation):', {k: gc[k] for k in ('c', 'h', 'health_min', 'mode', 'fallback', 'combine')},
          f"clean {gc['val_clean']:.4f} mean {gc['val_mean']:.4f} worst {gc['val_worst']:.4f}", flush=True)
    del val

    # ------------------------------------------------ test scenarios
    mins = D.idx[te]
    seg = np.zeros(te.sum(), bool); seg[te.sum() // 2:] = True
    trn = {s: D.idx[tr & D.present[i] & (y == 0)] for i, s in enumerate(SOURCES)}
    normal_rows = {s: D.frames[s].reindex(trn[s]).values for s in SOURCES}
    sd = {s: np.nan_to_num(np.nanstd(normal_rows[s], 0)) for s in SOURCES}
    rng = np.random.default_rng(seed + 300)

    def hit_rows(s, pattern='all'):
        i = SOURCES.index(s)
        m = seg & D.present[i, te]
        if pattern == 'intermittent':
            m &= ((mins - mins[seg][0]) // 10) % 2 == 0
        return mins[m], m

    def put(frames, s, hit, values):
        F = frames[s].copy()
        F.loc[F.index.isin(hit)] = values
        out = dict(frames); out[s] = F
        return out

    def replay_random(frames, s, pattern='all'):
        hit, m = hit_rows(s, pattern)
        rows = D.frames[s].index.isin(hit).sum()
        return put(frames, s, hit, normal_rows[s][rng.integers(0, len(normal_rows[s]), rows)]), m

    def recorded_block(srcs):
        """Contiguous block of recorded benign training minutes where all `srcs` report (one minute per window
        of the corrupted half, in time order)."""
        ok = np.ones(len(D.idx), bool)
        for s in srcs:
            ok &= D.present[SOURCES.index(s)]
        pool = np.sort(D.idx[tr & ok & (y == 0)])
        n = int(seg.sum())
        st = rng.integers(0, max(1, len(pool) - n))
        blk = pool[st:st + n]
        if len(blk) < n:
            blk = np.resize(blk, n)
        return blk  # recorded minute for every window of the corrupted half

    def replay_recorded(frames, srcs, blk):
        out, mm = frames, np.zeros(te.sum(), bool)
        seg_mins = mins[seg]
        for s in srcs:
            i = SOURCES.index(s)
            m = seg & D.present[i, te]
            pres_in_seg = D.present[i, te][seg]
            hit = seg_mins[pres_in_seg]
            src_min = blk[pres_in_seg]
            vals = D.frames[s].reindex(src_min).values
            F = out[s].copy()
            pos = F.index.get_indexer(hit)
            F.iloc[pos] = vals
            out = dict(out); out[s] = F
            mm |= m
        return out, mm

    def mimic(frames, s, n_cand=64):
        """White-box adaptive replay: per window, choose the benign training record whose (clean-context)
        embedding the critics score as most coherent with the live partner sources."""
        i = SOURCES.index(s)
        hit, m = hit_rows(s)
        pos_te = np.where(te)[0][m]
        pool = np.where(tr & D.present[i] & (y == 0))[0]
        cand = pool[rng.integers(0, len(pool), (len(pos_te), n_cand))]
        score = np.zeros(cand.shape)
        for r in range(S):
            if r == i:
                continue
            a, b = (i, r) if i < r else (r, i)
            live = D.present[r, pos_te]
            if not live.any():
                continue
            zc = Zc[i][cand[live].ravel()]
            zr = np.repeat(Zc[r][pos_te[live]], n_cand, axis=0)
            sc = cg.score_pair(a, b, zc, zr) if a == i else cg.score_pair(a, b, zr, zc)
            score[live] += sc.reshape(-1, n_cand)
        best = cand[np.arange(len(cand)), score.argmax(1)]
        vals = D.frames[s].reindex(D.idx[best]).values
        return put(frames, s, hit, vals), m

    def test_scenarios():
        for tag, fr, fs, fm in D.scenarios('test', seed + 100):
            yield tag, fr, fs, fm, D.present
        for s in SOURCES:
            fr, m = replay_random(D.frames, s, 'intermittent')
            yield f'intermittent:{s}', fr, [SOURCES.index(s)], m, D.present
        for s in SOURCES:
            hit, m = hit_rows(s)
            F = D.frames[s].astype(np.float64); rows = F.index.isin(hit)
            ramp = np.linspace(0, 1, rows.sum())[:, None]
            F.loc[rows] = F.loc[rows].values + rng.normal(0, 3, (rows.sum(), F.shape[1])) * sd[s] * ramp
            out = dict(D.frames); out[s] = F
            yield f'drift:{s}', out, [SOURCES.index(s)], m, D.present
        for s in SOURCES:
            i = SOURCES.index(s)
            hit, m = hit_rows(s)
            out = dict(D.frames); out[s] = D.frames[s].drop(index=hit, errors='ignore')
            P = D.present.copy(); P[i, np.where(te)[0][m]] = False
            yield f'dropout:{s}', out, [], np.zeros_like(m), P
        for s in SOURCES:
            fr, mm, fs = D.frames, np.zeros(te.sum(), bool), []
            for o in SOURCES:
                if o != s:
                    fr, m = replay_random(fr, o); mm |= m; fs.append(SOURCES.index(o))
            yield f'fault3:not-{s}', fr, fs, mm, D.present
        for s in SOURCES:
            fr, mm = replay_recorded(D.frames, [s], recorded_block([s]))
            yield f'recorded:{s}', fr, [SOURCES.index(s)], mm, D.present
        for a, b in itertools.combinations(SOURCES, 2):
            fr, mm = replay_recorded(D.frames, [a, b], recorded_block([a, b]))
            yield f'coh2:{a}+{b}', fr, [SOURCES.index(a), SOURCES.index(b)], mm, D.present
        for s in SOURCES:
            others = [o for o in SOURCES if o != s]
            fr, mm = replay_recorded(D.frames, others, recorded_block(others))
            yield f'coh3:not-{s}', fr, [SOURCES.index(o) for o in others], mm, D.present

    variants = {'COVE': gc}  # COVE = signal-level coherence gate (SLC in the paper)
    rows, flags = [], []
    for tag, fr, fs, fm, P in test_scenarios():
        changed = sorted({SOURCES.index(s) for s in SOURCES if fr[s] is not D.frames[s]})
        c = prepare(fr, P, te, changed)
        E, U, X = c['E'], c['U'], c['X']
        Pp = np.stack([opinion(E[s])[2] for s in range(S)])
        probs = dict(baselines(Pp, U, rel, stack))
        probs['CBF_evidence_sum'] = (E * U[:, :, None]).sum(0)
        probs['TMC_Han2023'] = tmc_fuse(E, U)
        probs['median_pool'] = median_fuse(Pp, U)
        probs['credibility_Murphy'] = credibility_fuse(Pp, U)
        probs['ReCAF_v2'] = c['v2'][0]
        gates = {'ReCAF_v2': (c['v2'][2].astype(bool), None, None)}
        cache = {}
        for name, g in variants.items():
            Pc, G, ident, integ = run_cove(c, g, cache)
            probs[name] = Pc
            gates[name] = (G, ident, integ)
        # oracle: the truly corrupted sources removed during the corrupted windows (upper bound)
        Go = U.copy()
        for f_i in fs:
            Go[f_i] &= ~fm
        probs['oracle_gate'] = fuse(E, Go, W if gc['mode'] == 'evidence' else None, gc['mode'])
        preds = {k: v.argmax(1) for k, v in probs.items()}
        for (name, variant), mdl in paper.items():
            if name.startswith(('B2', 'B5')):
                inp = D.seq(fr, ['network'] if variant == 'net' else SOURCES)[te]
            else:
                inp = X['network'][te] if variant == 'net' else np.hstack([X[s][te] for s in SOURCES] + [P.T[te].astype(np.float32)])
            preds[f'{name}/{variant}'] = mdl.predict(inp)
        for name, p in preds.items():
            rows.append(dict(seed=seed, scenario=tag, method=name, macro_f1=mf1(yt, p), acc=accuracy_score(yt, p),
                             weighted_f1=f1_score(yt, p, average='weighted')))
        # flags: recall, benign-period recall, detection delay, false alarms; integrity alarm
        for name in ('COVE', 'ReCAF_v2'):
            G, ident, integ = gates[name]
            fl = U & ~G
            for f_i in range(S):
                fault = (fm & U[f_i]) if f_i in fs else np.zeros_like(fm)
                d = dict(seed=seed, scenario=tag, method=name, source=SOURCES[f_i], faulty=f_i in fs,
                         false_alarm=float(fl[f_i][~fault & U[f_i] & ~fm].mean()) if (~fault & U[f_i] & ~fm).any() else np.nan)
                if fault.any():
                    w = np.where(fault)[0]
                    hitw = np.where(fl[f_i][w])[0]
                    benign = fault & (yt == 0)
                    d.update(recall=float(fl[f_i][fault].mean()),
                             recall_benign=float(fl[f_i][benign].mean()) if benign.any() else np.nan,
                             delay=float(hitw[0]) if len(hitw) else np.nan)
                    if integ is not None:
                        d['integrity'] = float(integ[fault].mean())
                        d['identifiable'] = float(ident[fault].mean())
                flags.append(d)
        r_ = {r['method']: r['macro_f1'] for r in rows if r['scenario'] == tag}
        bp = max((v, k) for k, v in r_.items() if k.startswith('B'))
        print(f'  {tag:26s} COVE {r_["COVE"]:.4f} | ReCAF {r_["ReCAF_v2"]:.4f} | product {r_["late_product"]:.4f} | '
              f'TMC {r_["TMC_Han2023"]:.4f} | best paper {bp[0]:.4f} | oracle {r_["oracle_gate"]:.4f}', flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(WORK, f'results_cove_seed{seed}_t{temporal_k}.csv'), index=False)
    pd.DataFrame(flags).to_csv(os.path.join(WORK, f'results_cove_flags_seed{seed}_t{temporal_k}.csv'), index=False)
    # latency of the coherence layer (clean test stream)
    c = prepare(D.frames, D.present, te, [])
    tt = time.perf_counter()
    Zt = cg.embed([Xc[s][te] for s in SOURCES]); L = cg.ranks(Zt, c['U'], seed=seed)
    Cs, A = pair_cusum(L - gc['c'], 0.0, gc['h']); identify(c['U'], A, Cs, cg.pairs)
    print('  mean rank per pair, clean test:', np.round(np.nanmean(L, 1), 3))
    lat = (time.perf_counter() - tt) / te.sum() * 1e3
    json.dump(dict(settings={k: (v if isinstance(v, str) else float(v)) for k, v in gc.items()},
                   coherence_latency_ms_per_window=lat),
              open(os.path.join(WORK, f'results_cove_meta_seed{seed}_t{temporal_k}.json'), 'w'), indent=1)
    R = pd.DataFrame(rows)
    R['group'] = R['scenario'].str.split(':').str[0]
    piv = R.pivot_table(index='method', columns='group', values='macro_f1', aggfunc='mean')
    pd.set_option('display.width', 250)
    print(piv.sort_values('fault2', ascending=False).round(3).to_string())
    print(f'coherence latency {lat:.3f} ms/window; total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 5)
