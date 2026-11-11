"""Adaptive (white-box) stealth attacker against the CUSUM trust gate of ReCAF.

The attacker controls the telemetry of one source or of two sources (coalition), knows the detectors, the
fusion weights, ReCAF's settings and statistics, and observes every source in real time. During its own attack
windows in the second half of the test stream it replaces the controlled sources' windows by benign training
windows (feature level), but only when the simulated CUSUM statistic of every controlled source stays at most
(1 - margin) * h after the update, i.e. it never triggers the gate. Outside attack windows it sends the true
telemetry, which lets the statistic decay.

Compared with: no attack, and full replay (every attack window of the second half replayed; the best strategy
against fusion rules without memory). Records the masked share of attack windows and the per-window
agreement loss delta used by the stealth-budget bound (Proposition 2 of the paper).

Usage: python exp_stealth.py <seed> [temporal_k]
"""
import itertools
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from coherence import credibility_fuse, median_fuse, tmc_fuse
from common import SOURCES, WORK
from evidential import opinion
from exp_main import Data, K, S, build_kanlstm, build_tcn, mf1  # noqa: F401
from exp_recaf import baselines, stack_feats
from recaf import ReCAF, learn_class_weights


def cusum_step(rec, C, Et, W, use_t, g_t, kappa, s_list=None, log=None):
    """One window of ReCAF's trust update (identical to ReCAF.run_gated). Returns the new statistics."""
    C = C.copy()
    for s in (range(len(C)) if s_list is None else s_list):
        if not use_t[s]:
            continue
        others = [o for o in range(len(C)) if o != s and use_t[o] and g_t[o] > 0]
        if not others:
            continue
        e_o = (Et[others] * W[others]).sum(0)
        if K / (e_o + 1).sum() < rec.conf_u:
            c = int(e_o.argmax())
            a = rec._agree(Et[s], c)
            C[s] = max(0.0, C[s] + (rec.a0c[s, c] - a) - kappa)
            if log is not None:
                log.append((s, rec.a0c[s, c] - a))
    return C


def run_attacked(rec, E, E_rep, U, H, W, targets, active, seg, kappa, h, health_min, mode, margin=0.05):
    """Stream with an attacker in the loop. mode: 'stealth' or 'full'.
    Returns fused probs, attacked evidence, replay mask and the trust-update trace of the controlled sources in the
    attacked half: (source, window, agreement loss d, manipulated)."""
    S_, N, _ = E.shape
    E = E.copy()
    G = np.zeros((S_, N)); C = np.zeros(S_); alarm = np.zeros(S_, bool)
    replayed = np.zeros(N, bool); manip = np.zeros((S_, N), bool); trace = []
    for t in range(N):
        alarm = np.where(C > h, True, np.where(C <= 0, False, alarm))
        g_t = (~alarm & (H[:, t] >= health_min)).astype(float)
        if U[:, t].any() and not (g_t * U[:, t]).any():
            cand = np.where(U[:, t])[0]
            g_t[cand[np.lexsort((-H[cand, t], C[cand]))[0]]] = 1.0
        G[:, t] = g_t
        if active[t]:
            ctrl = [s for s in targets if U[s, t]]
            if mode == 'full':
                choice = ctrl
            else:
                choice = []
                for k in range(len(ctrl), 0, -1):   # largest subset of controlled sources that stays stealthy
                    for sub in itertools.combinations(ctrl, k):
                        Et = E[:, t].copy(); Et[list(sub)] = E_rep[list(sub), t]
                        Cn = cusum_step(rec, C, Et, W, U[:, t], g_t, kappa)
                        if all(Cn[s] <= (1 - margin) * h for s in targets):
                            choice = list(sub); break
                    if choice:
                        break
            if choice:
                E[choice, t] = E_rep[choice, t]; replayed[t] = True; manip[choice, t] = True
        log = []
        C = cusum_step(rec, C, E[:, t], W, U[:, t], g_t, kappa, log=log)
        if seg[t]:
            trace += [(s, t, d, bool(manip[s, t]), C[s]) for s, d in log if s in targets]
    e = (E * W[:, None, :] * (G * U)[:, :, None]).sum(0)
    P = (e + 1) / (e + 1).sum(1, keepdims=True)
    return P, E, replayed, trace


def main(seed=0, temporal_k=5):
    t0 = time.time()
    D = Data(temporal_k)
    sp, y = D.sp, D.y
    tr, va, te = sp == 'train', sp == 'val', sp == 'test'
    Xc = D.flat(D.frames)
    src, _ = pickle.load(open(os.path.join(WORK, f'main_models_seed{seed}_t{temporal_k}.pkl'), 'rb'))
    g2 = pd.read_csv(os.path.join(WORK, f'v5_chosen_seed{seed}_t{temporal_k}.csv')).set_index('variant').loc['ReCAF_v2']

    def evidence(mask):
        E = np.zeros((S, mask.sum(), K))
        for i, s in enumerate(SOURCES):
            u = D.present[i, mask]
            if u.any():
                E[i, u] = src[s].evidence(Xc[s][mask][u])
        return E, D.present[:, mask]

    Ev, Uv = evidence(va)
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
    kappa, h, hm = float(g2['kappa']), float(g2['h']), float(g2['health_min'])

    Et, Ut = evidence(te)
    N = te.sum()
    seg = np.zeros(N, bool); seg[N // 2:] = True
    active = seg & (yt != 0)  # the attacker masks its own attack windows
    rng = np.random.default_rng(seed + 700)
    E_rep = np.zeros_like(Et)
    Xrep = {}
    for i, s in enumerate(SOURCES):
        pool = np.where(tr & D.present[i] & (y == 0))[0]
        pick = pool[rng.integers(0, len(pool), N)]
        Xrep[s] = Xc[s][pick]
        E_rep[i] = src[s].evidence(Xrep[s])
    H = rec.health([Xc[s][te] for s in SOURCES], Ut)  # replayed windows are genuine benign windows: health stays 1

    def attack_recall(p):
        m = active
        return float((p[m] != 0).mean())

    rows, budget = [], []
    targets_all = [[i] for i in range(S)] + [list(c) for c in itertools.combinations(range(S), 2)]
    for tg in targets_all:
        tag = '+'.join(SOURCES[i] for i in tg)
        for mode in ('none', 'full', 'stealth'):
            if mode == 'none':
                P2 = rec.run_gated(Et, Ut, H, W, kappa=kappa, h=h, health_min=hm)[0]
                E_used, rep = Et, np.zeros(N, bool)
            else:
                P2, E_used, rep, trace = run_attacked(rec, Et, E_rep, Ut, H, W, tg, active, seg, kappa, h, hm, mode)
            if mode == 'stealth':
                # Proposition 2 per controlled source; block B = its update windows in the attacked half
                T = pd.DataFrame(trace, columns=['src', 't', 'd', 'man', 'C'])
                for s_ in tg:
                    q = T[T['src'] == s_]
                    if not len(q) or not q['man'].any():
                        continue
                    dm = q.loc[q['man'], 'd'].mean()
                    dh = q.loc[~q['man'], 'd'].mean() if (~q['man']).any() else 0.0
                    nb = len(q)
                    exact = (kappa - dh) / (dm - dh) + h / (nb * (dm - dh)) if dm > dh else np.inf
                    budget.append(dict(seed=seed, targets=tag, n_targets=len(tg), source=SOURCES[s_], n_update=nb,
                                       n_manip=int(q['man'].sum()), share=float(q['man'].mean()), delta=dm,
                                       d_honest=dh, approx=kappa / dm if dm > 0 else np.inf, exact=exact,
                                       block_sum=float((q['d'] - kappa).sum()), kappa=kappa, h=h,
                                       c_max=float(q['C'].max()), alarm=bool(q['C'].max() > h),
                                       manip_outside_updates=int(rep[seg].sum())))
            res = {'ReCAF': P2}
            if mode != 'stealth':   # rules without memory: full replay is the attacker's best response
                Pp = np.stack([opinion(E_used[s])[2] for s in range(S)])
                res.update(baselines(Pp, Ut, rel, stack))
                res['TMC_Han2023'] = tmc_fuse(E_used, Ut)
                res['median_pool'] = median_fuse(Pp, Ut)
                res['credibility_Murphy'] = credibility_fuse(Pp, Ut)
            for name, P in res.items():
                p = P.argmax(1)
                rows.append(dict(seed=seed, targets=tag, n_targets=len(tg), attack=mode, method=name,
                                 macro_f1=mf1(yt, p), acc=accuracy_score(yt, p),
                                 weighted_f1=f1_score(yt, p, average='weighted'), attack_recall=attack_recall(p),
                                 masked_share=float(rep[active].mean()), n_replayed=int(rep.sum()), kappa=kappa, h=h))
        r = [x for x in rows if x['targets'] == tag and x['method'] == 'ReCAF']
        print(f'  {tag:16s} ' + ' | '.join(f"{x['attack']}: F1 {x['macro_f1']:.3f} rec {x['attack_recall']:.3f} "
                                           f"masked {x['masked_share']:.2f}" for x in r), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(WORK, f'results_stealth_seed{seed}_t{temporal_k}.csv'), index=False)
    B = pd.DataFrame(budget)
    B.to_csv(os.path.join(WORK, f'results_stealth_budget_seed{seed}_t{temporal_k}.csv'), index=False)
    print(B[['targets', 'source', 'n_update', 'n_manip', 'share', 'delta', 'd_honest', 'approx', 'exact',
             'block_sum']].round(3).to_string())
    print(f'kappa {kappa}, h {h}; total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 5)
