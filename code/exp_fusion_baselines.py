"""Step 2: single-source detectors and standard fusion baselines on TON_IoT 60-s windows.

Per-source model: HistGradientBoosting (handles NaN, fast on CPU), class-balanced sample weights.
Fusion baselines: early (feature concatenation), late mean, product, majority vote, stacking,
and Dempster-Shafer with Shafer discounting by validation accuracy.
Evaluation: test split, every non-empty subset of sources, plus per-source inference latency.
"""
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

from common import CLASSES, SOURCES, WORK, assemble

SEED = 0
K = len(CLASSES)


def fit_source(Xtr, ytr):
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=SEED)
    clf.fit(Xtr, ytr, sample_weight=compute_sample_weight('balanced', ytr))
    return clf


def full_proba(clf, X):
    """Probabilities over all K classes, even if a source never saw some class in training."""
    P = np.zeros((len(X), K))
    if len(X):
        P[:, clf.classes_] = clf.predict_proba(X)
    return P


def ds_combine(Ps, rel):
    """Dempster's rule over singleton classes plus ignorance (Theta), after Shafer discounting by reliability."""
    m = np.zeros((Ps[0].shape[0], K)); th = np.ones(Ps[0].shape[0])
    first = True
    for P, r in zip(Ps, rel):
        ms, ts = r * P, np.full(P.shape[0], 1 - r)
        if first:
            m, th, first = ms, ts, False
            continue
        new = m * ms + m * ts[:, None] + th[:, None] * ms
        newth = th * ts
        z = new.sum(1) + newth
        m, th = new / z[:, None], newth / z
    return m + th[:, None] / K  # pignistic transform


def metrics(y, pred):
    return dict(macro_f1=round(f1_score(y, pred, average='macro', labels=np.unique(y)), 4),
                weighted_f1=round(f1_score(y, pred, average='weighted'), 4),
                acc=round(accuracy_score(y, pred), 4))


def main():
    lab, X, present = assemble()
    y = lab['y'].map({c: i for i, c in enumerate(CLASSES)}).values
    sp = lab['split'].values
    print('windows per split:', lab['split'].value_counts().to_dict())
    print('class counts (all splits):', lab['y'].value_counts().to_dict())
    print('source coverage of labelled windows:', present.mean().round(3).to_dict())

    probs, rel, lat = {}, {}, {}
    for s in SOURCES:
        tr = (sp == 'train') & present[s].values
        clf = fit_source(X[s].values[tr], y[tr])
        P = np.full((len(y), K), np.nan)
        pr = present[s].values
        t0 = time.perf_counter(); P[pr] = full_proba(clf, X[s].values[pr]); lat[s] = (time.perf_counter() - t0) / max(1, pr.sum()) * 1e3
        probs[s] = P
        va = (sp == 'val') & pr
        rel[s] = accuracy_score(y[va], P[va].argmax(1)) if va.any() else 0.5
        te = (sp == 'test') & pr
        print(f'{s:8s} trained on {tr.sum():6d} windows | test windows with source {te.sum():6d} | val acc {rel[s]:.3f} | '
              f'test macro-F1 on own windows {metrics(y[te], P[te].argmax(1))["macro_f1"]} | {lat[s]:.3f} ms/window', flush=True)

    # early fusion: one model on all features concatenated (missing sources stay NaN)
    Xall = np.hstack([X[s].values for s in SOURCES])
    tr = sp == 'train'
    early = fit_source(Xall[tr], y[tr])

    # stacking: logistic regression on concatenated source probabilities (+ presence flags), fit on val
    def stack_feats(mask_sources):
        cols = []
        for s in SOURCES:
            P = probs[s].copy()
            use = present[s].values & (s in mask_sources)
            P[~use] = 1.0 / K
            cols += [P, use[:, None].astype(float)]
        return np.hstack(cols)
    va = sp == 'val'
    stack = LogisticRegression(max_iter=2000, C=1.0)
    rng = np.random.default_rng(SEED)
    # train the stacker with random source drop-out so it learns to cope with missing sources
    Zs, ys = [], []
    for _ in range(4):
        keep = [s for s in SOURCES if rng.random() > 0.3] or ['network']
        Zs.append(stack_feats(keep)[va]); ys.append(y[va])
    stack.fit(np.vstack(Zs), np.concatenate(ys))

    te = sp == 'test'
    rows = []
    for k in range(1, len(SOURCES) + 1):
        for sub in itertools.combinations(SOURCES, k):
            sub = list(sub)
            avail = np.column_stack([present[s].values for s in sub])
            idx = te & avail.any(1)  # windows where at least one chosen source reports
            yt = y[idx]
            Pl = [np.where(np.isnan(probs[s][idx]), np.nan, probs[s][idx]) for s in sub]
            stackP = np.nan_to_num(np.stack(Pl), nan=0.0)
            cnt = np.stack([~np.isnan(p[:, 0]) for p in Pl]).sum(0)
            mean = stackP.sum(0) / cnt[:, None]
            logp = np.stack([np.log(np.clip(np.nan_to_num(p, nan=1.0 / K), 1e-6, 1)) for p in Pl]).sum(0)
            vote = np.apply_along_axis(lambda c: np.bincount(c[c >= 0], minlength=K).argmax() if (c >= 0).any() else 0, 0,
                                       np.stack([np.where(np.isnan(p[:, 0]), -1, np.nan_to_num(p).argmax(1)) for p in Pl]))
            ds = ds_combine([np.nan_to_num(p, nan=1.0 / K) for p in Pl],
                            [rel[s] for s in sub])
            # early fusion sees only the chosen sources: blank the others
            Xe = Xall[idx].copy(); off = 0
            for s in SOURCES:
                w = X[s].shape[1]
                if s not in sub:
                    Xe[:, off:off + w] = np.nan
                off += w
            res = {'early_concat': early.predict(Xe), 'late_mean': mean.argmax(1), 'late_product': logp.argmax(1),
                   'majority_vote': vote, 'stacking_LR': stack.predict(stack_feats(sub)[idx]), 'DS_discounted': ds.argmax(1)}
            for name, pred in res.items():
                rows.append(dict(sources='+'.join(sub), n_sources=k, method=name, n_test=int(idx.sum()), **metrics(yt, pred)))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(WORK, 'results_fusion_baselines.csv'), index=False)
    json.dump({'latency_ms_per_window': lat, 'val_acc': rel}, open(os.path.join(WORK, 'results_source_costs.json'), 'w'), indent=1)
    piv = R.pivot_table(index='sources', columns='method', values='macro_f1').sort_index(key=lambda s: s.str.count(r'\+'))
    pd.set_option('display.width', 220)
    print(piv.round(3).to_string())


if __name__ == '__main__':
    main()
