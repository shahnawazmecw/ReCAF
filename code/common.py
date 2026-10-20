"""Shared data assembly for the TON_IoT window experiments: labels, splits and per-source matrices."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, '..', 'work', 'ton')
SOURCES = ['network', 'windows', 'linux', 'iot']
CLASSES = ['normal', 'backdoor', 'ddos', 'dos', 'injection', 'mitm', 'password', 'ransomware', 'scanning', 'xss']
MIN_ATTACK_FRAC = 0.05  # a minute is an attack minute if >= 5% of its network flows are attack flows


def window_labels():
    """Label each minute from the network flow labels (the reference source)."""
    lab = pd.read_pickle(os.path.join(WORK, 'labels.pkl'))
    net = lab[[c for c in lab.columns if c.startswith('net_')]]
    net = net[net.sum(axis=1) > 0]
    att = net.drop(columns=['net_normal'], errors='ignore')
    frac = att.sum(axis=1) / net.sum(axis=1)
    top = att.idxmax(axis=1).str.replace('net_', '', regex=False)
    y = np.where(frac >= MIN_ATTACK_FRAC, top, 'normal')
    second = att.apply(lambda r: np.sort(r.values)[-2] if len(r) > 1 else 0, axis=1) / att.sum(axis=1).replace(0, np.nan)
    out = pd.DataFrame({'y': y, 'attack_frac': frac, 'mixed': (second.fillna(0) > 0.2) & (frac >= MIN_ATTACK_FRAC)}, index=net.index)
    return out


def chrono_split(y, fr=(0.6, 0.2, 0.2), gap=2, min_group=10):
    """Per class and per day, oldest 60% -> train, next 20% -> val, newest 20% -> test.

    Splitting within each (class, day) keeps time order while making sure background (normal)
    traffic from attack days is represented in training. Groups smaller than `min_group`
    windows are pooled per class. Minutes within `gap` minutes of a minute in another split are
    dropped, so adjacent, near-identical windows cannot sit on both sides of a split boundary.
    """
    split = pd.Series('', index=y.index)
    day = y.index.values // 1440
    for c in np.unique(y.values):
        is_c = y.values == c
        small = []
        for dd in np.unique(day[is_c]):
            idx = np.sort(y.index[is_c & (day == dd)])
            if len(idx) < min_group:
                small.append(idx)
                continue
            n = len(idx); a = int(n * fr[0]); b = int(n * (fr[0] + fr[1]))
            split[idx[:a]] = 'train'; split[idx[a:b]] = 'val'; split[idx[b:]] = 'test'
        if small:
            idx = np.sort(np.concatenate(small))
            n = len(idx); a = int(n * fr[0]); b = int(n * (fr[0] + fr[1]))
            split[idx[:a]] = 'train'; split[idx[a:b]] = 'val'; split[idx[b:]] = 'test'
    m = split.index.values
    keep = np.ones(len(m), bool)
    order = np.argsort(m); ms = m[order]; ss = split.values[order]
    for i in range(len(ms)):
        lo, hi = np.searchsorted(ms, [ms[i] - gap, ms[i] + gap + 1])
        if np.any(ss[lo:hi] != ss[i]):
            keep[order[i]] = False
    return split[keep]


def load_sources():
    return {s: pd.read_pickle(os.path.join(WORK, f'feat_{s}.pkl')) for s in SOURCES}


def temporal(F, k=5):
    """Multi-look temporal context per source: rolling mean over the last k minutes and the change since
    the previous minute. Only past and current raw features are used (no labels), so nothing leaks from
    the future; minutes where the source is silent stay NaN."""
    full = F.reindex(np.arange(F.index.min(), F.index.max() + 1))
    roll = full.rolling(k, min_periods=1).mean().add_suffix(f'|r{k}')
    diff = (full - full.shift(1)).add_suffix('|d1')
    return pd.concat([full, roll, diff], axis=1).loc[F.index].astype(np.float32)


def assemble(temporal_k=0):
    """Return labels/splits and, for every source, a feature matrix aligned to the labelled minutes (NaN = source absent).

    temporal_k > 0 adds rolling-mean and first-difference context over the last `temporal_k` minutes."""
    lab = window_labels()
    split = chrono_split(lab['y'])
    lab = lab.loc[split.index].assign(split=split)
    feats = load_sources()
    if temporal_k:
        feats = {s: temporal(f, temporal_k) for s, f in feats.items()}
    X = {s: f.reindex(lab.index) for s, f in feats.items()}
    present = pd.DataFrame({s: X[s].notna().any(axis=1) for s in SOURCES})
    return lab, X, present
