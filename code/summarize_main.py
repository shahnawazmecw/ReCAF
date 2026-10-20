"""Multi-seed summary of the main comparison (exp_main + exp_v3/v4 results).

Per method and scenario group (clean / fault1 / fault2): mean +- std over seeds of macro-F1, weighted-F1
and accuracy, worst scenario, and a paired Wilcoxon signed-rank test of the headline method against every
other method over all (seed, scenario) pairs.

Usage: python summarize_main.py [temporal_k] [headline]
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import WORK

TAG = os.environ.get('RECAF_TAG', 'v5')  # which exp_v3 results file set to merge


def load(tk):
    parts = []
    for f in sorted(glob.glob(os.path.join(WORK, f'results_main_seed*_t{tk}.csv'))):
        seed = int(os.path.basename(f).split('seed')[1].split('_')[0])
        v4 = os.path.join(WORK, f'results_{TAG}_seed{seed}_t{tk}.csv')
        if not os.path.exists(v4):
            continue  # only seeds with the complete set of methods
        M = pd.read_csv(f)
        parts += [M[~M['method'].str.startswith('ReCAF')], pd.read_csv(v4)]
    A = pd.concat(parts, ignore_index=True)
    A['group'] = A['scenario'].str.split(':').str[0]
    return A


def main(tk=5, head='ReCAF_v2'):
    A = load(tk)
    seeds = sorted(A['seed'].unique())
    print(f'seeds: {seeds}')
    out = []
    for met in ('macro_f1', 'weighted_f1', 'acc'):
        per_seed = A.groupby(['method', 'group', 'seed'])[met].mean().unstack('group')
        per_seed['all'] = A.groupby(['method', 'seed'])[met].mean()
        per_seed['worst'] = A.groupby(['method', 'seed'])[met].min()
        g = per_seed.groupby('method')
        T = g.mean().round(4).astype(str) + ' ± ' + g.std().fillna(0).round(4).astype(str)
        H = A[A['method'] == head].set_index(['seed', 'scenario'])[met]
        wins, pv = {}, {}
        for m in A['method'].unique():
            if m == head:
                continue
            O = A[A['method'] == m].set_index(['seed', 'scenario'])[met].reindex(H.index)
            d = (H - O).dropna()
            wins[m] = f'{(d > 0).sum()}/{(d < 0).sum()}'
            pv[m] = wilcoxon(d).pvalue if (d != 0).any() else 1.0
        T[f'{head} W/L'] = pd.Series(wins)
        T['p (Wilcoxon)'] = pd.Series(pv).map(lambda p: f'{p:.1e}')
        T = T.loc[g.mean()['all'].sort_values(ascending=False).index]
        print(f'\n=== {met} ===')
        print(T.to_string())
        out.append(T.assign(metric=met))
    pd.concat(out).to_csv(os.path.join(WORK, f'summary_main_t{tk}.csv'))


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5, sys.argv[2] if len(sys.argv) > 2 else 'ReCAF_v2')
