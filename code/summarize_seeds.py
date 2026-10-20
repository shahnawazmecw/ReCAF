"""Aggregate exp_recaf.py results over seeds: mean +/- std, worst case, and paired Wilcoxon tests vs ReCAF_online."""
import glob
import os

import pandas as pd
from scipy.stats import wilcoxon

from common import WORK

REF = 'ReCAF_online'


def main():
    files = sorted(glob.glob(os.path.join(WORK, 'results_recaf_seed*.csv')))
    R = pd.concat([pd.read_csv(f).assign(seed=int(f.split('seed')[-1].split('.')[0])) for f in files], ignore_index=True)
    print(f'seeds found: {sorted(R.seed.unique())}')
    R['kind'] = R['scenario'].where(R['scenario'] == 'clean', 'fault')

    clean = R[R.kind == 'clean'].groupby('method')['macro_f1'].agg(['mean', 'std'])
    per_seed_fault = R[R.kind == 'fault'].groupby(['method', 'seed'])['macro_f1'].agg(['mean', 'min'])
    fault = per_seed_fault.groupby('method').agg(fault_mean=('mean', 'mean'), fault_mean_std=('mean', 'std'),
                                                 worst=('min', 'mean'), worst_std=('min', 'std'))
    ece = R[R.kind == 'clean'].groupby('method')['ece'].mean().rename('ece_clean')
    T = clean.rename(columns={'mean': 'clean_mean', 'std': 'clean_std'}).join(fault).join(ece)

    # paired over (seed, scenario): ReCAF_online vs each other method
    piv = R.pivot_table(index=['seed', 'scenario'], columns='method', values='macro_f1')
    pv, wins = {}, {}
    for m in piv.columns:
        if m == REF:
            continue
        d = (piv[REF] - piv[m]).dropna()
        wins[m] = f'{(d > 0).sum()}/{(d < 0).sum()}/{(d == 0).sum()}'
        pv[m] = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    T['p_vs_ReCAF'] = pd.Series(pv)
    T['ReCAF_win/loss/tie'] = pd.Series(wins)
    T = T.sort_values('fault_mean', ascending=False)
    pd.set_option('display.width', 220)
    print(T.round(4).to_string())
    T.round(4).to_csv(os.path.join(WORK, 'summary_seeds.csv'))

    F = pd.concat([pd.read_csv(f).assign(seed=f.split('seed')[-1][0]) for f in glob.glob(os.path.join(WORK, 'results_fault_flags_seed*.csv'))])
    print('\nfault localisation (mean over seeds):')
    print(F.groupby(['source', 'fault'])[['flag_recall', 'flag_false_alarm']].mean().round(3).unstack().to_string())


if __name__ == '__main__':
    main()
