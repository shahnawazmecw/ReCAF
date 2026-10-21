"""Compute every number of Sections 6-8 from the result files and write results_blocks.py + figures.

Reads ../work/ton: results_main_seed*_t5.csv (all non-ReCAF methods), results_v5_seed*_t5.csv (ReCAF variants,
final selection rule), results_v5_flags_seed*_t5.csv, v5_chosen_seed*_t5.csv, cost_seed*_t5.csv,
latency_seed*_t5.csv, results_main_seed1_t5.csv (development finding with mean-only selection).
Only seeds that have both main and v5 files are used.
"""
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, '..', 'work', 'ton')
FIG = os.path.join(HERE, 'figures')
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 10, 'mathtext.fontset': 'stix'})

PAPERS = [('B1_Gao2026', 'B1 Gao et al.', 'gao2026'), ('B2_Alotaibi2027', 'B2 Alotaibi et al.', 'alotaibi2027'),
          ('B3_Ridoy2026', 'B3 Ridoy and Biswas', 'ridoy2026'), ('B4_Yang2025', 'B4 Yang et al.', 'yang2025'),
          ('B5_Akhi2026', 'B5 Akhi et al.', 'akhi2026'), ('B6_Jamshidi2025', 'B6 Jamshidi et al.', 'jamshidi2025')]
CLASSIC = [('late_mean', 'Mean of probabilities'), ('late_product', 'Product of probabilities'),
           ('majority_vote', 'Majority vote'), ('DS_discounted', 'Dempster–Shafer (discounted)'),
           ('CBF_evidence_sum', 'Evidence sum (no trust)'), ('stacking_LR', 'Stacking (logistic regression)')]
HEAD = 'ReCAF_v2'
SRC = ['network', 'windows', 'linux', 'iot']
SRC_NAME = {'network': 'Network', 'windows': 'Windows', 'linux': 'Linux', 'iot': 'IoT'}


def seeds():
    out = []
    for f in glob.glob(os.path.join(WORK, 'results_v5_seed*_t5.csv')):
        sd = int(re.search(r'seed(\d+)_', f).group(1))
        if os.path.exists(os.path.join(WORK, f'results_main_seed{sd}_t5.csv')):
            out.append(sd)
    return sorted(out)


def load():
    S = seeds()
    parts = []
    for sd in S:
        M = pd.read_csv(os.path.join(WORK, f'results_main_seed{sd}_t5.csv'))
        parts += [M[~M['method'].str.startswith('ReCAF')], pd.read_csv(os.path.join(WORK, f'results_v5_seed{sd}_t5.csv'))]
    A = pd.concat(parts, ignore_index=True)
    A['group'] = A['scenario'].str.split(':').str[0]
    return S, A


def stats(A, met='macro_f1'):
    per = A.groupby(['method', 'group', 'seed'])[met].mean().unstack('group')
    per['all'] = A.groupby(['method', 'seed'])[met].mean()
    per['worst'] = A.groupby(['method', 'seed'])[met].min()
    g = per.groupby('method')
    return g.mean(), g.std().fillna(0)


def wil(A, other, met='macro_f1'):
    H = A[A['method'] == HEAD].set_index(['seed', 'scenario'])[met]
    O = A[A['method'] == other].set_index(['seed', 'scenario'])[met].reindex(H.index)
    d = (H - O).dropna()
    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    return int((d > 0).sum()), int((d < 0).sum()), p


def fmt(m, s):
    return f'{m:.3f} ± {s:.3f}'


def pfmt(p):
    if p >= 0.001:
        return f'{p:.3f}'
    return f'{p:.0e}'.replace('e-0', 'e-')  # e.g. 1e-15 (rounding handled by the format)


def main():
    S, A = load()
    n = len(S)
    mu, sd = stats(A)
    mu_w, sd_w = stats(A, 'weighted_f1')
    mu_a, sd_a = stats(A, 'acc')
    npairs = int((A['method'] == HEAD).sum())
    V = {}  # numbers used in the text

    # ---------------- Table 4: main comparison
    rows = []
    def row(method, label):
        w, l, p = wil(A, method) if method != HEAD else ('–', '–', None)
        rows.append([label, fmt(mu.loc[method, 'clean'], sd.loc[method, 'clean']),
                     fmt(mu.loc[method, 'fault1'], sd.loc[method, 'fault1']),
                     fmt(mu.loc[method, 'fault2'], sd.loc[method, 'fault2']),
                     fmt(mu.loc[method, 'worst'], sd.loc[method, 'worst']),
                     f'{w}/{l}' if p is not None else '–', pfmt(p) if p is not None else '–'])
    row(HEAD, 'ReCAF (this work)')
    for k, lab, ref in PAPERS:
        for v in ('net', 'all'):
            row(f'{k}/{v}', f'{lab} {{{ref}}} – {v}')
    for k, lab in CLASSIC:
        row(k, lab)
    t4 = ('table', f'Table 4. Test macro-F1 (mean ± std over {n} seeds) per scenario group and in the worst scenario. '
                   f'W/L: number of the {npairs} (seed, scenario) pairs in which ReCAF is better/worse; p: paired '
                   'Wilcoxon signed-rank test. "net": network features only; "all": all four sources.',
          ['Method', 'Clean', 'Single-source faults', 'Two-source replay', 'Worst scenario', 'W/L', 'p'], rows)

    paper_keys = [f'{k}/{v}' for k, _, _ in PAPERS for v in ('net', 'all')]
    best_clean = mu.loc[paper_keys, 'clean'].idxmax(); best_f1 = mu.loc[paper_keys, 'fault1'].idxmax()
    best_f2 = mu.loc[paper_keys, 'fault2'].idxmax(); best_worst = mu.loc[paper_keys, 'worst'].idxmax()
    pmax = max(wil(A, k)[2] for k in paper_keys)
    V.update(n=n, npairs=npairs, h_clean=mu.loc[HEAD, 'clean'], h_f1=mu.loc[HEAD, 'fault1'], h_f2=mu.loc[HEAD, 'fault2'],
             h_worst=mu.loc[HEAD, 'worst'], h_worst_sd=sd.loc[HEAD, 'worst'], h_all=mu.loc[HEAD, 'all'],
             bp_clean=mu.loc[best_clean, 'clean'], bp_clean_name=best_clean,
             bp_f1=mu.loc[best_f1, 'fault1'], bp_f1_name=best_f1, bp_f2=mu.loc[best_f2, 'fault2'], bp_f2_name=best_f2,
             bp_worst=mu.loc[best_worst, 'worst'], bp_worst_name=best_worst, pmax=pmax,
             prod_clean=mu.loc['late_product', 'clean'], prod_f1=mu.loc['late_product', 'fault1'],
             prod_f2=mu.loc['late_product', 'fault2'], prod_worst=mu.loc['late_product', 'worst'],
             prod_wl=wil(A, 'late_product'), classic_worst=max(mu.loc[k, 'worst'] for k, _ in CLASSIC), ds_f2=mu.loc['DS_discounted', 'fault2'],
             paper_f2_min=mu.loc[paper_keys, 'fault2'].min(), paper_f2_max=mu.loc[paper_keys, 'fault2'].max(),
             all_minus_net_f2=np.mean([mu.loc[f'{k}/all', 'fault2'] - mu.loc[f'{k}/net', 'fault2'] for k, _, _ in PAPERS]),
             all_minus_net_clean=np.mean([mu.loc[f'{k}/all', 'clean'] - mu.loc[f'{k}/net', 'clean'] for k, _, _ in PAPERS]),
             wacc_clean=mu_a.loc[HEAD, 'clean'], wacc_worst=mu_a.loc[HEAD, 'worst'],
             wf1_clean=mu_w.loc[HEAD, 'clean'], wf1_worst=mu_w.loc[HEAD, 'worst'],
             bpw_clean=mu_w.loc[paper_keys, 'clean'].max(), bpw_clean_name=mu_w.loc[paper_keys, 'clean'].idxmax(),
             bpw_worst=mu_w.loc[paper_keys, 'worst'].max())

    # ---------------- Table 5: accuracy / weighted F1
    rows5 = []
    for k, lab in [(HEAD, 'ReCAF (this work)'), ('late_product', 'Product of probabilities')] + \
                  [(f'{k}/{v}', f'{lab} – {v}') for k, lab, _ in PAPERS for v in ('net', 'all')]:
        rows5.append([lab, f'{mu_a.loc[k, "clean"]:.3f}', f'{mu_w.loc[k, "clean"]:.3f}', f'{mu_a.loc[k, "fault2"]:.3f}',
                      f'{mu_w.loc[k, "fault2"]:.3f}', f'{mu_a.loc[k, "worst"]:.3f}', f'{mu_w.loc[k, "worst"]:.3f}'])
    t5 = ('table', f'Table 5. Accuracy (Acc) and weighted F1 (wF1) on the clean stream, under two-source replay and in '
                   f'the worst scenario (mean over {n} seeds). Both metrics are dominated by the large classes and are '
                   'barely affected by the three-window mitm class.',
          ['Method', 'Clean Acc', 'Clean wF1', 'Two-source Acc', 'Two-source wF1', 'Worst Acc', 'Worst wF1'], rows5)

    # ---------------- Table 6: fault flags of the headline variant
    F = pd.concat([pd.read_csv(os.path.join(WORK, f'results_v5_flags_seed{s}_t5.csv')) for s in S])
    Ffq = F[(F['variant'] == 'ReCAF_v2_fq') & (F['scenario'] == 'clean')].groupby('source')['flag_false_alarm'].mean()
    Ffq_rec = F[(F['variant'] == 'ReCAF_v2_fq') & F['scenario'].str.startswith('fault1') & F['faulty']]['flag_recall'].mean()
    V.update(fq_fa_linux=Ffq.loc['linux'], fq_fa_max=Ffq.max(), fq_rec=Ffq_rec)
    F = F[F['variant'] == HEAD]
    F['kind'] = F['scenario'].str.split(':').str[-1]
    f1 = F[F['scenario'].str.startswith('fault1') & F['faulty']]
    rec = f1.pivot_table(index='source', columns='kind', values='flag_recall', aggfunc='mean')
    fa = F[(F['scenario'] == 'clean')].groupby('source')['flag_false_alarm'].mean()
    f2 = F[F['scenario'].str.startswith('fault2') & F['faulty']].groupby('source')['flag_recall'].mean()
    rows6 = [[SRC_NAME[s], f'{100 * rec.loc[s, "stuck"]:.1f}', f'{100 * rec.loc[s, "noise"]:.1f}',
              f'{100 * rec.loc[s, "replay"]:.1f}', f'{100 * f2.loc[s]:.1f}', f'{100 * fa.loc[s]:.1f}'] for s in SRC]
    t6 = ('table', f'Table 6. Fault flags of ReCAF (%, mean over {n} seeds): recall on the corrupted windows of the faulty '
                   'source for single-source faults and two-source replay, and false-alarm rate on the clean stream.',
          ['Source', 'Stuck recall', 'Noise recall', 'Replay recall', 'Two-source replay recall', 'False alarms (clean)'], rows6)
    V.update(stuck_rec=rec['stuck'].mean(), noise_rec=rec['noise'].mean(), replay_rec=rec['replay'].mean(),
             noise_min=rec['noise'].min(), noise_min_src=SRC_NAME[rec['noise'].idxmin()], f2_rec=f2.mean(),
             fa_max=fa.max(), fa_max_src=SRC_NAME[fa.idxmax()], fa_mean=fa.mean())

    # ---------------- Table 7: ablation
    abl = [(HEAD, 'ReCAF: evidence fusion + class weights + trust gate'),
           ('ReCAF_v2_fq', '+ calibrated frozen-share onset'),
           ('ReCAF_v3_fq', 'product pooling instead of evidence sum (+ calibrated onset)'),
           ('ReCAF_v3_fq_cc', '+ class-conditional agreement baseline'),
           ('CBF_evidence_sum', 'no gate, no class weights (evidence sum)'),
           ('ReCAF_v3_noGate', 'no gate, product pooling')]
    rows7 = [[lab, fmt(mu.loc[k, 'clean'], sd.loc[k, 'clean']), fmt(mu.loc[k, 'fault1'], sd.loc[k, 'fault1']),
              fmt(mu.loc[k, 'fault2'], sd.loc[k, 'fault2']), fmt(mu.loc[k, 'worst'], sd.loc[k, 'worst'])] for k, lab in abl]
    dev = pd.read_csv(os.path.join(WORK, 'results_main_seed1_t5.csv'))
    dev = dev[dev['method'] == 'ReCAF_v2']
    dev_worst = dev['macro_f1'].min(); dev_bad = dev.nsmallest(3, 'macro_f1')['scenario'].tolist()
    t7 = ('table', f'Table 7. Ablation (test macro-F1, mean ± std over {n} seeds). Variants are tuned with the same '
                   'validation protocol.', ['Variant', 'Clean', 'Single-source faults', 'Two-source replay', 'Worst scenario'], rows7)
    V.update(nogate_f2=mu.loc['CBF_evidence_sum', 'fault2'], nogate_worst=mu.loc['CBF_evidence_sum', 'worst'],
             prodng_f2=mu.loc['ReCAF_v3_noGate', 'fault2'], v3_clean=mu.loc['ReCAF_v3_fq', 'clean'],
             v3_worst=mu.loc['ReCAF_v3_fq', 'worst'], v3_f2=mu.loc['ReCAF_v3_fq', 'fault2'],
             dev_worst=dev_worst, dev_bad=dev_bad, nogate_clean=mu.loc['CBF_evidence_sum', 'clean'])
    heads = [pd.read_csv(os.path.join(WORK, f'v5_chosen_seed{s}_t5.csv')).query('headline')['variant'].iloc[0] for s in S]
    V['heads'] = heads

    # ---------------- Table 8: cost and latency
    C = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(WORK, 'cost_seed*_t5.csv'))
                   if int(re.search(r'seed(\d+)_', f).group(1)) in S])
    Lt = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(WORK, 'latency_seed*_t5.csv'))
                    if int(re.search(r'seed(\d+)_', f).group(1)) in S])
    cg = C.groupby('tau').agg(['mean', 'std']).fillna(0)
    rows8 = [[f'{t:g}', fmt(cg.loc[t, ('macro_f1', 'mean')], cg.loc[t, ('macro_f1', 'std')]),
              f'{cg.loc[t, ("kib_per_window", "mean")]:.1f}', f'{100 * cg.loc[t, ("cost_share", "mean")]:.1f}',
              f'{cg.loc[t, ("sources_queried", "mean")]:.2f}'] for t in cg.index]
    nc = C['seed'].nunique()
    t8 = ('table', f'Table 8. Cost-aware sequential acquisition on the clean test stream (mean over {nc} seeds). Cost is the '
                   'raw telemetry volume fetched per 60-s window; τ = 0 queries every present source.',
          ['τ', 'Macro-F1', 'KiB per window', 'Share of full cost (%)', 'Sources queried'], rows8)
    V.update(nc=nc, cost_full=cg.loc[0.0, ('kib_per_window', 'mean')], f1_full=cg.loc[0.0, ('macro_f1', 'mean')],
             f1_t10=cg.loc[0.1, ('macro_f1', 'mean')], share_t10=100 * cg.loc[0.1, ('cost_share', 'mean')],
             q_t10=cg.loc[0.1, ('sources_queried', 'mean')], f1_t15=cg.loc[0.15, ('macro_f1', 'mean')],
             share_t15=100 * cg.loc[0.15, ('cost_share', 'mean')], f1_t50=cg.loc[0.5, ('macro_f1', 'mean')],
             share_t50=100 * cg.loc[0.5, ('cost_share', 'mean')],
             fusion_ms=Lt['fusion_ms'].mean(), det_ms=Lt[[f'detector_ms_{s}' for s in SRC]].sum(1).mean(),
             net_kib=Lt['cost_kib_network'].mean(), host_kib=Lt[['cost_kib_windows', 'cost_kib_linux', 'cost_kib_iot']].sum(1).mean())

    # ---------------- Table 9: unseen fault types (exp_extra), no re-tuning
    ext = sorted(int(re.search(r'seed(\d+)_', f).group(1)) for f in glob.glob(os.path.join(WORK, 'results_extra_seed*_t5.csv')))
    t9 = None
    if ext:
        X = pd.concat([pd.read_csv(os.path.join(WORK, f'results_extra_seed{s}_t5.csv')) for s in ext])
        X['fam'] = X['scenario'].str.split(':').str[0]
        fams = [('intermittent', 'Intermittent replay'), ('drift', 'Gradual noise drift'), ('dropout', 'Source drop-out'),
                ('fault3', 'Three-source replay')]
        fm = X.groupby(['method', 'fam'])['macro_f1'].mean().unstack()
        worst = X.groupby(['method', 'seed'])['macro_f1'].min().groupby('method').mean()
        pk = [f'{k}/{v}' for k, _, _ in PAPERS for v in ('net', 'all')]
        rows9 = [['ReCAF (this work)'] + [f3(fm.loc['ReCAF', f]) for f, _ in fams] + [f3(worst['ReCAF'])]]
        for k, lab in [('late_product', 'Product of probabilities'), ('DS_discounted', 'Dempster–Shafer (discounted)')]:
            rows9.append([lab] + [f3(fm.loc[k, f]) for f, _ in fams] + [f3(worst[k])])
        rows9.append(['Best detector per column'] + [f'{f3(fm.loc[pk, f].max())} ({nm9(fm.loc[pk, f].idxmax())})' for f, _ in fams]
                     + [f'{f3(worst[pk].max())} ({nm9(worst[pk].idxmax())})'])
        rows9.append(['Mean of the 12 detector variants'] + [f3(fm.loc[pk, f].mean()) for f, _ in fams] + [f3(worst[pk].mean())])
        XF = pd.concat([pd.read_csv(os.path.join(WORK, f'results_extra_flags_seed{s}_t5.csv')) for s in ext])
        XF['fam'] = XF['scenario'].str.split(':').str[0]
        fr = XF.groupby('fam')['flag_recall'].mean()
        rows9.append(['ReCAF fault-flag recall (%)'] + [f'{100 * fr[f]:.1f}' if f in fr else '–' for f, _ in fams] + ['–'])
        t9 = ('table', f'Table 9. Fault types not used for tuning (test macro-F1, mean over {len(ext)} seeds; ReCAF keeps the '
                       'validation-selected settings). Worst: mean over seeds of the worst of the 16 scenarios.',
              ['Method'] + [lab for _, lab in fams] + ['Worst'], rows9)
        f3x = X[X['fam'] == 'fault3']
        rc = f3x[f3x['method'] == 'ReCAF'].set_index(['seed', 'scenario'])['macro_f1']
        bpx = f3x[f3x['method'].isin(pk)].groupby(['seed', 'scenario'])['macro_f1'].max().reindex(rc.index)
        prx = f3x[f3x['method'] == 'late_product'].set_index(['seed', 'scenario'])['macro_f1'].reindex(rc.index)
        V.update(x_f3_min=rc.min(), x_f3_max=rc.max(), x_f3_below_bp=int((rc < bpx).sum()), x_f3_total=len(rc),
                 x_f3_below_prod=int((rc < prx).sum()), x_f3_lt60=int((rc < 0.6).sum()))
        V.update(x_n=len(ext), x_worst=worst['ReCAF'], x_best_worst=worst[pk].max(), x_best_worst_name=worst[pk].idxmax(),
                 **{f'x_{f}': fm.loc['ReCAF', f] for f, _ in fams}, **{f'x_prod_{f}': fm.loc['late_product', f] for f, _ in fams},
                 **{f'x_bp_{f}': fm.loc[pk, f].max() for f, _ in fams}, **{f'x_flag_{f}': fr.get(f, np.nan) for f, _ in fams})

    # ---------------- Table 10 + Figs 5-6: comparative analysis against the six papers (representative variant each)
    rank_methods = [HEAD] + paper_keys
    R = A[A['method'].isin(rank_methods)].pivot_table(index=['seed', 'scenario'], columns='method', values='macro_f1')
    avg_rank = R.rank(axis=1, ascending=False, method='average').mean()
    unseen = fm[['intermittent', 'drift', 'dropout']].mean(1) if ext else None
    unseen = unseen.rename(index={'ReCAF': HEAD}) if ext else None
    three = fm['fault3'].rename(index={'ReCAF': HEAD}) if ext else None
    core = {'B1_Gao2026': 'local–global MLP, entropy trust', 'B2_Alotaibi2027': 'LSTM with KAN layers',
            'B3_Ridoy2026': 'AE + isolation-forest gate, FFNN', 'B4_Yang2025': 'AutoML over five model families',
            'B5_Akhi2026': 'quantised TCN', 'B6_Jamshidi2025': 'Q-learning light/heavy switch'}
    rep = {k: max((f'{k}/net', f'{k}/all'), key=lambda m: mu.loc[m, 'all']) for k, _, _ in PAPERS}
    rows10 = [['ReCAF (this work)', 'evidential fusion with consensus trust', 'all', f3(mu.loc[HEAD, 'all']),
               f3(mu.loc[HEAD, 'worst']), f'{avg_rank[HEAD]:.2f}', '–', '–']]
    gains = {}
    for k, lab, ref in PAPERS:
        m = rep[k]
        w_, l_, p_ = wil(A, m)
        rows10.append([f'{lab} {{{ref}}}', core[k], m.split('/')[1], f3(mu.loc[m, 'all']), f3(mu.loc[m, 'worst']),
                       f'{avg_rank[m]:.2f}', f'+{pts(mu.loc[HEAD, "all"] - mu.loc[m, "all"])}', pfmt(p_)])
        gains[k] = {'Clean': mu.loc[HEAD, 'clean'] - mu.loc[m, 'clean'],
                    'Single-source faults': mu.loc[HEAD, 'fault1'] - mu.loc[m, 'fault1'],
                    'Two-source replay': mu.loc[HEAD, 'fault2'] - mu.loc[m, 'fault2'],
                    'Worst scenario': mu.loc[HEAD, 'worst'] - mu.loc[m, 'worst']}
        if ext:
            gains[k]['Unseen faults'] = unseen[HEAD] - unseen[m]
    t10 = ('table', f'Table 10. Comparative analysis with the six re-implemented detectors (representative input variant '
                    f'of each, chosen by its mean macro-F1 over all scenarios; {n} seeds). Overall: mean test macro-F1 over '
                    f'the 19 scenarios. Rank: mean rank among the 13 methods (ReCAF and the 12 detector variants) over the '
                    f'{npairs} seed–scenario pairs (1 = best). Gain: ReCAF minus the detector, in points of macro-F1.',
           ['Method', 'Core model', 'Input', 'Overall', 'Worst', 'Rank', 'Gain', 'p'], rows10)
    V.update(rank_head=avg_rank[HEAD], rank_best_paper=avg_rank[paper_keys].min(),
             rank_best_paper_name=avg_rank[paper_keys].idxmin(), all_best_paper=mu.loc[paper_keys, 'all'].max(),
             all_best_paper_name=mu.loc[paper_keys, 'all'].idxmax(),
             gain_all_min=min(mu.loc[HEAD, 'all'] - mu.loc[rep[k], 'all'] for k, _, _ in PAPERS),
             gain_all_max=max(mu.loc[HEAD, 'all'] - mu.loc[rep[k], 'all'] for k, _, _ in PAPERS),
             gain_f2_min=min(g['Two-source replay'] for g in gains.values()),
             gain_f2_max=max(g['Two-source replay'] for g in gains.values()),
             gain_worst_min=min(g['Worst scenario'] for g in gains.values()),
             gain_clean_min=min(g['Clean'] for g in gains.values()), gain_clean_max=max(g['Clean'] for g in gains.values()),
             n_clean_better=sum(g['Clean'] > 0 for g in gains.values()),
             unseen_head=unseen[HEAD] if ext else None, unseen_best=max(unseen[rep[k]] for k, _, _ in PAPERS) if ext else None)

    V['papers'] = {k: dict(lab=lab, rep=rep[k], clean=mu.loc[rep[k], 'clean'], f1=mu.loc[rep[k], 'fault1'],
                           f2=mu.loc[rep[k], 'fault2'], worst=mu.loc[rep[k], 'worst'], all=mu.loc[rep[k], 'all'],
                           unseen=unseen[rep[k]] if ext else None, rank=avg_rank[rep[k]], wl=wil(A, rep[k])[:2])
                   for k, lab, _ in PAPERS}
    V['unseen_head'] = unseen[HEAD] if ext else None

    # ---------------- figures
    fig2(mu, sd, n, best_clean, best_f2, best_worst)
    fig3(A, S)
    fig4(C)
    fig5_radar(mu, rep, unseen, three, n)
    fig6_gains(gains, n)
    fig7_ablation(mu, sd, abl, n)
    fig8_flags(rec, f2, fa, n)
    write_blocks(V, [t4, t5, t6, t7, t8, t9, t10])
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in V.items()})


def f3(x):
    return f'{x:.3f}'


def nm9(k):
    a, v = k.split('/')
    return a.split('_')[0] + '-' + v


def label(k):
    for key, lab, _ in PAPERS:
        if k.startswith(key):
            return lab.split(' ')[0] + ' ' + lab.split(' ', 1)[1].replace(' et al.', '').replace(' and Biswas', '') + (' (all)' if k.endswith('all') else ' (net)')
    return {HEAD: 'ReCAF', 'late_product': 'Product fusion', 'DS_discounted': 'Dempster–Shafer'}.get(k, k)


def fig2(mu, sd, n, *best):
    methods = [HEAD, 'late_product', 'DS_discounted'] + list(dict.fromkeys(best))
    groups = [('clean', 'Clean'), ('fault1', 'Single-source\nfaults'), ('fault2', 'Two-source\nreplay'), ('worst', 'Worst\nscenario')]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    w = 0.8 / len(methods)
    cols = ['#1f4e79', '#9dc3e6', '#c5e0b4', '#f4b183', '#ffd966', '#bfbfbf']
    for i, m in enumerate(methods):
        x = np.arange(len(groups)) + (i - (len(methods) - 1) / 2) * w
        ax.bar(x, [mu.loc[m, g] for g, _ in groups], w, yerr=[sd.loc[m, g] for g, _ in groups], capsize=1.5,
               color=cols[i % len(cols)], edgecolor='black', linewidth=0.4, label=label(m), error_kw=dict(lw=0.6))
    ax.set_xticks(np.arange(len(groups))); ax.set_xticklabels([g for _, g in groups])
    ax.set_ylabel('Macro-F1'); ax.set_ylim(0.3, 1.0); ax.grid(axis='y', lw=0.3, alpha=0.6)
    ax.legend(ncol=len(methods), fontsize=8.5, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0),
              handlelength=1.2, columnspacing=1.0)
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, f'Figure_2_main_comparison.{e}'), dpi=600)
    plt.close(fig)


def fig3(A, S):
    methods = [HEAD, 'late_product', 'DS_discounted', 'stacking_LR'] + [f'{k}/{v}' for k, _, _ in PAPERS for v in ('net', 'all')]
    sc = [s for s in A['scenario'].unique()]
    sc = ['clean'] + sorted([s for s in sc if s.startswith('fault1')]) + sorted([s for s in sc if s.startswith('fault2')])
    M = A.groupby(['method', 'scenario'])['macro_f1'].mean().unstack().loc[methods, sc]
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    im = ax.imshow(M.values, cmap='RdYlGn', vmin=0.3, vmax=1.0, aspect='auto')
    ax.set_yticks(range(len(methods))); ax.set_yticklabels([label(m) if not m.startswith(('late', 'DS', 'stack')) else
                                                            {'late_product': 'Product fusion', 'DS_discounted': 'Dempster–Shafer',
                                                             'stacking_LR': 'Stacking'}[m] for m in methods], fontsize=9)
    names = [s.replace('fault1:', '').replace('fault2:', '').replace(':', ' ') for s in sc]
    ax.set_xticks(range(len(sc))); ax.set_xticklabels(names, rotation=60, ha='right', fontsize=8.5)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M.values[i, j]:.2f}'[1:], ha='center', va='center', fontsize=7.2,
                    color='black' if 0.45 < M.values[i, j] < 0.93 else 'white' if M.values[i, j] <= 0.45 else 'black')
    ax.axvline(0.5, color='black', lw=0.8); ax.axvline(12.5, color='black', lw=0.8)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label('Macro-F1', fontsize=9); cb.ax.tick_params(labelsize=8.5)
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, f'Figure_3_scenario_heatmap.{e}'), dpi=600)
    plt.close(fig)


def fig4(C):
    g = C.groupby('tau').agg(['mean', 'std']).fillna(0)
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    x = 100 * g[('cost_share', 'mean')]; y = g[('macro_f1', 'mean')]
    ax.errorbar(x, y, yerr=g[('macro_f1', 'std')], fmt='o-', ms=3, lw=0.9, color='#1f4e79', capsize=2, elinewidth=0.6)
    for t, xi, yi in zip(g.index, x, y):
        if t in (0.0, 0.05, 0.1, 0.15, 0.5):
            ax.annotate(f'τ={t:g}', (xi, yi), textcoords='offset points', xytext={0.0: (-16, 6), 0.15: (-46, 2)}.get(t, (4, 3)), fontsize=8)
    ax.set_xscale('log'); ax.set_xlabel('Telemetry fetched (% of querying every source)'); ax.set_ylabel('Macro-F1 (clean test)')
    ax.grid(lw=0.3, alpha=0.6)
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, f'Figure_5_cost_curve.{e}'), dpi=600)
    plt.close(fig)


PAL = {'ReCAF': '#c0392b', 'B1': '#1f77b4', 'B2': '#9467bd', 'B3': '#2ca02c', 'B4': '#ff7f0e', 'B5': '#8c564b',
       'B6': '#17becf'}


def short(k):
    return k.split('_')[0]


def fig5_radar(mu, rep, unseen, three, n):
    axes = [('clean', 'Clean'), ('fault1', 'Single-source\nfaults'), ('fault2', 'Two-source\nreplay'),
            ('worst', 'Worst\nscenario')]
    if unseen is not None:
        axes += [('unseen', 'Unseen fault\ntypes'), ('three', 'Three-source\nreplay')]
    def val(m, a):
        return unseen[m] if a == 'unseen' else three[m] if a == 'three' else mu.loc[m, a]
    ang = np.linspace(0, 2 * np.pi, len(axes), endpoint=False).tolist(); ang += ang[:1]
    fig = plt.figure(figsize=(6.4, 5.2)); ax = fig.add_subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    ax.set_ylim(0.3, 1.0); ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_yticklabels(['0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '1.0'], fontsize=8, color='#555')
    ax.set_xticks(ang[:-1]); ax.set_xticklabels([l for _, l in axes], fontsize=10)
    ax.tick_params(axis='x', pad=14)
    ax.set_rlabel_position(30)
    for lab in ax.get_yticklabels():
        lab.set_bbox(dict(facecolor='white', edgecolor='none', alpha=0.8, pad=0.6))
    for k, lab, _ in PAPERS:
        m = rep[k]; v = [val(m, a) for a, _ in axes]; v += v[:1]
        ax.plot(ang, v, color=PAL[short(k)], lw=1.3, label=f'{lab.split(" ", 1)[1]} ({m.split("/")[1]})')
        ax.fill(ang, v, color=PAL[short(k)], alpha=0.04)
    v = [val(HEAD, a) for a, _ in axes]; v += v[:1]
    ax.plot(ang, v, color=PAL['ReCAF'], lw=2.6, label='ReCAF (this work)', marker='o', ms=4)
    ax.fill(ang, v, color=PAL['ReCAF'], alpha=0.15)
    ax.grid(color='#bbb', lw=0.5)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.5, frameon=False)
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, f'Figure_6_radar.{e}'), dpi=600, bbox_inches='tight')
    plt.close(fig)


def fig6_gains(gains, n):
    groups = list(next(iter(gains.values())).keys())
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    w = 0.8 / len(gains)
    for i, (k, g) in enumerate(gains.items()):
        x = np.arange(len(groups)) + (i - (len(gains) - 1) / 2) * w
        vals = [100 * g[c] for c in groups]
        ax.bar(x, vals, w, color=PAL[short(k)], edgecolor='black', lw=0.4, label=short(k) + ' ' + k.split('_')[1][:-4])
        for xi, vi in zip(x, vals):
            ax.text(xi, vi + (0.8 if vi >= 0 else -0.8), f'{vi:.0f}', ha='center', va='bottom' if vi >= 0 else 'top',
                    fontsize=6.6, rotation=90)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xticks(np.arange(len(groups))); ax.set_xticklabels(groups)
    ax.set_ylabel('ReCAF gain (macro-F1 points)'); ax.grid(axis='y', lw=0.3, alpha=0.6)
    lo = min(100 * min(g.values()) for g in gains.values()); hi = max(100 * max(g.values()) for g in gains.values())
    ax.set_ylim(min(-5, lo - 6), hi + 9)
    ax.legend(ncol=6, fontsize=8.5, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, f'Figure_7_gains.{e}'), dpi=600)
    plt.close(fig)


def fig7_ablation(mu, sd, abl, n):
    labels = ['ReCAF (full)', '+ calibrated onset', 'product pooling', '+ class-cond. baseline', 'no gate, no weights',
              'no gate, product']
    groups = [('clean', 'Clean'), ('fault1', 'Single-source faults'), ('fault2', 'Two-source replay'), ('worst', 'Worst scenario')]
    cols = ['#c0392b', '#e8a09a', '#2e86c1', '#85c1e9', '#7f8c8d', '#bdc3c7']
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    w = 0.8 / len(abl)
    for i, ((k, _), lab) in enumerate(zip(abl, labels)):
        x = np.arange(len(groups)) + (i - (len(abl) - 1) / 2) * w
        ax.bar(x, [mu.loc[k, g] for g, _ in groups], w, yerr=[sd.loc[k, g] for g, _ in groups], capsize=1.5,
               color=cols[i], edgecolor='black', lw=0.4, label=lab, error_kw=dict(lw=0.6))
    ax.set_xticks(np.arange(len(groups))); ax.set_xticklabels([g for _, g in groups])
    ax.set_ylabel('Macro-F1'); ax.set_ylim(0.4, 1.0); ax.grid(axis='y', lw=0.3, alpha=0.6)
    ax.legend(ncol=3, fontsize=8.5, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, f'Figure_8_ablation.{e}'), dpi=600)
    plt.close(fig)


def fig8_flags(rec, f2, fa, n):
    cols = [('stuck', 'Stuck'), ('noise', 'Noise'), ('replay', 'Replay')]
    M = np.array([[100 * rec.loc[s, c] for c, _ in cols] + [100 * f2.loc[s], 100 * fa.loc[s]] for s in SRC])
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    im = ax.imshow(M[:, :4], cmap='Greens', vmin=50, vmax=100, aspect='auto', extent=(-0.5, 3.5, 3.5, -0.5))
    ax.imshow(M[:, 4:], cmap='Reds', vmin=0, vmax=30, aspect='auto', extent=(3.5, 4.5, 3.5, -0.5))
    for i in range(4):
        for j in range(5):
            ax.text(j, i, f'{M[i, j]:.1f}', ha='center', va='center', fontsize=9,
                    color='white' if (j < 4 and M[i, j] > 90) or (j == 4 and M[i, j] > 20) else 'black')
    ax.set_xlim(-0.5, 4.5); ax.set_ylim(3.5, -0.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(['Stuck\nrecall', 'Noise\nrecall', 'Replay\nrecall', 'Two-source\nrecall',
                                                 'False alarms\n(clean)'], fontsize=9)
    ax.set_yticks(range(4)); ax.set_yticklabels([SRC_NAME[s] for s in SRC], fontsize=9.5)
    ax.axvline(3.5, color='black', lw=1.0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label('Recall (%)', fontsize=9)
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, f'Figure_4_fault_flags.{e}'), dpi=600)
    plt.close(fig)


def pts(x):
    return f'{100 * x:.1f}'


def write_blocks(V, tables):
    def py(v):
        if isinstance(v, (np.floating, float)):
            return None if np.isnan(v) else float(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (list, tuple)):
            return type(v)(py(x) for x in v)
        if isinstance(v, dict):
            return {k: py(x) for k, x in v.items()}
        return v
    V = {k: py(v) for k, v in V.items()}
    out = os.path.join(HERE, 'results_blocks.py')
    with open(out, 'w', encoding='utf8') as f:
        f.write('"""Generated by results_tables.py - do not edit by hand."""\n')
        f.write(f'V = {V!r}\n')
        f.write(f'TABLES = {tables!r}\n')
    print('wrote', out)


if __name__ == '__main__':
    main()
