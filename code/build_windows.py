"""Step 1b: aggregate every TON_IoT source into 60-second windows on the shared clock.

Outputs (work/ton/):
  feat_network.pkl, feat_windows.pkl, feat_linux.pkl, feat_iot.pkl  - one row per minute index `m`
  labels.pkl - per-minute attack-type row counts from each source (network counts define the label)

Identity fields (IP addresses, ports as categories, process names, DNS/HTTP strings) are not used as
features, so models cannot memorise the attacker's addresses or tool names.
"""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', 'datasets', 'TON_IoT', 'Processed', 'Processed_datasets')
OUT = os.path.join(HERE, '..', 'work', 'ton')
WIN = 60  # seconds


def strip_cols(df):
    df.columns = [c.strip() for c in df.columns]
    return df


def type_counts(m, typ, prefix):
    t = pd.DataFrame({'m': m, 't': typ})
    c = t.groupby(['m', 't']).size().unstack(fill_value=0)
    c.columns = [f'{prefix}_{x}' for x in c.columns]
    return c


# ---------------------------------------------------------------- network
NUM_NET = ['duration', 'src_bytes', 'dst_bytes', 'missed_bytes', 'src_pkts', 'dst_pkts', 'src_ip_bytes',
           'dst_ip_bytes', 'http_request_body_len', 'http_response_body_len']
CAT_NET = {'proto': ['tcp', 'udp', 'icmp'],
           'service': ['-', 'dns', 'http', 'ssl', 'ftp', 'smb', 'dce_rpc'],
           'conn_state': ['S0', 'SF', 'REJ', 'RSTO', 'RSTR', 'RSTOS0', 'OTH', 'SH', 'S1', 'S2', 'S3', 'SHR']}


def network():
    sums, uniq, labs = [], [], []
    for f in sorted(glob.glob(os.path.join(ROOT, 'Processed_Network_dataset', '*.csv'))):
        d = strip_cols(pd.read_csv(f, low_memory=False))
        m = (pd.to_numeric(d['ts'], errors='coerce') // WIN).astype('Int64')
        d = d[m.notna()].copy(); d['m'] = m[m.notna()].astype(np.int64)
        x = pd.DataFrame({'m': d['m'], 'n': 1})
        for c in NUM_NET:
            v = pd.to_numeric(d[c], errors='coerce').fillna(0).astype(np.float64)
            x[f'{c}_sum'] = v
            x[f'{c}_sq'] = v * v
            x[f'{c}_max'] = v
        for c, levels in CAT_NET.items():
            s = d[c].astype(str).str.strip()
            for lv in levels:
                x[f'{c}={lv}'] = (s == lv).astype(np.int32)
        x['dns_err'] = (pd.to_numeric(d['dns_rcode'], errors='coerce').fillna(0) > 0).astype(np.int32)
        hs = pd.to_numeric(d['http_status_code'], errors='coerce').fillna(0)
        x['http_4xx5xx'] = (hs >= 400).astype(np.int32)
        x['weird'] = (d['weird_name'].astype(str).str.strip() != '-').astype(np.int32)
        x['ssl_est'] = (d['ssl_established'].astype(str).str.strip() == 'T').astype(np.int32)
        dp = pd.to_numeric(d['dst_port'], errors='coerce').fillna(-1)
        x['dst_port_lt1024'] = ((dp >= 0) & (dp < 1024)).astype(np.int32)
        agg = {c: ('max' if c.endswith('_max') else 'sum') for c in x.columns if c != 'm'}
        sums.append(x.groupby('m').agg(agg))
        # distinct counts need (minute, value) pairs; the values themselves are not kept as features
        uniq.append(pd.DataFrame({'m': d['m'], 'src': d['src_ip'].astype(str), 'dst': d['dst_ip'].astype(str),
                                  'dport': dp.astype(np.int64), 'sport': pd.to_numeric(d['src_port'], errors='coerce').fillna(-1).astype(np.int64)}))
        labs.append(type_counts(d['m'].values, d['type'].astype(str).str.strip().str.lower().values, 'net'))
        print('  network', os.path.basename(f), len(d), flush=True)
        uniq[-1] = uniq[-1].drop_duplicates()
    S = pd.concat(sums).groupby(level=0).agg({c: ('max' if c.endswith('_max') else 'sum') for c in sums[0].columns})
    U = pd.concat(uniq)
    nun = U.groupby('m').agg(n_src=('src', 'nunique'), n_dst=('dst', 'nunique'), n_dport=('dport', 'nunique'), n_sport=('sport', 'nunique'))
    F = pd.DataFrame(index=S.index)
    n = S['n']
    F['n_flows'] = n
    for c in NUM_NET:
        mu = S[f'{c}_sum'] / n
        F[f'{c}_mean'] = mu
        F[f'{c}_std'] = np.sqrt(np.clip(S[f'{c}_sq'] / n - mu * mu, 0, None))
        F[f'{c}_max'] = S[f'{c}_max']
    for c in [k for k in S.columns if '=' in k] + ['dns_err', 'http_4xx5xx', 'weird', 'ssl_est', 'dst_port_lt1024']:
        F[f'frac_{c}'] = S[c] / n
    F = F.join(nun)
    for c in ['n_src', 'n_dst', 'n_dport', 'n_sport']:
        F[f'{c}_per_flow'] = F[c] / n
    L = pd.concat(labs).groupby(level=0).sum()
    return F.astype(np.float32), L


# ---------------------------------------------------------------- windows hosts
def windows():
    parts = []
    for f, tag in [('windows7_dataset.csv', 'w7'), ('windows10_dataset.csv', 'w10')]:
        d = strip_cols(pd.read_csv(os.path.join(ROOT, 'Processed_Windows_dataset', f), low_memory=False))
        m = (pd.to_numeric(d['ts'], errors='coerce') // WIN)
        d = d[m.notna()].copy(); d['m'] = m[m.notna()].astype(np.int64)
        feats = [c for c in d.columns if c not in ('ts', 'label', 'type', 'm')]
        X = d[feats].apply(pd.to_numeric, errors='coerce')
        X = X.loc[:, X.notna().mean() > 0.9]
        X = X.loc[:, X.std() > 0]
        X.columns = [f'{tag}:{c}' for c in X.columns]
        X['m'] = d['m'].values
        g = X.groupby('m')
        A = g.mean()
        A[f'{tag}:n'] = g.size()
        parts.append(A)
        lab = type_counts(d['m'].values, d['type'].astype(str).str.strip().str.lower().values, tag)
        parts.append(lab)
        print('  windows', f, len(d), X.shape[1] - 1, 'numeric counters kept', flush=True)
    F = pd.concat(parts[0::2], axis=1)
    L = pd.concat(parts[1::2], axis=1).fillna(0)
    return F.astype(np.float32), L


# ---------------------------------------------------------------- linux hosts
LIN_NUM = {'process': ['TRUN', 'TSLPI', 'TSLPU', 'NICE', 'PRI', 'RTPR', 'CPUNR', 'EXC', 'CPU'],
           'memory': ['MINFLT', 'MAJFLT', 'VSTEXT', 'VSIZE', 'RSIZE', 'VGROW', 'RGROW', 'MEM'],
           'disk': ['RDDSK', 'WRDSK', 'WCANCL', 'DSK']}


def linux():
    parts, labs = [], []
    for f in sorted(glob.glob(os.path.join(ROOT, 'Processed_Linux_dataset', '*.csv'))):
        b = os.path.basename(f).lower()
        kind = 'process' if 'process' in b else 'memory' if 'memory' in b else 'disk'
        host = 'h1' if '1' in b else 'h2'
        d = strip_cols(pd.read_csv(f, low_memory=False))
        d.columns = [c.upper() if c not in ('ts', 'label', 'type') else c for c in d.columns]
        m = (pd.to_numeric(d['ts'], errors='coerce') // WIN)
        d = d[m.notna()].copy(); d['m'] = m[m.notna()].astype(np.int64)
        tag = f'{host}_{kind}'
        X = pd.DataFrame({'m': d['m']})
        for c in LIN_NUM[kind]:
            X[c] = pd.to_numeric(d[c], errors='coerce').fillna(0)
        if kind == 'process':
            st = d['STATE'].astype(str).str.strip()
            for s in ['S', 'R', 'E', 'Z', 'D', 'I']:
                X[f'state={s}'] = (st == s).astype(np.int32)
        g = X.groupby('m')
        A = pd.concat([g.mean().add_suffix('_mean'), g.max().add_suffix('_max')], axis=1)
        A['n_rows'] = g.size()
        A['n_pid'] = d.groupby('m')['PID'].nunique()
        A.columns = [f'{tag}:{c}' for c in A.columns]
        parts.append(A)
        labs.append(type_counts(d['m'].values, d['type'].astype(str).str.strip().str.lower().values, tag))
        print('  linux', os.path.basename(f), len(d), flush=True)
    F = pd.concat(parts, axis=1)
    L = pd.concat(labs, axis=1).fillna(0)
    return F.astype(np.float32), L


# ---------------------------------------------------------------- IoT devices
def iot():
    parts, labs = [], []
    for f in sorted(glob.glob(os.path.join(ROOT, 'Processed_IoT_dataset', '*.csv'))):
        dev = os.path.basename(f).replace('IoT_', '').replace('.csv', '').lower()
        d = strip_cols(pd.read_csv(f, low_memory=False, skipinitialspace=True))
        dt = pd.to_datetime(d['date'].astype(str).str.strip() + ' ' + d['time'].astype(str).str.strip(),
                            format='%d-%b-%y %H:%M:%S', errors='coerce')
        d = d[dt.notna()].copy()
        d['m'] = (dt[dt.notna()].astype('datetime64[s]').astype(np.int64) // WIN).values
        X = pd.DataFrame({'m': d['m']})
        for c in d.columns:
            if c in ('date', 'time', 'label', 'type', 'm'):
                continue
            v = pd.to_numeric(d[c], errors='coerce')
            if v.notna().mean() > 0.9:
                X[c] = v
            else:  # categorical state -> one-hot fractions
                s = d[c].astype(str).str.strip().str.lower()
                for lv in s.value_counts().index[:4]:
                    X[f'{c}={lv}'] = (s == lv).astype(np.int32)
        g = X.groupby('m')
        num = [c for c in X.columns if c != 'm' and '=' not in c]
        A = pd.concat([g.mean().add_suffix('_mean'), g[num].std().add_suffix('_std'), g[num].max().add_suffix('_max'),
                       g[num].min().add_suffix('_min')], axis=1)
        A['n_rows'] = g.size()
        A.columns = [f'{dev}:{c}' for c in A.columns]
        parts.append(A)
        labs.append(type_counts(d['m'].values, d['type'].astype(str).str.strip().str.lower().values, dev))
        print('  iot', dev, len(d), flush=True)
    F = pd.concat(parts, axis=1)
    L = pd.concat(labs, axis=1).fillna(0)
    return F.astype(np.float32), L


def main():
    os.makedirs(OUT, exist_ok=True)
    labels = []
    for name, fn in [('windows', windows), ('linux', linux), ('iot', iot), ('network', network)]:
        print(name, flush=True)
        F, L = fn()
        F.index.name = 'm'
        F.to_pickle(os.path.join(OUT, f'feat_{name}.pkl'))
        labels.append(L)
        print(f'  -> {name}: {F.shape[0]:,} minutes x {F.shape[1]} features', flush=True)
    lab = pd.concat(labels, axis=1).fillna(0).astype(np.int64)
    lab.index.name = 'm'
    lab.to_pickle(os.path.join(OUT, 'labels.pkl'))
    print('labels:', lab.shape)


if __name__ == '__main__':
    main()
