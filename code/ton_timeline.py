"""Step 1a: attack timelines per TON_IoT source, used to check that the sources share one clock.

Network/Windows/Linux carry a Unix `ts`; IoT carries local `date`/`time` without a zone.
For each source we record (ts, label, type) only, then compare when each attack type occurs.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), '..', 'datasets', 'TON_IoT', 'Processed', 'Processed_datasets')
OUT = os.path.join(os.path.dirname(__file__), '..', 'work', 'ton')


def norm_cols(df):
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def load_epoch_source(pattern):
    parts = []
    for f in sorted(glob.glob(os.path.join(ROOT, pattern))):
        cols = norm_cols(pd.read_csv(f, nrows=0)).columns
        use = [c for c in ('ts', 'label', 'type') if c in cols]
        df = norm_cols(pd.read_csv(f, usecols=lambda c: c.strip().lower() in use, low_memory=False))
        df['ts'] = pd.to_numeric(df['ts'], errors='coerce')
        df['type'] = df['type'].astype(str).str.strip().str.lower()
        df['file'] = os.path.basename(f)
        parts.append(df.dropna(subset=['ts']))
        print('  read', os.path.basename(f), len(df), flush=True)
    return pd.concat(parts, ignore_index=True)


def load_iot():
    parts = []
    for f in sorted(glob.glob(os.path.join(ROOT, 'Processed_IoT_dataset', '*.csv'))):
        df = norm_cols(pd.read_csv(f, low_memory=False, skipinitialspace=True))
        dt = pd.to_datetime(df['date'].astype(str).str.strip() + ' ' + df['time'].astype(str).str.strip(),
                            format='%d-%b-%y %H:%M:%S', errors='coerce')
        out = pd.DataFrame({'local': dt, 'label': df['label'],
                            'type': df['type'].astype(str).str.strip().str.lower(),
                            'file': os.path.basename(f)})
        parts.append(out.dropna(subset=['local']))
        print('  read', os.path.basename(f), len(out), flush=True)
    return pd.concat(parts, ignore_index=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    src = {}
    for name, pat in [('windows', 'Processed_Windows_dataset/*.csv'), ('linux', 'Processed_Linux_dataset/*.csv'),
                      ('network', 'Processed_Network_dataset/*.csv')]:
        print(name, flush=True)
        src[name] = load_epoch_source(pat)
    print('iot', flush=True)
    iot = load_iot()
    for k, v in src.items():
        v.to_pickle(os.path.join(OUT, f'timeline_{k}.pkl'))
    iot.to_pickle(os.path.join(OUT, 'timeline_iot.pkl'))

    # attack-type time spans, in UTC for epoch sources and naive local for IoT
    rows = []
    for k, v in src.items():
        t = pd.to_datetime(v['ts'], unit='s', utc=True)
        for typ, g in v.assign(t=t).groupby('type'):
            rows.append((k, typ, len(g), g['t'].min(), g['t'].max()))
    for typ, g in iot.groupby('type'):
        rows.append(('iot(local)', typ, len(g), g['local'].min(), g['local'].max()))
    tab = pd.DataFrame(rows, columns=['source', 'type', 'n', 'start', 'end']).sort_values(['type', 'source'])
    pd.set_option('display.width', 200)
    print(tab.to_string(index=False))

    # best clock offset for IoT: minute-level attack indicator vs network, scanned over -14h..+14h
    net = src['network']
    nmin = (pd.to_datetime(net['ts'], unit='s', utc=True).dt.tz_localize(None).dt.floor('min'))
    nat = net.assign(m=nmin).groupby('m')['label'].max()
    imin = iot['local'].dt.floor('min')
    iat = iot.assign(m=imin).groupby('m')['label'].max()
    best = []
    for h in np.arange(-14, 14.25, 0.25):
        shifted = iat.copy(); shifted.index = shifted.index - pd.Timedelta(hours=float(h))
        j = pd.concat([nat.rename('n'), shifted.rename('i')], axis=1, join='inner')
        if len(j) < 200:
            continue
        agree = (j['n'] == j['i']).mean()
        both = ((j['n'] == 1) & (j['i'] == 1)).sum() / max(1, ((j['n'] == 1) | (j['i'] == 1)).sum())
        best.append((h, len(j), round(agree, 4), round(both, 4)))
    best.sort(key=lambda x: -x[3])
    print('\nIoT local -> UTC offset candidates (hours, overlap minutes, agreement, attack-Jaccard):')
    for b in best[:8]:
        print(' ', b)


if __name__ == '__main__':
    sys.exit(main())
