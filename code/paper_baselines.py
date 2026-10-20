"""Re-implementations of the six comparison papers on the TON_IoT window data.

Each method is trained on the same training split, tuned only on the validation split and given either
network-only input (as in the original papers) or all sources concatenated with presence flags.
They are faithful to each paper's architecture at the level described in the paper; dataset-specific
pre-processing of the originals (per-flow CSV features) is replaced by our window features.

B1 Gao et al. 2026, IEEE IoT-J      local binary detector + entropy-based trust + global multi-class model
B2 Alotaibi et al. 2027, Ad Hoc Net KAN-LSTM over a sequence of windows (B-spline KAN head)
B3 Ridoy & Biswas 2026, IEEE TNSM   autoencoder + isolation-forest score fusion (0.7/0.3) gate + FFNN classifier
B4 Yang et al. 2025, IEEE TCOMM     AutoML: model family selection + random hyper-parameter search on validation
B5 Akhi et al. 2026, IEEE OJ-COMS   lightweight dilated temporal convolutional network (int8 dynamic quantisation)
B6 Jamshidi et al. 2025, JNCA       self-adaptive IDS: Q-learning agent switches between a light and a heavy detector
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils.class_weight import compute_sample_weight

from evidential import Prep


def mf1(y, p):
    return f1_score(y, p, average='macro', labels=np.unique(y))


def class_weights(y, k):
    c = np.bincount(y, minlength=k).astype(float)
    return torch.tensor(np.where(c > 0, len(y) / (k * np.maximum(c, 1)), 0.0), dtype=torch.float32)


def train_torch(net, Xtr, ytr, k, epochs=60, lr=1e-3, batch=256, seed=0, loss='ce'):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    X = torch.from_numpy(Xtr); Y = torch.from_numpy(ytr.astype(np.int64))
    w = class_weights(ytr, k) if loss == 'ce' else None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Y))
        for i in range(0, len(Y), batch):
            b = perm[i:i + batch]
            out = net(X[b])
            l = F.cross_entropy(out, Y[b], weight=w) if loss == 'ce' else F.mse_loss(out, X[b])
            opt.zero_grad(); l.backward(); opt.step()
    return net


@torch.no_grad()
def predict_proba(net, X):
    net.eval()
    return torch.softmax(net(torch.from_numpy(X)), 1).numpy()


def mlp(d, k, h=128, p=0.2):
    return nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, k))


# ------------------------------------------------------------------ B1 Gao et al. (local-global hierarchical IDS)
class GaoLocalGlobal:
    def fit(self, Xtr, ytr, Xva, yva, k, seed=0):
        self.k = k
        self.prep = Prep().fit(Xtr)
        Z = self.prep.transform(Xtr)
        self.local = train_torch(mlp(Z.shape[1], 2), Z, (ytr != 0).astype(int), 2, seed=seed)
        self.glob = train_torch(mlp(Z.shape[1], k, h=256), Z, ytr, k, seed=seed + 1)
        Pl, Pg = self._parts(Xva)
        best = (-1, 0.5)
        for th in np.linspace(0.05, 1.0, 20):  # ACTA: normalised entropy threshold for uploading to the global model
            f = mf1(yva, self._decide(Pl, Pg, th))
            if f > best[0]:
                best = (f, th)
        self.th = best[1]
        return self

    def _parts(self, X):
        Z = self.prep.transform(X)
        return predict_proba(self.local, Z), predict_proba(self.glob, Z)

    def _decide(self, Pl, Pg, th):
        ent = -(Pl * np.log(Pl + 1e-9)).sum(1) / np.log(2)
        local_normal = (Pl[:, 0] > 0.5) & (ent < th)
        return np.where(local_normal, 0, Pg.argmax(1))

    def predict(self, X):
        Pl, Pg = self._parts(X)
        return self._decide(Pl, Pg, self.th)


# ------------------------------------------------------------------ B2 Alotaibi et al. (KAN-LSTM)
class KANLinear(nn.Module):
    """KAN layer: SiLU base path + learnable cubic B-spline functions on a fixed grid (efficient-KAN formulation)."""

    def __init__(self, din, dout, grid=5, order=3, lo=-3.0, hi=3.0):
        super().__init__()
        h = (hi - lo) / grid
        g = torch.arange(-order, grid + order + 1, dtype=torch.float32) * h + lo
        self.register_buffer('grid', g.expand(din, -1).contiguous())
        self.order = order
        self.base = nn.Linear(din, dout)
        self.spline = nn.Parameter(torch.randn(dout, din, grid + order) * 0.1)

    def bsplines(self, x):
        g = self.grid; x = x.unsqueeze(-1)
        b = ((x >= g[:, :-1]) & (x < g[:, 1:])).float()
        for k in range(1, self.order + 1):
            b = (x - g[:, :-(k + 1)]) / (g[:, k:-1] - g[:, :-(k + 1)]) * b[..., :-1] + \
                (g[:, k + 1:] - x) / (g[:, k + 1:] - g[:, 1:-k]) * b[..., 1:]
        return b

    def forward(self, x):
        return self.base(F.silu(x)) + torch.einsum('bik,oik->bo', self.bsplines(x.clamp(-3, 3)), self.spline)


class KANLSTMNet(nn.Module):
    def __init__(self, d, k, h=64):
        super().__init__()
        self.lstm = nn.LSTM(d, h, batch_first=True)
        self.kan1 = KANLinear(h, 32)
        self.kan2 = KANLinear(32, k)

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.kan2(self.kan1(torch.tanh(o[:, -1])))


class SeqModel:
    """Shared wrapper for sequence models (B2, B5); X is (N, L, d)."""

    def __init__(self, builder, epochs=40):
        self.builder, self.epochs = builder, epochs

    def fit(self, Xtr, ytr, Xva, yva, k, seed=0):
        n, L, d = Xtr.shape
        self.prep = Prep().fit(Xtr.reshape(-1, d))
        Z = self.prep.transform(Xtr.reshape(-1, d)).reshape(n, L, d)
        torch.manual_seed(seed)
        self.net = train_torch(self.builder(d, k), Z, ytr, k, epochs=self.epochs, seed=seed)
        return self

    def proba(self, X):
        n, L, d = X.shape
        return predict_proba(self.net, self.prep.transform(X.reshape(-1, d)).reshape(n, L, d))

    def predict(self, X):
        return self.proba(X).argmax(1)


# ------------------------------------------------------------------ B3 Ridoy & Biswas (AE + iForest gate, FFNN)
class RidoyHybrid:
    def fit(self, Xtr, ytr, Xva, yva, k, seed=0):
        self.prep = Prep().fit(Xtr)
        Z = self.prep.transform(Xtr); Zn = Z[ytr == 0]
        d = Z.shape[1]
        self.ae = train_torch(nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 64), nn.ReLU(),
                                            nn.Linear(64, d)), Zn, np.zeros(len(Zn), int), d, loss='mse', seed=seed)
        self.iforest = IsolationForest(n_estimators=200, contamination=0.2, random_state=seed).fit(Zn)
        sa, si = self._raw(Z[ytr == 0])
        self.sa_rng = (np.percentile(sa, 1), np.percentile(sa, 99)); self.si_rng = (np.percentile(si, 1), np.percentile(si, 99))
        self.ffnn = train_torch(mlp(d, k), Z, ytr, k, seed=seed + 1)
        s_va = self._score(self.prep.transform(Xva)); P_va = predict_proba(self.ffnn, self.prep.transform(Xva))
        best = (-1, 0.15)
        for tau in np.linspace(0.05, 0.95, 19):  # threshold chosen on validation, as in the paper
            f = mf1(yva, self._decide(s_va, P_va, tau))
            if f > best[0]:
                best = (f, tau)
        self.tau = best[1]
        return self

    @torch.no_grad()
    def _raw(self, Z):
        self.ae.eval()
        rec = ((self.ae(torch.from_numpy(Z)).numpy() - Z) ** 2).mean(1)
        return rec, -self.iforest.score_samples(Z)

    def _score(self, Z):
        sa, si = self._raw(Z)
        n = lambda v, r: np.clip((v - r[0]) / max(r[1] - r[0], 1e-9), 0, 1)
        return 0.7 * n(sa, self.sa_rng) + 0.3 * n(si, self.si_rng)

    def _decide(self, s, P, tau):
        Pa = P.copy(); Pa[:, 0] = 0
        return np.where(s < tau, P.argmax(1), Pa.argmax(1))

    def predict(self, X):
        Z = self.prep.transform(X)
        return self._decide(self._score(Z), predict_proba(self.ffnn, Z), self.tau)


# ------------------------------------------------------------------ B4 Yang et al. (AutoML model selection + HPO)
class YangAutoML:
    def fit(self, Xtr, ytr, Xva, yva, k, seed=0, n_trials=16):
        rng = np.random.default_rng(seed)
        self.prep = Prep().fit(Xtr)
        Ztr, Zva = self.prep.transform(Xtr), self.prep.transform(Xva)
        sw = compute_sample_weight('balanced', ytr)
        space = [
            lambda: ('HGB', HistGradientBoostingClassifier(max_iter=int(rng.choice([100, 200, 400])), learning_rate=float(rng.choice([0.03, 0.1, 0.2])),
                                                          max_leaf_nodes=int(rng.choice([15, 31, 63])), random_state=seed), True),
            lambda: ('RF', RandomForestClassifier(n_estimators=int(rng.choice([100, 300])), max_depth=rng.choice([None, 20]),
                                                  class_weight='balanced', n_jobs=2, random_state=seed), False),
            lambda: ('ET', ExtraTreesClassifier(n_estimators=int(rng.choice([100, 300])), class_weight='balanced', n_jobs=2, random_state=seed), False),
            lambda: ('kNN', KNeighborsClassifier(n_neighbors=int(rng.choice([3, 5, 9]))), None),
            lambda: ('LR', LogisticRegression(C=float(rng.choice([0.1, 1, 10])), max_iter=2000, class_weight='balanced'), False),
        ]
        best = (-1, None, None)
        for t in range(n_trials):
            name, m, use_sw = space[t % len(space)]()
            m.fit(Ztr, ytr, sample_weight=sw) if use_sw else m.fit(Ztr, ytr)
            f = mf1(yva, m.predict(Zva))
            if f > best[0]:
                best = (f, name, m)
        self.val_f1, self.choice, self.model = best
        return self

    def predict(self, X):
        return self.model.predict(self.prep.transform(X))


# ------------------------------------------------------------------ B5 Akhi et al. (lightweight TCN)
class TCNNet(nn.Module):
    def __init__(self, d, k, ch=32, levels=3):
        super().__init__()
        layers, cin = [], d
        for i in range(levels):
            dil = 2 ** i
            layers += [nn.Conv1d(cin, ch, 3, padding=2 * dil, dilation=dil), nn.ReLU(), nn.Dropout(0.1)]
            cin = ch
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(ch, k)

    def forward(self, x):          # x: (N, L, d) -> conv over time
        h = self.tcn(x.transpose(1, 2))
        return self.head(h[:, :, x.shape[1] - 1])  # causal read-out at the last time step


def quantise(seq_model):
    """Post-training dynamic int8 quantisation of the linear layers (edge deployment as in B5)."""
    seq_model.net = torch.ao.quantization.quantize_dynamic(seq_model.net, {nn.Linear}, dtype=torch.qint8)
    return seq_model


# ------------------------------------------------------------------ B6 Jamshidi et al. (self-adaptive DRL IDS)
class JamshidiSelfAdaptive:
    """Q-learning agent (MAPE-K loop) that chooses per window between a light detector (logistic regression)
    and a heavy detector (gradient boosting). State: discretised confidence of the light detector and
    recent alert rate; reward: +1 correct / -1 wrong minus lambda x relative energy (inference cost)."""

    def fit(self, Xtr, ytr, Xva, yva, k, seed=0, lam=0.1, episodes=20):
        self.k = k
        self.prep = Prep().fit(Xtr)
        Ztr, Zva = self.prep.transform(Xtr), self.prep.transform(Xva)
        self.light = LogisticRegression(max_iter=2000, class_weight='balanced').fit(Ztr, ytr)
        self.heavy = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(Ztr, ytr, sample_weight=compute_sample_weight('balanced', ytr))
        t0 = time.perf_counter(); self.light.predict_proba(Zva); tl = time.perf_counter() - t0
        t0 = time.perf_counter(); self.heavy.predict_proba(Zva); th = time.perf_counter() - t0
        self.cost = np.array([1.0, th / max(tl, 1e-9)])
        self.Q = np.zeros((5, 3, 2))
        rng = np.random.default_rng(seed)
        Pl = self._full(self.light, Zva); Ph = self._full(self.heavy, Zva)
        for ep in range(episodes):
            eps = max(0.05, 1 - ep / (episodes * 0.7)); rate = 0.0
            for i in range(len(yva)):
                s = self._state(Pl[i], rate)
                a = rng.integers(2) if rng.random() < eps else int(self.Q[s].argmax())
                pred = (Pl if a == 0 else Ph)[i].argmax()
                r = (1.0 if pred == yva[i] else -1.0) - lam * self.cost[a] / self.cost.max()
                self.Q[s][a] += 0.1 * (r - self.Q[s][a])
                rate = 0.9 * rate + 0.1 * float(pred != 0)
        return self

    def _full(self, m, Z):
        P = np.zeros((len(Z), self.k)); P[:, m.classes_] = m.predict_proba(Z); return P

    @staticmethod
    def _state(p, rate):
        return (min(int(p.max() * 5), 4), min(int(rate * 3), 2))

    def predict(self, X, return_actions=False):
        Z = self.prep.transform(X)
        Pl, Ph = self._full(self.light, Z), self._full(self.heavy, Z)
        out, acts, rate = np.zeros(len(Z), int), np.zeros(len(Z), int), 0.0
        for i in range(len(Z)):
            a = int(self.Q[self._state(Pl[i], rate)].argmax())
            out[i] = (Pl if a == 0 else Ph)[i].argmax(); acts[i] = a
            rate = 0.9 * rate + 0.1 * float(out[i] != 0)
        return (out, acts) if return_actions else out
