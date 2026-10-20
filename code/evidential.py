"""Per-source evidential classifiers (Sensoy et al., NeurIPS 2018) producing subjective-logic opinions.

For each window a source returns Dirichlet evidence e >= 0 over K classes:
  alpha = e + 1, S = sum(alpha), belief b = e / S, uncertainty u = K / S, projected prob p = alpha / S.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Prep:
    """Signed-log transform, train-set standardisation, NaN -> 0 (= the train mean)."""

    def fit(self, X):
        Z = np.sign(X) * np.log1p(np.abs(X))
        self.mu = np.nanmean(Z, 0)
        self.sd = np.nanstd(Z, 0)
        self.sd[~np.isfinite(self.sd) | (self.sd < 1e-6)] = 1.0
        self.mu[~np.isfinite(self.mu)] = 0.0
        return self

    def transform(self, X):
        Z = (np.sign(X) * np.log1p(np.abs(X)) - self.mu) / self.sd
        return np.clip(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), -10, 10).astype(np.float32)


class EDLNet(nn.Module):
    def __init__(self, d, k, h=128, p=0.2):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, k))

    def forward(self, x):
        return F.softplus(self.f(x))  # evidence


def kl_to_uniform(alpha):
    k = alpha.shape[1]
    s = alpha.sum(1, keepdim=True)
    ones = torch.ones_like(alpha)
    t1 = torch.lgamma(s) - torch.lgamma(alpha).sum(1, keepdim=True) - torch.lgamma(torch.tensor(float(k)))
    t2 = ((alpha - ones) * (torch.digamma(alpha) - torch.digamma(s))).sum(1, keepdim=True)
    return (t1 + t2).squeeze(1)


def edl_loss(evidence, y, k, epoch, anneal=10, w=None):
    alpha = evidence + 1
    s = alpha.sum(1, keepdim=True)
    yo = F.one_hot(y, k).float()
    p = alpha / s
    mse = ((yo - p) ** 2 + p * (1 - p) / (s + 1)).sum(1)
    alpha_t = yo + (1 - yo) * alpha  # remove evidence of the true class before the KL term
    reg = min(1.0, epoch / anneal) * kl_to_uniform(alpha_t)
    loss = mse + reg
    if w is not None:
        loss = loss * w
    return loss.mean()


class EvidentialSource:
    def __init__(self, k, seed=0, epochs=60, lr=1e-3, batch=256, hidden=128):
        self.k, self.seed, self.epochs, self.lr, self.batch, self.hidden = k, seed, epochs, lr, batch, hidden

    def fit(self, X, y):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.prep = Prep().fit(X)
        Z = torch.from_numpy(self.prep.transform(X)); Y = torch.from_numpy(y.astype(np.int64))
        cnt = np.bincount(y, minlength=self.k).astype(float)
        cw = np.where(cnt > 0, len(y) / (self.k * np.maximum(cnt, 1)), 0.0)
        W = torch.from_numpy(cw[y].astype(np.float32))
        self.net = EDLNet(Z.shape[1], self.k, self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        n = len(Y)
        for ep in range(1, self.epochs + 1):
            self.net.train()
            perm = torch.randperm(n)
            for i in range(0, n, self.batch):
                b = perm[i:i + self.batch]
                loss = edl_loss(self.net(Z[b]), Y[b], self.k, ep, w=W[b])
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def evidence(self, X):
        self.net.eval()
        return self.net(torch.from_numpy(self.prep.transform(X))).numpy().astype(np.float64)


class EnsembleDirichletSource:
    """Model-agnostic opinions: a bootstrap ensemble of gradient-boosted trees, moment-matched to a Dirichlet.

    For ensemble mean p and variance v per class, a Dirichlet with mean p has Var_k = p_k(1-p_k)/(S+1),
    so the precision is S = mean_k[p_k(1-p_k)/v_k] - 1, and the evidence is e = p*S - 1 (clipped at 0).
    Disagreement between members (large v) gives small S, i.e. high uncertainty u = K/S.
    """

    def __init__(self, k, seed=0, members=5, s_max=1e4):
        self.k, self.seed, self.members, self.s_max = k, seed, members, s_max

    def fit(self, X, y):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.utils.class_weight import compute_sample_weight
        rng = np.random.default_rng(self.seed)
        self.models = []
        for i in range(self.members):
            idx = rng.integers(0, len(y), len(y))
            m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=self.seed + i)
            m.fit(X[idx], y[idx], sample_weight=compute_sample_weight('balanced', y[idx]))
            self.models.append(m)
        return self

    def member_probs(self, X):
        out = np.zeros((self.members, len(X), self.k))
        for i, m in enumerate(self.models):
            out[i][:, m.classes_] = m.predict_proba(X)
        return out

    def evidence(self, X):
        P = self.member_probs(X)
        p = np.clip(P.mean(0), 1e-4, 1)
        p = p / p.sum(1, keepdims=True)
        v = P.var(0) + 1e-6
        s = np.clip(np.mean(p * (1 - p) / v, axis=1) - 1, self.k, self.s_max)
        return np.clip(p * s[:, None] - 1.0, 0, None)


class BoostedEvidentialSource:
    """Evidential head on top of gradient-boosted trees.

    Inputs to the evidential MLP are the source features plus log-probabilities from a
    HistGradientBoosting model. On the training set those probabilities are out-of-fold
    (stratified folds inside the training split), so the head does not learn from over-confident
    in-sample tree outputs. Stratification matters: attack types are day-specific, so contiguous
    time-block folds would hide whole classes from the fold models. Validation/test splits stay
    separated by the time gap in `common.chrono_split`. Trees supply discrimination; the head supplies evidence.
    """

    def __init__(self, k, seed=0, folds=5, **edl_kw):
        self.k, self.seed, self.folds, self.edl_kw = k, seed, folds, edl_kw

    def _gbt(self, X, y, seed):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.utils.class_weight import compute_sample_weight
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
        return m.fit(X, y, sample_weight=compute_sample_weight('balanced', y))

    def _proba(self, m, X):
        P = np.full((len(X), self.k), 1e-4)
        P[:, m.classes_] = np.clip(m.predict_proba(X), 1e-4, 1)
        return np.log(P / P.sum(1, keepdims=True))

    def fit(self, X, y, order=None):
        from sklearn.model_selection import StratifiedKFold
        oof = np.zeros((len(y), self.k))
        skf = StratifiedKFold(self.folds, shuffle=True, random_state=self.seed)
        for i, (rest, b) in enumerate(skf.split(X, y)):
            oof[b] = self._proba(self._gbt(X[rest], y[rest], self.seed + i), X[b])
        self.gbt = self._gbt(X, y, self.seed)
        self.head = EvidentialSource(self.k, seed=self.seed, **self.edl_kw).fit(np.hstack([X, oof]), y)
        return self

    def evidence(self, X):
        return self.head.evidence(np.hstack([X, self._proba(self.gbt, X)]))


def opinion(e):
    alpha = e + 1.0
    s = alpha.sum(1, keepdims=True)
    return e / s, (e.shape[1] / s).ravel(), alpha / s  # belief, uncertainty, projected probability
