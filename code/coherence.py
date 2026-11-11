"""COVE: COherence-Verified Evidential fusion.

Trust in a telemetry source is decided from the *signals*, not from the class decisions:
for every pair of sources (a, b) a self-supervised critic estimates whether the two 60-s windows
were recorded at the same time (co-temporal) or not. The critic is trained without attack labels:
positives are the two sources' windows of the same minute, negatives pair a window with the other
source's window of a different minute (a random minute or a minute 10-180 min away). Its calibrated
log-likelihood ratio lambda_ab(t) = log p(z_a, z_b | aligned) / p(z_a, z_b | misaligned) feeds a
Page CUSUM per pair; a pair alarm means "these two sources no longer describe the same system".

The healthy set is the unique largest clique of the consistency graph (present sources, edges = pairs
without alarm); sources outside it are gated out of the fusion and flagged. When the largest clique is not
unique (e.g. every pair is broken, or two equally large coherent groups exist), the faulty set is not
identifiable from pairwise consistency (Proposition 1 of the paper); COVE then raises an integrity alarm,
keeps the incumbent healthy set if it is still consistent and otherwise falls back to decision-level
consensus trust (ReCAF gate).

The pair statistics never depend on the gating or fusion outputs, so a faulty source cannot drag a
consensus and get healthy sources excluded (no consensus capture).
"""
import itertools

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from evidential import Prep


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class CoherenceGraph:
    def __init__(self, n_sources, dim=16, seed=0, near=(10, 180), near_share=0.5, n_neg=2, max_iter=300):
        self.S, self.dim, self.seed, self.near, self.near_share, self.n_neg, self.max_iter = \
            n_sources, dim, seed, near, near_share, n_neg, max_iter
        self.pairs = list(itertools.combinations(range(n_sources), 2))

    # ------------------------------------------------------------ embeddings
    def fit_embed(self, X_list, use_fit):
        self.prep, self.pca = [], []
        for s, X in enumerate(X_list):
            Xs = X[use_fit[s]]
            p = Prep().fit(Xs)
            self.prep.append(p)
            self.pca.append(PCA(self.dim, random_state=self.seed).fit(p.transform(Xs)))
        return self

    def embed(self, X_list, sources=None):
        sources = range(len(X_list)) if sources is None else sources
        return [self.pca[s].transform(self.prep[s].transform(X)).astype(np.float32) for s, X in zip(sources, X_list)]

    # ------------------------------------------------------------ negative sampling
    def _negatives(self, rows, pool, minutes, rng):
        """For each row, a partner row of a different minute: near (10-180 min away) or random (> 5 min away)."""
        pm = minutes[pool]
        order = np.argsort(pm); pool, pm = pool[order], pm[order]
        out = np.empty(len(rows), int)
        for i, r in enumerate(rows):
            m = minutes[r]
            j = -1
            if rng.random() < self.near_share:
                lo1, hi1 = np.searchsorted(pm, [m + self.near[0], m + self.near[1] + 1])
                lo2, hi2 = np.searchsorted(pm, [m - self.near[1], m - self.near[0] + 1])
                n1, n2 = hi1 - lo1, hi2 - lo2
                if n1 + n2 > 0:
                    k = rng.integers(0, n1 + n2)
                    j = pool[lo1 + k] if k < n1 else pool[lo2 + k - n1]
            while j < 0 or abs(minutes[j] - m) <= 5:
                j = pool[rng.integers(0, len(pool))]
            out[i] = j
        return out

    def _pair_set(self, Z, a, b, rows, pool_a, pool_b, minutes, rng, n_neg):
        pos = np.hstack([Z[a][rows], Z[b][rows]])
        Xs, ts = [pos], [np.ones(len(rows))]
        for k in range(n_neg):
            if k % 2 == 0:   # b comes from another minute (b replayed)
                Xs.append(np.hstack([Z[a][rows], Z[b][self._negatives(rows, pool_b, minutes, rng)]]))
            else:            # a comes from another minute
                Xs.append(np.hstack([Z[a][self._negatives(rows, pool_a, minutes, rng)], Z[b][rows]]))
            ts.append(np.zeros(len(rows)))
        return np.vstack(Xs), np.concatenate(ts)

    # ------------------------------------------------------------ critics
    def fit(self, Z, use, minutes, fit_mask, cal_mask):
        """Z: list of (N, dim) embeddings; use: (S, N) presence; minutes: (N,) minute stamps.
        fit_mask: windows used to train the critics (training split, no labels used);
        cal_mask: windows used for Platt calibration (clean validation stream, no labels used)."""
        rng = np.random.default_rng(self.seed)
        self.critic, self.cal = {}, {}
        for a, b in self.pairs:
            both = use[a] & use[b]
            rows = np.where(fit_mask & both)[0]
            X, t = self._pair_set(Z, a, b, rows, np.where(fit_mask & use[a])[0], np.where(fit_mask & use[b])[0],
                                  minutes, rng, self.n_neg)
            clf = HistGradientBoostingClassifier(max_iter=self.max_iter, learning_rate=0.1, random_state=self.seed)
            self.critic[(a, b)] = clf.fit(X, t)
            rows_c = np.where(cal_mask & both)[0]
            Xc, tc = self._pair_set(Z, a, b, rows_c, np.where(cal_mask & use[a])[0], np.where(cal_mask & use[b])[0],
                                    minutes, rng, 1)  # balanced 1:1 -> calibrated logit = log-likelihood ratio
            lr = LogisticRegression().fit(_logit(clf.predict_proba(Xc)[:, 1])[:, None], tc)
            self.cal[(a, b)] = (float(lr.coef_[0, 0]), float(lr.intercept_[0]))
        return self

    def llr(self, Z, use, pairs_only=None):
        """(P, N) calibrated log-likelihood ratio aligned vs misaligned; NaN where a source of the pair is absent."""
        N = use.shape[1]
        L = np.full((len(self.pairs), N), np.nan)
        for p, (a, b) in enumerate(self.pairs):
            if pairs_only is not None and p not in pairs_only:
                continue
            m = use[a] & use[b]
            if m.any():
                w, c = self.cal[(a, b)]
                L[p, m] = w * _logit(self.critic[(a, b)].predict_proba(np.hstack([Z[a][m], Z[b][m]]))[:, 1]) + c
        return L

    def ranks(self, Z, use, n_ref=16, hist=256, gap=10, n_min=20, seed=0):
        """Conformal (rank) coherence statistic per pair and window, computed online.

        For window t the aligned score l_ab(z_a(t), z_b(t)) is ranked among reference scores in which one
        side is replaced by the same source's window from the recent past of the SAME stream
        (t' among the last `hist` observed windows, at least `gap` windows back): n_ref/2 references with
        b(t') and n_ref/2 with a(t'). r_ab(t) in [0, 1] is the share of references scoring below the aligned
        pair (ties count 1/2). When the two windows are co-temporal r is large; when one side is replayed,
        stuck or noisy it is exchangeable with the references and r ~ U(0, 1), whatever the drift of the
        critic's score level. Returns R (P, N) with NaN where the pair is unobserved or history is short."""
        rng = np.random.default_rng(seed)
        N = use.shape[1]
        R = np.full((len(self.pairs), N), np.nan)
        half = n_ref // 2
        for p, (a, b) in enumerate(self.pairs):
            obs = np.where(use[a] & use[b])[0]
            ts, refs = [], []
            for k, t in enumerate(obs):
                lo = max(0, k - hist)
                cand = obs[lo:max(lo, k - gap)]
                if len(cand) < n_min:
                    continue
                ts.append(t); refs.append(cand[rng.integers(0, len(cand), n_ref)])
            if not ts:
                continue
            ts = np.array(ts); refs = np.array(refs)
            s0 = self.score_pair(a, b, Z[a][ts], Z[b][ts])
            rb = refs[:, :half].ravel(); ra = refs[:, half:].ravel()
            sb = self.score_pair(a, b, np.repeat(Z[a][ts], half, 0), Z[b][rb]).reshape(len(ts), half)
            sa = self.score_pair(a, b, Z[a][ra], np.repeat(Z[b][ts], n_ref - half, 0)).reshape(len(ts), n_ref - half)
            sr = np.hstack([sb, sa])
            R[p, ts] = ((sr < s0[:, None]).sum(1) + 0.5 * (sr == s0[:, None]).sum(1)) / n_ref
        return R

    def score_pair(self, a, b, za, zb):
        w, c = self.cal[(a, b)]
        return w * _logit(self.critic[(a, b)].predict_proba(np.hstack([za, zb]))[:, 1]) + c


def pair_cusum(L, kappa=0.0, h=8.0):
    """Page CUSUM on -LLR per pair: C <- max(0, C - lambda - kappa); alarm while C > h, held until C returns to 0.
    Windows where a pair is not observed leave C unchanged. Returns statistics and alarms, both (P, N)."""
    P, N = L.shape
    C = np.zeros(P); alarm = np.zeros(P, bool)
    Cs = np.zeros((P, N)); A = np.zeros((P, N), bool)
    for t in range(N):
        obs = ~np.isnan(L[:, t])
        C[obs] = np.maximum(0.0, C[obs] - L[obs, t] - kappa)
        alarm = np.where(C > h, True, np.where(C <= 0, False, alarm))
        Cs[:, t] = C; A[:, t] = alarm
    return Cs, A


def identify(use, A, Cs, pairs):
    """Healthy set per window = unique largest clique of the consistency graph over present sources.

    Returns keep (S, N) bool, identifiable (N,) bool, integrity alarm (N,) bool (some observed pair in alarm).
    Ties: the incumbent healthy set (previous window) wins if it is still a clique; otherwise not identifiable,
    and keep is all-False for the window (the caller applies its fallback)."""
    S, N = use.shape
    pidx = {pr: i for i, pr in enumerate(pairs)}
    keep = np.zeros((S, N), bool); ident = np.zeros(N, bool); integ = np.zeros(N, bool)
    prev = None
    for t in range(N):
        pres = [s for s in range(S) if use[s, t]]
        broken = {pr for pr in pairs if A[pidx[pr], t] and use[pr[0], t] and use[pr[1], t]}
        integ[t] = bool(broken)
        if len(pres) <= 1:
            keep[pres, t] = True; ident[t] = True; prev = set(pres); continue
        best, best_sets = 0, []
        for k in range(len(pres), 0, -1):
            for T in itertools.combinations(pres, k):
                if all(pr not in broken for pr in itertools.combinations(T, 2)):
                    best_sets.append(set(T))
            if best_sets:
                best = k
                break
        chosen = None
        if len(best_sets) == 1 and best >= 2:
            chosen = best_sets[0]
        elif prev is not None and len(prev) >= 2 and prev <= set(pres) and \
                all(pr not in broken for pr in itertools.combinations(sorted(prev), 2)) and len(prev) >= best:
            chosen = prev  # incumbent still consistent and as large as any alternative
        if chosen is not None:
            keep[list(chosen), t] = True; ident[t] = True; prev = chosen
    return keep, ident, integ


def cove_gate(use, keep, ident, H, health_min, fallback_G=None):
    """Final gate: coherence-healthy (or fallback gate when not identifiable) and input health >= health_min.
    Never fuses nothing: if every present source is gated, keep the one with the best input health."""
    S, N = use.shape
    G = np.where(ident[None, :], keep, fallback_G if fallback_G is not None else use).astype(bool)
    G &= (H >= health_min) & use
    empty = use.any(0) & ~G.any(0)
    for t in np.where(empty)[0]:
        cand = np.where(use[:, t])[0]
        G[cand[np.argmax(H[cand, t])], t] = True
    return G


def fuse(E, G, W=None, mode='product'):
    """Gated fusion of evidence E (S, N, K). mode='product': log-linear pooling of projected opinions;
    mode='evidence': (weighted) evidence sum, i.e. cumulative belief fusion."""
    S, N, K = E.shape
    W = np.ones((S, K)) if W is None else W
    g = G.astype(float)[:, :, None]
    if mode == 'evidence':
        e = (E * W[:, None, :] * g).sum(0)
        return (e + 1) / (e + 1).sum(1, keepdims=True)
    Ps = (E + 1.0) / (E + 1.0).sum(2, keepdims=True)
    z = (np.log(Ps) * W[:, None, :] * g).sum(0)
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


# ------------------------------------------------------------ robust-fusion baselines on the same opinions
def tmc_fuse(E, use):
    """Trusted multi-view classification (Han et al., TPAMI 2023): reduced Dempster combination of
    subjective-logic opinions, applied over the present sources. Returns belief-based class scores."""
    S, N, K = E.shape
    alpha = E + 1.0; Ssum = alpha.sum(2, keepdims=True)
    B = E / Ssum; U = (K / Ssum)[..., 0]
    b = np.zeros((N, K)); u = np.ones(N)
    for s in range(S):
        m = use[s]
        b1, u1, b2, u2 = b[m], u[m], B[s, m], U[s, m]
        conflict = b1.sum(1) * b2.sum(1) - (b1 * b2).sum(1)
        den = np.clip(1 - conflict, 1e-9, None)
        b[m] = (b1 * b2 + b1 * u2[:, None] + b2 * u1[:, None]) / den[:, None]
        u[m] = u1 * u2 / den
    return b + u[:, None] / K


def median_fuse(Pp, use):
    """Coordinate-wise median of projected probabilities over present sources (Byzantine-robust aggregation)."""
    X = np.where(use[:, :, None], Pp, np.nan)
    M = np.nanmedian(X, axis=0)
    return M / M.sum(1, keepdims=True)


def credibility_fuse(Pp, use):
    """Conflict-aware averaging (Murphy, 2000, with similarity-based credibility weights): each source is weighted
    by its average similarity (1 - total-variation distance) to the other present sources; combining the weighted
    average n-1 times with Dempster's rule does not change its arg max for Bayesian masses."""
    S, N, K = Pp.shape
    sim = np.zeros((S, N))
    for a in range(S):
        for b in range(S):
            if a != b:
                d = 0.5 * np.abs(Pp[a] - Pp[b]).sum(1)
                sim[a] += np.where(use[a] & use[b], 1 - d, 0)
    w = sim * use
    w = np.where(w.sum(0, keepdims=True) > 0, w, use.astype(float))
    w = w / w.sum(0, keepdims=True)
    return (Pp * w[:, :, None]).sum(0)
