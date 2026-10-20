"""ReCAF: Reliability- and Cost-Aware evidential Fusion.

Each source s gives Dirichlet evidence e_s (K classes) per window. Fusion is cumulative belief
fusion (evidence addition) after discounting each source by a reliability r_s(t) in [0, 1]:

    e_fused = sum_s r_s(t) * e_s

r_s(t) = agreement_s(t)^gamma * health_s(t), where
  agreement_s(t): exponential moving average of whether source s agrees with the leave-one-out
                  consensus of the other sources (unsupervised, updated online on the test stream);
  health_s(t):    input checks - share of features far outside the training range and share of
                  features frozen at their previous value (stuck sensor).
A source whose reliability falls below `fault_thr` is flagged as faulty for that window, which
separates "this source is broken or tampered" from "the system is under attack".

Sequential acquisition: sources are queried in increasing cost order and querying stops once the
fused uncertainty u = K / sum(alpha) drops below `tau`.
"""
import numpy as np


def learn_class_weights(E, use, y, epochs=300, lr=0.05, drop=0.3, l2=1e-2, seed=0):
    """Learn non-negative class-wise source weights W (S, K) on held-out (validation) evidence.

    Fused evidence e = sum_s W[s] * e_s over present sources; loss = cross-entropy of the projected
    Dirichlet mean (e + 1) / S plus an L2 pull towards W = 1. Random source drop-out during fitting makes
    the weights valid when a source is missing or switched off by the fault gate.
    """
    import torch
    torch.manual_seed(seed)
    S, N, K = E.shape
    Et = torch.tensor(E, dtype=torch.float32)
    Ut = torch.tensor(use, dtype=torch.float32)
    Y = torch.tensor(y, dtype=torch.long)
    cnt = np.bincount(y, minlength=K).astype(float)
    cw = torch.tensor(np.where(cnt > 0, N / (K * np.maximum(cnt, 1)), 0.0), dtype=torch.float32)
    raw = torch.zeros(S, K, requires_grad=True)  # W = softplus(raw) / softplus(0) -> starts at 1
    opt = torch.optim.Adam([raw], lr=lr)
    base = torch.nn.functional.softplus(torch.tensor(0.0))
    for _ in range(epochs):
        W = torch.nn.functional.softplus(raw) / base
        keep = (torch.rand(S, N) > drop).float() * Ut
        keep = torch.where(keep.sum(0, keepdim=True) > 0, keep, Ut)  # never drop every source of a window
        e = (Et * W[:, None, :] * keep[:, :, None]).sum(0)
        p = (e + 1) / (e + 1).sum(1, keepdim=True)
        loss = torch.nn.functional.nll_loss(torch.log(p + 1e-9), Y, weight=cw) + l2 * ((W - 1) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return (torch.nn.functional.softplus(raw) / base).detach().numpy().astype(np.float64)


def fused_opinion(E, r, use):
    """E: (S, N, K) evidence, r: (S, N) reliability, use: (S, N) bool. Returns projected prob and uncertainty."""
    e = (E * (r * use)[:, :, None]).sum(0)
    alpha = e + 1.0
    s = alpha.sum(1)
    return alpha / s[:, None], E.shape[2] / s


class ReCAF:
    """normal_class: index of the benign class. With asymmetric=True a source that reports an attack
    while the confident consensus says benign keeps at least `novel_credit` agreement for that window,
    because an attack seen by one sensor only is complementary evidence, not a fault."""

    def __init__(self, k, lam=0.05, gamma=2.0, fault_thr=0.5, conf_u=0.5, r_floor=0.02,
                 normal_class=0, asymmetric=True, novel_credit=0.8):
        self.k, self.lam, self.gamma, self.fault_thr, self.conf_u, self.r_floor = k, lam, gamma, fault_thr, conf_u, r_floor
        self.normal_class, self.asymmetric, self.novel_credit = normal_class, asymmetric, novel_credit

    def _agree(self, e_s, c):
        """Soft agreement of a source (evidence e_s) with consensus class c: its projected probability of c."""
        p = (e_s + 1.0) / (e_s + 1.0).sum()
        g = p[c]
        if self.asymmetric and c == self.normal_class and p.argmax() != self.normal_class:
            g = max(g, self.novel_credit)
        return g

    def calibrate(self, E_val, use_val, class_cond=False, min_count=20):
        """Initial agreement rates measured on the validation stream (no labels needed).

        class_cond=True also stores a0c (S, K): the source's mean agreement given the class the confident
        leave-one-out consensus reports. A sensor that is structurally blind to some attack classes (a host
        log during a network scan) then is not accused of a fault for disagreeing on exactly those classes.
        Classes seen fewer than `min_count` times fall back to the overall rate.
        """
        self.a0 = self._agreement_rates(E_val, use_val)
        S, N, K = E_val.shape
        self.a0c = np.repeat(self.a0[:, None], K, axis=1)
        if class_cond:
            r = np.ones((S, N))
            for s in range(S):
                loo, ul = self._loo(E_val, use_val, s, r)
                ok = np.where(use_val[s] & (ul < self.conf_u))[0]
                g = np.array([self._agree(E_val[s, t], loo[t]) for t in ok])
                for c in range(K):
                    sel = loo[ok] == c
                    if sel.sum() >= min_count:
                        self.a0c[s, c] = g[sel].mean()
        return self

    def set_health_reference(self, Z_train_list, margin=1.0, frozen_q=None):
        """Per source: allowed range = training 0.5%-99.5% quantile range widened by `margin` x its width on each
        side, so slow natural drift of host counters (memory size, process counts) is not mistaken for a fault.

        frozen_q (e.g. 99.5): the frozen check starts at this percentile of the source's own training
        repeat share (share of features equal to the previous minute; rows must be time-ordered) instead of
        the fixed 0.5. Host logs whose counters repeat naturally are then not flagged as stuck.
        """
        self.ref, self.frozen0 = [], []
        for Z in Z_train_list:
            lo, hi = np.nanpercentile(Z, 0.5, axis=0), np.nanpercentile(Z, 99.5, axis=0)
            w = hi - lo
            self.ref.append((lo - margin * w, hi + margin * w, w > 0))
            f0 = 0.5
            if frozen_q is not None:
                Zv = Z[:, w > 0]
                n_obs = np.maximum((~np.isnan(Zv[1:])).sum(1), 1)
                same = (np.isclose(Zv[1:], Zv[:-1]) & ~np.isnan(Zv[1:])).sum(1) / n_obs
                f0 = float(np.clip(np.percentile(same, frozen_q), 0.5, 0.95))
            self.frozen0.append(f0)
        return self

    def health(self, X_list, use):
        """health_s(t) = 1 - max(out-of-range share, frozen share) for every source and window (time-ordered)."""
        S, N = use.shape
        H = np.ones((S, N))
        for s, X in enumerate(X_list):
            lo, hi, var = self.ref[s]  # only features that vary in training can be judged
            Xv = X[:, var]
            oor = ((Xv < lo[var]) | (Xv > hi[var])) & ~np.isnan(Xv)
            n_obs = np.maximum((~np.isnan(Xv)).sum(1), 1)
            out_share = np.clip((oor.sum(1) / n_obs - 0.1) / 0.4, 0, 1)  # a few odd counters are tolerated
            same = np.zeros(N)
            same[1:] = (np.isclose(Xv[1:], Xv[:-1]) & ~np.isnan(Xv[1:])).sum(1) / n_obs[1:]
            f0 = self.frozen0[s]  # many slow counters repeat; only near-total freezing counts
            frozen_share = np.clip((same - f0) / (1 - f0), 0, 1)
            H[s] = np.where(use[s], 1 - np.maximum(out_share, frozen_share), 1.0)
        return np.clip(H, 0, 1)

    def _loo(self, E, use, s, r):
        others = [o for o in range(E.shape[0]) if o != s]
        if not others:
            return None, None
        p, u = fused_opinion(E[others], r[others], use[others])
        has = use[others].any(0)
        return p.argmax(1), np.where(has, u, 1.0)

    def _agreement_rates(self, E, use):
        S, N, K = E.shape
        r = np.ones((S, N))
        out = np.zeros(S)
        for s in range(S):
            loo, ul = self._loo(E, use, s, r)
            ok = np.where(use[s] & (ul < self.conf_u))[0]
            out[s] = np.mean([self._agree(E[s, t], loo[t]) for t in ok]) if len(ok) else 0.5
        return out

    def run(self, E, use, H=None, online=True, kappa=0.25, h=3.0):
        """Stream windows in time order. Returns fused probs, uncertainty, reliabilities and fault flags.

        Online trust uses a one-sided CUSUM per source on its agreement g_t with the leave-one-out consensus:
            C_s <- max(0, C_s + (a0_s - g_t) - kappa),   r_s = exp(-C_s / h) * health_s(t)
        a0_s is the source's own validation agreement, kappa the tolerated drop. Short, random
        disagreements are absorbed by kappa; a sustained collapse (stuck, noisy or replayed telemetry)
        drives C_s up and the source's evidence out of the fusion. C_s decays back when agreement returns.
        """
        S, N, K = E.shape
        H = np.ones((S, N)) if H is None else H
        R = np.zeros((S, N))
        C = np.zeros(S)
        for t in range(N):
            r_t = np.exp(-C / h) * H[:, t] if online else H[:, t].copy()
            R[:, t] = r_t
            if not online:
                continue
            for s in range(S):
                if not use[s, t]:
                    continue
                others = [o for o in range(S) if o != s and use[o, t]]
                if not others:
                    continue
                e_o = (E[others, t] * r_t[others, None]).sum(0)
                if K / (e_o + 1).sum() < self.conf_u:  # update only when the others are confident
                    g = self._agree(E[s, t], int(e_o.argmax()))
                    C[s] = max(0.0, C[s] + (self.a0[s] - g) - kappa)
        P, U = fused_opinion(E, R, use)
        flags = use & (R < self.fault_thr)
        return P, U, R, flags

    def run_gated(self, E, use, H=None, W=None, kappa=0.25, h=3.0, health_min=0.5, fuse='evidence', trace=None):
        """ReCAF v2 streaming fusion: alarm-gated trust and learned class-wise source weights.

        A source keeps full trust while its CUSUM statistic C_s <= h. When C_s exceeds h (sustained
        disagreement with the confident leave-one-out consensus) or its input health falls below
        `health_min`, the source is treated as absent until C_s decays back to 0 (hysteresis).
        fuse='evidence': e = sum_s gate_s * W[s] * e_s  (W: (S, K) non-negative class-wise weights, default 1).
        fuse='product':  log p = sum_s gate_s * W[s] * log p_s over the projected opinions p_s (gated
                         log-linear pooling; the gate and the trust statistic are unchanged).
        Returns fused probs, uncertainty, gate values and fault flags.
        """
        S, N, K = E.shape
        H = np.ones((S, N)) if H is None else H
        W = np.ones((S, K)) if W is None else W
        G = np.zeros((S, N)); C = np.zeros(S); alarm = np.zeros(S, bool)
        for t in range(N):
            alarm = np.where(C > h, True, np.where(C <= 0, False, alarm))
            g_t = (~alarm & (H[:, t] >= health_min)).astype(float)
            if use[:, t].any() and not (g_t * use[:, t]).any():
                # never fuse nothing: keep the least suspicious present source (lowest CUSUM, then best health)
                cand = np.where(use[:, t])[0]
                g_t[cand[np.lexsort((-H[cand, t], C[cand]))[0]]] = 1.0
            G[:, t] = g_t
            for s in range(S):
                if not use[s, t]:
                    continue
                others = [o for o in range(S) if o != s and use[o, t] and g_t[o] > 0]
                if not others:
                    continue
                e_o = (E[others, t] * W[others]).sum(0)
                if K / (e_o + 1).sum() < self.conf_u:
                    c = int(e_o.argmax())
                    g = self._agree(E[s, t], c)
                    C[s] = max(0.0, C[s] + (self.a0c[s, c] - g) - kappa)
                    if trace is not None:
                        trace.append((t, s, c, g, C[s], H[s, t]))
        e = (E * W[:, None, :] * (G * use)[:, :, None]).sum(0)
        alpha = e + 1.0
        P = alpha / alpha.sum(1, keepdims=True)
        if fuse == 'product':
            Ps = (E + 1.0) / (E + 1.0).sum(2, keepdims=True)
            z = (np.log(Ps) * W[:, None, :] * (G * use)[:, :, None]).sum(0)
            z = np.exp(z - z.max(1, keepdims=True))
            P = z / z.sum(1, keepdims=True)
        flags = use & (G < 0.5)
        return P, K / alpha.sum(1), G, flags

    @staticmethod
    def sequential(E, use, R, cost, tau):
        """Query sources in increasing mean-cost order until fused uncertainty < tau.

        cost: (S, N) acquisition cost of each source in each window (e.g. raw telemetry bytes).
        Returns fused probs, cost spent per window and number of sources queried.
        """
        S, N, K = E.shape
        order = np.argsort([cost[s][use[s]].mean() if use[s].any() else np.inf for s in range(S)])
        e = np.zeros((N, K)); spent = np.zeros(N); nq = np.zeros(N, int)
        done = np.zeros(N, bool)
        for s in order:
            q = use[s] & ~done
            e[q] += R[s, q, None] * E[s, q]
            spent[q] += cost[s, q]; nq[q] += 1
            u = K / (e + 1).sum(1)
            done |= (u < tau) & (nq > 0)
        alpha = e + 1
        return alpha / alpha.sum(1, keepdims=True), spent, nq
