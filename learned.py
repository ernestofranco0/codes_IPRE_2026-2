r"""
Compensación aprendida del retardo.

Predictor (arma 'nn'): MLP f_theta(feat_ij) -> \hat{Delta x}_j, desplazamiento del
robot j durante su AoI, según la vista de i. Luego \hat{x}_j = x_j(t-tau) + \hat{Delta x}_j
y delta_ij = |x_i - \hat{x}_j| + m_own(tau), delta_jk = |\hat{x}_j - \hat{x}_k| + m_pair(tau),
con m(.) cuantil conformal (1-alpha) del residuo d_real - \hat d, por bins de AoI.

Cuantil directo (arma 'qr', ablación B): q_phi(feat_ij) ~ cuantil (1-alpha) de
|Delta x_j| (pinball loss) + corrección conformal aditiva; delta_ij = d + q_j,
delta_jk = d + q_j + q_k. Misma estructura que la heurística (reemplaza v_max*tau).

Una sola red condicionada en tau (las edades están en las features).
"""
import numpy as np
import sim

K = sim.K_HIST
NFEAT = (K - 1) * 2 + K + 2
TAU_BINS = np.array([0.0, 0.03, 0.075, 0.15, 0.25, 0.35, 0.6])  # bordes de bins de AoI


def features_from_view(Xh, ages, X_own):
    """Xh:(N,K,N,2) historial recibido por cada robot i de cada j (índice 0 = más
    reciente). ages:(N,K). X_own:(N,2). Devuelve feat (N,N,NFEAT)."""
    N = Xh.shape[0]
    last = Xh[:, 0]                                   # (N,N,2)
    rel = (Xh[:, 1:] - last[:, None]).transpose(0, 2, 1, 3).reshape(N, N, (K - 1) * 2)
    ag = np.broadcast_to(ages[:, None, :], (N, N, K))
    own = X_own[:, None, :] - last                    # (N,N,2)
    return np.concatenate([rel, ag, own], -1)


def dataset_from_logs(results, use_next=False):
    """results: lista de dicts de simulate(log_every>0). Devuelve feat (M,NFEAT),
    dx (M,2) desplazamiento real de j durante su AoI, tau (M,)."""
    F, Y, T = [], [], []
    for r in results:
        for lg in r['logs']:
            Xh = lg['Xh'].astype(np.float64)
            N = Xh.shape[0]
            kdel = lg['kdel']
            ages = (kdel[:, None] + np.arange(K)[None, :] * sim.S_HIST) * sim.DT
            X = lg['X'].astype(np.float64)
            feat = features_from_view(Xh, ages, X)
            Xt = lg['Xn'].astype(np.float64) if use_next else X
            dx = Xt[None, :, :] - Xh[:, 0]                # (N,N,2) x_j(t) - x_j(t-tau_i)
            mask = ~np.eye(N, dtype=bool)
            F.append(feat[mask])
            Y.append(dx[mask])
            T.append(np.repeat(kdel * sim.DT, N - 1))
    return np.concatenate(F), np.concatenate(Y), np.concatenate(T)


# ---------------------------------------------------------------- MLP numpy
def mlp_forward(params, x):
    h = (x - params['mu']) / params['sd']
    nl = params['nlayers']
    for l in range(nl):
        h = h @ params[f'W{l}'] + params[f'b{l}']
        if l < nl - 1:
            h = np.maximum(h, 0.0)
    return h * params['ysd'] + params['ymu']


def train_mlp(X, Y, hidden=(128, 128), epochs=12, lr=2e-3, batch=4096, loss='mse',
              alpha=0.05, seed=0, verbose=True):
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    ymu, ysd = Y.mean(0), Y.std(0) + 1e-9
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    Yt = torch.tensor((Y - ymu) / ysd, dtype=torch.float32)
    dims = [X.shape[1]] + list(hidden) + [Y.shape[1]]
    layers = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    net = nn.Sequential(*layers[:-1])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = len(Xt)
    q = 1 - alpha
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for k in range(0, n, batch):
            idx = perm[k:k + batch]
            pred = net(Xt[idx])
            if loss == 'mse':
                l = ((pred - Yt[idx]) ** 2).mean()
            else:  # pinball
                e = Yt[idx] - pred
                l = torch.maximum(q * e, (q - 1) * e).mean()
            opt.zero_grad(); l.backward(); opt.step()
            tot += l.item() * len(idx)
        sched.step()
        if verbose:
            print(f'  epoch {ep+1}/{epochs} loss {tot/n:.5f}', flush=True)
    params = dict(mu=mu, sd=sd, ymu=ymu, ysd=ysd, nlayers=len(dims) - 1)
    lin = [m for m in net if isinstance(m, nn.Linear)]
    for l, m in enumerate(lin):
        params[f'W{l}'] = m.weight.detach().numpy().T.astype(np.float64)
        params[f'b{l}'] = m.bias.detach().numpy().astype(np.float64)
    return params


# ---------------------------------------------------------------- conformal
def conformal_bins(res, tau, alpha):
    """Cuantil (1-alpha) conformal (corrección finita) de res por bin de tau.
    Devuelve (centros, cuantiles) con extrapolación constante hacia abajo y lineal
    hacia arriba. Bins vacíos heredan el vecino."""
    centers, qs = [], []
    for lo, hi in zip(TAU_BINS[:-1], TAU_BINS[1:]):
        m = (tau >= lo) & (tau < hi)
        if m.sum() < 50:
            continue
        r = np.sort(res[m])
        n = len(r)
        k = int(np.ceil((n + 1) * (1 - alpha))) - 1
        k = min(max(k, 0), n - 1)
        centers.append(tau[m].mean()); qs.append(r[k])
    centers, qs = np.array(centers), np.array(qs)
    # monótono no decreciente en tau (el margen no debería bajar con más AoI)
    qs = np.maximum.accumulate(qs)
    return centers, qs


def margin_eval(centers, qs, tau):
    tau = np.asarray(tau, dtype=float)
    out = np.interp(tau, centers, qs)
    # extrapolación lineal más allá del último centro (OOD)
    if len(centers) >= 2:
        slope = (qs[-1] - qs[-2]) / max(centers[-1] - centers[-2], 1e-9)
        hi = tau > centers[-1]
        out = np.where(hi, qs[-1] + slope * (tau - centers[-1]), out)
    return np.maximum(out, 0.0)


def calibrate_predictor(params, results, alpha):
    """Residuos d_real - d_hat en pares propios (i,j) y ajenos (j,k) por vista.
    Devuelve dict con bins para m_own y m_pair."""
    r_own, t_own, r_pair, t_pair = [], [], [], []
    for r in results:
        for lg in r['logs']:
            Xh = lg['Xh'].astype(np.float64); X = lg['X'].astype(np.float64)
            N = Xh.shape[0]; kdel = lg['kdel']
            ages = (kdel[:, None] + np.arange(K)[None, :] * sim.S_HIST) * sim.DT
            feat = features_from_view(Xh, ages, X)
            Xhat = Xh[:, 0] + mlp_forward(params, feat.reshape(-1, NFEAT)).reshape(N, N, 2)
            idx = np.arange(N)
            Xhat[idx, idx] = X
            Dh = np.linalg.norm(Xhat[:, :, None] - Xhat[:, None, :], axis=-1)  # (N,N,N)
            Xn = lg['Xn'].astype(np.float64)   # verdad al paso siguiente: cubre predicción + 1 paso
            Dt = np.linalg.norm(Xn[:, None] - Xn[None], axis=-1)               # (N,N)
            res = Dt[None] - Dh                                                # (N,N,N)
            tau = kdel * sim.DT
            own = np.zeros((N, N, N), bool); own[idx, idx, :] = True; own[idx, :, idx] = True
            own[idx, idx, idx] = False
            pair = ~own; pair[:, idx, idx] = False
            r_own.append(res[own]); t_own.append(np.repeat(tau, 2 * (N - 1)))
            r_pair.append(res[pair]); t_pair.append(np.repeat(tau, (N - 1) * (N - 2)))
    r_own, t_own = np.concatenate(r_own), np.concatenate(t_own)
    r_pair, t_pair = np.concatenate(r_pair), np.concatenate(t_pair)
    c1, q1 = conformal_bins(r_own, t_own, alpha)
    c2, q2 = conformal_bins(r_pair, t_pair, alpha)
    stats = dict(rmse_own=float(np.sqrt(np.mean(r_own ** 2))), mean_abs_res=float(np.mean(np.abs(r_own))))
    return dict(c_own=c1, q_own=q1, c_pair=c2, q_pair=q2, alpha=alpha), stats


def calibrate_qr(params, F, Y, T, alpha):
    """Corrección conformal aditiva para el cuantil directo de |dx|."""
    q = mlp_forward(params, F)[:, 0]
    res = np.linalg.norm(Y, axis=1) - q
    c, qq = conformal_bins(res, T, alpha)
    return dict(c=c, q=qq, alpha=alpha)


def save_bundle(path, **kw):
    np.savez(path, **{k: np.array(v, dtype=object) if isinstance(v, dict) else v for k, v in kw.items()})


def load_bundle(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k].item() if z[k].dtype == object else z[k] for k in z.files}


# ---------------------------------------------------------------- compensadores
class NNComp(sim.Compensator):
    def __init__(self, path, use_margin=True):
        b = load_bundle(path)
        self.params = b['pred']
        self.cal = b['cal']
        self.use_margin = use_margin
        self.name = 'nn' if use_margin else 'nn0'

    def modified_dist(self, Xv, Xhist, ages, tau_i, X_own):
        N = Xv.shape[0]
        feat = features_from_view(Xhist, ages, X_own)
        Xhat = Xhist[:, 0] + mlp_forward(self.params, feat.reshape(-1, NFEAT)).reshape(N, N, 2)
        idx = np.arange(N)
        Xhat[idx, idx] = X_own
        D = np.linalg.norm(Xhat[:, :, None] - Xhat[:, None, :], axis=-1)
        if self.use_margin:
            m_own = margin_eval(self.cal['c_own'], self.cal['q_own'], tau_i)
            m_pair = margin_eval(self.cal['c_pair'], self.cal['q_pair'], tau_i)
            M = np.broadcast_to(m_pair[:, None, None], (N, N, N)).copy()
            M[idx, idx, :] = m_own[:, None]
            M[idx, :, idx] = m_own[:, None]
            D = D + M
        return D


class QRComp(sim.Compensator):
    name = 'qr'

    def __init__(self, path):
        b = load_bundle(path)
        self.params = b['qr']
        self.cal = b['qrcal']

    def modified_dist(self, Xv, Xhist, ages, tau_i, X_own):
        N = Xv.shape[0]
        feat = features_from_view(Xhist, ages, X_own)
        q = mlp_forward(self.params, feat.reshape(-1, NFEAT)).reshape(N, N)   # cota de |dx_j| según i
        q = np.maximum(q + margin_eval(self.cal['c'], self.cal['q'], tau_i)[:, None], 0.0)
        idx = np.arange(N)
        q[idx, idx] = 0.0
        D = np.linalg.norm(Xv[:, :, None] - Xv[:, None, :], axis=-1)
        return D + q[:, :, None] + q[:, None, :]
