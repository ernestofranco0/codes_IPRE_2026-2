"""
Simulador de mantenimiento de conectividad con CBF (Capelli et al., ICRA 2021)
bajo retardos de comunicación, con compensación heurística (paper) o aprendida.

Modelo: x_i' = u_i, |u_ik| <= UMAX (caja), R-disk R = 1 m, dmin = 0.25 m,
pesos a_ij = exp((R^2-d^2)^2/sigma) - 1, sigma = R^4/log 2, h = lambda2 - eps,
QP descentralizado: robot i resuelve min 1/2|u_i-udes_i|^2
  s.a. (dlambda2/dx_i) u_i >= -(lambda2 - eps)   [calculado con SU vista retrasada]
       (x_i-x_j)·u_i >= -(d_ij^2-dmin^2)/4   (colisión, pares cercanos)
       -UMAX <= u_ik <= UMAX
Retardo: robot i trabaja con x_j(t - tau_i) para j != i, y con x_i(t) propio.
Modos de retardo: 'const' (todos tau_max), 'robot' (U[0,tau_max] por robot, al
menos uno en tau_max), 'time' (U[0,tau_max] por robot, remuestreado cada 0.1 s).
Compensación ('comp'): 'none' | 'heur' (delta = d + 2 UMAX (tau+kappa)) |
'nn' (predictor + margen conformal) | 'nn0' (predictor sin margen) |
'qr' (margen cuantílico directo sin predictor).
"""
import numpy as np
import quadprog

R = 1.0
DMIN = 0.25
UMAX = 0.2
SIGMA = R ** 4 / np.log(2.0)
DT = 0.01
K_HIST = 4          # muestras de historial que usa el predictor
S_HIST = 5          # separación (pasos) entre muestras del historial = 50 ms
P_RESAMPLE = 10     # pasos entre remuestreos del retardo en modo 'time'
COLL_THRESH = 0.45  # activar restricción de colisión si d < COLL_THRESH


def weights(D):
    z = R ** 2 - D ** 2
    with np.errstate(over='ignore'):
        a = np.exp(z ** 2 / SIGMA) - 1.0
    return np.where(D <= R, a, 0.0)


def dweights(D):
    z = R ** 2 - D ** 2
    with np.errstate(over='ignore'):
        da = -4.0 * D * z * np.exp(z ** 2 / SIGMA) / SIGMA
    return np.where(D <= R, da, 0.0)


def lambda2_true(X):
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    A = weights(D)
    np.fill_diagonal(A, 0.0)
    L = np.diag(A.sum(1)) - A
    w = np.linalg.eigvalsh(L)
    return w[1]


def fiedler_batched(Dl):
    """Dl: (N,N,N) distancias modificadas por vista. Devuelve lam2 (N,), v2 (N,N)."""
    N = Dl.shape[0]
    A = weights(Dl)
    idx = np.arange(N)
    A[:, idx, idx] = 0.0
    L = -A
    L[:, idx, idx] = A.sum(2)
    w, V = np.linalg.eigh(L)
    return w[:, 1], V[:, :, 1]


def sample_initial(N, eps, rng):
    """Posiciones iniciales aleatorias con lambda2 >= eps + 0.2 y sin colisiones."""
    for _ in range(10000):
        # crecimiento secuencial: cada robot nuevo a distancia [0.4,0.7] de uno existente
        X = [np.zeros(2)]
        ok = True
        for _i in range(1, N):
            for _try in range(50):
                base = X[rng.integers(len(X))]
                r = rng.uniform(0.4, 0.7)
                th = rng.uniform(0, 2 * np.pi)
                p = base + r * np.array([np.cos(th), np.sin(th)])
                if min(np.linalg.norm(p - q) for q in X) >= 1.5 * DMIN:
                    X.append(p)
                    break
            else:
                ok = False
                break
        if not ok:
            continue
        X = np.array(X)
        X -= X.mean(0)
        if lambda2_true(X) >= eps + 0.2:
            return X
    raise RuntimeError("no se encontró configuración inicial")


def udes_disconnect(N, k=UMAX):
    i = np.arange(1, N + 1)
    ang = 2 * np.pi * i / (N + 1)
    return k * np.stack([np.cos(ang), np.sin(ang)], 1)


def solve_qp_robot(ud, g, b, Cc, bc):
    """min 1/2|u-ud|^2 s.a. g·u >= b, Cc u >= bc, caja. Devuelve u (2,)."""
    # quadprog: min 1/2 x'Gx - a'x  s.a. C'x >= b
    G = np.eye(2)
    a = ud.astype(float)
    Cs = [g[:, None], np.eye(2), -np.eye(2)]
    bs = [np.array([b]), -UMAX * np.ones(2), -UMAX * np.ones(2)]
    if Cc is not None and len(Cc):
        Cs.append(Cc.T)
        bs.append(bc)
    C = np.hstack(Cs)
    bvec = np.concatenate(bs)
    try:
        u = quadprog.solve_qp(G, a, C, bvec)[0]
    except ValueError:
        # infeasible: relajar colisión, luego lambda2 (caso extremo)
        try:
            C = np.hstack([g[:, None], np.eye(2), -np.eye(2)])
            bvec = np.concatenate([[b], -UMAX * np.ones(2), -UMAX * np.ones(2)])
            u = quadprog.solve_qp(G, a, C, bvec)[0]
        except ValueError:
            gn = g / (np.linalg.norm(g) + 1e-12)
            u = np.clip(gn * UMAX, -UMAX, UMAX)
    return u


def proj_halfspace_box(ud, g, b):
    """Solución vectorizada del QP de 1 restricción lineal + caja (sin colisión).
    ud:(N,2) g:(N,2) b:(N,). Proyección sobre polígono convexo = min sobre
    proyecciones en sus aristas, o ud si es factible."""
    N = ud.shape[0]
    best = np.clip(ud, -UMAX, UMAX)
    feas = (np.einsum('ij,ij->i', g, best) >= b - 1e-12)
    cost = np.where(feas, np.sum((best - ud) ** 2, 1), np.inf)
    # candidatos sobre la recta g·u=b recortada a la caja
    gg = np.sum(g * g, 1) + 1e-18
    # proyección de ud sobre la recta
    t = (b - np.einsum('ij,ij->i', g, ud)) / gg
    p = ud + t[:, None] * g
    # dirección a lo largo de la recta
    dvec = np.stack([-g[:, 1], g[:, 0]], 1) / np.sqrt(gg)[:, None]
    # intervalo de s tal que p + s d en caja
    lo = np.full(N, -np.inf)
    hi = np.full(N, np.inf)
    for k in range(2):
        dk = dvec[:, k]
        pk = p[:, k]
        with np.errstate(divide='ignore', invalid='ignore'):
            s1 = (-UMAX - pk) / dk
            s2 = (UMAX - pk) / dk
        smin = np.where(dk > 0, s1, s2)
        smax = np.where(dk > 0, s2, s1)
        ok = np.abs(dk) > 1e-12
        lo = np.where(ok, np.maximum(lo, smin), lo)
        hi = np.where(ok, np.minimum(hi, smax), hi)
        inside = (pk >= -UMAX - 1e-12) & (pk <= UMAX + 1e-12)
        lo = np.where(ok, lo, np.where(inside, lo, np.inf))
    s = np.clip(0.0, lo, hi)
    cand = p + s[:, None] * dvec
    cfeas = (lo <= hi) & np.all(np.abs(cand) <= UMAX + 1e-9, 1)
    ccost = np.where(cfeas, np.sum((cand - ud) ** 2, 1), np.inf)
    use = ccost < cost
    best = np.where(use[:, None], cand, best)
    cost = np.where(use, ccost, cost)
    # esquinas de la caja factibles
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = np.array([sx * UMAX, sy * UMAX])
            cf = (g @ c >= b - 1e-12)
            cc = np.where(cf, np.sum((c - ud) ** 2, 1), np.inf)
            use = cc < cost
            best = np.where(use[:, None], c, best)
            cost = np.where(use, cc, cost)
    # si nada factible (no debería): empujar en dirección g
    bad = ~np.isfinite(cost)
    if bad.any():
        gn = g[bad] / (np.linalg.norm(g[bad], axis=1, keepdims=True) + 1e-12)
        best[bad] = np.clip(gn * UMAX, -UMAX, UMAX)
    return best


class Compensator:
    """Interfaz: dist_view(i_views) -> distancias modificadas (N,N,N)."""
    name = 'none'

    def modified_dist(self, Xv, Xhist, ages, tau_i, X_own):
        """Xv:(N,N,2) vista de cada robot (fila i: posiciones de todos según i,
        con la propia actual). Xhist:(N,K,N,2) historial recibido. ages:(N,K)
        edades (s) de cada muestra del historial. tau_i:(N,) AoI actual (s)."""
        return np.linalg.norm(Xv[:, :, None, :] - Xv[:, None, :, :], axis=-1)


class HeurComp(Compensator):
    name = 'heur'

    def __init__(self, kappa=0.04):
        self.kappa = kappa

    def modified_dist(self, Xv, Xhist, ages, tau_i, X_own):
        D = np.linalg.norm(Xv[:, :, None, :] - Xv[:, None, :, :], axis=-1)
        infl = 2 * UMAX * (tau_i + self.kappa)
        return D + infl[:, None, None]


def simulate(N=10, eps=0.3, tau_max=0.1, mode='const', comp=None, seed=0,
             T=30.0, kappa=0.04, log_every=0, rng_init=None):
    """Devuelve dict con series de lambda2 real, métricas y (opcional) log para
    entrenamiento."""
    rng = np.random.default_rng(seed)
    comp = comp if comp is not None else Compensator()
    X = sample_initial(N, eps, rng if rng_init is None else rng_init)
    udes = udes_disconnect(N)
    steps = int(round(T / DT))
    kmax = int(round(tau_max / DT))
    # retardos (en pasos) por robot
    if mode == 'const' or kmax == 0:
        kdel = np.full(N, kmax)
    elif mode == 'robot':
        kdel = rng.integers(0, kmax + 1, size=N)
        kdel[rng.integers(N)] = kmax
    elif mode == 'time':
        kdel = rng.integers(0, kmax + 1, size=N)
    else:
        raise ValueError(mode)
    hist_len = kmax + K_HIST * S_HIST + 2
    Xhist = np.repeat(X[None], hist_len, 0)  # buffer circular: índice t mod hist_len
    lam_tr = np.empty(steps)
    intr = 0.0
    logs = []
    idx = np.arange(N)
    for t in range(steps):
        if mode == 'time' and kmax > 0 and t % P_RESAMPLE == 0 and t > 0:
            kdel = rng.integers(0, kmax + 1, size=N)
        tau_i = kdel * DT
        # vistas: robot i ve X[t - kdel_i] para j != i, y X[t] para sí mismo
        ti = (t - kdel) % hist_len                       # (N,)
        Xv = Xhist[ti]                                   # (N,N,2) fila i: todo retrasado
        Xv[idx, idx] = X                                 # propio actual
        # historial de muestras recibidas
        offs = np.arange(K_HIST) * S_HIST                # 0, S, 2S, ...
        th = (t - kdel[:, None] - offs[None, :]) % hist_len  # (N,K)
        Xh = Xhist[th]                                   # (N,K,N,2)
        ages = (kdel[:, None] + offs[None, :]) * DT      # (N,K)
        Dl = comp.modified_dist(Xv, Xh, ages, tau_i, X)  # (N,N,N)
        Dl[:, idx, idx] = 0.0
        lam, v2 = fiedler_batched(Dl)
        # gradiente de lambda2 respecto a x_i, según vista de i
        Dv = np.linalg.norm(Xv[idx, idx][:, None, :] - Xv[idx], axis=-1)  # (N,N) d_ij vista i
        Dv[idx, idx] = 1.0
        dl = Dl[idx, idx, :]                             # (N,N) delta_ij vista i
        da = dweights(dl)
        da[idx, idx] = 0.0
        diff = Xv[idx, idx][:, None, :] - Xv[idx]        # (N,N,2) x_i - x_j
        dv2 = (v2[idx, idx][:, None] - v2[idx]) ** 2     # (N,N)
        g = np.einsum('ij,ijk->ik', da * dv2 / Dv, diff)  # (N,2)
        b = -(lam - eps)
        # QP por robot
        U = proj_halfspace_box(udes, g, b)
        # colisiones (vista propia, distancias de vista i)
        close = (Dv < COLL_THRESH)
        close[idx, idx] = False
        if close.any():
            # solo resolver QP general si la solución actual viola alguna colisión
            lhs = np.einsum('ijk,ik->ij', diff, U)
            rhs = -(Dv ** 2 - DMIN ** 2) / 4.0
            viol_c = close & (lhs < rhs - 1e-12)
            for i in np.where(viol_c.any(1))[0]:
                js = np.where(close[i])[0]
                Cc = diff[i, js]
                bc = rhs[i, js]
                U[i] = solve_qp_robot(udes[i], g[i], b[i], Cc, bc)
        if log_every and t % log_every == 0:
            logs.append(dict(t=t, kdel=kdel.copy(), X=X.astype(np.float32),
                             Xh=Xh.astype(np.float32)))
        intr += np.sum((U - udes) ** 2) * DT
        X = X + DT * U
        if log_every and t % log_every == 0:
            logs[-1]['Xn'] = X.astype(np.float32)
        Xhist[(t + 1) % hist_len] = X
        lam_tr[t] = lambda2_true(X)
    out = dict(lam=lam_tr, min_lam=float(lam_tr.min()), viol=bool(lam_tr.min() < eps),
               gap_ss=float(np.mean(lam_tr[steps // 2:]) - eps), intr=float(intr),
               N=N, eps=eps, tau_max=tau_max, mode=mode, comp=comp.name, seed=seed)
    if log_every:
        out['logs'] = logs
    return out


if __name__ == '__main__':
    import time
    t0 = time.time()
    r = simulate(N=10, eps=0.3, tau_max=0.1, mode='const', comp=HeurComp(0.04), seed=1, T=30)
    print('heur', r['min_lam'], r['gap_ss'], r['intr'], time.time() - t0)
    t0 = time.time()
    r = simulate(N=10, eps=0.3, tau_max=0.1, mode='const', comp=None, seed=1, T=30)
    print('none', r['min_lam'], r['gap_ss'], r['intr'], time.time() - t0)
    r = simulate(N=10, eps=0.3, tau_max=0.0, mode='const', comp=HeurComp(0.04), seed=1, T=30)
    print('nodelay heur', r['min_lam'], r['gap_ss'])
