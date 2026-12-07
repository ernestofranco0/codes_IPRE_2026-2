"""Fase 2: datos -> predictor condicionado en tau -> calibración conformal -> DAgger.
Uso: python3 train.py            (ronda 0 con heurística + ronda 1 DAgger con la red)
"""
import os, sys, json, pickle, time
import numpy as np
import runner, learned, sim

os.makedirs('models', exist_ok=True); os.makedirs('results', exist_ok=True)
ALPHA = 0.05
CONFIGS = [dict(N=N, eps=eps, tau_max=tau, mode=mode)
           for N in (5, 10) for eps in (0.1, 0.3) for tau in (0.05, 0.1, 0.2, 0.3)
           for mode in ('const', 'robot', 'time')]
TRAIN_SEEDS, CAL_SEEDS = (0, 1), (2,)
LOG_EVERY = 20


def collect(spec, seed_offset, desc):
    jobs = []
    for c in CONFIGS:
        for s in TRAIN_SEEDS + CAL_SEEDS:
            jobs.append((c | dict(seed=seed_offset + s, T=30.0), spec, dict(log_every=LOG_EVERY)))
    res = runner.run_jobs(jobs, desc=desc)
    tr = [r for r in res if (r['seed'] - seed_offset) in TRAIN_SEEDS]
    ca = [r for r in res if (r['seed'] - seed_offset) in CAL_SEEDS]
    return tr, ca


def fit(train_logs, cal_logs, out_path, tag):
    F, Y, T = learned.dataset_from_logs(train_logs)
    print(f'[{tag}] muestras entrenamiento: {len(F)}', flush=True)
    pred = learned.train_mlp(F, Y, loss='mse', epochs=12, seed=0)
    cal, stats = learned.calibrate_predictor(pred, cal_logs, ALPHA)
    print(f'[{tag}] calibración predictor: {stats}; m_own={np.round(cal["q_own"],4)} '
          f'm_pair={np.round(cal["q_pair"],4)} centros={np.round(cal["c_own"],3)}', flush=True)
    Ymag = np.linalg.norm(Y, axis=1, keepdims=True)
    qr = learned.train_mlp(F, Ymag, loss='pinball', alpha=ALPHA, epochs=12, seed=0)
    Fc, Yc, Tc = learned.dataset_from_logs(cal_logs)
    Fcn, Ycn, Tcn = learned.dataset_from_logs(cal_logs, use_next=True)
    qrcal = learned.calibrate_qr(qr, Fcn, Ycn, Tcn, ALPHA)
    print(f'[{tag}] calibración QR: corr={np.round(qrcal["q"],4)}', flush=True)
    # error del predictor en calibración (para el informe)
    Fh = learned.mlp_forward(pred, Fc)
    err = np.linalg.norm(Fh - Yc, axis=1)
    naive = np.linalg.norm(Yc, axis=1)            # error si no se predice (dx=0)
    worst = 2 * sim.UMAX * Tc                      # inflado heurístico sin kappa
    info = dict(rmse_pred=float(np.sqrt(np.mean(err ** 2))), rmse_naive=float(np.sqrt(np.mean(naive ** 2))),
                mean_worst_infl=float(worst.mean()), n_train=int(len(F)), n_cal=int(len(Fc)),
                q_own=cal['q_own'].tolist(), q_pair=cal['q_pair'].tolist(), c_own=cal['c_own'].tolist(),
                c_pair=cal['c_pair'].tolist(), qr_corr=qrcal['q'].tolist()) | stats
    # error por bin de tau
    per_tau = []
    for lo, hi in zip(learned.TAU_BINS[:-1], learned.TAU_BINS[1:]):
        m = (Tc >= lo) & (Tc < hi)
        if m.sum() > 50:
            per_tau.append(dict(tau_lo=float(lo), tau_hi=float(hi), rmse_pred=float(np.sqrt(np.mean(err[m] ** 2))),
                                rmse_naive=float(np.sqrt(np.mean(naive[m] ** 2))), worst=float(worst[m].mean())))
    info['per_tau'] = per_tau
    learned.save_bundle(out_path, pred=pred, cal=cal, qr=qr, qrcal=qrcal)
    json.dump(info, open(out_path.replace('.npz', '.json'), 'w'), indent=1)
    return info


if __name__ == '__main__':
    t0 = time.time()
    tr0, ca0 = collect(('heur', 0.04), 0, 'datos r0 (heur)')
    pickle.dump((tr0, ca0), open('results/data_r0.pkl', 'wb'))
    info0 = fit(tr0, ca0, 'models/nn_r0.npz', 'r0')
    # DAgger: recolectar con la red en el lazo y agregar
    tr1, ca1 = collect(('nn', 'models/nn_r0.npz', ALPHA), 100, 'datos r1 (nn en lazo)')
    pickle.dump((tr1, ca1), open('results/data_r1.pkl', 'wb'))
    info1 = fit(tr0 + tr1, ca0 + ca1, 'models/nn_r1.npz', 'r1')
    print('listo', time.time() - t0)
