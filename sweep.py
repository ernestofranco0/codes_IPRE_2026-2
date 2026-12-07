"""Fase 3: selección de kappa óptimo por configuración y barrido comparativo."""
import os, sys, json, pickle
import numpy as np, pandas as pd
import runner

MODEL = 'models/nn_r1.npz'
ALPHA = 0.05
TOL = 0.02          # tolerancia de violación (piso de muestreo medido sin retardo)
TAUS = (0.0, 0.05, 0.1, 0.2, 0.3)
OOD_TAU = 0.4
MODES = ('const', 'robot', 'time')
NS, EPSS = (5, 10), (0.1, 0.3)
KAPPAS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15)
SEL_SEEDS = range(500, 510)
TEST_SEEDS = range(1000, 1020)
BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else None
os.makedirs('results', exist_ok=True)


def configs(taus):
    for tau in taus:
        for mode in (MODES if tau > 0 else ('const',)):
            for N in NS:
                for eps in EPSS:
                    yield dict(N=N, eps=eps, tau_max=tau, mode=mode)


def add_metrics(df):
    df['depth'] = np.maximum(0.0, df['eps'] - df['min_lam'])
    df['viol_tol'] = df['depth'] > TOL
    df['cons'] = df['min_lam'] - df['eps']
    return df


def select_kappa():
    path = 'results/kappa_sel.csv'
    if os.path.exists(path):
        return pd.read_csv(path)
    jobs = []
    for c in configs(TAUS + (OOD_TAU,)):
        for k in KAPPAS:
            for s in SEL_SEEDS:
                jobs.append((c | dict(seed=s, T=30.0), ('heur', k), {}))
    res = runner.run_jobs(jobs, desc='kappa', ckpt='results/kappa_ckpt.pkl', budget_s=BUDGET)
    df = add_metrics(runner.summarize(res))
    df['kappa'] = df['spec'].map(lambda s: json.loads(s)[1])
    df.to_csv('results/kappa_raw.csv', index=False)
    g = df.groupby(['N', 'eps', 'tau_max', 'mode', 'kappa']).agg(viol=('viol_tol', 'mean'),
                                                                  cons=('cons', 'mean')).reset_index()
    rows = []
    for key, grp in g.groupby(['N', 'eps', 'tau_max', 'mode']):
        ok = grp[grp['viol'] <= ALPHA].sort_values('kappa')
        kstar = float(ok['kappa'].iloc[0]) if len(ok) else float(grp.sort_values('viol')['kappa'].iloc[0])
        rows.append(dict(zip(['N', 'eps', 'tau_max', 'mode'], key)) | dict(kappa_star=kstar))
    sel = pd.DataFrame(rows)
    sel.to_csv(path, index=False)
    return sel


def main_sweep(sel):
    kmap = {(r.N, r.eps, r.tau_max, r['mode']): r.kappa_star for _, r in sel.iterrows()}
    jobs = []
    for c in configs(TAUS + (OOD_TAU,)):
        specs = [('none',), ('heur', 0.04), ('heur', kmap[(c['N'], c['eps'], c['tau_max'], c['mode'])]),
                 ('nn0', MODEL), ('nn', MODEL, ALPHA), ('qr', MODEL, ALPHA)]
        seen = set()
        for sp in specs:
            if sp in seen:
                continue
            seen.add(sp)
            for s in TEST_SEEDS:
                jobs.append((c | dict(seed=s, T=30.0), sp, {}))
    res = runner.run_jobs(jobs, desc='sweep', ckpt='results/sweep_ckpt.pkl', budget_s=BUDGET)
    df = add_metrics(runner.summarize(res))
    labels = []
    for (s, cmp_) in zip(df['spec'], df['comp']):
        sp = json.loads(s)
        labels.append({'none': '0_none', 'nn0': '3_nn0', 'nn': '4_nn', 'qr': '5_qr'}.get(sp[0], None))
    df['arm'] = labels
    # heur: asignar 1_heur04 y 2_heurK según kappa* de la config
    for i, r in df[df['comp'] == 'heur'].iterrows():
        k = json.loads(r['spec'])[1]
        ks = kmap[(r['N'], r['eps'], r['tau_max'], r['mode'])]
        df.at[i, 'arm'] = '2_heurK' if abs(k - ks) < 1e-9 else '1_heur04'
    # si kappa*==0.04 el mismo run sirve para ambos brazos: duplicar
    dup = df[(df['comp'] == 'heur') & (df['arm'] == '2_heurK')].copy()
    dup = dup[[abs(json.loads(s)[1] - 0.04) < 1e-9 for s in dup['spec']]]
    dup['arm'] = '1_heur04'
    df = pd.concat([df, dup], ignore_index=True)
    df = df.drop_duplicates(subset=['arm', 'N', 'eps', 'tau_max', 'mode', 'seed'])
    df.to_csv('results/sweep_raw.csv', index=False)
    pickle.dump(res, open('results/sweep_res.pkl', 'wb'))
    return df


if __name__ == '__main__':
    sel = select_kappa()
    print(sel.to_string())
    df = main_sweep(sel)
    g = df.groupby(['arm', 'tau_max', 'mode']).agg(min_lam=('min_lam', 'mean'), viol=('viol', 'mean'),
                                                   viol_tol=('viol_tol', 'mean'), depth=('depth', 'mean'),
                                                   cons=('cons', 'mean'), gap_ss=('gap_ss', 'mean'),
                                                   intr=('intr', 'mean')).reset_index()
    pd.set_option('display.width', 250)
    print(g.round(3).to_string())
