"""Fase 1: réplica de la Tabla II de Capelli et al. (kappa = 0.04, 20 semillas)."""
import pandas as pd, numpy as np, os
import runner

os.makedirs('results', exist_ok=True)
jobs = []
for N in (5, 10):
    for eps in (0.1, 0.3):
        for tau in (0.0, 0.1, 0.05):
            for var in (0, 1):
                if tau == 0.0 and var == 1:
                    continue
                mode = 'robot' if var else 'const'
                for seed in range(20):
                    jobs.append((dict(N=N, eps=eps, tau_max=tau, mode=mode, seed=1000 + seed, T=30.0),
                                 ('heur', 0.04), {}))
# también sin compensación (brazo 0) para las mismas configuraciones
jobs0 = [(c, ('none',), e) for (c, s, e) in jobs]
res = runner.run_jobs(jobs + jobs0, desc='tabla2')
df = runner.summarize(res)
df.to_csv('results/table2_raw.csv', index=False)
g = df.groupby(['comp', 'N', 'eps', 'tau_max', 'mode'])
tab = g['min_lam'].agg(['mean', 'std', 'min']).join(g['viol'].mean().rename('viol_rate')).join(
    g['gap_ss'].mean().rename('gap_ss')).reset_index()
tab.to_csv('results/table2_summary.csv', index=False)
pd.set_option('display.width', 200)
print(tab.round(3).to_string())
