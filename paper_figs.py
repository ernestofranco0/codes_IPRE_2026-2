"""Figuras para el paper IEEE (inglés / español), tamaño de columna.
Uso: python3 paper_figs.py   -> paper_figs/{en,es}/*.pdf
"""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sim, learned

COL, DCOL = 3.5, 7.16
ARMS = ['0_none', '1_heur04', '2_heurK', '3_nn0', '4_nn', '5_qr']
COLOR = {'0_none': '#2a78d6', '1_heur04': '#eb6834', '2_heurK': '#eda100', '3_nn0': '#e87ba4',
         '4_nn': '#008300', '5_qr': '#1baf7a'}
MARK = {'0_none': 'o', '1_heur04': 's', '2_heurK': 'D', '3_nn0': 'v', '4_nn': '^', '5_qr': 'P'}
TXT = {
    'en': dict(arms={'0_none': 'No compensation', '1_heur04': r'Heuristic $\kappa=0.04$', '2_heurK': r'Heuristic $\kappa^\star$',
                     '3_nn0': 'Predictor, no margin', '4_nn': 'Predictor + conformal', '5_qr': 'Direct quantile + conformal'},
               paper='Capelli et al. [1]', ours='Replication', ratio=r'mean min $\lambda_2/\varepsilon$',
               t='time [s]', lam=r'true $\lambda_2$', tau=r'$\tau_{\max}$ [s]', aoi=r'AoI $\tau$ [s]',
               viol=r'violation rate', cons=r'conservatism $\overline{\lambda_2-\varepsilon}$',
               rmse='RMSE [m]', infl='distance inflation [m]',
               rm_zero=r'no prediction ($\Delta\hat x=0$)', rm_cv='constant velocity', rm_nn='neural predictor',
               worst=r'heuristic $2v_{\max}\tau$', heurk=r'heuristic $2v_{\max}(\tau+\kappa)$',
               m_own=r'conformal $m_{\mathrm{own}}(\tau)$', m_pair=r'conformal $m_{\mathrm{pair}}(\tau)$',
               cfg=r'configuration ($N$, $\varepsilon$, $\tau_{\max}$, variable)'),
    'es': dict(arms={'0_none': 'Sin compensación', '1_heur04': r'Heurística $\kappa=0.04$', '2_heurK': r'Heurística $\kappa^\star$',
                     '3_nn0': 'Predictor sin margen', '4_nn': 'Predictor + conformal', '5_qr': 'Cuantil directo + conformal'},
               paper='Capelli et al. [1]', ours='Réplica', ratio=r'mín $\lambda_2/\varepsilon$ medio',
               t='tiempo [s]', lam=r'$\lambda_2$ real', tau=r'$\tau_{\max}$ [s]', aoi=r'AoI $\tau$ [s]',
               viol='tasa de violación', cons=r'conservadurismo $\overline{\lambda_2-\varepsilon}$',
               rmse='RMSE [m]', infl='inflado de distancia [m]',
               rm_zero=r'sin predecir ($\Delta\hat x=0$)', rm_cv='velocidad constante', rm_nn='predictor neuronal',
               worst=r'heurística $2v_{\max}\tau$', heurk=r'heurística $2v_{\max}(\tau+\kappa)$',
               m_own=r'conformal $m_{\mathrm{own}}(\tau)$', m_pair=r'conformal $m_{\mathrm{pair}}(\tau)$',
               cfg=r'configuración ($N$, $\varepsilon$, $\tau_{\max}$, variable)'),
}
plt.rcParams.update({'font.size': 7.5, 'axes.titlesize': 7.5, 'legend.fontsize': 6.5, 'axes.labelsize': 7.5,
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
                     'axes.edgecolor': '#888', 'legend.frameon': False, 'lines.linewidth': 1.3,
                     'font.family': 'serif', 'mathtext.fontset': 'dejavuserif', 'pdf.fonttype': 42})


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return (np.percentile(bs, 97.5) - np.percentile(bs, 2.5)) / 2


def table2(L, out):
    T = TXT[L]
    df = pd.read_csv('results/table2_comparison.csv')
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    x = np.arange(len(df))
    ax.bar(x - 0.21, df.paper_ratio, 0.4, color='#2a78d6', label=T['paper'])
    ax.bar(x + 0.21, df.ours_ratio, 0.4, color='#eb6834', label=T['ours'])
    ax.axhline(1, color='#333', ls='--', lw=0.8)
    lab = [f"{r.N},{r.eps},{r.tau}{',v' if r['var'] else ''}" for _, r in df.iterrows()]
    ax.set_xticks(x); ax.set_xticklabels(lab, rotation=70, ha='right', fontsize=5)
    ax.set_ylabel(T['ratio']); ax.set_xlabel(T['cfg'], fontsize=6.5)
    ax.legend(loc='upper left', ncol=2); ax.set_xlim(-0.7, len(df) - 0.3)
    fig.tight_layout(pad=0.3); fig.savefig(f'{out}/table2.pdf'); plt.close(fig)


_TR = {}


def traces(L, out):
    T = TXT[L]
    if not _TR:
        for comp, arm in ((None, '0_none'), (sim.HeurComp(0.04), '1_heur04'), (learned.NNComp('models/nn_r1.npz'), '4_nn')):
            _TR[arm] = sim.simulate(N=10, eps=0.3, tau_max=0.3, mode='const', comp=comp, seed=1003, T=30)['lam']
    t = np.arange(len(_TR['0_none'])) * sim.DT
    fig, ax = plt.subplots(figsize=(COL, 1.6))
    for arm in ('1_heur04', '4_nn', '0_none'):
        ax.plot(t, _TR[arm], color=COLOR[arm], lw=0.9, label=T['arms'][arm])
    ax.axhline(0.3, color='#333', ls='--', lw=0.8)
    ax.text(0.3, 0.215, r'$\varepsilon=0.3$', ha='left', fontsize=6.5)
    ax.set_ylim(0.2, 1.08); ax.set_xlim(0, 30)
    ax.set_xlabel(T['t']); ax.set_ylabel(T['lam'])
    ax.legend(loc='upper center', ncol=3, fontsize=5.8, handlelength=1.2, columnspacing=0.8)
    fig.tight_layout(pad=0.3); fig.savefig(f'{out}/traces.pdf'); plt.close(fig)


def predictor(L, out, cv_rmse):
    T = TXT[L]
    info = json.load(open('models/nn_r1.json'))
    pt = pd.DataFrame(info['per_tau'])
    tc = ((pt.tau_lo + pt.tau_hi) / 2).values
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.65))
    ax = axes[0]
    ax.plot(tc, pt.rmse_naive, color='#2a78d6', marker='o', ms=2.5, label=T['rm_zero'])
    ax.plot(tc, cv_rmse, color='#8E5572', marker='s', ms=2.5, label=T['rm_cv'])
    ax.plot(tc, pt.rmse_pred, color='#008300', marker='^', ms=2.5, label=T['rm_nn'])
    ax.set_xlabel(T['aoi']); ax.set_ylabel(T['rmse']); ax.set_ylim(0, 0.062); ax.legend(loc='upper left', fontsize=5.5)
    ax.set_title('(a)', loc='left')
    ax = axes[1]
    tt = np.linspace(0, 0.45, 100)
    ax.plot(tt, 2 * sim.UMAX * (tt + 0.04), color='#eb6834', label=T['heurk'])
    ax.plot(tt, 2 * sim.UMAX * tt, color='#eb6834', ls=':', lw=1, label=T['worst'])
    ax.plot(tt, learned.margin_eval(np.array(info['c_own']), np.array(info['q_own']), tt), color='#008300', label=T['m_own'])
    ax.plot(tt, learned.margin_eval(np.array(info['c_pair']), np.array(info['q_pair']), tt), color='#1baf7a', ls='--', label=T['m_pair'])
    ax.axvspan(0.35, 0.45, color='#f0f0f0', lw=0)
    ax.set_xlabel(T['aoi']); ax.set_ylabel(T['infl']); ax.set_ylim(0, 0.33); ax.legend(loc='upper left', fontsize=5.5)
    ax.set_title('(b)', loc='left')
    fig.tight_layout(pad=0.3, w_pad=0.6); fig.savefig(f'{out}/predictor.pdf'); plt.close(fig)


def sweep(L, out):
    T = TXT[L]
    df = pd.read_csv('results/sweep_raw.csv')
    df = df[df.tau_max <= 0.3]
    fig, axes = plt.subplots(1, 2, figsize=(DCOL, 2.1))
    for ax, col, yl in ((axes[0], 'viol_tol', T['viol']), (axes[1], 'gap_ss', T['cons'])):
        for arm in ARMS:
            d = df[df.arm == arm]
            g = d.groupby('tau_max')[col]
            m = g.mean(); ci = g.apply(boot_ci)
            ax.errorbar(m.index, m.values, yerr=ci.values, color=COLOR[arm], marker=MARK[arm], ms=3, capsize=1.5,
                        lw=1.1, label=T['arms'][arm])
        ax.set_xlabel(T['tau']); ax.set_ylabel(yl); ax.set_xticks([0, 0.05, 0.1, 0.2, 0.3])
    axes[0].axhline(0.05, color='#333', ls='--', lw=0.8)
    axes[0].text(0.005, 0.058, r'$\alpha=0.05$', fontsize=6.5)
    axes[0].set_title('(a)', loc='left'); axes[1].set_title('(b)', loc='left')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.83)); fig.savefig(f'{out}/sweep.pdf'); plt.close(fig)


def cv_baseline():
    """RMSE por bin de AoI de: cero, velocidad constante, red (datos de calibración DAgger)."""
    import pickle
    tr, ca = pickle.load(open('results/data_r1.pkl', 'rb'))
    F, Y, Tt = learned.dataset_from_logs(ca)
    b = learned.load_bundle('models/nn_r1.npz')
    nn = learned.mlp_forward(b['pred'], F)
    K = sim.K_HIST; dt_h = sim.S_HIST * sim.DT
    rel = F[:, :2 * (K - 1)].reshape(-1, K - 1, 2)
    cv = (-rel[:, 0, :] / dt_h) * Tt[:, None]
    rows = []
    for lo, hi in zip(learned.TAU_BINS[:-1], learned.TAU_BINS[1:]):
        m = (Tt >= lo) & (Tt < hi)
        if m.sum() < 50:
            continue
        r = dict(tau_lo=lo, tau_hi=hi, n=int(m.sum()))
        for name, P in (('zero', 0 * Y), ('cv', cv), ('nn', nn)):
            r[name] = float(np.sqrt(np.mean(np.sum((P[m] - Y[m]) ** 2, 1))))
        rows.append(r)
    tot = {name: float(np.sqrt(np.mean(np.sum((P - Y) ** 2, 1)))) for name, P in (('zero', 0 * Y), ('cv', cv), ('nn', nn))}
    df = pd.DataFrame(rows)
    df.to_csv('results/predictor_baselines.csv', index=False)
    json.dump(tot, open('results/predictor_baselines_total.json', 'w'))
    return df, tot


if __name__ == '__main__':
    cvdf, tot = cv_baseline()
    print(cvdf.round(4).to_string(), tot)
    for L in ('en', 'es'):
        out = f'paper_figs/{L}'
        os.makedirs(out, exist_ok=True)
        table2(L, out); traces(L, out); predictor(L, out, cvdf['cv'].values); sweep(L, out)
    print('ok')
