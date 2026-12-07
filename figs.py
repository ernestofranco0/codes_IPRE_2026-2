"""Figuras para la presentación (PNG, matplotlib)."""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sim, learned

os.makedirs('figs', exist_ok=True)
ARMS = ['0_none', '1_heur04', '2_heurK', '3_nn0', '4_nn', '5_qr']
LABEL = {'0_none': 'Sin compensación', '1_heur04': 'Heurística κ=0.04', '2_heurK': 'Heurística κ* (óptimo)',
         '3_nn0': 'Predictor sin margen', '4_nn': 'Predictor + conformal', '5_qr': 'Cuantil directo + conformal'}
COLOR = {'0_none': '#2a78d6', '1_heur04': '#eb6834', '2_heurK': '#eda100', '3_nn0': '#e87ba4',
         '4_nn': '#008300', '5_qr': '#1baf7a'}
MODE_ES = {'const': 'Retardo constante', 'robot': 'Variable por robot', 'time': 'Variable en el tiempo'}
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
                     'axes.edgecolor': '#999', 'legend.frameon': False, 'figure.dpi': 150})


def style_ax(ax):
    ax.tick_params(colors='#444')


# ---------------------------------------------------------------- 1. trazas lambda2
def fig_traces():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, tau in zip(axes, (0.1, 0.3)):
        t = np.arange(int(30 / sim.DT)) * sim.DT
        for spec, arm in ((None, '0_none'), (sim.HeurComp(0.04), '1_heur04'),
                          (learned.NNComp('models/nn_r1.npz'), '4_nn')):
            r = sim.simulate(N=10, eps=0.3, tau_max=tau, mode='const', comp=spec, seed=1003, T=30)
            ax.plot(t, r['lam'], color=COLOR[arm], lw=1.8, label=LABEL[arm])
        ax.axhline(0.3, color='#444', ls='--', lw=1)
        ax.text(29.5, 0.31, 'ε = 0.3', ha='right', va='bottom', color='#444')
        ax.set_title(f'N = 10, ε = 0.3, τ = {tau} s (constante)')
        ax.set_xlabel('t [s]'); style_ax(ax)
    axes[0].set_ylabel('λ₂ real')
    axes[0].set_ylim(0.15, 0.95)
    axes[0].legend(loc='upper right', fontsize=9)
    fig.tight_layout(); fig.savefig('figs/traces.png'); plt.close(fig)


# ---------------------------------------------------------------- 2. Tabla II
PAPER = [  # N eps tau var mean std min
    (5, 0.1, 0, 0, .104, .003, .099), (5, 0.1, 0.1, 0, .177, .023, .134), (5, 0.1, 0.1, 1, .126, .027, .081),
    (5, 0.1, 0.05, 0, .126, .013, .109), (5, 0.1, 0.05, 1, .123, .079, .082), (5, 0.3, 0, 0, .310, .008, .295),
    (5, 0.3, 0.1, 0, .458, .046, .400), (5, 0.3, 0.1, 1, .370, .083, .265), (5, 0.3, 0.05, 0, .359, .025, .315),
    (5, 0.3, 0.05, 1, .321, .026, .277), (10, 0.1, 0, 0, .103, .005, .088), (10, 0.1, 0.1, 0, .213, .030, .149),
    (10, 0.1, 0.1, 1, .129, .041, .075), (10, 0.1, 0.05, 0, .136, .015, .114), (10, 0.1, 0.05, 1, .105, .016, .078),
    (10, 0.3, 0, 0, .317, .009, .299), (10, 0.3, 0.1, 0, .603, .059, .492), (10, 0.3, 0.1, 1, .433, .100, .272),
    (10, 0.3, 0.05, 0, .340, .031, .343), (10, 0.3, 0.05, 1, .326, .042, .262)]


def table2_merged():
    ours = pd.read_csv('results/table2_summary.csv')
    ours = ours[ours['comp'] == 'heur']
    rows = []
    for N, eps, tau, var, m, s, mn in PAPER:
        mode = 'robot' if var else 'const'
        o = ours[(ours.N == N) & (ours.eps == eps) & (np.isclose(ours.tau_max, tau)) & (ours['mode'] == mode)].iloc[0]
        rows.append(dict(N=N, eps=eps, tau=tau, var=var, paper_mean=m, paper_std=s, paper_min=mn,
                         ours_mean=o['mean'], ours_std=o['std'], ours_min=o['min'],
                         paper_ratio=m / eps, ours_ratio=o['mean'] / eps))
    df = pd.DataFrame(rows)
    df.to_csv('results/table2_comparison.csv', index=False)
    return df


def fig_table2():
    df = table2_merged()
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(df))
    lab = [f"N{r.N} ε{r.eps} τ{r.tau}{'v' if r['var'] else ''}" for _, r in df.iterrows()]
    ax.bar(x - 0.2, df['paper_ratio'], 0.38, color='#2a78d6', label='Capelli et al. (ARGoS)')
    ax.bar(x + 0.2, df['ours_ratio'], 0.38, color='#eb6834', label='Réplica (integrador simple)')
    ax.axhline(1, color='#444', ls='--', lw=1)
    ax.set_xticks(x); ax.set_xticklabels(lab, rotation=60, ha='right', fontsize=8)
    ax.set_ylabel('mín λ₂ promedio / ε'); ax.legend(loc='upper left')
    ax.set_title('Tabla II: mínimo de λ₂ (media de 20 corridas) normalizado por ε, heurística κ = 0.04')
    style_ax(ax); fig.tight_layout(); fig.savefig('figs/table2.png'); plt.close(fig)


# ---------------------------------------------------------------- 3-6. barrido
def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    if len(x) < 2:
        return 0.0
    bs = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.percentile(bs, 97.5) - np.percentile(bs, 2.5)) / 2


def load_sweep():
    df = pd.read_csv('results/sweep_raw.csv')
    return df


def _lines(ax, df, ycol, ylabel, title, arms=ARMS, hline=None):
    taus = sorted(df['tau_max'].unique())
    for arm in arms:
        d = df[df['arm'] == arm]
        if not len(d):
            continue
        g = d.groupby('tau_max')[ycol]
        m = g.mean(); ci = g.apply(boot_ci)
        ax.errorbar(m.index, m.values, yerr=ci.values, color=COLOR[arm], lw=1.8, marker='o', ms=5,
                    capsize=2, label=LABEL[arm])
    if hline is not None:
        ax.axhline(hline, color='#444', ls='--', lw=1)
    ax.set_xlabel('τ_max [s]'); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10)
    ax.set_xticks(taus); style_ax(ax)


def fig_sweep_panels(df, N=10, eps=0.3):
    d = df[(df.N == N) & (df.eps == eps) & (df.tau_max <= 0.3)]
    d0 = d[d.tau_max == 0]
    for ycol, ylabel, fname, hl in (('min_lam', 'mín λ₂ (media ± IC95)', 'minlam', eps),
                                     ('viol_tol', f'tasa de violación (profundidad > {0.02})', 'viol', 0.05),
                                     ('gap_ss', 'conservadurismo: media(λ₂ − ε), 2ª mitad', 'cons', None),
                                     ('intr', 'intrusividad Σ‖u − u_des‖²Δt', 'intr', None)):
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
        for ax, mode in zip(axes, ('const', 'robot', 'time')):
            dm = pd.concat([d0, d[d['mode'] == mode]])
            _lines(ax, dm, ycol, ylabel if ax is axes[0] else '', f'{MODE_ES[mode]} (N={N}, ε={eps})', hline=hl)
        axes[-1].legend(fontsize=8, loc='best')
        fig.tight_layout(); fig.savefig(f'figs/sweep_{fname}_N{N}_e{eps}.png'); plt.close(fig)


def fig_pareto(df):
    d = df[(df.tau_max > 0) & (df.tau_max <= 0.3)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (N, eps) in zip(axes, ((10, 0.3), (10, 0.1))):
        dd = d[(d.N == N) & (d.eps == eps)]
        for arm in ARMS:
            a = dd[dd.arm == arm]
            if not len(a):
                continue
            for tau, g in a.groupby('tau_max'):
                ax.scatter(g['viol_tol'].mean(), g['gap_ss'].mean(), color=COLOR[arm], s=30 + 200 * tau, alpha=0.85,
                           edgecolor='white', linewidth=1, label=LABEL[arm] if tau == 0.05 else None)
        ax.axvline(0.05, color='#444', ls='--', lw=1)
        ax.set_xlabel('tasa de violación (profundidad > 0.02)'); ax.set_ylabel('conservadurismo media(λ₂ − ε)')
        ax.set_title(f'N={N}, ε={eps}; tamaño ∝ τ_max (0.05–0.3 s), todos los modos', fontsize=10)
        style_ax(ax)
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig('figs/pareto.png'); plt.close(fig)


def fig_ood(df):
    d = df[(df.N == 10) & (df.eps == 0.3) & (df.tau_max.isin([0.3, 0.4]))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, ycol, yl in zip(axes, ('viol_tol', 'gap_ss'), ('tasa de violación', 'conservadurismo media(λ₂ − ε)')):
        g = d.groupby(['arm', 'tau_max'])[ycol].mean().unstack()
        x = np.arange(len(ARMS))
        ax.bar(x - 0.2, [g.loc[a, 0.3] if a in g.index else 0 for a in ARMS], 0.38, color='#2a78d6', label='τ=0.3 (entrenado)')
        ax.bar(x + 0.2, [g.loc[a, 0.4] if a in g.index else 0 for a in ARMS], 0.38, color='#eb6834', label='τ=0.4 (OOD)')
        ax.set_xticks(x); ax.set_xticklabels([LABEL[a] for a in ARMS], rotation=25, ha='right', fontsize=8)
        ax.set_ylabel(yl); style_ax(ax)
    axes[0].axhline(0.05, color='#444', ls='--', lw=1); axes[0].legend(fontsize=8)
    fig.suptitle('Fuera de distribución: τ_max = 0.4 s nunca visto en entrenamiento (N=10, ε=0.3, 3 modos)', fontsize=10)
    fig.tight_layout(); fig.savefig('figs/ood.png'); plt.close(fig)


# ---------------------------------------------------------------- 7. predictor
def fig_predictor():
    info = json.load(open('models/nn_r1.json'))
    pt = pd.DataFrame(info['per_tau'])
    tc = (pt.tau_lo + pt.tau_hi) / 2
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    ax.plot(tc, pt.worst, color='#eb6834', marker='o', lw=1.8, label='inflado heurístico 2·v_max·τ')
    ax.plot(tc, pt.rmse_naive, color='#2a78d6', marker='o', lw=1.8, label='RMSE sin predecir (Δx̂ = 0)')
    ax.plot(tc, pt.rmse_pred, color='#008300', marker='o', lw=1.8, label='RMSE del predictor')
    ax.set_xlabel('AoI τ [s]'); ax.set_ylabel('[m]'); ax.set_title('Error de predicción del desplazamiento vs AoI', fontsize=10)
    ax.legend(fontsize=8); style_ax(ax)
    ax = axes[1]
    c = np.array(info['c_own']); q = np.array(info['q_own']); cp = np.array(info['c_pair']); qp = np.array(info['q_pair'])
    tt = np.linspace(0, 0.45, 100)
    ax.plot(tt, 2 * sim.UMAX * (tt + 0.04), color='#eb6834', lw=1.8, label='heurística 2·v_max·(τ+κ), κ=0.04')
    ax.plot(tt, 2 * sim.UMAX * tt, color='#eb6834', lw=1.2, ls=':', label='peor caso puro 2·v_max·τ')
    ax.plot(tt, learned.margin_eval(c, q, tt), color='#008300', lw=1.8, label='margen conformal m_own(τ)')
    ax.plot(tt, learned.margin_eval(cp, qp, tt), color='#1baf7a', lw=1.8, ls='--', label='margen conformal m_pair(τ)')
    ax.set_xlabel('AoI τ [s]'); ax.set_ylabel('inflado de distancia [m]')
    ax.set_title('Margen aprendido (α = 0.05) vs inflado heurístico', fontsize=10); ax.legend(fontsize=8); style_ax(ax)
    fig.tight_layout(); fig.savefig('figs/predictor.png'); plt.close(fig)


def summary_tables(df):
    d = df[(df.tau_max > 0) & (df.tau_max <= 0.3)]
    g = d.groupby('arm').agg(viol_tol=('viol_tol', 'mean'), viol_strict=('viol', 'mean'), depth=('depth', 'mean'),
                             cons=('gap_ss', 'mean'), min_lam=('min_lam', 'mean'), intr=('intr', 'mean')).reset_index()
    g.to_csv('results/summary_by_arm.csv', index=False)
    g2 = d.groupby(['arm', 'mode']).agg(viol_tol=('viol_tol', 'mean'), cons=('gap_ss', 'mean'),
                                        intr=('intr', 'mean')).reset_index()
    g2.to_csv('results/summary_by_arm_mode.csv', index=False)
    g3 = d.groupby(['arm', 'tau_max']).agg(viol_tol=('viol_tol', 'mean'), cons=('gap_ss', 'mean'),
                                           min_lam=('min_lam', 'mean'), intr=('intr', 'mean')).reset_index()
    g3.to_csv('results/summary_by_arm_tau.csv', index=False)
    ood = df[df.tau_max == 0.4].groupby('arm').agg(viol_tol=('viol_tol', 'mean'), cons=('gap_ss', 'mean')).reset_index()
    ood.to_csv('results/summary_ood.csv', index=False)
    return g, g2, g3, ood


if __name__ == '__main__':
    fig_table2()
    fig_predictor()
    fig_traces()
    df = load_sweep()
    fig_sweep_panels(df, 10, 0.3)
    fig_sweep_panels(df, 10, 0.1)
    fig_sweep_panels(df, 5, 0.3)
    fig_pareto(df)
    fig_ood(df)
    g, g2, g3, ood = summary_tables(df)
    pd.set_option('display.width', 250)
    print(g.round(3).to_string()); print(g2.round(3).to_string()); print(g3.round(3).to_string()); print(ood.round(3))
