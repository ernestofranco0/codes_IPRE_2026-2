"""Ejecución en paralelo de configuraciones del simulador."""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
import sim

_COMP_CACHE = {}


def make_comp(spec):
    """spec: ('none',) | ('heur', kappa) | ('nn', path, alpha) | ('nn0', path) | ('qr', path, alpha)"""
    key = tuple(spec)
    if key in _COMP_CACHE:
        return _COMP_CACHE[key]
    kind = spec[0]
    if kind == 'none':
        c = sim.Compensator()
    elif kind == 'heur':
        c = sim.HeurComp(spec[1])
    else:
        import learned
        if kind == 'nn':
            c = learned.NNComp(spec[1], use_margin=True)
        elif kind == 'nn0':
            c = learned.NNComp(spec[1], use_margin=False)
        elif kind == 'qr':
            c = learned.QRComp(spec[1])
        else:
            raise ValueError(kind)
    _COMP_CACHE[key] = c
    return c


def _work(job):
    cfg, spec, extra = job
    comp = make_comp(spec)
    r = sim.simulate(comp=comp, **cfg, **extra)
    r['spec'] = list(spec)
    r['_key'] = _key(job)
    if 'lam' in r and not extra.get('keep_lam', False):
        r['lam_sub'] = r['lam'][::25].astype(np.float32).tolist()
        del r['lam']
    return r


def _key(job):
    cfg, spec, extra = job
    return (tuple(sorted(cfg.items())), tuple(spec))


def run_jobs(jobs, nproc=2, desc='', ckpt=None, budget_s=None):
    """Si ckpt se da, los resultados se acumulan en ese pickle y los trabajos ya
    hechos se saltan. Si budget_s se agota, lanza TimeoutError (se relanza después)."""
    import pickle
    t0 = time.time()
    done = {}
    if ckpt and os.path.exists(ckpt):
        done = pickle.load(open(ckpt, 'rb'))
    todo = [j for j in jobs if _key(j) not in done]
    print(f'[{desc}] pendientes {len(todo)}/{len(jobs)}', flush=True)
    k = 0
    if todo:
        with Pool(nproc) as p:
            it = p.imap_unordered(_work, todo, chunksize=1)
            for r in it:
                k += 1
                done[r['_key']] = r
                if ckpt and (k % 40 == 0):
                    pickle.dump(done, open(ckpt + '.tmp', 'wb')); os.replace(ckpt + '.tmp', ckpt)
                if k % 50 == 0 or k == len(todo):
                    print(f'[{desc}] {k}/{len(todo)} {time.time()-t0:.0f}s', flush=True)
                if budget_s and time.time() - t0 > budget_s:
                    p.terminate()
                    break
    if ckpt:
        pickle.dump(done, open(ckpt + '.tmp', 'wb')); os.replace(ckpt + '.tmp', ckpt)
    if k < len(todo):
        raise TimeoutError(f'{len(todo)-k} pendientes')
    return [done[_key(j)] for j in jobs]


def summarize(results, keys=('N', 'eps', 'tau_max', 'mode', 'comp')):
    import pandas as pd
    rows = []
    for r in results:
        rows.append({k: r[k] for k in keys} | dict(seed=r['seed'], min_lam=r['min_lam'],
                                                   viol=r['viol'], gap_ss=r['gap_ss'], intr=r['intr'],
                                                   spec=json.dumps(r['spec'])))
    return pd.DataFrame(rows)
