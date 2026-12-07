# Entrega final IPRE — CBF para conectividad bajo retardos

Réplica de Capelli, Fouad, Beltrame, Sabattini, *Decentralized Connectivity Maintenance
with Time Delays using Control Barrier Functions* (ICRA 2021) y reemplazo de su heurística
de retardo `δ_ij = d_ij + 2·v_max·(τ+κ)` por un predictor aprendido (una sola red
condicionada en la AoI) con margen conformal.

## Archivos
- `Entrega_final_IPRE_CBF_retardos.pptx` / `.pdf` — presentación (20 láminas).
- `sim.py` — simulador: integrador simple, λ2-CBF + colisión, QP por robot, retardos
  (constante / variable por robot / variable en el tiempo), heurística del paper.
- `learned.py` — features, MLP (torch para entrenar, numpy para inferencia), calibración
  conformal por bins de AoI, compensadores `nn`, `nn0`, `qr`.
- `train.py` — recolección de datos (ronda heurística + ronda DAgger), entrenamiento y calibración.
- `run_table2.py` — réplica de la Tabla II (κ = 0.04, 20 semillas) + brazo sin compensación.
- `sweep.py` — selección de κ* por configuración y barrido de 6 brazos (checkpoint reanudable:
  `python3 sweep.py <segundos>` repetidamente).
- `figs.py` — figuras y tablas resumen (`results/summary_*.csv`).
- `build_pptx.js` — generador de la presentación (pptxgenjs); lee los CSV y el JSON del modelo.
- `results/` — todas las corridas (`table2_raw.csv`, `kappa_raw.csv`, `sweep_raw.csv`) y resúmenes.
- `models/nn_r1.npz` + `.json` — predictor final (ronda DAgger) y calibración; `nn_r0` es la ronda 0.
- `figs/` — PNG usados en la presentación.

## Reproducir
```
pip install numpy scipy pandas matplotlib torch quadprog
python3 run_table2.py          # ~8 min (2 núcleos)
python3 train.py               # ~5 min
python3 sweep.py 580           # repetir hasta que termine (~1.5 h en 2 núcleos)
python3 figs.py
PPTX_SKILL=<ruta skill pptx> node build_pptx.js   # o usar el pptx ya generado
```

## Parámetros clave
R = 1 m, d_min = 0.25 m, v_max = 0.2 m/s (caja), σ = R⁴/ln2, α(h) = h, Δt = 10 ms, T = 30 s.
Violación = (ε − mín λ2)⁺ > 0.02 (piso de muestreo medido sin retardo). Conformal α = 0.05.
