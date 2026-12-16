# Procedencia de los artefactos de `results/`

`results/v3/` guarda la campaña de 30 semillas, el conjunto BBOB de 1,080 instancias y
los análisis de sensibilidad. `results/` guarda las features de la suite, los resúmenes
del espacio de features y algunos artefactos de la fase piloto de 10 semillas.

**Regla: las cifras del manuscrito salen de los artefactos que lee
`verify_paper_numbers.py`**, que las comprueba una por una y falla si alguna se desvía.

## Artefactos superados (NO usar para las cifras del texto)

| Archivo | Qué contiene | Reemplazado por | Diferencia |
|---|---|---|---|
| `instance_space_summary.json` | Separación proceso/BBOB con **216** instancias sintéticas (una por función y dimensión) | `v3/instance_space_v3.json` (1,080) | instancias de proceso cuyo vecino más cercano es de proceso: 159/164 aquí, **155/164** en v3 |
| `henyg_check.json` (solo `winners`, `gaps`) | Brechas del control de codificación con **10** semillas | `v3/baselines_process_30seeds.csv` (filas `HENYG_*`) | CMA-ES: 1.31/1.65 aquí, **1.32/1.34** con 30 semillas. El campo `nn` (vecinos f02/f10/f16) **sí** es vigente: lo recalcula `run_offline_recompute.py` y lo cita el texto |

## Cómo detectar una desviación

```bash
make verify        # 308 cantidades del manuscrito contra los artefactos
make verify-models # siete chequeos físicos contra anclas externas y los 164 testigos de alcanzabilidad
```

Ambos fallan ruidosamente.

## Resúmenes, controles y verificación

Cada criterio está escrito en la cabecera de su script. El `Makefile` indica qué modo de
cada script corre `make reproduce`.

| Script | Qué produce |
|---|---|
| `run_offline_recompute.py` | `lambda_sweep_summary.json`, `lambda_sweep_extra.json`, `instance_space_projection.csv`, `instance_space_summary.json`, `henyg_check.json` (`nn`, `n_rugged`, `verdict`), `dispersion_all.json`, `dispersion_all_per_case.json` |
| `run_b3_gate.py` | `v3/b3_gate.json` y `v3/b3_gate_frozen.json`: la compuerta del mapeo de familias a funciones BBOB |
| `run_b3_nn_lists.py` | `v3/b3_nn_lists.json`: lista completa de funciones vecinas por familia y la lectura adicional de la compuerta sin dos features de dispersión |
| `run_b2_extras.py` | Claves L1, IC bootstrap y `reading` de `v3/b2_analysis.json`, y `SI/tables/b2_constrained.tex` |
| `run_tie_rule_sensitivity.py` | `v3/tie_rule_sensitivity.json`: tau de Kendall con la regla de empates idxmin |
| `run_seed_regression.py` | `v3/seed_regression.json`: regresión de 10 contra 30 semillas |
| `run_seed_regression_recheck.py` | `v3/seed_regression_recheck_runs.csv` y `v3/seed_regression_recheck.json`: 2,160 corridas repetidas, todas idénticas al archivo de 30 semillas |
| `run_a5_null_control.py` | `v3/a5_null_control_v4b.json`: calibración del control nulo con los tamaños de clúster de la suite |
| `run_hen_fixed_charge.py` | `v3/hen_fixed_charge_runs.csv`, `v3/hen_saturating_30seeds.csv` y `v3/hen_fixed_charge.json`: mecanismo del cargo fijo en las redes y lectura de la suite con la codificación saturada |
| `run_model_verification.py` | `v3/model_verification.json`: siete chequeos físicos por familia. En REACTOR compara el punto nominal de Seborg, cuenta estados contra un barrido independiente, contrasta la estabilidad con una simulación dinámica y comprueba el amortiguamiento. Guarda además, como dato descriptivo sin criterio, las ventanas de temperatura de chaqueta del reactor nominal con tres estados y con un estado inestable (`ventanas_de_rechazo_nominal_K`), que cita el SI |
| `run_attainability_audit.py` | `v3/attainability.json`: un diseño testigo por instancia (164 de 164) |
| `run_milp_best_known.py` | `milp_best_known.json`: cotejo del MILP de las redes con el mejor diseño conocido de cada caso (servicios más costo fijo contra el óptimo del MILP, y costo anual total del mejor diseño y del diseño del MILP); `make verify-models` lo corre |
| `run_taborek_continuity.py` | `v3/taborek_continuity.json`: continuidad de las correlaciones de Taborek en los bordes de banda con los coeficientes del modelo y con los impresos (a1 del arreglo a 45 grados, b2 del arreglo a 90 grados); `make verify-models` lo corre |
| `make_si_best_designs.py` | `v3/best_designs.json` y `SI/tables/best_designs.tex`: lectura física del mejor diseño de cada caso base (en REACTOR, también estados y amortiguamiento) |
| `audit_reproducibility.py --write-definitions` | `instance_definitions.json`: parámetros y peso de penalización de cada instancia, que la batería compara en cada corrida |

## Análisis de sensibilidad (exploratorios)

Cada uno tiene su diseño, y su criterio cuando lo hay, en el encabezado del script, más un
script de cifras derivadas. Los que vuelven a correr optimizadores dejan sus corridas en
CSV; `make sensitivity` regenera todos los JSON desde esos CSV sin volver a correr
optimizadores.

| Script | Corridas | Qué produce |
|---|---|---|
| `run_sens_tie_tolerance.py` | ninguna | `v3/sens_tie_tolerance.json`: empates a 1e-3 y 1e-2 relativos |
| `run_a2_posthoc.py` | ninguna | `v3/a2_posthoc.json`: post-hoc de Friedman (21 pares, Holm), Wilcoxon sobre la brecha relativa, brechas por familia con bootstrap, IC de Welch y Holm de A1 |
| `run_b1_restart_counts.py` | 1,500 (IPOP/BIPOP instrumentados) | `v3/b1_restart_counts.csv` y `.json`: reinicios por corrida; reproduce `b1_sweep.csv` bit a bit |
| `run_pso_boundary.py` | 1,710 + 4,920 + 32,400 (más los controles de la reimplementación) | `v3/pso_reflect_30seeds.csv` (proceso y BBOB, columna `domain`), `v3/pso_boundary_runs_{a,b,c}.csv.gz` (registros por corrida: punto óptimo, fracciones en cota), `v3/pso_boundary_runs_meta.json`, `v3/pso_boundary.json`. `--analyze` lee los registros, no el pickle de la corrida |
| `run_cmaes_normalized.py` | 4,920 proceso + 32,400 BBOB + 3,576 R-STDS + controles | `v3/cmaes_normalized_30seeds.csv` y `v3/cmaes_normalized.json`; `v3/cmaes_normalized_margin_check.csv` (120 corridas del diagnóstico de márgenes, que `--analyze` lee sin volver a correr) |
| `run_sensitivity_extras.py` | ninguna | `v3/sensitivity_extras.json`: Holm, p por familia, tau e IC por lectura; bootstrap de semillas de las cuotas; líderes por caso base y probabilidades exactas; resumen de reinicios; ubicación de los óptimos BBOB; lectura no circular de los mejores conocidos; lectura conjunta, tau sobre rangos medios, perfil de tolerancia (la tabla del SI sale desde el 2026-11-21 de `performance_profiles.json`) y corridas sin punto evaluable |
| `run_scaling_clusters.py` | ninguna | `v3/scaling_clusters.json` y `SI/tables/sens_scaling_clusters.tex`: efecto de la escala unitaria de CMA-ES por caso base, con los criterios C1 y C2 de su cabecera |
| `run_performance_profiles.py` | ninguna | `v3/performance_profiles.json`: perfiles de desempeño de las medianas por suite y configuración (en BBOB, relativos a la precisión f − f_opt), pruebas P1 a P3 a una tolerancia de 0.1, cruce exacto de PSO sobre CMA-ES y las fracciones de `SI/tables/sens_tolerance.tex` |
| `run_win_concentration.py` | ninguna | `v3/win_concentration.json` y `SI/tables/win_{contrasts,families}.tex`: p de Welch y de Holm de los siete optimizadores en las once filas de la Tabla 2, victorias por familia, cuota fuera de FLASH y paso inicial de CMA-ES frente al ancho de cada variable |
| `run_nearest_winner.py` | ninguna | `v3/nearest_winner.json`: acierto del ganador de las instancias BBOB más cercanas (una y cinco) frente a elegir siempre CMA-ES, en la configuración principal y con los dos cambios, con intervalo por caso base |
| `run_effect_sizes.py` | ninguna | `v3/effect_sizes.json`: W de Kendall de la prueba de Friedman y correlación biserial por rangos de las pruebas de rangos con signo; reproduce los p guardados |
| `make_si_sensitivity_tables.py` | ninguna | `SI/tables/sens_*.tex`, incluida `sens_family_gaps.tex` (`sens_readings.tex` es la Tabla 2 del texto principal) |

**Resultado de los criterios.** PSO con reflexión gana 15.9 % del proceso
(umbral 20 %) y falla su criterio. CMA-ES en coordenadas unitarias gana 61.6 % (umbral
50 %) y el contraste de PSO queda en p = 0.080, así que también falla.

## Figuras

| Script | Qué produce |
|---|---|
| `make_fig_profiles.py` | `figures/fig_performance_profiles` (perfiles de desempeño por suite y configuración, Figura 4). Solo lee `v3/performance_profiles.json`; `make figures` lo corre |
| `make_fig_si_taborek.py` | `figures/fig_si_taborek` (continuidad de Taborek, figura del SI). Solo lee `v3/taborek_continuity.json`; `make figures` lo corre |
| `make_figs_overview_mechanism.py` | `figures/fig_overview` (panorama de la suite y del protocolo, Figura 1), `figures/fig_transfer_readings` (tau de Kendall por lectura de la Tabla 2, Figura 5) y `figures/fig_boundary_mechanism` (costo de la reflexión para PSO por caso base y su relación con la fracción del mejor diseño en una cota, Figura 3). Solo lee `v3/baselines_process_30seeds.csv`, `v3/stats_v3.json`, `v3/pso_boundary.json`, `v3/sensitivity_extras.json`, `v3/sens_tie_tolerance.json` y `v3/hen_fixed_charge.json`; `make figures` lo corre |
