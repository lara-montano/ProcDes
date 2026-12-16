# LA1 — reproduccion de la evidencia publicada.
# Un hilo BLAS por proceso: sin esto, CMA-ES en d=75 se degrada x2000 por
# sobre-suscripcion de hilos y los resultados dejan de ser bit-reproducibles.
export OPENBLAS_NUM_THREADS = 1
export VECLIB_MAXIMUM_THREADS = 1
export OMP_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export PYTHONHASHSEED = 12345

PY ?= python

.PHONY: help audit features-summary space stats sensitivity analysis figures tables verify verify-models instance-space-v3 reproduce baselines features clean

help:
	@echo "make audit      - bateria de reproducibilidad de la suite (rapido)"
	@echo "make analysis   - todos los resumenes y estadisticos desde los CSV guardados"
	@echo "make sensitivity - analisis de sensibilidad exploratorios (desde CSV guardados)"
	@echo "make figures    - regenera las figuras del manuscrito"
	@echo "make tables     - regenera las tablas del SI"
	@echo "make verify     - comprueba los numeros del manuscrito vs artefactos"
	@echo "make reproduce  - audit + analysis + verify-models + figures + tables + verify"
	@echo "make verify-models - checks fisicos por familia (analitico/MILP/1a y 2a ley) y testigos de alcanzabilidad"
	@echo "make baselines  - RE-CORRE los optimizadores (~4 h, 8 nucleos)"
	@echo "make features   - RE-CORRE las features ELA de BBOB (~3 h)"

audit:
	$(PY) audit_reproducibility.py

# Resumenes del espacio de features (lambda, proyeccion, HENYG, dispersion)
features-summary:
	$(PY) run_offline_recompute.py
	$(PY) make_knob_table.py

# Mapeo familia -> funcion y espacio v3 (el modo --frozen va primero)
space: features-summary
	$(PY) run_instance_space_v3.py
	$(PY) run_b3_gate.py --frozen
	$(PY) run_b3_gate.py
	$(PY) run_b3_nn_lists.py

# Contrastes de suite y experimentos de endurecimiento
stats: space
	$(PY) run_a13_stats.py
	$(PY) run_family_sensitivity.py
	$(PY) run_tie_rule_sensitivity.py
	$(PY) run_seed_regression.py
	$(PY) run_seed_regression_recheck.py --analyze
	$(PY) run_b1_analysis.py
	$(PY) run_b4_grid.py --analyze
	$(PY) run_b2_constrained.py --analyze
	$(PY) run_b2_extras.py
	$(PY) run_b2_features.py --analyze

# Analisis de sensibilidad exploratorios:
# leen corridas guardadas; ninguno vuelve a correr optimizadores en este modo.
sensitivity: stats
	$(PY) run_sens_tie_tolerance.py
	$(PY) run_a2_posthoc.py
	$(PY) run_b1_restart_counts.py --summarize
	$(PY) run_pso_boundary.py --analyze
	$(PY) run_cmaes_normalized.py --analyze
	$(PY) run_sensitivity_extras.py
	$(PY) run_scaling_clusters.py
	$(PY) run_performance_profiles.py
	$(PY) run_hen_fixed_charge.py --analyze
	$(PY) run_hen_fixed_charge.py --suite-analyze
	$(PY) run_win_concentration.py
	$(PY) run_effect_sizes.py
	$(PY) run_nearest_winner.py

analysis: stats sensitivity

figures:
	$(PY) make_fig3_v3.py
	$(PY) make_fig_profiles.py
	$(PY) make_fig_si_taborek.py
	$(PY) make_fig_space_v3.py
	$(PY) make_figs_v3_extra.py
	$(PY) make_graphical_abstract.py
	$(PY) make_figs_overview_mechanism.py

tables:
	$(PY) make_si_tables.py
	$(PY) make_si_sensitivity_tables.py
	$(PY) make_si_best_designs.py
	$(PY) make_si_instance_parameters.py

verify:
	$(PY) verify_paper_numbers.py

instance-space-v3:
	$(PY) run_instance_space_v3.py

verify-models:
	$(PY) run_model_verification.py
	$(PY) run_attainability_audit.py --verify
	$(PY) run_milp_best_known.py
	$(PY) run_taborek_continuity.py

reproduce: audit analysis verify-models figures tables verify
	@echo "OK: evidencia regenerada y numeros del manuscrito verificados."

baselines:
	$(PY) run_v3_baselines.py

features:
	$(PY) run_v3_bbob_features.py

clean:
	rm -rf __pycache__ la1/__pycache__ la1/portfolio/__pycache__
