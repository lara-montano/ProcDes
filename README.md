# ProcDes v1.0.0 — a benchmark suite of chemical process design instances

Open, license-free suite of **164 chemical process design instances**
across six unit-operation families, with a uniform black-box interface,
optimizer baselines for seven methods, and the analysis code behind the
accompanying paper.

Everything here runs in pure Python. No commercial simulator, no license.

## What this is for

Metaheuristics for process design are usually selected on the strength of
comparative evidence gathered on synthetic testbeds such as BBOB. This suite
exists so that the same comparison can be made on process design problems.
The headline result of the accompanying paper is that how far CMA-ES leads on
the process instances depends on how it scales its variables, a choice that
hardly moves the shares on BBOB. With the main configuration CMA-ES wins 49 % of
the process instances, DE 29 % and PSO 17 %, against 63 %, 8 % and 3 % on
BBOB. With a unit-scaled CMA-ES it wins 62 % of the process instances, and with
a reflecting PSO as well, 65 % of the process instances and 63 % of the BBOB
instances.

## Install

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps ioh==0.3.22      # see note below
```

Python 3.11 and the pinned versions matter. `pflacco` requires `numpy < 2`
while `ioh` declares `numpy >= 2`, so pip cannot resolve both in one pass and
`ioh` is installed with `--no-deps`. It operates correctly with numpy 1.24.4:
`f(x_opt) == f_opt` exactly on f1, f8, f15, f21. This recipe was verified from
an empty virtual environment.

**Set one BLAS thread per process.** The `Makefile` does it for you. Without
it, several worker processes each spawn a full thread pool, and the
`eigh` call at the core of CMA-ES slows by three orders of magnitude at
`d = 75`. Results also stop being bit-reproducible across threading modes.

## Quick start

```python
from la1.portfolio import column

inst = column.load_all()[0]        # COL_EASY, d = 4
print(inst.name, inst.d, inst.bounds)

import numpy as np
from la1.sampling import sobol_design
X = sobol_design(inst.bounds, 256, seed=7)
res = inst.evaluate(X)             # res.y, res.status, res.seconds
print("clean fraction:", (res.status == 0).mean())
```

## The instance contract

Every instance exposes bounds, variable types, a black-box `evaluate`, and a
**four-level status per evaluation** — the part most benchmark suites collapse
into a single "infeasible" flag:

| status | meaning |
|---|---|
| 0 `OK` | clean evaluation, specification met |
| 1 `NO_CONVERGE` | the underlying solver returned no objective (hidden constraint) |
| 2 `FLAGGED` | objective returned, but a secondary operating window is violated (the analogue of a simulator warning) |
| 3 `SPEC` | clean evaluation that violates a specification |

Distinguishing 1 from 3 matters: they have different prevalence and different
cost, and an optimizer that treats them alike is discarding information.

## Composition

| Family | Base cases | Variants | Dimensions | Case data |
|---|---|---|---|---|
| HEN — heat-exchanger networks | 3 | 24 | 8, 27, 75 | 2H2C is Example 1 of Yee & Grossmann (1990); 3H3C and 5H5C were constructed for this suite (3H3C takes its utility prices from Björk & Westerlund 2002, Example 3); cost coefficients chosen for this suite |
| STHE — shell-and-tube exchangers | 4 | 27 | 12 | Caputo et al. (2008); one case constructed here |
| COLUMN — short-cut distillation | 3 | 22 | 4 | relative volatility, feed, purity and recovery targets chosen for this suite; Fenske/Underwood/Gilliland model, via Molokanov et al. (1971) |
| REACTOR — non-isothermal CSTR trains | 3 | 24 | 4, 6, 10 | kinetics and reactor data of Seborg et al. (2011); conversion targets, temperature ceiling, damping threshold and the volume scaling of the jacket conductance chosen for this suite |
| FLASH — flash cascades | 3 | 24 | 4, 6, 8 | Rachford–Rice; Antoine data from NIST; feed and prices chosen for this suite |
| BATCH — batch temperature profiles | 3 | 24 | 5, 10, 20 | parameters chosen for this suite |
| **Total** | **19** | **145** | **4–75** | |

Three `HENYG_*` instances ship as **controls, not suite members**: they encode
the same three networks with a feasible-by-construction repair, and exist to
test whether results depend on the encoding.

**Variants are not independent problems.** They perturb operating conditions
of a base case; their measured dispersion is 0.38–0.65 of the between-case
distance in five families, and only 0.18 in HEN, where the largest network has
almost no feasible sampled point (5 of 20,480) and the penalty term dominates. Statistics over all
164 instances overstate independence — the paper's inference therefore treats
the 19 base cases as clusters. Use `load_all()` alone if you want independent
problems.

Seven of the 152 candidate variants are discarded when the suite is built:
three are degenerate (constant objective or too few evaluable points) and four
have a specification that no design in the box can meet. For each of the 164
instances that remain, `results/v3/attainability.json` stores a witness design
that meets every specification, and `results/instance_definitions.json`
freezes its parameters and penalty weight.

## Reproducing the published evidence

```bash
make reproduce      # audit + stats + figures + number check, from the released CSVs
```

That regenerates `results/v3/stats_v3.json`, the sensitivity analyses and the
figures from the stored run data, and then verifies that the numbers cited in
the paper match the artifacts. It does not re-run the optimizers.

To re-run the optimization campaigns from scratch (~4 h on 8 cores for the
baselines, ~3 h for the BBOB landscape features):

```bash
make baselines
make features
```

Both are resumable: they skip completed work if interrupted.

## Layout

```
la1/                 the package: instance contract, sampling, features, portfolio
results/             evidence from the published runs (CSV/JSON)
results/v3/          the 30-seed campaign and all hardening experiments
figures/             figures as published (PDF + inspection PNG)
manuscrito/          LaTeX source of the paper and its supplementary material,
                     which verify_paper_numbers.py reads
audit_reproducibility.py   suite integrity battery (8 checks)
run_model_verification.py  physics checks per family (7 checks)
run_attainability_audit.py one witness design per instance
verify_paper_numbers.py    cross-checks the manuscript and its supplementary
                           material against the artifacts
run_*.py             one driver per experiment
```

## Known limitations

Stated here as well as in the paper, because they determine what the suite can
and cannot answer:

- The six families are reduced models: closed-form or short-cut formulations,
  none of which calls a rigorous flowsheet simulator. Part of the case data is
  chosen for this suite (see the composition table).
- In the heat-exchanger networks an exchanger disappears from the cost only
  when its coordinate is exactly zero. Optimizers that never place a
  coordinate exactly on a bound cannot delete a unit; the paper measures how
  much this decides. In the published baselines, 22.5 of the 28.5 process
  wins of PSO, which projects onto the bounds, are networks. When you compare
  optimizers on HEN, report their bound handling, or also run the saturating
  variant of the encoding that `run_hen_fixed_charge.py` ships, which removes
  the requirement.
- In the reactor trains every design with more than one steady state, or
  with an unstable one, is a hidden constraint; that removes 25 % to 29 % of
  the box of each base case. Roots are bracketed on a grid of 2,048
  temperatures, so two roots closer than one grid step, next to a fold, can be
  missed.
- In the flash cascades the last active stage of each best-known design sits
  at the lowest pressure of the box, which acts as the vacuum limit.
- The verification battery tests the physics of each evaluator; it does not
  certify the cost models. `make_si_best_designs.py` prints the best-known
  design of every base case so that they can be read.
- Variants are partially redundant (above); HEN variants are effectively one
  instance sampled eight times at `d = 75`.
- The suite covers unit-operation design. Flowsheet-level problems with
  recycles are not represented.
- Extreme-barrier is the only hidden-constraint policy in the baselines.
- Landscape features are the cheap ELA set; the silhouette by winning
  optimizer is negative in every projection tried, so the instance-space map
  is a visualization, not a selection tool.

## Citing

If you use the suite, please cite the paper (reference to be added on
acceptance) and this repository, with the version you used (this is v1.0.0).

## License

Code (the `la1` package, all `run_*.py`, `make_*.py`, `audit_*.py`,
`verify_*.py`) is released under the **MIT License** — see `LICENSE`.

Data and figures (`results/`, `figures/`) are released under
**CC BY 4.0** — see `LICENSE-DATA`.

Case data for several families is taken from published sources and attributed
in the table above, in the source files, and in the paper; those are factual
values reported in the cited works. The vendored modules in `la1/vendor/` are
the authors' own code from companion projects and fall under the same MIT
terms.
