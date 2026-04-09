# SpringCraft Metaheuristics

A practical, reproducible benchmark of two classic population-based optimizers on a constrained engineering design problem:

- Particle Swarm Optimization (PSO)
- Differential Evolution (DE/rand/1/bin)

The project targets the spring weight minimization benchmark (3 variables, 4 nonlinear constraints, bounded search space), and focuses on:

- final solution quality,
- convergence speed,
- run-to-run robustness,
- feasibility rate under constraints.

## Why this project matters

Many optimization demos report one lucky run. This project uses Monte Carlo evaluation to show what performance actually looks like in practice across many independent stochastic runs.

It also compares two different optimization philosophies:

- **PSO**: velocity-based collective search with personal and social memory.
- **DE**: variation through vector differentials and greedy replacement.

## Project architecture

- `problem.py`  
  Objective, constraints, bounds, feasibility/violation metrics, and penalized evaluation.

- `algorithms.py`  
  PSO and DE implementations with per-iteration logs.

- `experiments.py`  
  Monte Carlo protocol, reproducible seeding, and raw output persistence.

- `analysis.py`  
  Final descriptive statistics, budget comparability checks, convergence aggregation, and plotting.

- `main.py`  
  CLI orchestration end-to-end.

## Constraint handling strategy

Both algorithms optimize the same penalized objective:

`F(x) = f(x) + penalty_coeff * total_violation(x)`

where total violation includes:

- sum of positive constraint violations `max(0, g_i(x))`,
- bound violations.

This keeps infeasible candidates in play (instead of hard rejection), while strongly penalizing larger violations.

## Boundary handling

- **PSO**: reflective boundary with velocity inversion (direction change).
- **DE**: explicit clipping strategy applied consistently.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py --runs 50 --max-iter 800 --output-dir outputs
```

## Useful CLI parameters

- `--runs` Monte Carlo runs per algorithm
- `--max-iter` iteration budget
- `--stagnation-patience`, `--stagnation-epsilon` secondary stop condition
- `--swarm-size`, `--de-population-size` population sizes
- `--pso-neighborhood` `ring` or `global`
- `--de-f`, `--de-cr` DE hyperparameters
- `--baseline-best-cost` external baseline for comparison table

## Outputs

The run produces:

- `outputs/runs_history.csv` and `.pkl`
- `outputs/final_statistics.csv`
- `outputs/budget_comparability.csv`
- `outputs/convergence_profile.csv`
- `outputs/baseline_comparison.csv`
- `outputs/convergence_pso_vs_de.png`
- `outputs/boxplot_final_costs.png`
- `outputs/feasibility_rate.png`

## Reproducibility notes

- Randomness uses `numpy.random.Generator(PCG64)`.
- Seeds are deterministic by run (`base_seed + run_id`).
- Budget comparability is tracked with objective-call counts (`eval_count`).
