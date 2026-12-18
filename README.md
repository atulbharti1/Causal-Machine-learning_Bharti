# Debiased Difference-in-Differences

Final project for Causal Machine Learning (GRAD-E1487), Hertie School, Fall 2026.
Author: Atul Bharti (A.Bharti@students.hertie-school.org)

The project asks a simple question: when parallel trends holds only for units
with similar covariates, and those covariates affect trends and treatment in
nonlinear ways, can machine learning adjust for them without breaking
inference? It answers the question with double/debiased machine learning
(DML) for difference-in-differences (DiD) and a Monte Carlo study in three
parts:

- **Baseline study.** Eleven estimators are compared on the same simulated
  data: naive DiD, two-way fixed effects, outcome regression and inverse
  probability weighting with gradient boosting, doubly robust DiD with linear
  models, and DML-DiD with four learners (lasso, gradient boosting, a neural
  network and a random forest). The neural network and random forest are also
  run without cross-fitting, to isolate what cross-fitting does.
- **Overlap stress test.** A parameter γ pushes propensity scores towards 0
  and 1. As overlap weakens, lasso DML-DiD is compared with an oracle that
  knows the true nuisance functions. This separates problems caused by the
  data from problems caused by estimation.
- **Learned weights.** Two neural networks with the same architecture and a
  shared representation of the covariates are compared. One estimates a
  propensity score and inverts it (Dragonnet-style); the other learns the
  control weights directly with a Riesz loss (RieszNet-style).

Because the data are simulated, the true effect is known, so bias, RMSE and
the coverage of confidence intervals can be measured exactly.

## Main findings

- Linear adjustment is not enough when trends are nonlinear, and plugging
  machine-learning predictions into standard formulas gives intervals that are
  far too narrow (46% coverage).
- DML-DiD with cross-fitting gives close to nominal coverage (92% with lasso).
  Cross-fitting matters most for learners that memorize the data: the random
  forest falls from 84% to 37% coverage without it.
- Weak overlap costs every estimator precision, but only estimated nuisances
  lose validity: the oracle keeps 95% coverage while lasso DML-DiD falls to
  70%.
- Learning the weights directly does not reduce bias, but keeps standard
  errors honest: at the weakest overlap the Riesz head covers 85.5% of the
  time, against 54.5% for the propensity head.

## Setup

The environment is pinned in `pyproject.toml` and `uv.lock` (Python 3.12 or
newer). With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Without uv, the same packages can be installed with pip:

```bash
pip install -r requirements.txt
```

The report is built with [Quarto](https://quarto.org) and needs a LaTeX
distribution, which Quarto can install:

```bash
quarto install tinytex
```

## Running

Set the working directory to this folder, then:

**1. Run the notebook.** This loads the simulation results, builds the tables
and figures, and saves them to `report_assets/`.

```bash
uv run jupyter nbconvert --to notebook --execute --inplace final_project.ipynb
```

The notebook can also be opened in VS Code or Jupyter and run cell by cell.

By default (`RUN_SIMULATION = False` in the first cell), the notebook reads
the saved results in `results/` and runs in under a minute. To rerun the full
Monte Carlo study from scratch, set `RUN_SIMULATION = True`. This takes about
3.5 hours on a laptop with two CPU cores and reproduces the saved files
exactly, because every random draw uses a fixed seed.

**2. Build the report.**

```bash
uv run quarto render final_report.qmd
```

This creates `final_report.pdf` from the tables and figures in
`report_assets/`.

## What the notebook contains

The notebook follows the order of the method:

| Part | Functions | What it does |
|---|---|---|
| Data-generating process | `selection_index`, `propensity`, `trend`, `effect`, `simulate`, `true_att` | Simulates two-period panels with nonlinear selection and trends; computes the true ATT |
| Learners | `make_learners`, `fit_nuisances`, `cross_fit` | Builds the five learners and fits the two nuisance functions with 5-fold cross-fitting |
| Estimators | `dr_did`, `naive_did`, `twfe_linear`, `or_did`, `ipw_did` | DML-DiD and the comparison estimators, each with a standard error |
| Neural networks | `TwoHeadNet`, `_losses`, `fit_predict`, `cross_fit_net`, `dr_did_weights` | The shared two-head network, its two training losses, early stopping and cross-fitting |
| Simulation | `replicate`, `net_replicate`, `oracle_replicate`, `overlap_replicate`, `weight_diagnostics`, `run_or_load` | One replication of each study, and the loop that runs or loads them |
| Summaries | `summarize` | Bias, SD, mean SE, RMSE and coverage for each estimator |
| Outputs | table and figure cells | Tables 1–2 and Figures 1–2, saved to `report_assets/` |

## Simulation settings

| Study | Overlap γ | Replications | Saved in |
|---|---|---|---|
| Baseline, 11 estimators | 0.75 | 400 | `results/main.csv` |
| Overlap, lasso DML-DiD and oracle | 0.5, 0.75, 1.25, 2, 3 | 500 per level | `results/overlap.csv` |
| Overlap, two neural networks | 0.5, 0.75, 1.25, 2, 3 | 200 per level | `results/overlap_nets.csv` |
| Weight diagnostics | 3 | 10 | `results/weights.csv` |

Each sample has n = 2,000 units and five covariates. Nuisances are
cross-fitted with K = 5 folds and propensity scores are clipped to
[0.01, 0.99]. The networks use two hidden layers of 128 units, Adam (learning
rate 1e-3, weight decay 1e-4), batches of 256 and early stopping on a 20%
validation split. The Riesz loss has a ridge penalty of 0.02.

## Repository layout

```
.
├── README.md              this file
├── final_report.pdf       the report (5 pages + references)
├── final_report.qmd       Quarto source of the report
├── references.bib         bibliography
├── apa.csl                APA 7 citation style
├── final_project.ipynb    all code: simulation, estimators, networks,
│                          Monte Carlo study, tables and figures
├── results/               saved Monte Carlo results
│   ├── main.csv           baseline study
│   ├── overlap.csv        overlap study, lasso and oracle
│   ├── overlap_nets.csv   overlap study, neural networks
│   └── weights.csv        weight diagnostics
├── report_assets/         outputs of the notebook, read by the report
│   ├── table1.csv, table1.png
│   ├── table2.csv
│   ├── overlap_summary.csv
│   ├── figure1.pdf, figure1.png          overlap stress test
│   └── nn_architecture.pdf, nn_architecture.png
├── pyproject.toml         project and pinned dependencies
├── uv.lock                exact versions of every package
├── requirements.txt       the same dependencies for pip
└── .gitignore
```

The saved results are committed, so every table and figure can be checked
without rerunning the simulations.

## Code style

The Python code follows PEP 8, checked with `pycodestyle`.

## Glossary

| Term | Plain meaning |
|---|---|
| Difference-in-differences (DiD) | Compares how outcomes change for treated units with how they change for untreated units |
| Parallel trends | Without treatment, both groups would have changed by the same amount on average |
| Conditional parallel trends | Parallel trends holds only among units with the same covariates X |
| ATT | Average treatment effect on the treated: the average effect for the units that actually received the programme |
| Nuisance function | A function that must be estimated to get the effect but is not of interest itself; here the trend m(X) and the propensity score p(X) |
| Trend m(X) | How much an untreated unit's outcome changes, given its covariates |
| Propensity score p(X) | The probability that a unit is treated, given its covariates |
| Overlap | Every type of treated unit has comparable untreated units; weak overlap means propensities close to 0 or 1 |
| Control weight | p/(1 − p): how much each untreated unit counts when it stands in for the treated |
| Outcome regression | Estimates the effect by predicting what the treated would have experienced without treatment |
| Inverse probability weighting (IPW) | Estimates the effect by reweighting untreated units to look like the treated |
| Doubly robust (DR) | Combines both; consistent if either the trend model or the propensity model is correct |
| Regularization bias | The bias left when a flexible model is plugged directly into an estimator |
| DML | Double/debiased machine learning: an orthogonal score plus cross-fitting, so machine learning can estimate the nuisances without biasing inference |
| Neyman orthogonality | The estimate is insensitive to small errors in the nuisances; its bias is a product of two errors |
| Cross-fitting | Fitting the nuisances on some folds and predicting on another, so no unit is predicted by a model trained on it |
| Riesz representer | The function that turns the trend into the ATT; for DiD it is the control weight p/(1 − p) |
| Riesz loss | A loss whose minimizer is the Riesz representer, so the weights can be learned without estimating a propensity |
| Dragonnet-style network | A shared network that predicts the propensity score and inverts it into a weight |
| RieszNet-style network | A shared network that learns the weight directly with the Riesz loss |
| Oracle | The same estimator given the true nuisance functions; the best any estimator could do |
| Monte Carlo study | Repeating a simulation many times to measure how an estimator behaves on average |
| Bias | Average difference between the estimate and the true effect |
| RMSE | Root mean squared error; combines bias and noise |
| Coverage | How often the 95% confidence interval contains the true effect; it should be close to 95% |
| Coefficient of variation (CV) | Standard deviation divided by the mean; here, how spread out the weights are |