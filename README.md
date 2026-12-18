# Affordable, nutritious food baskets in Sri Lanka

How much does it cost to meet a reference adult's nutritional needs when food prices and nutrient content vary? This branch contains the [Historic 2 analysis](Historic_2_Uncertainty_and_Multi_Objective/README.md), which models 33 foods sold in Sri Lanka and 17 nutritional requirements.

## Explore the results

The saved figures are available without installing Python.

| Question | Figure |
| --- | --- |
| How much extra does it cost to protect against price increases? | [Robust optimisation](Historic_2_Uncertainty_and_Multi_Objective/outputs/figures/fig3_robust.png) |
| How does the cost change as the required probability of meeting nutrient targets rises? | [Chance constraints](Historic_2_Uncertainty_and_Multi_Objective/outputs/figures/fig4_chance.png) |
| How does a tighter budget affect nutrient shortfalls? | [Cost and nutrient shortfall](Historic_2_Uncertainty_and_Multi_Objective/outputs/figures/fig5_pareto.png) |

## Reproduce the analysis

With Python 3.12 and the Windows Python launcher installed, open PowerShell at the repository root and run

```powershell
Set-Location .\Historic_2_Uncertainty_and_Multi_Objective
.\setup.ps1
.\run_all.ps1
```

Run setup once to create the virtual environment and install dependencies. Each run of `run_all.ps1` rewrites the [saved results](Historic_2_Uncertainty_and_Multi_Objective/outputs/). See the [Historic 2 README](Historic_2_Uncertainty_and_Multi_Objective/README.md) for data sources, individual scripts, assumptions and limitations.
