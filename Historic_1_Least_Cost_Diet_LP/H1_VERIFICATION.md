
# Historic 01 - Implementation Verification

## Environment

- Operating system: Windows 11
- Python version: 3.12.10
- Verification date: 19 December 2026

## Reproduction Results

Both H1a and H1b were independently executed on a separate
computer and reproduced the reported headline results.

| Experiment | Reproduced result |
|---|---|
| H1a Custom Simplex | USD 39.66/year |
| H1a HiGHS | USD 39.66/year |
| H1b Monthly observations | 153 |
| H1b 2022 CoNA | LKR 428.1/day |
| H1b 2022 CoCA | LKR 104.9/day |

## Automated Verification

The verify_results.py script provides six automated checks:

1. Agreement between Simplex and HiGHS optimal costs.
2. Reproduction of the historical Stigler benchmark.
3. Satisfaction of the nine saved historical nutrient constraints.
4. Complete monthly coverage from January 2013 to September 2025.
5. Valid monthly costs and consistent CoNA/CoCA ratios.
6. Reproduction of the reported 2022 mean costs.

Run from the Historic 01 folder after generating the outputs:

    py -3.12 verify_results.py

## Test Results

- Tests executed: 6
- Tests passed: 6
- Tests failed: 0

## Limitations

The tests validate saved numerical results and benchmark
consistency. They do not independently rerun the optimisation
algorithms or verify every Sri Lankan basket constraint.

## Contribution

Janakan Mahendran independently reproduced the experiments,
integrated and executed the automated verification script,
and documented the results.

The verification script was developed with AI assistance.
The original group optimisation algorithms remain unchanged.
