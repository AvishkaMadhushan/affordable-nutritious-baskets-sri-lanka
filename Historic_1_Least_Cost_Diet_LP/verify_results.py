
"""Verify the generated results of Historic 01 experiments."""

import csv
import math
import unittest
from pathlib import Path

OUTPUTS = Path(__file__).resolve().parent / "outputs"


def read_csv(relative_path):
    """Load a result CSV as a list of dictionaries."""
    with (OUTPUTS / relative_path).open(
        encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


class TestHistoric1Results(unittest.TestCase):

    def test_solver_agreement(self):
        """Check that Simplex and HiGHS produce the same optimal cost."""
        rows = read_csv("h1_stigler/lp_optimal_diet.csv")
        self.assertGreater(len(rows), 0)

        simplex = sum(
            float(row["dollars_per_day_simplex"])
            for row in rows
        )
        highs = sum(
            float(row["dollars_per_day_highs"])
            for row in rows
        )

        self.assertAlmostEqual(simplex, highs, places=8)

    def test_stigler_benchmark(self):
        """Check the reproduced historical annual cost."""
        rows = read_csv("h1_stigler/lp_optimal_diet.csv")

        annual_cost = sum(
            float(row["annual_dollars_highs"])
            for row in rows
        )

        self.assertAlmostEqual(annual_cost, 39.66, places=2)

    def test_nutrient_constraints(self):
        """Check that the saved H1a solution satisfies all requirements."""
        rows = read_csv(
            "h1_stigler/nutrient_supply_and_shadow_prices.csv"
        )

        self.assertEqual(len(rows), 9)

        for row in rows:
            requirement = float(row["requirement"])
            supplied = float(row["LP_optimum"])

            self.assertGreaterEqual(
                supplied + 1e-6,
                requirement,
                msg=f"Constraint failed: {row['nutrient']}"
            )

    def test_monthly_coverage(self):
        """Check for missing or duplicate monthly observations."""
        rows = read_csv("h1_srilanka/cona_coca_monthly.csv")

        expected_months = [
            f"{year}-{month:02d}-01"
            for year in range(2013, 2026)
            for month in range(1, 13)
            if year != 2025 or month <= 9
        ]

        actual_months = [row["month"] for row in rows]

        self.assertEqual(len(actual_months), 153)
        self.assertEqual(sorted(actual_months), expected_months)

    def test_monthly_costs_and_ratios(self):
        """Check positive, finite costs and consistent cost ratios."""
        rows = read_csv("h1_srilanka/cona_coca_monthly.csv")

        self.assertEqual(len(rows), 153)

        for row in rows:
            cona = float(row["CoNA_LKR_day"])
            coca = float(row["CoCA_LKR_day"])
            ratio = float(row["CoNA_over_CoCA"])

            self.assertTrue(math.isfinite(cona))
            self.assertTrue(math.isfinite(coca))
            self.assertTrue(math.isfinite(ratio))

            self.assertGreater(cona, 0)
            self.assertGreater(coca, 0)
            self.assertGreaterEqual(cona + 1e-6, coca)

            self.assertAlmostEqual(
                ratio, cona / coca, places=6
            )

    def test_2022_benchmark(self):
        """Check the reported 2022 mean Sri Lankan costs."""
        rows = read_csv("h1_srilanka/cona_coca_monthly.csv")

        data_2022 = [
            row for row in rows
            if row["month"].startswith("2022-")
        ]

        self.assertEqual(len(data_2022), 12)

        mean_cona = sum(
            float(row["CoNA_LKR_day"])
            for row in data_2022
        ) / 12

        mean_coca = sum(
            float(row["CoCA_LKR_day"])
            for row in data_2022
        ) / 12

        self.assertAlmostEqual(mean_cona, 428.1, places=1)
        self.assertAlmostEqual(mean_coca, 104.9, places=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
