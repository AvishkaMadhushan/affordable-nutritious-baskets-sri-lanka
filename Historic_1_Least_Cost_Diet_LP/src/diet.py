"""
diet.py - Cost of the Diet (CotD) linear programme for Sri Lanka, in the form used by
Koenen et al. (2024, Front. Nutr. 11:1425749, eqs. 1-7):

    min   sum_i c_i x_i                                   (1) cost, LKR/day
    s.t.  sum_i a_in x_i >= b_n^lo        for all n        (2) nutrient minimums
          sum_i a_in x_i <= b_n^up        for all n        (3) nutrient maximums
          x_i / p_i >= f_lo               for all i        (4) min servings   (f_lo = 0, as in Koenen)
          x_i / p_i <= f_hi               for all i        (5) max servings   (f_hi = 3, as in Koenen)
          sum_{i in I_g} x_i / p_i <= s_g for all g        (6) group servings (s_g = 15, as in Koenen)
          sum_i x_i <= w                                   (7) total food weight

Data: 33 Sri Lankan retail foods priced monthly by the Department of Census and Statistics
(food-price-forecasting-main/data/food_prices.xlsx). Nutrient contents a_in come from the USDA
SR Legacy tables shipped with Least-Cost-Diet-Optimiser-main (food.csv, food_nutrient.csv). The
food list, USDA mapping and nutrient requirements are identical to Development 1 (basket.py) so
both developments use the same basket problem.

Assumptions (README section "Assumptions"):
  * portion size p_i = cap_g / 3, so that f_hi = 3 servings reproduces the per-food caps;
  * w = 2000 g edible food per adult per day (Koenen's per-person w values are in their
    supplementary material, which is not in the provided folder);
  * one reference adult instead of Koenen's household of five (the household requirement
    tables are in the same unavailable supplement).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from common import DATA, LCD_REPO, load_monthly_prices

BASKET = [
    ("Rice ‐ (Kekulu white)", "Rice kekulu white", "cereal", 169756, 1.0, 400),
    ("Rice ‐ (Nadu‐White)",   "Rice nadu white",   "cereal", 169760, 1.0, 400),
    ("Rice ‐ (Samba)",        "Rice samba",        "cereal", 169756, 1.0, 400),
    ("Wheat flour",           "Wheat flour",       "cereal", 169761, 1.0, 250),
    ("Kurakkan flour",        "Kurakkan flour",    "cereal", 172023, 1.0, 150),
    ("Dhal ‐ Misoor",         "Dhal (red lentil)", "pulse",  174284, 1.0, 150),
    ("Green gram",            "Green gram",        "pulse",  174256, 1.0, 100),
    ("Cowpea",                "Cowpea",            "pulse",  173758, 1.0, 100),
    ("Gram",                  "Chickpea",          "pulse",  173756, 1.0, 100),
    ("Chicken",               "Chicken",           "animal", 171447, 1.0, 150),
    ("Hen",                   "Eggs",              "animal", 171287, 0.05, 100),
    ("Kelavalla",             "Tuna (kelavalla)",  "animal", 175159, 1.0, 150),
    ("Milk powder",           "Milk powder",       "animal", 173454, 0.4, 60),
    ("Coconut oil",           "Coconut oil",       "fat",    171412, 0.92, 40),
    ("Potatoes",              "Potatoes",          "starchy", 170026, 1.0, 300),
    ("Mannioc",               "Cassava",           "starchy", 169985, 1.0, 300),
    ("Sweet Potatoes",        "Sweet potato",      "starchy", 168482, 1.0, 300),
    ("Bread fruit",           "Breadfruit",        "starchy", 171714, 1.0, 300),
    ("Jak and jak seeds",     "Jackfruit",         "starchy", 174687, 1.0, 200),
    ("Carrot",                "Carrot",            "veg",    170393, 1.0, 200),
    ("Beans",                 "Green beans",       "veg",    169961, 1.0, 200),
    ("Cabbage",               "Cabbage",           "veg",    169975, 1.0, 200),
    ("Sweet pumpkin",         "Pumpkin",           "veg",    168448, 1.0, 200),
    ("Tomatoes",              "Tomato",            "veg",    170457, 1.0, 200),
    ("Brinjal",               "Brinjal",           "veg",    169228, 1.0, 200),
    ("Bandakka",              "Okra",              "veg",    169260, 1.0, 200),
    ("Bitter gourd",          "Bitter gourd",      "veg",    168393, 1.0, 200),
    ("Beetroot",              "Beetroot",          "veg",    169145, 1.0, 200),
    ("Banana ‐ Seeni",        "Banana",            "fruit",  173944, 1.0, 200),
    ("Papaw",                 "Papaya",            "fruit",  169926, 1.0, 200),
    ("Red onions",            "Red onion",         "veg",    170499, 1.0, 60),
    ("Bombay onions",         "Big onion",         "veg",    170000, 1.0, 60),
    ("Sugar",                 "Sugar",             "sugar",  169655, 1.0, 40),
]

REQUIREMENTS = {
    "Energy_kcal":   ([1008, 2047, 2048], 2030, 2500),
    "Protein_g":     ([1003], 50, None),
    "Fat_g":         ([1004], 34, 97),
    "Fibre_g":       ([1079], 25, None),
    "Calcium_mg":    ([1087], 1000, 2500),
    "Iron_mg":       ([1089], 8, 45),
    "Zinc_mg":       ([1095], 11, 40),
    "Magnesium_mg":  ([1090], 420, None),
    "Potassium_mg":  ([1092], 3400, None),
    "VitaminC_mg":   ([1162], 90, 2000),
    "VitaminA_ugRAE": ([1106], 900, 3000),
    "Thiamin_mg":    ([1165], 1.2, None),
    "Riboflavin_mg": ([1166], 1.3, None),
    "Niacin_mg":     ([1167], 16, 35),
    "VitaminB6_mg":  ([1175], 1.3, 100),
    "Folate_ugDFE":  ([1190, 1177], 400, None),
    "VitaminB12_ug": ([1178], 2.4, None),
}

F_LO, F_HI, S_G = 0.0, 3.0, 15.0           # Koenen et al. (2024) section 2.3.2
W_MAX_G = 2000.0                            # assumption, see module docstring


def basket_table() -> pd.DataFrame:
    bt = pd.DataFrame(BASKET, columns=["sl_item", "food", "group", "fdc_id", "kg_per_unit", "cap_g"])
    bt["portion_g"] = bt.cap_g / F_HI
    return bt


def build_nutrient_matrix(force: bool = False) -> pd.DataFrame:
    """A (foods x nutrients): nutrient content per 1 kg of food, from USDA SR Legacy."""
    out = DATA / "nutrients_per_kg.csv"
    if out.exists() and not force:
        return pd.read_csv(out, index_col=0)
    bt = basket_table()
    fn = pd.read_csv(LCD_REPO / "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"], low_memory=False)
    fn = fn[fn.fdc_id.isin(set(bt.fdc_id))]
    desc = pd.read_csv(LCD_REPO / "food.csv").set_index("fdc_id")["description"]
    rows = {}
    for _, r in bt.iterrows():
        sub = fn[fn.fdc_id == r.fdc_id].set_index("nutrient_id")["amount"]
        vals = {}
        for name, (nids, _, _) in REQUIREMENTS.items():
            v = np.nan
            for nid in nids:
                if nid in sub.index and pd.notna(sub[nid]):
                    v = float(sub[nid]); break
            vals[name] = 0.0 if np.isnan(v) else max(v, 0.0) * 10.0     # per 100 g -> per kg
        vals["usda_description"] = desc.get(r.fdc_id, "")
        rows[r.food] = vals
    A = pd.DataFrame(rows).T
    A.index.name = "food"
    A.to_csv(out)
    return A


def basket_prices(prices: pd.DataFrame | None = None) -> pd.DataFrame:
    """Monthly prices in LKR per kg (rows = months, cols = foods)."""
    if prices is None:
        prices = load_monthly_prices()
    P = pd.DataFrame(index=prices.index)
    for _, r in basket_table().iterrows():
        kg = pd.Series(r.kg_per_unit, index=prices.index)
        if r.sl_item == "Milk powder":           # 2024 series is per 1 kg pack (see Dev 1 README)
            kg[(prices.index >= "2024-01-01") & (prices.index <= "2024-12-01")] = 1.0
        P[r.food] = prices[r.sl_item] / kg
    return P


class CotD:
    """Koenen-style CotD LP. solve(c, exclude=...) -> (x kg/day, cost) or (None, inf) if infeasible."""

    def __init__(self, A: pd.DataFrame | None = None, w_max_g: float = W_MAX_G, s_g: float = S_G,
                 req_scale: float = 1.0):
        A = build_nutrient_matrix() if A is None else A
        bt = basket_table()
        self.bt = bt
        self.foods = list(bt.food)
        self.n = len(self.foods)
        self.nutrients = list(REQUIREMENTS)
        self.A = A.loc[self.foods, self.nutrients].astype(float).values           # per kg
        p_kg = bt.portion_g.values / 1000.0
        self.lb = F_LO * p_kg
        self.ub = F_HI * p_kg
        rows, rhs, self.row_names = [], [], []
        for j, (name, (_, lo, up)) in enumerate(REQUIREMENTS.items()):
            if lo is not None:
                rows.append(-self.A[:, j]); rhs.append(-lo * req_scale); self.row_names.append(f"{name}>=")
            if up is not None:
                rows.append(self.A[:, j]); rhs.append(up * req_scale); self.row_names.append(f"{name}<=")
        for g in bt.group.unique():                                               # (6)
            m = (bt.group == g).values
            rows.append(np.where(m, 1.0 / p_kg, 0.0)); rhs.append(s_g); self.row_names.append(f"group_{g}<=")
        rows.append(np.ones(self.n)); rhs.append(w_max_g / 1000.0); self.row_names.append("weight<=")   # (7)
        self.A_ub = np.array(rows)
        self.b_ub = np.array(rhs)

    def solve(self, c, exclude=(), extra_bounds=None, duals=False):
        c = np.asarray(c, float)
        lb, ub = self.lb.copy(), self.ub.copy()
        for k in exclude:
            i = k if isinstance(k, (int, np.integer)) else self.foods.index(k)
            lb[i] = ub[i] = 0.0
        if extra_bounds is not None:
            lb = np.maximum(lb, extra_bounds[0]); ub = np.minimum(ub, extra_bounds[1])
            lb = np.minimum(lb, ub)
        res = linprog(c, A_ub=self.A_ub, b_ub=self.b_ub, bounds=np.column_stack([lb, ub]), method="highs")
        if res.status != 0:
            return (None, np.inf, None) if duals else (None, np.inf)
        x = np.clip(res.x, 0, None)
        if duals:
            # marginal LKR/day of tightening each <= row by one unit (HiGHS duals are <= 0)
            return x, float(res.fun), pd.Series(-res.ineqlin.marginals, index=self.row_names)
        return x, float(res.fun)

    def supply(self, x):
        return pd.Series(self.A.T @ x, index=self.nutrients)


if __name__ == "__main__":
    A = build_nutrient_matrix(force=True)
    m = CotD(A)
    P = basket_prices()
    x, cost, d = m.solve(P.iloc[-1].values, duals=True)
    print("Sep 2025 CotD (LKR/adult/day):", round(cost, 2))
    print((pd.Series(x, index=m.foods) * 1000).round(0)[lambda s: s > 0.5])
    print("binding rows:", d[d.abs() > 1e-6].round(3).to_dict())
    feas = [np.isfinite(m.solve(P.loc[t].values)[1]) for t in P.index]
    print("feasible months:", sum(feas), "/", len(feas))
