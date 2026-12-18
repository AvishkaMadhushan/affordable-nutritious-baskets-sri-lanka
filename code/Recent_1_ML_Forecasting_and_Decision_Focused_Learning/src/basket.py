"""
basket.py - Sri Lankan least-cost nutritious food basket (the downstream optimisation
problem used for predict-then-optimise / decision-focused learning).

Model (Stigler-type diet LP, as in the Least-Cost-Diet-Optimiser repo and Koenen et al. 2024, eq. 1-4):

    min_x  sum_i c_i x_i                       (cost, LKR/day; c_i = LKR per kg, x_i = kg/day)
    s.t.   sum_i a_in x_i >= b_n^lo            (nutrient lower bounds)
           sum_i a_in x_i <= b_n^up            (nutrient upper bounds, where defined)
           0 <= x_i <= u_i                     (portion caps)

Nutrient composition a_in comes from the USDA FoodData Central SR Legacy tables that ship
with the Least-Cost-Diet-Optimiser repo (food.csv, food_nutrient.csv). Each Sri Lankan
CCPI item is mapped to the closest SR Legacy entry (see BASKET table). This mapping, the
unit conversions and the portion caps are documented assumptions (README, section 6).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from common import DATA, LCD_REPO, load_monthly_prices

# --------------------------------------------------------------------------------------
# sl_item (exact column in food_prices.xlsx) | short | group | fdc_id | kg per price unit | cap g/day
#   kg-per-unit: 1.0 = price per kg. Eggs are priced per egg (assume 50 g edible egg).
#   Milk powder is priced per 400 g pack except calendar-year 2024, where the series jumps
#   ~2.4x and back again in 2025-01; we treat 2024 values as per-1 kg pack (see README).
#   Coconut oil is priced per bottle/litre; we assume 1 L = 0.92 kg.
# --------------------------------------------------------------------------------------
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

# --------------------------------------------------------------------------------------
# Nutrient requirements for one reference adult per day.
# Micronutrient lower bounds and upper limits are taken unchanged from the
# Least-Cost-Diet-Optimiser repo's constraints.csv (US DRI adult values). The repo's
# energy/protein/fat rows are for a 75 kg athlete in caloric surplus, so they are replaced:
#   energy 2030-2500 kcal: 2030 kcal is the energy norm used for Sri Lanka's official
#       poverty line (DCS); 2500 kcal upper bound is an assumption to keep baskets realistic
#   protein >= 50 g (assumption: ~0.83 g/kg x 60 kg, WHO/FAO/UNU safe level)
#   fat 15-35 % of energy => 34-97 g (assumption: WHO/FAO acceptable range)
#   fibre: repo value 38 g is an adult-male AI that is infeasible with the item caps here; 25 g used.
# nutrient name -> (USDA nutrient ids in priority order, lower, upper)
# --------------------------------------------------------------------------------------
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


def basket_table() -> pd.DataFrame:
    return pd.DataFrame(BASKET, columns=["sl_item", "food", "group", "fdc_id", "kg_per_unit", "cap_g"])


def build_nutrient_matrix(force: bool = False) -> pd.DataFrame:
    """Returns A (foods x nutrients), nutrient content per 1 kg of food."""
    out = DATA / "basket_nutrients_per_kg.csv"
    if out.exists() and not force:
        return pd.read_csv(out, index_col=0)
    bt = basket_table()
    ids = set(bt.fdc_id)
    fn = pd.read_csv(LCD_REPO / "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"],
                     low_memory=False)
    fn = fn[fn.fdc_id.isin(ids)]
    food = pd.read_csv(LCD_REPO / "food.csv")
    desc = food.set_index("fdc_id")["description"]
    rows = {}
    for _, r in bt.iterrows():
        sub = fn[fn.fdc_id == r.fdc_id].set_index("nutrient_id")["amount"]
        vals = {}
        for name, (nids, _, _) in REQUIREMENTS.items():
            v = np.nan
            for nid in nids:
                if nid in sub.index and pd.notna(sub[nid]):
                    v = float(sub[nid]); break
            vals[name] = 0.0 if np.isnan(v) else v * 10.0      # per 100 g -> per kg
        vals["usda_description"] = desc.get(r.fdc_id, "")
        rows[r.food] = vals
    A = pd.DataFrame(rows).T
    A.index.name = "food"
    A.to_csv(out)
    return A


def basket_prices(prices: pd.DataFrame | None = None) -> pd.DataFrame:
    """Monthly prices converted to LKR per kg for the basket foods (rows=months, cols=foods)."""
    if prices is None:
        prices = load_monthly_prices()
    bt = basket_table()
    P = pd.DataFrame(index=prices.index)
    for _, r in bt.iterrows():
        kg = pd.Series(r.kg_per_unit, index=prices.index)
        if r.sl_item == "Milk powder":
            kg[(prices.index >= "2024-01-01") & (prices.index <= "2024-12-01")] = 1.0
        P[r.food] = prices[r.sl_item] / kg
    return P


class BasketLP:
    """Least-cost basket LP solved with HiGHS (scipy). Also exposes the `.solve(c)` interface
    expected by the predopt-benchmarks DFL layers (SPOlayer, DBBlayer, FenchelYoung ...)."""

    def __init__(self, A: pd.DataFrame | None = None, caps_g=None):
        if A is None:
            A = build_nutrient_matrix()
        bt = basket_table()
        self.foods = list(bt.food)
        self.nutrients = list(REQUIREMENTS)
        self.A = A.loc[self.foods, self.nutrients].astype(float).values      # n_food x n_nut (per kg)
        caps = bt.cap_g.values if caps_g is None else np.asarray(caps_g)
        self.ub = caps / 1000.0                                               # kg/day
        A_ub, b_ub = [], []
        for j, (name, (_, lo, up)) in enumerate(REQUIREMENTS.items()):
            if lo is not None:
                A_ub.append(-self.A[:, j]); b_ub.append(-lo)
            if up is not None:
                A_ub.append(self.A[:, j]); b_ub.append(up)
        self.A_ub = np.array(A_ub)
        self.b_ub = np.array(b_ub)
        self.n = len(self.foods)

    def solve(self, c, return_status=False):
        c = np.asarray(c, dtype=float)
        res = linprog(c, A_ub=self.A_ub, b_ub=self.b_ub, bounds=list(zip(np.zeros(self.n), self.ub)),
                      method="highs")
        if res.status != 0:
            if return_status:
                return None, res
            raise RuntimeError(f"Basket LP failed: {res.message}")
        x = np.clip(res.x, 0, None)
        return (x, res) if return_status else x

    def cost(self, c, x):
        return float(np.dot(c, x))

    def nutrient_supply(self, x):
        return pd.Series(self.A.T @ x, index=self.nutrients)


if __name__ == "__main__":
    A = build_nutrient_matrix(force=True)
    print(A.round(1).to_string())
    lp = BasketLP(A)
    P = basket_prices()
    x, res = lp.solve(P.iloc[-1].values, return_status=True)
    print(res.message, "cost LKR/day =", round(res.fun, 2))
    print(pd.Series(x * 1000, index=lp.foods).round(0)[lambda s: s > 0])
