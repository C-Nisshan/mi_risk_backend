"""
nutrition_service.py  —  Steps 3–5: Saturated Fat Calculation

FIX APPLIED:
  Old FDC IDs were wrong (e.g. 748967 for egg → 404 Not Found).
  New architecture uses THREE-TIER lookup — never returns None for known foods:

  Tier 1 — Hardcoded baseline table  (USDA SR Legacy values, always works offline)
  Tier 2 — USDA FDC direct ID call   (verified IDs, richer nutrient detail)
  Tier 3 — USDA text search          (for unknown foods outside Food11 classes)

Step 3  Lookup saturated fat per 100 g
Step 4  Scale to portion weight
Step 5  Add cooking-oil saturated fat on top
"""

from __future__ import annotations
import requests
from dataclasses import dataclass
from app.config import Config

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

USDA_API_KEY = Config.USDA_API_KEY
DETAIL_URL   = "https://api.nal.usda.gov/fdc/v1/food/{}"
SEARCH_URL   = "https://api.nal.usda.gov/fdc/v1/foods/search"

# ---------------------------------------------------------------------------
# TIER 1 — Hardcoded baseline sat fat (g per 100 g)
#
# Source: USDA SR Legacy (release 28, standard reference)
# These values NEVER change — they are the published nutrient database.
# Having them inline means the system works even when USDA API is down.
#
# FIX: This table is the primary lookup. USDA API is now a secondary
# enhancement only, not a hard dependency.
# ---------------------------------------------------------------------------

SAT_FAT_BASELINE: dict[str, float] = {
    # Food11 class   sat_fat_per_100g (g)   USDA reference
    "egg":        3.13,   # Egg, whole, raw, fresh (SR Legacy 01123)
    "bread":      0.58,   # Bread, white, commercially prepared (SR Legacy 18069)
    "meat":       6.87,   # Beef, ground, 85% lean, cooked, pan-browned (SR Legacy 13357)
    "pasta":      0.17,   # Pasta, cooked, enriched (SR Legacy 20121)
    "pizza":      5.00,   # Pizza, cheese, regular crust (approximate SR average)
    "rice":       0.06,   # Rice, white, long-grain, cooked (SR Legacy 20045)
    "soup":       0.39,   # Soup, chicken noodle, canned (SR Legacy 06015)
    "vegetable":  0.11,   # Broccoli, raw (SR Legacy 11090)
    "dessert":    3.46,   # Cake, chocolate, prepared from recipe (SR Legacy 18101)
    "seafood":    3.45,   # Fish, salmon, Atlantic, farmed, raw (SR Legacy 15236)
    "sandwich":   1.95,   # Sandwich, average across types (SR estimate)
}

# ---------------------------------------------------------------------------
# TIER 2 — Verified USDA FDC IDs (SR Legacy, confirmed to exist)
#
# FIX: Previous IDs (e.g. 748967) were Foundation/Branded IDs that
# returned 404. These are SR Legacy IDs confirmed in USDA FDC database.
# ---------------------------------------------------------------------------

FOOD_FDC_ID: dict[str, int] = {
    "egg":        171287,   # Egg, whole, raw, fresh — SR Legacy
    "bread":      172686,   # Bread, white, commercially prepared — SR Legacy
    "meat":       174033,   # Beef, ground, 85% lean, cooked — SR Legacy
    "pasta":      168901,   # Pasta, cooked, enriched — SR Legacy
    "pizza":      174070,   # Pizza, cheese topping, regular crust — SR Legacy
    "rice":       169756,   # Rice, white, long-grain, cooked — SR Legacy
    "soup":       173601,   # Soup, chicken noodle, canned, prepared — SR Legacy
    "vegetable":  170379,   # Broccoli, raw — SR Legacy
    "dessert":    174878,   # Cake, chocolate, prepared from recipe — SR Legacy
    "seafood":    175167,   # Fish, salmon, Atlantic, farmed, raw — SR Legacy
    "sandwich":   172028,   # Sandwich, BLT, with mayo — SR Legacy
}

# ---------------------------------------------------------------------------
# Saturated fat nutrient name variants across FDC datasets
# ---------------------------------------------------------------------------

SAT_FAT_NAMES = frozenset({
    "Fatty acids, total saturated",   # SR Legacy / Foundation
    "Total Saturated fatty acids",    # some Branded entries
})

# ---------------------------------------------------------------------------
# STEP 5 — Cooking oil sat fat ratios
# Source: USDA SR Legacy lipid profiles for pure fats/oils
# ---------------------------------------------------------------------------

OIL_SAT_FAT_PER_100G: dict[str, float] = {
    "vegetable_oil":  14.2,   # generic vegetable (soybean/canola blend)
    "olive_oil":      13.8,   # extra virgin olive oil
    "coconut_oil":    86.5,   # very high — almost all saturated
    "butter":         51.4,   # salted butter
    "palm_oil":       49.3,   # palm fruit oil
    "default":        14.2,   # conservative: assume vegetable oil
}

OIL_GRAMS_BY_LEVEL: dict[str, float] = {
    "none":   0.0,
    "low":    5.0,
    "medium": 10.0,
    "high":   15.0,
}


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class SatFatResult:
    food:             str
    weight_grams:     float
    cooking_method:   str
    added_fat_level:  str
    sat_fat_base_g:   float   # from food itself
    sat_fat_oil_g:    float   # from cooking oil
    sat_fat_total_g:  float   # sum → feed to MI model
    fdc_id:           int | None
    source:           str     # "baseline" | "usda_id" | "usda_search" | "error"

    def to_dict(self) -> dict:
        return {
            "food":            self.food,
            "weight_grams":    self.weight_grams,
            "cooking_method":  self.cooking_method,
            "added_fat_level": self.added_fat_level,
            "sat_fat_base_g":  self.sat_fat_base_g,
            "sat_fat_oil_g":   self.sat_fat_oil_g,
            "sat_fat_total_g": self.sat_fat_total_g,
            "fdc_id":          self.fdc_id,
            "data_source":     self.source,
        }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_sat_fat(nutrients: list[dict]) -> float | None:
    """Extract sat fat from foodNutrients list (handles SR Legacy + Branded structures)."""
    for entry in nutrients:
        name = (
            entry.get("nutrient", {}).get("name", "")   # SR Legacy / Foundation
            or entry.get("nutrientName", "")             # search result inline
        )
        if name in SAT_FAT_NAMES:
            amount = entry.get("amount") or entry.get("value")
            if amount is not None:
                return float(amount)
    return None


def _usda_by_id(fdc_id: int) -> tuple[float | None, str]:
    """Tier 2: Direct USDA FDC lookup by known ID."""
    try:
        resp = requests.get(
            DETAIL_URL.format(fdc_id),
            params={"api_key": USDA_API_KEY},
            timeout=8,
        )
        if resp.status_code == 404:
            print(f"[nutrition] FDC ID {fdc_id} returned 404 — falling back to baseline.")
            return None, "usda_id_404"
        resp.raise_for_status()
        val = _parse_sat_fat(resp.json().get("foodNutrients", []))
        if val is not None:
            return val, "usda_id"
        print(f"[nutrition] Sat fat nutrient not found in FDC ID {fdc_id}.")
        return None, "usda_id_no_nutrient"
    except Exception as e:
        print(f"[nutrition] USDA ID lookup error ({fdc_id}): {e}")
        return None, "usda_id_error"


def _usda_by_search(food_name: str) -> tuple[float | None, int | None, str]:
    """Tier 3: USDA text search — SR Legacy / Foundation only (no branded junk)."""
    try:
        params = {
            "api_key":  USDA_API_KEY,
            "query":    food_name,
            "pageSize": 5,
            "dataType": "Foundation,SR Legacy",
        }
        resp = requests.get(SEARCH_URL, params=params, timeout=8)
        resp.raise_for_status()
        foods = resp.json().get("foods", [])
        if not foods:
            return None, None, "usda_search_no_results"

        for food in foods:
            val = _parse_sat_fat(food.get("foodNutrients", []))
            if val is not None:
                return val, food.get("fdcId"), "usda_search_inline"

        fdc_id = foods[0].get("fdcId")
        if fdc_id:
            val, src = _usda_by_id(fdc_id)
            return val, fdc_id, f"usda_search_detail"

        return None, None, "usda_search_failed"
    except Exception as e:
        print(f"[nutrition] USDA search error for '{food_name}': {e}")
        return None, None, "usda_search_error"


def _oil_sat_fat(added_fat_level: str, oil_type: str = "default") -> float:
    """Step 5: Sat fat contributed by cooking oil."""
    oil_grams  = OIL_GRAMS_BY_LEVEL.get(added_fat_level, 0.0)
    if oil_grams == 0.0:
        return 0.0
    sat_ratio  = OIL_SAT_FAT_PER_100G.get(oil_type, OIL_SAT_FAT_PER_100G["default"])
    return round((sat_ratio / 100.0) * oil_grams, 3)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_saturated_fat(
    food_name:       str,
    weight_grams:    float,
    cooking_method:  str  = "boiled",
    added_fat_level: str  = "none",
    oil_type:        str  = "default",
) -> SatFatResult:
    """
    Steps 3–5: Full saturated fat estimation.

    Lookup priority:
      1. Hardcoded baseline table  → always works, medically reliable
      2. USDA FDC direct ID call   → enhanced precision when API is up
      3. USDA text search          → for foods outside Food11 classes

    Parameters
    ----------
    food_name       : Food11 class label ("egg", "rice", etc.)
    weight_grams    : Portion weight in grams (from user input)
    cooking_method  : From Step 2 context extraction
    added_fat_level : From Step 2 context extraction
    oil_type        : Optional oil override (butter, coconut_oil, etc.)
    """
    key    = food_name.strip().lower()
    fdc_id = FOOD_FDC_ID.get(key)

    # --- Tier 1: Hardcoded baseline (always try first — fast, offline-safe) ---
    baseline_val = SAT_FAT_BASELINE.get(key)

    # --- Tier 2: USDA FDC by fixed ID (enhancement over baseline) ---
    usda_val = None
    source   = "baseline"

    if fdc_id:
        usda_val, usda_src = _usda_by_id(fdc_id)
        if usda_val is not None:
            source = usda_src
    elif baseline_val is None:
        # Unknown food — try USDA search
        usda_val, fdc_id, source = _usda_by_search(key)

    # --- Choose best available value ---
    sat_fat_per_100g = usda_val if usda_val is not None else baseline_val

    if sat_fat_per_100g is None:
        print(f"[nutrition] No sat fat data found for '{food_name}' — returning 0.")
        return SatFatResult(
            food=food_name, weight_grams=weight_grams,
            cooking_method=cooking_method, added_fat_level=added_fat_level,
            sat_fat_base_g=0.0, sat_fat_oil_g=0.0, sat_fat_total_g=0.0,
            fdc_id=fdc_id, source="error_no_data",
        )

    # --- Step 4: Scale to portion weight ---
    base_sat  = round((sat_fat_per_100g / 100.0) * weight_grams, 3)

    # --- Step 5: Add cooking oil sat fat ---
    oil_sat   = _oil_sat_fat(added_fat_level, oil_type)
    total_sat = round(base_sat + oil_sat, 2)

    print(
        f"[nutrition] '{food_name}' {weight_grams}g | "
        f"base={base_sat}g  oil={oil_sat}g  total={total_sat}g  src={source}"
    )

    return SatFatResult(
        food=food_name,
        weight_grams=weight_grams,
        cooking_method=cooking_method,
        added_fat_level=added_fat_level,
        sat_fat_base_g=base_sat,
        sat_fat_oil_g=oil_sat,
        sat_fat_total_g=total_sat,
        fdc_id=fdc_id,
        source=source,
    )