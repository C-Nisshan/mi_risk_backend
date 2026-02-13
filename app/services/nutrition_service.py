import requests
import os
from app.config import Config

'''
# APP_ID = "your_edamam_app_id"
# APP_KEY = "your_edamam_API_key"

APP_ID = Config.EDAMAM_APP_ID
APP_KEY = Config.EDAMAM_APP_KEY

def get_fat_content(food_name, weight_grams):
    food_name = food_name.replace("_", " ")

    query = f"{weight_grams} grams {food_name}"

    url = "https://api.edamam.com/api/nutrition-data"
    params = {
        "app_id": APP_ID,
        "app_key": APP_KEY,
        "ingr": query
    }

    try:
        response = requests.get(url, params=params)
        data = response.json()

        print("Edamam response:", data)  # debug

        if "totalNutrients" not in data:
            return None   # not 0

        fat = data["totalNutrients"].get("FAT", {}).get("quantity")

        if fat is None:
            return None

        return round(fat, 2)

    except Exception as e:
        print("Nutrition API error:", e)
        return None
'''

USDA_API_KEY = Config.USDA_API_KEY

SEARCH_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"
DETAIL_URL = "https://api.nal.usda.gov/fdc/v1/food/{}"

def get_fat_content(food_name, weight_grams):
    try:
        # Clean model output
        food_name = food_name.lower().replace("_", " ")

        # -------------------------
        # STEP 1: Search for food
        # -------------------------
        search_params = {
            "api_key": USDA_API_KEY,
            "query": food_name,
            "pageSize": 1
        }

        search_response = requests.get(SEARCH_URL, params=search_params)
        search_data = search_response.json()

        if "foods" not in search_data or not search_data["foods"]:
            return None

        fdc_id = search_data["foods"][0]["fdcId"]

        # -------------------------
        # STEP 2: Get food details
        # -------------------------
        detail_url = DETAIL_URL.format(fdc_id)
        detail_params = {"api_key": USDA_API_KEY}

        detail_response = requests.get(detail_url, params=detail_params)
        detail_data = detail_response.json()

        nutrients = detail_data.get("foodNutrients", [])

        # Find Total Fat (nutrient name varies slightly)
        fat_per_100g = None
        for nutrient in nutrients:
            name = nutrient.get("nutrient", {}).get("name", "")
            if "Total lipid (fat)" in name:
                fat_per_100g = nutrient.get("amount")
                break

        if fat_per_100g is None:
            return None

        # USDA values are usually per 100g
        fat_total = (fat_per_100g / 100) * weight_grams

        return round(fat_total, 2)

    except Exception as e:
        print("USDA API error:", e)
        return None
