"""
cooking_context_service.py  —  Step 2: Context Extraction

Input  : food_name (str) from your Food11 model
Output : cooking_method, added_fat_level

Fallback chain (most → least reliable):
  1. Google Gemini 2.0 Flash  (text-only, food name only — no image needed)
  2. Rule-based defaults       (offline, always works)

FIX APPLIED:
  Old model  → gemini-1.5-flash   (404 — DEPRECATED / sunset)
  New model  → gemini-2.0-flash   (current stable, free tier available)
  Alt model  → gemini-1.5-flash-latest  (if 2.0 unavailable in your region)
"""

import os
import json
import re
import requests

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_METHODS    = {"raw", "boiled", "fried", "baked", "grilled"}
VALID_FAT_LEVELS = {"none", "low", "medium", "high"}

# FIX: Updated model names — gemini-1.5-flash was sunset in early 2026
# Try these in order until one works for your API key region:
GEMINI_MODELS = [
    "gemini-2.0-flash",           # Primary: current stable free model
    "gemini-2.0-flash-lite",      # Lighter variant
    "gemini-1.5-flash-latest",    # Fallback alias (may still resolve)
]

GEMINI_BASE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)

# ---------------------------------------------------------------------------
# Rule-based fallback — offline defaults per Food11 class
# (cooking_method, added_fat_level)
# These use the most common real-world preparation for each category
# ---------------------------------------------------------------------------
FOOD_COOKING_DEFAULTS: dict[str, tuple[str, str]] = {
    "egg":       ("boiled", "none"),    # Most eggs boiled or scrambled plain
    "bread":     ("baked",  "none"),    # Eaten plain; baking fat already in base
    "meat":      ("grilled","low"),     # Grilled with minimal oil
    "pasta":     ("boiled", "none"),    # Plain boiled
    "pizza":     ("baked",  "medium"),  # Pizza dough has oil; cheese adds fat
    "rice":      ("boiled", "none"),    # Plain boiled/steamed
    "soup":      ("boiled", "none"),    # Liquid-based, no frying
    "vegetable": ("raw",    "none"),    # Raw baseline is safest
    "dessert":   ("baked",  "medium"),  # Baked goods contain butter/oil
    "seafood":   ("grilled","low"),     # Grilled with light oil
    "sandwich":  ("raw",    "low"),     # Assembly only, light spread
}

_PROMPT = """
You are a clinical nutrition assistant estimating how a food is typically prepared.

Food name: "{food_name}"

Return ONLY a valid JSON object. No markdown fences, no explanation, no extra text.

{{
  "cooking_method": "<raw|boiled|fried|baked|grilled>",
  "added_fat_level": "<none|low|medium|high>",
  "reasoning": "<one sentence>"
}}

added_fat_level guide:
  none   = no oil/butter used (boiled, steamed, raw)
  low    = light spray/minimal oil (~5 g)
  medium = pan-fried with oil (~10 g)
  high   = deep-fried or heavy butter (~15 g)

Use the most COMMON real-world preparation for this food.
""".strip()


# ---------------------------------------------------------------------------
# Gemini caller — tries each model in GEMINI_MODELS until one succeeds
# ---------------------------------------------------------------------------

def _call_gemini(food_name: str) -> dict | None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("[context] GEMINI_API_KEY not set.")
        return None

    payload = {
        "contents": [{"parts": [{"text": _PROMPT.format(food_name=food_name)}]}],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 200,
        },
    }

    last_error = None
    for model in GEMINI_MODELS:
        url = GEMINI_BASE_URL.format(model=model)
        try:
            resp = requests.post(
                url,
                params={"key": api_key},
                json=payload,
                timeout=10,
            )

            # 404 means this model is unavailable — try next
            if resp.status_code == 404:
                print(f"[context] Gemini model '{model}' returned 404, trying next...")
                continue

            resp.raise_for_status()

            candidates = resp.json().get("candidates", [])
            if not candidates:
                print(f"[context] Gemini '{model}' returned no candidates.")
                continue

            raw = (
                candidates[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            raw = re.sub(r"```(?:json)?|```", "", raw).strip()

            parsed    = json.loads(raw)
            method    = parsed.get("cooking_method", "").lower()
            fat_level = parsed.get("added_fat_level", "").lower()

            if method not in VALID_METHODS or fat_level not in VALID_FAT_LEVELS:
                print(f"[context] Gemini invalid output: {parsed}")
                continue

            print(f"[context] Gemini '{model}' OK for '{food_name}'")
            return {
                "cooking_method":  method,
                "added_fat_level": fat_level,
                "reasoning":       parsed.get("reasoning", ""),
                "source":          f"gemini:{model}",
            }

        except json.JSONDecodeError as e:
            print(f"[context] Gemini '{model}' JSON error: {e}")
            last_error = e
        except Exception as e:
            print(f"[context] Gemini '{model}' error: {e}")
            last_error = e

    print(f"[context] All Gemini models failed. Last error: {last_error}")
    return None


# ---------------------------------------------------------------------------
# Rule-based fallback
# ---------------------------------------------------------------------------

def _rule_based_context(food_name: str) -> dict:
    key = food_name.strip().lower()
    method, fat_level = FOOD_COOKING_DEFAULTS.get(key, ("boiled", "none"))
    return {
        "cooking_method":  method,
        "added_fat_level": fat_level,
        "reasoning":       f"Rule-based default for '{key}'",
        "source":          "rule_based",
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_cooking_context(food_name: str) -> dict:
    """
    Step 2: Infer cooking_method + added_fat_level from food name.

    Returns dict with keys:
      cooking_method, added_fat_level, reasoning, source
    """
    result = _call_gemini(food_name)
    if result is None:
        result = _rule_based_context(food_name)
        print(f"[context] Using fallback for '{food_name}': {result}")
    return result