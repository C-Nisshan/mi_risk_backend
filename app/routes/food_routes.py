"""
food_routes.py  —  Controller wiring all 6 pipeline steps.

OIL LOGIC SUMMARY
─────────────────────────────────────────────────────────────────────────────
cooking_method  │ oil relevant?  │ default oil_type  │ default fat_level
─────────────────────────────────────────────────────────────────────────────
boiled          │ NO             │ none              │ none  (forced)
raw             │ NO             │ none              │ none  (forced)
fried           │ YES            │ vegetable_oil     │ inferred
baked           │ YES            │ butter            │ inferred
grilled         │ YES            │ olive_oil         │ inferred
─────────────────────────────────────────────────────────────────────────────

Rules enforced in code:
  1. boiled / raw  →  added_fat_level always forced to "none"
                   →  oil_type always "none" regardless of user input
  2. fried / baked / grilled  →  oil_type defaults per method if not supplied
  3. User can always override oil_type for oil-compatible methods
─────────────────────────────────────────────────────────────────────────────
"""

from flask_restx import Namespace, Resource
from flask import request
from werkzeug.datastructures import FileStorage
import jwt
from functools import wraps

from app.config import Config
from app.services.model_service           import predict_food
from app.services.cooking_context_service import extract_cooking_context
from app.services.nutrition_service       import get_saturated_fat
from app.utils.image_preprocessing        import preprocess_image
from app.db import Database

api = Namespace('food', description='Food Prediction Operations')
db  = Database()

# ---------------------------------------------------------------------------
# Validation sets
# ---------------------------------------------------------------------------

VALID_COOKING_METHODS = {"raw", "boiled", "fried", "baked", "grilled"}
VALID_FAT_LEVELS      = {"none", "low", "medium", "high"}
VALID_OIL_TYPES       = {"none", "vegetable_oil", "olive_oil", "coconut_oil", "butter", "palm_oil"}

# ---------------------------------------------------------------------------
# Method → oil compatibility
# ---------------------------------------------------------------------------

# These methods use water/steam — oil is physically impossible.
# added_fat_level is always forced to "none"; oil_type is always "none".
NO_OIL_METHODS = {"boiled", "raw"}

# These methods may use oil — user decides; sensible defaults applied.
OIL_COMPATIBLE_METHODS = {"fried", "baked", "grilled"}

# Smart default oil_type per cooking method.
# Applied only when the user does NOT supply oil_type AND method uses oil.
#   fried   → vegetable_oil  (most common frying oil globally)
#   baked   → butter         (baking typically uses butter or margarine)
#   grilled → olive_oil      (typical brush-on grill oil)
DEFAULT_OIL_BY_METHOD: dict[str, str] = {
    "boiled":  "none",
    "raw":     "none",
    "fried":   "vegetable_oil",
    "baked":   "butter",
    "grilled": "olive_oil",
}


# ---------------------------------------------------------------------------
# Resolution helpers
# ---------------------------------------------------------------------------

def _resolve_fat_level(cooking_method: str, fat_level: str) -> tuple[str, str | None]:
    """
    Enforce oil compatibility for cooking method.
    Returns (resolved_fat_level, warning_or_None).
    """
    if cooking_method in NO_OIL_METHODS:
        if fat_level != "none":
            return "none", (
                f"cooking_method='{cooking_method}' cannot use oil. "
                f"added_fat_level overridden from '{fat_level}' to 'none'."
            )
        return "none", None
    return fat_level, None


def _resolve_oil_type(cooking_method: str, user_oil: str | None) -> str:
    """
    Return the effective oil type for this request.

    Priority:
      1. No-oil method            → always "none"
      2. User supplied valid oil  → use it
      3. No user input            → smart default from DEFAULT_OIL_BY_METHOD
    """
    if cooking_method in NO_OIL_METHODS:
        return "none"

    # User supplied an oil and it is valid (and not "none" override)
    if user_oil and user_oil in VALID_OIL_TYPES and user_oil != "none":
        return user_oil

    # No input → pick the sensible default for this cooking method
    return DEFAULT_OIL_BY_METHOD.get(cooking_method, "vegetable_oil")


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        auth_header = request.headers.get("Authorization")
        if not auth_header:
            return {"message": "Token missing"}, 401
        try:
            token = (
                auth_header.split(" ")[1]
                if auth_header.startswith("Bearer ")
                else auth_header
            )
            token_data = jwt.decode(
                token, Config.JWT_SECRET_KEY, algorithms=["HS256"]
            )
            request.user_id = token_data["user_id"]
        except jwt.ExpiredSignatureError:
            return {"message": "Token expired"}, 401
        except jwt.InvalidTokenError:
            return {"message": "Token invalid"}, 401
        return f(*args, **kwargs)
    return decorated


# ---------------------------------------------------------------------------
# Parser  — oil_type has NO hardcoded default here.
#           The smart default is resolved in code based on cooking_method.
# ---------------------------------------------------------------------------

upload_parser = api.parser()

upload_parser.add_argument(
    "image", location="files", type=FileStorage, required=True,
    help="Food photo (jpg/png)"
)
upload_parser.add_argument(
    "weight", type=float, required=True,
    help="Portion weight in grams (e.g. 100)"
)
upload_parser.add_argument(
    "cooking_method", type=str, required=False, default=None,
    help="raw | boiled | fried | baked | grilled  (inferred if omitted)"
)
upload_parser.add_argument(
    "added_fat_level", type=str, required=False, default=None,
    help=(
        "none | low (~5g) | medium (~10g) | high (~15g)  "
        "— ignored for boiled/raw (forced to none). Inferred if omitted."
    )
)
upload_parser.add_argument(
    "oil_type", type=str, required=False, default=None,
    help=(
        "vegetable_oil | olive_oil | coconut_oil | butter | palm_oil  "
        "— only relevant for fried/baked/grilled. "
        "Defaults: fried=vegetable_oil, baked=butter, grilled=olive_oil. "
        "Ignored for boiled/raw."
    )
)


# ---------------------------------------------------------------------------
# POST /food/predict
# ---------------------------------------------------------------------------

@api.route("/predict")
class FoodPrediction(Resource):
    method_decorators = [token_required]

    @api.expect(upload_parser)
    @api.doc(description=(
        "Upload food image + weight to estimate saturated fat for MI risk. "
        "cooking_method, added_fat_level, oil_type are optional — all are "
        "inferred when omitted. oil_type and added_fat_level are automatically "
        "ignored for boiled/raw foods."
    ))
    def post(self):
        args       = upload_parser.parse_args()
        image_file = args["image"]
        weight     = float(args["weight"])

        # Normalise optional string inputs — None if blank
        user_method    = (args.get("cooking_method")  or "").strip().lower() or None
        user_fat_level = (args.get("added_fat_level") or "").strip().lower() or None
        user_oil       = (args.get("oil_type")        or "").strip().lower() or None

        # Validate only if supplied — unknown values rejected with 400
        if user_method and user_method not in VALID_COOKING_METHODS:
            return {
                "message": (
                    f"Invalid cooking_method '{user_method}'. "
                    f"Choose from: {sorted(VALID_COOKING_METHODS)}"
                )
            }, 400

        if user_fat_level and user_fat_level not in VALID_FAT_LEVELS:
            return {
                "message": (
                    f"Invalid added_fat_level '{user_fat_level}'. "
                    f"Choose from: {sorted(VALID_FAT_LEVELS)}"
                )
            }, 400

        if user_oil and user_oil not in VALID_OIL_TYPES:
            return {
                "message": (
                    f"Invalid oil_type '{user_oil}'. "
                    f"Choose from: {sorted(VALID_OIL_TYPES)}"
                )
            }, 400

        # ── Step 1: Food recognition ─────────────────────────────────────────
        processed_image       = preprocess_image(image_file)
        food_name, confidence = predict_food(processed_image)

        # ── Step 2: Cooking context ──────────────────────────────────────────
        # Priority: user input → Gemini → rule-based fallback
        need_inference = (user_method is None) or (user_fat_level is None)

        if need_inference:
            inferred        = extract_cooking_context(food_name)
            cooking_method  = user_method    or inferred["cooking_method"]
            added_fat_level = user_fat_level or inferred["added_fat_level"]
            context_source  = (
                "user+inferred" if (user_method or user_fat_level)
                else inferred["source"]
            )
        else:
            cooking_method  = user_method
            added_fat_level = user_fat_level
            context_source  = "user"

        # ── Oil compatibility enforcement ────────────────────────────────────
        # Must happen AFTER cooking_method is resolved (may come from inference)

        # 1. Force fat_level to "none" for no-oil methods
        added_fat_level, oil_warning = _resolve_fat_level(cooking_method, added_fat_level)

        # 2. Resolve oil_type: smart default if user didn't supply, "none" for boiled/raw
        oil_type = _resolve_oil_type(cooking_method, user_oil)

        # ── Steps 3–5: Saturated fat calculation ─────────────────────────────
        result = get_saturated_fat(
            food_name       = food_name,
            weight_grams    = weight,
            cooking_method  = cooking_method,
            added_fat_level = added_fat_level,
            oil_type        = oil_type,
        )

        # ── Persist ──────────────────────────────────────────────────────────
        db.cursor.execute(
            """
            INSERT INTO food_logs (
                user_id, food_name, confidence,
                weight_grams, cooking_method, added_fat_level,
                sat_fat_base_g, sat_fat_oil_g, sat_fat_total_g,
                fdc_id, data_source
            )
            VALUES (%s, %s, %s,  %s, %s, %s,  %s, %s, %s,  %s, %s)
            """,
            (
                request.user_id,
                food_name,  confidence,
                weight,     cooking_method,  added_fat_level,
                result.sat_fat_base_g,
                result.sat_fat_oil_g,
                result.sat_fat_total_g,
                result.fdc_id,
                result.source,
            ),
        )
        db.commit()

        # ── Step 6: Structured response ───────────────────────────────────────
        response = {
            "food":            food_name,
            "confidence":      round(confidence, 4),
            "weight_grams":    weight,
            "cooking_method":  cooking_method,
            "added_fat_level": added_fat_level,
            "oil_type":        oil_type,            # "none" for boiled/raw
            "context_source":  context_source,
            "sat_fat_base_g":  result.sat_fat_base_g,
            "sat_fat_oil_g":   result.sat_fat_oil_g,
            "sat_fat_total_g": result.sat_fat_total_g,   # → MI risk model
            "fdc_id":          result.fdc_id,
            "data_source":     result.source,
        }

        if oil_warning:
            response["warning"] = oil_warning

        return response, 200


# ---------------------------------------------------------------------------
# GET /food/fat/today
# ---------------------------------------------------------------------------

@api.route("/fat/today")
class TodayFat(Resource):
    method_decorators = [token_required]

    @api.doc(
        security="BearerAuth",
        description="Total saturated fat consumed today — daily input for MI risk model."
    )
    def get(self):
        from datetime import date
        today   = date.today()
        user_id = request.user_id

        db.cursor.execute(
            """
            SELECT
                COALESCE(SUM(sat_fat_total_g), 0) AS total_sat_fat,
                COALESCE(SUM(sat_fat_base_g),  0) AS base_fat,
                COALESCE(SUM(sat_fat_oil_g),   0) AS oil_fat,
                COUNT(*)                          AS meal_count
            FROM food_logs
            WHERE user_id = %s AND log_date = %s
            """,
            (user_id, today),
        )
        row = db.cursor.fetchone()

        return {
            "date":                    str(today),
            "meal_count":              int(row["meal_count"]),
            "daily_sat_fat_total_g":   float(row["total_sat_fat"]),
            "daily_sat_fat_from_food": float(row["base_fat"]),
            "daily_sat_fat_from_oil":  float(row["oil_fat"]),
        }, 200