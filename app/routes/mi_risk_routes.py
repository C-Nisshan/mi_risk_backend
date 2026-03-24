"""
mi_risk_routes.py  —  Step 2 API: MI Risk Prediction
app/routes/mi_risk_routes.py

KEY UPDATE:
  daily_fat_intake_g is now AUTO-COMPUTED from food_logs when not supplied.
  Priority:
    1. User passes daily_fat_intake_g manually  → use it
    2. Not supplied  → use today's logged food total
    3. Today is zero → use 7-day rolling average from food_logs
    4. Still zero    → use 30-day rolling average
    5. No history    → default 0 (user hasn't used food logger yet)

  avg_daily_fat_7d and avg_daily_fat_30d are ALWAYS saved to mi_risk_data
  so the frontend can display dietary trend alongside risk score.
"""

from flask_restx import Namespace, Resource
from flask import request
import jwt
from functools import wraps
from datetime import date

from app.config import Config
from app.services.mi_risk_service import predict_mi_risk, MIRiskInput
from app.db import Database

api = Namespace('mi', description='Myocardial Infarction Risk Prediction')
db  = Database()


# ─────────────────────────────────────────────────────────────────────────────
# Auth
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# Fat intake resolver — auto-computes from food_logs
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_fat_intake(user_id: int, manual_fat: float | None) -> tuple[float, str]:
    """
    Determine the daily_fat_intake_g to use for MI risk prediction.
    Returns (fat_value_g, source_description).
    """
    if manual_fat is not None and manual_fat >= 0:
        return manual_fat, "manual"

    # Try today's total first
    today_fat = db.get_today_fat(user_id)
    if today_fat > 0:
        return today_fat, "today_food_logs"

    # Fall back to 7-day average
    avg_7d = db.get_avg_daily_fat(user_id, 7)
    if avg_7d is not None and avg_7d > 0:
        return avg_7d, "7_day_average"

    # Fall back to 30-day average
    avg_30d = db.get_avg_daily_fat(user_id, 30)
    if avg_30d is not None and avg_30d > 0:
        return avg_30d, "30_day_average"

    return 0.0, "no_food_history"


# ─────────────────────────────────────────────────────────────────────────────
# Parser
# ─────────────────────────────────────────────────────────────────────────────

risk_parser = api.parser()

risk_parser.add_argument("age",               type=int,   required=True)
risk_parser.add_argument("cholesterol",       type=float, required=True,  help="mg/dL")
risk_parser.add_argument("heart_rate",        type=float, required=True,  help="bpm")
risk_parser.add_argument("systolic",          type=float, required=True,  help="mmHg")
risk_parser.add_argument("diastolic",         type=float, required=True,  help="mmHg")
risk_parser.add_argument("bmi",               type=float, required=True)
risk_parser.add_argument("triglycerides",     type=float, required=True,  help="mg/dL")
risk_parser.add_argument("diabetes",          type=int,   required=True,  help="0 or 1")
risk_parser.add_argument("family_history",    type=int,   required=True,  help="0 or 1")
risk_parser.add_argument("smoking",           type=int,   required=True,  help="0 or 1")
risk_parser.add_argument("obesity",           type=int,   required=True,  help="0 or 1")
risk_parser.add_argument("alcohol_consumption", type=int, required=True,  help="0 or 1")
risk_parser.add_argument("exercise_hours_per_week", type=float, required=True)
risk_parser.add_argument("sedentary_hours_per_day", type=float, required=True)
risk_parser.add_argument("physical_activity_days",  type=int,   required=True, help="0–7")
risk_parser.add_argument("sleep_hours_per_day",     type=float, required=True)
risk_parser.add_argument(
    "daily_fat_intake_g", type=float, required=False, default=None,
    help=(
        "Saturated fat intake in grams (optional). "
        "If omitted, auto-computed from your food logs: "
        "today's total → 7-day avg → 30-day avg."
    )
)


# ─────────────────────────────────────────────────────────────────────────────
# POST /mi/predict
# ─────────────────────────────────────────────────────────────────────────────

@api.route("/predict")
class MIRiskPredict(Resource):
    method_decorators = [token_required]

    @api.expect(risk_parser)
    @api.doc(description=(
        "Predict MI risk. daily_fat_intake_g is optional — "
        "auto-calculated from food logs when omitted."
    ))
    def post(self):
        args = risk_parser.parse_args()

        # Validate binary fields
        for f in ["diabetes", "family_history", "smoking", "obesity", "alcohol_consumption"]:
            if args[f] not in (0, 1):
                return {"message": f"'{f}' must be 0 or 1."}, 400

        # Resolve fat intake (auto from DB if not provided)
        fat_g, fat_source = _resolve_fat_intake(
            request.user_id, args.get("daily_fat_intake_g")
        )

        # Compute rolling averages (always saved for trend display)
        avg_7d  = db.get_avg_daily_fat(request.user_id, 7)
        avg_30d = db.get_avg_daily_fat(request.user_id, 30)

        inp = MIRiskInput(
            age                     = args["age"],
            cholesterol             = args["cholesterol"],
            heart_rate              = args["heart_rate"],
            systolic                = args["systolic"],
            diastolic               = args["diastolic"],
            bmi                     = args["bmi"],
            triglycerides           = args["triglycerides"],
            diabetes                = args["diabetes"],
            family_history          = args["family_history"],
            smoking                 = args["smoking"],
            obesity                 = args["obesity"],
            alcohol_consumption     = args["alcohol_consumption"],
            exercise_hours_per_week = args["exercise_hours_per_week"],
            sedentary_hours_per_day = args["sedentary_hours_per_day"],
            physical_activity_days  = args["physical_activity_days"],
            sleep_hours_per_day     = args["sleep_hours_per_day"],
            daily_fat_intake_g      = fat_g,
        )

        result = predict_mi_risk(inp)

        # Save to DB including rolling averages
        db.cursor.execute(
            """
            INSERT INTO mi_risk_data (
                user_id, age, cholesterol, heart_rate,
                diabetes, family_history, smoking, obesity, alcohol_consumption,
                exercise_hours, sedentary_hours, bmi, triglycerides,
                physical_activity_days, sleep_hours,
                systolic, diastolic,
                mi_risk_percentage, mi_risk_category,
                daily_fat_intake_g, avg_daily_fat_7d, avg_daily_fat_30d
            )
            VALUES (%s,%s,%s,%s, %s,%s,%s,%s,%s, %s,%s,%s,%s, %s,%s, %s,%s, %s,%s, %s,%s,%s)
            """,
            (
                request.user_id,
                inp.age, inp.cholesterol, inp.heart_rate,
                inp.diabetes, inp.family_history, inp.smoking,
                inp.obesity, inp.alcohol_consumption,
                inp.exercise_hours_per_week, inp.sedentary_hours_per_day,
                inp.bmi, inp.triglycerides,
                inp.physical_activity_days, inp.sleep_hours_per_day,
                inp.systolic, inp.diastolic,
                result.mi_risk_percentage, result.mi_risk_category,
                fat_g, avg_7d, avg_30d,
            )
        )
        db.commit()

        return {
            "mi_risk_category":    result.mi_risk_category,
            "mi_risk_percentage":  result.mi_risk_percentage,
            "confidence":          result.confidence,
            "class_probabilities": result.class_probabilities,
            "top_risk_factors":    result.top_risk_factors,

            # Fat intake info — useful for frontend to show what was used
            "fat_intake_used": {
                "value_g": fat_g,
                "source":  fat_source,       # "manual"|"today_food_logs"|"7_day_average"|...
                "avg_7d":  avg_7d,
                "avg_30d": avg_30d,
            },

            "inputs": {
                "age":           inp.age,
                "cholesterol":   inp.cholesterol,
                "bmi":           inp.bmi,
                "systolic":      inp.systolic,
                "diastolic":     inp.diastolic,
                "daily_fat_g":   fat_g,
            },
        }, 200


# ─────────────────────────────────────────────────────────────────────────────
# GET /mi/history
# ─────────────────────────────────────────────────────────────────────────────

@api.route("/history")
class MIRiskHistory(Resource):
    method_decorators = [token_required]

    @api.doc(description="Last 30 MI risk assessments for this user.")
    def get(self):
        db.cursor.execute(
            """
            SELECT id, log_date, mi_risk_percentage, mi_risk_category,
                   daily_fat_intake_g, avg_daily_fat_7d, avg_daily_fat_30d,
                   cholesterol, bmi, systolic, diastolic
            FROM mi_risk_data
            WHERE user_id = %s
            ORDER BY created_at DESC
            LIMIT 30
            """,
            (request.user_id,)
        )
        rows = db.cursor.fetchall()
        return {
            "count":   len(rows),
            "history": [
                {
                    "id":               r["id"],
                    "date":             str(r["log_date"]),
                    "mi_risk_pct":      float(r["mi_risk_percentage"]),
                    "mi_risk_category": r["mi_risk_category"],
                    "fat_g":            float(r["daily_fat_intake_g"]),
                    "avg_fat_7d":       float(r["avg_daily_fat_7d"]) if r["avg_daily_fat_7d"] else None,
                    "avg_fat_30d":      float(r["avg_daily_fat_30d"]) if r["avg_daily_fat_30d"] else None,
                    "cholesterol":      float(r["cholesterol"]),
                    "bmi":              float(r["bmi"]),
                    "systolic":         float(r["systolic"]),
                    "diastolic":        float(r["diastolic"]),
                }
                for r in rows
            ],
        }, 200


# ─────────────────────────────────────────────────────────────────────────────
# GET /mi/dashboard  — single endpoint for the frontend dashboard
# ─────────────────────────────────────────────────────────────────────────────

@api.route("/dashboard")
class Dashboard(Resource):
    method_decorators = [token_required]

    @api.doc(description=(
        "All data needed for the dashboard in one call: "
        "today's fat, 7/30-day averages, latest MI risk, "
        "food category breakdown, and 30-day fat trend."
    ))
    def get(self):
        user_id = request.user_id
        summary = db.get_dashboard_summary(user_id)
        trend   = db.get_daily_fat_trend(user_id, 30)

        # MI risk trend (last 10 assessments)
        db.cursor.execute("""
            SELECT log_date, mi_risk_percentage, mi_risk_category,
                   daily_fat_intake_g, avg_daily_fat_7d
            FROM mi_risk_data
            WHERE user_id = %s
            ORDER BY created_at DESC
            LIMIT 10
        """, (user_id,))
        risk_trend = [
            {
                "date":     str(r["log_date"]),
                "risk_pct": float(r["mi_risk_percentage"]),
                "category": r["mi_risk_category"],
                "fat_g":    float(r["daily_fat_intake_g"]),
                "avg_7d":   float(r["avg_daily_fat_7d"]) if r["avg_daily_fat_7d"] else None,
            }
            for r in db.cursor.fetchall()
        ]

        # Recent food logs (last 5)
        db.cursor.execute("""
            SELECT food_name, weight_grams, cooking_method,
                   sat_fat_total_g, log_date, created_at
            FROM food_logs
            WHERE user_id = %s
            ORDER BY created_at DESC
            LIMIT 5
        """, (user_id,))
        recent_foods = [
            {
                "food":          r["food_name"],
                "weight_g":      r["weight_grams"],
                "method":        r["cooking_method"],
                "sat_fat_g":     float(r["sat_fat_total_g"]),
                "date":          str(r["log_date"]),
            }
            for r in db.cursor.fetchall()
        ]

        return {
            **summary,
            "fat_trend_30d":  trend,
            "risk_trend":     risk_trend,
            "recent_foods":   recent_foods,
        }, 200