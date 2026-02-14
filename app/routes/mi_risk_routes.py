from flask_restx import Namespace, Resource
from flask import request
from functools import wraps
import jwt
import joblib
from pathlib import Path
from app.db import Database
from app.config import Config

api = Namespace('MI-Risk', description='MI-Risk Prediction')
db = Database()

# Load MI model
BASE_DIR = Path(__file__).resolve().parent
mi_model_path = BASE_DIR.parent / "models" / "mi_risk_model.pkl"
mi_model = joblib.load(mi_model_path)

# Token decorator
def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        auth_header = request.headers.get("Authorization")
        if not auth_header:
            return {"message": "Token missing"}, 401
        try:
            if auth_header.startswith("Bearer "):
                token = auth_header.split(" ")[1]
            else:
                token = auth_header
            token_data = jwt.decode(token, Config.JWT_SECRET_KEY, algorithms=["HS256"])
            request.user_id = token_data['user_id']
        except jwt.ExpiredSignatureError:
            return {"message": "Token expired"}, 401
        except jwt.InvalidTokenError:
            return {"message": "Token invalid"}, 401
        return f(*args, **kwargs)
    return decorated

# -----------------------------
# MI Risk Prediction API
# -----------------------------
@api.route('/predict')
class MIRiskPrediction(Resource):
    method_decorators = [token_required]

    def post(self):
        data = request.json
        user_id = request.user_id

        # Fetch today's fat intake
        db.cursor.execute("""
            SELECT COALESCE(SUM(total_fat_grams), 0) as daily_fat
            FROM food_logs
            WHERE user_id = %s AND log_date = CURDATE()
        """, (user_id,))
        result = db.cursor.fetchone()
        daily_fat = float(result['daily_fat']) if result else 0

        # Prepare features for MI model
        features = [
            data.get("age"),
            data.get("cholesterol"),
            data.get("heart_rate"),
            data.get("diabetes"),
            data.get("family_history"),
            data.get("smoking"),
            data.get("obesity"),
            data.get("alcohol_consumption"),
            data.get("exercise_hours"),
            data.get("sedentary_hours"),
            data.get("bmi"),
            data.get("triglycerides"),
            data.get("physical_activity_days"),
            data.get("sleep_hours"),
            data.get("systolic"),
            data.get("diastolic"),
            daily_fat
        ]

        risk_percentage = float(mi_model.predict([features])[0])
        risk_category = "Low" if risk_percentage < 30 else "Medium" if risk_percentage < 70 else "High"

        # Save MI risk data
        db.cursor.execute("""
            INSERT INTO mi_risk_data (
                user_id, age, cholesterol, heart_rate, diabetes, family_history,
                smoking, obesity, alcohol_consumption, exercise_hours, sedentary_hours,
                bmi, triglycerides, physical_activity_days, sleep_hours, systolic, diastolic,
                mi_risk_percentage, mi_risk_category, daily_fat_intake_g
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            user_id, data.get("age"), data.get("cholesterol"), data.get("heart_rate"),
            data.get("diabetes"), data.get("family_history"), data.get("smoking"),
            data.get("obesity"), data.get("alcohol_consumption"), data.get("exercise_hours"),
            data.get("sedentary_hours"), data.get("bmi"), data.get("triglycerides"),
            data.get("physical_activity_days"), data.get("sleep_hours"), data.get("systolic"),
            data.get("diastolic"), risk_percentage, risk_category, daily_fat
        ))
        db.commit()

        return {
            "mi_risk_percentage": risk_percentage,
            "mi_risk_category": risk_category,
            "daily_fat_intake_g": daily_fat
        }, 200

# -----------------------------
# Latest MI Risk API for Dashboard
# -----------------------------
@api.route('/latest')
class LatestMI(Resource):
    @api.doc(security='BearerAuth', description="Get latest MI risk and fat intake for dashboard")
    @token_required
    def get(self):
        user_id = request.user_id  # <-- get user ID from token

        db.cursor.execute("""
            SELECT mi_risk_percentage, daily_fat_intake_g
            FROM mi_risk_data
            WHERE user_id=%s
            ORDER BY log_date DESC
            LIMIT 1
        """, (user_id,))
        result = db.cursor.fetchone()
        if not result:
            return {"mi_risk_percentage": 0, "daily_fat_intake_g": 0}, 200
        return result, 200
