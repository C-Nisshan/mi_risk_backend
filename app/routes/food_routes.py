from flask_restx import Namespace, Resource
from flask import request
from werkzeug.datastructures import FileStorage
import jwt
from functools import wraps
from app.config import Config
from app.services.model_service import predict_food
from app.services.nutrition_service import get_fat_content
from app.utils.image_preprocessing import preprocess_image
from app.db import Database

api = Namespace('food', description='Food Prediction Operations')
db = Database()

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

# Use api.parser() for Swagger + multipart
upload_parser = api.parser()
upload_parser.add_argument('image', location='files', type=FileStorage, required=True)
upload_parser.add_argument('weight', type=float, required=True)

@api.route('/predict')
class FoodPrediction(Resource):
    method_decorators = [token_required]  # applies token_required to all methods

    @api.expect(upload_parser)
    @api.doc(description="Upload food image and weight to get fat content")
    def post(self):
        args = upload_parser.parse_args()
        image_file = args['image']
        weight = args['weight']

        processed_image = preprocess_image(image_file)
        food_name, confidence = predict_food(processed_image)
        fat = get_fat_content(food_name, weight)

        db.cursor.execute("""
            INSERT INTO food_logs (user_id, food_name, confidence, weight_grams, total_fat_grams)
            VALUES (%s, %s, %s, %s, %s)
        """, (request.user_id, food_name, confidence, weight, fat))
        db.commit()

        return {
            "predicted_food": food_name,
            "confidence": confidence,
            "weight_grams": weight,
            "total_fat_grams": fat
        }

@api.route('/fat/today')
class TodayFat(Resource):
    
    @api.doc(security='BearerAuth')
    @token_required
    def get(self):
        from datetime import date
        today = date.today()
        user_id = request.user_id  # <-- get user ID from the request set in decorator
        
        db.cursor.execute("""
            SELECT COALESCE(SUM(total_fat_grams), 0) as total_fat
            FROM food_logs
            WHERE user_id = %s
              AND log_date = %s
        """, (user_id, today))
        
        result = db.cursor.fetchone()
        return {'daily_fat_intake_g': float(result['total_fat'])}, 200
