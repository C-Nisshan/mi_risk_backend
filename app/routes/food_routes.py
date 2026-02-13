from flask import request
from flask_restx import Namespace, Resource
from werkzeug.datastructures import FileStorage
from app.services.model_service import predict_food
from app.services.nutrition_service import get_fat_content
from app.utils.image_preprocessing import preprocess_image

api = Namespace('food', description='Food Prediction Operations')

upload_parser = api.parser()
upload_parser.add_argument(
    'image',
    location='files',
    type=FileStorage,
    required=True
)
upload_parser.add_argument(
    'weight',
    type=float,
    required=True
)

@api.route('/predict')
class FoodPrediction(Resource):

    @api.expect(upload_parser)
    def post(self):
        args = upload_parser.parse_args()
        image_file = args['image']
        weight = args['weight']

        processed_image = preprocess_image(image_file)
        food_name, confidence = predict_food(processed_image)

        fat = get_fat_content(food_name, weight)

        return {
            "predicted_food": food_name,
            "confidence": confidence,
            "weight_grams": weight,
            "total_fat_grams": fat
        }
