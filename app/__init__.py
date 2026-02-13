from flask import Flask
from flask_restx import Api
from .routes.food_routes import api as food_ns

def create_app():
    app = Flask(__name__)
    
    api = Api(
        app,
        version='1.0',
        title='Food Fat Prediction API',
        description='Predict food from image and calculate fat content',
        doc='/swagger/'
    )

    api.add_namespace(food_ns)

    return app
