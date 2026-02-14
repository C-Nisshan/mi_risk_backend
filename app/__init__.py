from flask import Flask
from flask_restx import Api
from app.db import create_database_if_not_exists
from .routes.food_routes import api as food_ns
from .routes.auth_routes import api as auth_ns
from .routes.mi_risk_routes import api as mi_ns
from flask_cors import CORS
from .routes.profile_routes import api as profile_ns

def create_app():
    app = Flask(__name__)
    CORS(app)

    # Ensure DB exists
    create_database_if_not_exists()

    authorizations = {
        "BearerAuth": {
            "type": "apiKey",
            "in": "header",
            "name": "Authorization",
            "description": "Enter JWT token as: **Bearer &lt;token&gt;**"
        }
    }

    api = Api(
        app,
        version='1.0',
        title='Food Fat Prediction API',
        description='Predict food from image and calculate fat content',
        doc='/swagger/',
        authorizations=authorizations,   # <-- Add authorizations here
        security="BearerAuth"            # <-- Default security
    )

    # Register namespaces
    api.add_namespace(food_ns, path="/api/food")
    api.add_namespace(auth_ns, path="/api/auth")
    api.add_namespace(mi_ns, path="/api/mi")
    api.add_namespace(profile_ns, path="/api/profile")

    return app
