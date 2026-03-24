# app/__init__.py
from flask import Flask
from flask_restx import Api
from flask_cors import CORS

from app.db import create_database_if_not_exists
from .routes.food_routes    import api as food_ns
from .routes.auth_routes    import api as auth_ns
from .routes.mi_risk_routes import api as mi_ns

def create_app():
    app = Flask(__name__)

    # ── CORS ─────────────────────────────────────────────────────────────────
    # Allow requests from the React dev server only.
    # In production, replace with your actual frontend domain.
    CORS(app, origins=["http://localhost:3000", "http://127.0.0.1:3000"])

    # ── Database ─────────────────────────────────────────────────────────────
    # Only ensure the database exists here.
    # Table creation happens inside Database.__new__() (singleton).
    create_database_if_not_exists()

    # ── Swagger / API ─────────────────────────────────────────────────────────
    authorizations = {
        "BearerAuth": {
            "type":        "apiKey",
            "in":          "header",
            "name":        "Authorization",
            "description": "Enter JWT token as: Bearer <token>",
        }
    }

    api = Api(
        app,
        version      = "1.0",
        title        = "Food Fat Prediction API",
        description  = "Predict food from image and calculate saturated fat for MI risk",
        doc          = "/swagger/",
        authorizations = authorizations,
        security       = "BearerAuth",
    )

    # ── Namespaces ────────────────────────────────────────────────────────────
    api.add_namespace(food_ns,    path="/api/food")
    api.add_namespace(auth_ns,    path="/api/auth")
    api.add_namespace(mi_ns,      path="/api/mi")

    return app