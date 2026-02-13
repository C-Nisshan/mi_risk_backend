# app/config.py
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # =========================
    # API KEYS
    # =========================
    USDA_API_KEY = os.getenv("USDA_API_KEY")
    EDAMAM_APP_ID = os.getenv("EDAMAM_APP_ID")
    EDAMAM_APP_KEY = os.getenv("EDAMAM_APP_KEY")

    # =========================
    # DATASET
    # =========================
    DATASET_PATH = os.getenv("KAGGLE_DATASET_PATH")

    # =========================
    # DATABASE (MySQL)
    # =========================
    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_USER = os.getenv("DB_USER", "root")
    DB_PASSWORD = os.getenv("DB_PASSWORD", "")
    DB_NAME = os.getenv("DB_NAME", "food_mi_db")

    # =========================
    # JWT AUTH
    # =========================
    JWT_SECRET_KEY= os.getenv("JWT_SECRET_KEY", "super-secret-key")
