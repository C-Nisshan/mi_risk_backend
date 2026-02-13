import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    USDA_API_KEY = os.getenv("USDA_API_KEY")
    DATASET_PATH = os.getenv("KAGGLE_DATASET_PATH")
    EDAMAM_APP_ID = os.getenv("EDAMAM_APP_ID")
    EDAMAM_APP_KEY = os.getenv("EDAMAM_APP_KEY")



