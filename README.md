# Food Fat Prediction API

This project provides a **REST API** to:

- Predict food type from an uploaded image  
- Calculate total fat content (using USDA FoodData Central API or optionally Edamam)  
- Support user authentication via **JWT tokens**

---

## Table of Contents

- [Requirements](#requirements)
- [Environment Variables](#environment-variables)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Generating a Secure JWT Secret Key](#generating-a-secure-jwt-secret-key)
- [Database Setup](#database-setup)
- [Running the Application](#running-the-application)
- [Swagger UI](#swagger-ui)
- [Testing the APIs](#testing-the-apis)
- [Supported Food Classes (from Food-11 Dataset)](#supported-food-classes-from-food-11-dataset)
- [Notes](#notes)

---

## Requirements

- Python 3.9+
- MySQL 5.7+ (or MariaDB compatible)
- pip

All Python dependencies are listed in `requirements.txt`.

---

## Environment Variables

Create a `.env` file in the project root (copy from `.env.example`):

```env
# =========================
# USDA API
# =========================
USDA_API_KEY=your_usda_api_key

# =========================
# Edamam API (optional)
# =========================
EDAMAM_APP_ID=your_app_id
EDAMAM_APP_KEY=your_app_key

# =========================
# Kaggle Dataset Path (for training / reference – not used in production API)
# =========================
KAGGLE_DATASET_PATH=/kaggle/input/trolukovich/food11-image-dataset

# =========================
# MySQL Database
# =========================
DB_HOST=localhost
DB_USER=root
DB_PASSWORD=your_password
DB_NAME=food_mi_db

# =========================
# JWT Secret
# =========================
JWT_SECRET_KEY=your_secret_key

# =========================
# Flask
# =========================
FLASK_ENV=development
```
## Project Structure
```
food-fat-backend/
├── app/
│   ├── __init__.py               # create_app() + blueprint/namespace registration
│   ├── config.py                 # Configuration loader
│   ├── db.py                     # Database connection & helpers
│   │
│   ├── routes/
│   │   ├── auth_routes.py        # /api/auth/register  /api/auth/login
│   │   ├── food_routes.py        # /api/food/predict
│   │   └── mi_risk_routes.py     # /api/mi-risk/predict (future / optional)
│   │
│   ├── services/
│   │   ├── model_service.py      # Food classification model wrapper
│   │   └── nutrition_service.py  # USDA / Edamam nutrition lookup
│   │
│   └── utils/
│       └── image_preprocessing.py # Image resize, normalization, etc.
│
├── migrations/                   # Flask-Migrate folder (if using migrations)
├── requirements.txt
├── run.py                        # Flask application entry point
├── .env.example
└── README.md
```

## Installation

### Clone the repository
```
git clone https://github.com/C-Nisshan/food-fat-backend.git
cd food-fat-backend
```

### Create and activate virtual environment

Linux / macOS
```
python -m venv venv
source venv/bin/activate
```

Windows
```
python -m venv venv
venv\Scripts\activate
```
### Install dependencies
```
pip install -r requirements.txt
```

### Copy and configure environment variables
```
cp .env.example .env
```
then edit .env with your real values

### Generating a Secure JWT Secret Key
```
python -c "import secrets; print(secrets.token_hex(32))"
```
Example output:
```
text9f2b6d1c7a4e8f3b5d2a9e7f8c4b1d2e9f6a7b3c8d4e5f1a2b3c4d5e6f7a8b9c
```
Paste it into .env:
```
JWT_SECRET_KEY=9f2b6d1c7a4e8f3b5d2a9e7f8c4b1d2e9f6a7b3c8d4e5f1a2b3c4d5e6f7a8b9c
```

## Database Setup

- Make sure MySQL/MariaDB is running
- Create the database
- Ensure correct credentials are set in .env
The application automatically creates tables on first run (via db.py)

## Running the Application
```
python run.py
```
API will be available at:
```
http://127.0.0.1:5000/
```
Swagger UI (interactive documentation):
```
http://127.0.0.1:5000/swagger/
```

## Swagger UI

- Open http://127.0.0.1:5000/swagger/
- Click auth --> register API --> Create a user
- Click auth --> login API --> copy the token that is inside double quotation marks
- Click Authorize button
- Enter JWT token in format:
  
```
Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
```
- Now you can test protected endpoints (e.g. /api/food/predict)

## Testing the APIs (cURL examples)
1. Register a new user
```
  {
    "username":"john",
    "email":"john@example.com",
    "password":"123456"
  }
```
3. Login and get JWT token
```
  {
    "email":"john@example.com",
    "password":"123456"
  }
```
- You will receive a token in the response.
5. Predict food + calculate fat (protected endpoint)
- Upload image
- enter weight in grams (100 or 150)
Example response:
```
{
  "predicted_food": "Dessert",
  "confidence": 0.9985888600349426,
  "weight_grams": 100,
  "total_fat_grams": 15
}
```
## Supported Food Classes (from Food-11 Dataset)

The image classification model is trained on the **Food-11** dataset, which contains ~16,643 images across **11 major food categories**. The predicted food label will be one of these classes:

- **Bread**
- **Dairy product**
- **Dessert**
- **Egg**
- **Fried food**
- **Meat**
- **Noodles/Pasta** (sometimes labeled as Noodles-Pasta)
- **Rice**
- **Seafood**
- **Soup**
- **Vegetable/Fruit** (sometimes labeled as Vegetable-Fruit)

When testing the `/api/food/predict` endpoint, use images that clearly represent one of these categories for the best results (e.g. a slice of white bread, a bowl of fried chicken, a piece of salmon, a plate of pasta, etc.).

Example images from the dataset typically include:
- Bread → sliced white bread or toast
- Dairy product → cheese, milk, yogurt
- Dessert → cake, ice cream, cookies
- Egg → fried egg, boiled egg
- Fried food → french fries, fried chicken
- Meat → steak, grilled beef, pork
- Noodles/Pasta → spaghetti, ramen
- Rice → steamed white rice, fried rice
- Seafood → shrimp, fish fillet, sushi
- Soup → tomato soup, noodle soup
- Vegetable/Fruit → broccoli, apple, mixed salad

```
FOOD_USDA_FDC_ID = {
    "Bread":           18069,  # Bread, white, commercially prepared
    "Dairy product":   1009,   # Cheese, cheddar (example – adjust as needed)
    "Dessert":         19162,  # Cake, chocolate (example)
    "Egg":             1123,   # Egg, whole, fried (example)
    "Fried food":      1145,   # Chicken, fried (example – often mapped to fried items)
    "Meat":            13362,  # Beef, ground, cooked
    "Noodles/Pasta":   20087,  # Pasta, cooked, unenriched
    "Rice":            20444,  # Rice, white, cooked
    "Seafood":         15076,  # Salmon, cooked
    "Soup":            6203,   # Soup, chicken noodle, canned
    "Vegetable/Fruit": 11090,  # Broccoli, raw (example – many use average or specific)
}
```

## Notes
- Edamam API support is optional — USDA is used by default
- Supported image formats: JPEG, PNG
- Weight must be provided in grams (?weight=XXX)
- JWT tokens expire after 24 hours (default)
- Make sure images are properly oriented (most models expect RGB 224×224 or similar)
