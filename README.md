# MI Risk Tracker — Full Stack

A full-stack application combining food image recognition, saturated fat estimation, and myocardial infarction (MI) risk prediction.

- **Backend** — Flask REST API (`food-fat-backend/`)
- **Frontend** — React + Vite SPA (`mi_risk_frontend/`)

---

## Table of Contents

- [Overview](#overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Backend Setup](#backend-setup)
  - [Requirements](#requirements)
  - [Environment Variables](#environment-variables)
  - [Project Structure (Backend)](#project-structure-backend)
  - [Installation](#installation)
  - [Generating a JWT Secret Key](#generating-a-jwt-secret-key)
  - [Database Setup](#database-setup)
  - [Running the Backend](#running-the-backend)
  - [Swagger UI](#swagger-ui)
- [Frontend Setup](#frontend-setup)
  - [Requirements](#requirements-1)
  - [Project Structure (Frontend)](#project-structure-frontend)
  - [Installation](#installation-1)
  - [Running the Frontend](#running-the-frontend)
  - [Building for Production](#building-for-production)
- [API Endpoints](#api-endpoints)
  - [Authentication](#authentication)
  - [Food Prediction](#food-prediction)
  - [MI Risk Prediction](#mi-risk-prediction)
- [Oil & Cooking Method Logic](#oil--cooking-method-logic)
- [Saturated Fat Calculation (3-Tier Lookup)](#saturated-fat-calculation-3-tier-lookup)
- [Fat Intake Auto-Resolution](#fat-intake-auto-resolution)
- [Model Training](#model-training)
- [Supported Food Classes (Food-11)](#supported-food-classes-food-11)
- [Notes](#notes)

---

## Overview

This application serves two main functions:

1. **Food Fat Pipeline** — Upload a food photo to get the food identified, cooking context inferred, and saturated fat calculated per portion.
2. **MI Risk Prediction** — Submit clinical vitals and lifestyle data (dietary fat is auto-populated from your food logs) to receive a Low / Moderate / High MI risk assessment with top contributing factors.

---

## Pipeline Architecture

### Food Fat Pipeline (6 Steps)

```
Step 1 — Food Recognition      Image → Food11 EfficientNetB0 model → food_name + confidence
Step 2 — Cooking Context       food_name → Gemini 2.0 Flash (or rule-based fallback) → cooking_method + fat_level
Step 3 — Sat Fat Lookup        food_name → USDA baseline table / FDC API → sat_fat_per_100g
Step 4 — Portion Scaling       sat_fat_per_100g × (weight_grams / 100) → sat_fat_base_g
Step 5 — Oil Contribution      oil_type + fat_level → sat_fat_oil_g
Step 6 — Structured Response   Combine all → persist to food_logs → return JSON
```

### MI Risk Pipeline

```
Input   — Clinical vitals + lifestyle parameters (fat auto-resolved from food_logs)
Model   — XGBoost / RandomForest / GradientBoosting (best by macro F1)
Output  — mi_risk_category (Low/Moderate/High) + mi_risk_percentage + top_risk_factors
```

---

## Backend Setup

### Requirements

- Python 3.9+
- MySQL 5.7+ (or MariaDB compatible)
- pip
- Google Gemini API key (free tier sufficient)
- USDA FoodData Central API key (free)

### Environment Variables

Create a `.env` file in `food-fat-backend/` (copy from `.env.example`):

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
# Gemini API (for cooking context inference)
# =========================
GEMINI_API_KEY=your_gemini_api_key

# =========================
# Kaggle Dataset Path (training only — not used in production)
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

### Project Structure (Backend)

```
food-fat-backend/
├── app/
│   ├── __init__.py                    # create_app() — Flask + CORS + Swagger + Namespaces
│   ├── config.py                      # Loads all env variables via dotenv
│   ├── db.py                          # MySQL singleton — tables, migrations, helpers
│   │
│   ├── models/
│   │   ├── classes.json               # Food11 class label list (11 categories)
│   │   ├── food11_best.keras          # Trained EfficientNetB0 food classifier
│   │   ├── mi_risk_model.pkl          # Best MI risk classifier (XGBoost / RF / GB)
│   │   ├── mi_risk_regressor.pkl      # MI risk percentage regressor
│   │   └── mi_risk_metadata.pkl       # Scaler + LabelEncoder + feature_names + classes
│   │
│   ├── routes/
│   │   ├── auth_routes.py             # POST /api/auth/register  POST /api/auth/login
│   │   ├── food_routes.py             # POST /api/food/predict   GET /api/food/fat/today
│   │   └── mi_risk_routes.py          # POST /api/mi/predict     GET /api/mi/history
│   │                                  #                          GET /api/mi/dashboard
│   ├── services/
│   │   ├── model_service.py           # Food11 model wrapper — predict_food()
│   │   ├── cooking_context_service.py # Gemini + rule-based cooking context inference
│   │   ├── nutrition_service.py       # 3-tier sat fat lookup (baseline → USDA ID → search)
│   │   └── mi_risk_service.py         # MI risk model wrapper — predict_mi_risk()
│   │
│   └── utils/
│       └── image_preprocessing.py     # Resize + normalize image for EfficientNetB0
│
├── dataset/
│   ├── mi_dataset.csv
│   └── mi_risk_dataset.csv
│
├── train_food11_optimized_kaggle_version.py   # Food11 EfficientNetB0 training script
├── train_mi_model.py                          # MI risk classifier/regressor training
├── training_report.txt                        # Auto-generated model evaluation report
├── requirements.txt
├── run.py                                     # Flask entry point
├── .env
└── .env.example
```

### Installation

```bash
# Clone the repository
git clone https://github.com/C-Nisshan/food-fat-backend.git
cd food-fat-backend

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# Copy and configure environment variables
cp .env.example .env
# Edit .env with your real API keys and DB credentials
```

### Generating a JWT Secret Key

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Paste the output into `.env`:

```
JWT_SECRET_KEY=9f2b6d1c7a4e8f3b5d2a9e7f8c4b1d2e9f6a7b3c8d4e5f1a2b3c4d5e6f7a8b9c
```

### Database Setup

- Ensure MySQL / MariaDB is running
- Set correct credentials in `.env`
- Tables and migrations are applied **automatically on first run** — no manual SQL needed

Tables created automatically:
- `users` — registered accounts
- `food_logs` — per-meal food predictions with saturated fat breakdown
- `mi_risk_data` — MI risk assessments with dietary trend columns

### Running the Backend

```bash
python run.py
```

The API starts at:
```
http://127.0.0.1:5000/
```

### Swagger UI

1. Open `http://127.0.0.1:5000/swagger/`
2. Go to **auth → /register** — create a user
3. Go to **auth → /login** — copy the token from the response
4. Click the **Authorize** button (top right)
5. Enter the token:
   ```
   Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
   ```
6. All protected endpoints are now accessible

---

## Frontend Setup

### Requirements

- Node.js 18+
- npm 9+

The frontend is a React 19 + Vite 8 SPA. In development, Vite proxies all `/api` calls to `http://127.0.0.1:5000` automatically — **the Flask backend must be running before you start the frontend**.

### Project Structure (Frontend)

```
mi_risk_frontend/
├── public/
│   ├── favicon.svg
│   └── icons.svg
│
├── src/
│   ├── App.jsx              # Root — AuthContext, page routing, toast notifications
│   ├── main.jsx             # React DOM entry point
│   ├── App.css
│   ├── index.css
│   │
│   ├── components/
│   │   └── Layout.jsx       # Fixed sidebar navigation + full-width main content area
│   │
│   └── pages/
│       ├── Login.jsx        # JWT login form
│       ├── Register.jsx     # Account registration form
│       ├── Dashboard.jsx    # Today's fat, MI risk card, 30-day trend chart, recent meals
│       ├── FoodLogger.jsx   # Image upload + cooking params → sat fat prediction result
│       ├── MIRiskForm.jsx   # Clinical inputs → MI risk result + risk factor breakdown
│       └── History.jsx      # Tabbed: daily fat log table + MI risk assessment history
│
├── index.html
├── vite.config.js           # Dev server on :3000, proxies /api → Flask :5000
├── package.json
└── .gitignore
```

### Installation

```bash
cd mi_risk_frontend

# Install all dependencies
npm install
```

### Running the Frontend

> **Start the Flask backend first** (`python run.py` in the backend folder), then:

```bash
npm run dev
```

The app opens at:
```
http://localhost:3000
```

All `/api/*` requests are automatically proxied to Flask at `http://127.0.0.1:5000` by Vite — no browser CORS errors in development.

**First-time walkthrough:**
1. Click **Register** and create an account
2. Sign in with your credentials
3. Go to **Log Food** — upload a food photo and submit
4. Go to **MI Risk Check** — fill in your clinical data and predict
5. The **Dashboard** will populate with your fat trend chart and risk history

### Building for Production

```bash
npm run build
```

Static files are output to `dist/`. Serve with any static host (Nginx, Apache, Vercel, Netlify, etc.).

For production, update two things:

**1. `src/App.jsx` — point to your deployed backend:**

```js
export const API_BASE = "https://your-backend-domain.com/api";
```

**2. `food-fat-backend/app/__init__.py` — allow your frontend domain:**

```python
CORS(app, origins=["https://your-frontend-domain.com"])
```

---

## API Endpoints

### Authentication

#### `POST /api/auth/register`

```json
{ "username": "john", "email": "john@example.com", "password": "123456" }
```

#### `POST /api/auth/login`

```json
{ "email": "john@example.com", "password": "123456" }
```

Response: `{ "token": "eyJ..." }`

---

### Food Prediction

#### `POST /api/food/predict` 🔒
Multipart form upload.

| Field | Type | Required | Description |
|---|---|---|---|
| `image` | file | ✅ | Food photo (JPG / PNG) |
| `weight` | float | ✅ | Portion weight in grams |
| `cooking_method` | string | ❌ | `raw` \| `boiled` \| `fried` \| `baked` \| `grilled` — inferred if omitted |
| `added_fat_level` | string | ❌ | `none` \| `low` \| `medium` \| `high` — forced to `none` for boiled/raw |
| `oil_type` | string | ❌ | `vegetable_oil` \| `olive_oil` \| `coconut_oil` \| `butter` \| `palm_oil` |

```json
{
  "food": "egg", "confidence": 0.9872, "weight_grams": 100,
  "cooking_method": "boiled", "added_fat_level": "none", "oil_type": "none",
  "context_source": "gemini:gemini-2.0-flash",
  "sat_fat_base_g": 3.13, "sat_fat_oil_g": 0.0, "sat_fat_total_g": 3.13,
  "fdc_id": 171287, "data_source": "usda_id"
}
```

#### `GET /api/food/fat/today` 🔒
Today's total saturated fat breakdown (total, from food, from oil, meal count).

---

### MI Risk Prediction

#### `POST /api/mi/predict` 🔒
`daily_fat_intake_g` is optional — auto-resolved from food logs when omitted.

Required fields: `age`, `cholesterol`, `heart_rate`, `systolic`, `diastolic`, `bmi`, `triglycerides`, `diabetes` (0/1), `family_history` (0/1), `smoking` (0/1), `obesity` (0/1), `alcohol_consumption` (0/1), `exercise_hours_per_week`, `sedentary_hours_per_day`, `physical_activity_days`, `sleep_hours_per_day`

```json
{
  "mi_risk_category": "Moderate",
  "mi_risk_percentage": 54.32,
  "confidence": 0.7841,
  "class_probabilities": { "Low": 0.12, "Moderate": 0.78, "High": 0.10 },
  "top_risk_factors": [
    { "label": "High cholesterol", "importance": 0.1832, "patient_value": 245.0 }
  ],
  "fat_intake_used": {
    "value_g": 18.3, "source": "today_food_logs", "avg_7d": 15.6, "avg_30d": 14.2
  }
}
```

#### `GET /api/mi/history` 🔒
Last 30 MI risk assessments.

#### `GET /api/mi/dashboard` 🔒
Single endpoint — all dashboard data in one call: today's fat, 7/30-day averages, latest MI risk, 30-day fat trend, recent meals, top foods.

---

## Oil & Cooking Method Logic

| Cooking Method | Oil Relevant? | Default `oil_type` | `added_fat_level` |
|---|---|---|---|
| `boiled` | ❌ No | `none` (forced) | `none` (forced) |
| `raw` | ❌ No | `none` (forced) | `none` (forced) |
| `fried` | ✅ Yes | `vegetable_oil` | inferred |
| `baked` | ✅ Yes | `butter` | inferred |
| `grilled` | ✅ Yes | `olive_oil` | inferred |

For `boiled`/`raw`, `added_fat_level` is always forced to `"none"` regardless of user input. A `warning` field is included in the response when an override was applied.

---

## Saturated Fat Calculation (3-Tier Lookup)

| Tier | Source | When Used |
|---|---|---|
| **Tier 1** | Hardcoded USDA SR Legacy baseline table | Always tried first — fast, offline-safe |
| **Tier 2** | USDA FDC direct lookup by verified FDC ID | Enhancement over baseline when API is reachable |
| **Tier 3** | USDA FDC text search | For foods outside the 11 Food11 classes |

**Sat fat values per 100g (baseline):**

| Food | g/100g | Food | g/100g |
|---|---|---|---|
| Egg | 3.13 | Rice | 0.06 |
| Bread | 0.58 | Soup | 0.39 |
| Meat | 6.87 | Vegetable | 0.11 |
| Pasta | 0.17 | Dessert | 3.46 |
| Pizza | 5.00 | Seafood | 3.45 |
| Sandwich | 1.95 | | |

**Cooking oil sat fat per 100g:**

| Oil | g/100g | Oil | g/100g |
|---|---|---|---|
| Vegetable oil | 14.2 | Butter | 51.4 |
| Olive oil | 13.8 | Palm oil | 49.3 |
| Coconut oil | 86.5 | | |

---

## Fat Intake Auto-Resolution

When `daily_fat_intake_g` is omitted from `POST /api/mi/predict`:

```
1. Manual input supplied       → use it directly
2. Today's logged food total   → sum of sat_fat_total_g for today
3. 7-day rolling average       → average daily total over last 7 days with data
4. 30-day rolling average      → average daily total over last 30 days with data
5. No food history             → default to 0.0
```

The `fat_intake_used.source` field in the response identifies which step was used.

---

## Model Training

### Food Classification — EfficientNetB0

Run on Kaggle with a GPU accelerator:

```bash
python train_food11_optimized_kaggle_version.py
```

Two-stage transfer learning on the Food-11 dataset (224×224 input, 11-class softmax):
- Stage 1: frozen base, train classification head (10 epochs, LR=1e-3)
- Stage 2: fine-tune top 25% of EfficientNetB0 layers (15 epochs, LR=1e-5)

Copy `food11_best.keras` and `classes.json` from `/kaggle/working/` into `app/models/`.

### MI Risk Model

```bash
python train_mi_model.py
```

Three model types compared — XGBoost, RandomForest, GradientBoosting. Best by macro F1 is saved automatically. Uses 21 features: 17 clinical/lifestyle inputs + 4 engineered features (`pulse_pressure`, `cholesterol_bmi_ratio`, `activity_sedentary_ratio`, `fat_cholesterol_index`).

Outputs saved to `app/models/`:
- `mi_risk_model.pkl` — best classifier
- `mi_risk_regressor.pkl` — percentage regressor
- `mi_risk_metadata.pkl` — scaler, label encoder, feature list

Full evaluation report written to `training_report.txt`.

---

## Supported Food Classes (Food-11)

| Class | Example Images |
|---|---|
| Bread | Sliced white bread, toast |
| Dairy product | Cheese, milk, yogurt |
| Dessert | Cake, ice cream, cookies |
| Egg | Fried egg, boiled egg |
| Fried food | French fries, fried chicken |
| Meat | Steak, grilled beef, pork chop |
| Noodles/Pasta | Spaghetti, ramen |
| Rice | Steamed white rice, fried rice |
| Seafood | Shrimp, fish fillet, sushi |
| Soup | Tomato soup, noodle soup |
| Vegetable/Fruit | Broccoli, apple, mixed salad |

---

## Notes

- **JWT tokens** expire after 24 hours by default
- **Supported image formats:** JPEG, PNG
- **Weight** must always be provided in grams
- **Gemini API** models tried in order: `gemini-2.0-flash` → `gemini-2.0-flash-lite` → `gemini-1.5-flash-latest`. Falls back to rule-based defaults if all fail or the key is not set
- **USDA API** is optional — the hardcoded baseline table means the nutrition step works fully offline
- **Database** auto-creates all tables and runs column migrations on every startup — no manual SQL needed
- **CORS** is pre-configured for `localhost:3000`. Update `app/__init__.py` for production
- **Vite dev proxy** forwards all `/api/*` requests to Flask — no CORS configuration needed during development
- **Edamam API** is optional and unused in the current pipeline
