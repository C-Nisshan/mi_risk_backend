# app/db.py
import mysql.connector
from mysql.connector import Error
from app.config import Config


def create_database_if_not_exists():
    try:
        conn = mysql.connector.connect(
            host=Config.DB_HOST,
            user=Config.DB_USER,
            password=Config.DB_PASSWORD
        )
        cursor = conn.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {Config.DB_NAME}")
        print("Database ensured")

        cursor.close()
        conn.close()
    except Error as e:
        print("Error creating database:", e)


class Database:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            try:
                # Ensure DB exists BEFORE connecting
                create_database_if_not_exists()

                cls._instance = super(Database, cls).__new__(cls)

                cls._instance.conn = mysql.connector.connect(
                    host=Config.DB_HOST,
                    user=Config.DB_USER,
                    password=Config.DB_PASSWORD,
                    database=Config.DB_NAME
                )

                cls._instance.cursor = cls._instance.conn.cursor(dictionary=True)

                print("Database connection established")

                # Create tables after connection
                cls._instance.create_tables()

            except Error as e:
                print("Error connecting to database:", e)

        return cls._instance

    def commit(self):
        self.conn.commit()

    def close(self):
        if self.cursor:
            self.cursor.close()
        if self.conn:
            self.conn.close()
        Database._instance = None

    def create_tables(self):
        try:
            # Users table
            self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(50) UNIQUE NOT NULL,
                email VARCHAR(100) UNIQUE NOT NULL,
                password_hash VARCHAR(255) NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # Food logs table
            self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS food_logs (
                id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                food_name VARCHAR(100),
                confidence FLOAT,
                weight_grams FLOAT,
                total_fat_grams FLOAT,
                log_date DATE DEFAULT (CURRENT_DATE),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """)

            # MI risk data table
            self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS mi_risk_data (
                id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                age INT,
                cholesterol FLOAT,
                heart_rate FLOAT,
                diabetes BOOLEAN,
                family_history BOOLEAN,
                smoking BOOLEAN,
                obesity BOOLEAN,
                alcohol_consumption FLOAT,
                exercise_hours FLOAT,
                sedentary_hours FLOAT,
                bmi FLOAT,
                triglycerides FLOAT,
                physical_activity_days INT,
                sleep_hours FLOAT,
                systolic FLOAT,
                diastolic FLOAT,
                mi_risk_percentage FLOAT,
                mi_risk_category VARCHAR(10),
                daily_fat_intake_g FLOAT,
                primary_mi_risk_cause VARCHAR(50),
                log_date DATE DEFAULT (CURRENT_DATE),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """)

            self.conn.commit()
            print("Database tables ensured.")

        except Error as e:
            print("Error creating tables:", e)
