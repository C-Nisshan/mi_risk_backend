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
        cursor.close()
        conn.close()
        print("Database ensured")
    except Error as e:
        print("Error creating database:", e)


class Database:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            try:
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
                cls._instance.create_tables()
                cls._instance.migrate_food_logs()
                cls._instance.migrate_mi_risk_data()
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

    # ──────────────────────────────────────────────────────────────────────────
    # CREATE TABLES
    # ──────────────────────────────────────────────────────────────────────────
    def create_tables(self):
        try:
            # Users
            self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id           INT AUTO_INCREMENT PRIMARY KEY,
                username     VARCHAR(50)  UNIQUE NOT NULL,
                email        VARCHAR(100) UNIQUE NOT NULL,
                password_hash VARCHAR(255) NOT NULL,
                created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # Food logs — saturated fat breakdown per meal
            self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS food_logs (
                id              INT AUTO_INCREMENT PRIMARY KEY,
                user_id         INT NOT NULL,
                food_name       VARCHAR(100),
                confidence      FLOAT,
                weight_grams    FLOAT,
                cooking_method  VARCHAR(20) DEFAULT 'unknown',
                added_fat_level VARCHAR(10) DEFAULT 'none',
                sat_fat_base_g  DECIMAL(6,3) DEFAULT 0.000,
                sat_fat_oil_g   DECIMAL(6,3) DEFAULT 0.000,
                sat_fat_total_g DECIMAL(6,3) DEFAULT 0.000,
                fdc_id          INT         DEFAULT NULL,
                data_source     VARCHAR(50) DEFAULT NULL,
                log_date        DATE        DEFAULT (CURRENT_DATE),
                created_at      TIMESTAMP   DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """)

            # MI risk assessments — one row per assessment session
            self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS mi_risk_data (
                id                     INT AUTO_INCREMENT PRIMARY KEY,
                user_id                INT NOT NULL,
                age                    INT,
                cholesterol            FLOAT,
                heart_rate             FLOAT,
                diabetes               BOOLEAN,
                family_history         BOOLEAN,
                smoking                BOOLEAN,
                obesity                BOOLEAN,
                alcohol_consumption    FLOAT,
                exercise_hours         FLOAT,
                sedentary_hours        FLOAT,
                bmi                    FLOAT,
                triglycerides          FLOAT,
                physical_activity_days INT,
                sleep_hours            FLOAT,
                systolic               FLOAT,
                diastolic              FLOAT,
                mi_risk_percentage     FLOAT,
                mi_risk_category       VARCHAR(10),

                -- dietary fat — automatically computed from food_logs average
                daily_fat_intake_g     FLOAT,
                avg_daily_fat_7d       FLOAT  DEFAULT NULL,  -- 7-day rolling avg
                avg_daily_fat_30d      FLOAT  DEFAULT NULL,  -- 30-day rolling avg

                primary_mi_risk_cause  VARCHAR(50),
                log_date               DATE      DEFAULT (CURRENT_DATE),
                created_at             TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """)

            self.conn.commit()
            print("Database tables ensured.")
        except Error as e:
            print("Error creating tables:", e)

    # ──────────────────────────────────────────────────────────────────────────
    # MIGRATIONS
    # ──────────────────────────────────────────────────────────────────────────
    def migrate_food_logs(self):
        try:
            self.cursor.execute("""
                ALTER TABLE food_logs
                DROP COLUMN IF EXISTS saturated_fat_grams
            """)
            cols = [
                "ADD COLUMN IF NOT EXISTS cooking_method  VARCHAR(20) DEFAULT 'unknown'",
                "ADD COLUMN IF NOT EXISTS added_fat_level VARCHAR(10) DEFAULT 'none'",
                "ADD COLUMN IF NOT EXISTS sat_fat_base_g  DECIMAL(6,3) DEFAULT 0.000",
                "ADD COLUMN IF NOT EXISTS sat_fat_oil_g   DECIMAL(6,3) DEFAULT 0.000",
                "ADD COLUMN IF NOT EXISTS sat_fat_total_g DECIMAL(6,3) DEFAULT 0.000",
                "ADD COLUMN IF NOT EXISTS fdc_id          INT DEFAULT NULL",
                "ADD COLUMN IF NOT EXISTS data_source     VARCHAR(50) DEFAULT NULL",
                "ADD COLUMN IF NOT EXISTS created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP",
            ]
            for col in cols:
                try:
                    self.cursor.execute(f"ALTER TABLE food_logs {col}")
                except Error:
                    pass
            try:
                self.cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_food_logs_user_date
                    ON food_logs (user_id, log_date)
                """)
            except Error:
                pass
            self.conn.commit()
            print("Food logs migration completed.")
        except Error as e:
            print("Migration error (food_logs):", e)

    def migrate_mi_risk_data(self):
        try:
            new_cols = [
                "ADD COLUMN IF NOT EXISTS avg_daily_fat_7d  FLOAT DEFAULT NULL",
                "ADD COLUMN IF NOT EXISTS avg_daily_fat_30d FLOAT DEFAULT NULL",
                "ADD COLUMN IF NOT EXISTS created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP",
            ]
            for col in new_cols:
                try:
                    self.cursor.execute(f"ALTER TABLE mi_risk_data {col}")
                except Error:
                    pass
            try:
                self.cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_mi_risk_user_date
                    ON mi_risk_data (user_id, log_date)
                """)
            except Error:
                pass
            self.conn.commit()
            print("MI risk data migration completed.")
        except Error as e:
            print("Migration error (mi_risk_data):", e)

    # ──────────────────────────────────────────────────────────────────────────
    # AVERAGE DAILY FAT HELPERS
    # These are called by mi_risk_routes.py before saving an assessment.
    # ──────────────────────────────────────────────────────────────────────────

    def get_avg_daily_fat(self, user_id: int, days: int) -> float | None:
        """
        Compute average daily saturated fat intake for a user over the last
        `days` calendar days from food_logs.

        Returns None if the user has no food logs in that window.

        Logic:
          1. Sum sat_fat_total_g per day (each meal is one row)
          2. Average those daily totals across days that HAVE data
          3. This reflects actual eating days, not calendar zeros

        Example:
          User logged food on 5 of 7 days:
            day sums = [8.2, 12.1, 5.5, 9.8, 11.0]
            avg_7d   = (8.2+12.1+5.5+9.8+11.0) / 5 = 9.32 g
        """
        try:
            self.cursor.execute("""
                SELECT AVG(daily_total) AS avg_fat
                FROM (
                    SELECT log_date, SUM(sat_fat_total_g) AS daily_total
                    FROM food_logs
                    WHERE user_id = %s
                      AND log_date >= CURDATE() - INTERVAL %s DAY
                    GROUP BY log_date
                ) AS daily_sums
            """, (user_id, days))
            row = self.cursor.fetchone()
            if row and row["avg_fat"] is not None:
                return round(float(row["avg_fat"]), 3)
            return None
        except Error as e:
            print(f"[db] get_avg_daily_fat error: {e}")
            return None

    def get_today_fat(self, user_id: int) -> float:
        """Total sat fat logged today. Returns 0.0 if nothing logged."""
        try:
            self.cursor.execute("""
                SELECT COALESCE(SUM(sat_fat_total_g), 0) AS total
                FROM food_logs
                WHERE user_id = %s AND log_date = CURDATE()
            """, (user_id,))
            row = self.cursor.fetchone()
            return float(row["total"]) if row else 0.0
        except Error as e:
            print(f"[db] get_today_fat error: {e}")
            return 0.0

    def get_daily_fat_trend(self, user_id: int, days: int = 30) -> list[dict]:
        """
        Return per-day fat intake for the last `days` days.
        Used by dashboard chart. Gaps (no food logged) are NOT filled.
        """
        try:
            self.cursor.execute("""
                SELECT
                    log_date,
                    SUM(sat_fat_total_g) AS daily_sat_fat,
                    COUNT(*)             AS meal_count
                FROM food_logs
                WHERE user_id = %s
                  AND log_date >= CURDATE() - INTERVAL %s DAY
                GROUP BY log_date
                ORDER BY log_date ASC
            """, (user_id, days))
            rows = self.cursor.fetchall()
            return [
                {
                    "date":          str(r["log_date"]),
                    "daily_sat_fat": float(r["daily_sat_fat"]),
                    "meal_count":    int(r["meal_count"]),
                }
                for r in rows
            ]
        except Error as e:
            print(f"[db] get_daily_fat_trend error: {e}")
            return []

    def get_dashboard_summary(self, user_id: int) -> dict:
        """
        Single query returning everything the dashboard needs:
          - today's fat
          - 7-day and 30-day averages
          - latest MI risk assessment
          - total meals logged
          - food category breakdown (last 30 days)
        """
        today_fat   = self.get_today_fat(user_id)
        avg_7d      = self.get_avg_daily_fat(user_id, 7)
        avg_30d     = self.get_avg_daily_fat(user_id, 30)

        # Latest MI risk
        self.cursor.execute("""
            SELECT mi_risk_category, mi_risk_percentage, log_date
            FROM mi_risk_data
            WHERE user_id = %s
            ORDER BY created_at DESC
            LIMIT 1
        """, (user_id,))
        latest_risk = self.cursor.fetchone()

        # Total meals ever logged
        self.cursor.execute("""
            SELECT COUNT(*) AS total_meals,
                   COUNT(DISTINCT log_date) AS active_days
            FROM food_logs WHERE user_id = %s
        """, (user_id,))
        stats = self.cursor.fetchone()

        # Top foods (last 30 days)
        self.cursor.execute("""
            SELECT food_name,
                   COUNT(*) AS frequency,
                   ROUND(AVG(sat_fat_total_g), 2) AS avg_sat_fat
            FROM food_logs
            WHERE user_id = %s
              AND log_date >= CURDATE() - INTERVAL 30 DAY
            GROUP BY food_name
            ORDER BY frequency DESC
            LIMIT 5
        """, (user_id,))
        top_foods = self.cursor.fetchall()

        return {
            "today_sat_fat_g":    round(today_fat, 2),
            "avg_7d_sat_fat_g":   avg_7d,
            "avg_30d_sat_fat_g":  avg_30d,
            "latest_mi_risk": {
                "category":   latest_risk["mi_risk_category"]  if latest_risk else None,
                "percentage": latest_risk["mi_risk_percentage"] if latest_risk else None,
                "date":       str(latest_risk["log_date"])      if latest_risk else None,
            },
            "total_meals":    int(stats["total_meals"])  if stats else 0,
            "active_days":    int(stats["active_days"])  if stats else 0,
            "top_foods":      [
                {
                    "food":        r["food_name"],
                    "frequency":   r["frequency"],
                    "avg_sat_fat": float(r["avg_sat_fat"]),
                }
                for r in (top_foods or [])
            ],
        }