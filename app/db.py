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
                cls._instance._connect()
                print("Database connection established")
                cls._instance.create_tables()
                cls._instance.migrate_food_logs()
                cls._instance.migrate_mi_risk_data()
            except Error as e:
                print("Error connecting to database:", e)
        return cls._instance

    # ──────────────────────────────────────────────────────────────────────────
    # CONNECTION MANAGEMENT
    # ──────────────────────────────────────────────────────────────────────────

    def _connect(self):
        """Open a fresh connection and a buffered dict cursor."""
        self.conn = mysql.connector.connect(
            host=Config.DB_HOST,
            user=Config.DB_USER,
            password=Config.DB_PASSWORD,
            database=Config.DB_NAME,
            autocommit=False,
            connection_timeout=30,
        )
        # buffered=True prevents "Commands out of sync" — all result sets are
        # fetched into memory immediately, so the cursor is always ready for
        # the next query even if the caller didn't call fetchall().
        self.cursor = self.conn.cursor(dictionary=True, buffered=True)

    def _ensure_connection(self):
        """Reconnect if the connection has gone away (MySQL error 2006)."""
        try:
            self.conn.ping(reconnect=True, attempts=3, delay=2)
        except Error:
            print("[db] Reconnecting to MySQL …")
            self._connect()

    def _execute(self, query: str, params=None):
        """
        Central execute helper — reconnects automatically on stale connections.
        Always call this instead of self.cursor.execute() directly.
        """
        self._ensure_connection()
        self.cursor.execute(query, params or ())

    def commit(self):
        self._ensure_connection()
        self.conn.commit()

    def close(self):
        if self.cursor:
            self.cursor.close()
        if self.conn:
            self.conn.close()
        Database._instance = None

    # ──────────────────────────────────────────────────────────────────────────
    # SCHEMA HELPERS
    # ──────────────────────────────────────────────────────────────────────────

    def _column_exists(self, table: str, column: str) -> bool:
        """Return True if `column` already exists in `table`."""
        self._execute(
            """
            SELECT COUNT(*) AS cnt
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_SCHEMA = %s
              AND TABLE_NAME   = %s
              AND COLUMN_NAME  = %s
            """,
            (Config.DB_NAME, table, column),
        )
        row = self.cursor.fetchone()
        return bool(row and row["cnt"] > 0)

    def _index_exists(self, table: str, index: str) -> bool:
        """Return True if the named index exists on `table`."""
        self._execute(
            """
            SELECT COUNT(*) AS cnt
            FROM INFORMATION_SCHEMA.STATISTICS
            WHERE TABLE_SCHEMA = %s
              AND TABLE_NAME   = %s
              AND INDEX_NAME   = %s
            """,
            (Config.DB_NAME, table, index),
        )
        row = self.cursor.fetchone()
        return bool(row and row["cnt"] > 0)

    # ──────────────────────────────────────────────────────────────────────────
    # CREATE TABLES
    # ──────────────────────────────────────────────────────────────────────────

    def create_tables(self):
        try:
            # Users
            self._execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            INT AUTO_INCREMENT PRIMARY KEY,
                username      VARCHAR(50)  UNIQUE NOT NULL,
                email         VARCHAR(100) UNIQUE NOT NULL,
                password_hash VARCHAR(255) NOT NULL,
                created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # Food logs — saturated fat breakdown per meal
            self._execute("""
            CREATE TABLE IF NOT EXISTS food_logs (
                id              INT AUTO_INCREMENT PRIMARY KEY,
                user_id         INT NOT NULL,
                food_name       VARCHAR(100),
                confidence      FLOAT,
                weight_grams    FLOAT,
                cooking_method  VARCHAR(20)  DEFAULT 'unknown',
                added_fat_level VARCHAR(10)  DEFAULT 'none',
                sat_fat_base_g  DECIMAL(6,3) DEFAULT 0.000,
                sat_fat_oil_g   DECIMAL(6,3) DEFAULT 0.000,
                sat_fat_total_g DECIMAL(6,3) DEFAULT 0.000,
                fdc_id          INT          DEFAULT NULL,
                data_source     VARCHAR(50)  DEFAULT NULL,
                log_date        DATE         DEFAULT (CURRENT_DATE),
                created_at      TIMESTAMP    DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """)

            # MI risk assessments — one row per assessment session
            self._execute("""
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
                daily_fat_intake_g     FLOAT,
                avg_daily_fat_7d       FLOAT DEFAULT NULL,
                avg_daily_fat_30d      FLOAT DEFAULT NULL,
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
            # FIX: MySQL < 8.0 does not support DROP COLUMN IF EXISTS.
            # Check information_schema first, then drop only if present.
            if self._column_exists("food_logs", "saturated_fat_grams"):
                self._execute("ALTER TABLE food_logs DROP COLUMN saturated_fat_grams")

            # ADD COLUMN IF NOT EXISTS is also unsupported before MySQL 8.0,
            # so we check each column individually before adding.
            new_cols = [
                ("cooking_method",  "VARCHAR(20)  DEFAULT 'unknown'"),
                ("added_fat_level", "VARCHAR(10)  DEFAULT 'none'"),
                ("sat_fat_base_g",  "DECIMAL(6,3) DEFAULT 0.000"),
                ("sat_fat_oil_g",   "DECIMAL(6,3) DEFAULT 0.000"),
                ("sat_fat_total_g", "DECIMAL(6,3) DEFAULT 0.000"),
                ("fdc_id",          "INT          DEFAULT NULL"),
                ("data_source",     "VARCHAR(50)  DEFAULT NULL"),
                ("created_at",      "TIMESTAMP    DEFAULT CURRENT_TIMESTAMP"),
            ]
            for col_name, col_def in new_cols:
                if not self._column_exists("food_logs", col_name):
                    try:
                        self._execute(
                            f"ALTER TABLE food_logs ADD COLUMN {col_name} {col_def}"
                        )
                    except Error as e:
                        print(f"  [migrate_food_logs] skipping {col_name}: {e}")

            # Index
            if not self._index_exists("food_logs", "idx_food_logs_user_date"):
                try:
                    self._execute(
                        "CREATE INDEX idx_food_logs_user_date ON food_logs (user_id, log_date)"
                    )
                except Error:
                    pass

            self.conn.commit()
            print("Food logs migration completed.")
        except Error as e:
            print("Migration error (food_logs):", e)

    def migrate_mi_risk_data(self):
        try:
            new_cols = [
                ("avg_daily_fat_7d",  "FLOAT     DEFAULT NULL"),
                ("avg_daily_fat_30d", "FLOAT     DEFAULT NULL"),
                ("created_at",        "TIMESTAMP DEFAULT CURRENT_TIMESTAMP"),
            ]
            for col_name, col_def in new_cols:
                if not self._column_exists("mi_risk_data", col_name):
                    try:
                        self._execute(
                            f"ALTER TABLE mi_risk_data ADD COLUMN {col_name} {col_def}"
                        )
                    except Error as e:
                        print(f"  [migrate_mi_risk_data] skipping {col_name}: {e}")

            if not self._index_exists("mi_risk_data", "idx_mi_risk_user_date"):
                try:
                    self._execute(
                        "CREATE INDEX idx_mi_risk_user_date ON mi_risk_data (user_id, log_date)"
                    )
                except Error:
                    pass

            self.conn.commit()
            print("MI risk data migration completed.")
        except Error as e:
            print("Migration error (mi_risk_data):", e)

    # ──────────────────────────────────────────────────────────────────────────
    # FAT INTAKE HELPERS
    # ──────────────────────────────────────────────────────────────────────────

    def get_avg_daily_fat(self, user_id: int, days: int) -> float | None:
        """
        Average daily sat-fat over the last `days` calendar days.
        Averages across days that HAVE data (ignores zero-log days).
        Returns None if no food logged in that window.
        """
        try:
            self._execute(
                """
                SELECT AVG(daily_total) AS avg_fat
                FROM (
                    SELECT log_date, SUM(sat_fat_total_g) AS daily_total
                    FROM food_logs
                    WHERE user_id = %s
                      AND log_date >= CURDATE() - INTERVAL %s DAY
                    GROUP BY log_date
                ) AS daily_sums
                """,
                (user_id, days),
            )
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
            self._execute(
                """
                SELECT COALESCE(SUM(sat_fat_total_g), 0) AS total
                FROM food_logs
                WHERE user_id = %s AND log_date = CURDATE()
                """,
                (user_id,),
            )
            row = self.cursor.fetchone()
            return float(row["total"]) if row else 0.0
        except Error as e:
            print(f"[db] get_today_fat error: {e}")
            return 0.0

    def get_daily_fat_trend(self, user_id: int, days: int = 30) -> list[dict]:
        """Per-day fat intake for the last `days` days (gaps not filled)."""
        try:
            self._execute(
                """
                SELECT
                    log_date,
                    SUM(sat_fat_total_g) AS daily_sat_fat,
                    COUNT(*)             AS meal_count
                FROM food_logs
                WHERE user_id = %s
                  AND log_date >= CURDATE() - INTERVAL %s DAY
                GROUP BY log_date
                ORDER BY log_date ASC
                """,
                (user_id, days),
            )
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
        Everything the dashboard needs in one call:
        today's fat, 7/30-day averages, latest MI risk, stats, top foods.
        """
        today_fat = self.get_today_fat(user_id)
        avg_7d    = self.get_avg_daily_fat(user_id, 7)
        avg_30d   = self.get_avg_daily_fat(user_id, 30)

        # Latest MI risk
        self._execute(
            """
            SELECT mi_risk_category, mi_risk_percentage, log_date
            FROM mi_risk_data
            WHERE user_id = %s
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (user_id,),
        )
        latest_risk = self.cursor.fetchone()

        # Total meals / active days
        self._execute(
            """
            SELECT COUNT(*)             AS total_meals,
                   COUNT(DISTINCT log_date) AS active_days
            FROM food_logs
            WHERE user_id = %s
            """,
            (user_id,),
        )
        stats = self.cursor.fetchone()

        # Top 5 foods last 30 days
        self._execute(
            """
            SELECT food_name,
                   COUNT(*)                        AS frequency,
                   ROUND(AVG(sat_fat_total_g), 2)  AS avg_sat_fat
            FROM food_logs
            WHERE user_id = %s
              AND log_date >= CURDATE() - INTERVAL 30 DAY
            GROUP BY food_name
            ORDER BY frequency DESC
            LIMIT 5
            """,
            (user_id,),
        )
        top_foods = self.cursor.fetchall()

        return {
            "today_sat_fat_g":   round(today_fat, 2),
            "avg_7d_sat_fat_g":  avg_7d,
            "avg_30d_sat_fat_g": avg_30d,
            "latest_mi_risk": {
                "category":   latest_risk["mi_risk_category"]  if latest_risk else None,
                "percentage": latest_risk["mi_risk_percentage"] if latest_risk else None,
                "date":       str(latest_risk["log_date"])      if latest_risk else None,
            },
            "total_meals":  int(stats["total_meals"])  if stats else 0,
            "active_days":  int(stats["active_days"])  if stats else 0,
            "top_foods": [
                {
                    "food":        r["food_name"],
                    "frequency":   r["frequency"],
                    "avg_sat_fat": float(r["avg_sat_fat"]),
                }
                for r in (top_foods or [])
            ],
        }