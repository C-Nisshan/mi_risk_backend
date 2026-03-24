# run.py
from app import create_app
from app.db import Database

app = create_app()

# Initialize the Database singleton once at startup.
# This triggers create_tables() and all migrations automatically.
# All routes share this same instance via Database() calls.
db = Database()

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)