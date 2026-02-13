from app import create_app
from app.db import Database

app = create_app()

# Initialize DB and create tables
db = Database()

if __name__ == "__main__":
    app.run(debug=True)
