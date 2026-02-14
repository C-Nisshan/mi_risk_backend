from flask_restx import Namespace, Resource, fields
from flask import request
from app.db import Database
from werkzeug.security import generate_password_hash
from functools import wraps
import jwt
from app.config import Config

api = Namespace('profile', description='User profile operations')
db = Database()

# Token decorator
def token_required(f):
    @wraps(f)
    def decorated(self, *args, **kwargs):
        token = None
        if 'Authorization' in request.headers:
            parts = request.headers['Authorization'].split(" ")
            if len(parts) == 2:
                token = parts[1]

        if not token:
            return {"message": "Token is missing"}, 401

        try:
            data = jwt.decode(token, Config.JWT_SECRET_KEY, algorithms=["HS256"])
            user_id = data.get("user_id")
            if not isinstance(user_id, int):
                return {"message": "Invalid token"}, 401
        except Exception as e:
            return {"message": f"Token is invalid or expired: {str(e)}"}, 401

        return f(self, user_id, *args, **kwargs)
    return decorated

# Swagger model for updating profile
profile_update_model = api.model('ProfileUpdate', {
    'username': fields.String(required=True, description='New username'),
    'email': fields.String(required=True, description='New email'),
    'password': fields.String(required=False, description='New password (optional)')
})

@api.route('/')
class ProfileResource(Resource):

    @api.doc(security='BearerAuth', description="Get current user profile")
    @token_required
    def get(self, user_id):
        db.cursor.execute(
            "SELECT id, username, email, created_at FROM users WHERE id=%s",
            (user_id,)
        )
        user = db.cursor.fetchone()
        if not user:
            return {"message": "User not found"}, 404

        # Convert datetime to string
        user['created_at'] = user['created_at'].strftime("%Y-%m-%d %H:%M:%S")

        return user, 200

    @api.expect(profile_update_model)
    @api.doc(security='BearerAuth', description="Update current user profile")
    @token_required
    def put(self, user_id):
        data = request.json
        username = data.get('username')
        email = data.get('email')
        password = data.get('password')

        # Check if username or email already exists for another user
        db.cursor.execute(
            "SELECT id FROM users WHERE (username=%s OR email=%s) AND id != %s",
            (username, email, user_id)
        )
        exists = db.cursor.fetchone()
        if exists:
            return {"message": "Username or email already in use"}, 400

        # Update user
        if password:
            password_hash = generate_password_hash(password)
            db.cursor.execute(
                "UPDATE users SET username=%s, email=%s, password_hash=%s WHERE id=%s",
                (username, email, password_hash, user_id)
            )
        else:
            db.cursor.execute(
                "UPDATE users SET username=%s, email=%s WHERE id=%s",
                (username, email, user_id)
            )
        db.commit()

        # Return updated profile
        db.cursor.execute(
            "SELECT id, username, email, created_at FROM users WHERE id=%s",
            (user_id,)
        )
        updated_user = db.cursor.fetchone()
        updated_user['created_at'] = updated_user['created_at'].strftime("%Y-%m-%d %H:%M:%S")

        return updated_user, 200
