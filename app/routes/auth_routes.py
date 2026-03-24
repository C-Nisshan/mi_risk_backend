# app/routes/auth_routes.py file.

from flask_restx import Namespace, Resource, fields
from flask import request
from werkzeug.security import generate_password_hash, check_password_hash
import jwt
import datetime
from app.db import Database
from app.config import Config

api = Namespace('auth', description='Authentication operations')
db = Database()

# Swagger models
user_model = api.model('User', {
    'username': fields.String(required=True, description='Username'),
    'email': fields.String(required=True, description='Email'),
    'password': fields.String(required=True, description='Password')
})

login_model = api.model('Login', {
    'email': fields.String(required=True, description='Email'),
    'password': fields.String(required=True, description='Password')
})

@api.route('/register')
class Register(Resource):

    @api.expect(user_model)
    @api.doc(description="Register a new user")
    def post(self):
        data = request.json
        username = data['username']
        email = data['email']
        password = generate_password_hash(data['password'])

        db.cursor.execute(
            "INSERT INTO users (username, email, password_hash) VALUES (%s, %s, %s)",
            (username, email, password)
        )
        db.commit()
        return {"message": "User registered successfully"}, 201


@api.route('/login')
class Login(Resource):

    @api.expect(login_model)
    @api.doc(description="Login and get JWT token")
    def post(self):
        data = request.json
        email = data['email']
        password = data['password']

        db.cursor.execute("SELECT * FROM users WHERE email=%s", (email,))
        user = db.cursor.fetchone()

        if not user or not check_password_hash(user['password_hash'], password):
            return {"message": "Invalid credentials"}, 401

        token = jwt.encode(
            {"user_id": user["id"], "exp": datetime.datetime.utcnow() + datetime.timedelta(hours=24)},
            Config.JWT_SECRET_KEY,
            algorithm="HS256"
        )
        return {"token": token}
