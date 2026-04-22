from flask import Flask
from app.config import Config
from app.routes.health import health_bp
from app.routes.info import info_bp
from app.routes.firebase_test import firebase_test_bp
from app.routes.pilgrim_ai import pilgrim_ai_bp
from app.routes.admin_ai import admin_ai_bp


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    app.register_blueprint(health_bp)
    app.register_blueprint(info_bp)
    app.register_blueprint(firebase_test_bp)
    app.register_blueprint(pilgrim_ai_bp)
    app.register_blueprint(admin_ai_bp)

    return app