from flask import Blueprint, jsonify
from app.services.firestore_service import init_firestore

firebase_test_bp = Blueprint("firebase_test", __name__)


@firebase_test_bp.route("/api/firebase-test", methods=["GET"])
def firebase_test():
    try:
        db = init_firestore()
        collections = db.collections()
        names = [c.id for c in collections]

        return jsonify({
            "success": True,
            "message": "Firebase connected successfully",
            "collections": names
        }), 200
    except Exception as e:
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500