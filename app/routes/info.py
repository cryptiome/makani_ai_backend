from flask import Blueprint, jsonify

info_bp = Blueprint("info", __name__)


@info_bp.route("/api/info", methods=["GET"])
def api_info():
    return jsonify({
        "project": "Makani AI Backend",
        "version": "1.0.0",
        "status": "ready"
    }), 200