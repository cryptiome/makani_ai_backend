from flask import Blueprint, request

from app.services.feature_extractor import extract_feature_vector_as_list
from app.services.matcher import find_best_match
from app.utils.file_utils import is_allowed_file, save_uploaded_file


pilgrim_ai_bp = Blueprint("pilgrim_ai", __name__, url_prefix="/pilgrim")


@pilgrim_ai_bp.route("/locate", methods=["POST"])
def locate_place():
    if "image" not in request.files:
        return {
            "success": False,
            "message": "Image file is required."
        }, 400

    image_file = request.files["image"]

    if image_file.filename == "":
        return {
            "success": False,
            "message": "No image selected."
        }, 400

    if not is_allowed_file(image_file.filename):
        return {
            "success": False,
            "message": "Unsupported file type. Allowed types: jpg, jpeg, png."
        }, 400

    try:
        saved_path = save_uploaded_file(image_file)
        query_vector = extract_feature_vector_as_list(saved_path)
        result = find_best_match(query_vector, threshold=0.75)
        return result, 200

    except Exception as e:
        return {
            "success": False,
            "message": str(e)
        }, 500