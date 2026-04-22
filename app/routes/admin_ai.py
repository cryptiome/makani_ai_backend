from flask import Blueprint, request

from app.services.feature_extractor import extract_feature_vector_as_list
from app.utils.file_utils import is_allowed_file, save_uploaded_file


admin_ai_bp = Blueprint("admin_ai", __name__, url_prefix="/admin")


@admin_ai_bp.route("/extract-place-feature", methods=["POST"])
def extract_place_feature():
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
        marker_signature = extract_feature_vector_as_list(saved_path)

        return {
            "success": True,
            "markerSignature": marker_signature,
            "vectorSize": len(marker_signature)
        }, 200

    except Exception as e:
        return {
            "success": False,
            "message": str(e)
        }, 500