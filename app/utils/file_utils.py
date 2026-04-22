from pathlib import Path
from uuid import uuid4

from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parents[2]
UPLOADS_DIR = BASE_DIR / "uploads"
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def ensure_uploads_dir():
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def is_allowed_file(filename):
    if not filename:
        return False

    extension = Path(filename).suffix.lower()
    return extension in VALID_EXTENSIONS


def save_uploaded_file(file_storage):
    ensure_uploads_dir()

    original_name = secure_filename(file_storage.filename)
    extension = Path(original_name).suffix.lower()

    unique_name = f"{uuid4().hex}{extension}"
    save_path = UPLOADS_DIR / unique_name

    file_storage.save(save_path)

    return save_path