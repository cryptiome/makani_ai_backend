import sys
import os
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app


app = create_app()
client = app.test_client()

sample_image_path = Path("data/raw/safa/safa_01.jpg")

with open(sample_image_path, "rb") as image_file:
    response = client.post(
        "/admin/extract-place-feature",
        data={"image": image_file},
        content_type="multipart/form-data"
    )

print("Status Code:", response.status_code)
print("Response JSON keys:", list(response.get_json().keys()))
print("Vector size:", response.get_json().get("vectorSize"))