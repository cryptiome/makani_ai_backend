import json
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.services.feature_extractor import extract_feature_vector_as_list


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
LABELS_FILE = BASE_DIR / "data" / "labels" / "places_metadata.json"
OUTPUT_DIR = BASE_DIR / "data" / "embeddings"
OUTPUT_FILE = OUTPUT_DIR / "reference_features.json"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_places_metadata():
    if not LABELS_FILE.exists():
        raise FileNotFoundError(f"Metadata file not found: {LABELS_FILE}")

    with open(LABELS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def get_image_files(folder_path: Path):
    if not folder_path.exists() or not folder_path.is_dir():
        return []

    image_files = [
        file_path for file_path in sorted(folder_path.iterdir())
        if file_path.is_file() and file_path.suffix.lower() in VALID_EXTENSIONS
    ]
    return image_files


def extract_place_vectors(image_files):
    vectors = []

    for image_path in image_files:
        vector = extract_feature_vector_as_list(image_path)
        vectors.append(vector)

    return vectors


def compute_mean_vector(vectors):
    if not vectors:
        raise ValueError("Cannot compute mean vector from empty vectors list.")

    vectors_array = np.array(vectors, dtype=np.float32)
    mean_vector = np.mean(vectors_array, axis=0)
    return mean_vector.tolist()


def build_reference_entry(place, mean_vector, image_count):
    return {
        "placeId": place["placeId"],
        "folderName": place["folderName"],
        "nameAr": place["nameAr"],
        "nameEn": place["nameEn"],
        "category": place["category"],
        "lat": place["lat"],
        "lng": place["lng"],
        "isActive": place.get("isActive", True),
        "imageCount": image_count,
        "vectorSize": len(mean_vector),
        "featureVector": mean_vector
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    places = load_places_metadata()
    reference_entries = []

    print("Starting reference feature extraction...\n")

    for place in places:
        folder_name = place["folderName"]
        folder_path = RAW_DIR / folder_name

        print(f"Processing place: {folder_name}")

        image_files = get_image_files(folder_path)

        if not image_files:
            print(f"  No images found in: {folder_path}")
            print("  Skipping...\n")
            continue

        print(f"  Found {len(image_files)} images")

        vectors = extract_place_vectors(image_files)
        mean_vector = compute_mean_vector(vectors)

        reference_entry = build_reference_entry(
            place=place,
            mean_vector=mean_vector,
            image_count=len(image_files)
        )

        reference_entries.append(reference_entry)

        print(f"  Mean vector created with size: {len(mean_vector)}\n")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(reference_entries, f, ensure_ascii=False, indent=2)

    print("Reference feature extraction completed.")
    print(f"Output saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()